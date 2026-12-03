"""Shared Google Colab GPU launcher for both **LightZero** and **MiniZero** Galcon runs.

Features:
- **Dual-backend support:** ``--backend lightzero`` (``lzero.entry.async_split``) and
  ``--backend minizero`` (``scripts/train-galcon.sh`` + LibTorch C++17 build).
- **Detached remote execution:** Training processes run in their own session on Colab, so
  local terminal / websocket drops never kill an active cloud training run.
- **Periodic incremental sync to local disk:** Every ``--sync-interval`` seconds (default
  300s), only newly created or modified checkpoints, weights/models, Elo ladder state,
  SGFs (MiniZero), and TensorBoard logs are packed on Colab, downloaded, and atomically
  merged into your local run directory (``os.replace``). Live local TensorBoard on
  ``localhost:6006`` reflects synced runs automatically.
- **24-hour cutoff & crash protection:** ``--max-hours 22.5`` triggers a clean ``SIGTERM``
  flush + final sync + ``colab stop`` before Colab's 24h hard limit, and ``finally``
  always terminates the Colab session so Compute Units are never leaked.
- **Seamless ``--resume``:** Packs synced local checkpoints/state and resumes on a fresh
  Colab VM (or resume the synced local folder directly on your local GPU).
- **Dual-run packing on one L4:** Pass ``--run`` twice to saturate both CPU and GPU on a
  single 2.73 CU/hr L4 (~1.37 CU/hr per run).

Usage examples (run from WSL):
    # LightZero dual-run packing on 1x L4
    python3 -m galcon_bot_arena.colab_runner run \\
        --backend lightzero --session lz-l4-dual --gpu L4 \\
        --repo-dir /home/evan/LightZero \\
        --sync-interval 300 --max-hours 22.5 --sync-replay-buffer-on-exit \\
        --run name=run_a,config=/path/to/cfg.py,local_dir=/home/evan/LightZero/data_sez/run_a,cpu_actors=3,gpu_actors=2,max_rr=0.038 \\
        --run name=run_b,config=/path/to/cfg.py,local_dir=/home/evan/LightZero/data_sez/run_b,cpu_actors=3,gpu_actors=2,max_rr=0.038,seed=1

    # MiniZero training on 1x L4 (with optional Elo ladder)
    python3 -m galcon_bot_arena.colab_runner run \\
        --backend minizero --session mz-l4-1 --gpu L4 \\
        --repo-dir /home/evan/MiniZero \\
        --sync-interval 300 --max-hours 22.5 \\
        --run name=mz_run1,config=/home/evan/MiniZero/cfg/galcon_gaz_matched.cfg,local_dir=/home/evan/minizero_runs/mz_run1,end_iter=200,sp_batch=128,sp_threads=4,enable_elo=1

    # Resume either backend after 22.5h cutoff or crash: add --resume
    python3 -m galcon_bot_arena.colab_runner run --backend minizero --resume ...

    # Manual status / sync / graceful stop of a running session
    python3 -m galcon_bot_arena.colab_runner status --backend lightzero --session lz-l4-dual --run-name run_a
    python3 -m galcon_bot_arena.colab_runner sync   --backend minizero  --session mz-l4-1 --run-name mz_run1 --local-dir /home/evan/minizero_runs/mz_run1
    python3 -m galcon_bot_arena.colab_runner stop   --backend minizero  --session mz-l4-1 --run-name mz_run1 --local-dir /home/evan/minizero_runs/mz_run1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import queue
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_COLAB_BIN = '/home/evan/.local/bin/colab'
DEFAULT_LIGHTZERO_DIR = '/home/evan/LightZero'
DEFAULT_MINIZERO_DIR = '/home/evan/MiniZero'
DEFAULT_REMOTE_ROOT = '/content'
DEFAULT_SYNC_INTERVAL_S = 300.0
DEFAULT_MAX_HOURS = 22.5

VALID_BACKENDS = ('lightzero', 'minizero')

# LightZero sync layout (excludes ephemeral `segments/` queue).
LIGHTZERO_SYNC_SUBPATHS: Tuple[str, ...] = (
    'ckpt',
    'weights/latest_weights.pt',
    'elo_ladder',
    'log',
)
LIGHTZERO_PERIODIC_SKIP_BASENAMES = frozenset({'replay_buffer.pkl'})

# MiniZero sync layout (models, SGFs for resume, configs, Elo ladder, logs, TB).
MINIZERO_SYNC_SUBPATHS: Tuple[str, ...] = (
    'model',
    'sgf',
    'cfg',
    'elo_ladder',
    'log',
    'tensorboard',
    'Training.log',
    'Worker.log',
    'op.log',
    'op_worker.log',
    'sp_worker.log',
    'elo.log',
)

TEMP_FILE_PREFIX = '.'
TEMP_FILE_MARKER = '.tmp.'

SOURCE_EXCLUDE_DIRS = frozenset({
    '.git',
    '__pycache__',
    'build',
    'dist',
    '.pytest_cache',
    'video',
    'replays',
})
SOURCE_EXCLUDE_SUFFIXES = ('.pyc', '.pyo', '.so')


def default_galcon_dir() -> Path:
    """Return the root of the installed ``galcon-bot-arena`` repository."""
    return Path(__file__).resolve().parent.parent


@dataclasses.dataclass(frozen=True)
class RunSpec:
    """Configuration for one LightZero or MiniZero run hosted on a Colab VM."""

    name: str
    config: Path
    local_dir: Path
    backend: str = 'lightzero'

    # --- LightZero options ---
    cpu_actors: int = 3
    gpu_actors: int = 2
    actor_env_num: int = 16
    gpu_actor_env_num: int = 32
    max_replay_ratio: float = 0.038
    compile_mode: str = 'none'
    save_ckpt_every: int = 1000
    publish_every: int = 25
    max_train_iter: int = int(1e10)
    min_transitions: Optional[int] = None
    seed: int = 0
    worker_threads: int = 1
    eval_mode: str = 'none'  # 'none', 'bot', 'elo_ladder', 'both'
    eval_min_iter_gap: int = 1000

    # --- MiniZero options ---
    end_iter: int = 200
    gpu_id: str = '0'  # '0' or 'cpu'
    port: int = 9999
    sp_batch: int = 128
    sp_threads: int = 4
    enable_elo: bool = False
    elo_gpu: str = '-1'
    elo_sims: int = 50
    elo_min_step_gap: int = 3000
    extra_conf: str = ''  # colon-separated MiniZero conf_str overrides (use ';' in --run value -> ':')

    extra_args: Tuple[str, ...] = ()

    @property
    def remote_run_dir(self) -> str:
        return f'{DEFAULT_REMOTE_ROOT}/runs/{self.name}'

    @property
    def remote_config_path(self) -> str:
        ext = '.cfg' if self.backend == 'minizero' else '.py'
        return f'{DEFAULT_REMOTE_ROOT}/configs/{self.name}_config{ext}'


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ('1', 'true', 'yes', 'on')


def parse_run_spec(raw: str, *, backend: str = 'lightzero', default_port: int = 9999) -> RunSpec:
    """Parse a comma-separated ``key=value`` run specification string.

    Required keys: ``name``, ``config``, ``local_dir``.

    LightZero optional keys: ``cpu_actors``, ``gpu_actors``, ``actor_env_num``,
    ``gpu_actor_env_num``, ``max_rr`` (or ``max_replay_ratio``), ``compile_mode``,
    ``save_ckpt_every``, ``publish_every``, ``max_train_iter``, ``min_transitions``,
    ``seed``, ``worker_threads``, ``eval_mode``, ``eval_min_iter_gap``.

    MiniZero optional keys: ``end_iter``, ``gpu_id``, ``port``, ``sp_batch``,
    ``sp_threads``, ``enable_elo``, ``elo_gpu``, ``elo_sims``, ``elo_min_step_gap``,
    ``extra_conf`` (semicolons ``;`` are converted to ``:`` for MiniZero ``-conf_str``).
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}.")

    kv: Dict[str, str] = {}
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        if '=' not in item:
            raise ValueError(f"Invalid --run token {item!r}; expected key=value.")
        k, v = item.split('=', 1)
        kv[k.strip()] = v.strip()

    for req in ('name', 'config', 'local_dir'):
        if req not in kv or not kv[req]:
            raise ValueError(f"--run spec missing required key {req!r}: {raw!r}")

    name = kv['name']
    if not all(c.isalnum() or c in '-_' for c in name):
        raise ValueError(f"Run name must be alphanumeric/dash/underscore, got {name!r}")

    max_rr_raw = kv.get('max_rr', kv.get('max_replay_ratio', '0.038'))
    min_trans_raw = kv.get('min_transitions')
    eval_mode = kv.get('eval_mode', 'none')
    if eval_mode not in ('none', 'bot', 'elo_ladder', 'both'):
        raise ValueError(f"Unsupported eval_mode {eval_mode!r}; expected none|bot|elo_ladder|both.")

    extra_conf = kv.get('extra_conf', '').replace(';', ':')

    return RunSpec(
        name=name,
        config=Path(kv['config']).expanduser().resolve(),
        local_dir=Path(kv['local_dir']).expanduser().resolve(),
        backend=backend,
        cpu_actors=int(kv.get('cpu_actors', '3')),
        gpu_actors=int(kv.get('gpu_actors', '2')),
        actor_env_num=int(kv.get('actor_env_num', '16')),
        gpu_actor_env_num=int(kv.get('gpu_actor_env_num', '32')),
        max_replay_ratio=float(max_rr_raw),
        compile_mode=kv.get('compile_mode', 'none'),
        save_ckpt_every=int(kv.get('save_ckpt_every', '1000')),
        publish_every=int(kv.get('publish_every', '25')),
        max_train_iter=int(kv.get('max_train_iter', str(int(1e10)))),
        min_transitions=int(min_trans_raw) if min_trans_raw is not None else None,
        seed=int(kv.get('seed', '0')),
        worker_threads=int(kv.get('worker_threads', '1')),
        eval_mode=eval_mode,
        eval_min_iter_gap=int(kv.get('eval_min_iter_gap', '1000')),
        end_iter=int(kv.get('end_iter', '200')),
        gpu_id=kv.get('gpu_id', '0'),
        port=int(kv.get('port', str(default_port))),
        sp_batch=int(kv.get('sp_batch', '128')),
        sp_threads=int(kv.get('sp_threads', '4')),
        enable_elo=_parse_bool(kv.get('enable_elo', '0')),
        elo_gpu=kv.get('elo_gpu', '-1'),
        elo_sims=int(kv.get('elo_sims', '50')),
        elo_min_step_gap=int(kv.get('elo_min_step_gap', '3000')),
        extra_conf=extra_conf,
    )


def sync_subpaths_for_backend(backend: str) -> Tuple[str, ...]:
    if backend == 'lightzero':
        return LIGHTZERO_SYNC_SUBPATHS
    if backend == 'minizero':
        return MINIZERO_SYNC_SUBPATHS
    raise ValueError(f"Unsupported backend: {backend!r}")


def should_sync_relpath(
    rel_path: str,
    *,
    backend: str = 'lightzero',
    include_replay_buffer: bool = False,
) -> bool:
    """Return True if ``rel_path`` (POSIX relative to ``run_dir``) should be synced."""
    norm = rel_path.replace('\\', '/').lstrip('/')
    if not norm:
        return False

    parts = norm.split('/')
    basename = parts[-1]
    if basename.startswith(TEMP_FILE_PREFIX) and TEMP_FILE_MARKER in basename:
        return False
    if basename.endswith('.lock'):
        return False

    if backend == 'lightzero':
        if not include_replay_buffer and basename in LIGHTZERO_PERIODIC_SKIP_BASENAMES:
            return False
        for allowed in LIGHTZERO_SYNC_SUBPATHS:
            if norm == allowed or norm.startswith(allowed + '/'):
                return True
        return False

    if backend == 'minizero':
        # Allow top-level *.cfg file (e.g. `<run_name>.cfg`) in addition to standard subpaths
        if len(parts) == 1 and basename.endswith('.cfg'):
            return True
        for allowed in MINIZERO_SYNC_SUBPATHS:
            if norm == allowed or norm.startswith(allowed + '/'):
                return True
        return False

    raise ValueError(f"Unsupported backend: {backend!r}")


def scan_sync_manifest(
    run_dir: Path,
    *,
    backend: str = 'lightzero',
    include_replay_buffer: bool = False,
) -> Dict[str, Tuple[int, int]]:
    """Build ``{rel_posix_path: (size_bytes, mtime_ns)}`` for all syncable files."""
    manifest: Dict[str, Tuple[int, int]] = {}
    root = Path(run_dir)
    if not root.exists():
        return manifest

    subpaths = list(sync_subpaths_for_backend(backend))
    if backend == 'minizero':
        for entry in root.iterdir():
            if entry.is_file() and entry.name.endswith('.cfg'):
                subpaths.append(entry.name)

    for allowed in subpaths:
        target = root / allowed
        if not target.exists():
            continue
        if target.is_file():
            rel = allowed
            if should_sync_relpath(rel, backend=backend, include_replay_buffer=include_replay_buffer):
                try:
                    st = target.stat()
                except FileNotFoundError:
                    continue
                manifest[rel] = (st.st_size, st.st_mtime_ns)
        else:
            for dirpath, _dirnames, filenames in os.walk(target):
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    rel = fpath.relative_to(root).as_posix()
                    if should_sync_relpath(rel, backend=backend, include_replay_buffer=include_replay_buffer):
                        try:
                            st = fpath.stat()
                        except FileNotFoundError:
                            continue
                        manifest[rel] = (st.st_size, st.st_mtime_ns)
    return manifest


def compute_delta_files(
    remote_manifest: Mapping[str, Sequence[int]],
    known_manifest: Mapping[str, Sequence[int]],
) -> List[str]:
    """Return sorted relative paths that are new or changed vs ``known_manifest``."""
    changed: List[str] = []
    for rel, sig in remote_manifest.items():
        prev = known_manifest.get(rel)
        if prev is None or int(prev[0]) != int(sig[0]) or int(prev[1]) != int(sig[1]):
            changed.append(rel)
    return sorted(changed)


def atomic_merge_tarball(
    tar_path: Path,
    dest_dir: Path,
    *,
    backend: str = 'lightzero',
) -> List[str]:
    """Safely extract ``tar_path`` into a staging dir and atomically move into ``dest_dir``.

    Rejects path traversal entries (``..`` or absolute paths) and skips transient temp files.
    Returns the sorted list of relative POSIX paths merged into ``dest_dir``.
    """
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    merged: List[str] = []

    with tempfile.TemporaryDirectory(prefix='.colab_sync_stage_', dir=str(dest)) as stage_raw:
        stage = Path(stage_raw)
        with tarfile.open(tar_path, 'r:gz') as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                norm = m.name.replace('\\', '/')
                while norm.startswith('./'):
                    norm = norm[2:]
                if not norm or norm.startswith('/') or '..' in norm.split('/'):
                    raise ValueError(f"Refusing unsafe tar member path: {m.name!r}")
                if not should_sync_relpath(norm, backend=backend, include_replay_buffer=True):
                    continue
                out_stage = stage / norm
                out_stage.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(m)
                if src_f is None:
                    continue
                with src_f, open(out_stage, 'wb') as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                if m.mtime:
                    os.utime(out_stage, (m.mtime, m.mtime))

                final_path = dest / norm
                final_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_final = final_path.parent / f'.{final_path.name}.tmp.{os.getpid()}'
                try:
                    shutil.move(str(out_stage), str(tmp_final))
                    os.replace(str(tmp_final), str(final_path))
                except Exception:
                    if tmp_final.exists():
                        tmp_final.unlink(missing_ok=True)
                    raise
                merged.append(norm)

    return sorted(merged)


def package_resume_tarball(
    local_dir: Path,
    out_tar: Path,
    *,
    backend: str = 'lightzero',
    include_replay_buffer: bool = True,
) -> List[str]:
    """Pack resumable artifacts from ``local_dir`` into ``out_tar`` for Colab ``--resume``."""
    manifest = scan_sync_manifest(
        local_dir,
        backend=backend,
        include_replay_buffer=include_replay_buffer,
    )
    files = sorted(manifest.keys())
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in files:
            fpath = local_dir / rel
            if fpath.is_file():
                tf.add(str(fpath), arcname=rel)
    return files


def package_repo_tarball(
    repo_dir: Path,
    include_roots: Sequence[str],
    out_tar: Path,
) -> Path:
    """Create a lightweight source tarball excluding ``.git``, ``data_*``, ``*.so``, etc."""
    root = Path(repo_dir).resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)

    def _tar_filter(info: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        parts = Path(info.name).parts
        if parts and parts[0].startswith('data_'):
            return None
        for part in parts:
            if part in SOURCE_EXCLUDE_DIRS or part.endswith('.egg-info'):
                return None
        if info.isfile() and info.name.endswith(SOURCE_EXCLUDE_SUFFIXES):
            return None
        return info

    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in include_roots:
            src = root / rel
            if src.exists():
                tf.add(str(src), arcname=rel, filter=_tar_filter)
    return out_tar


def build_remote_launch_command(
    spec: RunSpec,
    *,
    resume: bool = False,
) -> Tuple[List[str], Dict[str, str], str]:
    """Return ``(argv, extra_env, cwd)`` to launch ``spec`` on Colab."""
    if spec.backend == 'lightzero':
        argv = [
            '/usr/bin/python3',
            '-m',
            'lzero.entry.async_split',
            'launch',
            '--config',
            spec.remote_config_path,
            '--run-dir',
            spec.remote_run_dir,
            '--seed',
            str(spec.seed),
            '--num-actors',
            str(spec.cpu_actors),
            '--actor-env-num',
            str(spec.actor_env_num),
            '--actor-n-episode',
            str(spec.actor_env_num),
            '--num-gpu-actors',
            str(spec.gpu_actors),
            '--gpu-actor-env-num',
            str(spec.gpu_actor_env_num),
            '--gpu-actor-n-episode',
            str(spec.gpu_actor_env_num),
            '--worker-threads',
            str(spec.worker_threads),
            '--max-replay-ratio',
            str(spec.max_replay_ratio),
            '--publish-every',
            str(spec.publish_every),
            '--save-ckpt-every',
            str(spec.save_ckpt_every),
            '--max-train-iter',
            str(spec.max_train_iter),
            '--compile-mode',
            spec.compile_mode,
        ]
        if spec.min_transitions is not None:
            argv += ['--min-transitions', str(spec.min_transitions)]
        if spec.eval_mode == 'none':
            argv += ['--no-evaluator']
        else:
            argv += ['--eval-mode', spec.eval_mode, '--eval-min-iter-gap', str(spec.eval_min_iter_gap)]
        if resume:
            argv += ['--resume']
        else:
            argv += ['--overwrite']
        if spec.extra_args:
            argv += list(spec.extra_args)
        return argv, {'PYTHONPATH': '/content/LightZero'}, '/content/LightZero'

    if spec.backend == 'minizero':
        argv = [
            '/bin/bash',
            '/content/MiniZero/scripts/train-galcon.sh',
            spec.remote_run_dir,
            str(spec.end_iter),
            spec.remote_config_path,
            spec.gpu_id,
            str(spec.port),
        ]
        if spec.extra_conf:
            argv.append(spec.extra_conf)
        extra_env = {
            'MINIZERO_PYTHON': '/usr/bin/python3',
            'SP_BATCH': str(spec.sp_batch),
            'SP_THREADS': str(spec.sp_threads),
            'RESUME': '1' if resume else '0',
            'ENABLE_ELO': '1' if spec.enable_elo else '0',
            'ELO_GPU': str(spec.elo_gpu),
            'ELO_SIMS': str(spec.elo_sims),
            'ELO_MIN_STEP_GAP': str(spec.elo_min_step_gap),
        }
        return argv, extra_env, '/content/MiniZero'

    raise ValueError(f"Unsupported backend: {spec.backend!r}")


class ColabCLI:
    """Resilient wrapper around ``google-colab-cli`` with streaming hang protection and retries."""

    def __init__(
        self,
        colab_bin: str = DEFAULT_COLAB_BIN,
        runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    ) -> None:
        self.colab_bin = colab_bin
        self._run = runner or subprocess.run

    def _invoke(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 120.0,
        input_text: Optional[str] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        cmd = [self.colab_bin, *args]
        proc = self._run(
            cmd,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"colab command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                f"STDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
            )
        return proc

    def new_session(
        self,
        session: str,
        gpu: Optional[str] = 'L4',
        high_mem: bool = False,
    ) -> str:
        """Allocate a Colab runtime (defaults strictly to cost-efficient ``L4``)."""
        candidates = [g.strip() for g in (gpu or 'CPU').split(',') if g.strip()] or ['CPU']
        last_err: Optional[Exception] = None
        for cand in candidates:
            args = ['new', '-s', session]
            if cand.upper() != 'CPU':
                args += ['--gpu', cand.upper()]
            if high_mem:
                args += ['--high-mem']
            try:
                return self._invoke(args, timeout_s=120.0).stdout
            except Exception as exc:
                last_err = exc
                self.stop_session(session)
                if len(candidates) > 1:
                    print(
                        f'[colab_runner] Could not allocate {cand!r} ({exc}); trying next candidate...',
                        flush=True,
                    )
        raise RuntimeError(f"Failed to allocate Colab session {session!r} for gpu={gpu!r}: {last_err}")

    def stop_session(self, session: str) -> str:
        return self._invoke(['stop', '-s', session], timeout_s=60.0, check=False).stdout

    def usage(self) -> str:
        return self._invoke(['usage'], timeout_s=30.0, check=False).stdout.strip()

    def sessions(self) -> str:
        return self._invoke(['sessions'], timeout_s=30.0, check=False).stdout.strip()

    def upload(self, session: str, local_path: Path, remote_path: str, retries: int = 3) -> None:
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                self._invoke(
                    ['upload', '-s', session, str(local_path), remote_path],
                    timeout_s=300.0,
                )
                return
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2.0 * attempt)
        raise RuntimeError(f"Upload failed after {retries} attempts: {last_err}")

    def download(self, session: str, remote_path: str, local_path: Path, retries: int = 3) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                self._invoke(
                    ['download', '-s', session, remote_path, str(local_path)],
                    timeout_s=300.0,
                )
                return
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2.0 * attempt)
        raise RuntimeError(f"Download failed after {retries} attempts: {last_err}")

    def _run_exec_subprocess(
        self,
        args: Sequence[str],
        *,
        input_text: str,
        timeout_s: float,
        done_markers: Tuple[str, ...] = ('COLAB_JSON_RESULT:', 'COLAB_PING_OK'),
        fail_fast_markers: Tuple[str, ...] = ('Connection was lost.', 'Timeout waiting for output'),
    ) -> subprocess.CompletedProcess:
        """Stream ``colab exec`` and fast-kill on upstream websocket close hangs."""
        if self._run is not subprocess.run:
            return self._invoke(args, timeout_s=timeout_s, input_text=input_text, check=False)

        cmd = [self.colab_bin, *args]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(input_text)
            proc.stdin.close()
        except BrokenPipeError:
            pass

        lines: List[str] = []
        q: 'queue.Queue[Optional[str]]' = queue.Queue()

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    q.put(line)
            finally:
                q.put(None)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()

        deadline = time.monotonic() + timeout_s
        done_seen_at: Optional[float] = None
        fail_fast_hit = False
        eof = False

        while not eof:
            now = time.monotonic()
            if done_seen_at is not None and now - done_seen_at >= 2.0:
                proc.kill()
                break
            if now >= deadline:
                proc.kill()
                break
            wait = min(0.5, max(0.05, deadline - now))
            try:
                item = q.get(timeout=wait)
            except queue.Empty:
                continue
            if item is None:
                eof = True
                break
            lines.append(item)
            if any(m in item for m in fail_fast_markers):
                fail_fast_hit = True
                proc.kill()
                break
            if done_seen_at is None and any(m in item for m in done_markers):
                done_seen_at = time.monotonic()

        try:
            rc = proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait(timeout=3.0)

        out_text = ''.join(lines)
        if fail_fast_hit:
            rc = 1
        elif done_seen_at is not None and rc != 0:
            rc = 0
        return subprocess.CompletedProcess(cmd, rc, stdout=out_text, stderr='')

    def ping(self, session: str, retries: int = 3) -> None:
        """Guard against google-colab-cli's occasional websocket drop on first attach."""
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                proc = self._run_exec_subprocess(
                    ['exec', '--timeout', '20', '-s', session],
                    input_text="print('COLAB_PING_OK')\n",
                    timeout_s=30.0,
                )
                if proc.returncode == 0 and 'COLAB_PING_OK' in proc.stdout:
                    return
                last_err = RuntimeError(f"Ping failed (rc={proc.returncode}): {(proc.stdout + proc.stderr)[-300:]}")
            except Exception as exc:
                last_err = exc
            if attempt < retries:
                time.sleep(3.0 * attempt)
        raise RuntimeError(f"Colab kernel ping failed after {retries} attempts: {last_err}")

    def exec_python(
        self,
        session: str,
        code: str,
        *,
        timeout_s: float = 180.0,
        retries: int = 3,
    ) -> str:
        """Execute ``code`` on ``session`` with retry on transient websocket disconnect."""
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                proc = self._run_exec_subprocess(
                    ['exec', '--timeout', str(int(timeout_s)), '-s', session],
                    input_text=code,
                    timeout_s=timeout_s + 30.0,
                )
                combined = proc.stdout + '\n' + proc.stderr
                if proc.returncode == 0 and 'Connection was lost.' not in combined:
                    if 'Traceback (most recent call last)' in proc.stdout and 'COLAB_JSON_RESULT:' not in proc.stdout:
                        raise RuntimeError(f"Remote Python error:\n{proc.stdout[-1500:]}")
                    return proc.stdout
                last_err = RuntimeError(f"exec failed (rc={proc.returncode}): {combined[-800:]}")
            except Exception as exc:
                last_err = exc
            if attempt < retries:
                time.sleep(3.0 * attempt)
        raise RuntimeError(f"colab exec failed after {retries} attempts: {last_err}")


def _extract_json_marker(output: str, marker: str = 'COLAB_JSON_RESULT:') -> Dict[str, Any]:
    for line in reversed(output.splitlines()):
        idx = line.find(marker)
        if idx != -1:
            return json.loads(line[idx + len(marker):].strip())
    raise RuntimeError(f"Missing {marker!r} in remote output:\n{output[-1200:]}")


_REMOTE_LIGHTZERO_SETUP = r"""
import glob, json, os, subprocess, sys, time

def sh(cmd, cwd=None):
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    dt = time.time() - t0
    print(f"[setup:lz] {cmd[:72]}... exit={p.returncode} ({dt:.1f}s)", flush=True)
    if p.returncode != 0:
        tail = (p.stdout[-800:] + '\n' + p.stderr[-1200:]).strip()
        print(tail, flush=True)
        raise RuntimeError(f"Setup command failed ({p.returncode}): {cmd}\n{tail[-1000:]}")

t_total = time.time()
if not os.path.exists('/content/LightZero/_colab_setup_done'):
    sh('mkdir -p /content/galcon-bot-arena /content/LightZero /content/configs /content/runs')
    sh('tar -xzf /content/galcon_src.tar.gz -C /content/galcon-bot-arena')
    sh('tar -xzf /content/repo_src.tar.gz -C /content/LightZero')
    sh('uv pip install --system --no-deps DI-engine DI-toolkit DI-treetensor')
    sh(
        'uv pip install --system hbutils yattag easydict tensorboardX gymnasium einops xxhash '
        'cython pympler pyyaml tqdm tabulate loguru h5py psutil dill cloudpickle lz4 yapf '
        'trueskill enum-tools URLObject responses mpire hickle packaging redis pynng sniffio '
        'line_profiler simple_parsing numba pyecharts'
    )
    sh('uv pip install --system treevalue')
    sh('uv pip install --system --no-deps --no-build-isolation -e /content/galcon-bot-arena')
    build_py = '''
import glob, os, sys, setuptools
import numpy as np
from Cython.Build import cythonize
from setuptools import setup, Extension
from sysconfig import get_paths
inc_dirs = [np.get_include(), get_paths()['include']]
exts = [
    Extension(
        os.path.splitext(r)[0].replace('/', '.'),
        [r],
        include_dirs=inc_dirs,
        language='c++',
        extra_compile_args=['-std=c++11', '-O3'],
        extra_link_args=['-std=c++11'],
    )
    for r in sorted(glob.glob('lzero/mcts/ctree/**/*.pyx', recursive=True))
]
sys.argv = ['b.py', 'build_ext', '--inplace', '-j', '8']
setup(name='lz_ctree', ext_modules=cythonize(exts, language_level=3, nthreads=8))
'''
    with open('/content/LightZero/_colab_build_ext.py', 'w') as f:
        f.write(build_py)
    sh(f'{sys.executable} _colab_build_ext.py', cwd='/content/LightZero')
    with open('/content/LightZero/_colab_setup_done', 'w') as f:
        f.write('ok\n')

import torch
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
print('COLAB_JSON_RESULT:' + json.dumps({
    'ok': True,
    'elapsed_s': round(time.time() - t_total, 1),
    'gpu': gpu_name,
    'cpus': os.cpu_count(),
}), flush=True)
"""


_REMOTE_MINIZERO_SETUP = r"""
import json, os, pathlib, subprocess, sys, time

def sh(cmd, cwd=None):
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    dt = time.time() - t0
    print(f"[setup:mz] {cmd[:72]}... exit={p.returncode} ({dt:.1f}s)", flush=True)
    if p.returncode != 0:
        tail = (p.stdout[-800:] + '\n' + p.stderr[-1200:]).strip()
        print(tail, flush=True)
        raise RuntimeError(f"Setup command failed ({p.returncode}): {cmd}\n{tail[-1000:]}")

t_total = time.time()
if not os.path.exists('/content/MiniZero/_colab_setup_done'):
    sh('mkdir -p /content/galcon-bot-arena /content/MiniZero /content/configs /content/runs')
    sh('tar -xzf /content/galcon_src.tar.gz -C /content/galcon-bot-arena')
    sh('tar -xzf /content/repo_src.tar.gz -C /content/MiniZero')
    sh('apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libboost-system-dev libboost-thread-dev libboost-iostreams-dev iproute2')
    sh('uv pip install --system pybind11 tensorboardX psutil')
    sh('uv pip install --system --no-deps --no-build-isolation -e /content/galcon-bot-arena')

    import pybind11, torch
    torch_cmake = torch.utils.cmake_prefix_path
    pybind_cmake = pybind11.get_cmake_dir()
    site = str(pathlib.Path(torch.__file__).resolve().parent.parent)
    rpath_parts = [
        f'{site}/torch/lib',
        f'{site}/nvidia/cu13/lib',
        f'{site}/nvidia/cudnn/lib',
        f'{site}/nvidia/cusparselt/lib',
        f'{site}/nvidia/nccl/lib',
        f'{site}/nvidia/nvshmem/lib',
        '/usr/local/cuda/lib64',
    ]
    rpath = ':'.join(p for p in rpath_parts if os.path.exists(p))

    build_dir = '/content/MiniZero/build/galcon'
    git_info_dir = os.path.join(build_dir, 'git_info')
    os.makedirs(git_info_dir, exist_ok=True)
    with open(os.path.join(git_info_dir, 'git_info.h'), 'w') as gf:
        gf.write('#pragma once\n\n#define GIT_HASH "colab"\n#define GIT_SHORT_HASH "colab"\n')

    # PyTorch 2.13+ LibTorch headers require C++20 (rewritten operator!= on c10::intrusive_ptr)
    torch_ver = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
    if torch_ver >= (2, 13):
        cm_path = '/content/MiniZero/CMakeLists.txt'
        cm_txt = open(cm_path).read().replace('set(CMAKE_CXX_STANDARD 17)', 'set(CMAKE_CXX_STANDARD 20)')
        open(cm_path, 'w').write(cm_txt)

    cmake_cmd = (
        f'cmake /content/MiniZero '
        f'-DCMAKE_BUILD_TYPE=Release '
        f'-DGAME_TYPE=GALCON '
        f'-DCMAKE_PREFIX_PATH="{torch_cmake};{pybind_cmake}" '
        f'-DPython_EXECUTABLE={sys.executable} '
        f'-DGALCON_BOT_ARENA_DIR=/content/galcon-bot-arena '
        f'-DCMAKE_BUILD_RPATH="{rpath}"'
    )
    sh(cmake_cmd, cwd=build_dir)
    jobs = max(1, os.cpu_count() or 4)
    sh(f'make -j{jobs}', cwd=build_dir)
    sh('chmod +x /content/MiniZero/scripts/*.sh')
    with open('/content/MiniZero/_colab_setup_done', 'w') as f:
        f.write('ok\n')

import torch
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
print('COLAB_JSON_RESULT:' + json.dumps({
    'ok': True,
    'elapsed_s': round(time.time() - t_total, 1),
    'gpu': gpu_name,
    'cpus': os.cpu_count(),
}), flush=True)
"""


def _setup_script_for_backend(backend: str) -> str:
    if backend == 'lightzero':
        return _REMOTE_LIGHTZERO_SETUP
    if backend == 'minizero':
        return _REMOTE_MINIZERO_SETUP
    raise ValueError(f"Unsupported backend: {backend!r}")


def _repo_include_roots(backend: str) -> List[str]:
    if backend == 'lightzero':
        return [
            'lzero',
            'zoo/board_games/galcon',
            'zoo/__init__.py',
            'zoo/board_games/__init__.py',
            'setup.py',
            'requirements.txt',
            'requirements-doc.txt',
            'requirements-galcon.txt',
            'requirements-test.txt',
        ]
    if backend == 'minizero':
        return [
            'CMakeLists.txt',
            'minizero',
            'scripts',
            'tools',
            'cfg',
        ]
    raise ValueError(f"Unsupported backend: {backend!r}")


def _build_remote_detach_code(spec: RunSpec, *, resume: bool) -> str:
    argv, extra_env, cwd = build_remote_launch_command(spec, resume=resume)
    return f"""
import json, os, subprocess
run_dir = {spec.remote_run_dir!r}
# For MiniZero fresh runs, train-galcon.sh checks whether run_dir already exists;
# place launcher logs/pid outside run_dir under /content/colab_meta/<name>.
meta_dir = f'/content/colab_meta/{spec.name}'
os.makedirs(meta_dir, exist_ok=True)
if {spec.backend!r} == 'lightzero':
    os.makedirs(run_dir, exist_ok=True)
env = os.environ.copy()
env.update({extra_env!r})
argv = {argv!r}
stdout_path = os.path.join(meta_dir, 'launcher_stdout.log')
pid_path = os.path.join(meta_dir, 'launcher.pid')
f = open(stdout_path, 'ab')
proc = subprocess.Popen(
    argv,
    cwd={cwd!r},
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
with open(pid_path, 'w') as pf:
    pf.write(str(proc.pid) + '\\n')
print('COLAB_JSON_RESULT:' + json.dumps({{'pid': proc.pid, 'run_dir': run_dir}}), flush=True)
"""


def _build_remote_delta_pack_code(
    remote_run_dir: str,
    remote_tar_path: str,
    known_manifest: Mapping[str, Sequence[int]],
    *,
    backend: str,
    include_replay_buffer: bool,
) -> str:
    subpaths = list(sync_subpaths_for_backend(backend))
    skip_basenames = (
        []
        if (backend != 'lightzero' or include_replay_buffer)
        else list(LIGHTZERO_PERIODIC_SKIP_BASENAMES)
    )
    return f"""
import json, os, tarfile
root = {remote_run_dir!r}
out_tar = {remote_tar_path!r}
backend = {backend!r}
known = {json.dumps({k: [int(v[0]), int(v[1])] for k, v in known_manifest.items()})}
include_subpaths = {subpaths!r}
skip_basenames = set({skip_basenames!r})

def allowed_rel(rel):
    parts = rel.split('/')
    base = parts[-1]
    if base.startswith('.') and '.tmp.' in base:
        return False
    if base.endswith('.lock'):
        return False
    if base in skip_basenames:
        return False
    return True

cur = {{}}
if os.path.exists(root):
    subs = list(include_subpaths)
    if backend == 'minizero':
        for entry in os.listdir(root):
            if entry.endswith('.cfg') and os.path.isfile(os.path.join(root, entry)):
                subs.append(entry)
    for sub in subs:
        target = os.path.join(root, sub)
        if not os.path.exists(target):
            continue
        if os.path.isfile(target):
            if allowed_rel(sub):
                try:
                    st = os.stat(target)
                    cur[sub] = [st.st_size, st.st_mtime_ns]
                except FileNotFoundError:
                    pass
        else:
            for dp, _, fns in os.walk(target):
                for fn in fns:
                    fp = os.path.join(dp, fn)
                    rel = os.path.relpath(fp, root).replace(os.sep, '/')
                    if not allowed_rel(rel):
                        continue
                    try:
                        st = os.stat(fp)
                        cur[rel] = [st.st_size, st.st_mtime_ns]
                    except FileNotFoundError:
                        pass

changed = sorted(
    rel for rel, sig in cur.items()
    if rel not in known or known[rel][0] != sig[0] or known[rel][1] != sig[1]
)
packed = []
if changed:
    os.makedirs(os.path.dirname(out_tar), exist_ok=True)
    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in changed:
            fp = os.path.join(root, rel)
            if os.path.isfile(fp):
                try:
                    tf.add(fp, arcname=rel)
                    packed.append(rel)
                except FileNotFoundError:
                    pass

tar_bytes = os.path.getsize(out_tar) if packed and os.path.exists(out_tar) else 0
print('COLAB_JSON_RESULT:' + json.dumps({{
    'manifest': cur,
    'packed': packed,
    'tar_bytes': tar_bytes,
}}), flush=True)
"""


def _build_remote_status_code(run_names: Sequence[str], *, backend: str) -> str:
    return f"""
import glob, json, os, re, subprocess
import psutil

smi = subprocess.run(
    'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader',
    shell=True, text=True, capture_output=True
).stdout.strip()
cpu_pct = psutil.cpu_percent(interval=0.4)
backend = {backend!r}
runs = {{}}
for name in {list(run_names)!r}:
    rdir = f'/content/runs/{{name}}'
    pid_path = f'/content/colab_meta/{{name}}/launcher.pid'
    pid = None
    alive = False
    if os.path.exists(pid_path):
        try:
            pid = int(open(pid_path).read().strip())
            alive = psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except Exception:
            alive = False

    summary = {{}}
    if backend == 'lightzero':
        lstate_path = os.path.join(rdir, 'ckpt', 'learner_state.json')
        if os.path.exists(lstate_path):
            try:
                ls = json.load(open(lstate_path))
                summary['iter'] = ls.get('train_iter', '?')
                summary['envsteps'] = ls.get('total_ingested_envsteps', ls.get('ingested_envsteps', '?'))
            except Exception:
                pass
    else:
        # MiniZero: inspect latest weight_iter_<step>.pt and Training.log
        pts = sorted(glob.glob(os.path.join(rdir, 'model', 'weight_iter_*.pt')))
        if pts:
            steps = []
            for p in pts:
                m = re.search(r'weight_iter_(\\d+)\\.pt$', p)
                if m:
                    steps.append(int(m.group(1)))
            if steps:
                summary['iter'] = max(steps)
        tlog = os.path.join(rdir, 'Training.log')
        if os.path.exists(tlog):
            try:
                lines = open(tlog, errors='replace').read().splitlines()
                for line in reversed(lines[-20:]):
                    if line.strip():
                        summary['tail'] = line.strip()[-120:]
                        break
            except Exception:
                pass

    runs[name] = {{'pid': pid, 'alive': alive, 'summary': summary}}

print('COLAB_JSON_RESULT:' + json.dumps({{
    'cpu_pct': cpu_pct,
    'gpu': smi,
    'runs': runs,
}}), flush=True)
"""


def _build_remote_graceful_stop_code(run_names: Sequence[str], wait_s: float = 35.0) -> str:
    return f"""
import json, os, signal, time
import psutil

results = {{}}
pids = {{}}
for name in {list(run_names)!r}:
    pid_path = f'/content/colab_meta/{{name}}/launcher.pid'
    if os.path.exists(pid_path):
        try:
            pid = int(open(pid_path).read().strip())
            if psutil.pid_exists(pid):
                os.kill(pid, signal.SIGTERM)
                pids[name] = pid
        except Exception as e:
            results[name] = f'term_err: {{e}}'

deadline = time.time() + {float(wait_s)}
while pids and time.time() < deadline:
    for name in list(pids):
        pid = pids[name]
        try:
            if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                results[name] = 'stopped_gracefully'
                del pids[name]
        except Exception:
            results[name] = 'stopped_gracefully'
            del pids[name]
    if pids:
        time.sleep(1.0)

for name, pid in pids.items():
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
        results[name] = 'force_killed'
    except Exception as e:
        results[name] = f'kill_err: {{e}}'

print('COLAB_JSON_RESULT:' + json.dumps(results), flush=True)
"""


def sync_run_from_colab(
    cli: ColabCLI,
    session: str,
    run_name: str,
    local_dir: Path,
    known_manifest: Dict[str, Tuple[int, int]],
    *,
    backend: str = 'lightzero',
    include_replay_buffer: bool = False,
) -> Tuple[List[str], int]:
    """Pull only new/changed syncable files for ``run_name`` and atomically merge locally."""
    remote_run_dir = f'{DEFAULT_REMOTE_ROOT}/runs/{run_name}'
    remote_tar = f'{DEFAULT_REMOTE_ROOT}/_sync_{run_name}.tar.gz'
    out = cli.exec_python(
        session,
        _build_remote_delta_pack_code(
            remote_run_dir,
            remote_tar,
            known_manifest,
            backend=backend,
            include_replay_buffer=include_replay_buffer,
        ),
        timeout_s=180.0,
    )
    info = _extract_json_marker(out)
    packed: List[str] = list(info.get('packed', []))
    tar_bytes = int(info.get('tar_bytes', 0))
    remote_manifest = info.get('manifest', {})

    if not packed:
        return [], 0

    with tempfile.TemporaryDirectory(prefix='colab_dl_') as tmpd:
        local_tar = Path(tmpd) / f'sync_{run_name}.tar.gz'
        cli.download(session, remote_tar, local_tar)
        merged = atomic_merge_tarball(local_tar, local_dir, backend=backend)

    for rel in merged:
        if rel in remote_manifest:
            sig = remote_manifest[rel]
            known_manifest[rel] = (int(sig[0]), int(sig[1]))
    return merged, tar_bytes


def _default_repo_dir(backend: str) -> str:
    return DEFAULT_MINIZERO_DIR if backend == 'minizero' else DEFAULT_LIGHTZERO_DIR


def cmd_run(args: argparse.Namespace) -> int:
    backend: str = args.backend
    specs = [
        parse_run_spec(r, backend=backend, default_port=9999 - idx)
        for idx, r in enumerate(args.run)
    ]
    if not specs:
        raise ValueError('At least one --run spec is required.')

    seen_names = set()
    for s in specs:
        if s.name in seen_names:
            raise ValueError(f'Duplicate run name: {s.name!r}')
        seen_names.add(s.name)
        if not s.config.is_file():
            raise FileNotFoundError(f'Config file not found: {s.config}')
        s.local_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = Path(args.repo_dir or _default_repo_dir(backend)).expanduser().resolve()
    galcon_dir = Path(args.galcon_dir).expanduser().resolve()
    cli = ColabCLI(colab_bin=args.colab_bin)

    stop_requested = False

    def _on_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(
            f'\n[colab_runner] Signal {signum} received — initiating graceful remote shutdown & final sync...',
            flush=True,
        )

    prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)

    session_allocated = False
    manifests: Dict[str, Dict[str, Tuple[int, int]]] = {s.name: {} for s in specs}

    try:
        print(f'[colab_runner] Backend={backend} | Initial Colab usage:\n{cli.usage()}', flush=True)

        with tempfile.TemporaryDirectory(prefix='colab_pkg_') as pkg_tmp:
            pkg_dir = Path(pkg_tmp)
            repo_tar = package_repo_tarball(
                repo_dir,
                _repo_include_roots(backend),
                pkg_dir / 'repo_src.tar.gz',
            )
            galcon_tar = package_repo_tarball(
                galcon_dir,
                ['galcon_bot_arena', 'ladders', 'pyproject.toml', 'README.md'],
                pkg_dir / 'galcon_src.tar.gz',
            )
            print(
                f'[colab_runner] Packaged sources: {backend}={repo_tar.stat().st_size / 1e6:.2f} MB, '
                f'galcon-bot-arena={galcon_tar.stat().st_size / 1e6:.2f} MB',
                flush=True,
            )

            print(f'[colab_runner] Allocating Colab session {args.session!r} (gpu={args.gpu})...', flush=True)
            cli.stop_session(args.session)
            cli.new_session(args.session, gpu=args.gpu, high_mem=args.high_mem)
            session_allocated = True
            print(f'[colab_runner] Usage after alloc:\n{cli.usage()}', flush=True)

            cli.upload(args.session, galcon_tar, f'{DEFAULT_REMOTE_ROOT}/galcon_src.tar.gz')
            cli.upload(args.session, repo_tar, f'{DEFAULT_REMOTE_ROOT}/repo_src.tar.gz')

            cli.ping(args.session)
            print(f'[colab_runner] Bootstrapping Colab VM for {backend}...', flush=True)
            setup_out = cli.exec_python(
                args.session,
                _setup_script_for_backend(backend),
                timeout_s=600.0,
            )
            setup_info = _extract_json_marker(setup_out)
            print(
                f"[colab_runner] VM ready in {setup_info['elapsed_s']}s: "
                f"GPU={setup_info['gpu']}, CPUs={setup_info['cpus']}",
                flush=True,
            )

            for spec in specs:
                cli.upload(args.session, spec.config, spec.remote_config_path)
                local_cfg_copy = spec.local_dir / spec.config.name
                if local_cfg_copy.resolve() != spec.config.resolve():
                    shutil.copy2(spec.config, local_cfg_copy)

                if args.resume:
                    resume_tar = pkg_dir / f'resume_{spec.name}.tar.gz'
                    packed_files = package_resume_tarball(
                        spec.local_dir,
                        resume_tar,
                        backend=backend,
                        include_replay_buffer=not args.skip_replay_buffer_upload,
                    )
                    if packed_files:
                        remote_resume_tar = f'{DEFAULT_REMOTE_ROOT}/resume_{spec.name}.tar.gz'
                        print(
                            f'[colab_runner] Uploading resume state for {spec.name}: '
                            f'{len(packed_files)} files ({resume_tar.stat().st_size / 1e6:.2f} MB)...',
                            flush=True,
                        )
                        cli.upload(args.session, resume_tar, remote_resume_tar)
                        ext_out = cli.exec_python(
                            args.session,
                            f"""
import json, os, tarfile
rdir = {spec.remote_run_dir!r}
os.makedirs(rdir, exist_ok=True)
with tarfile.open({remote_resume_tar!r}, 'r:gz') as tf:
    tf.extractall(rdir)
cur = {{}}
for dp, _, fns in os.walk(rdir):
    for fn in fns:
        fp = os.path.join(dp, fn)
        rel = os.path.relpath(fp, rdir).replace(os.sep, '/')
        st = os.stat(fp)
        cur[rel] = [st.st_size, st.st_mtime_ns]
print('COLAB_JSON_RESULT:' + json.dumps({{'manifest': cur}}), flush=True)
""",
                            timeout_s=180.0,
                        )
                        ext_manifest = _extract_json_marker(ext_out).get('manifest', {})
                        manifests[spec.name] = {
                            k: (int(v[0]), int(v[1])) for k, v in ext_manifest.items()
                        }
                    else:
                        print(
                            f'[colab_runner] --resume specified for {spec.name}, but no local artifacts found; starting fresh.',
                            flush=True,
                        )

            for spec in specs:
                res_out = cli.exec_python(
                    args.session,
                    _build_remote_detach_code(spec, resume=args.resume),
                    timeout_s=60.0,
                )
                pid_info = _extract_json_marker(res_out)
                print(
                    f"[colab_runner] Started detached {backend} run {spec.name!r} "
                    f"(pid={pid_info['pid']}, local_dir={spec.local_dir})",
                    flush=True,
                )

        # Monitor & periodic incremental sync loop
        t_start = time.monotonic()
        max_seconds = float(args.max_hours) * 3600.0
        sync_interval = max(10.0, float(args.sync_interval))
        last_sync_t = t_start
        consecutive_errors = 0

        while not stop_requested:
            elapsed = time.monotonic() - t_start
            if elapsed >= max_seconds:
                print(
                    f'[colab_runner] Reached --max-hours ({args.max_hours}h) safety cutoff — '
                    'stopping cleanly before Colab 24h limit!',
                    flush=True,
                )
                break

            sleep_s = min(15.0, max(1.0, sync_interval - (time.monotonic() - last_sync_t)))
            time.sleep(sleep_s)
            if stop_requested:
                break

            if time.monotonic() - last_sync_t < sync_interval:
                continue

            last_sync_t = time.monotonic()
            try:
                status_out = cli.exec_python(
                    args.session,
                    _build_remote_status_code([s.name for s in specs], backend=backend),
                    timeout_s=60.0,
                )
                st = _extract_json_marker(status_out)
                consecutive_errors = 0

                any_alive = False
                for spec in specs:
                    rinfo = st['runs'].get(spec.name, {})
                    alive = bool(rinfo.get('alive', False))
                    any_alive = any_alive or alive
                    summary = rinfo.get('summary') or {}
                    it = summary.get('iter', '?')
                    es = summary.get('envsteps', None)
                    es_part = f' envsteps={es}' if es is not None else ''
                    merged, nbytes = sync_run_from_colab(
                        cli,
                        args.session,
                        spec.name,
                        spec.local_dir,
                        manifests[spec.name],
                        backend=backend,
                        include_replay_buffer=False,
                    )
                    print(
                        f"[{time.strftime('%H:%M:%S')} | +{(time.monotonic()-t_start)/60:.1f}m] "
                        f"{spec.name}: alive={alive} iter={it}{es_part} | "
                        f"synced {len(merged)} files ({nbytes / 1024:.1f} KiB) | "
                        f"CPU={st['cpu_pct']:.0f}% GPU=[{st['gpu']}]",
                        flush=True,
                    )

                if not any_alive:
                    print('[colab_runner] All remote runs have exited — proceeding to final sync & teardown.', flush=True)
                    break
            except Exception as exc:
                consecutive_errors += 1
                print(f'[colab_runner] Sync/status warning ({consecutive_errors}): {exc}', flush=True)
                if consecutive_errors >= 5:
                    print('[colab_runner] Too many consecutive communication failures — exiting monitor loop.', flush=True)
                    break

        if session_allocated and not args.keep_session:
            try:
                print('[colab_runner] Sending SIGTERM to remote runs for clean checkpoint flush...', flush=True)
                stop_out = cli.exec_python(
                    args.session,
                    _build_remote_graceful_stop_code([s.name for s in specs], wait_s=35.0),
                    timeout_s=90.0,
                )
                print(f'[colab_runner] Graceful stop result: {_extract_json_marker(stop_out)}', flush=True)
            except Exception as exc:
                print(f'[colab_runner] Warning during remote graceful stop: {exc}', flush=True)

            for spec in specs:
                try:
                    merged, nbytes = sync_run_from_colab(
                        cli,
                        args.session,
                        spec.name,
                        spec.local_dir,
                        manifests[spec.name],
                        backend=backend,
                        include_replay_buffer=args.sync_replay_buffer_on_exit,
                    )
                    print(
                        f'[colab_runner] Final sync for {spec.name}: '
                        f'{len(merged)} files ({nbytes / 1024:.1f} KiB) -> {spec.local_dir}',
                        flush=True,
                    )
                except Exception as exc:
                    print(f'[colab_runner] Warning during final sync for {spec.name}: {exc}', flush=True)

        return 0
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if session_allocated and not args.keep_session:
            print(f'[colab_runner] Stopping Colab session {args.session!r}...', flush=True)
            cli.stop_session(args.session)
            print(f'[colab_runner] Final Colab usage:\n{cli.usage()}', flush=True)


def cmd_status(args: argparse.Namespace) -> int:
    cli = ColabCLI(colab_bin=args.colab_bin)
    print(cli.usage(), flush=True)
    if args.run_name:
        out = cli.exec_python(
            args.session,
            _build_remote_status_code(args.run_name, backend=args.backend),
            timeout_s=60.0,
        )
        print(json.dumps(_extract_json_marker(out), indent=2), flush=True)
    else:
        print(cli.sessions(), flush=True)
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    cli = ColabCLI(colab_bin=args.colab_bin)
    local_dir = Path(args.local_dir).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    known = scan_sync_manifest(
        local_dir,
        backend=args.backend,
        include_replay_buffer=args.include_replay_buffer,
    )
    merged, nbytes = sync_run_from_colab(
        cli,
        args.session,
        args.run_name,
        local_dir,
        known,
        backend=args.backend,
        include_replay_buffer=args.include_replay_buffer,
    )
    print(f'[colab_runner] Synced {len(merged)} files ({nbytes / 1024:.1f} KiB) -> {local_dir}', flush=True)
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    cli = ColabCLI(colab_bin=args.colab_bin)
    if args.run_name:
        stop_out = cli.exec_python(
            args.session,
            _build_remote_graceful_stop_code([args.run_name], wait_s=35.0),
            timeout_s=90.0,
        )
        print(f'[colab_runner] Graceful stop: {_extract_json_marker(stop_out)}', flush=True)
        if args.local_dir:
            local_dir = Path(args.local_dir).expanduser().resolve()
            local_dir.mkdir(parents=True, exist_ok=True)
            known = scan_sync_manifest(
                local_dir,
                backend=args.backend,
                include_replay_buffer=args.include_replay_buffer,
            )
            merged, nbytes = sync_run_from_colab(
                cli,
                args.session,
                args.run_name,
                local_dir,
                known,
                backend=args.backend,
                include_replay_buffer=args.include_replay_buffer,
            )
            print(f'[colab_runner] Final sync: {len(merged)} files ({nbytes / 1024:.1f} KiB) -> {local_dir}', flush=True)
    cli.stop_session(args.session)
    print(cli.usage(), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='python3 -m galcon_bot_arena.colab_runner',
        description='Run LightZero or MiniZero Galcon jobs on Google Colab with incremental local sync & 24h recovery.',
    )
    p.add_argument('--colab-bin', default=DEFAULT_COLAB_BIN, help='Path to google-colab-cli executable.')
    sub = p.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='Provision Colab VM, launch 1-2 LightZero/MiniZero runs, sync periodically, and clean up.')
    p_run.add_argument('--backend', choices=VALID_BACKENDS, required=True, help='Training backend: lightzero or minizero.')
    p_run.add_argument('--session', required=True, help='Colab CLI session name (e.g. galcon-l4-1).')
    p_run.add_argument(
        '--gpu',
        default='L4',
        help="GPU type (default: 'L4' only; cost-efficient tier — avoid higher-tier fallbacks unless explicitly requested).",
    )
    p_run.add_argument('--high-mem', action='store_true', help='Request High-RAM shape (for CPU/T4/A100).')
    p_run.add_argument('--repo-dir', default=None, help='Local LightZero or MiniZero repo/worktree to upload (defaults by backend).')
    p_run.add_argument('--galcon-dir', default=str(default_galcon_dir()), help='Local galcon-bot-arena repo to upload.')
    p_run.add_argument(
        '--run',
        action='append',
        required=True,
        help=(
            'Repeatable key=value run spec. Required: name, config, local_dir. '
            'LightZero keys: cpu_actors, gpu_actors, actor_env_num, gpu_actor_env_num, max_rr, '
            'compile_mode, save_ckpt_every, publish_every, max_train_iter, min_transitions, seed, '
            'worker_threads, eval_mode, eval_min_iter_gap. '
            'MiniZero keys: end_iter, gpu_id, port, sp_batch, sp_threads, enable_elo, elo_gpu, '
            'elo_sims, elo_min_step_gap, extra_conf (use ; as : separator).'
        ),
    )
    p_run.add_argument('--resume', action='store_true', help='Upload existing local checkpoints/state and resume training.')
    p_run.add_argument('--skip-replay-buffer-upload', action='store_true', help='(LightZero) Skip uploading replay_buffer.pkl when resuming.')
    p_run.add_argument('--sync-interval', type=float, default=DEFAULT_SYNC_INTERVAL_S, help='Seconds between incremental syncs (default: 300).')
    p_run.add_argument('--max-hours', type=float, default=DEFAULT_MAX_HOURS, help='Max hours before graceful stop & final sync (default: 22.5).')
    p_run.add_argument('--sync-replay-buffer-on-exit', action='store_true', help='(LightZero) Also pull replay_buffer.pkl during final graceful sync.')
    p_run.add_argument('--keep-session', action='store_true', help='Leave the Colab VM running when monitor exits (warning: keeps burning CUs!).')

    p_st = sub.add_parser('status', help='Show remote Colab run status and Compute Unit usage.')
    p_st.add_argument('--backend', choices=VALID_BACKENDS, default='lightzero')
    p_st.add_argument('--session', required=True)
    p_st.add_argument('--run-name', action='append', default=[])

    p_sy = sub.add_parser('sync', help='Manually pull an incremental sync from a running Colab session.')
    p_sy.add_argument('--backend', choices=VALID_BACKENDS, required=True)
    p_sy.add_argument('--session', required=True)
    p_sy.add_argument('--run-name', required=True)
    p_sy.add_argument('--local-dir', required=True)
    p_sy.add_argument('--include-replay-buffer', action='store_true')

    p_stop = sub.add_parser('stop', help='Gracefully stop remote run, pull final sync, and terminate Colab VM.')
    p_stop.add_argument('--backend', choices=VALID_BACKENDS, default='lightzero')
    p_stop.add_argument('--session', required=True)
    p_stop.add_argument('--run-name', default=None)
    p_stop.add_argument('--local-dir', default=None)
    p_stop.add_argument('--include-replay-buffer', action='store_true')

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'run':
        return cmd_run(args)
    if args.command == 'status':
        return cmd_status(args)
    if args.command == 'sync':
        return cmd_sync(args)
    if args.command == 'stop':
        return cmd_stop(args)
    parser.error(f'Unknown command: {args.command}')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
