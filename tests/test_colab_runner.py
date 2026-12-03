"""Unit tests for ``galcon_bot_arena.colab_runner`` (LightZero & MiniZero backends)."""

import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from galcon_bot_arena.colab_runner import (
    ColabCLI,
    RunSpec,
    atomic_merge_tarball,
    build_remote_launch_command,
    compute_delta_files,
    package_repo_tarball,
    package_resume_tarball,
    parse_run_spec,
    scan_sync_manifest,
    should_sync_relpath,
    sync_run_from_colab,
)


def test_parse_run_spec_lightzero_and_minizero(tmp_path):
    lz_cfg = tmp_path / 'lz_cfg.py'
    lz_cfg.write_text('main_config = {}\n')
    lz_dir = tmp_path / 'lz_out'

    lz = parse_run_spec(
        f'name=lz_1,config={lz_cfg},local_dir={lz_dir},'
        'cpu_actors=3,gpu_actors=2,max_rr=0.038,compile_mode=reduce-overhead,'
        'save_ckpt_every=500,max_train_iter=20000,eval_mode=elo_ladder,seed=7',
        backend='lightzero',
    )
    assert lz.backend == 'lightzero'
    assert lz.cpu_actors == 3 and lz.gpu_actors == 2
    assert lz.max_replay_ratio == pytest.approx(0.038)
    assert lz.remote_config_path == '/content/configs/lz_1_config.py'

    mz_cfg = tmp_path / 'mz_cfg.cfg'
    mz_cfg.write_text('zero_start_iteration=1\n')
    mz_dir = tmp_path / 'mz_out'
    mz = parse_run_spec(
        f'name=mz_1,config={mz_cfg},local_dir={mz_dir},'
        'end_iter=500,gpu_id=0,port=9998,sp_batch=256,sp_threads=5,enable_elo=1,'
        'extra_conf=learner_num_thread=8;zero_replay_buffer=40',
        backend='minizero',
    )
    assert mz.backend == 'minizero'
    assert mz.end_iter == 500
    assert mz.port == 9998
    assert mz.sp_batch == 256 and mz.sp_threads == 5
    assert mz.enable_elo is True
    assert mz.extra_conf == 'learner_num_thread=8:zero_replay_buffer=40'
    assert mz.remote_config_path == '/content/configs/mz_1_config.cfg'


def test_parse_run_spec_rejects_bad_inputs():
    with pytest.raises(ValueError, match='missing required key'):
        parse_run_spec('name=a,config=/tmp/x.py')
    with pytest.raises(ValueError, match='alphanumeric'):
        parse_run_spec('name=../bad,config=/tmp/x.py,local_dir=/tmp/out')
    with pytest.raises(ValueError, match='Unsupported backend'):
        parse_run_spec('name=ok,config=/tmp/x.py,local_dir=/tmp/out', backend='other')


def test_should_sync_relpath_both_backends():
    # LightZero
    assert should_sync_relpath('ckpt/iteration_1000.pth.tar', backend='lightzero')
    assert should_sync_relpath('weights/latest_weights.pt', backend='lightzero')
    assert should_sync_relpath('elo_ladder/state.json', backend='lightzero')
    assert should_sync_relpath('log/learner/events.out.tfevents.123', backend='lightzero')
    assert not should_sync_relpath('segments/incoming/seg_0001.pkl', backend='lightzero')
    assert not should_sync_relpath('weights/.latest_weights.pt.tmp.123.abc', backend='lightzero')
    assert not should_sync_relpath('ckpt/replay_buffer.pkl', backend='lightzero', include_replay_buffer=False)
    assert should_sync_relpath('ckpt/replay_buffer.pkl', backend='lightzero', include_replay_buffer=True)

    # MiniZero
    assert should_sync_relpath('model/weight_iter_3000.pt', backend='minizero')
    assert should_sync_relpath('model/weight_iter_3000.pkl', backend='minizero')
    assert should_sync_relpath('sgf/1.sgf', backend='minizero')
    assert should_sync_relpath('Training.log', backend='minizero')
    assert should_sync_relpath('op.log', backend='minizero')
    assert should_sync_relpath('elo_ladder/state.json', backend='minizero')
    assert should_sync_relpath('log/learner/events.out.tfevents.1', backend='minizero')
    assert should_sync_relpath('tensorboard/events.out.tfevents.1', backend='minizero')
    assert should_sync_relpath('my_run.cfg', backend='minizero')
    assert not should_sync_relpath('model/.weight_iter_3000.pt.tmp.9', backend='minizero')
    assert not should_sync_relpath('unrelated/foo.bin', backend='minizero')


def test_manifest_delta_and_atomic_merge_both_backends(tmp_path):
    # MiniZero roundtrip
    mz_remote = tmp_path / 'mz_remote'
    mz_local = tmp_path / 'mz_local'
    (mz_remote / 'model').mkdir(parents=True)
    (mz_remote / 'sgf').mkdir(parents=True)
    (mz_remote / 'log' / 'learner').mkdir(parents=True)
    (mz_remote / 'model' / 'weight_iter_300.pt').write_bytes(b'pt300')
    (mz_remote / 'model' / 'weight_iter_300.pkl').write_bytes(b'pkl300')
    (mz_remote / 'sgf' / '1.sgf').write_text('(;GM[galcon])')
    (mz_remote / 'Training.log').write_text('iter 1\n')
    (mz_remote / 'mz_run.cfg').write_text('zero_start_iteration=1\n')

    m1 = scan_sync_manifest(mz_remote, backend='minizero')
    assert set(m1.keys()) == {
        'model/weight_iter_300.pt',
        'model/weight_iter_300.pkl',
        'sgf/1.sgf',
        'Training.log',
        'mz_run.cfg',
    }
    tar1 = tmp_path / 'mz_d1.tar.gz'
    with tarfile.open(tar1, 'w:gz') as tf:
        for rel in sorted(m1):
            tf.add(mz_remote / rel, arcname=rel)

    merged1 = atomic_merge_tarball(tar1, mz_local, backend='minizero')
    assert sorted(merged1) == sorted(m1.keys())
    assert (mz_local / 'model' / 'weight_iter_300.pt').read_bytes() == b'pt300'

    # Incremental update: new model + growing Training.log
    (mz_remote / 'model' / 'weight_iter_600.pt').write_bytes(b'pt600')
    (mz_remote / 'Training.log').write_text('iter 1\niter 2\n')
    m2 = scan_sync_manifest(mz_remote, backend='minizero')
    assert compute_delta_files(m2, m1) == ['Training.log', 'model/weight_iter_600.pt']


def test_atomic_merge_rejects_path_traversal(tmp_path):
    bad_tar = tmp_path / 'bad.tar.gz'
    payload = tmp_path / 'evil.txt'
    payload.write_text('nope')
    with tarfile.open(bad_tar, 'w:gz') as tf:
        tf.add(payload, arcname='../escaped.txt')

    with pytest.raises(ValueError, match='unsafe tar member'):
        atomic_merge_tarball(bad_tar, tmp_path / 'dest', backend='lightzero')


def test_package_resume_and_repo_tarballs(tmp_path):
    run_dir = tmp_path / 'run'
    (run_dir / 'ckpt').mkdir(parents=True)
    (run_dir / 'segments' / 'incoming').mkdir(parents=True)
    (run_dir / 'ckpt' / 'iteration_50.pth.tar').write_bytes(b'w50')
    (run_dir / 'ckpt' / 'replay_buffer.pkl').write_bytes(b'rb')
    (run_dir / 'segments' / 'incoming' / 's.pkl').write_bytes(b'ignore')

    out_tar = tmp_path / 'resume.tar.gz'
    packed = package_resume_tarball(run_dir, out_tar, backend='lightzero', include_replay_buffer=False)
    assert packed == ['ckpt/iteration_50.pth.tar']

    repo = tmp_path / 'repo'
    (repo / 'minizero' / 'learner').mkdir(parents=True)
    (repo / 'minizero' / 'learner' / 'data_loader.cpp').write_text('int x = 1;\n')
    (repo / 'data_sez').mkdir()
    (repo / 'data_sez' / 'huge.bin').write_bytes(b'big')
    (repo / 'build').mkdir()
    (repo / 'build' / 'big.o').write_bytes(b'obj')

    repo_tar = package_repo_tarball(repo, ['minizero', 'data_sez', 'build'], tmp_path / 'repo.tar.gz')
    with tarfile.open(repo_tar, 'r:gz') as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
    assert names == ['minizero/learner/data_loader.cpp']


def test_build_remote_launch_command_both_backends(tmp_path):
    lz = RunSpec(name='r1', config=tmp_path / 'c.py', local_dir=tmp_path / 'o1', backend='lightzero')
    argv, env, cwd = build_remote_launch_command(lz, resume=True)
    assert cwd == '/content/LightZero'
    assert env['PYTHONPATH'] == '/content/LightZero'
    assert '--resume' in argv and '--no-evaluator' in argv

    mz = RunSpec(
        name='m1',
        config=tmp_path / 'c.cfg',
        local_dir=tmp_path / 'o2',
        backend='minizero',
        end_iter=300,
        gpu_id='0',
        port=9998,
        sp_batch=256,
        sp_threads=5,
        enable_elo=True,
        extra_conf='learner_num_thread=8',
    )
    argv_m, env_m, cwd_m = build_remote_launch_command(mz, resume=True)
    assert cwd_m == '/content/MiniZero'
    assert argv_m == [
        '/bin/bash',
        '/content/MiniZero/scripts/train-galcon.sh',
        '/content/runs/m1',
        '300',
        '/content/configs/m1_config.cfg',
        '0',
        '9998',
        'learner_num_thread=8',
    ]
    assert env_m['RESUME'] == '1'
    assert env_m['ENABLE_ELO'] == '1'
    assert env_m['SP_BATCH'] == '256'
    assert env_m['SP_THREADS'] == '5'


def test_colab_cli_retries_and_fast_kill_on_hang(tmp_path):
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout='', stderr='RuntimeError: Connection was lost.')
        return subprocess.CompletedProcess(cmd, 0, stdout='COLAB_JSON_RESULT:{"ok": true}\n', stderr='')

    cli = ColabCLI(colab_bin='colab', runner=fake_run)
    out = cli.exec_python('sess1', 'print(1)', timeout_s=10.0, retries=2)
    assert 'COLAB_JSON_RESULT' in out and len(calls) == 2

    fake_done = tmp_path / 'fake_done.sh'
    fake_done.write_text('#!/usr/bin/env bash\ncat >/dev/null\necho \'COLAB_JSON_RESULT:{"ok": true}\'\nsleep 60\n')
    fake_done.chmod(0o755)
    assert 'COLAB_JSON_RESULT' in ColabCLI(colab_bin=str(fake_done)).exec_python('s', 'x=1', timeout_s=20.0, retries=1)

    fake_drop = tmp_path / 'fake_drop.sh'
    fake_drop.write_text('#!/usr/bin/env bash\ncat >/dev/null\necho "RuntimeError: Connection was lost." >&2\nsleep 60\n')
    fake_drop.chmod(0o755)
    with pytest.raises(RuntimeError, match='Connection was lost'):
        ColabCLI(colab_bin=str(fake_drop)).exec_python('s', 'x=1', timeout_s=20.0, retries=1)


def test_sync_run_from_colab_minizero_updates_manifest(tmp_path):
    src = tmp_path / 'fake_remote'
    (src / 'model').mkdir(parents=True)
    pt = src / 'model' / 'weight_iter_300.pt'
    pt.write_bytes(b'mz_pt_300')
    st = pt.stat()
    fake_tar = tmp_path / 'delta.tar.gz'
    with tarfile.open(fake_tar, 'w:gz') as tf:
        tf.add(pt, arcname='model/weight_iter_300.pt')

    def fake_run(cmd, **_kwargs):
        if cmd[1] == 'exec':
            payload = {
                'manifest': {'model/weight_iter_300.pt': [st.st_size, st.st_mtime_ns]},
                'packed': ['model/weight_iter_300.pt'],
                'tar_bytes': fake_tar.stat().st_size,
            }
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f'COLAB_JSON_RESULT:{json.dumps(payload)}\n', stderr=''
            )
        if cmd[1] == 'download':
            Path(cmd[5]).write_bytes(fake_tar.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout='Downloaded\n', stderr='')
        raise AssertionError(f'Unexpected cmd: {cmd}')

    cli = ColabCLI(colab_bin='colab', runner=fake_run)
    local_dir = tmp_path / 'local_mz'
    known = {}
    merged, nbytes = sync_run_from_colab(cli, 'sess1', 'mzrun', local_dir, known, backend='minizero')
    assert merged == ['model/weight_iter_300.pt']
    assert nbytes == fake_tar.stat().st_size
    assert (local_dir / 'model' / 'weight_iter_300.pt').read_bytes() == b'mz_pt_300'
    assert known['model/weight_iter_300.pt'] == (st.st_size, st.st_mtime_ns)
