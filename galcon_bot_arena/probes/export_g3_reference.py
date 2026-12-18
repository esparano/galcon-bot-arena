"""Export Phil's Go Galcon 3 reference physics traces and 5-run statistics.

Runs all scenarios in `verify_physics.DEFAULT_SCENARIOS` plus 7 dedicated G3
stress scenarios through `galcon_bot_arena/probes/g3_ref_probe/main.go` against
Phil's Go `galconai/sim` (`galcon`, `philgen`, `bot`, `game`).

Usage (from repo root, WSL2 or Windows):
    python -m galcon_bot_arena.probes.export_g3_reference
    python -m galcon_bot_arena.probes.export_g3_reference --oracle-check
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from galcon_bot_arena.probes.verify_physics import DEFAULT_SCENARIOS

DEFAULT_GALCONAI_SIM = Path(
    r"C:\Users\Evan\.gemini\antigravity\brain\7f0b53bf-58e2-4ccf-a4c8-3f9f69321ae0\scratch\galconai\sim"
)

G3_STRESS_SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "g3_slide_1ship_offset10",
        "description": "1 ship sliding around a 10u off-center large blocking planet",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 1},
            {"tag": "block", "owner": "N", "x": 220, "y": 170, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "g3_slide_1ship_offset20",
        "description": "1 ship sliding around a 20u off-center large blocking planet",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 1},
            {"tag": "block", "owner": "N", "x": 220, "y": 180, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "g3_slide_20ships_center",
        "description": "20 ships hitting dead-center large blocking planet",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 20},
            {"tag": "block", "owner": "N", "x": 220, "y": 160, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "g3_slide_60ships_offset10",
        "description": "60 ships grazing a 10u off-center large blocking planet",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 60},
            {"tag": "block", "owner": "N", "x": 220, "y": 170, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "g3_slide_slalom_2planets",
        "description": "30 ships slaloming past two staggered blocking planets",
        "duration": 13.0,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 60, "y": 160, "prod": 50, "ships": 30},
            {"tag": "n1", "owner": "N", "x": 180, "y": 150, "prod": 100, "ships": 500},
            {"tag": "n2", "owner": "N", "x": 290, "y": 172, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 400, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "g3_launch_settle_100",
        "description": "100-ship settled launch layout, unit count, spread radius, and arrival curve",
        "duration": 8.0,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 100, "ships": 100},
            {"tag": "dst", "owner": "N", "x": 320, "y": 160, "prod": 100, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "g3_exact_float_sends",
        "description": "Exact float send threshold (<1.0 refused, >=1.0 accepted, non-rounded)",
        "duration": 3.0,
        "planets": [
            {"tag": "a", "owner": "P1", "x": 80, "y": 70, "prod": 100, "ships": 10},
            {"tag": "b", "owner": "P1", "x": 80, "y": 135, "prod": 100, "ships": 1},
            {"tag": "c", "owner": "P1", "x": 80, "y": 200, "prod": 100, "ships": 1},
            {"tag": "sink", "owner": "N", "x": 380, "y": 160, "prod": 50, "ships": 500},
        ],
        "orders": [
            {"t": 0.45, "kind": "send", "from": "a", "to": "sink", "percent": 55},
            {"t": 0.45, "kind": "send", "from": "b", "to": "sink", "percent": 50},
            {"t": 0.45, "kind": "send", "from": "c", "to": "sink", "percent": 60},
        ],
    },
]


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def _resolve_galconai_sim(explicit: Optional[Path]) -> Path:
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("GALCONAI_SIM_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if os.name == "nt":
        candidates.append(DEFAULT_GALCONAI_SIM)
    else:
        candidates.append(Path(_win_to_wsl(DEFAULT_GALCONAI_SIM)))
    for cand in candidates:
        if (cand / "go.mod").is_file() and (cand / "galcon").is_dir():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate Phil's Go galconai/sim directory. "
        "Pass --galconai-sim <path> or set GALCONAI_SIM_DIR."
    )


def export_reference(
    *,
    galconai_sim: Optional[Path] = None,
    out_path: Optional[Path] = None,
    stats_out_path: Optional[Path] = None,
    runs: int = 5,
    sample_dt: float = 0.05,
    oracle_check: bool = False,
    go_bin: Optional[str] = None,
) -> Path:
    probes_dir = Path(__file__).resolve().parent
    main_go = probes_dir / "g3_ref_probe" / "main.go"
    if not main_go.is_file():
        raise FileNotFoundError(f"Missing Go probe source: {main_go}")

    if out_path is None:
        out_path = probes_dir / "traces" / "g3_phil_reference.json"
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if stats_out_path is None:
        stats_out_path = out_path.with_name("g3_phil_reference_stats.json")
    stats_out_path = stats_out_path.resolve()

    sim_dir = _resolve_galconai_sim(galconai_sim)
    scenarios = list(DEFAULT_SCENARIOS) + list(G3_STRESS_SCENARIOS)

    payload = {
        "sample_dt": sample_dt,
        "runs": runs,
        "scenarios": scenarios,
    }

    use_wsl = os.name == "nt" and shutil.which(go_bin or "go") is None

    with tempfile.TemporaryDirectory(prefix="g3_ref_probe_") as tmp:
        tmp_path = Path(tmp)
        shutil.copy2(main_go, tmp_path / "main.go")
        sim_ref = _win_to_wsl(sim_dir) if use_wsl else str(sim_dir).replace("\\", "/")
        (tmp_path / "go.mod").write_text(
            "module g3_ref_probe_runner\n\n"
            "go 1.25.0\n\n"
            "require github.com/philhassey/galconai/sim v0.0.0\n\n"
            f"replace github.com/philhassey/galconai/sim => {sim_ref}\n",
            encoding="utf-8",
        )
        # Copy go.sum if present so transitive module verification succeeds offline.
        sim_sum = sim_dir / "go.sum"
        if sim_sum.is_file():
            shutil.copy2(sim_sum, tmp_path / "go.sum")

        in_json = tmp_path / "input.json"
        in_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if use_wsl:
            wsl_tmp = _win_to_wsl(tmp_path)
            wsl_in = _win_to_wsl(in_json)
            wsl_out = _win_to_wsl(out_path)
            wsl_stats = _win_to_wsl(stats_out_path)
            go_exe = go_bin or "$HOME/.local/go/bin/go"
            extra_flags = "-oracle-check " if oracle_check else ""
            bash_cmd = (
                f"export PATH=\"$HOME/.local/go/bin:$PATH\" && "
                f"cd '{wsl_tmp}' && "
                f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                f"{go_exe} run . {extra_flags}-in '{wsl_in}' -out '{wsl_out}' -stats-out '{wsl_stats}'"
            )
            proc = subprocess.run(["wsl", "-e", "bash", "-c", bash_cmd], check=False)
        else:
            go_exe = go_bin or shutil.which("go") or str(Path.home() / ".local" / "go" / "bin" / "go")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            cmd = [
                go_exe,
                "run",
                ".",
                "-in",
                str(in_json),
                "-out",
                str(out_path),
                "-stats-out",
                str(stats_out_path),
            ]
            if oracle_check:
                cmd.insert(3, "-oracle-check")
            proc = subprocess.run(cmd, cwd=str(tmp_path), env=env, check=False)

        if proc.returncode != 0:
            raise RuntimeError(f"g3_ref_probe exited with code {proc.returncode}")

    print(f"Exported G3 Go reference trace ({len(scenarios)} scenarios) -> {out_path}")
    print(f"Exported {runs}-run Go reference stats -> {stats_out_path}")
    return out_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export Phil's Go Galcon 3 reference physics traces.")
    parser.add_argument("--galconai-sim", type=Path, help="Path to Phil's galconai/sim Go module.")
    parser.add_argument("--out", type=Path, help="Output JSON trace path.")
    parser.add_argument("--stats-out", type=Path, help="Output 5-run stats JSON path.")
    parser.add_argument("--runs", type=int, default=5, help="Number of Go runs per scenario for mean/std summary.")
    parser.add_argument("--sample-dt", type=float, default=0.05, help="Snapshot interval in seconds.")
    parser.add_argument("--oracle-check", action="store_true", help="Also print philgen seed=2 12p + pvp-predict trace.")
    parser.add_argument("--go-bin", type=str, help="Explicit Go binary path.")
    args = parser.parse_args(argv)

    export_reference(
        galconai_sim=args.galconai_sim,
        out_path=args.out,
        stats_out_path=args.stats_out,
        runs=args.runs,
        sample_dt=args.sample_dt,
        oracle_check=args.oracle_check,
        go_bin=args.go_bin,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
