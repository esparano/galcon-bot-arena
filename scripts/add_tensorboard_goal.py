#!/usr/bin/env python3
"""Create/update a flat Elo GOAL reference line on MiniZero TensorBoard.

Matches the exact scalar layout used by existing WaffleNN GOAL benchmarks
(e.g. ``/home/evan/minizero_runs/ref_20p_wafflenn_av1_s5/log/elo_evaluator/``):
  - ``elo_iter/rating``: steps ``0..250000`` (step ``10000``)
  - ``elo_step/rating``: steps ``0..35000000`` (step ``1000000``)

Optionally registers (or updates) the run via ``start_tensorboard.sh --add``
so ``tensorboard_runs.spec`` is updated atomically without clobbering other runs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_TB_SCRIPT = Path(
    "/mnt/c/Users/Evan/.gemini/config/skills/minizero-sp-cluster/scripts/start_tensorboard.sh"
)
DEFAULT_20P_LADDER = (
    Path(__file__).resolve().parents[1]
    / "ladders"
    / "g2_542x361_20p_sym_ns0-35_np15-100_t240_redir.json"
)


def _lookup_ladder_elo(ladder_path: Path, bot_id: str) -> float:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from galcon_bot_arena.ladders import load_canonical_ladder

    fixed = load_canonical_ladder(ladder_path).fixed_elos()
    key = bot_id if bot_id.startswith("bot:") else f"bot:{bot_id}"
    for candidate in (key, bot_id):
        if candidate in fixed:
            return float(fixed[candidate])
    raise KeyError(f"Player {key!r} not found in {ladder_path}")


def write_goal_events(
    *,
    name: str,
    elo: float,
    runs_dir: Path,
    iter_max: int = 250000,
    iter_step: int = 10000,
    step_max: int = 35000000,
    step_step: int = 1000000,
) -> Path:
    from torch.utils.tensorboard import SummaryWriter

    log_root = runs_dir / f"ref_20p_{name}" / "log"
    eval_dir = log_root / "elo_evaluator"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for old in eval_dir.glob("events.out.tfevents.*"):
        old.unlink()

    writer = SummaryWriter(log_dir=str(eval_dir))
    try:
        for it in range(0, iter_max + 1, iter_step):
            writer.add_scalar("elo_iter/rating", float(elo), global_step=it)
        for st in range(0, step_max + 1, step_step):
            writer.add_scalar("elo_step/rating", float(elo), global_step=st)
        writer.flush()
    finally:
        writer.close()
    return log_root


def main() -> int:
    ap = argparse.ArgumentParser(description="Add/update a flat Elo GOAL benchmark on MiniZero TensorBoard.")
    ap.add_argument("--name", required=True, help="Short slug for ref_20p_<name> directory (e.g. hydra_8_7d_pure)")
    ap.add_argument("--label", default="", help="TensorBoard display label (default: GOAL_<name>_<roundElo>Elo)")
    ap.add_argument("--elo", type=float, default=None, help="Explicit Elo value (overrides --ladder/--bot)")
    ap.add_argument("--ladder", type=Path, default=DEFAULT_20P_LADDER, help="Ladder JSON to look up --bot rating")
    ap.add_argument("--bot", default="", help="Bot id to read from --ladder (e.g. bot:gen8_7d_soup3_pure)")
    ap.add_argument("--runs-dir", type=Path, default=Path("/home/evan/minizero_runs"))
    ap.add_argument("--iter-max", type=int, default=250000)
    ap.add_argument("--iter-step", type=int, default=10000)
    ap.add_argument("--step-max", type=int, default=35000000)
    ap.add_argument("--step-step", type=int, default=1000000)
    ap.add_argument("--register", action="store_true", help="Register via start_tensorboard.sh --add")
    ap.add_argument("--no-restart", action="store_true", help="Pass --no-restart to start_tensorboard.sh")
    ap.add_argument("--tb-script", type=Path, default=DEFAULT_TB_SCRIPT)
    args = ap.parse_args()

    if args.elo is not None:
        elo = float(args.elo)
    elif args.bot:
        elo = _lookup_ladder_elo(args.ladder, args.bot)
    else:
        ap.error("Provide either --elo <value> or --bot <id> (with --ladder)")
        return 2

    label = args.label.strip() or f"GOAL_{args.name}_{int(round(elo))}Elo"
    log_root = write_goal_events(
        name=args.name,
        elo=elo,
        runs_dir=args.runs_dir,
        iter_max=args.iter_max,
        iter_step=args.iter_step,
        step_max=args.step_max,
        step_step=args.step_step,
    )
    print(f"Wrote GOAL scalar events: label={label} elo={elo:.2f} log_root={log_root}")

    if args.register:
        cmd = ["bash", str(args.tb_script), "--add", f"{label}:{log_root}"]
        if args.no_restart:
            cmd.append("--no-restart")
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
