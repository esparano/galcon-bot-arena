#!/usr/bin/env python3
"""Fixed-anchor Bradley-Terry calibration for adding new frozen bots to canonical ladders.

Reads and updates canonical ladder JSONs directly (avoiding ``EloLadder.from_dict()``'s
unconditional full-refit), strictly locking EVERY existing player's stored Elo rating
in ``fixed_elos`` so canonical ratings never drift by even 1e-12.

Plays duplicate-bridge matches (both seats per seed) against the top fast calibrated
anchor opponents plus intra-family H2H, solves new players jointly via
``fit_bradley_terry_elo_fixed_anchors``, and writes updated ladder JSONs atomically.

Usage (CPU-only, safe alongside active GPU training):
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python3 scripts/calibrate_fixed_anchor.py \\
            --bots gen8_7d_soup3_pure,gen8_7d_soup3_search,gen8_7d_soup3_mcts \\
            --seeds 8000..8019 --workers 6 --mcts-mirrors-search-above 20
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from galcon_bot_arena.arena import BotSpec, MatchOutcome, SimArena
from galcon_bot_arena.arena.sim_arena import _worker_play
from galcon_bot_arena.bots import get_bot_version, make_bot_spec
from galcon_bot_arena.cli import (
    _format_sim_config,
    _normalize_sim_config,
    _sim_config_to_arena_kwargs,
    parse_seeds,
)
from galcon_bot_arena.elo import MatchRecord, fit_bradley_terry_elo_fixed_anchors
from galcon_bot_arena.ladders import DEFAULT_LADDERS_DIR


def _make_named_spec(player_id: str, bot_type: str) -> BotSpec:
    spec = make_bot_spec(bot_type)
    return BotSpec(name=player_id, factory=spec.factory, kwargs=spec.kwargs)


def _is_slow_opponent(bot_type: str) -> bool:
    bt = bot_type.lower()
    if bt == "mcts" or bt.startswith("mcts:"):
        return True
    if bt.endswith("_mcts") or bt.endswith("_mcts50") or bt.endswith("_50ms") or bt.endswith("_beam"):
        return True
    return False


def select_fast_top_anchors_from_json(
    lad_dict: Dict[str, Any],
    *,
    exclude_ids: set[str],
    num_opponents: int = 5,
    explicit_opponents: Optional[Sequence[str]] = None,
) -> List[Tuple[str, str, float]]:
    """Return ``[(player_id, bot_type, stored_elo), ...]`` strictly from JSON estimates."""
    players = lad_dict.get("players", {})
    estimates = lad_dict.get("estimates", {})

    if explicit_opponents:
        out: List[Tuple[str, str, float]] = []
        for name in explicit_opponents:
            pid = name if name.startswith("bot:") else f"bot:{name}"
            if pid in exclude_ids:
                continue
            p = players.get(pid)
            est = estimates.get(pid)
            if isinstance(p, dict) and p.get("bot_type") and isinstance(est, dict) and est.get("elo") is not None:
                out.append((pid, str(p["bot_type"]), float(est["elo"])))
        if out:
            return out[:num_opponents]

    ranked: List[Tuple[float, str, str]] = []
    for pid, p in players.items():
        if pid in exclude_ids or not isinstance(p, dict):
            continue
        if not bool(p.get("active", True)) or p.get("kind") != "bot" or not p.get("bot_type"):
            continue
        est = estimates.get(pid)
        if not isinstance(est, dict) or est.get("elo") is None:
            continue
        elo_val = float(est["elo"])
        if not math.isfinite(elo_val):
            continue
        bt = str(p["bot_type"])
        if _is_slow_opponent(bt):
            continue
        ranked.append((elo_val, str(pid), bt))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [(pid, bt, elo_val) for elo_val, pid, bt in ranked[:num_opponents]]


def _pair_weight(name_a: str, name_b: str) -> int:
    def _w(s: str) -> int:
        sl = s.lower()
        if sl.endswith("_mcts50"):
            return 3
        if sl.endswith("_mcts") or sl.endswith("_beam") or sl == "bot:mcts":
            return 2
        if sl.endswith("_50ms"):
            return 1
        return 0

    return _w(name_a) + _w(name_b)


def _run_pairs_balanced(
    arena: SimArena,
    pairs: Sequence[Tuple[BotSpec, BotSpec]],
    seeds: Sequence[int],
    workers: int,
) -> List[MatchOutcome]:
    """LPT-scheduled, seed-sharded parallel runner with live per-pair progress."""
    seed_list = [int(s) for s in seeds]
    if not pairs or not seed_list:
        return []

    # Build chunked jobs ordered heaviest-first to avoid single-worker tail stragglers.
    indexed = list(enumerate(pairs))
    indexed.sort(key=lambda item: (-_pair_weight(item[1][0].name, item[1][1].name), item[0]))

    jobs: List[Tuple[int, BotSpec, BotSpec, Dict[str, Any]]] = []
    expected_chunks: Dict[int, int] = {}
    for pair_idx, (a, b) in indexed:
        w = _pair_weight(a.name, b.name)
        chunk_sz = 2 if (workers > 1 and w >= 2 and len(seed_list) > 2) else (4 if (workers > 1 and w == 1 and len(seed_list) > 4) else len(seed_list))
        n_chunks = 0
        for start in range(0, len(seed_list), chunk_sz):
            sub = seed_list[start : start + chunk_sz]
            if sub:
                jobs.append((pair_idx, a, b, dict(arena.sim_kwargs, seeds=sub)))
                n_chunks += 1
        expected_chunks[pair_idx] = n_chunks

    grouped: Dict[int, List[MatchOutcome]] = {i: [] for i in range(len(pairs))}
    completed_pairs = 0
    t0 = time.perf_counter()

    def _on_chunk(pair_idx: int, out: MatchOutcome) -> None:
        nonlocal completed_pairs
        grouped[pair_idx].append(out)
        if len(grouped[pair_idx]) == expected_chunks[pair_idx]:
            completed_pairs += 1
            wa = sum(p.wins_a for p in grouped[pair_idx])
            dr = sum(p.draws for p in grouped[pair_idx])
            la = sum(p.losses_a for p in grouped[pair_idx])
            a_name, b_name = pairs[pair_idx][0].name, pairs[pair_idx][1].name
            dt = time.perf_counter() - t0
            print(
                f"    [{completed_pairs:2d}/{len(pairs):2d} | {dt:6.1f}s] {a_name:28s} vs {b_name:24s}: {wa:2d}-{dr:2d}-{la:2d}",
                flush=True,
            )

    n_workers = max(1, min(int(workers), len(jobs)))
    if n_workers <= 1:
        for pair_idx, a, b, kw in jobs:
            _on_chunk(pair_idx, _worker_play((a, b, kw)))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            fut_to_idx = {pool.submit(_worker_play, (a, b, kw)): pair_idx for pair_idx, a, b, kw in jobs}
            for fut in as_completed(fut_to_idx):
                _on_chunk(fut_to_idx[fut], fut.result())

    merged: List[MatchOutcome] = []
    for i in range(len(pairs)):
        parts = grouped[i]
        wa = sum(p.wins_a for p in parts)
        dr = sum(p.draws for p in parts)
        la = sum(p.losses_a for p in parts)
        tot = max(1, wa + dr + la)
        avg_ticks = sum(p.avg_ticks * (p.wins_a + p.draws + p.losses_a) for p in parts) / tot
        ta: List[float] = []
        tb: List[float] = []
        for p in parts:
            ta.extend(p.times_a_ms)
            tb.extend(p.times_b_ms)
        merged.append(
            MatchOutcome(
                player_a=pairs[i][0].name,
                player_b=pairs[i][1].name,
                wins_a=wa,
                draws=dr,
                losses_a=la,
                avg_ticks=avg_ticks,
                times_a_ms=ta,
                times_b_ms=tb,
            )
        )
    return merged


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def calibrate_one_ladder(
    ladder_path: Path,
    bot_names: Sequence[str],
    seeds: Sequence[int],
    *,
    num_opponents: int,
    explicit_opponents: Optional[Sequence[str]],
    workers: int,
    mcts_mirrors_search_above: int,
    replace_existing: bool,
    append_existing: bool = False,
    dry_run: bool,
) -> Dict[str, Tuple[float, float, int, int, int]]:
    data = json.loads(ladder_path.read_text(encoding="utf-8"))
    lad = data["ladder"]
    sim_cfg = _normalize_sim_config(data.get("sim_config", {}))
    sim_kw = _sim_config_to_arena_kwargs(sim_cfg)
    n_planets = int(sim_cfg["num_planets"])

    cand_pids = [f"bot:{b}" for b in bot_names]
    cand_set = set(cand_pids)

    if replace_existing and append_existing:
        raise ValueError("Cannot pass both --replace and --append")

    prior_cand_records: List[MatchRecord] = []
    if replace_existing:
        lad["matches"] = [
            m for m in lad.get("matches", [])
            if m.get("player_a") not in cand_set and m.get("player_b") not in cand_set
        ]
        for pid in cand_pids:
            lad.get("estimates", {}).pop(pid, None)
    elif append_existing:
        prior_cand_records = [
            MatchRecord.from_dict(m)
            for m in lad.get("matches", [])
            if m.get("player_a") in cand_set or m.get("player_b") in cand_set
        ]
    else:
        already = [pid for pid in cand_pids if pid in lad.get("estimates", {})]
        if already:
            raise ValueError(
                f"{ladder_path.name} already has estimates for {already}. Pass --replace or --append."
            )

    # Strictly freeze EVERY existing player's canonical Elo from JSON estimates (zero drift).
    orig_estimates: Dict[str, Dict[str, Any]] = {
        pid: dict(est) for pid, est in lad.get("estimates", {}).items() if pid not in cand_set
    }
    fixed_elos: Dict[str, float] = {
        pid: float(est["elo"])
        for pid, est in orig_estimates.items()
        if est.get("elo") is not None and math.isfinite(float(est["elo"]))
    }

    opp_entries = select_fast_top_anchors_from_json(
        lad,
        exclude_ids=cand_set,
        num_opponents=num_opponents,
        explicit_opponents=explicit_opponents,
    )
    if not opp_entries:
        raise RuntimeError(f"No fixed-anchor opponents found in {ladder_path.name}")

    mirror_mcts_pid: Optional[str] = None
    mirror_search_pid: Optional[str] = None
    if mcts_mirrors_search_above > 0 and n_planets > mcts_mirrors_search_above:
        search_bots = [b for b in bot_names if b.endswith("_search")]
        mcts_bots = [b for b in bot_names if b.endswith("_mcts")]
        if len(search_bots) == 1 and len(mcts_bots) == 1:
            if search_bots[0].removesuffix("_search") == mcts_bots[0].removesuffix("_mcts"):
                mirror_search_pid = f"bot:{search_bots[0]}"
                mirror_mcts_pid = f"bot:{mcts_bots[0]}"

    active_run_bots = [b for b in bot_names if f"bot:{b}" != mirror_mcts_pid]
    cand_specs = {f"bot:{b}": _make_named_spec(f"bot:{b}", b) for b in active_run_bots}
    opp_specs = {pid: _make_named_spec(pid, bt) for pid, bt, _ in opp_entries}

    pairs: List[Tuple[BotSpec, BotSpec]] = []
    for b in active_run_bots:
        cpid = f"bot:{b}"
        for op_pid, _, _ in opp_entries:
            pairs.append((cand_specs[cpid], opp_specs[op_pid]))
    for b1, b2 in itertools.combinations(active_run_bots, 2):
        pairs.append((cand_specs[f"bot:{b1}"], cand_specs[f"bot:{b2}"]))

    opp_summary = ", ".join(f"{pid}({elo:.1f})" for pid, _, elo in opp_entries)
    total_games = len(pairs) * len(seeds) * 2
    print(f"\n=== Calibrating {ladder_path.name} [{_format_sim_config(sim_cfg)}] ===", flush=True)
    print(f"  Candidates : {', '.join(cand_pids)}", flush=True)
    if mirror_mcts_pid:
        print(f"  Mirror     : {mirror_mcts_pid} == {mirror_search_pid} (num_planets={n_planets} > {mcts_mirrors_search_above})", flush=True)
    print(f"  Anchors    : {opp_summary}", flush=True)
    print(f"  Matches    : {len(pairs)} pairs x {len(seeds)} seeds x 2 seats = {total_games} games (workers={workers})", flush=True)

    t0 = time.perf_counter()
    arena = SimArena(**sim_kw, max_workers=workers)
    outcomes = _run_pairs_balanced(arena, pairs, seeds=list(seeds), workers=workers)
    elapsed = time.perf_counter() - t0

    now_ts = time.time()
    meta = {"seeds": [int(seeds[0]), int(seeds[-1])], "n_seeds": len(seeds), "kind": "calibrate_fixed_anchor"}
    new_records: List[MatchRecord] = []
    outcome_by_pair: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    for o in outcomes:
        rec = MatchRecord(
            player_a=o.player_a,
            player_b=o.player_b,
            wins_a=int(o.wins_a),
            draws=int(o.draws),
            losses_a=int(o.losses_a),
            timestamp=now_ts,
            metadata=dict(meta),
        )
        new_records.append(rec)
        outcome_by_pair[(o.player_a, o.player_b)] = (int(o.wins_a), int(o.draws), int(o.losses_a))
        print(f"    {o.player_a:28s} vs {o.player_b:24s}: {o.wins_a:2d}-{o.draws:2d}-{o.losses_a:2d}", flush=True)

    if mirror_mcts_pid and mirror_search_pid:
        for op_pid, _, _ in opp_entries:
            w, d, l = outcome_by_pair[(mirror_search_pid, op_pid)]
            new_records.append(
                MatchRecord(
                    player_a=mirror_mcts_pid,
                    player_b=op_pid,
                    wins_a=w,
                    draws=d,
                    losses_a=l,
                    timestamp=now_ts,
                    metadata=dict(meta),
                )
            )
        for b in active_run_bots:
            cpid = f"bot:{b}"
            if cpid == mirror_search_pid:
                continue
            if (cpid, mirror_search_pid) in outcome_by_pair:
                w, d, l = outcome_by_pair[(cpid, mirror_search_pid)]
                new_records.append(
                    MatchRecord(
                        player_a=cpid,
                        player_b=mirror_mcts_pid,
                        wins_a=w,
                        draws=d,
                        losses_a=l,
                        timestamp=now_ts,
                        metadata=dict(meta),
                    )
                )
            elif (mirror_search_pid, cpid) in outcome_by_pair:
                w, d, l = outcome_by_pair[(mirror_search_pid, cpid)]
                new_records.append(
                    MatchRecord(
                        player_a=mirror_mcts_pid,
                        player_b=cpid,
                        wins_a=w,
                        draws=d,
                        losses_a=l,
                        timestamp=now_ts,
                        metadata=dict(meta),
                    )
                )
        n_half = len(seeds)
        new_records.append(
            MatchRecord(
                player_a=mirror_search_pid,
                player_b=mirror_mcts_pid,
                wins_a=n_half,
                draws=0,
                losses_a=n_half,
                timestamp=now_ts,
                metadata=dict(meta),
            )
        )

    # Fit ONLY the new candidates jointly against strictly locked canonical fixed_elos.
    all_pids = list(lad["players"].keys()) + [pid for pid in cand_pids if pid not in lad["players"]]
    fit_records = prior_cand_records + new_records
    fitted = fit_bradley_terry_elo_fixed_anchors(
        player_ids=all_pids,
        matches=fit_records,
        fixed_elos=fixed_elos,
        anchor_id=str(lad.get("anchor_id", "bot:random")),
        anchor_elo=float(lad.get("anchor_elo", 0.0)),
        prior_draws=float(lad.get("prior_draws", 0.1)),
        l2_reg=float(lad.get("l2_reg", 1e-4)),
    )

    anchor_bot_types = list(lad.get("anchor_bot_types", []))
    for b in bot_names:
        pid = f"bot:{b}"
        if b not in anchor_bot_types:
            anchor_bot_types.append(b)
        ver = get_bot_version(b) or None
        lad["players"][pid] = {
            "player_id": pid,
            "kind": "bot",
            "ckpt_path": None,
            "config_path": None,
            "bot_type": b,
            "train_iter": None,
            "envstep": None,
            "is_anchor": False,
            "active": True,
            "created_at": now_ts,
            "version": ver,
        }
    lad["anchor_bot_types"] = anchor_bot_types

    for rec in new_records:
        lad["matches"].append(rec.to_dict())

    summary: Dict[str, Tuple[float, float, int, int, int]] = {}
    for pid in cand_pids:
        est = fitted[pid]
        lad["estimates"][pid] = est.to_dict()
        summary[pid] = (float(est.elo), float(est.elo_std), int(est.wins), int(est.draws), int(est.losses))

    # Recompute best_elo / best_player_id cleanly across all active estimates
    best_pid = None
    best_val = -math.inf
    for pid, est_dict in lad.get("estimates", {}).items():
        if isinstance(est_dict, dict) and est_dict.get("elo") is not None:
            v = float(est_dict["elo"])
            if math.isfinite(v) and v > best_val:
                best_val = v
                best_pid = pid
    if best_pid is not None:
        lad["best_elo"] = best_val
        lad["best_player_id"] = best_pid

    # Keep external checkpoint records (used by MiniZero TensorBoard elo_ladder_galcon.py) in sync
    for cp in data.get("checkpoints", []):
        if not isinstance(cp, dict):
            continue
        cp_pid = str(cp.get("player_id", ""))
        bot_pid = cp_pid if cp_pid.startswith("bot:") else f"bot:{cp_pid}"
        if bot_pid in summary:
            elo, std, _w, _d, _l = summary[bot_pid]
            cp["elo"] = round(elo, 2)
            cp["elo_std"] = round(std, 2)

    # Strict zero-drift invariant check
    for pid, old_est in orig_estimates.items():
        assert lad["estimates"][pid] == old_est, f"Anchor drift detected for {pid}!"

    print(f"  Completed in {elapsed:.1f}s — Fixed-Anchor BT Results (zero drift on {len(orig_estimates)} anchors):", flush=True)
    for pid in cand_pids:
        elo, std, w, d, l = summary[pid]
        print(f"    {pid:28s}: {elo:7.1f} +/- {std:4.1f} Elo ({w}-{d}-{l})", flush=True)

    if not dry_run:
        atomic_write_json(ladder_path, data)
        print(f"  Saved atomically to {ladder_path}", flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Fixed-anchor BT calibration across canonical redirect ladders.")
    p.add_argument("--bots", required=True, help="Comma-separated registered bot names to calibrate jointly.")
    p.add_argument("--ladders", default="", help="Comma-separated ladder JSON paths (default: all <=max-planets *_redir.json).")
    p.add_argument("--max-planets", type=int, default=32, help="Max planet count when auto-discovering redirect ladders (default: 32).")
    p.add_argument("--opponents", default="", help="Optional comma-separated explicit anchor opponent bot names.")
    p.add_argument("--num-opponents", type=int, default=5, help="Number of top fast fixed-anchor opponents (default: 5).")
    p.add_argument("--seeds", default="8000..8019", help="Seed range (default: 8000..8019 = 40 games/pair).")
    p.add_argument("--workers", type=int, default=6, help="Max worker processes (default: 6).")
    p.add_argument(
        "--mcts-mirrors-search-above",
        type=int,
        default=20,
        help="Mirror *_mcts outcomes from *_search on ladders with >N planets (default: 20; 0 to disable).",
    )
    p.add_argument("--replace", action="store_true", help="Replace existing matches/estimates for --bots if already present.")
    p.add_argument("--append", action="store_true", help="Append new seed matches to existing --bots matches and refit jointly.")
    p.add_argument("--dry-run", action="store_true", help="Run calibration without saving ladder JSONs.")
    args = p.parse_args()

    bot_names = [b.strip() for b in args.bots.split(",") if b.strip()]
    seeds = parse_seeds(args.seeds)
    explicit_opps = [o.strip() for o in args.opponents.split(",") if o.strip()] or None

    if args.ladders.strip():
        ladder_paths = [Path(x.strip()).resolve() for x in args.ladders.split(",") if x.strip()]
    else:
        ladder_paths = []
        for lp in sorted(DEFAULT_LADDERS_DIR.glob("*_redir.json")):
            raw = json.loads(lp.read_text(encoding="utf-8"))
            cfg = _normalize_sim_config(raw.get("sim_config", {}))
            if int(cfg["num_planets"]) <= int(args.max_planets):
                ladder_paths.append(lp)

    if not ladder_paths:
        raise SystemExit("No matching ladder JSON files found.")

    all_results: Dict[str, Dict[str, Tuple[float, float, int, int, int]]] = {}
    for lp in ladder_paths:
        all_results[lp.name] = calibrate_one_ladder(
            lp,
            bot_names,
            seeds,
            num_opponents=int(args.num_opponents),
            explicit_opponents=explicit_opps,
            workers=int(args.workers),
            mcts_mirrors_search_above=int(args.mcts_mirrors_search_above),
            replace_existing=bool(args.replace),
            append_existing=bool(args.append),
            dry_run=bool(args.dry_run),
        )

    print("\n=== Summary Table ===", flush=True)
    header = f"{'Ladder':48s} | " + " | ".join(f"{b:22s}" for b in bot_names)
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for lname, res in all_results.items():
        cells = [f"{res[f'bot:{b}'][0]:7.1f} +/- {res[f'bot:{b}'][1]:4.1f}" for b in bot_names]
        print(f"{lname:48s} | " + " | ".join(f"{c:22s}" for c in cells), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
