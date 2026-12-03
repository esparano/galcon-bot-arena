"""Pooled Multi-Map Promotion Gate for HiveMind (1/3 Incumbent + 2/3 Top-4 C++ Field).

Evaluates a candidate against a 5-bot pool on 50% 16p (480x320) + 50% 26p (g2_botwar, 618x412)
using exact Common Random Numbers (CRN) paired seeds:
  - incumbent: weight 1/3 (direct paired H2H mirror; incumbent self-baseline = 0.50)
  - waffleopt, waffle, sparky, sparkyn: weight 1/6 each (2/3 total), where BOTH Candidate
    and Incumbent play the exact same paired seeds (both sides swapped) against each bot.

Pool Elo gain (Delta Elo) is computed via exact Joint Weighted Bradley-Terry (Logistic) MLE
with deterministic stratified paired-seed bootstrap (B=2000) for exact 95% confidence intervals.

Standalone & worktree-portable: resolves the repo root automatically from ``__file__`` and
enforces single-threaded BLAS/OpenMP inside every worker process.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Enforce single-threaded BLAS/OpenMP before importing NumPy.
for _env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env] = "1"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ELO_SCALE = 400.0 / math.log(10.0)
DEFAULT_CPP_POOL: Tuple[str, ...] = ("waffleopt", "waffle", "sparky", "sparkyn")
DEFAULT_INCUMBENT_WEIGHT: float = 1.0 / 3.0
PLANET_COUNTS: Tuple[int, ...] = (16, 18, 20, 22, 24)
MAP_SCHEDULE_16P_26P: Tuple[Tuple[int, Optional[Union[bool, str]]], ...] = (
    (16, None),
    (26, "g2_botwar"),
)


def play_single_game(
    bot_p1: Any,
    bot_p2: Any,
    *,
    seed: int,
    allow_redirect: bool,
    num_planets: Optional[int] = None,
    auto_size: Optional[Union[bool, str]] = None,
    map_schedule: Optional[Sequence[Tuple[int, Optional[Union[bool, str]]]]] = None,
) -> Tuple[float, float, int]:
    """Play 1 game. Returns ``(score_p1 in {0, 0.5, 1}, ship_margin_p1 in [-1, 1], ticks)``."""
    from galcon_bot_arena.sim import GalconSim, generate_galcon_map

    if map_schedule is not None and len(map_schedule) > 0:
        np_cnt, a_sz = map_schedule[seed % len(map_schedule)]
    else:
        np_cnt = num_planets if num_planets is not None else PLANET_COUNTS[seed % len(PLANET_COUNTS)]
        a_sz = auto_size
    sim = GalconSim(
        generate_galcon_map(seed=seed, num_planets=np_cnt, auto_size=a_sz),
        [],
        allow_redirect=allow_redirect,
        use_cpp=True,
    )
    bot_p1.reset()
    bot_p2.reset()
    while not sim.done and sim.tick < sim.max_ticks:
        o1 = bot_p1.act(sim, 1)
        o2 = bot_p2.act(sim, 2)
        sim.step({1: o1, 2: o2})
    w = sim.winner()
    score = 1.0 if w == 1 else (0.0 if w == 2 else 0.5)
    s1 = float(sim.total_ships(1))
    s2 = float(sim.total_ships(2))
    margin = (s1 - s2) / max(1.0, s1 + s2)
    return score, margin, int(sim.tick)


def _bt_cand_expected_vec(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Given m = p_inc + p_cand in [0, 2] and k = exp(delta), solve
    sigmoid(a) + sigmoid(a + delta) = m for u = exp(a) > 0 and return sigmoid(a + delta).
    """
    m = np.asarray(m, dtype=np.float64)
    k = np.broadcast_to(np.asarray(k, dtype=np.float64), m.shape)
    out = np.empty_like(m, dtype=np.float64)
    low = m <= 1e-12
    high = m >= 2.0 - 1e-12
    mid = ~(low | high)
    out[low] = 0.0
    out[high] = 1.0
    if np.any(mid):
        mm = m[mid]
        kk = k[mid]
        A = kk * (2.0 - mm)
        B = (1.0 + kk) * (1.0 - mm)
        disc = np.sqrt(B * B + 4.0 * A * mm)
        u = np.where(B >= 0.0, (2.0 * mm) / (B + disc), (-B + disc) / (2.0 * A))
        ku = kk * u
        out[mid] = ku / (1.0 + ku)
    return out


def solve_pooled_bt_delta_vec(
    p_mirror: np.ndarray,
    p_cand_cpp: np.ndarray,
    p_inc_cpp: np.ndarray,
    incumbent_weight: float = DEFAULT_INCUMBENT_WEIGHT,
    n_iter: int = 55,
) -> np.ndarray:
    """Vectorized Joint Weighted Bradley-Terry MLE solver for log-odds shift ``delta``."""
    p_m = np.asarray(p_mirror, dtype=np.float64)
    p_c = np.asarray(p_cand_cpp, dtype=np.float64)
    p_i = np.asarray(p_inc_cpp, dtype=np.float64)
    scalar = p_m.ndim == 0
    if scalar:
        p_m = p_m[None]
        p_c = p_c[None, :]
        p_i = p_i[None, :]

    B, K = p_c.shape
    w_inc = float(incumbent_weight)
    w_cpp = (1.0 - w_inc) / max(1, K)
    m_sum = p_c + p_i

    lo = np.full(B, -12.0, dtype=np.float64)
    hi = np.full(B, 12.0, dtype=np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        k = np.exp(mid)
        sig_m = k / (1.0 + k)
        sig_c = _bt_cand_expected_vec(m_sum, k[:, None])
        g = w_inc * (p_m - sig_m) + (2.0 * w_cpp) * np.sum(p_c - sig_c, axis=1)
        lo = np.where(g > 0.0, mid, lo)
        hi = np.where(g > 0.0, hi, mid)

    delta = 0.5 * (lo + hi)
    return delta[0] if scalar else delta


def solve_pooled_bt_elo(
    p_mirror: float,
    p_cand_cpp: Sequence[float],
    p_inc_cpp: Sequence[float],
    incumbent_weight: float = DEFAULT_INCUMBENT_WEIGHT,
) -> float:
    """Scalar convenience wrapper returning exact Joint Weighted Bradley-Terry Delta Elo."""
    d = solve_pooled_bt_delta_vec(
        np.array(p_mirror, dtype=np.float64),
        np.array(p_cand_cpp, dtype=np.float64),
        np.array(p_inc_cpp, dtype=np.float64),
        incumbent_weight=incumbent_weight,
    )
    return float(ELO_SCALE * float(d))


def compute_pooled_bt_stats(
    mirror_scores: Sequence[float],
    cand_cpp_scores: Dict[str, Sequence[float]],
    inc_cpp_scores: Dict[str, Sequence[float]],
    *,
    cpp_pool: Sequence[str] = DEFAULT_CPP_POOL,
    incumbent_weight: float = DEFAULT_INCUMBENT_WEIGHT,
    strata: Optional[Sequence[int]] = None,
    n_bootstrap: int = 2000,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact Pooled BT Delta Elo + stratified paired-seed bootstrap 95% CI."""
    m_arr = np.asarray(mirror_scores, dtype=np.float64)
    n = len(m_arr)
    if n == 0:
        raise ValueError("Cannot compute pooled stats on empty seed list.")
    K = len(cpp_pool)
    c_mat = np.column_stack([np.asarray(cand_cpp_scores[o], dtype=np.float64) for o in cpp_pool])
    i_mat = np.column_stack([np.asarray(inc_cpp_scores[o], dtype=np.float64) for o in cpp_pool])
    assert c_mat.shape == (n, K) and i_mat.shape == (n, K)

    p_m = float(np.mean(m_arr))
    p_c = np.mean(c_mat, axis=0)
    p_i = np.mean(i_mat, axis=0)

    point_elo = solve_pooled_bt_elo(p_m, p_c, p_i, incumbent_weight=incumbent_weight)
    cpp_only_elo = solve_pooled_bt_elo(0.5, p_c, p_i, incumbent_weight=0.0)

    rng = np.random.default_rng(rng_seed)
    if strata is not None:
        st = np.asarray(strata, dtype=np.int64)
        uniq = np.unique(st)
        idx_parts = []
        for u in uniq:
            u_idx = np.flatnonzero(st == u)
            idx_parts.append(rng.choice(u_idx, size=(n_bootstrap, len(u_idx)), replace=True))
        boot_idx = np.concatenate(idx_parts, axis=1)
    else:
        boot_idx = rng.integers(0, n, size=(n_bootstrap, n))

    bm = np.mean(m_arr[boot_idx], axis=1)
    bc = np.mean(c_mat[boot_idx], axis=1)
    bi = np.mean(i_mat[boot_idx], axis=1)

    boot_elos = ELO_SCALE * solve_pooled_bt_delta_vec(
        bm, bc, bi, incumbent_weight=incumbent_weight
    )
    lo95 = float(np.percentile(boot_elos, 2.5))
    hi95 = float(np.percentile(boot_elos, 97.5))
    hw = 0.5 * (hi95 - lo95)

    cpp_boot_elos = ELO_SCALE * solve_pooled_bt_delta_vec(
        np.full(n_bootstrap, 0.5), bc, bi, incumbent_weight=0.0
    )
    cpp_lo95 = float(np.percentile(cpp_boot_elos, 2.5))
    cpp_hi95 = float(np.percentile(cpp_boot_elos, 97.5))

    se_m = float(np.std(m_arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    def _wr_elo(wr: float) -> float:
        wr_c = min(max(wr, 1e-6), 1.0 - 1e-6)
        return float(ELO_SCALE * math.log(wr_c / (1.0 - wr_c)))

    m_elo = _wr_elo(p_m)
    m_lo95 = _wr_elo(p_m - 1.96 * se_m)
    m_hi95 = _wr_elo(p_m + 1.96 * se_m)
    m_hw = 0.5 * (m_hi95 - m_lo95)

    w_inc = float(incumbent_weight)
    w_cpp = (1.0 - w_inc) / max(1, K)
    cand_pool_wr = w_inc * p_m + w_cpp * float(np.sum(p_c))
    inc_pool_wr = w_inc * 0.5 + w_cpp * float(np.sum(p_i))

    by_cpp = {}
    for j, opp in enumerate(cpp_pool):
        diff = c_mat[:, j] - i_mat[:, j]
        se_d = float(np.std(diff, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        by_cpp[opp] = {
            "cand_wr": round(float(p_c[j]), 5),
            "inc_wr": round(float(p_i[j]), 5),
            "delta_wr": round(float(p_c[j] - p_i[j]), 5),
            "se_delta_wr": round(se_d, 5),
            "cand_bt_elo_vs_inc": round(
                solve_pooled_bt_elo(0.5, [float(p_c[j])], [float(p_i[j])], incumbent_weight=0.0), 2
            ),
        }

    return {
        "pairs_per_opp": int(n),
        "cand_games_total": int(n * 2 * (1 + K)),
        "incumbent_weight": round(w_inc, 6),
        "cpp_pool": list(cpp_pool),
        "elo_diff": round(point_elo, 2),
        "elo_low95": round(lo95, 2),
        "elo_high95": round(hi95, 2),
        "ci95_half_width": round(hw, 2),
        "cand_pool_wr": round(cand_pool_wr, 5),
        "inc_pool_wr": round(inc_pool_wr, 5),
        "delta_pool_wr": round(cand_pool_wr - inc_pool_wr, 5),
        "mirror_vs_incumbent": {
            "pairs": int(n),
            "games": int(2 * n),
            "win_rate": round(p_m, 5),
            "elo_diff": round(m_elo, 2),
            "elo_low95": round(m_lo95, 2),
            "elo_high95": round(m_hi95, 2),
            "ci95_half_width": round(m_hw, 2),
            "se_paired": round(se_m, 5),
        },
        "cpp_top4_summary": {
            "cand_mean_wr": round(float(np.mean(p_c)), 5),
            "inc_mean_wr": round(float(np.mean(p_i)), 5),
            "delta_mean_wr": round(float(np.mean(p_c) - np.mean(p_i)), 5),
            "bt_elo_diff": round(cpp_only_elo, 2),
            "bt_elo_low95": round(cpp_lo95, 2),
            "bt_elo_high95": round(cpp_hi95, 2),
            "by_opp": by_cpp,
        },
    }


# ---------------------------------------------------------------------------
# Worktree-safe parallel per-seed match evaluator
# ---------------------------------------------------------------------------

def _pool_worker_init(repo_root: str, scripts_root: str) -> None:
    for _env in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_env] = "1"
    if scripts_root and scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    if repo_root:
        if repo_root in sys.path:
            sys.path.remove(repo_root)
        sys.path.insert(0, repo_root)


def _normalize_expand_mode(mode: str, legacy_flag: bool) -> str:
    if legacy_flag:
        return "legacy"
    if mode not in ("default", "legacy", "minimax"):
        raise ValueError(f"Unsupported expand mode: {mode!r} (expected 'default', 'legacy', or 'minimax')")
    return mode


def _make_hivemind_bot_from_dict(params_dict: Dict[str, Any], *, expand_mode: str = "default"):
    from galcon_bot_arena.bots.hivemind import (
        ExpandMind,
        HiveMindBot,
        HiveMindParams,
        MinimaxExpandMind,
        default_minds,
    )

    p = HiveMindParams.from_dict(params_dict)
    if expand_mode == "legacy":
        minds = [ExpandMind() if m.name == "Expand" else m for m in default_minds()]
        return HiveMindBot(minds=minds, params=p)
    if expand_mode == "minimax":
        minds = [MinimaxExpandMind() if m.name == "Expand" else m for m in default_minds()]
        return HiveMindBot(minds=minds, params=p)
    return HiveMindBot(params=p)


def _eval_seed_chunk_detailed(args: Tuple[Any, ...]) -> Dict[int, Dict[str, Any]]:
    cand_dict, opp_dict, opp_name, seeds, allow_redirect, map_schedule, cand_mode, opp_mode = args
    from galcon_bot_arena.bots import make_bot

    cand_bot = _make_hivemind_bot_from_dict(cand_dict, expand_mode=str(cand_mode))
    if opp_dict is not None:
        opp_bot = _make_hivemind_bot_from_dict(opp_dict, expand_mode=str(opp_mode))
    else:
        assert opp_name is not None
        opp_bot = make_bot(opp_name)

    out: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        s_a, m_a, _ = play_single_game(
            cand_bot,
            opp_bot,
            seed=int(seed),
            allow_redirect=allow_redirect,
            map_schedule=map_schedule,
        )
        s_b_opp, m_b_opp, _ = play_single_game(
            opp_bot,
            cand_bot,
            seed=int(seed),
            allow_redirect=allow_redirect,
            map_schedule=map_schedule,
        )
        s_b = 1.0 - s_b_opp
        m_b = -m_b_opp
        w = d = l = 0
        for sc in (s_a, s_b):
            if sc > 0.75:
                w += 1
            elif sc < 0.25:
                l += 1
            else:
                d += 1
        out[int(seed)] = {
            "score": 0.5 * (s_a + s_b),
            "wins": w,
            "draws": d,
            "losses": l,
            "margin": 0.5 * (m_a + m_b),
        }
    return out


def _parallel_eval_per_seed(
    executor: ProcessPoolExecutor,
    max_workers: int,
    cand_dict: Dict[str, Any],
    *,
    opp_dict: Optional[Dict[str, Any]] = None,
    opp_name: Optional[str] = None,
    seeds: Sequence[int],
    allow_redirect: bool,
    map_schedule: Sequence[Tuple[int, Optional[Union[bool, str]]]] = MAP_SCHEDULE_16P_26P,
    cand_expand_mode: str = "default",
    opp_expand_mode: str = "default",
) -> Dict[int, Dict[str, Any]]:
    if not seeds:
        return {}
    n_chunks = max(1, min(int(max_workers), len(seeds)))
    chunks: List[List[int]] = [[] for _ in range(n_chunks)]
    for i, s in enumerate(seeds):
        chunks[i % n_chunks].append(int(s))
    chunks = [c for c in chunks if c]
    tasks = [
        (
            cand_dict,
            opp_dict,
            opp_name,
            ch,
            bool(allow_redirect),
            tuple(map_schedule),
            str(cand_expand_mode),
            str(opp_expand_mode),
        )
        for ch in chunks
    ]
    merged: Dict[int, Dict[str, Any]] = {}
    for res in executor.map(_eval_seed_chunk_detailed, tasks):
        merged.update(res)
    return merged


def run_pooled_multimap_gate(
    cand_dict: Dict[str, Any],
    inc_dict: Dict[str, Any],
    *,
    allow_redirect: bool,
    seed_start: int,
    max_pairs: int = 480,
    batch_pairs: int = 60,
    elo_threshold: float = 15.0,
    max_ci_half_width: float = 14.5,
    min_mirror_elo: float = -15.0,
    cpp_pool: Sequence[str] = DEFAULT_CPP_POOL,
    incumbent_weight: float = DEFAULT_INCUMBENT_WEIGHT,
    map_schedule: Sequence[Tuple[int, Optional[Union[bool, str]]]] = MAP_SCHEDULE_16P_26P,
    max_workers: int = 6,
    repo_root: Optional[Union[str, Path]] = None,
    frozen_repo_root: Optional[str] = None,
    incumbent_cache_path: Optional[Union[str, Path]] = None,
    candidate_cache_path: Optional[Union[str, Path]] = None,
    cand_expand_mode: str = "default",
    inc_expand_mode: str = "default",
    cand_legacy_expand: bool = False,
    inc_legacy_expand: bool = False,
    log_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the Pooled Multi-Map Promotion Gate (1/3 Incumbent + 2/3 Top-4 C++ Field).

    Stops early when:
      - ``ci95_half_width <= max_ci_half_width`` (converged)
      - ``elo_high95 < elo_threshold`` after batch >= 1 (futility stop)
      - ``pairs >= 2 * batch_pairs`` and ``mirror.elo_high95 < min_mirror_elo`` (mirror floor stop)
    """
    assert batch_pairs % len(map_schedule) == 0, "batch_pairs must divide map_schedule evenly."
    t_start = time.perf_counter()

    c_mode = _normalize_expand_mode(cand_expand_mode, cand_legacy_expand)
    i_mode = _normalize_expand_mode(inc_expand_mode, inc_legacy_expand)

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)
        else:
            print(msg, flush=True)

    inc_cache: Dict[str, Dict[str, Dict[str, Any]]] = {o: {} for o in cpp_pool}
    cache_path = Path(incumbent_cache_path) if incumbent_cache_path else None
    if cache_path and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for o in cpp_pool:
                    if isinstance(loaded.get(o), dict):
                        inc_cache[o].update(loaded[o])
            _log(f"[cache] Loaded incumbent cache from {cache_path}")
        except Exception as exc:
            _log(f"[cache] Warning: could not load {cache_path}: {exc}")

    cand_cache: Dict[str, Dict[str, Dict[str, Any]]] = {"__mirror__": {}, **{o: {} for o in cpp_pool}}
    cand_cache_file = Path(candidate_cache_path) if candidate_cache_path else None
    if cand_cache_file and cand_cache_file.is_file():
        try:
            loaded_c = json.loads(cand_cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded_c, dict):
                for k in ("__mirror__", *cpp_pool):
                    if isinstance(loaded_c.get(k), dict):
                        cand_cache[k].update(loaded_c[k])
            _log(f"[cache] Loaded candidate cache from {cand_cache_file}")
        except Exception as exc:
            _log(f"[cache] Warning: could not load {cand_cache_file}: {exc}")

    seeds_all: List[int] = []
    mirror_by_seed: Dict[int, Dict[str, Any]] = {}
    cand_cpp_by_seed: Dict[str, Dict[int, Dict[str, Any]]] = {o: {} for o in cpp_pool}
    inc_cpp_by_seed: Dict[str, Dict[int, Dict[str, Any]]] = {o: {} for o in cpp_pool}
    batches_log: List[Dict[str, Any]] = []

    stop_reason = "max_pairs_reached"
    final_combined: Dict[str, Any] = {}
    final_16p: Dict[str, Any] = {}
    final_26p: Dict[str, Any] = {}

    eff_repo_root = str(frozen_repo_root or repo_root or REPO_ROOT)
    scripts_root = str(Path(__file__).resolve().parent)

    with ProcessPoolExecutor(
        max_workers=int(max_workers),
        initializer=_pool_worker_init,
        initargs=(eff_repo_root, scripts_root),
    ) as ex:
        n_done = 0
        while n_done < max_pairs:
            n_batch = min(batch_pairs, max_pairs - n_done)
            batch_seeds = [seed_start + n_done + i for i in range(n_batch)]
            bt0 = time.perf_counter()

            cand_cache_dirty = False
            missing_mirror_seeds = [s for s in batch_seeds if str(s) not in cand_cache["__mirror__"]]
            if missing_mirror_seeds:
                m_res = _parallel_eval_per_seed(
                    ex,
                    max_workers,
                    cand_dict,
                    opp_dict=inc_dict,
                    seeds=missing_mirror_seeds,
                    allow_redirect=allow_redirect,
                    map_schedule=map_schedule,
                    cand_expand_mode=c_mode,
                    opp_expand_mode=i_mode,
                )
                for s, rec in m_res.items():
                    cand_cache["__mirror__"][str(s)] = rec
                cand_cache_dirty = True
            for s in batch_seeds:
                mirror_by_seed[s] = cand_cache["__mirror__"][str(s)]

            cache_dirty = False
            for opp in cpp_pool:
                missing_cand_seeds = [s for s in batch_seeds if str(s) not in cand_cache[opp]]
                if missing_cand_seeds:
                    c_res = _parallel_eval_per_seed(
                        ex,
                        max_workers,
                        cand_dict,
                        opp_name=opp,
                        seeds=missing_cand_seeds,
                        allow_redirect=allow_redirect,
                        map_schedule=map_schedule,
                        cand_expand_mode=c_mode,
                    )
                    for s, rec in c_res.items():
                        cand_cache[opp][str(s)] = rec
                    cand_cache_dirty = True
                for s in batch_seeds:
                    cand_cpp_by_seed[opp][s] = cand_cache[opp][str(s)]

                missing_inc_seeds = [s for s in batch_seeds if str(s) not in inc_cache[opp]]
                if missing_inc_seeds:
                    i_res = _parallel_eval_per_seed(
                        ex,
                        max_workers,
                        inc_dict,
                        opp_name=opp,
                        seeds=missing_inc_seeds,
                        allow_redirect=allow_redirect,
                        map_schedule=map_schedule,
                        cand_expand_mode=i_mode,
                    )
                    for s, rec in i_res.items():
                        inc_cache[opp][str(s)] = rec
                    cache_dirty = True
                for s in batch_seeds:
                    inc_cpp_by_seed[opp][s] = inc_cache[opp][str(s)]

            if cand_cache_dirty and cand_cache_file:
                cand_cache_file.parent.mkdir(parents=True, exist_ok=True)
                cand_cache_file.write_text(json.dumps(cand_cache), encoding="utf-8")
            if cache_dirty and cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(inc_cache), encoding="utf-8")

            seeds_all.extend(batch_seeds)
            n_done += n_batch

            strata = [s % len(map_schedule) for s in seeds_all]
            m_scores = [mirror_by_seed[s]["score"] for s in seeds_all]
            c_scores = {o: [cand_cpp_by_seed[o][s]["score"] for s in seeds_all] for o in cpp_pool}
            i_scores = {o: [inc_cpp_by_seed[o][s]["score"] for s in seeds_all] for o in cpp_pool}

            final_combined = compute_pooled_bt_stats(
                m_scores,
                c_scores,
                i_scores,
                cpp_pool=cpp_pool,
                incumbent_weight=incumbent_weight,
                strata=strata,
            )

            idx_16 = [k for k, st in enumerate(strata) if st == 0]
            idx_26 = [k for k, st in enumerate(strata) if st == 1]
            final_16p = compute_pooled_bt_stats(
                [m_scores[k] for k in idx_16],
                {o: [c_scores[o][k] for k in idx_16] for o in cpp_pool},
                {o: [i_scores[o][k] for k in idx_16] for o in cpp_pool},
                cpp_pool=cpp_pool,
                incumbent_weight=incumbent_weight,
            )
            final_26p = compute_pooled_bt_stats(
                [m_scores[k] for k in idx_26],
                {o: [c_scores[o][k] for k in idx_26] for o in cpp_pool},
                {o: [i_scores[o][k] for k in idx_26] for o in cpp_pool},
                cpp_pool=cpp_pool,
                incumbent_weight=incumbent_weight,
            )

            m_w = sum(mirror_by_seed[s]["wins"] for s in seeds_all)
            m_d = sum(mirror_by_seed[s]["draws"] for s in seeds_all)
            m_l = sum(mirror_by_seed[s]["losses"] for s in seeds_all)
            final_combined["mirror_vs_incumbent"].update(
                {
                    "wins": int(m_w),
                    "draws": int(m_d),
                    "losses": int(m_l),
                    "draw_rate": round(m_d / max(1, m_w + m_d + m_l), 5),
                    "mean_margin": round(float(np.mean([mirror_by_seed[s]["margin"] for s in seeds_all])), 5),
                }
            )

            b_elapsed = time.perf_counter() - bt0
            tot_elapsed = time.perf_counter() - t_start
            batch_row = {
                "pairs_per_opp": n_done,
                "cand_games": n_done * 2 * (1 + len(cpp_pool)),
                "pooled_elo": final_combined["elo_diff"],
                "elo_low95": final_combined["elo_low95"],
                "elo_high95": final_combined["elo_high95"],
                "ci95_half_width": final_combined["ci95_half_width"],
                "mirror_elo": final_combined["mirror_vs_incumbent"]["elo_diff"],
                "cpp_delta_wr": final_combined["cpp_top4_summary"]["delta_mean_wr"],
                "cpp_bt_elo": final_combined["cpp_top4_summary"]["bt_elo_diff"],
                "elo_16p": final_16p["elo_diff"],
                "elo_26p": final_26p["elo_diff"],
                "batch_sec": round(b_elapsed, 1),
                "elapsed_sec": round(tot_elapsed, 1),
            }
            batches_log.append(batch_row)
            _log(
                f"[batch {n_done:3d}p/opp | {batch_row['cand_games']:4d} cand-g] "
                f"POOL Elo={batch_row['pooled_elo']:+6.2f} [{batch_row['elo_low95']:+6.2f}, {batch_row['elo_high95']:+6.2f}] "
                f"(hw={batch_row['ci95_half_width']:5.2f}) | "
                f"16p={batch_row['elo_16p']:+6.2f} 26p={batch_row['elo_26p']:+6.2f} | "
                f"Mirror={batch_row['mirror_elo']:+6.2f} | Top4={batch_row['cpp_delta_wr']*100:+5.2f}pp "
                f"({batch_row['cpp_bt_elo']:+6.2f} Elo) | {tot_elapsed:.1f}s"
            )

            if final_combined["elo_high95"] < elo_threshold:
                stop_reason = f"futility_high95_below_{elo_threshold:.1f}"
                break
            if n_done >= 2 * batch_pairs and final_combined["mirror_vs_incumbent"]["elo_high95"] < min_mirror_elo:
                stop_reason = f"futility_mirror_below_{min_mirror_elo:.1f}"
                break
            if final_combined["ci95_half_width"] <= max_ci_half_width:
                stop_reason = f"target_ci_below_{max_ci_half_width:.1f}"
                break

    passed = bool(
        final_combined["elo_diff"] >= elo_threshold
        and final_combined["ci95_half_width"] < 15.0
        and final_combined["mirror_vs_incumbent"]["elo_diff"] >= min_mirror_elo
    )
    elapsed_total = time.perf_counter() - t_start
    return {
        "gate_type": "pooled_multimap_bt_gate",
        "passed": passed,
        "stop_reason": stop_reason,
        "allow_redirect": bool(allow_redirect),
        "seed_start": int(seed_start),
        "seeds_used": [int(seeds_all[0]), int(seeds_all[-1])],
        "pairs_per_opp": len(seeds_all),
        "incumbent_weight": float(incumbent_weight),
        "cpp_pool": list(cpp_pool),
        "cand_expand_mode": c_mode,
        "inc_expand_mode": i_mode,
        "thresholds": {
            "elo_threshold": float(elo_threshold),
            "max_ci_half_width": float(max_ci_half_width),
            "min_mirror_elo": float(min_mirror_elo),
        },
        "pooled_combined": final_combined,
        "pooled_16p": final_16p,
        "pooled_26p_botwar": final_26p,
        "batches": batches_log,
        "elapsed_sec": round(elapsed_total, 2),
    }


def _self_test() -> None:
    assert abs(solve_pooled_bt_elo(0.5, [0.8, 0.85, 0.9, 0.6], [0.8, 0.85, 0.9, 0.6])) < 1e-8
    e1 = solve_pooled_bt_elo(0.58, [0.85, 0.88, 0.90, 0.65], [0.80, 0.82, 0.87, 0.55])
    e2 = solve_pooled_bt_elo(0.42, [0.80, 0.82, 0.87, 0.55], [0.85, 0.88, 0.90, 0.65])
    assert abs(e1 + e2) < 1e-7, (e1, e2)
    e_hi = solve_pooled_bt_elo(0.5, [0.855] * 4, [0.81] * 4, incumbent_weight=0.0)
    expected = ELO_SCALE * (math.log(0.855 / 0.145) - math.log(0.81 / 0.19))
    assert abs(e_hi - expected) < 1e-5, (e_hi, expected)
    d20 = 20.0 / ELO_SCALE
    pm_p20 = 1.0 / (1.0 + math.exp(-d20))
    pc_m20 = 1.0 / (1.0 + math.exp(0.5 * d20))
    pi_m20 = 1.0 / (1.0 + math.exp(-0.5 * d20))
    e_w = solve_pooled_bt_elo(pm_p20, [pc_m20] * 4, [pi_m20] * 4, incumbent_weight=1.0 / 3.0)
    assert abs(e_w - (-20.0 / 3.0)) < 0.05, f"Expected -6.67 Elo, got {e_w}"
    e_100 = solve_pooled_bt_elo(0.60, [1.0, 0.95, 1.0, 0.70], [0.95, 0.90, 1.0, 0.60])
    assert math.isfinite(e_100) and e_100 > 0
    print(f"SELF-TEST OK | 81->85.5%={e_hi:+.2f} Elo | 1/3:2/3 check={e_w:+.2f} Elo")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pooled Multi-Map Promotion Gate for HiveMind.")
    parser.add_argument("--self-test", action="store_true", help="Run Bradley-Terry estimator unit self-tests.")
    parser.add_argument("--cand", type=Path, help="Candidate HiveMindParams JSON path.")
    parser.add_argument("--inc", type=Path, help="Incumbent HiveMindParams JSON path.")
    parser.add_argument("--no-redirect", action="store_true", help="Evaluate Redirects-OFF track.")
    parser.add_argument("--seed-start", type=int, default=344000, help="Starting seed (must be untouched).")
    parser.add_argument("--max-pairs", type=int, default=480, help="Max paired seeds per opponent.")
    parser.add_argument("--batch-pairs", type=int, default=60, help="Batch size (even number for 16p/26p split).")
    parser.add_argument("--workers", type=int, default=6, help="Worker processes (keep <= 6 total).")
    parser.add_argument("--cand-expand", default="default", choices=("default", "legacy", "minimax"))
    parser.add_argument("--inc-expand", default="default", choices=("default", "legacy", "minimax"))
    parser.add_argument("--inc-cache", type=Path, default=None, help="Optional incumbent cache JSON path.")
    parser.add_argument("--cand-cache", type=Path, default=None, help="Optional candidate cache JSON path.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path.")
    args = parser.parse_args()

    if args.self_test or (args.cand is None and args.inc is None):
        _self_test()
        return

    if args.cand is None or args.inc is None:
        parser.error("Both --cand and --inc are required unless running --self-test.")

    from galcon_bot_arena.bots.hivemind import HiveMindParams

    cand_p = HiveMindParams.load_json(args.cand)
    inc_p = HiveMindParams.load_json(args.inc)
    res = run_pooled_multimap_gate(
        cand_p.to_dict(),
        inc_p.to_dict(),
        allow_redirect=not args.no_redirect,
        seed_start=args.seed_start,
        max_pairs=args.max_pairs,
        batch_pairs=args.batch_pairs,
        max_workers=args.workers,
        incumbent_cache_path=args.inc_cache,
        candidate_cache_path=args.cand_cache,
        cand_expand_mode=args.cand_expand,
        inc_expand_mode=args.inc_expand,
    )
    payload = {
        "candidate_path": str(args.cand.resolve()),
        "incumbent_path": str(args.inc.resolve()),
        "allow_redirect": not args.no_redirect,
        "gate_result": res,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to {args.out}")
    print(f"VERDICT: {'PASS' if res['passed'] else 'FAIL'} ({res['stop_reason']})")


if __name__ == "__main__":
    main()
