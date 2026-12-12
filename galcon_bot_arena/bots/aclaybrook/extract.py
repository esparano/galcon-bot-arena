"""Self-contained Gen 8.5 / Gen 8.6 state feature extractor and heuristic for ``GalconSim``.

Zero dependency on external repositories — operates directly on ``galcon_bot_arena.sim.GalconSim``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from galcon_bot_arena.sim import GalconSim

GEN8_MAX_PLANETS = 32
GEN8_MAX_FLEETS = 64
GEN7_TOKEN_DIM = 40
GEN7_GLOB_DIM = 12
GEN8_TOKEN_DIM = 48
GEN8_GLOB_DIM = 16
GEN8_5_PAIR_DIM = 8
GEN8_6_PAIR_DIM = 10
GEN8_SEL_EXTRA_DIM = 14
GEN8_NUM_PCT_BUCKETS = 20
GEN8_MAX_SUBORDERS = 3
GEN8_OPENING_K_MAX = 3
GEN8_OPENING_SWAP_T = 10.0

PRODUCTION_DIVISOR = 50.0
SHIP_RADIUS = 6.0
GEN7_SWARM_SHAPE_K = 1.75
GEN7_HOP_OVERHEAD = 0.25

_ARRIVAL_HORIZONS = np.array([1.0, 3.0, 8.0, 15.0], dtype=np.float64)


@dataclass
class EncodedGen8State:
    """Compact encoded state matching AClaybrook's Gen 7/8 feature layout."""

    player: int
    planet_ids: List[int]
    fleet_ids: List[int]
    tok: np.ndarray  # (T, 40) float32
    coords: np.ndarray  # (T, 2) float32
    ftgt: np.ndarray  # (T,) int32
    sel_mask: np.ndarray  # (T,) bool
    legal_targets: np.ndarray  # (P,) bool
    glob: np.ndarray  # (12,) float32
    raw_ships: np.ndarray  # (T,) float32
    raw_x: np.ndarray  # (T,) float32
    raw_y: np.ndarray  # (T,) float32
    raw_p_rad: np.ndarray  # (P,) float32
    raw_p_ships: np.ndarray  # (P,) float32
    raw_p_own_sign: np.ndarray  # (P,) float32 (+1 mine, -1 enemy, 0 neutral)
    map_diag: float
    fleet_speed: float
    allow_redirect: bool


def _reach_dijkstra(
    p_cnt: int,
    g_mat: np.ndarray,
    p_rel: np.ndarray,
    p_ships: np.ndarray,
    target: int,
    side: int,
    own_only: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    dist = np.full(p_cnt, 1e9, dtype=np.float64)
    cost = np.zeros(p_cnt, dtype=np.float64)
    vis = np.zeros(p_cnt, dtype=np.bool_)
    dist[target] = 0.0
    big = np.full(p_cnt, 1e18, dtype=np.float64)

    for _ in range(p_cnt):
        u = int(np.argmin(np.where(vis, big, dist)))
        best = float(dist[u])
        if vis[u] or best >= 1e8:
            break
        vis[u] = True
        if u != target:
            if own_only and int(p_rel[u]) != side:
                continue
            hop = GEN7_HOP_OVERHEAD
            ucost = float(cost[u]) + (0.0 if int(p_rel[u]) == side else float(p_ships[u]))
        else:
            hop = 0.0
            ucost = 0.0
        nt = best + hop + g_mat[:, u]
        better = (~vis) & (nt < dist)
        if np.any(better):
            dist[better] = nt[better]
            cost[better] = ucost
    return dist, cost


def _reach_add_vec(
    ships: np.ndarray,
    t_own: np.ndarray,
    t_any: np.ndarray,
    c_any: np.ndarray,
    deadlines: np.ndarray,
) -> np.ndarray:
    if ships.size == 0:
        return np.zeros(3, dtype=np.float64)
    net_any = np.maximum(0.0, ships - c_any)
    v_own = np.where(t_own[:, None] <= deadlines[None, :], ships[:, None], 0.0)
    v_any = np.where(t_any[:, None] <= deadlines[None, :], net_any[:, None], 0.0)
    return np.maximum(v_own, v_any).sum(axis=0)


def extract_gen8_state(
    sim: GalconSim,
    player: int,
    *,
    mirror_x: Optional[bool] = None,
    mirror_y: Optional[bool] = None,
    max_planets: int = GEN8_MAX_PLANETS,
    max_fleets: int = GEN8_MAX_FLEETS,
    glob11_max_fleets: Optional[int] = None,
) -> EncodedGen8State:
    """Extract canonicalized Gen 7/8 features directly from ``GalconSim``."""
    width = max(1.0, float(sim.width))
    height = max(1.0, float(sim.height))
    diag = max(1.0, math.hypot(width, height))
    speed = max(1e-3, float(sim.fleet_speed))
    match_t = float(sim.tick) * float(sim.tick_dt)
    allow_redir = bool(sim.allow_redirect)

    planet_ids = sorted(sim.planets.keys())[:max_planets]
    p_cnt = len(planet_ids)
    slot_of = {pid: idx for idx, pid in enumerate(planet_ids)}

    px = np.empty(p_cnt, dtype=np.float64)
    py = np.empty(p_cnt, dtype=np.float64)
    p_ships = np.empty(p_cnt, dtype=np.float64)
    p_prod = np.empty(p_cnt, dtype=np.float64)
    p_rad = np.empty(p_cnt, dtype=np.float64)
    p_rel = np.empty(p_cnt, dtype=np.int32)
    for i, pid in enumerate(planet_ids):
        p = sim.planets[pid]
        px[i] = float(p.x)
        py[i] = float(p.y)
        p_ships[i] = float(p.ships)
        p_prod[i] = float(p.production)
        p_rad[i] = float(p.radius)
        if p.owner == player:
            p_rel[i] = 0
        elif p.owner == 0:
            p_rel[i] = 2
        else:
            p_rel[i] = 1

    mine_p = p_rel == 0
    enemy_p = p_rel == 1
    neut_p = p_rel == 2

    if mirror_x is None or mirror_y is None:
        if np.any(mine_p):
            w_p = p_prod[mine_p] + 1.0
            cx_m = float((px[mine_p] * w_p).sum() / w_p.sum())
            cy_m = float((py[mine_p] * w_p).sum() / w_p.sum())
        else:
            cx_m, cy_m = 0.0, 0.0
        use_mx = (cx_m > width * 0.5) if mirror_x is None else bool(mirror_x)
        use_my = (cy_m > height * 0.5) if mirror_y is None else bool(mirror_y)
    else:
        use_mx = bool(mirror_x)
        use_my = bool(mirror_y)

    fl_id: List[int] = []
    fl_own: List[int] = []
    fl_tgt: List[int] = []
    fl_ships_l: List[float] = []
    fl_x_l: List[float] = []
    fl_y_l: List[float] = []
    fl_d_l: List[float] = []
    fl_r_l: List[float] = []

    for fid in sorted(sim.fleets.keys()):
        fl = sim.fleets[fid]
        ti = slot_of.get(fl.target)
        if ti is None:
            continue
        fx = float(fl.x)
        fy = float(fl.y)
        dist = math.hypot(px[ti] - fx, py[ti] - fy) - p_rad[ti] - SHIP_RADIUS
        if dist < 0.0:
            dist = 0.0
        fl_id.append(int(fid))
        fl_own.append(int(fl.owner))
        fl_tgt.append(ti)
        fl_ships_l.append(float(fl.ships))
        fl_x_l.append(fx)
        fl_y_l.append(fy)
        fl_d_l.append(dist)
        fl_r_l.append(float(fl.radius))

    nf = len(fl_id)
    f_own = np.array(fl_own, dtype=np.int32)
    f_tgt = np.array(fl_tgt, dtype=np.int32)
    f_ships = np.array(fl_ships_l, dtype=np.float64)
    f_x = np.array(fl_x_l, dtype=np.float64)
    f_y = np.array(fl_y_l, dtype=np.float64)
    f_d = np.array(fl_d_l, dtype=np.float64)
    f_r = np.array(fl_r_l, dtype=np.float64)

    inc0 = np.zeros(p_cnt, dtype=np.float64)
    inc1 = np.zeros(p_cnt, dtype=np.float64)
    eta0 = np.full(p_cnt, 1e9, dtype=np.float64)
    eta1 = np.full(p_cnt, 1e9, dtype=np.float64)
    arr = np.zeros((p_cnt, 8), dtype=np.float64)

    if nf > 0:
        f_e0 = np.maximum(0.0, f_d - GEN7_SWARM_SHAPE_K * f_r) / speed
        f_e1 = np.maximum(0.0, f_d + GEN7_SWARM_SHAPE_K * f_r) / speed
        f_eta = f_d / speed
        f_mine = f_own == player

        span = f_e1 - f_e0
        small = span < 1e-3
        safe_span = np.where(small, 1.0, span)
        frac = np.where(
            small[:, None],
            (_ARRIVAL_HORIZONS[None, :] >= f_e0[:, None]).astype(np.float64),
            np.clip((_ARRIVAL_HORIZONS[None, :] - f_e0[:, None]) / safe_span[:, None], 0.0, 1.0),
        )
        landed = f_ships[:, None] * frac

        for k in range(nf):
            ti = int(f_tgt[k])
            if f_mine[k]:
                arr[ti, 0:4] += landed[k]
                inc0[ti] += f_ships[k]
                if f_eta[k] < eta0[ti]:
                    eta0[ti] = f_eta[k]
            else:
                arr[ti, 4:8] += landed[k]
                inc1[ti] += f_ships[k]
                if f_eta[k] < eta1[ti]:
                    eta1[ti] = f_eta[k]

        my_ships = float(f_ships[f_mine].sum())
        en_ships = float(f_ships[~f_mine].sum())
    else:
        f_e0 = np.empty(0, dtype=np.float64)
        f_e1 = np.empty(0, dtype=np.float64)
        f_eta = np.empty(0, dtype=np.float64)
        f_mine = np.empty(0, dtype=bool)
        my_ships = 0.0
        en_ships = 0.0

    my_ships += float(p_ships[mine_p].sum())
    en_ships += float(p_ships[enemy_p].sum())
    my_prod = float(p_prod[mine_p].sum())
    en_prod = float(p_prod[enemy_p].sum())
    my_n = float(mine_p.sum())
    en_n = float(enemy_p.sum())

    own_idx = [k for k in range(nf) if f_mine[k]]
    en_idx = [k for k in range(nf) if not f_mine[k]]
    if len(own_idx) + len(en_idx) > max_fleets:
        own_idx.sort(key=lambda k: -f_ships[k])
        en_idx.sort(key=lambda k: -f_ships[k])
        n_own_keep = min(len(own_idx), max(max_fleets // 2, max_fleets - len(en_idx)))
        n_en_keep = min(len(en_idx), max_fleets - n_own_keep)
        pick = own_idx[:n_own_keep] + en_idx[:n_en_keep]
    else:
        pick = own_idx + en_idx
    f_cnt = len(pick)
    fleet_ids = [fl_id[k] for k in pick]

    tn = p_cnt + f_cnt
    tok = np.zeros((tn, GEN7_TOKEN_DIM), dtype=np.float32)
    coords = np.zeros((tn, 2), dtype=np.float32)
    ftgt = np.full(tn, -1, dtype=np.int32)
    sel_mask = np.zeros(tn, dtype=np.bool_)
    raw_ships = np.zeros(tn, dtype=np.float32)
    raw_x = np.zeros(tn, dtype=np.float32)
    raw_y = np.zeros(tn, dtype=np.float32)

    dx_p = px[:, None] - px[None, :]
    dy_p = py[:, None] - py[None, :]
    p_dist = np.sqrt(dx_p * dx_p + dy_p * dy_p)
    p_dist_no_self = p_dist.copy()
    np.fill_diagonal(p_dist_no_self, 1e9)

    dmy = p_dist_no_self[:, mine_p].min(axis=1) if np.any(mine_p) else np.full(p_cnt, diag, dtype=np.float64)
    den = p_dist_no_self[:, enemy_p].min(axis=1) if np.any(enemy_p) else np.full(p_cnt, diag, dtype=np.float64)

    ex_px = (width - px) if use_mx else px
    ex_py = (height - py) if use_my else py
    bal = np.where(mine_p, p_ships, -p_ships) + inc0 - inc1

    tok[:p_cnt, 0] = 1.0
    tok[:p_cnt, 2] = mine_p.astype(np.float32)
    tok[:p_cnt, 3] = enemy_p.astype(np.float32)
    tok[:p_cnt, 4] = neut_p.astype(np.float32)
    tok[:p_cnt, 5] = (ex_px / width).astype(np.float32)
    tok[:p_cnt, 6] = (ex_py / height).astype(np.float32)
    tok[:p_cnt, 7] = (p_prod / 100.0).astype(np.float32)
    tok[:p_cnt, 8] = (p_ships / 100.0).astype(np.float32)
    tok[:p_cnt, 9] = (np.log1p(np.maximum(0.0, p_ships)) / 5.0).astype(np.float32)
    tok[:p_cnt, 10] = (p_rad / 30.0).astype(np.float32)
    tok[:p_cnt, 11] = (inc0 / 100.0).astype(np.float32)
    tok[:p_cnt, 12] = (inc1 / 100.0).astype(np.float32)
    tok[:p_cnt, 13] = (np.minimum(eta0, 20.0) / 20.0).astype(np.float32)
    tok[:p_cnt, 14] = (np.minimum(eta1, 20.0) / 20.0).astype(np.float32)
    tok[:p_cnt, 15] = (bal / 100.0).astype(np.float32)
    tok[:p_cnt, 16] = (np.minimum(dmy, diag) / diag).astype(np.float32)
    tok[:p_cnt, 17] = (np.minimum(den, diag) / diag).astype(np.float32)
    tok[:p_cnt, 18:26] = (arr / 100.0).astype(np.float32)

    coords[:p_cnt, 0] = (ex_px / diag).astype(np.float32)
    coords[:p_cnt, 1] = (ex_py / diag).astype(np.float32)
    raw_ships[:p_cnt] = p_ships.astype(np.float32)
    raw_x[:p_cnt] = px.astype(np.float32)
    raw_y[:p_cnt] = py.astype(np.float32)
    sel_mask[:p_cnt] = mine_p & (p_ships >= 1.0 - 1e-9)

    p_own_sign = np.where(mine_p, 1.0, np.where(enemy_p, -1.0, 0.0)).astype(np.float32)

    own_fl_to_tgt = np.zeros(p_cnt, dtype=np.int32)
    if f_cnt > 0:
        pick_arr = np.array(pick, dtype=np.intp)
        pf_mine = f_mine[pick_arr]
        pf_tgt = f_tgt[pick_arr]
        pf_ships = f_ships[pick_arr]
        pf_x = f_x[pick_arr]
        pf_y = f_y[pick_arr]
        pf_eta = f_eta[pick_arr]
        pf_r = f_r[pick_arr]
        pf_e0 = f_e0[pick_arr]
        pf_e1 = f_e1[pick_arr]

        ex_fx = (width - pf_x) if use_mx else pf_x
        ex_fy = (height - pf_y) if use_my else pf_y
        tgt_sign = p_own_sign[pf_tgt]

        tok[p_cnt:, 1] = 1.0
        tok[p_cnt:, 2] = pf_mine.astype(np.float32)
        tok[p_cnt:, 3] = (~pf_mine).astype(np.float32)
        tok[p_cnt:, 5] = (ex_fx / width).astype(np.float32)
        tok[p_cnt:, 6] = (ex_fy / height).astype(np.float32)
        tok[p_cnt:, 8] = (pf_ships / 100.0).astype(np.float32)
        tok[p_cnt:, 9] = (np.log1p(np.maximum(0.0, pf_ships)) / 5.0).astype(np.float32)
        tok[p_cnt:, 10] = (pf_r / 30.0).astype(np.float32)
        tok[p_cnt:, 26] = (ex_px[pf_tgt] / width).astype(np.float32)
        tok[p_cnt:, 27] = (ex_py[pf_tgt] / height).astype(np.float32)
        tok[p_cnt:, 28] = (np.minimum(pf_eta, 20.0) / 20.0).astype(np.float32)
        tok[p_cnt:, 29] = tgt_sign
        tok[p_cnt:, 30] = (p_ships[pf_tgt] / 100.0).astype(np.float32)
        tok[p_cnt:, 31] = (p_prod[pf_tgt] / 100.0).astype(np.float32)
        tok[p_cnt:, 32] = (np.minimum(pf_e0, 20.0) / 20.0).astype(np.float32)
        tok[p_cnt:, 33] = (np.minimum(pf_e1, 20.0) / 20.0).astype(np.float32)

        coords[p_cnt:, 0] = (ex_fx / diag).astype(np.float32)
        coords[p_cnt:, 1] = (ex_fy / diag).astype(np.float32)
        ftgt[p_cnt:] = pf_tgt
        raw_ships[p_cnt:] = pf_ships.astype(np.float32)
        raw_x[p_cnt:] = pf_x.astype(np.float32)
        raw_y[p_cnt:] = pf_y.astype(np.float32)
        if allow_redir:
            sel_mask[p_cnt:] = pf_mine
            for ti_m in pf_tgt[pf_mine]:
                own_fl_to_tgt[int(ti_m)] += 1

        g_mat = np.maximum(0.0, p_dist - p_rad[:, None] - p_rad[None, :]) / speed
        np.fill_diagonal(g_mat, 0.0)
        dfx = px[None, :] - f_x[:, None]
        dfy = py[None, :] - f_y[:, None]
        f_gap = np.maximum(0.0, np.sqrt(dfx * dfx + dfy * dfy) - p_rad[None, :] - SHIP_RADIUS) / speed

        side_fleets = (np.flatnonzero(f_mine), np.flatnonzero(~f_mine))
        p_idx_all = np.arange(p_cnt)
        dij_cache: Dict[int, Tuple[Tuple, Tuple]] = {}

        for k_slot, f_idx in enumerate(pick):
            j = int(f_tgt[f_idx])
            cached = dij_cache.get(j)
            if cached is None:
                hop_j = np.full(p_cnt, GEN7_HOP_OVERHEAD, dtype=np.float64)
                hop_j[j] = 0.0
                per_sd = []
                for sd in (0, 1):
                    to_p, _ = _reach_dijkstra(p_cnt, g_mat, p_rel, p_ships, j, sd, True)
                    ta_p, ca_p = _reach_dijkstra(p_cnt, g_mat, p_rel, p_ships, j, sd, False)
                    src_p = np.flatnonzero((p_idx_all != j) & (p_rel == sd))
                    own_u = p_rel == sd
                    own_or_j = own_u | (p_idx_all == j)
                    ca_via_u = ca_p + np.where((p_idx_all != j) & (~own_u), p_ships, 0.0)
                    q_sd = side_fleets[sd]
                    if len(q_sd) > 0:
                        fg_sd = f_gap[q_sd]
                        to_q = (fg_sd[:, own_or_j] + (hop_j[own_or_j] + to_p[own_or_j])[None, :]).min(axis=1)
                        tt_mat = fg_sd + (hop_j + ta_p)[None, :]
                        best_u = np.argmin(tt_mat, axis=1)
                        ta_q = tt_mat[np.arange(len(q_sd)), best_u]
                        ca_q = ca_via_u[best_u]
                    else:
                        to_q = np.empty(0, dtype=np.float64)
                        ta_q = np.empty(0, dtype=np.float64)
                        ca_q = np.empty(0, dtype=np.float64)
                    per_sd.append((src_p, to_p, ta_p, ca_p, q_sd, to_q, ta_q, ca_q))
                cached = (per_sd[0], per_sd[1])
                dij_cache[j] = cached

            deadlines = np.array([f_e0[f_idx], f_eta[f_idx], f_e1[f_idx]], dtype=np.float64)
            for sd in (0, 1):
                src_p, to_p, ta_p, ca_p, q_sd, to_q, ta_q, ca_q = cached[sd]
                rv = _reach_add_vec(p_ships[src_p], to_p[src_p], ta_p[src_p], ca_p[src_p], deadlines)
                if len(q_sd) > 0:
                    keep = q_sd != f_idx
                    if np.all(keep):
                        rv += _reach_add_vec(f_ships[q_sd], to_q, ta_q, ca_q, deadlines)
                    else:
                        rv += _reach_add_vec(f_ships[q_sd[keep]], to_q[keep], ta_q[keep], ca_q[keep], deadlines)
                base_col = 34 + sd * 3
                tok[p_cnt + k_slot, base_col : base_col + 3] = (rv / 100.0).astype(np.float32)

    n_sendable = int(sel_mask[:p_cnt].sum())
    n_redir = int(sel_mask[p_cnt:].sum()) if f_cnt > 0 else 0
    legal_targets = np.zeros(p_cnt, dtype=np.bool_)
    for j in range(p_cnt):
        other_p = n_sendable - (1 if sel_mask[j] else 0)
        other_f = n_redir - int(own_fl_to_tgt[j])
        legal_targets[j] = (other_p > 0) or (other_f > 0)

    mf_norm = glob11_max_fleets if (glob11_max_fleets is not None and glob11_max_fleets > 0) else max(1, min(max_fleets, nf))
    glob = np.array(
        [
            min(1.0, match_t / max(1.0, float(sim.max_ticks) * float(sim.tick_dt))),
            1.0 if match_t < GEN8_OPENING_SWAP_T else 0.0,
            1.0 if allow_redir else 0.0,
            my_ships / 500.0,
            en_ships / 500.0,
            my_prod / 500.0,
            en_prod / 500.0,
            my_n / 26.0,
            en_n / 26.0,
            (my_ships + 1.0) / (my_ships + en_ships + 2.0),
            (my_prod + 1.0) / (my_prod + en_prod + 2.0),
            float(f_cnt) / float(max(1, mf_norm)),
        ],
        dtype=np.float32,
    )

    return EncodedGen8State(
        player=player,
        planet_ids=planet_ids,
        fleet_ids=fleet_ids,
        tok=tok,
        coords=coords,
        ftgt=ftgt,
        sel_mask=sel_mask,
        legal_targets=legal_targets,
        glob=glob,
        raw_ships=raw_ships,
        raw_x=raw_x,
        raw_y=raw_y,
        raw_p_rad=p_rad.astype(np.float32),
        raw_p_ships=p_ships.astype(np.float32),
        raw_p_own_sign=p_own_sign,
        map_diag=float(diag),
        fleet_speed=float(speed),
        allow_redirect=allow_redir,
    )


def stack_gen8_encoded(
    encs: Sequence[EncodedGen8State],
    device: torch.device,
) -> Dict[str, object]:
    B = len(encs)
    max_p = max(len(e.planet_ids) for e in encs)
    max_f = max(len(e.fleet_ids) for e in encs)
    max_t = max_p + max_f

    tok = np.zeros((B, max_t, GEN7_TOKEN_DIM), dtype=np.float32)
    coords = np.zeros((B, max_t, 2), dtype=np.float32)
    ftgt = np.full((B, max_t), -1, dtype=np.int64)
    sel_mask = np.zeros((B, max_t), dtype=np.bool_)
    tok_mask = np.zeros((B, max_t), dtype=np.bool_)
    planet_mask = np.zeros((B, max_p), dtype=np.bool_)
    legal_tgt = np.zeros((B, max_p), dtype=np.bool_)
    glob = np.empty((B, GEN7_GLOB_DIM), dtype=np.float32)
    raw_ships = np.zeros((B, max_t), dtype=np.float32)
    raw_x = np.zeros((B, max_t), dtype=np.float32)
    raw_y = np.zeros((B, max_t), dtype=np.float32)
    raw_p_rad = np.zeros((B, max_p), dtype=np.float32)
    raw_p_ships = np.zeros((B, max_p), dtype=np.float32)
    raw_p_own_sign = np.zeros((B, max_p), dtype=np.float32)
    map_diag = np.empty(B, dtype=np.float32)
    fleet_speed = np.empty(B, dtype=np.float32)

    for i, e in enumerate(encs):
        pc = len(e.planet_ids)
        fc = len(e.fleet_ids)
        tok[i, :pc] = e.tok[:pc]
        coords[i, :pc] = e.coords[:pc]
        sel_mask[i, :pc] = e.sel_mask[:pc]
        tok_mask[i, :pc] = True
        planet_mask[i, :pc] = True
        legal_tgt[i, :pc] = e.legal_targets
        raw_ships[i, :pc] = e.raw_ships[:pc]
        raw_x[i, :pc] = e.raw_x[:pc]
        raw_y[i, :pc] = e.raw_y[:pc]
        raw_p_rad[i, :pc] = e.raw_p_rad
        raw_p_ships[i, :pc] = e.raw_p_ships
        raw_p_own_sign[i, :pc] = e.raw_p_own_sign
        if fc > 0:
            tok[i, max_p : max_p + fc] = e.tok[pc : pc + fc]
            coords[i, max_p : max_p + fc] = e.coords[pc : pc + fc]
            ftgt[i, max_p : max_p + fc] = e.ftgt[pc : pc + fc]
            sel_mask[i, max_p : max_p + fc] = e.sel_mask[pc : pc + fc]
            tok_mask[i, max_p : max_p + fc] = True
            raw_ships[i, max_p : max_p + fc] = e.raw_ships[pc : pc + fc]
            raw_x[i, max_p : max_p + fc] = e.raw_x[pc : pc + fc]
            raw_y[i, max_p : max_p + fc] = e.raw_y[pc : pc + fc]
        glob[i] = e.glob
        map_diag[i] = float(e.map_diag)
        fleet_speed[i] = float(e.fleet_speed)

    return {
        "tok": torch.from_numpy(tok).to(device),
        "coords": torch.from_numpy(coords).to(device),
        "ftgt": torch.from_numpy(ftgt).to(device),
        "sel_mask": torch.from_numpy(sel_mask).to(device),
        "tok_mask": torch.from_numpy(tok_mask).to(device),
        "planet_mask": torch.from_numpy(planet_mask).to(device),
        "legal_tgt": torch.from_numpy(legal_tgt).to(device),
        "glob": torch.from_numpy(glob).to(device),
        "raw_ships": torch.from_numpy(raw_ships).to(device),
        "raw_x": torch.from_numpy(raw_x).to(device),
        "raw_y": torch.from_numpy(raw_y).to(device),
        "raw_p_rad": torch.from_numpy(raw_p_rad).to(device),
        "raw_p_ships": torch.from_numpy(raw_p_ships).to(device),
        "raw_p_own_sign": torch.from_numpy(raw_p_own_sign).to(device),
        "map_diag": torch.from_numpy(map_diag).to(device),
        "fleet_speed": torch.from_numpy(fleet_speed).to(device),
        "max_p": max_p,
    }


def augment_gen8_batch(
    tok: torch.Tensor,
    coords: torch.Tensor,
    ftgt: torch.Tensor,
    glob: torch.Tensor,
    tok_mask: torch.Tensor,
    planet_mask: torch.Tensor,
    raw_ships: torch.Tensor,
    raw_x: torch.Tensor,
    raw_y: torch.Tensor,
    raw_p_rad: torch.Tensor,
    raw_p_ships: torch.Tensor,
    raw_p_own_sign: torch.Tensor,
    map_diag: torch.Tensor,
    fleet_speed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(tok8 (B,T,48), glob8 (B,16), pair_feat (B,T,T,10))`` (Gen 8.5 slices ``pair_feat[...,:8]``)."""
    B, T, _ = tok.shape
    P = planet_mask.shape[1]
    dev = tok.device
    dtype = torch.float32

    tok8 = torch.zeros((B, T, GEN8_TOKEN_DIM), dtype=dtype, device=dev)
    tok8[:, :, :GEN7_TOKEN_DIM] = tok.float()

    p_tok = tok[:, :P].float()
    p_mine = p_tok[:, :, 2]
    p_enemy = p_tok[:, :, 3]
    p_neut = p_tok[:, :, 4]
    p_prod = p_tok[:, :, 7] * 100.0
    p_sh = raw_p_ships.float()
    inc0 = p_tok[:, :, 11] * 100.0
    inc1 = p_tok[:, :, 12] * 100.0
    eta0 = p_tok[:, :, 13] * 20.0
    eta1 = p_tok[:, :, 14] * 20.0
    dmy = p_tok[:, :, 16]
    den = p_tok[:, :, 17]
    arr_my = p_tok[:, :, 18:22] * 100.0
    arr_en = p_tok[:, :, 22:26] * 100.0

    horizons = torch.tensor([1.0, 3.0, 8.0, 15.0], dtype=dtype, device=dev).view(1, 1, 4)
    prod_rate = p_prod.unsqueeze(-1) / float(PRODUCTION_DIVISOR)
    base_signed = raw_p_own_sign.float().unsqueeze(-1) * p_sh.unsqueeze(-1)
    neut_net = arr_my - arr_en
    neut_cap_my = (arr_my > (p_sh.unsqueeze(-1) + arr_en)).float()
    neut_cap_en = (arr_en > (p_sh.unsqueeze(-1) + arr_my)).float()
    neut_rem_t = (horizons - torch.minimum(eta0.unsqueeze(-1), eta1.unsqueeze(-1))).clamp(min=0.0)
    proj_neut_net = torch.where(
        neut_cap_my > 0.5,
        (arr_my - p_sh.unsqueeze(-1) - arr_en) + prod_rate * neut_rem_t,
        torch.where(
            neut_cap_en > 0.5,
            -(arr_en - p_sh.unsqueeze(-1) - arr_my) - prod_rate * neut_rem_t,
            neut_net * 0.25,
        ),
    )
    proj_owned_net = base_signed + raw_p_own_sign.float().unsqueeze(-1) * prod_rate * horizons + arr_my - arr_en
    proj_net = torch.where(p_neut.unsqueeze(-1) > 0.5, proj_neut_net, proj_owned_net)
    proj_own_sign = torch.tanh(proj_net / 12.0)

    need_enemy = (p_sh + inc1 + (p_prod / float(PRODUCTION_DIVISOR)) * 4.0 - inc0).clamp(min=0.0)
    need_neut = (p_sh + 0.5 * inc1 - inc0).clamp(min=0.0)
    need_mine = (inc1 - (p_sh + inc0)).clamp(min=0.0)
    t_need = p_enemy * need_enemy + p_neut * need_neut + p_mine * need_mine
    src_surplus = p_mine * (p_sh + inc0 - inc1).clamp(min=0.0)

    neutral_roi = p_neut * ((p_prod + 10.0) / (p_sh + 10.0))
    contested = ((inc0 > 0.5) & (inc1 > 0.5)).float()
    my_first = ((eta0 + 0.1) < eta1).float() * (inc0 > 0.5).float()
    tot_map_prod = (p_prod * planet_mask.float()).sum(dim=1, keepdim=True).clamp(min=1.0)
    prod_share = p_prod / tot_map_prod

    pm_f = planet_mask.float()
    tok8[:, :P, 26:30] = (proj_net / 100.0).clamp(-5.0, 5.0) * pm_f.unsqueeze(-1)
    tok8[:, :P, 30:34] = proj_own_sign * pm_f.unsqueeze(-1)
    tok8[:, :P, 34] = (t_need / 100.0).clamp(0.0, 5.0) * pm_f
    tok8[:, :P, 35] = (src_surplus / 100.0).clamp(0.0, 5.0) * pm_f
    tok8[:, :P, 36] = (neutral_roi / 5.0).clamp(0.0, 4.0) * pm_f
    tok8[:, :P, 37] = contested * pm_f
    tok8[:, :P, 38] = my_first * pm_f
    tok8[:, :P, 39] = prod_share * pm_f

    my_tot_ships = (glob[:, 3] * 500.0).clamp(min=1.0).unsqueeze(1)
    tok8[:, :P, 40] = (p_sh / my_tot_ships).clamp(0.0, 2.0) * pm_f
    tok8[:, :P, 41] = (proj_net[:, :, 1] / 50.0).clamp(-5.0, 5.0) * pm_f
    tok8[:, :P, 42] = (proj_net[:, :, 2] / 50.0).clamp(-5.0, 5.0) * pm_f
    tok8[:, :P, 43] = (inc1 / (p_sh + inc0 + 5.0)).clamp(0.0, 4.0) * pm_f
    tok8[:, :P, 44] = (inc0 / (p_sh + inc1 + 5.0)).clamp(0.0, 4.0) * pm_f
    tok8[:, :P, 45] = (den - dmy).clamp(-1.0, 1.0) * pm_f
    tok8[:, :P, 46] = (neutral_roi / (dmy * 4.0 + 0.5)).clamp(0.0, 5.0) * pm_f
    tok8[:, :P, 47] = (p_prod >= 95.0).float() * pm_f

    if T > P:
        f_tok = tok[:, P:].float()
        f_mask = tok_mask[:, P:].float()
        f_mine = f_tok[:, :, 2]
        f_sign = 2.0 * f_mine - 1.0
        f_sh = raw_ships[:, P:].float()
        f_tgt_safe = ftgt[:, P:].clamp(0, P - 1)
        f_has_tgt = (ftgt[:, P:] >= 0) & tok_mask[:, P:]
        f_ht_f = f_has_tgt.float()

        tgt_proj8 = torch.gather(proj_net[:, :, 2], 1, f_tgt_safe)
        tgt_bal = torch.gather(p_tok[:, :, 15] * 100.0, 1, f_tgt_safe)
        tgt_sh = torch.gather(p_sh, 1, f_tgt_safe)
        margin_without_me = f_sign * (tgt_proj8 - f_sign * f_sh)
        bal_without_me = f_sign * (tgt_bal - f_sign * f_sh)

        tok8[:, P:, 40] = (margin_without_me / 100.0).clamp(-5.0, 5.0) * f_ht_f
        tok8[:, P:, 41] = (margin_without_me > 5.0).float() * f_ht_f
        tok8[:, P:, 42] = (f_sh / my_tot_ships).clamp(0.0, 2.0) * f_mask
        tok8[:, P:, 43] = (f_sh / (tgt_sh + 5.0)).clamp(0.0, 4.0) * f_ht_f
        tok8[:, P:, 44] = (bal_without_me / 100.0).clamp(-5.0, 5.0) * f_ht_f
        tok8[:, P:, 45] = ((margin_without_me < 0.0) & ((f_sign * tgt_proj8) > 0.0)).float() * f_ht_f
        tok8[:, P:, 46] = (margin_without_me > 15.0).float() * f_ht_f
        tok8[:, P:, 47] = torch.tanh(f_sh / (tgt_sh + 10.0)) * f_ht_f

    glob8 = torch.zeros((B, GEN8_GLOB_DIM), dtype=dtype, device=dev)
    glob8[:, :GEN7_GLOB_DIM] = glob.float()
    glob8[:, 1] = torch.exp(-glob[:, 0].float() * 6.0)
    n_pl = planet_mask.float().sum(dim=1)
    glob8[:, 12] = n_pl / 32.0
    glob8[:, 13] = (map_diag.float() / 750.0).clamp(0.0, 2.0)
    my_pl_ships = (p_sh * p_mine * pm_f).sum(dim=1)
    my_all = (glob[:, 3].float() * 500.0).clamp(min=1.0)
    glob8[:, 14] = ((my_all - my_pl_ships) / my_all).clamp(0.0, 1.0)
    neut_prod = (p_prod * p_neut * pm_f).sum(dim=1)
    glob8[:, 15] = (neut_prod / tot_map_prod.squeeze(1)).clamp(0.0, 1.0)

    dx = raw_x.float().unsqueeze(2) - raw_x.float().unsqueeze(1)
    dy = raw_y.float().unsqueeze(2) - raw_y.float().unsqueeze(1)
    dist_u = torch.sqrt((dx * dx + dy * dy).clamp(min=1e-12))

    rad_all = torch.full((B, T), float(SHIP_RADIUS), dtype=dtype, device=dev)
    rad_all[:, :P] = raw_p_rad.float()
    surf_d = (dist_u - rad_all.unsqueeze(2) - rad_all.unsqueeze(1)).clamp(min=0.0)
    spd = fleet_speed.float().clamp(min=1e-3).view(B, 1, 1)
    surf_eta = surf_d / spd

    idx = torch.arange(T, device=dev).view(1, 1, T)
    ft_i = ftgt.unsqueeze(2)
    ft_j = ftgt.unsqueeze(1)
    is_ft = ((ft_i == idx) & (ft_i >= 0)).float()
    is_tf = is_ft.transpose(1, 2)
    eye = torch.eye(T, dtype=torch.bool, device=dev).unsqueeze(0)
    same_tgt = ((ft_i >= 0) & (ft_i == ft_j) & (~eye)).float()

    mine_all = tok[:, :, 2].float()
    enemy_all = tok[:, :, 3].float()
    same_own = (mine_all.unsqueeze(2) * mine_all.unsqueeze(1)) + (enemy_all.unsqueeze(2) * enemy_all.unsqueeze(1))
    opp_own = (mine_all.unsqueeze(2) * enemy_all.unsqueeze(1)) + (enemy_all.unsqueeze(2) * mine_all.unsqueeze(1))

    cur_eta_i = (tok[:, :, 28].float() * 20.0).unsqueeze(2)
    is_fleet_i = tok[:, :, 1].float().unsqueeze(2)
    is_pl_j = tok[:, :, 0].float().unsqueeze(1)
    redir_delta = is_fleet_i * is_pl_j * ((cur_eta_i - surf_eta) / 10.0).clamp(-2.0, 2.0)

    # Gen 8.6 cols 8..9 (Gen 8.5 automatically slices :8)
    en_fl_mask = (tok[:, :, 1] > 0.5) & (tok[:, :, 3] > 0.5) & tok_mask
    en_ft_eta = torch.where(
        (is_ft > 0.5) & en_fl_mask.unsqueeze(2),
        cur_eta_i.expand(-1, -1, T),
        torch.full_like(surf_eta, 99.0),
    )
    min_en_eta_j = en_ft_eta.min(dim=1).values
    has_en_threat_j = (min_en_eta_j < 90.0).float().unsqueeze(1)
    rel_arrival = has_en_threat_j * is_pl_j * torch.tanh((min_en_eta_j.unsqueeze(1) - surf_eta) / 5.0)

    my_fl_i = (tok[:, :, 1].float() * mine_all).unsqueeze(2)
    divert_race = my_fl_i * is_pl_j * torch.where(
        has_en_threat_j > 0.5,
        (surf_eta < min_en_eta_j.unsqueeze(1)).float(),
        (surf_eta <= 6.0).float() * (1.0 - mine_all.unsqueeze(1)),
    )

    pair_feat = torch.stack(
        [
            (surf_eta / 20.0).clamp(0.0, 2.0),
            (torch.log1p(surf_eta) / 3.0).clamp(0.0, 2.0),
            is_ft,
            is_tf,
            same_tgt,
            same_own,
            opp_own,
            redir_delta,
            rel_arrival,
            divert_race,
        ],
        dim=-1,
    )
    return tok8, glob8, pair_feat


def compute_gen8_sel_extra_batch(
    target_slot: torch.Tensor,
    rem_ships: torch.Tensor,
    raw_ships: torch.Tensor,
    raw_x: torch.Tensor,
    raw_y: torch.Tensor,
    raw_p_rad: torch.Tensor,
    raw_p_ships: torch.Tensor,
    raw_p_own_sign: torch.Tensor,
    ftgt: torch.Tensor,
    sel_mask: torch.Tensor,
    used_fleet: torch.Tensor,
    tok8: torch.Tensor,
    committed_to_tgt: torch.Tensor,
    map_diag: torch.Tensor,
    fleet_speed: torch.Tensor,
    max_p: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = raw_x.shape
    dev = raw_x.device
    b_idx = torch.arange(B, device=dev)
    safe_t = target_slot.clamp(0, max_p - 1)
    valid_t = (target_slot >= 0) & (target_slot < max_p)

    tx = raw_x[b_idx, safe_t].unsqueeze(1)
    ty = raw_y[b_idx, safe_t].unsqueeze(1)
    tr = raw_p_rad[b_idx, safe_t].unsqueeze(1)
    t_sign = raw_p_own_sign[b_idx, safe_t].unsqueeze(1)
    t_need = (tok8[b_idx, safe_t, 34] * 100.0).unsqueeze(1)
    t_comm = committed_to_tgt[b_idx, safe_t].unsqueeze(1)
    rem_need = (t_need - t_comm).clamp(min=0.0)

    dx = raw_x - tx
    dy = raw_y - ty
    dist = torch.sqrt((dx * dx + dy * dy).clamp(min=0.0))
    surf_dist = (dist - tr - float(SHIP_RADIUS)).clamp(min=0.0)
    eta = surf_dist / fleet_speed.unsqueeze(1).clamp(min=1e-3)

    is_fleet_b = torch.zeros((B, T), dtype=torch.float32, device=dev)
    if T > max_p:
        is_fleet_b[:, max_p:] = 1.0

    cur_eta = tok8[:, :, 28] * 20.0
    eta_delta = torch.where(is_fleet_b > 0.5, ((cur_eta - eta) / 10.0).clamp(-2.0, 2.0), torch.zeros_like(eta))

    ftgt_safe = ftgt.clamp(0, max_p - 1)
    cur_tgt_sign = torch.gather(raw_p_own_sign, 1, ftgt_safe)
    cur_tgt_sign = torch.where((is_fleet_b > 0.5) & (ftgt >= 0), cur_tgt_sign, torch.zeros_like(cur_tgt_sign))

    src_surplus_norm = torch.where(is_fleet_b > 0.5, torch.zeros_like(eta), tok8[:, :, 35])
    cur_tgt_margin_norm = torch.where(is_fleet_b > 0.5, tok8[:, :, 40], torch.zeros_like(eta))
    rem_frac = (rem_ships / raw_ships.clamp(min=1.0)).clamp(0.0, 1.0)
    is_threatened = torch.where(is_fleet_b > 0.5, torch.zeros_like(eta), (tok8[:, :, 43] > 0.5).float())

    ex = torch.stack(
        [
            (dist / map_diag.unsqueeze(1).clamp(min=1.0)).clamp(0.0, 1.5),
            (eta / 20.0).clamp(0.0, 2.0),
            is_fleet_b,
            eta_delta,
            (rem_ships / 100.0).clamp(0.0, 5.0),
            (rem_ships / (rem_need + 5.0)).clamp(0.0, 4.0),
            cur_tgt_sign,
            t_sign.expand(B, T),
            (rem_need / 100.0).clamp(0.0, 5.0).expand(B, T),
            src_surplus_norm.clamp(0.0, 5.0),
            cur_tgt_margin_norm.clamp(-5.0, 5.0),
            rem_frac,
            (t_comm / 100.0).clamp(0.0, 5.0).expand(B, T),
            is_threatened,
        ],
        dim=-1,
    )

    legal = sel_mask.clone()
    legal[:, :max_p] = legal[:, :max_p] & (rem_ships[:, :max_p] >= 1.0 - 1e-6)
    legal[b_idx, safe_t] = False
    if T > max_p:
        legal[:, max_p:] = legal[:, max_p:] & (~used_fleet[:, max_p:]) & (ftgt[:, max_p:] != safe_t.unsqueeze(1))
    legal = legal & valid_t.unsqueeze(1)
    return ex, legal


def compute_dynamic_legal_targets(
    planet_mask: torch.Tensor,
    sel_mask: torch.Tensor,
    rem_ships: torch.Tensor,
    used_tgt: torch.Tensor,
    used_fleet: torch.Tensor,
    ftgt: torch.Tensor,
    max_p: int,
) -> torch.Tensor:
    B, T = sel_mask.shape
    pl_avail = sel_mask[:, :max_p] & (rem_ships[:, :max_p] >= 1.0 - 1e-6)
    n_pl = pl_avail.sum(dim=1, keepdim=True)
    other_pl = (n_pl - pl_avail.long()) > 0

    if T > max_p:
        fl_avail = sel_mask[:, max_p:] & (~used_fleet[:, max_p:])
        n_fl = fl_avail.sum(dim=1, keepdim=True)
        f_tgt = ftgt[:, max_p:]
        p_idx = torch.arange(max_p, device=sel_mask.device).view(1, max_p, 1)
        same_fl = (fl_avail.unsqueeze(1) & (f_tgt.unsqueeze(1) == p_idx)).sum(dim=-1)
        other_fl = (n_fl - same_fl) > 0
        has_src = other_pl | other_fl
    else:
        has_src = other_pl

    return planet_mask & (~used_tgt) & has_src


def eval_heuristic(sim: GalconSim, player: int, horizon: int = 24) -> float:
    """Exact Python port of AClaybrook's ``sim_eval_heuristic`` (horizon=24 ticks)."""
    if sim.done:
        w = int(sim.winner())
        return 1.0 if w == player else (0.0 if w == 0 else -1.0)
    pids = sorted(sim.planets.keys())
    np_ = len(pids)
    if np_ == 0:
        return 0.0
    H = horizon if (0 < horizon <= 64) else 24
    opp = 2 if player == 1 else 1
    slot_of = {pid: i for i, pid in enumerate(pids)}

    own = [int(sim.planets[pid].owner) for pid in pids]
    sh = [float(sim.planets[pid].ships) for pid in pids]
    prod = [float(sim.planets[pid].production) for pid in pids]
    px = [float(sim.planets[pid].x) for pid in pids]
    py = [float(sim.planets[pid].y) for pid in pids]
    prad = [float(sim.planets[pid].radius) for pid in pids]

    my_now_sh = sum(sh[i] for i in range(np_) if own[i] == player)
    en_now_sh = sum(sh[i] for i in range(np_) if own[i] == opp)
    my_now_pr = sum(prod[i] for i in range(np_) if own[i] == player)
    en_now_pr = sum(prod[i] for i in range(np_) if own[i] == opp)

    arr_my = [[0.0] * (H + 1) for _ in range(np_)]
    arr_en = [[0.0] * (H + 1) for _ in range(np_)]
    tail_my = 0.0
    tail_en = 0.0
    spd_tick = max(1e-6, float(sim.fleet_speed) * float(sim.tick_dt))

    for fl in sim.fleets.values():
        fsh = float(fl.ships)
        if fl.owner == player:
            my_now_sh += fsh
        elif fl.owner == opp:
            en_now_sh += fsh
        ti = slot_of.get(fl.target)
        if ti is None:
            continue
        d = max(0.0, math.hypot(px[ti] - float(fl.x), py[ti] - float(fl.y)) - prad[ti] - SHIP_RADIUS)
        et = int(math.ceil(d / spd_tick))
        if et < 1:
            et = 1
        if et <= H:
            if fl.owner == player:
                arr_my[ti][et] += fsh
            elif fl.owner == opp:
                arr_en[ti][et] += fsh
        else:
            if fl.owner == player:
                tail_my += fsh
            elif fl.owner == opp:
                tail_en += fsh

    dt = float(sim.tick_dt)
    for t in range(1, H + 1):
        for i in range(np_):
            if own[i] != 0:
                sh[i] += (prod[i] / PRODUCTION_DIVISOR) * dt
            am = arr_my[i][t]
            ae = arr_en[i][t]
            if am == 0.0 and ae == 0.0:
                continue
            if own[i] == player:
                sh[i] += am
                if ae > 0.0:
                    if ae > sh[i]:
                        sh[i] = ae - sh[i]
                        own[i] = opp
                    else:
                        sh[i] -= ae
            elif own[i] == opp:
                sh[i] += ae
                if am > 0.0:
                    if am > sh[i]:
                        sh[i] = am - sh[i]
                        own[i] = player
                    else:
                        sh[i] -= am
            else:
                if am >= ae:
                    net = am - ae
                    if net > sh[i]:
                        sh[i] = net - sh[i]
                        own[i] = player
                    else:
                        sh[i] -= net
                else:
                    net = ae - am
                    if net > sh[i]:
                        sh[i] = net - sh[i]
                        own[i] = opp
                    else:
                        sh[i] -= net

    my_fut_sh = tail_my + sum(sh[i] for i in range(np_) if own[i] == player)
    en_fut_sh = tail_en + sum(sh[i] for i in range(np_) if own[i] == opp)
    my_fut_pr = sum(prod[i] for i in range(np_) if own[i] == player)
    en_fut_pr = sum(prod[i] for i in range(np_) if own[i] == opp)

    ship_adv = (my_now_sh - en_now_sh) / (my_now_sh + en_now_sh + 25.0)
    fship_adv = (my_fut_sh - en_fut_sh) / (my_fut_sh + en_fut_sh + 25.0)
    prod_adv = (my_now_pr - en_now_pr) / (my_now_pr + en_now_pr + 60.0)
    fprod_adv = (my_fut_pr - en_fut_pr) / (my_fut_pr + en_fut_pr + 60.0)
    return math.tanh(1.5 * (0.45 * ship_adv + 0.90 * fship_adv + 0.50 * prod_adv + 1.10 * fprod_adv))
