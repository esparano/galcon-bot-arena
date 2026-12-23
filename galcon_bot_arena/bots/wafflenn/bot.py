"""Waffle's Galcon neural network bot (``reach6`` + opening net ``opl1``) for ``GalconSim``.

Exact Python/NumPy port of ``galcon_nn_mod/nn/nnbot.vex`` + ``nn.vex`` + ``nnarcade.vex``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from galcon_bot_arena.sim import GalconSim, Order, RedirOrder, SendOrder

from .model import (
    AV1_S5_WEIGHTS_PATH,
    CE1B_WEIGHTS_PATH,
    CF1_A_WEIGHTS_PATH,
    CF2_B_WEIGHTS_PATH,
    CMB4_WEIGHTS_PATH,
    DEFAULT_WEIGHTS_PATH,
    EXPAND1_WEIGHTS_PATH,
    IM5_CTL_WEIGHTS_PATH,
    IM7_CTL_WEIGHTS_PATH,
    NORE1B_WEIGHTS_PATH,
    NS1_WEIGHTS_PATH,
    TUN2_WEIGHTS_PATH,
    WAFFLENN_AV1_S5_VERSION,
    WAFFLENN_CE1B_VERSION,
    WAFFLENN_CF1_A_VERSION,
    WAFFLENN_CF2_B_VERSION,
    WAFFLENN_CMB4_VERSION,
    WAFFLENN_EXPAND1_VERSION,
    WAFFLENN_IM5_VERSION,
    WAFFLENN_IM7_VERSION,
    WAFFLENN_MAIN_ONLY_VERSION,
    WAFFLENN_NORE1B_VERSION,
    WAFFLENN_NS1_VERSION,
    WAFFLENN_TUN2_VERSION,
    WAFFLENN_VERSION,
    ForwardResult,
    WaffleNNModel,
    load_waffle_nn_model,
)

_MAPW = 480.0
_MAPH = 320.0
_UNITR = 6.0
_SHAPEK = 1.75
_HOP = 0.25
_PRATE = 0.02
_NGRID = 81
_GRID_T = np.arange(_NGRID, dtype=np.float64) * 0.25
_MAXP = 200
_MAXF = 64
_HORIZON = np.array([1.0, 3.0, 8.0], dtype=np.float64)


def _reach_dij(
    np_cnt: int,
    g_mat: np.ndarray,
    rel: np.ndarray,
    shp: np.ndarray,
    j: int,
    sd: int,
    own_only: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reverse Dijkstra to target ``j`` matching ``nnbot.vex:reachDij`` exactly."""
    t_arr = np.full(np_cnt, 1e9, dtype=np.float64)
    c_arr = np.zeros(np_cnt, dtype=np.float64)
    done = np.zeros(np_cnt, dtype=bool)
    t_arr[j] = 0.0

    for _ in range(np_cnt):
        u = -1
        best_t = 1e8
        for i in range(np_cnt):
            if not done[i] and t_arr[i] < best_t:
                best_t = t_arr[i]
                u = i
        if u < 0:
            break
        done[u] = True
        relay_own = rel[u] == sd
        if u != j and own_only and not relay_own:
            continue
        hop = 0.0 if u == j else _HOP
        cu = c_arr[u] + (shp[u] if (u != j and not relay_own) else 0.0)
        cand_t = g_mat[:, u] + (hop + t_arr[u])
        improved = (~done) & (cand_t < t_arr)
        if np.any(improved):
            t_arr[improved] = cand_t[improved]
            c_arr[improved] = cu

    return t_arr, c_arr


def _reach_add_vec(
    ships: np.ndarray,
    t_own: np.ndarray,
    t_any: np.ndarray,
    c_any: np.ndarray,
    deadlines: np.ndarray,
) -> np.ndarray:
    """Vectorized ``nnbot.vex:reachAdd`` summed over sources for 3 deadlines ``(b0, b1, b2)``."""
    if len(ships) == 0:
        return np.zeros(3, dtype=np.float64)
    # Broadcast: sources (S, 1) vs deadlines (1, 3)
    s_col = ships[:, None]
    to_ok = t_own[:, None] <= deadlines[None, :]
    ta_ok = t_any[:, None] <= deadlines[None, :]
    any_val = np.maximum(0.0, s_col - c_any[:, None])
    contrib = np.where(to_ok, s_col, np.where(ta_ok, any_val, 0.0))
    return contrib.sum(axis=0)


def _grid_at(d: float) -> int:
    k = int(math.ceil(d / 0.25 - 1e-5))
    return 0 if k < 0 else k


def _grid_scan(x_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-planet running maximum scan matching ``nnbot.vex:gridScan``."""
    rmax = np.maximum.accumulate(x_mat, axis=1)
    cnt = np.sum(rmax < 0.5, axis=1).astype(np.float64)
    mx = rmax[:, -1]
    return cnt, mx


def _grow_cols(
    p_cnt: int,
    nf: int,
    g_mat: np.ndarray,
    f_gap: np.ndarray,
    p_rel: np.ndarray,
    p_ships: np.ndarray,
    p_prod: np.ndarray,
    inc0: np.ndarray,
    inc1: np.ndarray,
    eta0: np.ndarray,
    eta1: np.ndarray,
    f_ships: np.ndarray,
    f_mine: np.ndarray,
    f_tgt: np.ndarray,
    tok: np.ndarray,
) -> Tuple[float, float, float, float, float, float, float]:
    """Fill planet token cols 47..72 and return 7 growth globals matching ``nnbot.vex:growCols``."""
    inf0 = float(f_ships[f_mine].sum()) if nf > 0 else 0.0
    inf1 = float(f_ships[~f_mine].sum()) if nf > 0 else 0.0

    neut_prod = 0.0
    neut_mine = 0.0
    neut_theirs = 0.0

    # --- 47 payback, 48/49 capture times, 50 race, 51/52 garrisons within 10s
    for i in range(p_cnt):
        mine = p_rel[i] == 0
        enemy = p_rel[i] == 1
        neut = p_rel[i] == 2
        vis = float(p_ships[i])
        if not mine:
            tok[i, 47] = np.float32(min(vis / max(float(p_prod[i]) * _PRATE, 0.001), 60.0) / 60.0)
        cap0 = 20.0
        cap1 = 20.0
        near0 = 0.0
        near1 = 0.0
        for sd in (0, 1):
            owns = mine if sd == 0 else enemy
            inc_s = float(inc0[i]) if sd == 0 else float(inc1[i])
            inc_o = float(inc1[i]) if sd == 0 else float(inc0[i])
            eta_s = float(eta0[i]) if sd == 0 else float(eta1[i])
            if owns:
                need = -vis + inc_o - inc_s
            else:
                need = vis + 1.0 - inc_s
                if not neut:
                    need += inc_o

            other_mask = p_rel == sd
            if other_mask[i]:
                other_mask = other_mask.copy()
                other_mask[i] = False
            idx_o = np.flatnonzero(other_mask)
            if len(idx_o) > 0:
                ds = g_mat[idx_o, i]
                sv = p_ships[idx_o]
                near = float(sv[ds <= 10.0].sum())
            else:
                ds = np.empty(0, dtype=np.float64)
                sv = np.empty(0, dtype=np.float64)
                near = 0.0

            cp = 20.0
            if need <= 0.0:
                cp = 0.0 if owns else min(eta_s, 20.0)
            elif len(idx_o) > 0:
                order = np.lexsort((sv, ds))
                acc = 0.0
                for o_idx in order:
                    acc += float(sv[o_idx])
                    if acc >= need:
                        cp = min(float(ds[o_idx]), 20.0)
                        break

            if sd == 0:
                cap0, near0 = cp, near
            else:
                cap1, near1 = cp, near

        tok[i, 48] = np.float32(cap0 / 20.0)
        tok[i, 49] = np.float32(cap1 / 20.0)
        tok[i, 50] = np.float32((cap1 - cap0) / 20.0)
        tok[i, 51] = np.float32(near1 / 100.0)
        tok[i, 52] = np.float32(near0 / 100.0)
        if neut:
            pr = float(p_prod[i])
            neut_prod += pr
            if cap0 < cap1:
                neut_mine += pr
            if cap1 < cap0:
                neut_theirs += pr

    # --- 53..72: production-aware reinforcement over the 0..20s 0.25s grid
    j0 = np.zeros((p_cnt, _NGRID), dtype=np.float64)
    j1 = np.zeros((p_cnt, _NGRID), dtype=np.float64)
    s0 = np.zeros((p_cnt, _NGRID), dtype=np.float64)
    s1 = np.zeros((p_cnt, _NGRID), dtype=np.float64)
    l0 = np.zeros((p_cnt, _NGRID), dtype=np.float64)
    l1 = np.zeros((p_cnt, _NGRID), dtype=np.float64)
    lsl0 = np.zeros(p_cnt, dtype=np.float64)
    lsl1 = np.zeros(p_cnt, dtype=np.float64)
    nv = np.zeros(p_cnt, dtype=np.float64)
    kn0 = np.full(p_cnt, _NGRID - 1, dtype=np.intp)
    kn1 = np.full(p_cnt, _NGRID - 1, dtype=np.intp)

    p_gr = p_prod * _PRATE
    mine_idx = np.flatnonzero(p_rel == 0)
    enemy_idx = np.flatnonzero(p_rel == 1)
    neut_idx = np.flatnonzero(p_rel == 2)

    if len(mine_idx) > 0:
        j0[mine_idx, 0] = p_ships[mine_idx]
        s0[mine_idx, 0] = p_gr[mine_idx]
        l0[mine_idx, 0] = p_ships[mine_idx]
        lsl0[mine_idx] = p_gr[mine_idx]
    if len(enemy_idx) > 0:
        j1[enemy_idx, 0] = p_ships[enemy_idx]
        s1[enemy_idx, 0] = p_gr[enemy_idx]
        l1[enemy_idx, 0] = p_ships[enemy_idx]
        lsl1[enemy_idx] = p_gr[enemy_idx]
    if len(neut_idx) > 0:
        nv[neut_idx] = p_ships[neut_idx]

    # Scatter other owned planets onto the 0.25s grid
    for i in range(p_cnt):
        dm0 = 1e9
        dm1 = 1e9
        for j in mine_idx:
            if j == i:
                continue
            d = float(g_mat[j, i])
            if d < dm0:
                dm0 = d
            k = _grid_at(d)
            if k < _NGRID:
                gr = float(p_gr[j])
                j0[i, k] += float(p_ships[j]) - gr * d
                s0[i, k] += gr
        for j in enemy_idx:
            if j == i:
                continue
            d = float(g_mat[j, i])
            if d < dm1:
                dm1 = d
            k = _grid_at(d)
            if k < _NGRID:
                gr = float(p_gr[j])
                j1[i, k] += float(p_ships[j]) - gr * d
                s1[i, k] += gr
        if dm0 < 20.0:
            kn0[i] = min(_grid_at(dm0), _NGRID - 1)
        if dm1 < 20.0:
            kn1[i] = min(_grid_at(dm1), _NGRID - 1)

    if nf > 0:
        f_k_mat = np.maximum(0, np.ceil(f_gap / 0.25 - 1e-5).astype(np.intp))  # (nf, P)
        for q in range(nf):
            sh = float(f_ships[q])
            ft = int(f_tgt[q])
            ks = f_k_mat[q]
            valid_i = np.flatnonzero(ks < _NGRID)
            if f_mine[q]:
                if len(valid_i) > 0:
                    j0[valid_i, ks[valid_i]] += sh
                if ks[ft] < _NGRID:
                    l0[ft, ks[ft]] += sh
            else:
                if len(valid_i) > 0:
                    j1[valid_i, ks[valid_i]] += sh
                if ks[ft] < _NGRID:
                    l1[ft, ks[ft]] += sh

    av0 = np.cumsum(j0, axis=1) + np.cumsum(s0, axis=1) * _GRID_T[None, :]
    av1 = np.cumsum(j1, axis=1) + np.cumsum(s1, axis=1) * _GRID_T[None, :]
    lo0 = np.cumsum(l0, axis=1) + lsl0[:, None] * _GRID_T[None, :]
    lo1 = np.cumsum(l1, axis=1) + lsl1[:, None] * _GRID_T[None, :]
    nm = nv[:, None]

    capc0, best0 = _grid_scan(av0 - av1 - nm)
    capc1, best1 = _grid_scan(av1 - av0 - nm)
    frec0, peak0 = _grid_scan(av0 - nm - lo1)
    frec1, peak1 = _grid_scan(av1 - nm - lo0)

    p_rows = np.arange(p_cnt)
    tok[:p_cnt, 53] = (av0[:, 8] / 100.0).astype(np.float32)
    tok[:p_cnt, 54] = (av0[:, 16] / 100.0).astype(np.float32)
    tok[:p_cnt, 55] = (av0[:, 32] / 100.0).astype(np.float32)
    tok[:p_cnt, 56] = (av0[:, 64] / 100.0).astype(np.float32)
    tok[:p_cnt, 57] = (av1[:, 8] / 100.0).astype(np.float32)
    tok[:p_cnt, 58] = (av1[:, 16] / 100.0).astype(np.float32)
    tok[:p_cnt, 59] = (av1[:, 32] / 100.0).astype(np.float32)
    tok[:p_cnt, 60] = (av1[:, 64] / 100.0).astype(np.float32)

    tok[:p_cnt, 65] = (av0[p_rows, kn0] / 100.0).astype(np.float32)
    tok[:p_cnt, 66] = (av1[p_rows, kn0] / 100.0).astype(np.float32)
    tok[:p_cnt, 67] = (av0[p_rows, kn1] / 100.0).astype(np.float32)
    tok[:p_cnt, 68] = (av1[p_rows, kn1] / 100.0).astype(np.float32)

    not_mine = p_rel != 0
    not_enemy = p_rel != 1
    tok[:p_cnt, 61] = np.where(not_mine, np.minimum(capc0, _NGRID - 1) * 0.25 / 20.0, 0.0).astype(np.float32)
    tok[:p_cnt, 63] = np.where(not_mine, np.minimum(frec0, _NGRID - 1) * 0.25 / 20.0, 0.0).astype(np.float32)
    tok[:p_cnt, 71] = np.where(not_mine, np.clip(peak0 / 100.0, -3.0, 3.0), 0.0).astype(np.float32)

    tok[:p_cnt, 62] = np.where(not_enemy, np.minimum(capc1, _NGRID - 1) * 0.25 / 20.0, 0.0).astype(np.float32)
    tok[:p_cnt, 64] = np.where(not_enemy, np.minimum(frec1, _NGRID - 1) * 0.25 / 20.0, 0.0).astype(np.float32)
    tok[:p_cnt, 72] = np.where(not_enemy, np.clip(peak1 / 100.0, -3.0, 3.0), 0.0).astype(np.float32)

    tok[:p_cnt, 69] = np.clip(best0 / 100.0, -3.0, 3.0).astype(np.float32)
    tok[:p_cnt, 70] = np.clip(best1 / 100.0, -3.0, 3.0).astype(np.float32)

    en_thr = (p_rel == 1) & (peak0 > 0.0)
    my_thr = (p_rel == 0) & (peak1 > 0.0)
    thr0 = float(np.minimum(peak0[en_thr], 300.0).sum()) if np.any(en_thr) else 0.0
    thr1 = float(np.minimum(peak1[my_thr], 300.0).sum()) if np.any(my_thr) else 0.0

    return (
        inf0 / 500.0,
        inf1 / 500.0,
        neut_prod / 500.0,
        neut_mine / 500.0,
        neut_theirs / 500.0,
        thr0 / 500.0,
        thr1 / 500.0,
    )


def _fleets_by_relevance(
    p_cnt: int,
    nf: int,
    px: np.ndarray,
    py: np.ndarray,
    p_rad: np.ndarray,
    p_rel: np.ndarray,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_ships: np.ndarray,
    f_mine: np.ndarray,
) -> np.ndarray:
    """Mark the ``_MAXF`` most relevant fleets matching ``nnbot.vex:fleetsByRelevance``."""
    del p_cnt
    sc = np.empty(nf, dtype=np.float64)
    mine_idx = np.flatnonzero(p_rel == 0)
    enemy_idx = np.flatnonzero(p_rel == 1)
    for q in range(nf):
        opp = enemy_idx if f_mine[q] else mine_idx
        if len(opp) > 0:
            dx = px[opp] - f_x[q]
            dy = py[opp] - f_y[q]
            best = float(np.maximum(0.0, np.sqrt(dx * dx + dy * dy) - p_rad[opp]).min())
        else:
            best = 0.0
        sc[q] = float(f_ships[q]) / (40.0 + best)
    # Highest score first, lowest index among equals (stable sort on -sc)
    order = np.argsort(-sc, kind="mergesort")[:_MAXF]
    keep = np.zeros(nf, dtype=bool)
    keep[order] = True
    return keep


class WaffleNNBot:
    """Waffle's Transformer RL bot (``reach6+opl1``, ``im5_ctl``, ``im7_ctl``, ``av1_s5``, ``ce1b``, etc.).

    Implements the ``GalconBot`` protocol (``reset()`` / ``act(sim, player)``).
    """

    def __init__(
        self,
        *,
        weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
        use_opening_net: bool = True,
        margin_hold: bool = True,
        limited: bool = False,
        locked: bool = False,
        no_own: bool = False,
        max_fleets: int = 0,
        fleet_rel: Optional[bool] = None,
        rate_me: float = 1.0,
        rate_other: float = 1.0,
        clock_limit: float = 0.0,
        swap_t: Optional[float] = None,
        version: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.use_opening_net = bool(use_opening_net)
        self.margin_hold = bool(margin_hold)
        self.limited = bool(limited)
        self.locked = bool(locked)
        self.no_own = bool(no_own)
        self.max_fleets = max(0, int(max_fleets))
        self.rate_me = float(rate_me)
        self.rate_other = float(rate_other)
        self.clock_limit = max(0.0, float(clock_limit))
        self.swap_t = None if swap_t is None else float(swap_t)
        resolved = self.weights_path.resolve()
        if version is not None:
            self.version = str(version)
        elif resolved == CMB4_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_CMB4_VERSION
        elif resolved == CF1_A_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_CF1_A_VERSION
        elif resolved == CF2_B_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_CF2_B_VERSION
        elif resolved == CE1B_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_CE1B_VERSION
        elif resolved == NORE1B_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_NORE1B_VERSION
        elif resolved == AV1_S5_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_AV1_S5_VERSION
        elif resolved == EXPAND1_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_EXPAND1_VERSION
        elif resolved == IM7_CTL_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_IM7_VERSION
        elif resolved == TUN2_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_TUN2_VERSION
        elif resolved == NS1_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_NS1_VERSION
        elif resolved == IM5_CTL_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_IM5_VERSION
        else:
            self.version = WAFFLENN_VERSION if self.use_opening_net else WAFFLENN_MAIN_ONLY_VERSION
        self._model: WaffleNNModel = load_waffle_nn_model(self.weights_path)
        self.fleet_rel = (self._model.gf >= 33) if fleet_rel is None else bool(fleet_rel)
        self._mirror_cache: Dict[Tuple[object, ...], bool] = {}
        self._track_state: Dict[Tuple[object, ...], Tuple[float, Dict[int, int], bool]] = {}

    def reset(self) -> None:
        self._mirror_cache.clear()
        self._track_state.clear()

    def _geom_key(self, sim: GalconSim, player: int, planet_ids: Sequence[int]) -> Tuple[object, ...]:
        if planet_ids:
            p0 = sim.planets[planet_ids[0]]
            p1 = sim.planets[planet_ids[1]] if len(planet_ids) > 1 else p0
            pl = sim.planets[planet_ids[-1]]
            return (
                round(float(sim.width), 2),
                round(float(sim.height), 2),
                len(planet_ids),
                int(p0.id),
                round(float(p0.x), 2),
                round(float(p0.y), 2),
                int(p1.id),
                round(float(p1.x), 2),
                round(float(p1.y), 2),
                int(pl.id),
                round(float(pl.x), 2),
                round(float(pl.y), 2),
                int(player),
            )
        return (id(sim), int(player))

    def _track_lost_planet(
        self, sim: GalconSim, player: int, planet_ids: Sequence[int], match_t: float
    ) -> bool:
        """Track whether ``player`` has lost any planet during this match (``nnbot.vex:Track``)."""
        gkey = self._geom_key(sim, player, planet_ids)
        prev = self._track_state.get(gkey)
        if sim.tick == 0 or prev is None or match_t < prev[0] - 0.5:
            owners = {pid: int(sim.planets[pid].owner) for pid in planet_ids}
            lost = False
        else:
            _, owners, lost = prev
            for pid in planet_ids:
                cur_ow = int(sim.planets[pid].owner)
                old_ow = owners.get(pid)
                if old_ow is not None and old_ow == player and cur_ow != player:
                    lost = True
                owners[pid] = cur_ow
        self._track_state[gkey] = (match_t, owners, lost)
        if len(self._track_state) > 64:
            self._track_state = {gkey: self._track_state[gkey]}
        return lost

    def _get_mirror(self, sim: GalconSim, player: int, planet_ids: Sequence[int]) -> bool:
        """Latch ego-centric x-mirror per ``(map_geometry, player)`` from starting home / top-prod planet.

        Keying on immutable map geometry (rather than ``id(sim)``) ensures callers that
        reconstruct a fresh ``GalconSim`` snapshot each tick (e.g. MiniZero's eval bridge)
        latch the starting side reliably even if the home planet is later lost, and avoids
        stale cache hits from Python ``id(sim)`` reuse across games.
        """
        geom_key = self._geom_key(sim, player, planet_ids)

        if sim.tick == 0 or geom_key not in self._mirror_cache:
            best_prod = -1.0
            best_x = 0.0
            for pid in planet_ids:
                p = sim.planets[pid]
                if p.owner == player and p.production > best_prod:
                    best_prod = float(p.production)
                    best_x = float(p.x)
            mirror = best_x > (float(sim.width) * 0.5)
            self._mirror_cache[geom_key] = mirror
            # Bound cache size in case a caller reuses one bot across thousands of sims without reset()
            if len(self._mirror_cache) > 64:
                self._mirror_cache = {geom_key: mirror}
        return self._mirror_cache[geom_key]

    def observe(
        self,
        sim: GalconSim,
        player: int,
        *,
        mirror: Optional[bool] = None,
    ) -> Tuple[List[int], List[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build exact network inputs matching ``nnbot.vex:Observe``.

        Returns ``(planet_ids, fleet_ids, tok, ftgt, selok, glob)``.
        """
        tf = self._model.tf
        speed = float(sim.fleet_speed)
        mirror_w = float(sim.width)
        match_t = float(sim.tick) * float(sim.tick_dt)

        planet_ids = sorted(sim.planets.keys())[:_MAXP]
        p_cnt = len(planet_ids)
        slot_of = {pid: idx for idx, pid in enumerate(planet_ids)}

        use_mirror = self._get_mirror(sim, player, planet_ids) if mirror is None else bool(mirror)

        # Planet arrays
        px = np.empty(p_cnt, dtype=np.float64)
        py = np.empty(p_cnt, dtype=np.float64)
        p_ships = np.empty(p_cnt, dtype=np.float64)
        p_prod = np.empty(p_cnt, dtype=np.float64)
        p_rad = np.empty(p_cnt, dtype=np.float64)
        p_rel = np.empty(p_cnt, dtype=np.int32)  # 0=mine, 1=enemy, 2=neutral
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

        # Aggregate active fleets targeting a known planet, sorted ascending by fleet ID
        all_fids = sorted(sim.fleets.keys())
        fl_id: List[int] = []
        fl_own: List[int] = []
        fl_tgt: List[int] = []
        fl_ships_l: List[float] = []
        fl_x_l: List[float] = []
        fl_y_l: List[float] = []
        fl_d_l: List[float] = []
        fl_r_l: List[float] = []

        for fid in all_fids:
            fl = sim.fleets[fid]
            ti = slot_of.get(fl.target)
            if ti is None:
                continue
            fx = float(fl.x)
            fy = float(fl.y)
            dist = math.hypot(px[ti] - fx, py[ti] - fy) - p_rad[ti] - _UNITR
            if dist < 0.0:
                dist = 0.0
            fl_id.append(fid)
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
        arr = np.zeros((p_cnt, 6), dtype=np.float64)

        if nf > 0:
            f_e0 = np.maximum(0.0, f_d - _SHAPEK * f_r) / speed
            f_e1 = np.maximum(0.0, f_d + _SHAPEK * f_r) / speed
            f_eta = f_d / speed
            f_mine = f_own == player

            # Arrival timeline over horizons (1, 3, 8s)
            span = f_e1 - f_e0  # (nf,)
            small = span < 0.001
            safe_span = np.where(small, 1.0, span)
            frac = np.where(
                small[:, None],
                (_HORIZON[None, :] >= f_e0[:, None]).astype(np.float64),
                np.clip((_HORIZON[None, :] - f_e0[:, None]) / safe_span[:, None], 0.0, 1.0),
            )  # (nf, 3)
            landed = f_ships[:, None] * frac

            for k in range(nf):
                ti = int(f_tgt[k])
                if f_mine[k]:
                    arr[ti, 0:3] += landed[k]
                    inc0[ti] += f_ships[k]
                    if f_eta[k] < eta0[ti]:
                        eta0[ti] = f_eta[k]
                else:
                    arr[ti, 3:6] += landed[k]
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

        mine_p = p_rel == 0
        enemy_p = p_rel == 1
        neut_p = p_rel == 2

        my_ships += float(p_ships[mine_p].sum())
        en_ships += float(p_ships[enemy_p].sum())
        my_prod = float(p_prod[mine_p].sum())
        en_prod = float(p_prod[enemy_p].sum())
        my_n = float(mine_p.sum())
        en_n = float(enemy_p.sum())

        # Fleet token slots: own fleets first, then enemy fleets, each in ascending ID order;
        # when fleet_rel is on and nf > _MAXF, keep the _MAXF most relevant fleets first.
        if self.fleet_rel and nf > _MAXF:
            keep_f = _fleets_by_relevance(p_cnt, nf, px, py, p_rad, p_rel, f_x, f_y, f_ships, f_mine)
            own_indices = [k for k in range(nf) if f_mine[k] and keep_f[k]]
            en_indices = [k for k in range(nf) if (not f_mine[k]) and keep_f[k]]
        else:
            own_indices = [k for k in range(nf) if f_mine[k]]
            en_indices = [k for k in range(nf) if not f_mine[k]]
        pick = (own_indices + en_indices)[:_MAXF]
        f_cnt = len(pick)
        fleet_ids = [fl_id[k] for k in pick]

        tn = p_cnt + f_cnt
        tok = np.zeros((tn, tf), dtype=np.float32)
        ftgt = np.full(tn, -1, dtype=np.int32)
        selok = np.zeros(tn, dtype=np.float32)

        # Pairwise planet center distances for dmy, den, and reach graph
        dx_p = px[:, None] - px[None, :]
        dy_p = py[:, None] - py[None, :]
        p_dist = np.sqrt(dx_p * dx_p + dy_p * dy_p)
        p_dist_no_self = p_dist.copy()
        np.fill_diagonal(p_dist_no_self, 1e9)

        dmy = p_dist_no_self[:, mine_p].min(axis=1) if np.any(mine_p) else np.full(p_cnt, 1e9, dtype=np.float64)
        den = p_dist_no_self[:, enemy_p].min(axis=1) if np.any(enemy_p) else np.full(p_cnt, 1e9, dtype=np.float64)

        ex_px = (mirror_w - px) if use_mirror else px
        bal = np.where(mine_p, p_ships, -p_ships) + inc0 - inc1

        # Fill planet token features (rows 0..P-1)
        tok[:p_cnt, 0] = 1.0
        tok[:p_cnt, 2] = mine_p.astype(np.float32)
        tok[:p_cnt, 3] = enemy_p.astype(np.float32)
        tok[:p_cnt, 4] = neut_p.astype(np.float32)
        tok[:p_cnt, 5] = (ex_px / _MAPW).astype(np.float32)
        tok[:p_cnt, 6] = (py / _MAPH).astype(np.float32)
        tok[:p_cnt, 7] = (p_prod / 100.0).astype(np.float32)
        tok[:p_cnt, 8] = (p_ships / 100.0).astype(np.float32)
        tok[:p_cnt, 9] = (np.log1p(p_ships) / 5.0).astype(np.float32)
        tok[:p_cnt, 10] = (p_rad / 30.0).astype(np.float32)
        tok[:p_cnt, 11] = (inc0 / 100.0).astype(np.float32)
        tok[:p_cnt, 12] = (inc1 / 100.0).astype(np.float32)
        tok[:p_cnt, 13] = (np.minimum(eta0, 20.0) / 20.0).astype(np.float32)
        tok[:p_cnt, 14] = (np.minimum(eta1, 20.0) / 20.0).astype(np.float32)
        tok[:p_cnt, 15] = (bal / 100.0).astype(np.float32)
        tok[:p_cnt, 16] = (np.minimum(dmy, _MAPW) / _MAPW).astype(np.float32)
        tok[:p_cnt, 17] = (np.minimum(den, _MAPW) / _MAPW).astype(np.float32)
        if tf >= 32:
            tok[:p_cnt, 24:30] = (arr / 100.0).astype(np.float32)
        if tf >= 73:
            selok[:p_cnt] = (mine_p & (p_ships >= 1.0) & (np.floor(p_ships + 0.5) > 0.0)).astype(np.float32)
        else:
            selok[:p_cnt] = (mine_p & (np.floor(p_ships + 0.5) > 0.0)).astype(np.float32)

        g_mat: Optional[np.ndarray] = None
        f_gap: Optional[np.ndarray] = None

        # Fill fleet token features (rows P..P+F-1)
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

            ex_fx = (mirror_w - pf_x) if use_mirror else pf_x
            tgt_rel = p_rel[pf_tgt]
            tgt_sign = np.where(tgt_rel == 0, 1.0, np.where(tgt_rel == 1, -1.0, 0.0))

            tok[p_cnt:, 1] = 1.0
            tok[p_cnt:, 2] = pf_mine.astype(np.float32)
            tok[p_cnt:, 3] = (~pf_mine).astype(np.float32)
            tok[p_cnt:, 5] = (ex_fx / _MAPW).astype(np.float32)
            tok[p_cnt:, 6] = (pf_y / _MAPH).astype(np.float32)
            tok[p_cnt:, 8] = (pf_ships / 100.0).astype(np.float32)
            tok[p_cnt:, 9] = (np.log1p(pf_ships) / 5.0).astype(np.float32)
            tok[p_cnt:, 18] = (ex_px[pf_tgt] / _MAPW).astype(np.float32)
            tok[p_cnt:, 19] = (py[pf_tgt] / _MAPH).astype(np.float32)
            tok[p_cnt:, 20] = (np.minimum(pf_eta, 20.0) / 20.0).astype(np.float32)
            tok[p_cnt:, 21] = tgt_sign.astype(np.float32)
            tok[p_cnt:, 22] = (p_ships[pf_tgt] / 100.0).astype(np.float32)
            ftgt[p_cnt:] = pf_tgt
            if tf >= 32:
                tok[p_cnt:, 23] = (pf_r / 30.0).astype(np.float32)
                tok[p_cnt:, 30] = (np.minimum(pf_e0, 20.0) / 20.0).astype(np.float32)
                tok[p_cnt:, 31] = (np.minimum(pf_e1, 20.0) / 20.0).astype(np.float32)
            if sim.allow_redirect and not self.limited:
                selok[p_cnt:] = pf_mine.astype(np.float32)

            # Fleet reach features (columns 32..37) matching nnbot.vex
            if tf >= 38:
                g_mat = np.maximum(0.0, p_dist - p_rad[:, None] - p_rad[None, :]) / speed
                np.fill_diagonal(g_mat, 0.0)
                dfx = px[None, :] - f_x[:, None]
                dfy = py[None, :] - f_y[:, None]
                f_gap = np.maximum(0.0, np.sqrt(dfx * dfx + dfy * dfy) - p_rad[None, :] - _UNITR) / speed

                side_fleets = (
                    np.flatnonzero(f_mine),
                    np.flatnonzero(~f_mine),
                )
                p_idx_all = np.arange(p_cnt)

                dij_cache: Dict[
                    int,
                    Tuple[
                        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                    ],
                ] = {}

                for k_slot, f_idx in enumerate(pick):
                    j = int(f_tgt[f_idx])
                    cached = dij_cache.get(j)
                    if cached is None:
                        hop_j = np.full(p_cnt, _HOP, dtype=np.float64)
                        hop_j[j] = 0.0
                        per_sd = []
                        for sd in (0, 1):
                            to_p, _ = _reach_dij(p_cnt, g_mat, p_rel, p_ships, j, sd, True)
                            ta_p, ca_p = _reach_dij(p_cnt, g_mat, p_rel, p_ships, j, sd, False)

                            src_p = np.flatnonzero((p_idx_all != j) & (p_rel == sd))
                            own_u = p_rel == sd
                            own_or_j = own_u | (p_idx_all == j)
                            ca_via_u = ca_p + np.where((p_idx_all != j) & (~own_u), p_ships, 0.0)

                            q_sd = side_fleets[sd]
                            if len(q_sd) > 0:
                                fg_sd = f_gap[q_sd]  # (nq, P)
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
                        cached = (per_sd[0], per_sd[1])  # type: ignore[assignment]
                        dij_cache[j] = cached

                    deadlines = np.array([f_e0[f_idx], f_eta[f_idx], f_e1[f_idx]], dtype=np.float64)
                    for sd in (0, 1):
                        src_p, to_p, ta_p, ca_p, q_sd, to_q, ta_q, ca_q = cached[sd]  # type: ignore[misc]
                        reach_vals = _reach_add_vec(p_ships[src_p], to_p[src_p], ta_p[src_p], ca_p[src_p], deadlines)
                        if len(q_sd) > 0:
                            if q_sd[0] <= f_idx <= q_sd[-1]:
                                keep = q_sd != f_idx
                                q_use = q_sd[keep]
                                reach_vals += _reach_add_vec(
                                    f_ships[q_use], to_q[keep], ta_q[keep], ca_q[keep], deadlines
                                )
                            else:
                                reach_vals += _reach_add_vec(f_ships[q_sd], to_q, ta_q, ca_q, deadlines)
                        base_col = 32 + sd * 3
                        tok[p_cnt + k_slot, base_col : base_col + 3] = (reach_vals / 100.0).astype(np.float32)

        if tf >= 73:
            lost_planet = self._track_lost_planet(sim, player, planet_ids, match_t)
            if g_mat is None:
                g_mat = np.maximum(0.0, p_dist - p_rad[:, None] - p_rad[None, :]) / speed
                np.fill_diagonal(g_mat, 0.0)
                if nf > 0:
                    dfx = px[None, :] - f_x[:, None]
                    dfy = py[None, :] - f_y[:, None]
                    f_gap = np.maximum(0.0, np.sqrt(dfx * dfx + dfy * dfy) - p_rad[None, :] - _UNITR) / speed
                else:
                    f_gap = np.empty((0, p_cnt), dtype=np.float64)
            assert f_gap is not None
            g13, g14, g15, g16, g17, g19, g20 = _grow_cols(
                p_cnt,
                nf,
                g_mat,
                f_gap,
                p_rel,
                p_ships,
                p_prod,
                inc0,
                inc1,
                eta0,
                eta1,
                f_ships,
                f_mine,
                f_tgt,
                tok,
            )
            any_neut = bool(np.any(neut_p))
            lock_val = 0.0
            if any_neut:
                if self.locked:
                    if my_ships > en_ships:
                        lock_val = 1.0
                elif not lost_planet:
                    lock_val = 1.0
            ng = max(21, self._model.gf)
            glob = np.zeros(ng, dtype=np.float32)
            if ng >= 33:
                gnd0 = float(p_ships[mine_p].sum())
                gnd1 = float(p_ships[enemy_p].sum())
                glob[21] = gnd0 / 500.0
                glob[22] = gnd1 / 500.0
                glob[23] = (my_ships - gnd0) / (my_ships + 1.0)
                glob[24] = (en_ships - gnd1) / (en_ships + 1.0)
                if p_cnt > 0:
                    dmax_p = float(p_dist.max()) if p_cnt > 1 else 0.0
                    glob[25] = (float(px.max()) - float(px.min())) / _MAPW
                    glob[26] = (float(py.max()) - float(py.min())) / _MAPH
                    glob[27] = dmax_p / _MAPW
                glob[28] = math.log2(max(1.0, self.rate_me)) / 3.0
                glob[29] = math.log2(max(1.0, self.rate_other)) / 3.0
                if self.clock_limit > 0.0:
                    rem = max(0.0, self.clock_limit - match_t)
                    glob[30] = 1.0
                    glob[31] = min(rem, 180.0) / 180.0
                    glob[32] = min(rem, 30.0) / 30.0
            glob[13] = g13
            glob[14] = g14
            glob[15] = g15
            glob[16] = g16
            glob[17] = g17
            glob[18] = lock_val
            glob[19] = g19
            glob[20] = g20
        else:
            glob = np.zeros(10, dtype=np.float32)

        glob[0] = match_t / 300.0
        glob[1] = my_ships / 500.0
        glob[2] = en_ships / 500.0
        glob[3] = my_prod / 500.0
        glob[4] = en_prod / 500.0
        glob[5] = my_n / 20.0
        glob[6] = en_n / 20.0
        glob[7] = (my_ships + 1.0) / (my_ships + en_ships + 2.0)
        glob[8] = (my_prod + 1.0) / (my_prod + en_prod + 2.0)
        glob[9] = float(f_cnt) / float(_MAXF)
        return planet_ids, fleet_ids, tok, ftgt, selok, glob

    def decide(self, sim: GalconSim, player: int) -> Tuple[List[int], List[int], Optional[ForwardResult]]:
        """Run observation and neural forward pass, returning ``(planet_ids, fleet_ids, ForwardResult | None)``."""
        if not any(p.owner == player for p in sim.planets.values()):
            return [], [], None
        planet_ids, fleet_ids, tok, ftgt, selok, glob = self.observe(sim, player)
        if not planet_ids:
            return planet_ids, fleet_ids, None
        if self.max_fleets > 0:
            own_fleets = sum(1 for fl in sim.fleets.values() if fl.owner == player)
            if own_fleets >= self.max_fleets:
                selok = selok.copy()
                selok[: len(planet_ids)] = np.float32(0.0)
        match_t = float(sim.tick) * float(sim.tick_dt)
        net_idx = self._model.net_index_for(
            match_t,
            use_opening_net=self.use_opening_net,
            swap_t=self.swap_t,
        )
        res = self._model.forward(
            len(planet_ids),
            len(fleet_ids),
            tok,
            ftgt,
            selok,
            glob,
            net_index=net_idx,
            margin_hold=self.margin_hold,
            limited=self.limited,
            locked=self.locked,
            no_own=self.no_own,
            one_source=(self.max_fleets > 0),
        )
        return planet_ids, fleet_ids, res

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        planet_ids, fleet_ids, res = self.decide(sim, player)
        if res is None or res.target_slot < 0:
            return []

        tn = planet_ids[res.target_slot]
        if self.no_own and sim.planets[tn].owner == player:
            return []
        pct = res.percent
        p_cnt = len(planet_ids)
        if self.max_fleets > 0:
            turns_fleet = any(bool(res.selected[p_cnt + k]) for k in range(len(fleet_ids)))
            if not turns_fleet:
                own_fleets = sum(1 for fl in sim.fleets.values() if fl.owner == player)
                if own_fleets >= self.max_fleets:
                    return []
        orders: List[Order] = []

        for i in range(p_cnt):
            if not res.selected[i]:
                continue
            pn = planet_ids[i]
            if pn == tn:
                continue
            p = sim.planets[pn]
            if p.owner != player:
                continue
            if math.floor(p.ships * pct / 100.0 + 0.5) <= 0.0:
                continue
            orders.append(SendOrder(src_id=pn, dst_id=tn, percent=pct))
            if self.limited:
                return orders

        if sim.allow_redirect and not self.limited:
            for k, fn in enumerate(fleet_ids):
                if not res.selected[p_cnt + k]:
                    continue
                fl = sim.fleets[fn]
                if fl.owner == player and fl.target != tn:
                    orders.append(RedirOrder(fleet_id=fn, dst_id=tn))

        return orders
