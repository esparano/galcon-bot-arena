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
    DEFAULT_WEIGHTS_PATH,
    IM5_CTL_WEIGHTS_PATH,
    WAFFLENN_IM5_VERSION,
    WAFFLENN_MAIN_ONLY_VERSION,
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


class WaffleNNBot:
    """Waffle's Transformer RL bot (``reach6`` main net + ``opl1`` 10s opening net).

    Implements the ``GalconBot`` protocol (``reset()`` / ``act(sim, player)``).
    """

    def __init__(
        self,
        *,
        weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
        use_opening_net: bool = True,
        margin_hold: bool = True,
        swap_t: Optional[float] = None,
        version: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.use_opening_net = bool(use_opening_net)
        self.margin_hold = bool(margin_hold)
        self.swap_t = None if swap_t is None else float(swap_t)
        if version is not None:
            self.version = str(version)
        elif self.weights_path.resolve() == IM5_CTL_WEIGHTS_PATH.resolve():
            self.version = WAFFLENN_IM5_VERSION
        else:
            self.version = WAFFLENN_VERSION if self.use_opening_net else WAFFLENN_MAIN_ONLY_VERSION
        self._model: WaffleNNModel = load_waffle_nn_model(self.weights_path)
        self._mirror_cache: Dict[Tuple[object, ...], bool] = {}

    def reset(self) -> None:
        self._mirror_cache.clear()

    def _get_mirror(self, sim: GalconSim, player: int, planet_ids: Sequence[int]) -> bool:
        """Latch ego-centric x-mirror per ``(map_geometry, player)`` from starting home / top-prod planet.

        Keying on immutable map geometry (rather than ``id(sim)``) ensures callers that
        reconstruct a fresh ``GalconSim`` snapshot each tick (e.g. MiniZero's eval bridge)
        latch the starting side reliably even if the home planet is later lost, and avoids
        stale cache hits from Python ``id(sim)`` reuse across games.
        """
        if planet_ids:
            p0 = sim.planets[planet_ids[0]]
            p1 = sim.planets[planet_ids[1]] if len(planet_ids) > 1 else p0
            pl = sim.planets[planet_ids[-1]]
            geom_key: Tuple[object, ...] = (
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
        else:
            geom_key = (id(sim), int(player))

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

        # Fleet token slots: own fleets first, then enemy fleets, each in ascending ID order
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
        selok[:p_cnt] = (mine_p & (np.floor(p_ships + 0.5) > 0.0)).astype(np.float32)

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
            if sim.allow_redirect:
                selok[p_cnt:] = pf_mine.astype(np.float32)

            # Fleet reach features (columns 32..37) matching nnbot.vex lines 393..509
            if tf >= 38:
                g_mat = np.maximum(0.0, p_dist - p_rad[:, None] - p_rad[None, :]) / speed
                np.fill_diagonal(g_mat, 0.0)
                # Gap times from every active fleet q to every planet u: shape (nf, P)
                dfx = px[None, :] - f_x[:, None]
                dfy = py[None, :] - f_y[:, None]
                f_gap = np.maximum(0.0, np.sqrt(dfx * dfx + dfy * dfy) - p_rad[None, :] - _UNITR) / speed

                side_fleets = (
                    np.flatnonzero(f_mine),
                    np.flatnonzero(~f_mine),
                )
                p_idx_all = np.arange(p_cnt)

                # Group picked fleet indices by unique target planet j to avoid redundant Dijkstras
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

                            # Planet sources i != j owned by sd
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

        glob = np.array(
            [
                match_t / 300.0,
                my_ships / 500.0,
                en_ships / 500.0,
                my_prod / 500.0,
                en_prod / 500.0,
                my_n / 20.0,
                en_n / 20.0,
                (my_ships + 1.0) / (my_ships + en_ships + 2.0),
                (my_prod + 1.0) / (my_prod + en_prod + 2.0),
                float(f_cnt) / float(_MAXF),
            ],
            dtype=np.float32,
        )
        return planet_ids, fleet_ids, tok, ftgt, selok, glob

    def decide(self, sim: GalconSim, player: int) -> Tuple[List[int], List[int], Optional[ForwardResult]]:
        """Run observation and neural forward pass, returning ``(planet_ids, fleet_ids, ForwardResult | None)``."""
        if not any(p.owner == player for p in sim.planets.values()):
            return [], [], None
        planet_ids, fleet_ids, tok, ftgt, selok, glob = self.observe(sim, player)
        if not planet_ids:
            return planet_ids, fleet_ids, None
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
        )
        return planet_ids, fleet_ids, res

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        planet_ids, fleet_ids, res = self.decide(sim, player)
        if res is None or res.target_slot < 0:
            return []

        tn = planet_ids[res.target_slot]
        pct = res.percent
        p_cnt = len(planet_ids)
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

        if sim.allow_redirect:
            for k, fn in enumerate(fleet_ids):
                if not res.selected[p_cnt + k]:
                    continue
                fl = sim.fleets[fn]
                if fl.owner == player and fl.target != tn:
                    orders.append(RedirOrder(fleet_id=fn, dst_id=tn))

        return orders
