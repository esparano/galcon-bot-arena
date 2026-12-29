"""Live-board MiniZero Entity Transformer player (0-sim raw policy or N-sim Sampled Gumbel MCTS).

Operates directly on any ``galcon_bot_arena.sim.GalconSim`` snapshot (including arbitrary planet
counts 4..64 and live mid-flight fleets), matching ``GalconEnv::getEntityFeatures`` and
MiniZero's two-stage conditional 5%..100% send-percentage head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from galcon_bot_arena.sim.sim import Fleet, GalconSim, Order, Planet, RedirOrder, SendOrder

SHIP_RADIUS = 6.0
SHIP_TURN_RATE = math.pi * 40.0 / 32.0
BKT_LO_7 = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
BKT_HI_7 = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0, float("inf"))
BKT_LO_10 = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0)
BKT_HI_10 = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0, float("inf"))
_V2_SLICE_OFF = (-0.75, -0.25, 0.25, 0.85)
_V2_SLICE_WT = (0.20, 0.30, 0.30, 0.20)
_V2_SLICE_OFF_NP = np.array(_V2_SLICE_OFF, dtype=np.float64)
_V2_SLICE_WT_NP = np.array(_V2_SLICE_WT, dtype=np.float64)
_FB7_EDGES_NP = np.array((0.25, 0.75, 1.50, 3.00, 5.00, 8.00), dtype=np.float64)
_PB6_EDGES_NP = np.array((1.0, 2.0, 3.5, 5.5, 8.0), dtype=np.float64)
_TL_TRAJ_T = (0.5, 1.0, 2.0, 3.5, 6.0, 10.0)


def _find_fb7(t: float) -> int:
    if t < 0.25:
        return 0
    if t < 0.75:
        return 1
    if t < 1.50:
        return 2
    if t < 3.00:
        return 3
    if t < 5.00:
        return 4
    if t < 8.00:
        return 5
    return 6


def _find_pb6(t: float) -> int:
    if t < 1.0:
        return 0
    if t < 2.0:
        return 1
    if t < 3.5:
        return 2
    if t < 5.5:
        return 3
    if t < 8.0:
        return 4
    return 5


def _rank_fleets(
    fleets: List[Tuple[int, float, float, float, float, int, float]],
    max_per_side: int,
) -> List[Tuple[int, float, float, float, float, int, float]]:
    """Rank fleets matching GalconEnv::collectSortedFleets: descending ships (tie id asc),
    reserving top 35 largest + 15 most urgent ships/(eta+1) if > max_per_side."""
    # tuple: (id, ships, cx, cy, radius, tgt_idx, eta)
    fleets.sort(key=lambda f: (-f[1], f[0]))
    if len(fleets) > max_per_side:
        n_largest = min(35, max_per_side)
        tail = fleets[n_largest:]
        tail.sort(key=lambda f: (-(f[1] / (f[6] + 1.0)), -f[1], f[0]))
        return fleets[:n_largest] + tail[: max_per_side - n_largest]
    return fleets


def encode_entity_features(
    sim: GalconSim,
    player: int,
    *,
    max_planets: int = 64,
    max_fleets_per_side: int = 50,
    num_input_channels: int = 32,
    horizon_s: Optional[float] = None,
    feature_version: Optional[int] = None,
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Build exact MiniZero ``(1, C, P_max + 2*F_side, 1)`` entity tensor from a ``GalconSim``.

    Returns ``(state_tensor, planet_ids_in_slot_order, own_fleet_ids_in_slot_order)``.
    """
    ent_ch = num_input_channels - 2
    if feature_version is not None and int(feature_version) > 0:
        feat_ver = int(feature_version)
    else:
        feat_ver = {63: 2, 65: 3, 78: 4, 88: 5, 74: 6}.get(ent_ch, 1)
    is_v2_plus = feat_ver >= 2
    is_v6 = feat_ver == 6
    is_v7 = feat_ver == 7
    is_v6_or_7 = is_v6 or is_v7
    n_buckets = 0 if is_v2_plus else (ent_ch - 16) // 2
    b_lo = BKT_LO_10 if n_buckets == 10 else BKT_LO_7
    b_hi = BKT_HI_10 if n_buckets == 10 else BKT_HI_7
    n_tok = max_planets + 2 * max_fleets_per_side

    feat = np.zeros((num_input_channels, n_tok), dtype=np.float32)

    cur_player = int(player)
    opp_player = 3 - cur_player
    half_w = 0.5 * float(sim.width)
    half_h = 0.5 * float(sim.height)
    speed = max(1e-6, float(sim.fleet_speed))
    inv_speed = 1.0 / speed
    pos_scale = 1.0 / (4.0 * speed)

    pids = sorted(sim.planets.keys())[:max_planets]
    np_cnt = len(pids)
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}

    px = np.zeros(np_cnt, dtype=np.float64)
    py = np.zeros(np_cnt, dtype=np.float64)
    pr = np.zeros(np_cnt, dtype=np.float64)
    pown = np.zeros(np_cnt, dtype=np.int32)
    pships = np.zeros(np_cnt, dtype=np.float64)
    pprod = np.zeros(np_cnt, dtype=np.float64)

    total_all_ships = total_my_ships = total_en_ships = 0.0
    total_all_prod = total_my_prod = total_en_prod = 0.0

    for i, pid in enumerate(pids):
        p = sim.planets[pid]
        px[i] = float(p.x) - half_w
        py[i] = float(p.y) - half_h
        pr[i] = float(p.radius) if p.radius > 0 else (float(p.production) + 70.0) * 12.0 / 85.0
        pown[i] = int(p.owner)
        sh = max(0.0, float(p.ships))
        pd = max(0.0, float(p.production))
        pships[i] = sh
        pprod[i] = pd
        total_all_ships += sh
        total_all_prod += pd
        if pown[i] == cur_player:
            total_my_ships += sh
            total_my_prod += pd
        elif pown[i] == opp_player:
            total_en_ships += sh
            total_en_prod += pd

    inc_fr = np.zeros((np_cnt, max(1, n_buckets)), dtype=np.float64)
    inc_en = np.zeros((np_cnt, max(1, n_buckets)), dtype=np.float64)
    fr_list: List[Tuple[int, float, float, float, float, int, float]] = []
    en_list: List[Tuple[int, float, float, float, float, int, float]] = []

    for fid in sorted(sim.fleets.keys()):
        f = sim.fleets[fid]
        ti = pid_to_idx.get(int(f.target), -1)
        if ti < 0:
            continue
        cx = float(f.x) - half_w
        cy = float(f.y) - half_h
        sh = max(0.0, float(f.ships))
        dist = math.hypot(px[ti] - cx, py[ti] - cy)
        eta = max(0.0, dist - pr[ti] - SHIP_RADIUS) / speed
        is_fr = int(f.owner) == cur_player
        total_all_ships += sh
        if is_fr:
            total_my_ships += sh
            fr_list.append((int(f.id), sh, cx, cy, float(f.radius), ti, eta))
        else:
            total_en_ships += sh
            en_list.append((int(f.id), sh, cx, cy, float(f.radius), ti, eta))
        if not is_v2_plus:
            for b in range(n_buckets):
                if b_lo[b] <= eta < b_hi[b]:
                    if is_fr:
                        inc_fr[ti, b] += sh
                    else:
                        inc_en[ti, b] += sh
                    break

    fr_ranked = _rank_fleets(fr_list, max_fleets_per_side)
    en_ranked = _rank_fleets(en_list, max_fleets_per_side)

    inv_all_ships = 1.0 / max(total_all_ships, 1.0)
    inv_all_prod = 1.0 / max(total_all_prod, 1.0)
    my_ships_share = total_my_ships / max(total_my_ships + total_en_ships, 1.0)
    my_prod_share = total_my_prod / max(total_my_prod + total_en_prod, 1.0)
    t_now = float(sim.tick) * float(sim.tick_dt)
    if horizon_s is None or horizon_s <= 0:
        horizon_s = float(sim.max_ticks) * float(sim.tick_dt)
        if np_cnt <= 8 and horizon_s > 60.0:
            horizon_s = 25.0
    step_frac = 0.0 if not is_v2_plus else min(1.0, max(0.0, t_now / max(1.0, horizon_s)))
    num_planets_log = math.log(max(2, np_cnt)) / math.log(64.0)
    total_player_ships_log = math.log1p((total_my_ships + total_en_ships) / 100.0) / 3.0
    total_player_prod_log = math.log1p((total_my_prod + total_en_prod) / 200.0) / 3.0

    for i in range(np_cnt):
        wall_clear = max(0.0, min(half_w - abs(px[i]), half_h - abs(py[i]))) / speed
        ships_log_v = math.log1p(pships[i] / 25.0) / 3.0
        prod_v = pprod[i] / 100.0
        feat[0, i] = 1.0
        feat[1, i] = px[i] * pos_scale
        feat[2, i] = py[i] * pos_scale
        feat[3, i] = 1.0 if pown[i] == cur_player else 0.0
        feat[4, i] = 1.0 if pown[i] == opp_player else 0.0
        feat[5, i] = 1.0 if pown[i] == 0 else 0.0
        feat[6, i] = ships_log_v
        feat[7, i] = pships[i] * inv_all_ships
        feat[8, i] = pr[i] / speed
        feat[9, i] = total_player_ships_log if is_v2_plus else step_frac
        feat[10, i] = prod_v
        feat[11, i] = pprod[i] * inv_all_prod
        feat[12, i] = my_ships_share
        feat[13, i] = my_prod_share
        feat[14, i] = num_planets_log
        feat[15, i] = math.log1p(wall_clear) / 3.0
        if not is_v2_plus:
            for b in range(n_buckets):
                feat[16 + b, i] = math.log1p(inc_fr[i, b] / 25.0) / 3.0
                feat[16 + n_buckets + b, i] = math.log1p(inc_en[i, b] / 25.0) / 3.0
        else:
            feat[16, i] = total_player_prod_log
            feat[17, i] = ships_log_v if pown[i] == cur_player else 0.0
            feat[18, i] = ships_log_v if pown[i] == opp_player else 0.0
            feat[19, i] = ships_log_v if pown[i] == 0 else 0.0
            feat[20, i] = prod_v if pown[i] == cur_player else 0.0
            feat[21, i] = prod_v if pown[i] == opp_player else 0.0
            feat[22, i] = prod_v if pown[i] == 0 else 0.0

    if is_v2_plus:
        inc4_fr = np.zeros((np_cnt, 7), dtype=np.float64)
        inc4_en = np.zeros((np_cnt, 7), dtype=np.float64)
        near_f_fr = np.zeros((np_cnt, 7), dtype=np.float64)
        near_f_en = np.zeros((np_cnt, 7), dtype=np.float64)
        near_p_fr = np.zeros((np_cnt, 6), dtype=np.float64)
        near_p_en = np.zeros((np_cnt, 6), dtype=np.float64)
        en_2s_threat = np.zeros(np_cnt, dtype=np.float64)
        fr_2s_threat = np.zeros(np_cnt, dtype=np.float64)

        p_idx_arr = np.arange(np_cnt, dtype=np.int32)
        if np_cnt > 1:
            dx_pp = px[None, :] - px[:, None]
            dy_pp = py[None, :] - py[:, None]
            raw_dp = np.maximum(0.0, np.hypot(dx_pp, dy_pp) - pr[:, None] - pr[None, :])
            pb6_mat = np.searchsorted(_PB6_EDGES_NP, raw_dp * inv_speed, side="right")
            for own_val, dst_arr in ((cur_player, near_p_fr), (opp_player, near_p_en)):
                src_mask = (pown == own_val) & (pships > 0.0)
                if np.any(src_mask):
                    src_ids = np.nonzero(src_mask)[0]
                    for b in range(6):
                        m_b = (pb6_mat[src_ids] == b)
                        m_b[np.arange(len(src_ids)), src_ids] = False
                        dst_arr[:, b] = pships[src_ids] @ m_b

        inv_turn_rate = 1.0 / SHIP_TURN_RATE
        for fls, is_fr in ((fr_list, True), (en_list, False)):
            if not fls:
                continue
            f_sh = np.array([f[1] for f in fls], dtype=np.float64)
            pos_m = f_sh > 0.0
            if not np.any(pos_m):
                continue
            f_cx = np.array([f[2] for f in fls], dtype=np.float64)[pos_m]
            f_cy = np.array([f[3] for f in fls], dtype=np.float64)[pos_m]
            f_rad = np.array([f[4] for f in fls], dtype=np.float64)[pos_m]
            f_ti = np.array([f[5] for f in fls], dtype=np.int32)[pos_m]
            f_sh = f_sh[pos_m]
            n_fl = len(f_sh)

            valid_ti = (f_ti >= 0) & (f_ti < np_cnt)
            safe_ti = np.where(valid_ti, f_ti, 0)
            tdx = px[safe_ti] - f_cx
            tdy = py[safe_ti] - f_cy
            td2 = tdx * tdx + tdy * tdy
            has_h = valid_ti & (td2 > 1e-12)
            inv_td = np.where(has_h, 1.0 / np.sqrt(np.where(has_h, td2, 1.0)), 0.0)
            hx = tdx * inv_td
            hy = tdy * inv_td

            dx = px[None, :] - f_cx[:, None]
            dy = py[None, :] - f_cy[:, None]
            d = np.hypot(dx, dy)
            not_tgt = p_idx_arr[None, :] != f_ti[:, None]
            cos_a = np.clip((hx[:, None] * dx + hy[:, None] * dy) / np.where(d > 1e-6, d, 1.0), -1.0, 1.0)
            need_turn = has_h[:, None] & not_tgt & (d > 1e-6) & (cos_a < 0.999999)
            theta = np.arccos(np.where(need_turn, cos_a, 1.0))
            sin_a = np.sqrt(np.maximum(0.0, 1.0 - cos_a * cos_a))
            turn_dt = np.where(need_turn, np.maximum(0.0, theta - sin_a) * inv_turn_rate, 0.0)

            raw_eta_mid = np.maximum(0.0, d - pr[None, :] - SHIP_RADIUS) * inv_speed
            eff_mid_eta = raw_eta_mid + turn_dt * np.minimum(1.0, raw_eta_mid * 2.0)

            th_mask = eff_mid_eta < 2.0
            if is_v6_or_7:
                th_mask &= not_tgt
            if is_fr:
                fr_2s_threat += f_sh @ th_mask
            else:
                en_2s_threat += f_sh @ th_mask

            near_arr = near_f_fr if is_fr else near_f_en
            inc_arr = inc4_fr if is_fr else inc4_en
            multi_m = (f_sh >= 3.0) & (f_rad > 1.5)
            r_t = np.maximum(0.0, f_rad) * inv_speed

            if np.any(multi_m):
                m_sh = f_sh[multi_m]
                m_rt = r_t[multi_m]
                m_ti = f_ti[multi_m]
                m_raw = raw_eta_mid[multi_m]
                m_tdt = turn_dt[multi_m]
                for s_i in range(4):
                    w_vec = m_sh * _V2_SLICE_WT[s_i]
                    raw_e = np.maximum(0.0, m_raw + _V2_SLICE_OFF[s_i] * m_rt[:, None])
                    e_near = raw_e + m_tdt * np.minimum(1.0, raw_e * 2.0)
                    bins_n = np.searchsorted(_FB7_EDGES_NP, e_near, side="right")
                    for b in range(7):
                        near_arr[:, b] += w_vec @ (bins_n == b)
                    # Incoming to target planet only
                    v_m = (m_ti >= 0) & (m_ti < np_cnt)
                    if np.any(v_m):
                        rows_v = np.nonzero(v_m)[0]
                        t_v = m_ti[rows_v]
                        bins_i = np.searchsorted(_FB7_EDGES_NP, raw_e[rows_v, t_v], side="right")
                        np.add.at(inc_arr, (t_v, bins_i), w_vec[rows_v])

            single_m = ~multi_m
            if np.any(single_m):
                s_sh = f_sh[single_m]
                s_ti = f_ti[single_m]
                s_eff = eff_mid_eta[single_m]
                s_raw = raw_eta_mid[single_m]
                bins_n = np.searchsorted(_FB7_EDGES_NP, s_eff, side="right")
                for b in range(7):
                    near_arr[:, b] += s_sh @ (bins_n == b)
                v_s = (s_ti >= 0) & (s_ti < np_cnt)
                if np.any(v_s):
                    rows_v = np.nonzero(v_s)[0]
                    t_v = s_ti[rows_v]
                    bins_i = np.searchsorted(_FB7_EDGES_NP, s_raw[rows_v, t_v], side="right")
                    np.add.at(inc_arr, (t_v, bins_i), s_sh[rows_v])

        feat[23:30, :np_cnt] = np.where(inc4_fr > 0.0, np.log1p(inc4_fr * 0.04) / 3.0, 0.0).T
        feat[30:37, :np_cnt] = np.where(inc4_en > 0.0, np.log1p(inc4_en * 0.04) / 3.0, 0.0).T
        feat[37:44, :np_cnt] = np.where(near_f_fr > 0.0, np.log1p(near_f_fr * 0.04) / 3.0, 0.0).T
        feat[44:51, :np_cnt] = np.where(near_f_en > 0.0, np.log1p(near_f_en * 0.04) / 3.0, 0.0).T
        feat[51:57, :np_cnt] = np.where(near_p_fr > 0.0, np.log1p(near_p_fr * 0.04) / 3.0, 0.0).T
        feat[57:63, :np_cnt] = np.where(near_p_en > 0.0, np.log1p(near_p_en * 0.04) / 3.0, 0.0).T

        if is_v6_or_7:
            tl_by_planet: List[List[Tuple[float, float, int]]] = [[] for _ in range(np_cnt)]
            for fls, own_s in ((fr_list, 1), (en_list, -1)):
                for _fid, sh, cx, cy, rad, ti, eta_mid in fls:
                    if sh <= 0.0 or not (0 <= ti < np_cnt):
                        continue
                    r_t = max(0.0, rad) * inv_speed
                    if sh >= 3.0 and rad > 1.5:
                        for s_i in range(4):
                            e = max(0.0, eta_mid + _V2_SLICE_OFF[s_i] * r_t)
                            tl_by_planet[ti].append((e, sh * _V2_SLICE_WT[s_i], own_s))
                    else:
                        tl_by_planet[ti].append((eta_mid, sh, own_s))

            for t in range(np_cnt):
                arr = tl_by_planet[t]
                arr.sort(key=lambda x: x[0])
                t_own_raw = int(pown[t])
                init_owner = 1 if t_own_raw == cur_player else (-1 if t_own_raw == opp_player else 0)
                cur_owner = init_owner
                cur_ships = float(pships[t])
                prod_ps = float(pprod[t]) / 50.0
                cur_t = 0.0
                ever_my = cur_owner == 1
                min_net = cur_ships if ever_my else float("inf")
                ever_en = cur_owner == -1
                min_net_en = cur_ships if ever_en else float("inf")
                first_cap_owner = init_owner
                first_en = 1e9
                first_fr = 1e9
                traj = [0.0] * 6
                next_k = 0

                def _cur_signed() -> float:
                    return cur_ships if cur_owner == 1 else (-cur_ships if cur_owner == -1 else 0.0)

                def _adv_to(target_t: float) -> None:
                    nonlocal cur_t, cur_ships, next_k
                    while next_k < 6 and _TL_TRAJ_T[next_k] <= target_t:
                        dt = _TL_TRAJ_T[next_k] - cur_t
                        if dt > 1e-5 and cur_owner != 0:
                            cur_ships += prod_ps * dt
                        cur_t = _TL_TRAJ_T[next_k]
                        traj[next_k] = _cur_signed()
                        next_k += 1
                    dt = target_t - cur_t
                    if dt > 1e-5 and cur_owner != 0:
                        cur_ships += prod_ps * dt
                    cur_t = target_t

                for a_eta, a_sh, a_own in arr:
                    if a_own == -1 and a_eta < first_en:
                        first_en = a_eta
                    if a_own == 1 and a_eta < first_fr:
                        first_fr = a_eta
                    _adv_to(a_eta)
                    if cur_owner == 0:
                        if a_sh >= cur_ships:
                            cur_ships = a_sh - cur_ships
                            cur_owner = a_own
                        else:
                            cur_ships -= a_sh
                    elif cur_owner == a_own:
                        cur_ships += a_sh
                    else:
                        if a_sh > cur_ships:
                            cur_ships = a_sh - cur_ships
                            cur_owner = a_own
                        else:
                            cur_ships -= a_sh
                    if cur_owner == 1:
                        ever_my = True
                        if cur_ships < min_net:
                            min_net = cur_ships
                    elif ever_my:
                        neg = -cur_ships
                        if neg < min_net:
                            min_net = neg
                    if cur_owner == -1:
                        ever_en = True
                        if cur_ships < min_net_en:
                            min_net_en = cur_ships
                    elif ever_en:
                        neg = -cur_ships
                        if neg < min_net_en:
                            min_net_en = neg
                    if first_cap_owner == 0 and cur_owner != 0:
                        first_cap_owner = cur_owner

                end_t_sim = cur_t
                neu_rem = cur_ships if cur_owner == 0 else 0.0
                end_net = cur_ships if cur_owner == 1 else -cur_ships
                tl_min = min_net if ever_my else end_net
                first_hostile = first_en
                if is_v7:
                    if init_owner == 1:
                        tl_min = min_net
                        first_hostile = first_en
                    elif init_owner == -1:
                        tl_min = -min_net_en
                        first_hostile = first_fr
                    else:
                        tl_min = min_net if first_cap_owner == 1 else (-min_net_en if first_cap_owner == -1 else 0.0)
                        first_hostile = min(first_en, first_fr)
                if next_k < 6:
                    _adv_to(max(end_t_sim, _TL_TRAJ_T[5]))
                    while next_k < 6:
                        traj[next_k] = _cur_signed()
                        next_k += 1

                feat[63, t] = math.asinh(tl_min / 25.0) / 3.0
                feat[64, t] = math.asinh(end_net / 25.0) / 3.0
                feat[65, t] = math.log1p(neu_rem / 25.0) / 3.0
                feat[66, t] = math.exp(-first_hostile / 4.0) if first_hostile < 1e8 else 0.0
                for k_i in range(6):
                    feat[67 + k_i, t] = math.asinh(traj[k_i] / 25.0) / 3.0
                if t_own_raw == cur_player:
                    base_safe = min(float(pships[t]), max(0.0, min_net))
                    feat[73, t] = math.asinh((base_safe - float(en_2s_threat[t])) / 25.0) / 3.0
                elif is_v7 and t_own_raw == opp_player:
                    base_safe = min(float(pships[t]), max(0.0, min_net_en))
                    feat[73, t] = math.asinh((base_safe - float(fr_2s_threat[t])) / 25.0) / 3.0

    def _write_fleets(ranked: List[Tuple[int, float, float, float, float, int, float]], offset: int, is_fr: bool) -> None:
        for s, (_fid, sh, cx, cy, rad, ti, eta) in enumerate(ranked):
            tok = offset + s
            dx = px[ti] - cx
            dy = py[ti] - cy
            d = math.hypot(dx, dy)
            vx = dx / d if d > 1e-6 else 0.0
            vy = dy / d if d > 1e-6 else 0.0
            feat[0, tok] = 1.0
            feat[1, tok] = cx * pos_scale
            feat[2, tok] = cy * pos_scale
            feat[3, tok] = 1.0 if is_fr else 0.0
            feat[4, tok] = 0.0 if is_fr else 1.0
            feat[5, tok] = total_player_prod_log if is_v2_plus else 0.0
            feat[6, tok] = math.log1p(sh / 25.0) / 3.0
            feat[7, tok] = sh * inv_all_ships
            feat[8, tok] = rad / speed
            feat[9, tok] = total_player_ships_log if is_v2_plus else step_frac
            feat[10, tok] = vx
            feat[11, tok] = vy
            feat[12, tok] = math.log1p(eta) / 3.0
            feat[13, tok] = float(ti)
            feat[14, tok] = 1.0 if pown[ti] == cur_player else 0.0
            feat[15, tok] = 1.0 if pown[ti] == opp_player else 0.0
            feat[16, tok] = 1.0 if pown[ti] == 0 else 0.0
            feat[17, tok] = math.tanh((sh - pships[ti]) / 50.0)
            feat[18, tok] = my_ships_share
            feat[19, tok] = my_prod_share

    _write_fleets(fr_ranked, max_planets, True)
    _write_fleets(en_ranked, max_planets + max_fleets_per_side, False)

    # MiniZero P1/P2 turn-indicator planes
    if cur_player == 1:
        feat[ent_ch, :] = 1.0
    else:
        feat[ent_ch + 1, :] = 1.0

    own_fleet_ids = [f[0] for f in fr_ranked]
    tensor = torch.from_numpy(feat).unsqueeze(0).unsqueeze(-1)  # (1, C, N_tok, 1)
    return tensor, pids, own_fleet_ids


@dataclass
class _Node:
    player: int  # player to act at this node (1 or 2)
    is_half_ply: bool = False  # True = opponent simultaneous reply on pre-tick board (0 ticks elapsed)
    prior_logit: float = 0.0
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    value_eval: float = 0.0  # in self.player perspective
    children: Dict[Tuple[int, ...], "_Node"] = field(default_factory=dict)
    expanded: bool = False
    opp_candidates: Optional[List[Tuple[Tuple[int, ...], float]]] = None
    opp_pids: Optional[List[int]] = None
    opp_fids: Optional[List[int]] = None

    def q_value(self, fallback: float) -> float:
        if self.visit_count == 0:
            return fallback
        return self.value_sum / float(self.visit_count)


class MiniZeroEntityMCTSPlayer:
    """Plays any MiniZero Entity Transformer TorchScript checkpoint (.pt) on a live GalconSim.

    Supports both ``simulations=0`` (raw policy + conditional pct head) and ``simulations>0``
    (simultaneous-move 2-half-ply Sampled Gumbel AlphaZero MCTS with lazy opponent-policy caching,
    matching C++ ``minizero_galcon``; defaults to the calibrated ``<= 50 ms`` 1-thread CPU sweet
    spot: ``simulations=14``, ``sample_k=4``, ``c_scale=0.5``, ``gamma=0.998``).
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        simulations: int = 14,
        sample_k: int = 4,
        gumbel_m: Optional[int] = None,
        gamma: float = 0.998,
        c_visit: float = 50.0,
        c_scale: float = 0.5,
        root_use_eq14: Optional[bool] = None,
        prop_draw_mode: Optional[str] = None,
        sampled_with_replacement: bool = True,
        mask_prior_weight: float = 0.35,
        pct_prior_weight: float = 0.35,
        feature_version: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.simulations = max(0, int(simulations))
        self.sample_k = max(2, int(sample_k))
        self.gumbel_m = int(gumbel_m) if gumbel_m is not None else self.sample_k
        self.gamma = float(gamma)
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)
        self.root_use_eq14 = (0 < self.simulations <= 50) if root_use_eq14 is None else bool(root_use_eq14)
        if prop_draw_mode is None:
            self.prop_draw_mode = "dhondt" if self.sample_k <= 4 else "random"
        else:
            mode_norm = str(prop_draw_mode).strip().lower()
            if mode_norm not in ("dhondt", "random"):
                raise ValueError(f"Unsupported prop_draw_mode={prop_draw_mode!r} (expected 'dhondt' or 'random')")
            self.prop_draw_mode = mode_norm
        self.sampled_with_replacement = bool(sampled_with_replacement)
        self.mask_prior_weight = float(mask_prior_weight)
        self.pct_prior_weight = float(pct_prior_weight)
        self.device = torch.device(device)

        self.model = torch.jit.load(str(self.model_path), map_location=self.device)
        self.model.eval()

        self.num_input_channels = int(self.model.get_num_input_channels())
        if feature_version is not None and int(feature_version) > 0:
            self.feature_version: Optional[int] = int(feature_version)
        elif hasattr(self.model, "get_feature_version"):
            self.feature_version = int(self.model.get_feature_version())
        else:
            self.feature_version = None
        n_tok = int(self.model.get_input_channel_height())
        self.max_planets = 64
        self.max_fleets_per_side = (n_tok - self.max_planets) // 2
        self.num_send_pcts = int(self.model.get_num_send_pcts()) if hasattr(self.model, "get_num_send_pcts") else 1
        self.is_multiselect = bool(self.model.is_multiselect()) if hasattr(self.model, "is_multiselect") else False
        pair_size = int(self.model.get_pair_action_size())
        self.has_redirect = self.is_multiselect or (pair_size > 1 + self.max_planets * self.max_planets)
        self.last_value: Optional[float] = None
        self.last_action_value: Optional[float] = None

    def eval_value(self, sim: GalconSim, player: int, *, horizon_s: Optional[float] = None) -> float:
        """Evaluate raw network value from ``player``'s perspective in [-1, 1]."""
        if sim.done:
            return float(self._terminal_value(sim, player))
        state_t, _pids, _own_fids = encode_entity_features(
            sim,
            player,
            max_planets=self.max_planets,
            max_fleets_per_side=self.max_fleets_per_side,
            num_input_channels=self.num_input_channels,
            horizon_s=horizon_s,
            feature_version=self.feature_version,
        )
        state_t = state_t.to(self.device)
        with torch.no_grad():
            out = self.model(state_t)
            val_p1 = float(out["value"][0, 0].item())
        val_cur = val_p1 if player == 1 else -val_p1
        return max(-1.0, min(1.0, val_cur))

    def _evaluate(
        self,
        sim: GalconSim,
        player: int,
        horizon_s: Optional[float],
    ) -> Tuple[List[Tuple[Tuple[int, ...], float]], float, List[int], List[int]]:
        """Evaluate state for ``player``.

        Returns:
          - top_actions: list of action tuples sorted desc by logit:
            * single-select: ``(kind, src_slot, dst_slot, pct)`` (kind: 0=pass, 1=send, 2=redir)
            * multi-select : ``(3, pmask, dst_slot, pct, fmask)`` or ``(0, 0, -1, 50, 0)``
          - value_for_player: scalar value in ``player``'s perspective [-1, 1]
          - pids, own_fleet_ids: slot -> GalconSim ID mappings
        """
        state_t, pids, own_fids = encode_entity_features(
            sim,
            player,
            max_planets=self.max_planets,
            max_fleets_per_side=self.max_fleets_per_side,
            num_input_channels=self.num_input_channels,
            horizon_s=horizon_s,
            feature_version=self.feature_version,
        )
        state_t = state_t.to(self.device)
        with torch.no_grad():
            out = self.model(state_t)
            logits = out["policy_logit"][0].detach().cpu().numpy()
            val_p1 = float(out["value"][0, 0].item())
            val_cur = val_p1 if player == 1 else -val_p1
            pct_feat = out.get("pct_feat")
            ms_feat = out.get("ms_feat")

        P = len(pids)
        F_own = len(own_fids)
        max_p = self.max_planets
        max_f = self.max_fleets_per_side

        if self.is_multiselect and ms_feat is not None:
            pid_to_idx = {pid: idx for idx, pid in enumerate(pids)}
            own_planets = [
                i for i in range(P)
                if int(sim.planets[pids[i]].owner) == player and float(sim.planets[pids[i]].ships) >= 1.0
            ]
            fleet_tgts = [pid_to_idx.get(int(sim.fleets[fid].target), -1) for fid in own_fids]
            tgt_cands: List[Tuple[float, int]] = [(float(logits[0]), 0)]
            for j in range(P):
                has_p = any(i != j for i in own_planets)
                has_f = bool(sim.allow_redirect and any(ft != j for ft in fleet_tgts))
                if has_p or has_f:
                    tgt_cands.append((float(logits[1 + j]), j + 1))

            # Exact C++ MiniZero Hubert et al. i.i.d. sampling with replacement + IS-corrected prior
            # (matches zero_actor.cpp: greedy first draw per target, stochastic mask/pct on repeat draws,
            # w_mask=0.35, w_pct=0.35, policy_logit=log(prior)).
            if self.simulations > 0 and self.sampled_with_replacement:
                raw_lg = np.array([c[0] for c in tgt_cands], dtype=np.float64)
                raw_lg -= float(raw_lg.max())
                pi_tgt = np.exp(raw_lg)
                pi_tgt /= float(pi_tgt.sum())

                # Deterministic per-state seed so replays and arena matches stay 100% reproducible
                ship_hash = int(round(sum(float(sim.planets[pid].ships) for pid in pids) * 100.0)) & 0xFFFFFFFF
                seed_val = (
                    (int(sim.tick) * 2654435761)
                    ^ (int(player) * 2246822519)
                    ^ (len(sim.fleets) * 3266489917)
                    ^ ship_hash
                ) & 0xFFFFFFFF
                rng = np.random.default_rng(seed_val)
                K = self.sample_k
                use_prop_dhondt = (self.prop_draw_mode == "dhondt")
                if use_prop_dhondt:
                    # Deterministic D'Hondt highest-averages target apportionment (argmax pi_tgt[j] / (cnt[j] + 1)):
                    # guarantees the #1 target is never dropped at low K<=4 (+29 Elo standalone, +48 Elo stacked w/ Eq. 14).
                    alloc_cnt = [0] * len(tgt_cands)
                    drawn_tpos: List[int] = []
                    for _ in range(K):
                        best_j = 0
                        best_sc = -1.0
                        for j in range(len(tgt_cands)):
                            sc = float(pi_tgt[j]) / float(alloc_cnt[j] + 1)
                            if sc > best_sc:
                                best_sc = sc
                                best_j = j
                        alloc_cnt[best_j] += 1
                        drawn_tpos.append(best_j)
                else:
                    drawn_tpos = rng.choice(len(tgt_cands), size=K, replace=True, p=pi_tgt).tolist()

                uniq_nonpass_tpos: List[int] = []
                tpos_to_sel_idx: Dict[int, int] = {}
                for tp in drawn_tpos:
                    if tgt_cands[tp][1] > 0 and tp not in tpos_to_sel_idx:
                        tpos_to_sel_idx[tp] = len(uniq_nonpass_tpos)
                        uniq_nonpass_tpos.append(tp)

                sel_all = None
                if uniq_nonpass_tpos:
                    tgt_ids = [tgt_cands[tp][1] - 1 for tp in uniq_nonpass_tpos]
                    tgt_t = torch.tensor([tgt_ids], dtype=torch.long, device=self.device)
                    with torch.no_grad():
                        sel_all = self.model.score_multiselect_sel(ms_feat, tgt_t, P, F_own)[0].detach().cpu().numpy()

                def _log_sigmoid(x: float) -> float:
                    return -math.log1p(math.exp(-x)) if x >= 0.0 else x - math.log1p(math.exp(x))

                draw_cnt_by_tpos: Dict[int, int] = {}
                # Each draw record: [tpos, dst_idx, pmask, fmask, mean_bern_lp, greedy_pct]
                draw_recs: List[List[Any]] = []
                pct_draw_indices: List[int] = []
                pct_tgts: List[int] = []
                pct_bits: List[List[float]] = []

                for tp in drawn_tpos:
                    tid = tgt_cands[tp][1]
                    if tid == 0:
                        draw_recs.append([tp, -1, 0, 0, 0.0, True])
                        continue
                    t = tid - 1
                    dc = draw_cnt_by_tpos.get(tp, 0)
                    draw_cnt_by_tpos[tp] = dc + 1
                    greedy_draw = (dc == 0)
                    sl = sel_all[tpos_to_sel_idx[tp]]  # type: ignore[index]

                    legal_p = [i for i in own_planets if i != t]
                    legal_f = [s for s in range(F_own) if fleet_tgts[s] != t] if sim.allow_redirect else []
                    n_legal = max(1, len(legal_p) + len(legal_f))

                    pmask = 0
                    fmask = 0
                    best_l = -1e30
                    best_is_f = False
                    best_idx = -1
                    for i in legal_p:
                        v = float(sl[i])
                        if greedy_draw:
                            if v > 0.0:
                                pmask |= 1 << i
                        else:
                            prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, v))))
                            if float(rng.random()) < prob:
                                pmask |= 1 << i
                        if v > best_l:
                            best_l, best_is_f, best_idx = v, False, i
                    for s in legal_f:
                        v = float(sl[P + s])
                        if greedy_draw:
                            if v > 0.0:
                                fmask |= 1 << s
                        else:
                            prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, v))))
                            if float(rng.random()) < prob:
                                fmask |= 1 << s
                        if v > best_l:
                            best_l, best_is_f, best_idx = v, True, s
                    if pmask == 0 and fmask == 0 and best_idx >= 0:
                        if best_is_f:
                            fmask |= 1 << best_idx
                        else:
                            pmask |= 1 << best_idx

                    sum_lp = 0.0
                    for i in legal_p:
                        v = float(sl[i])
                        sum_lp += _log_sigmoid(v) if (pmask & (1 << i)) else _log_sigmoid(-v)
                    for s in legal_f:
                        v = float(sl[P + s])
                        sum_lp += _log_sigmoid(v) if (fmask & (1 << s)) else _log_sigmoid(-v)
                    mean_bern_lp = sum_lp / float(n_legal)

                    rec_i = len(draw_recs)
                    draw_recs.append([tp, t, pmask, fmask, mean_bern_lp, greedy_draw])
                    if pmask != 0 and self.num_send_pcts > 1:
                        pct_draw_indices.append(rec_i)
                        pct_tgts.append(t)
                        pct_bits.append([1.0 if (pmask & (1 << i)) else 0.0 for i in range(P)])

                pct_for_draw: Dict[int, Tuple[int, float]] = {}  # rec_i -> (pct_val, log_pi_pct)
                if pct_draw_indices:
                    ptgt_t = torch.tensor([pct_tgts], dtype=torch.long, device=self.device)
                    pm_t = torch.tensor([pct_bits], dtype=torch.float32, device=self.device)
                    with torch.no_grad():
                        plogits = self.model.score_multiselect_pct(ms_feat, ptgt_t, pm_t)[0].detach().cpu().numpy()
                    for loc_i, rec_i in enumerate(pct_draw_indices):
                        pmask = int(draw_recs[rec_i][2])
                        greedy_pct = bool(draw_recs[rec_i][5])
                        min_pct = self.num_send_pcts
                        for i in own_planets:
                            if (pmask & (1 << i)) == 0:
                                continue
                            sh = float(sim.planets[pids[i]].ships)
                            for k_i in range(self.num_send_pcts):
                                if math.floor(sh * (k_i + 1) / float(self.num_send_pcts)) >= 1.0:
                                    if k_i < min_pct:
                                        min_pct = k_i
                                    break
                        if min_pct >= self.num_send_pcts:
                            min_pct = 0
                        legal_pl = plogits[loc_i, min_pct : self.num_send_pcts].astype(np.float64)
                        max_pl = float(legal_pl.max())
                        ex_pl = np.exp(legal_pl - max_pl)
                        sum_ex = float(ex_pl.sum())
                        log_z_pl = max_pl + math.log(sum_ex)
                        if greedy_pct:
                            rel_k = int(np.argmax(legal_pl))
                        else:
                            probs_pl = ex_pl / sum_ex
                            rel_k = int(rng.choice(len(legal_pl), p=probs_pl))
                        best_k = min_pct + rel_k
                        log_pi_pct = float(legal_pl[rel_k]) - log_z_pl
                        pct_val = int(round((best_k + 1) * 100.0 / float(self.num_send_pcts)))
                        pct_for_draw[rec_i] = (pct_val, log_pi_pct)

                # Group draws by target, deduplicate (pct, pmask, fmask), compute exact IS empirical prior
                by_tpos: Dict[int, List[Tuple[Tuple[int, ...], float]]] = {}
                for rec_i, (tp, dst_i, pmask, fmask, mean_bern_lp, _gp) in enumerate(draw_recs):
                    if dst_i < 0:
                        act_t = (0, 0, -1, 50, 0)
                        ws = 0.0
                    else:
                        pct_val, log_pi_pct = pct_for_draw.get(rec_i, (50, 0.0))
                        act_t = (3, pmask, dst_i, pct_val, fmask)
                        ws = self.mask_prior_weight * mean_bern_lp + self.pct_prior_weight * log_pi_pct
                    by_tpos.setdefault(tp, []).append((act_t, ws))

                uniques: List[Tuple[Tuple[int, ...], float]] = []
                max_lw = -1e30
                for tp, items in by_tpos.items():
                    log_W_t = (
                        math.log(max(float(pi_tgt[tp]), 1e-12))
                        if use_prop_dhondt
                        else math.log(float(len(items)) / float(K))
                    )
                    sub_cnt: Dict[Tuple[int, ...], int] = {}
                    sub_ws: Dict[Tuple[int, ...], float] = {}
                    for act_t, ws in items:
                        sub_cnt[act_t] = sub_cnt.get(act_t, 0) + 1
                        if act_t not in sub_ws:
                            sub_ws[act_t] = ws
                    s_vals = [(act_t, math.log(float(cnt)) + sub_ws[act_t]) for act_t, cnt in sub_cnt.items()]
                    max_s = max(sv for _, sv in s_vals)
                    log_z_s = max_s + math.log(sum(math.exp(sv - max_s) for _, sv in s_vals))
                    for act_t, sv in s_vals:
                        lw = log_W_t + (sv - log_z_s)
                        uniques.append((act_t, lw))
                        if lw > max_lw:
                            max_lw = lw

                w_exps = [math.exp(lw - max_lw) for _, lw in uniques]
                sum_w = sum(w_exps) or 1.0
                actions_ms: List[Tuple[Tuple[int, ...], float]] = []
                for (act_t, _), we in zip(uniques, w_exps):
                    prior = we / sum_w
                    logit = math.log(max(prior, 1e-12))
                    actions_ms.append((act_t, logit))
                actions_ms.sort(key=lambda x: x[1], reverse=True)
                return actions_ms, val_cur, pids, own_fids

            tgt_cands.sort(key=lambda x: x[0], reverse=True)
            top_tgts = tgt_cands[: self.sample_k] if self.simulations > 0 else tgt_cands[:1]

            non_pass_pos = [idx for idx, (_, tid) in enumerate(top_tgts) if tid > 0]
            actions_ms = []
            sel_results: Dict[int, Tuple[int, int, int]] = {}  # pos -> (pmask, fmask, dst)
            if non_pass_pos:
                tgt_ids = [top_tgts[pos][1] - 1 for pos in non_pass_pos]
                tgt_t = torch.tensor([tgt_ids], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    sel_all = self.model.score_multiselect_sel(ms_feat, tgt_t, P, F_own)[0].detach().cpu().numpy()

                pct_positions: List[int] = []
                pct_tgts: List[int] = []
                pct_bits: List[List[float]] = []
                for loc_i, pos in enumerate(non_pass_pos):
                    t = tgt_ids[loc_i]
                    sl = sel_all[loc_i]
                    pmask = 0
                    fmask = 0
                    best_l = -1e30
                    best_is_f = False
                    best_idx = -1
                    for i in own_planets:
                        if i == t:
                            continue
                        v = float(sl[i])
                        if v > 0.0:
                            pmask |= 1 << i
                        if v > best_l:
                            best_l, best_is_f, best_idx = v, False, i
                    if sim.allow_redirect:
                        for s in range(F_own):
                            if fleet_tgts[s] == t:
                                continue
                            v = float(sl[P + s])
                            if v > 0.0:
                                fmask |= 1 << s
                            if v > best_l:
                                best_l, best_is_f, best_idx = v, True, s
                    if pmask == 0 and fmask == 0 and best_idx >= 0:
                        if best_is_f:
                            fmask |= 1 << best_idx
                        else:
                            pmask |= 1 << best_idx
                    sel_results[pos] = (pmask, fmask, t)
                    if pmask != 0 and self.num_send_pcts > 1:
                        pct_positions.append(pos)
                        pct_tgts.append(t)
                        pct_bits.append([1.0 if (pmask & (1 << i)) else 0.0 for i in range(P)])

                pct_for_pos: Dict[int, int] = {}
                if pct_positions:
                    ptgt_t = torch.tensor([pct_tgts], dtype=torch.long, device=self.device)
                    pm_t = torch.tensor([pct_bits], dtype=torch.float32, device=self.device)
                    with torch.no_grad():
                        plogits = self.model.score_multiselect_pct(ms_feat, ptgt_t, pm_t)[0].detach().cpu().numpy()
                    for loc_i, pos in enumerate(pct_positions):
                        pmask = sel_results[pos][0]
                        min_pct = self.num_send_pcts
                        for i in own_planets:
                            if (pmask & (1 << i)) == 0:
                                continue
                            sh = float(sim.planets[pids[i]].ships)
                            for k_i in range(self.num_send_pcts):
                                if math.floor(sh * (k_i + 1) / float(self.num_send_pcts)) >= 1.0:
                                    if k_i < min_pct:
                                        min_pct = k_i
                                    break
                        if min_pct >= self.num_send_pcts:
                            min_pct = 0
                        best_k = min_pct + int(np.argmax(plogits[loc_i, min_pct : self.num_send_pcts]))
                        pct_for_pos[pos] = int(round((best_k + 1) * 100.0 / float(self.num_send_pcts)))
            else:
                pct_for_pos = {}

            for pos, (lg, tid) in enumerate(top_tgts):
                if tid == 0:
                    actions_ms.append(((0, 0, -1, 50, 0), lg))
                else:
                    pmask, fmask, dst = sel_results[pos]
                    pct = pct_for_pos.get(pos, 50)
                    actions_ms.append(((3, pmask, dst, pct, fmask), lg))
            return actions_ms, val_cur, pids, own_fids

        cands: List[Tuple[float, int, int, int]] = [(float(logits[0]), 0, -1, -1)]
        send_m = logits[1 : 1 + max_p * max_p].reshape(max_p, max_p)
        for i in range(P):
            pl = sim.planets[pids[i]]
            if int(pl.owner) != player or float(pl.ships) < 1.0:
                continue
            for j in range(P):
                if i != j:
                    cands.append((float(send_m[i, j]), 1, i, j))

        if self.has_redirect and sim.allow_redirect and F_own > 0:
            redir_m = logits[1 + max_p * max_p :].reshape(max_f, max_p)
            pid_to_idx = {pid: idx for idx, pid in enumerate(pids)}
            for f_slot, fid in enumerate(own_fids):
                cur_tgt = pid_to_idx.get(int(sim.fleets[fid].target), -1)
                for j in range(P):
                    if j != cur_tgt:
                        cands.append((float(redir_m[f_slot, j]), 2, f_slot, j))

        cands.sort(key=lambda x: x[0], reverse=True)
        top_k = cands[: self.sample_k] if self.simulations > 0 else cands[:1]

        # Score conditional send percentages in one batched call for all send candidates
        send_indices = [idx for idx, (_, k, _, _) in enumerate(top_k) if k == 1]
        pcts = [50] * len(top_k)
        if send_indices and pct_feat is not None and self.num_send_pcts > 1:
            src_idx = torch.tensor([[top_k[i][2] for i in send_indices]], dtype=torch.long, device=self.device)
            dst_idx = torch.tensor([[top_k[i][3] for i in send_indices]], dtype=torch.long, device=self.device)
            with torch.no_grad():
                plogits = self.model.score_pct(pct_feat, src_idx, dst_idx)[0].detach().cpu().numpy()
            for loc_i, cand_i in enumerate(send_indices):
                src_slot = top_k[cand_i][2]
                ships = float(sim.planets[pids[src_slot]].ships)
                best_k = self.num_send_pcts - 1
                best_v = -1e30
                for k_i in range(self.num_send_pcts):
                    pct_val = int(round((k_i + 1) * 100.0 / self.num_send_pcts))
                    if math.floor(ships * pct_val / 100.0 + 0.5) < 1.0 and k_i < self.num_send_pcts - 1:
                        continue
                    v = float(plogits[loc_i, k_i])
                    if v > best_v:
                        best_v = v
                        best_k = k_i
                pcts[cand_i] = int(round((best_k + 1) * 100.0 / self.num_send_pcts))

        actions = [
            ((top_k[i][1], top_k[i][2], top_k[i][3], pcts[i]), top_k[i][0])
            for i in range(len(top_k))
        ]
        return actions, val_cur, pids, own_fids

    @staticmethod
    def _action_to_order(
        act: Tuple[int, ...],
        pids: List[int],
        own_fids: List[int],
    ) -> List[Order]:
        kind = act[0]
        if kind == 3:
            _, pmask, dst, pct, fmask = act
            if not (0 <= dst < len(pids)):
                return []
            dst_id = pids[dst]
            orders: List[Order] = []
            for i in range(len(pids)):
                if (pmask & (1 << i)) and i != dst:
                    orders.append(SendOrder(src_id=pids[i], dst_id=dst_id, percent=int(pct)))
            for s in range(len(own_fids)):
                if fmask & (1 << s):
                    orders.append(RedirOrder(fleet_id=own_fids[s], dst_id=dst_id))
            return orders
        src, dst, pct = act[1], act[2], act[3]
        if kind == 1 and 0 <= src < len(pids) and 0 <= dst < len(pids) and src != dst:
            return [SendOrder(src_id=pids[src], dst_id=pids[dst], percent=int(pct))]
        if kind == 2 and 0 <= src < len(own_fids) and 0 <= dst < len(pids):
            return [RedirOrder(fleet_id=own_fids[src], dst_id=pids[dst])]
        return []

    @staticmethod
    def _terminal_value(sim: GalconSim, player: int) -> float:
        w = sim.winner()
        if w == 0 and not sim.done:
            # Fallback if reached max_ticks without _check_terminal having run
            pr1 = math.floor(sim.total_production(1) * 100.0 + 0.5) / 100.0
            pr2 = math.floor(sim.total_production(2) * 100.0 + 0.5) / 100.0
            if pr1 != pr2:
                w = 1 if pr1 > pr2 else 2
            else:
                sh1 = math.floor(sim.total_ships(1) * 100.0 + 0.5) / 100.0
                sh2 = math.floor(sim.total_ships(2) * 100.0 + 0.5) / 100.0
                if sh1 != sh2:
                    w = 1 if sh1 > sh2 else 2
        if w == 0:
            return 0.0
        return 1.0 if w == player else -1.0

    @staticmethod
    def _expand_with_candidates(
        node: _Node,
        actions: List[Tuple[Tuple[int, ...], float]],
        val_cur: float,
        *,
        children_are_half_ply: bool,
    ) -> None:
        max_l = max(l for _, l in actions) if actions else 0.0
        exps = [math.exp(l - max_l) for _, l in actions]
        z = sum(exps) or 1.0
        next_player = 3 - node.player
        for (act, logit), e in zip(actions, exps):
            node.children[act] = _Node(
                player=next_player,
                is_half_ply=children_are_half_ply,
                prior_logit=logit,
                prior=e / z,
            )
        node.value_eval = val_cur
        node.expanded = True

    def _expand(
        self,
        node: _Node,
        sim: GalconSim,
        horizon_s: Optional[float],
        *,
        children_are_half_ply: bool = True,
    ) -> Tuple[float, List[int], List[int]]:
        actions, val_cur, pids, own_fids = self._evaluate(sim, node.player, horizon_s)
        self._expand_with_candidates(node, actions, val_cur, children_are_half_ply=children_are_half_ply)
        return val_cur, pids, own_fids

    def _ensure_opp_cache(self, node: _Node, sim: GalconSim, horizon_s: Optional[float]) -> None:
        """Compute and cache the opponent's policy ONCE on a full-ply board (matching C++ needsOppPolicy)."""
        if node.opp_candidates is not None:
            return
        opp_player = 3 - node.player
        opp_actions, _opp_val, opp_pids, opp_fids = self._evaluate(sim, opp_player, horizon_s)
        node.opp_candidates = opp_actions
        node.opp_pids = opp_pids
        node.opp_fids = opp_fids

    @staticmethod
    def _clamp_power_of_two(v: int) -> int:
        if v <= 1:
            return 1
        p = 1
        while p <= v // 2:
            p <<= 1
        return p

    def _sigma(self, q: float, max_visit: int) -> float:
        return (self.c_visit + float(max_visit)) * self.c_scale * q

    def _select_eq14_root_child(self, root: _Node) -> Tuple[int, ...]:
        """Danihelka et al. (2022) Eq. 14 anytime completed-Q root selection (matches C++ selectChildByGumbelCompletedQ)."""
        items = list(root.children.items())
        if len(items) == 1:
            return items[0][0]
        sum_n = 0.0
        max_n = 0
        pi_sum = 0.0
        q_sum = 0.0
        for _a, ch in items:
            n_i = ch.visit_count
            sum_n += float(n_i)
            if n_i > max_n:
                max_n = n_i
            if n_i > 0:
                q_i = -ch.q_value(-root.value_eval)
                pi_sum += ch.prior
                q_sum += ch.prior * q_i
        v_mix = (
            (root.value_eval + (sum_n / pi_sum) * q_sum) / (1.0 + sum_n)
            if (pi_sum > 1e-8 and sum_n > 0.0)
            else root.value_eval
        )
        scores: List[float] = []
        max_s = -1e30
        for _a, ch in items:
            cq = -ch.q_value(-root.value_eval) if ch.visit_count > 0 else v_mix
            s = ch.prior_logit + self._sigma(cq, max_n)
            scores.append(s)
            if s > max_s:
                max_s = s
        exps = [math.exp(s - max_s) for s in scores]
        inv_z = 1.0 / max(sum(exps), 1e-12)
        inv_denom = 1.0 / (1.0 + sum_n)
        best_a = items[0][0]
        best_gap = -1e30
        best_p = -1e30
        for (a, ch), w in zip(items, exps):
            gap = w * inv_z - float(ch.visit_count) * inv_denom
            if gap > best_gap or (gap == best_gap and ch.prior > best_p):
                best_gap = gap
                best_p = ch.prior
                best_a = a
        return best_a

    def act(self, sim: GalconSim, player: int, *, horizon_s: Optional[float] = None) -> List[Order]:
        if sim.done:
            tv = float(self._terminal_value(sim, player))
            self.last_value = tv
            self.last_action_value = tv
            return []
        if self.simulations <= 0:
            actions, val_cur, pids, own_fids = self._evaluate(sim, player, horizon_s)
            v_clamped = max(-1.0, min(1.0, float(val_cur)))
            self.last_value = v_clamped
            self.last_action_value = v_clamped
            if not actions:
                return []
            return self._action_to_order(actions[0][0], pids, own_fids)

        root = _Node(player=player, is_half_ply=False)
        _, root_pids, root_fids = self._expand(root, sim, horizon_s, children_are_half_ply=True)
        # Seed visit #1 with root.value_eval (exact match to C++ ZeroActor::afterNNEvaluation backup({root}, val))
        root.visit_count = 1
        root.value_sum = float(root.value_eval)
        if not root.children:
            v_clamped = max(-1.0, min(1.0, float(root.value_eval)))
            self.last_value = v_clamped
            self.last_action_value = v_clamped
            return []
        if len(root.children) == 1:
            v_clamped = max(-1.0, min(1.0, float(root.value_eval)))
            self.last_value = v_clamped
            self.last_action_value = v_clamped
            only_act = next(iter(root.children.keys()))
            return self._action_to_order(only_act, root_pids, root_fids)

        # Cache opponent policy ONCE on the exact pre-tick root board (shared across all K half-ply children)
        self._ensure_opp_cache(root, sim, horizon_s)

        max_sim = max(1, int(self.simulations))
        p_cache: Dict[int, Tuple[List[int], List[int]]] = {id(root): (root_pids, root_fids)}
        use_eq14_root = getattr(self, "root_use_eq14", 0 < max_sim <= 50)

        def _sort_by_gumbel_score(acts: List[Tuple[int, ...]]) -> List[Tuple[int, ...]]:
            max_n = max((ch.visit_count for ch in root.children.values()), default=0)

            def _key(a: Tuple[int, ...]) -> float:
                ch = root.children[a]
                if ch.visit_count <= 0:
                    return -1e30
                q_root = -ch.q_value(-root.value_eval)
                return ch.prior_logit + self._sigma(q_root, max_n)

            return sorted(acts, key=_key, reverse=True)

        if use_eq14_root:
            # Anytime Gumbel Eq. 14 completed-Q root + PUCT interior (beats fixed-budget SH at S<=50 & Ponder)
            active_acts = list(root.children.keys())
            for _ in range(max_sim):
                chosen = self._select_eq14_root_child(root)
                self._run_one_sim(sim, root, chosen, p_cache, horizon_s)
        else:
            # Exact C++ GumbelZero::sequentialHalving + selection schedule:
            raw_m = getattr(self, "gumbel_m", self.sample_k)
            gumbel_m = self._clamp_power_of_two(max(1, int(raw_m)))
            log2_m = math.log2(max(2, gumbel_m))
            active_acts = sorted(
                root.children.keys(),
                key=lambda a: root.children[a].prior_logit,
                reverse=True,
            )[:gumbel_m]
            sample_size = gumbel_m
            sim_budget = max(1, int(math.floor(max_sim / (log2_m * float(sample_size)))))

            for _ in range(max_sim):
                # Pick candidate with smallest visit_count (tie-break highest prior_logit), matching GumbelZero::selection
                active_acts.sort(key=lambda a: (root.children[a].visit_count, -root.children[a].prior_logit))
                self._run_one_sim(sim, root, active_acts[0], p_cache, horizon_s)

                if all(root.children[a].visit_count >= sim_budget for a in active_acts):
                    next_budget = int(math.floor(max_sim / (log2_m * float(sample_size) / 2.0)))
                    if next_budget > 0 and sample_size > 2:
                        sample_size = max(2, sample_size // 2)
                        active_acts = _sort_by_gumbel_score(active_acts)[:sample_size]
                        sim_budget = root.children[active_acts[0]].visit_count + next_budget

        # Final selection by completed-Q Gumbel score (matching C++ GumbelZero::decideActionNode)
        ranked_final = _sort_by_gumbel_score(active_acts)
        best_act = ranked_final[0]
        best_ch = root.children[best_act]
        self.last_value = max(-1.0, min(1.0, float(root.q_value(root.value_eval))))
        best_q = -best_ch.q_value(-root.value_eval) if best_ch.visit_count > 0 else float(root.q_value(root.value_eval))
        self.last_action_value = max(-1.0, min(1.0, float(best_q)))
        return self._action_to_order(best_act, root_pids, root_fids)

    @staticmethod
    def _select_puct_child(node: _Node, child_discount: float) -> Tuple[int, ...]:
        """Select interior child via exact C++ MiniZero PUCT + pessimistic FPU ((sum_q - 1) / (n_vis + 1))."""
        sum_q = 0.0
        n_vis = 0
        for cnode in node.children.values():
            if cnode.visit_count > 0:
                sum_q += -child_discount * (cnode.value_sum / float(cnode.visit_count))
                n_vis += 1
        init_q = (sum_q - 1.0) / float(n_vis + 1)
        total_sim = max(0, node.visit_count - 1)
        puct_bias = 1.25 + math.log((1.0 + float(total_sim) + 19652.0) / 19652.0)
        sqrt_n = math.sqrt(float(total_sim))
        best_u = -1e30
        best_p = -1e30
        best_a = next(iter(node.children.keys()))
        for ca, cnode in node.children.items():
            if cnode.visit_count > 0:
                q_parent = -child_discount * (cnode.value_sum / float(cnode.visit_count))
            else:
                q_parent = init_q
            u = q_parent + puct_bias * cnode.prior * sqrt_n / (1.0 + float(cnode.visit_count))
            if u > best_u or (u == best_u and cnode.prior > best_p):
                best_u = u
                best_p = cnode.prior
                best_a = ca
        return best_a

    def _run_one_sim(
        self,
        root_sim: GalconSim,
        root: _Node,
        first_act: Tuple[int, ...],
        p_cache: Dict[int, Tuple[List[int], List[int]]],
        horizon_s: Optional[float],
    ) -> None:
        sim = root_sim.clone()
        root_pids, root_fids = p_cache[id(root)]
        parent = root
        node = root.children[first_act]  # half-ply node (opponent reply on same pre-tick board)
        path: List[_Node] = [root, node]
        pending_player = root.player
        pending_orders = self._action_to_order(first_act, root_pids, root_fids)

        # Simultaneous 2-half-ply tree descent matching C++ GalconEnv::act() + MCTS::selectFromNode():
        # - Full-ply -> Half-ply: buffer player's action WITHOUT stepping physics (0 ticks elapsed).
        # - Half-ply -> Full-ply: expand opponent lazily from parent's cached opp_candidates (0 NN calls),
        #   pick opponent reply via PUCT (exact C++ pessimistic FPU), then commit BOTH players' actions
        #   simultaneously in 1 tick (0.25s).
        while True:
            if node.is_half_ply:
                if not node.expanded:
                    if parent.opp_candidates is None:
                        self._ensure_opp_cache(parent, sim, horizon_s)
                    assert parent.opp_candidates is not None and parent.opp_pids is not None and parent.opp_fids is not None
                    self._expand_with_candidates(
                        node,
                        parent.opp_candidates,
                        -parent.value_eval,
                        children_are_half_ply=False,
                    )
                    p_cache[id(node)] = (parent.opp_pids, parent.opp_fids)
                if not node.children:
                    leaf_val = node.value_eval
                    break
                # Full-ply child edge advances 1 tick -> discount by gamma (matching C++ getEdgeDiscount)
                best_a = self._select_puct_child(node, self.gamma)
                opp_pids, opp_fids = p_cache[id(node)]
                opp_orders = self._action_to_order(best_a, opp_pids, opp_fids)
                sim.step({pending_player: pending_orders, node.player: opp_orders})
                parent = node
                node = node.children[best_a]  # full-ply node (next tick)
                path.append(node)
                if sim.done or sim.tick >= sim.max_ticks:
                    leaf_val = self._terminal_value(sim, node.player)
                    break
                if not node.expanded:
                    leaf_val, c_pids, c_fids = self._expand(node, sim, horizon_s, children_are_half_ply=True)
                    p_cache[id(node)] = (c_pids, c_fids)
                    break
            else:
                # Interior expanded full-ply node: ensure opp policy is cached once, then buffer half-ply action
                if node.opp_candidates is None:
                    self._ensure_opp_cache(node, sim, horizon_s)
                if not node.children:
                    leaf_val = node.value_eval
                    break
                # Half-ply child edge advances 0 ticks -> discount 1.0 (matching C++ getEdgeDiscount)
                best_a = self._select_puct_child(node, 1.0)
                pids, fids = p_cache[id(node)]
                pending_player = node.player
                pending_orders = self._action_to_order(best_a, pids, fids)
                parent = node
                node = node.children[best_a]  # half-ply node
                path.append(node)

        # Backpropagate with exact C++ half-ply edge discount:
        # 1.0 across half-ply edges (0 ticks), gamma across full-ply edges (1 tick), flipping POV sign each edge.
        v = leaf_val
        for nd in reversed(path):
            nd.visit_count += 1
            nd.value_sum += v
            edge_disc = 1.0 if nd.is_half_ply else self.gamma
            v = -edge_disc * v
