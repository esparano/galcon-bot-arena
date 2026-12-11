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
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Build exact MiniZero ``(1, C, P_max + 2*F_side, 1)`` entity tensor from a ``GalconSim``.

    Returns ``(state_tensor, planet_ids_in_slot_order, own_fleet_ids_in_slot_order)``.
    """
    ent_ch = num_input_channels - 2
    feat_ver = {63: 2, 65: 3, 78: 4, 88: 5, 74: 6}.get(ent_ch, 1)
    is_v2_plus = feat_ver >= 2
    is_v6 = feat_ver == 6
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

        for i in range(np_cnt):
            own = int(pown[i])
            if own != cur_player and own != opp_player:
                continue
            sh = float(pships[i])
            if sh <= 0.0:
                continue
            dst_arr = near_p_fr if own == cur_player else near_p_en
            for j in range(np_cnt):
                if i == j:
                    continue
                raw_d = max(0.0, math.hypot(px[j] - px[i], py[j] - py[i]) - pr[i] - pr[j])
                dst_arr[j, _find_pb6(raw_d * inv_speed)] += sh

        inv_turn_rate = 1.0 / SHIP_TURN_RATE
        for fls, is_fr in ((fr_list, True), (en_list, False)):
            near_arr = near_f_fr if is_fr else near_f_en
            inc_arr = inc4_fr if is_fr else inc4_en
            for _fid, sh, cx, cy, rad, ti, _eta in fls:
                if sh <= 0.0:
                    continue
                hx = hy = 0.0
                has_heading = False
                if 0 <= ti < np_cnt:
                    tdx = px[ti] - cx
                    tdy = py[ti] - cy
                    td2 = tdx * tdx + tdy * tdy
                    if td2 > 1e-12:
                        inv_td = 1.0 / math.sqrt(td2)
                        hx = tdx * inv_td
                        hy = tdy * inv_td
                        has_heading = True
                r_t = max(0.0, rad) * inv_speed
                multi = (sh >= 3.0) and (rad > 1.5)
                for j in range(np_cnt):
                    dx = px[j] - cx
                    dy = py[j] - cy
                    d = math.hypot(dx, dy)
                    turn_dt = 0.0
                    if has_heading and j != ti and d > 1e-6:
                        cos_a = max(-1.0, min(1.0, (hx * dx + hy * dy) / d))
                        if cos_a < 0.999999:
                            theta = math.acos(cos_a)
                            sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
                            turn_dt = max(0.0, theta - sin_a) * inv_turn_rate
                    raw_eta_mid = max(0.0, d - pr[j] - SHIP_RADIUS) * inv_speed
                    eff_mid_eta = raw_eta_mid + turn_dt * min(1.0, raw_eta_mid * 2.0)
                    if (not is_fr) and eff_mid_eta < 2.0 and ((not is_v6) or ti != j):
                        en_2s_threat[j] += sh
                    if multi:
                        for s_i in range(4):
                            raw_e = max(0.0, raw_eta_mid + _V2_SLICE_OFF[s_i] * r_t)
                            e_near = raw_e + turn_dt * min(1.0, raw_e * 2.0)
                            w = sh * _V2_SLICE_WT[s_i]
                            near_arr[j, _find_fb7(e_near)] += w
                            if j == ti:
                                inc_arr[j, _find_fb7(raw_e)] += w
                    else:
                        near_arr[j, _find_fb7(eff_mid_eta)] += sh
                        if j == ti:
                            inc_arr[j, _find_fb7(raw_eta_mid)] += sh

        for i in range(np_cnt):
            for b in range(7):
                if inc4_fr[i, b] > 0.0:
                    feat[23 + b, i] = math.log1p(inc4_fr[i, b] * 0.04) / 3.0
                if inc4_en[i, b] > 0.0:
                    feat[30 + b, i] = math.log1p(inc4_en[i, b] * 0.04) / 3.0
                if near_f_fr[i, b] > 0.0:
                    feat[37 + b, i] = math.log1p(near_f_fr[i, b] * 0.04) / 3.0
                if near_f_en[i, b] > 0.0:
                    feat[44 + b, i] = math.log1p(near_f_en[i, b] * 0.04) / 3.0
            for b in range(6):
                if near_p_fr[i, b] > 0.0:
                    feat[51 + b, i] = math.log1p(near_p_fr[i, b] * 0.04) / 3.0
                if near_p_en[i, b] > 0.0:
                    feat[57 + b, i] = math.log1p(near_p_en[i, b] * 0.04) / 3.0

        if is_v6:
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
                cur_owner = 1 if t_own_raw == cur_player else (-1 if t_own_raw == opp_player else 0)
                cur_ships = float(pships[t])
                prod_ps = float(pprod[t]) / 50.0
                cur_t = 0.0
                ever_my = cur_owner == 1
                min_net = cur_ships if ever_my else float("inf")
                first_en = 1e9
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

                end_t_sim = cur_t
                neu_rem = cur_ships if cur_owner == 0 else 0.0
                end_net = cur_ships if cur_owner == 1 else -cur_ships
                tl_min = min_net if ever_my else end_net
                if next_k < 6:
                    _adv_to(max(end_t_sim, _TL_TRAJ_T[5]))
                    while next_k < 6:
                        traj[next_k] = _cur_signed()
                        next_k += 1

                feat[63, t] = math.asinh(tl_min / 25.0) / 3.0
                feat[64, t] = math.asinh(end_net / 25.0) / 3.0
                feat[65, t] = math.log1p(neu_rem / 25.0) / 3.0
                feat[66, t] = math.exp(-first_en / 4.0) if first_en < 1e8 else 0.0
                for k_i in range(6):
                    feat[67 + k_i, t] = math.asinh(traj[k_i] / 25.0) / 3.0
                if t_own_raw == cur_player:
                    base_safe = min(float(pships[t]), max(0.0, tl_min))
                    feat[73, t] = math.asinh((base_safe - float(en_2s_threat[t])) / 25.0) / 3.0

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
    prior_logit: float = 0.0
    prior: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    value_eval: float = 0.0  # in self.player perspective
    children: Dict[Tuple[int, ...], "_Node"] = field(default_factory=dict)
    expanded: bool = False

    def q_value(self, fallback: float) -> float:
        if self.visit_count == 0:
            return fallback
        return self.value_sum / float(self.visit_count)


class MiniZeroEntityMCTSPlayer:
    """Plays any MiniZero Entity Transformer TorchScript checkpoint (.pt) on a live GalconSim.

    Supports both ``simulations=0`` (raw policy + conditional pct head) and ``simulations>0``
    (Sampled Gumbel AlphaZero MCTS defaulting to the calibrated ``<= 50 ms`` 1-thread CPU sweet
    spot: ``simulations=14``, ``sample_k=4``, ``c_scale=0.5``, ``gamma=0.995``).
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        simulations: int = 14,
        sample_k: int = 4,
        gamma: float = 0.995,
        c_visit: float = 50.0,
        c_scale: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.simulations = max(0, int(simulations))
        self.sample_k = max(2, int(sample_k))
        self.gamma = float(gamma)
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)
        self.device = torch.device(device)

        self.model = torch.jit.load(str(self.model_path), map_location=self.device)
        self.model.eval()

        self.num_input_channels = int(self.model.get_num_input_channels())
        n_tok = int(self.model.get_input_channel_height())
        self.max_planets = 64
        self.max_fleets_per_side = (n_tok - self.max_planets) // 2
        self.num_send_pcts = int(self.model.get_num_send_pcts()) if hasattr(self.model, "get_num_send_pcts") else 1
        self.is_multiselect = bool(self.model.is_multiselect()) if hasattr(self.model, "is_multiselect") else False
        pair_size = int(self.model.get_pair_action_size())
        self.has_redirect = self.is_multiselect or (pair_size > 1 + self.max_planets * self.max_planets)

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
            tgt_cands.sort(key=lambda x: x[0], reverse=True)
            top_tgts = tgt_cands[: self.sample_k] if self.simulations > 0 else tgt_cands[:1]

            non_pass_pos = [idx for idx, (_, tid) in enumerate(top_tgts) if tid > 0]
            actions_ms: List[Tuple[Tuple[int, ...], float]] = []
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
        if w == 0:
            # Tie-break by production if at max_ticks
            p1 = sum(p.production for p in sim.planets.values() if p.owner == 1)
            p2 = sum(p.production for p in sim.planets.values() if p.owner == 2)
            if p1 == p2:
                return 0.0
            w = 1 if p1 > p2 else 2
        return 1.0 if w == player else -1.0

    def _expand(self, node: _Node, sim: GalconSim, horizon_s: Optional[float]) -> Tuple[float, List[int], List[int]]:
        actions, val_cur, pids, own_fids = self._evaluate(sim, node.player, horizon_s)
        max_l = max(l for _, l in actions) if actions else 0.0
        exps = [math.exp(l - max_l) for _, l in actions]
        z = sum(exps) or 1.0
        next_player = 3 - node.player
        for (act, logit), e in zip(actions, exps):
            node.children[act] = _Node(player=next_player, prior_logit=logit, prior=e / z)
        node.value_eval = val_cur
        node.expanded = True
        return val_cur, pids, own_fids

    def _sigma(self, q: float, max_visit: int) -> float:
        return (self.c_visit + float(max_visit)) * self.c_scale * q

    def act(self, sim: GalconSim, player: int, *, horizon_s: Optional[float] = None) -> List[Order]:
        if sim.done:
            return []
        if self.simulations <= 0:
            actions, _val, pids, own_fids = self._evaluate(sim, player, horizon_s)
            if not actions:
                return []
            return self._action_to_order(actions[0][0], pids, own_fids)

        root = _Node(player=player)
        _, root_pids, root_fids = self._expand(root, sim, horizon_s)
        if not root.children:
            return []
        if len(root.children) == 1:
            only_act = next(iter(root.children.keys()))
            return self._action_to_order(only_act, root_pids, root_fids)

        # Deterministic Gumbel-style sequential halving at root + completed-Q PUCT in tree
        active_acts = list(root.children.keys())
        m = len(active_acts)
        num_phases = max(1, int(math.ceil(math.log2(max(2, m)))))
        sims_left = self.simulations
        p_cache: Dict[int, Tuple[List[int], List[int]]] = {id(root): (root_pids, root_fids)}

        for phase in range(num_phases):
            if sims_left <= 0 or len(active_acts) <= 1:
                break
            n_cand = len(active_acts)
            phases_left = num_phases - phase
            per_cand = max(1, sims_left // (phases_left * n_cand))
            if phase == num_phases - 1:
                per_cand = max(1, sims_left // n_cand)

            for _ in range(per_cand):
                for root_act in active_acts:
                    if sims_left <= 0:
                        break
                    sims_left -= 1
                    self._run_one_sim(sim, root, root_act, p_cache, horizon_s)

            # Halve candidates by prior_logit + sigma(Q_from_root_perspective)
            max_n = max(root.children[a].visit_count for a in active_acts)
            scored = []
            for a in active_acts:
                ch = root.children[a]
                # ch.value_sum is in ch.player's perspective (opponent), so root Q = -ch.q_value
                q_root = -ch.q_value(-root.value_eval)
                score = ch.prior_logit + self._sigma(q_root, max_n)
                scored.append((score, a))
            scored.sort(key=lambda x: x[0], reverse=True)
            keep = max(1, (len(scored) + 1) // 2) if phase < num_phases - 1 else 1
            active_acts = [a for _, a in scored[:keep]]

        # Final selection by completed-Q score (prior_logit + sigma(Q))
        max_n = max(ch.visit_count for ch in root.children.values())
        best_act = active_acts[0]
        best_score = -1e30
        for a, ch in root.children.items():
            if ch.visit_count == 0:
                continue
            q_root = -ch.q_value(-root.value_eval)
            sc = ch.prior_logit + self._sigma(q_root, max_n)
            if sc > best_score:
                best_score = sc
                best_act = a
        return self._action_to_order(best_act, root_pids, root_fids)

    def _run_one_sim(
        self,
        root_sim: GalconSim,
        root: _Node,
        first_act: Tuple[int, ...],
        p_cache: Dict[int, Tuple[List[int], List[int]]],
        horizon_s: Optional[float],
    ) -> None:
        sim = root_sim.clone()
        path: List[_Node] = [root]
        node = root
        act = first_act

        # Step through tree
        while True:
            pids, fids = p_cache[id(node)]
            orders = self._action_to_order(act, pids, fids)
            sim.step({node.player: orders})
            child = node.children[act]
            path.append(child)
            if sim.done or sim.tick >= sim.max_ticks:
                leaf_val = self._terminal_value(sim, child.player)
                break
            if not child.expanded:
                leaf_val, c_pids, c_fids = self._expand(child, sim, horizon_s)
                p_cache[id(child)] = (c_pids, c_fids)
                break
            # Select interior child via improved-policy / PUCT
            node = child
            sqrt_n = math.sqrt(float(node.visit_count) + 1.0)
            best_u = -1e30
            best_a = next(iter(node.children.keys()))
            for ca, cnode in node.children.items():
                q_parent = -cnode.q_value(-node.value_eval)
                u = q_parent + 1.25 * cnode.prior * sqrt_n / (1.0 + float(cnode.visit_count))
                if u > best_u:
                    best_u = u
                    best_a = ca
            act = best_a

        # Backpropagate with gamma discount (alternating player sign)
        v = leaf_val
        for nd in reversed(path):
            nd.visit_count += 1
            nd.value_sum += v
            v = -self.gamma * v
