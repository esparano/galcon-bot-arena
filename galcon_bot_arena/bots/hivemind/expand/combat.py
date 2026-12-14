"""Full-Attack combat simulation, Condition 1 safety, and Condition 3 Rush-Punish checks."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from galcon_bot_arena.sim import PRODUCTION_DIVISOR

from ..future import (
    _FLOW_DET_MULT,
    _FLOW_FRONT_OBS,
    _FLOW_FRONT_SU,
    _FLOW_LAG_MULT,
    _FLOW_TAIL_OBS,
    _FLOW_TAIL_SU,
    _FLOW_TICK_SEC,
    _get_flow_small_dist,
)
from ..tunnels import (
    ASYM_DETOUR_COEF,
    SIZE_LAG_RSRC,
    SIZE_LAG_SU,
    SIZE_PAD_SU,
    SMALL_PEAK_COEF,
    SMALL_PEAK_DECAY,
    MapTunnels,
    effective_physical_units,
    fleet_calibrated_eta_and_spread,
)
from .state import _ExpandState, _TickExpandCtx, _apply_expand


def _simulate_full_attack_state(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    defender: int,
    target_idx: int,
    root_player: int = 0,
    att_tunnels_override: Optional[MapTunnels] = None,
    redir_fork_scale: float = 1.0,
    out_def_prod: Optional[List[float]] = None,
    max_enemy_hold_sec: Optional[float] = None,
    out_long_hold: Optional[List[bool]] = None,
) -> Tuple[bool, float, float, bool, float]:
    """Calibrated 0.25s DiscreteFlow v5 tunnel-tree FullAttackSimulation on ``_ExpandState``.

    Returns ``(owns_at_end, end_net_ships, min_combat_net_ships, ever_lost, t_end_sec)``.
    Combines `future.py`'s calibrated DiscreteFlow v5 wave propagation (real per-tick hub
    re-launches via ``arr_p`` buffers, ``_flow_small_dist``, and Strang-split target
    production — which automatically fixes Bug #16 mid-flight hub-spread reuse) with:
    - 1-tick ``reaction_dist`` on already-owned helper defenders (Redirect-ON ``d_ET`` fork
      delay removed for now; ``redir_fork_scale`` kept as an unused signature parameter for
      API compatibility).
    - Non-Euclidean Redirect-ON mid-flight fleet tunneling directly into hub buffers ``arr_p``.
    """
    _ = redir_fork_scale
    n = tctx.n
    geom = tctx.geom
    raw_dist = geom.raw_dist
    direct_dist = geom.direct_dist
    radii = geom.radii
    corridor_obs = geom.corridor_obs
    flow_small = _get_flow_small_dist(geom)
    prod = tctx.prod
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    reaction_dist = tctx.reaction_dist

    tick_sec = _FLOW_TICK_SEC
    tick_dist = tick_sec * speed
    inv_tick_dist = 1.0 / max(1e-6, tick_dist)
    prod_per_tick = tick_sec / float(PRODUCTION_DIVISOR)
    relay_gate_d = 0.15 * speed

    math_floor = math.floor
    math_sqrt = math.sqrt
    math_exp = math.exp
    math_ceil = math.ceil

    lag_m = _FLOW_LAG_MULT
    det_m = _FLOW_DET_MULT
    f_su = _FLOW_FRONT_SU
    t_su = _FLOW_TAIL_SU
    f_obs = _FLOW_FRONT_OBS
    t_obs = _FLOW_TAIL_OBS
    asym_c = ASYM_DETOUR_COEF
    sp_c = SMALL_PEAK_COEF
    sp_dec = SMALL_PEAK_DECAY
    sz_lag_su = SIZE_LAG_SU
    sz_lag_r = SIZE_LAG_RSRC
    sz_pad_su = SIZE_PAD_SU

    owners = state.owner
    ships_arr = state.ships
    cap_d_arr = state.cap_dist
    attacker = 2 if defender == 1 else 1
    t_def = state.t1 if defender == 1 else state.t2
    t_att = att_tunnels_override if att_tunnels_override is not None else (state.t2 if defender == 1 else state.t1)

    live_owner = tctx.init_owner[target_idx]
    target_prod_tick = max(0.0, prod[target_idx]) * prod_per_tick

    def _hop_mid_and_tail(src_i: int, dst_i: int, sh_val: float) -> Tuple[float, float]:
        if src_i == dst_i:
            return 0.0, 0.0
        if sh_val < 2.5:
            return flow_small[src_i][dst_i], 0.0
        u = effective_physical_units(sh_val)
        rd = raw_dist[src_i][dst_i]
        if u > 1:
            su = math_sqrt(float(u - 1))
            lag_d = (sz_lag_su + sz_lag_r / max(10.0, radii[src_i])) * su
            pad = sz_pad_su * su
            small_w = math_exp(-float(u - 1) / sp_dec) if u <= 14 else 0.0
        else:
            su = 0.0
            lag_d = 0.0
            pad = 0.0
            small_w = 1.0
        det_d = 0.0
        obs_ij = corridor_obs[src_i][dst_i]
        if obs_ij:
            for r_phys, perp, t_mult in obs_ij:
                r_eff = r_phys + pad
                if perp < r_eff:
                    det_d += asym_c * r_phys * (1.0 - perp / r_eff) * t_mult
                if small_w > 1e-3 and perp < r_phys:
                    pen0 = 1.0 - perp / r_phys
                    det_d += sp_c * small_w * r_phys * (pen0 * pen0 * pen0)
        d_mid = rd + lag_m * lag_d + det_m * det_d
        if d_mid > 1e-3 and u >= 3 and sh_val >= 6.0:
            ht = t_su * su + t_obs * det_d
            return d_mid, 1.15 * ht
        return d_mid, 0.0

    # Per-planet state arrays for DiscreteFlow v5
    p_ships = [0.0] * n
    p_prod_tick = [0.0] * n
    p_own = [0] * n        # +1 = defender, -1 = attacker, 0 = neutral
    p_start_tk = [0] * n   # tick when planet starts producing (0 for owned, >0 for planned captures)
    p_launch_tk = [0] * n  # tick when planet is allowed to launch (>= p_start_tk; includes fork delay)
    p_dst = [-1] * n
    p_small_ticks = [0.0] * n
    active_senders: List[int] = []

    target_planned_wave = 0.0
    target_planned_cap_d = 0.0

    # Under Redirects OFF, defender helper planets with locked-on incoming enemy fleets keep their
    # reserved garrison at home and absorb those enemy fleets before any survivors can tunnel onward.
    rem_res: Optional[Dict[int, float]] = None
    if not tctx.allow_redirect and defender == root_player and tctx.fleets:
        res_arr = tctx.reserved_by_idx
        for pf in tctx.fleets:
            if pf.owner != defender:
                tp_i = pf.orig_tp_idx
                if (
                    tp_i != target_idx
                    and owners[tp_i] == defender
                    and cap_d_arr[tp_i] <= 1e-6
                    and res_arr[tp_i] > 1e-4
                ):
                    if rem_res is None:
                        rem_res = {}
                    if tp_i not in rem_res:
                        rem_res[tp_i] = min(max(0.0, ships_arr[tp_i]), res_arr[tp_i])

    for i in range(n):
        ow = owners[i]
        p_prod_tick[i] = max(0.0, prod[i]) * prod_per_tick
        if ow == 0:
            continue
        is_def = ow == defender
        p_own[i] = 1 if is_def else -1
        sh_i = ships_arr[i]
        if rem_res is not None and i in rem_res:
            sh_i = max(0.0, sh_i - rem_res[i])
        cd = cap_d_arr[i]

        if i == target_idx:
            if live_owner == 0:
                # Neutral target being captured by defender at cap_dist[target_idx]
                target_planned_wave = max(0.0, tctx.planned_wave_cost[i] + sh_i)
                target_planned_cap_d = cd
            else:
                p_ships[i] = max(0.0, sh_i)
            continue

        p_ships[i] = max(0.0, sh_i)
        st_tk = max(0, int(round(cd * inv_tick_dist))) if cd > 1e-6 else 0
        p_start_tk[i] = st_tk

        # Helper defender launch delay: 1-tick reaction time for already-owned planets (d_ET fork delay removed).
        base_react = (reaction_dist if cd <= 1e-6 else 0.0) if is_def else 0.0
        p_launch_tk[i] = max(st_tk, int(round((cd + base_react) * inv_tick_dist)))

    # Build owner-only tunnel next-hop tree toward target_idx
    def_alias = t_def.alias_idx
    att_alias = t_att.alias_idx
    for idx in range(n):
        if idx == target_idx or p_own[idx] == 0:
            continue
        is_def = p_own[idx] == 1
        t_own = t_def if is_def else t_att
        al = def_alias if is_def else att_alias
        dst = al[idx][target_idx]
        if dst != target_idx:
            hc = t_own.hop_count[idx][target_idx]
            if (
                dst < 0
                or dst == idx
                or p_own[dst] != p_own[idx]
                or t_own.tunnel_dist[idx][target_idx] + relay_gate_d * max(1, hc - 1) >= direct_dist[idx][target_idx]
            ):
                dst = target_idx
            elif p_start_tk[dst] > p_start_tk[idx]:
                # Never route an already-owned planet into a not-yet-captured planned neutral
                best_dst = target_idx
                best_d = direct_dist[idx][target_idx]
                own_s = p_own[idx]
                st_i = p_start_tk[idx]
                for k in range(n):
                    if k != idx and k != target_idx and p_own[k] == own_s and p_start_tk[k] <= st_i:
                        dk = direct_dist[idx][k] + direct_dist[k][target_idx] + relay_gate_d
                        if dk < best_d:
                            best_d = dk
                            best_dst = k
                dst = best_dst
        p_dst[idx] = dst
        p_small_ticks[idx] = flow_small[idx][dst] * inv_tick_dist
        active_senders.append(idx)

    def _chain_arrival_dist(start_idx: int, sh_init: float) -> float:
        cur = start_idx
        acc = 0.0
        sh_cur = max(1.0, sh_init)
        hops = 0
        while cur != target_idx and hops < n:
            nxt = p_dst[cur]
            if nxt < 0 or nxt == cur:
                nxt = target_idx
            d_m, d_t = _hop_mid_and_tail(cur, nxt, sh_cur)
            acc += d_m + d_t
            if nxt != target_idx:
                acc += tick_dist
                sh_cur = max(1.0, 0.25 * sh_cur)
            cur = nxt
            hops += 1
        return acc

    max_d = target_planned_cap_d
    for idx in active_senders:
        start_d = p_launch_tk[idx] * tick_dist
        sh_est = max(1.0, p_ships[idx] + p_prod_tick[idx] * max(0, p_launch_tk[idx] - p_start_tk[idx]))
        d_arr = start_d + _chain_arrival_dist(idx, sh_est)
        if d_arr > max_d:
            max_d = d_arr

    # Mid-flight fleets (including non-Euclidean Redirect-ON tunneling directly into hub buffers!)
    fleet_deposits: List[Tuple[int, int, float, float, float, float]] = []
    has_direct_enemy_fleet_on_target = False
    if tctx.fleets:
        sim = tctx.sim
        target_p = sim.planets[tctx.planet_ids[target_idx]]
        allow_redir = tctx.allow_redirect
        used_mask = state.used_fleets
        init_inc = tctx.init_owned_inc_ships
        cur_inc = state.inflight_ships
        used_inc_by_tp: Optional[Dict[int, float]] = None
        if used_mask:
            for fi_u, pf_u in enumerate(tctx.fleets):
                if ((used_mask >> fi_u) & 1) and pf_u.owner == pf_u.orig_tp_owner:
                    if used_inc_by_tp is None:
                        used_inc_by_tp = {}
                    used_inc_by_tp[pf_u.orig_tp_idx] = used_inc_by_tp.get(pf_u.orig_tp_idx, 0.0) + pf_u.ships
        rem_deduct: Optional[Dict[int, float]] = None
        for idx_i in range(n):
            used = init_inc[idx_i] - cur_inc[idx_i]
            if used_inc_by_tp is not None and idx_i in used_inc_by_tp:
                used = max(0.0, used - used_inc_by_tp[idx_i])
            if used > 1e-4:
                if rem_deduct is None:
                    rem_deduct = {}
                rem_deduct[idx_i] = used

        fleets_enum = list(enumerate(tctx.fleets))
        if rem_res is not None and len(fleets_enum) > 1:
            fleets_enum.sort(key=lambda item: item[1].orig_eta[0])
        for fi, pf in fleets_enum:
            if (used_mask >> fi) & 1:
                continue
            fl_ships = pf.ships
            if rem_deduct is not None and pf.orig_tp_idx in rem_deduct and pf.owner == pf.orig_tp_owner:
                ded = min(fl_ships, rem_deduct[pf.orig_tp_idx])
                fl_ships -= ded
                rem_deduct[pf.orig_tp_idx] -= ded
                if fl_ships <= 1e-4:
                    continue

            is_def = pf.owner == defender
            own_s = 1 if is_def else -1
            t_own = t_def if is_def else t_att
            direct_t = pf.orig_tp_idx == target_idx
            if direct_t and not is_def:
                has_direct_enemy_fleet_on_target = True

            if direct_t or allow_redir:
                eta_tup = pf.redir_cache.get(target_idx)
                if eta_tup is None:
                    t_m, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(
                        pf.fleet_obj, target_p, sim, include_turn=(not direct_t)
                    )
                    eta_tup = (t_m * speed, h_f * speed, h_t * speed, obs_dt * speed)
                    pf.redir_cache[target_idx] = eta_tup
                d_mid, hf_d, ht_d = eta_tup[0], eta_tup[1], eta_tup[2]
                dep_idx = target_idx

                # Redirect-ON non-Euclidean mid-flight tunneling: deposit straight into the
                # hub's relay buffer arr_p[hi] so the hub re-launches with proper hub spread (Bug #16 fixed!)
                if allow_redir and d_mid > relay_dist + 4.0:
                    fl_obj = pf.fleet_obj
                    fx = float(fl_obj.x)
                    fy = float(fl_obj.y)
                    td_own = t_own.tunnel_dist
                    hc_own = t_own.hop_count
                    sd_own = geom.small_dist
                    xs_a = tctx.xs
                    ys_a = tctx.ys
                    hub_cands: List[Tuple[float, int]] = []
                    for hi in range(n):
                        if hi == target_idx or owners[hi] != pf.owner:
                            continue
                        hc_ht = hc_own[hi][target_idx]
                        d_h_t = td_own[hi][target_idx] + (hc_ht - 1) * relay_dist if hc_ht > 1 else td_own[hi][target_idx]
                        d_sd = sd_own[hi][target_idx]
                        if d_sd < d_h_t:
                            d_h_t = d_sd
                        cd_h = cap_d_arr[hi]
                        raw_to_h = max(0.0, math.hypot(xs_a[hi] - fx, ys_a[hi] - fy) - radii[hi] - 4.0)
                        lb = (cd_h if cd_h > raw_to_h else raw_to_h) + relay_dist + d_h_t
                        if lb < d_mid - 1.0:
                            hub_cands.append((lb, hi))
                    if hub_cands:
                        if len(hub_cands) > 1:
                            hub_cands.sort(key=lambda x: x[0])
                        if len(hub_cands) > 2:
                            hub_cands = hub_cands[:2]
                        pids_a = tctx.planet_ids
                        best_d_via = d_mid
                        for lb_h, hi in hub_cands:
                            if lb_h >= best_d_via - 1.0:
                                break
                            h_tup = pf.redir_cache.get(hi)
                            if h_tup is None:
                                h_p = sim.planets[pids_a[hi]]
                                tm_h, hf_h, ht_h, obs_h = fleet_calibrated_eta_and_spread(
                                    fl_obj, h_p, sim, include_turn=(pf.orig_tp_idx != hi)
                                )
                                h_tup = (tm_h * speed, hf_h * speed, ht_h * speed, obs_h * speed)
                                pf.redir_cache[hi] = h_tup
                            d_to_h, hf_h, ht_h = h_tup[0], h_tup[1], h_tup[2]
                            cd_h = cap_d_arr[hi]
                            arr_h = cd_h if cd_h > d_to_h else d_to_h
                            d_rest_h = t_own.dist_for_ships_with_relay_by_idx(hi, target_idx, fl_ships, relay_dist)
                            d_via_h = arr_h + relay_dist + d_rest_h
                            if d_via_h < best_d_via - 1.0:
                                best_d_via = d_via_h
                                dep_idx = hi
                                d_mid = arr_h
                                hf_d = hf_h
                                ht_d = ht_h

                fleet_deposits.append((own_s, dep_idx, d_mid, hf_d, ht_d, fl_ships))
                d_leg_end = (d_mid + 0.85 * ht_d) if (fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5)) else d_mid
                d_tot = d_leg_end if dep_idx == target_idx else (d_leg_end + tick_dist + _chain_arrival_dist(dep_idx, fl_ships))
                if d_tot > max_d:
                    max_d = d_tot
            else:
                tp_i = pf.orig_tp_idx
                if pf.orig_tp_owner == 0:
                    fl_ships = max(0.0, fl_ships - pf.orig_tp_ships)
                    if fl_ships <= 1e-4:
                        continue
                    d_tp, hf_d, ht_d = pf.orig_eta
                    d_rest = t_own.dist_for_ships_with_relay_by_idx(tp_i, target_idx, fl_ships, relay_dist)
                    d_mid = d_tp + d_rest + relay_dist
                    fleet_deposits.append((own_s, target_idx, d_mid, hf_d, ht_d, fl_ships))
                    d_end = (d_mid + 0.85 * ht_d) if (fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5)) else d_mid
                    if d_end > max_d:
                        max_d = d_end
                elif p_own[tp_i] == own_s and p_start_tk[tp_i] == 0 and tp_i != target_idx:
                    d_tp, hf_d, ht_d = pf.orig_eta
                    fleet_deposits.append((own_s, tp_i, d_tp, hf_d, ht_d, fl_ships))
                    d_leg_end = (d_tp + 0.85 * ht_d) if (fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5)) else d_tp
                    d_tot = d_leg_end + tick_dist + _chain_arrival_dist(tp_i, fl_ships)
                    if d_tot > max_d:
                        max_d = d_tot
                else:
                    if not is_def and rem_res is not None and tp_i in rem_res:
                        absorbed = min(fl_ships, rem_res[tp_i])
                        fl_ships -= absorbed
                        rem_res[tp_i] -= absorbed
                        if fl_ships <= 1e-4:
                            continue
                    d_tp, hf_d, ht_d = pf.orig_eta
                    d_rest = t_own.dist_for_ships_with_relay_by_idx(tp_i, target_idx, fl_ships, relay_dist)
                    d_mid = d_tp + d_rest + relay_dist
                    fleet_deposits.append((own_s, target_idx, d_mid, hf_d, ht_d, fl_ships))
                    d_end = (d_mid + 0.85 * ht_d) if (fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5)) else d_mid
                    if d_end > max_d:
                        max_d = d_end

    horizon_d = max_d + max(0.0, tctx.settle_dist)
    n_ticks = max(4, min(140, int(math_ceil(horizon_d * inv_tick_dist))))
    t_end = n_ticks * tick_sec

    arr_p: List[Optional[List[float]]] = [None] * n
    for idx in active_senders:
        arr_p[idx] = [0.0] * (n_ticks + 1)
    arr_t_def = [0.0] * (n_ticks + 1)
    arr_t_att = [0.0] * (n_ticks + 1)

    def _deposit(arr: List[float], exact_tick: float, amount: float) -> None:
        if amount <= 0.0:
            return
        u_val = exact_tick - 0.5
        if u_val <= 0.0:
            arr[0] += amount
            return
        k0 = int(math_floor(u_val))
        if k0 < n_ticks:
            frac = u_val - k0
            arr[k0] += amount * (1.0 - frac)
            if k0 + 1 < n_ticks:
                arr[k0 + 1] += amount * frac

    if target_planned_wave > 1e-6:
        _deposit(arr_t_def, max(0.0, target_planned_cap_d) * inv_tick_dist, target_planned_wave)

    for own_s, d_idx, d_mid, hf_d, ht_d, fl_ships in fleet_deposits:
        dst_arr = (arr_t_def if own_s == 1 else arr_t_att) if d_idx == target_idx else arr_p[d_idx]
        if dst_arr is None:
            dst_arr = arr_t_def if own_s == 1 else arr_t_att
        if fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5):
            _deposit(dst_arr, max(0.0, d_mid - 0.65 * hf_d) * inv_tick_dist, 0.25 * fl_ships)
            _deposit(dst_arr, d_mid * inv_tick_dist, 0.50 * fl_ships)
            _deposit(dst_arr, (d_mid + 0.85 * ht_d) * inv_tick_dist, 0.25 * fl_ships)
        else:
            _deposit(dst_arr, max(0.0, d_mid) * inv_tick_dist, fl_ships)

    # Target initial state: already owned at t=0 (defender or attacker) or neutral.
    if live_owner == defender:
        def_owns = True
        is_neutral = False
        net_ships = p_ships[target_idx]
    elif live_owner == attacker:
        def_owns = False
        is_neutral = False
        net_ships = -p_ships[target_idx]
    else:
        def_owns = False
        is_neutral = True
        net_ships = -tctx.init_neutral_cost[target_idx]

    att_buf = 0.0
    ever_lost = False
    enemy_engaged = False
    min_net = float("inf")
    def_prod_on_target = 0.0
    eff_hold_cap = tctx.max_enemy_hold_sec if max_enemy_hold_sec is None else max(0.0, float(max_enemy_hold_sec))
    enemy_hold_sec = 0.0
    permanently_lost = False
    cap_tk = max(0, int(round(target_planned_cap_d * inv_tick_dist))) if live_owner == 0 else 0
    recup_end_tk = cap_tk + max(1, int(round(tctx.home_dist_sec / tick_sec)))
    p_debt: Optional[List[float]] = None
    if state.prod_debt:
        p_debt = [0.0] * n
        for d_i, d_v in state.prod_debt.items():
            if 0 <= d_i < n and d_v > 1e-6:
                p_debt[d_i] = float(d_v)

    for tk in range(n_ticks):
        ftk = float(tk)
        # 1. Active senders launch floor(p_ships[i]) once tk >= p_launch_tk[i]
        for i in active_senders:
            if tk < p_launch_tk[i]:
                continue
            sh = p_ships[i]
            if sh >= 1.0:
                to_send = math_floor(sh)
                p_ships[i] = sh - to_send
                dst = p_dst[i]
                dst_arr = (arr_t_def if p_own[i] == 1 else arr_t_att) if dst == target_idx else arr_p[dst]
                if to_send < 2.5:
                    _deposit(dst_arr, ftk + p_small_ticks[i], to_send)
                else:
                    u = effective_physical_units(to_send)
                    rd = raw_dist[i][dst]
                    if u > 1:
                        su = math_sqrt(float(u - 1))
                        lag_d = (sz_lag_su + sz_lag_r / max(10.0, radii[i])) * su
                        pad = sz_pad_su * su
                        small_w = math_exp(-float(u - 1) / sp_dec) if u <= 14 else 0.0
                    else:
                        su = 0.0
                        lag_d = 0.0
                        pad = 0.0
                        small_w = 1.0
                    det_d = 0.0
                    obs_ij = corridor_obs[i][dst]
                    if obs_ij:
                        for r_phys, perp, t_mult in obs_ij:
                            r_eff = r_phys + pad
                            if perp < r_eff:
                                det_d += asym_c * r_phys * (1.0 - perp / r_eff) * t_mult
                            if small_w > 1e-3 and perp < r_phys:
                                pen0 = 1.0 - perp / r_phys
                                det_d += sp_c * small_w * r_phys * (pen0 * pen0 * pen0)
                    d_mid = rd + lag_m * lag_d + det_m * det_d
                    if d_mid > 1e-3 and u >= 3 and to_send >= 6.0:
                        hf = min(d_mid * 0.45, f_su * su + f_obs * det_d)
                        ht = t_su * su + t_obs * det_d
                        _deposit(dst_arr, ftk + max(0.0, d_mid - 0.85 * hf) * inv_tick_dist, 0.12 * to_send)
                        _deposit(dst_arr, ftk + max(0.0, d_mid - 0.35 * hf) * inv_tick_dist, 0.26 * to_send)
                        _deposit(dst_arr, ftk + d_mid * inv_tick_dist, 0.28 * to_send)
                        _deposit(dst_arr, ftk + (d_mid + 0.50 * ht) * inv_tick_dist, 0.22 * to_send)
                        _deposit(dst_arr, ftk + (d_mid + 1.15 * ht) * inv_tick_dist, 0.12 * to_send)
                    else:
                        _deposit(dst_arr, ftk + d_mid * inv_tick_dist, to_send)

        # 2. Advance non-target senders: production (once tk >= p_start_tk[i]) + relay arrivals
        for i in active_senders:
            if tk >= p_start_tk[i]:
                pr_add = p_prod_tick[i]
                if p_debt is not None and p_debt[i] > 0.0:
                    paid = pr_add if pr_add < p_debt[i] else p_debt[i]
                    p_debt[i] -= paid
                    pr_add -= paid
                p_ships[i] += pr_add + arr_p[i][tk]
            else:
                p_ships[i] += arr_p[i][tk]

        # 3. Advance target planet: Strang-split production + arrivals
        a_def = arr_t_def[tk]
        a_att = arr_t_att[tk]
        if a_att > 1e-9:
            enemy_engaged = True
        can_credit_prod = (not permanently_lost) and (tk <= recup_end_tk)

        if not is_neutral:
            # First half-tick production by current owner
            if def_owns and can_credit_prod:
                def_prod_on_target += 0.5 * target_prod_tick
            signed_s = net_ships + (0.5 * target_prod_tick if def_owns else -0.5 * target_prod_tick) + (a_def - a_att)
            if signed_s > 0.0:
                def_owns = True
                if can_credit_prod:
                    def_prod_on_target += 0.5 * target_prod_tick
                net_ships = signed_s + 0.5 * target_prod_tick
            elif signed_s < 0.0:
                if def_owns:
                    ever_lost = True
                def_owns = False
                net_ships = signed_s - 0.5 * target_prod_tick
            else:
                if def_owns and can_credit_prod:
                    def_prod_on_target += 0.5 * target_prod_tick
                net_ships = 0.5 * target_prod_tick if def_owns else -0.5 * target_prod_tick
        else:
            # Neutral target: defender arrivals pay neutral cost; attacker either captures first
            # (when already physically targeting the neutral or profitable before defender arrives)
            # or buffers until defender pays the neutral cost.
            net_ships += a_def
            att_buf += a_att
            if net_ships > 1e-6:
                is_neutral = False
                net_ships -= att_buf
                att_buf = 0.0
                if net_ships >= 0.0:
                    def_owns = True
                    if can_credit_prod:
                        def_prod_on_target += 0.5 * target_prod_tick
                    net_ships += 0.5 * target_prod_tick
                else:
                    def_owns = False
                    ever_lost = True
                    net_ships -= 0.5 * target_prod_tick
            elif att_buf > (-net_ships) + 1e-6:
                neutral_rem = max(0.0, -net_ships)
                if has_direct_enemy_fleet_on_target and tk <= cap_tk - 2:
                    is_neutral = False
                    def_owns = False
                    ever_lost = True
                    net_ships = -(att_buf - neutral_rem) - 0.5 * target_prod_tick
                    att_buf = 0.0

        if not is_neutral:
            if def_owns:
                enemy_hold_sec = 0.0
            else:
                enemy_hold_sec += tick_sec
                if eff_hold_cap > 0.0 and enemy_hold_sec >= eff_hold_cap - 1e-9:
                    permanently_lost = True
            if enemy_engaged and net_ships < min_net:
                min_net = net_ships

    end_net = (net_ships - att_buf) if is_neutral else net_ships
    if min_net == float("inf"):
        min_net = end_net
    if out_long_hold is not None:
        out_long_hold[0] = permanently_lost
    if out_def_prod is not None:
        out_def_prod[0] = def_prod_on_target
    return def_owns, end_net, min_net, ever_lost, t_end


def _critical_planets_for(tctx: _TickExpandCtx, state: _ExpandState, player: int) -> Tuple[List[int], List[int]]:
    """Return ``(critical_idxs, core_top2_idxs)`` for ``player``.

    Tests ONLY:
    1. Front planets (computed after adding any candidate capture: owned/planned planets
       whose shortest tunnel to at least one enemy planet does not pass through another
       friendly planet). Tucked-behind planets like P4 behind P1 are skipped automatically.
    2. Friendly/planned planets directly targeted by an incoming enemy fleet.
    3. When ``allow_redirect`` is ON, the single nearest friendly planet to any large
       (``>= 8`` ships) floating enemy fleet.
    """
    opp = 2 if player == 1 else 1
    owners = state.owner
    t_own = state.t1 if player == 1 else state.t2
    al = t_own.alias_idx
    my_idxs = [i for i in range(tctx.n) if owners[i] == player]
    en_idxs = [i for i in range(tctx.n) if owners[i] == opp]
    if not my_idxs:
        return [], []

    core_top2 = sorted(my_idxs, key=lambda idx: -tctx.prod[idx])[:2]
    crit: List[int] = []
    seen = set()

    if en_idxs:
        my_set = set(my_idxs)
        for fi in my_idxs:
            al_f = al[fi]
            for ei in en_idxs:
                if al_f[ei] not in my_set:
                    crit.append(fi)
                    seen.add(fi)
                    break

    # Incoming / floating enemy fleet rule (0 extra planets in normal openings)
    if tctx.fleets:
        sim = tctx.sim
        pids = tctx.planet_ids
        allow_redir = tctx.allow_redirect
        for pf in tctx.fleets:
            if pf.owner != opp:
                continue
            tp_i = pf.orig_tp_idx
            if owners[tp_i] == player and tp_i not in seen:
                crit.append(tp_i)
                seen.add(tp_i)
            if allow_redir and pf.ships >= 8.0:
                fx = float(pf.fleet_obj.x)
                fy = float(pf.fleet_obj.y)
                near_i = -1
                near_d2 = float("inf")
                for mi in my_idxs:
                    mp = sim.planets[pids[mi]]
                    dx = float(mp.x) - fx
                    dy = float(mp.y) - fy
                    d2 = dx * dx + dy * dy
                    if d2 < near_d2:
                        near_d2 = d2
                        near_i = mi
                if near_i >= 0 and near_i not in seen:
                    crit.append(near_i)
                    seen.add(near_i)

    if not crit:
        for i in core_top2:
            if i not in seen:
                crit.append(i)
                seen.add(i)
    return crit, core_top2


def _check_condition1_safety(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    margin: float,
    *,
    gained_idx: int = -1,
    gained_cost: float = 0.0,
    root_player: int = 0,
    redir_fork_scale: float = 1.0,
    tunnel_bound_cushion: float = 4.0,
    baseline_eff: Optional[Dict[int, float]] = None,
    out_eff_by_idx: Optional[Dict[int, float]] = None,
    non_worsen_tol: float = 0.5,
) -> Tuple[bool, float, int]:
    """Condition 1 safety check with enclosing-circle enemy rush-tunnel bound & capture-then-tunnel chain check."""
    crits, core_top2 = _critical_planets_for(tctx, state, player)
    if not crits:
        return False, -999.0, -1
    if gained_idx >= 0 and gained_idx in crits and crits[0] != gained_idx:
        crits.remove(gained_idx)
        crits.insert(0, gained_idx)

    opp = 2 if player == 1 else 1
    n = tctx.n
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    owners = state.owner
    ships_arr = state.ships
    cap_d_arr = state.cap_dist
    t_att_base = state.t2 if player == 1 else state.t1
    td_att = t_att_base.tunnel_dist
    dd_raw = tctx.geom.direct_dist

    core_set = set(core_top2)
    gained_prod = tctx.prod[gained_idx] if gained_idx >= 0 else 0.0
    worst_eff = float("inf")
    worst_idx = crits[0]
    insignificant_failed: List[int] = []

    # Precompute enemy sources, enemy total available ships, and our projected total production once
    en_idxs: List[int] = []
    en_avail = 0.0
    my_proj_prod = 0.0
    neutral_idxs: List[int] = []
    for i in range(n):
        ow = owners[i]
        if ow == opp:
            en_idxs.append(i)
            if cap_d_arr[i] <= 1e-6:
                en_avail += max(0.0, ships_arr[i] - (tctx.reserved_by_idx[i] if opp == root_player else 0.0))
                en_avail += state.inflight_ships[i]
            else:
                en_avail += max(0.0, ships_arr[i] - 1.0)
        elif ow == player:
            my_proj_prod += tctx.prod[i]
        else:
            neutral_idxs.append(i)

    # Precompute fastest nominal enemy arrival distance to each neutral (reused across all criticals!)
    en_to_neutral_d: Optional[Dict[int, float]] = None
    if en_idxs and neutral_idxs and en_avail >= 1.0:
        en_to_neutral_d = {}
        for ni in neutral_idxs:
            if ships_arr[ni] + 1.0 > en_avail + 1e-4:
                continue
            best_dn = float("inf")
            for ei in en_idxs:
                dn = cap_d_arr[ei] + td_att[ei][ni]
                if dn < best_dn:
                    best_dn = dn
            en_to_neutral_d[ni] = best_dn

    for ci in crits:
        def_prod_box: Optional[List[float]] = [0.0] if ci == gained_idx else None
        long_hold_box: Optional[List[bool]] = [False] if ci == gained_idx else None
        # Apply consecutive enemy-hold cutoff strictly to the candidate neutral we are paying
        # ships to capture (ci == gained_idx):
        # 1) Stop crediting production for 2x cost recuperation after X seconds of enemy hold.
        # 2) If the enemy holds our freshly captured neutral continuously for >= X seconds,
        #    charge the unrecouped ambush gift `max(0, 2*cost - pre_loss_prod)` (0 for 0-cost
        #    steals, tiny 2s for 1-cost contested centers, massive 30s penalty for gifting a
        #    15-cost fortress right next to the enemy's home!).
        ci_hold_cap = tctx.max_enemy_hold_sec if ci == gained_idx else 0.0
        owns, end_net, _min_net, _lost, t_end = _simulate_full_attack_state(
            tctx,
            state,
            player,
            ci,
            root_player=root_player,
            redir_fork_scale=redir_fork_scale,
            out_def_prod=def_prod_box,
            max_enemy_hold_sec=ci_hold_cap,
            out_long_hold=long_hold_box,
        )
        eff = end_net if owns else min(end_net, -1.0)
        min_def_prod = def_prod_box[0] if def_prod_box is not None else 0.0
        if long_hold_box is not None and long_hold_box[0] and gained_cost > 0.0:
            # Check if an enemy planet reaches `ci` strictly faster than our capture wave
            # (meaning we paid ships to clear a neutral sitting right next to an enemy hub).
            my_cap_d = cap_d_arr[ci]
            en_planet_faster = any((cap_d_arr[ei] + td_att[ei][ci]) < my_cap_d - 1e-3 for ei in en_idxs)
            if en_planet_faster and min_def_prod < 2.0 * gained_cost + 1.0:
                eff = min(eff, -1.0)
            else:
                ambush_gift = max(0.0, 2.0 * gained_cost - min_def_prod)
                if ambush_gift > 0.0:
                    eff -= ambush_gift

        recup_thresh = (2.0 * max(0.0, gained_cost) + 1.0) if ci == gained_idx else float("inf")
        need_recup_rush = (ci == gained_idx and eff < margin and min_def_prod >= recup_thresh)

        # Enclosing-circle pessimistic bound for enemy rush-tunnel neutrals N
        if (eff >= margin or need_recup_rush) and en_to_neutral_d:
            bound_suspects: List[Tuple[float, int]] = []
            for ni, d_E_N in en_to_neutral_d.items():
                d_n_c = dd_raw[ni][ci]
                max_dist_saved = 0.0
                for ei in en_idxs:
                    saved_e = td_att[ei][ci] - (td_att[ei][ni] + relay_dist + d_n_c)
                    if saved_e > max_dist_saved:
                        max_dist_saved = saved_e
                time_saved = max_dist_saved / speed
                if time_saved <= 1e-4:
                    continue
                t_via_N = (d_E_N + relay_dist + d_n_c) / speed
                pess_end = (
                    eff
                    + ships_arr[ni]
                    - (my_proj_prod * prod_rate) * time_saved
                    - (tctx.prod[ni] * prod_rate) * max(0.0, t_end - t_via_N)
                )
                if not need_recup_rush and pess_end >= margin + tunnel_bound_cushion:
                    tctx.enemy_tunnel_bound_skips += 1
                else:
                    bound_suspects.append((pess_end, ni))

            if bound_suspects:
                bound_suspects.sort(key=lambda x: x[0])
                for _pess, ni in bound_suspects[:2]:
                    applied_en = _apply_expand(tctx, state, opp, root_player, ni)
                    if applied_en is None:
                        continue
                    st_en, _ = applied_en
                    tctx.enemy_tunnel_exact_calls += 1
                    dp_t: Optional[List[float]] = [0.0] if ci == gained_idx else None
                    lh_t: Optional[List[bool]] = [False] if ci == gained_idx else None
                    owns_t, end_t, _min_t, _lost_t, _tend_t = _simulate_full_attack_state(
                        tctx,
                        st_en,
                        player,
                        ci,
                        root_player=root_player,
                        redir_fork_scale=redir_fork_scale,
                        out_def_prod=dp_t,
                        max_enemy_hold_sec=ci_hold_cap,
                        out_long_hold=lh_t,
                    )
                    eff_t = end_t if owns_t else min(end_t, -1.0)
                    if dp_t is not None and dp_t[0] < min_def_prod:
                        min_def_prod = dp_t[0]
                    if lh_t is not None and lh_t[0] and gained_cost > 0.0:
                        dp_val = dp_t[0] if dp_t is not None else 0.0
                        my_cap_d = cap_d_arr[ci]
                        en_planet_faster = any((cap_d_arr[ei] + td_att[ei][ci]) < my_cap_d - 1e-3 for ei in en_idxs)
                        if en_planet_faster and dp_val < 2.0 * gained_cost + 1.0:
                            eff_t = min(eff_t, -1.0)
                        else:
                            ambush_gift_t = max(0.0, 2.0 * gained_cost - dp_val)
                            if ambush_gift_t > 0.0:
                                eff_t -= ambush_gift_t
                    if eff_t < eff:
                        eff = eff_t
                    if eff < margin and (ci != gained_idx or min_def_prod < recup_thresh):
                        break

        if eff < worst_eff:
            worst_eff = eff
            worst_idx = ci
        if out_eff_by_idx is not None:
            out_eff_by_idx[ci] = eff

        if eff < margin:
            if out_eff_by_idx is not None:
                # Collecting full per-planet baseline margins at root: evaluate all crits without early exit
                continue
            if ci == gained_idx:
                # 2x-cost recuperation rule: even if the enemy eventually retakes the neutral,
                # capturing it is strictly ship-positive if summed production while holding it
                # (including back-and-forth captures) covers 2x the neutral cost (+1 ship buffer),
                # provided all remaining core planets still hold even if enemy tunnels through it!
                if min_def_prod >= recup_thresh:
                    insignificant_failed.append(ci)
                    continue
                return False, eff, ci
            # Relative non-worsening check: if `ci` was ALREADY losing Full-Attack at root before
            # expanding, don't reject a beneficial expansion unless it makes `ci`'s Full-Attack
            # meaningfully worse (i.e. bleeds more net ships / stolen production)!
            if (
                baseline_eff is not None
                and ci in baseline_eff
                and baseline_eff[ci] < margin
                and eff >= baseline_eff[ci] - non_worsen_tol
            ):
                continue
            # Existing planet failed: is it significant vs what we gain?
            if gained_idx < 0 or ci in core_set or (2.0 * tctx.prod[ci] >= 0.65 * gained_prod):
                return False, eff, ci
            # Small outer outpost failed -> remember to test enemy tunneling through it!
            insignificant_failed.append(ci)

    if out_eff_by_idx is not None:
        return (worst_eff >= margin), worst_eff, worst_idx

    # Enemy capture-then-tunnel chain check: if any small outer planet can be captured by the
    # enemy, test whether the enemy tunneling through it breaks our remaining critical/core planets!
    if insignificant_failed:
        t_att_chain = tctx.tunnel_cache.with_planets_idx(t_att_base, insignificant_failed)
        check_set = [ci for ci in core_top2 if ci not in insignificant_failed]
        for ci in crits:
            if ci not in insignificant_failed and ci not in check_set:
                check_set.append(ci)
        core_worst = float("inf")
        core_widx = -1
        for ci in check_set:
            owns, end_net, _min_net, _lost, _tend = _simulate_full_attack_state(
                tctx,
                state,
                player,
                ci,
                root_player=root_player,
                att_tunnels_override=t_att_chain,
                redir_fork_scale=redir_fork_scale,
                max_enemy_hold_sec=0.0,
            )
            eff = end_net if owns else min(end_net, -1.0)
            if eff < core_worst:
                core_worst = eff
                core_widx = ci
            if eff < margin:
                if (
                    baseline_eff is not None
                    and ci in baseline_eff
                    and baseline_eff[ci] < margin
                    and eff >= baseline_eff[ci] - non_worsen_tol
                ):
                    continue
                return False, eff, ci
        if core_worst < float("inf"):
            return True, core_worst, core_widx

    return True, worst_eff, worst_idx


def _check_condition3_rush_punish(
    tctx: _TickExpandCtx,
    root: _ExpandState,
    player: int,
    rush_win_margin: float = 14.0,
    redir_fork_scale: float = 1.0,
) -> Optional[Tuple[int, float, Optional[int]]]:
    """Phase 0 (Condition 3): Check if the enemy over-expanded so an immediate all-out rush wins cleanly.

    Side-swaps are allowed (no "our own home holds" guard). Also checks rush-enabling neutral
    tunnels via an O(1) optimistic bound + exact Full-Attack on passing candidates.
    Returns ``(enemy_target_idx, expected_win_margin, via_neutral_idx_or_None)`` or ``None``.
    """
    opp = 2 if player == 1 else 1
    n = tctx.n
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

    en_idxs = [i for i in range(n) if root.owner[i] == opp and root.cap_dist[i] <= 1e-6]
    my_idxs = [i for i in range(n) if root.owner[i] == player and root.cap_dist[i] <= 1e-6]
    if not en_idxs or not my_idxs:
        return None

    my_surplus = sum(max(0.0, root.ships[i] - tctx.reserved_by_idx[i]) for i in my_idxs)
    my_avail_all = my_surplus + sum(root.inflight_ships[i] for i in my_idxs)
    en_proj_prod = sum(tctx.prod[i] for i in range(n) if root.owner[i] == opp)
    t_my = root.t1 if player == 1 else root.t2
    td_my = t_my.tunnel_dist
    dd_raw = tctx.geom.direct_dist

    neutral_idxs = [i for i in range(n) if root.owner[i] == 0 and root.ships[i] + 1.0 <= my_avail_all + 1e-4]
    en_sorted = sorted(en_idxs, key=lambda idx: -tctx.prod[idx])[:2]

    best_target: Optional[int] = None
    best_margin = rush_win_margin
    best_via_neutral: Optional[int] = None

    for ei in en_sorted:
        # Run FullAttack from enemy's perspective as defender (full all-in horizon, no enemy-hold cutoff)
        en_owns, base_en_end, _en_min, _lost, t_end = _simulate_full_attack_state(
            tctx, root, opp, ei, root_player=player, redir_fork_scale=redir_fork_scale, max_enemy_hold_sec=0.0
        )
        if not en_owns and (-base_en_end) > best_margin:
            best_margin = -base_en_end
            best_target = ei
            best_via_neutral = None

        # Rush-enabling tunnel check: can we capture neutral N on the way to E_T to win faster?
        if neutral_idxs:
            candidates_n: List[Tuple[float, int]] = []
            for ni in neutral_idxs:
                d_n_e = dd_raw[ni][ei]
                max_dist_saved = 0.0
                d_M_N = float("inf")
                for mi in my_idxs:
                    d_mn = td_my[mi][ni]
                    if d_mn < d_M_N:
                        d_M_N = d_mn
                    saved_m = td_my[mi][ei] - (d_mn + relay_dist + d_n_e)
                    if saved_m > max_dist_saved:
                        max_dist_saved = saved_m
                time_saved = max_dist_saved / speed
                if time_saved <= 1e-4:
                    continue
                t_via_N = (d_M_N + relay_dist + d_n_e) / speed
                opt_win_margin = (
                    (-base_en_end)
                    - root.ships[ni]
                    + (en_proj_prod * prod_rate) * time_saved
                    + (tctx.prod[ni] * prod_rate) * max(0.0, t_end - t_via_N)
                )
                if opt_win_margin > best_margin:
                    candidates_n.append((opt_win_margin, ni))

            if candidates_n:
                candidates_n.sort(key=lambda x: -x[0])
                for _opt_m, ni in candidates_n[:2]:
                    applied = _apply_expand(tctx, root, player, player, ni)
                    if applied is None:
                        continue
                    st_n, _ = applied
                    en_owns_n, en_end_n, _min_n, _lost_n, _tend_n = _simulate_full_attack_state(
                        tctx, st_n, opp, ei, root_player=player, redir_fork_scale=redir_fork_scale, max_enemy_hold_sec=0.0
                    )
                    if not en_owns_n and (-en_end_n) > best_margin:
                        best_margin = -en_end_n
                        best_target = ei
                        best_via_neutral = ni

    if best_target is None:
        return None
    return best_target, best_margin, best_via_neutral
