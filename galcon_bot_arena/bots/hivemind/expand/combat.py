"""Full-Attack combat simulation, Condition 1 safety, and Condition 3 Rush-Punish checks."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from galcon_bot_arena.sim import PRODUCTION_DIVISOR

from ..future import (
    _FLEET_SLICES,
    _LAUNCH_FRONT_OBS,
    _LAUNCH_FRONT_SU,
    _LAUNCH_SLICES,
    _LAUNCH_TAIL_OBS,
    _LAUNCH_TAIL_SU,
)
from ..tunnels import MapTunnels, effective_physical_units, fleet_calibrated_eta_and_spread
from .state import _ExpandState, _TickExpandCtx, _apply_expand


def _simulate_full_attack_state(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    defender: int,
    target_idx: int,
    root_player: int = 0,
    att_tunnels_override: Optional[MapTunnels] = None,
    redir_fork_scale: float = 1.0,
) -> Tuple[bool, float, float, bool, float]:
    """Array-based calibrated FullAttackSimulation on ``_ExpandState``.

    Returns ``(owns_at_end, end_net_ships, min_combat_net_ships, ever_lost, t_end_sec)``.
    When ``tctx.allow_redirect`` is True, helper defender planets ``S != target_idx``
    receive the simplified geometric fork-commitment launch delay
    ``max(reaction_dist, (d_ET + redir_fork_scale * 0.5 * d_ST - d_ST) - cd)``
    while still accumulating their own production before launching.
    With Redirect OFF, already-owned helper planets still have 1-tick ``reaction_dist``.
    """
    n = tctx.n
    geom = tctx.geom
    raw_dist = geom.raw_dist
    prod = tctx.prod
    tlag = tctx.trickle_lag_dist
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    reaction_dist = tctx.reaction_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

    owners = state.owner
    ships_arr = state.ships
    cap_d_arr = state.cap_dist
    attacker = 2 if defender == 1 else 1
    t_def = state.t1 if defender == 1 else state.t2
    t_att = att_tunnels_override if att_tunnels_override is not None else (state.t2 if defender == 1 else state.t1)

    live_owner = tctx.init_owner[target_idx]
    target_prod = prod[target_idx]

    # Closest attacker planet E to target_idx for Redirect-ON fork geometry
    best_e = -1
    d_ET = 0.0
    if tctx.allow_redirect and redir_fork_scale > 1e-6:
        best_d = float("inf")
        for ei in range(n):
            if owners[ei] == attacker:
                d_e = cap_d_arr[ei] + t_att.dist_for_ships_with_relay_by_idx(
                    ei, target_idx, max(10.0, ships_arr[ei]), relay_dist
                )
                if d_e < best_d:
                    best_d = d_e
                    best_e = ei
        if best_e >= 0:
            d_ET = best_d

    events: List[Tuple[float, float, float]] = []  # (dist, signed_ships, signed_prod)

    for i in range(n):
        ow = owners[i]
        if ow == 0:
            continue
        is_def = ow == defender
        sign = 1.0 if is_def else -1.0
        t_own = t_def if is_def else t_att
        p_ships = ships_arr[i]
        if live_owner == 0 and is_def and defender == root_player and i != target_idx:
            p_ships = max(0.0, p_ships - tctx.reserved_by_idx[i])
        p_prod = prod[i]
        cd = cap_d_arr[i]

        if i == target_idx:
            if live_owner == 0:
                wave = tctx.planned_wave_cost[i] + p_ships
                if wave > 1e-6:
                    events.append((cd, sign * wave, 0.0))
            continue

        # Helper defender launch delay:
        # - Redirect OFF: 1-tick reaction time for already-owned planets (cd == 0).
        # - Redirect ON: max(1-tick reaction, (d_ET + scale * 0.5 * d_ST - d_ST) - cd).
        # While S waits, S accumulates production and launches everything together at eff_cd.
        fork_launch_delay = 0.0
        if is_def:
            base_react = reaction_dist if cd <= 1e-6 else 0.0
            if best_e >= 0 and tctx.allow_redirect and redir_fork_scale > 1e-6:
                d_ST = t_def.dist_for_ships_with_relay_by_idx(i, target_idx, max(10.0, p_ships), relay_dist)
                if d_ST > 1e-3:
                    fork_gap = 0.5 * d_ST
                    fork_launch_delay = max(base_react, (d_ET + redir_fork_scale * fork_gap - d_ST) - cd)
                else:
                    fork_launch_delay = base_react
            else:
                fork_launch_delay = base_react

        eff_cd = cd + fork_launch_delay
        acc_ships = (p_prod * prod_rate * (fork_launch_delay / speed)) if fork_launch_delay > 1e-6 else 0.0
        wave_ships = p_ships + acc_ships

        d_prod = eff_cd + t_own.small_dist_with_relay_by_idx(i, target_idx, relay_dist) + tlag[i]
        events.append((d_prod, 0.0, sign * p_prod))

        if wave_ships > 1e-6:
            d_flight = t_own.dist_for_ships_with_relay_by_idx(i, target_idx, wave_ships, relay_dist)
            d_mid = eff_cd + d_flight
            u = effective_physical_units(wave_ships)
            if d_flight > 1e-3 and u >= 3 and wave_ships >= 6.0:
                obs_extra = max(0.0, d_flight - raw_dist[i][target_idx])
                su = math.sqrt(float(u) - 1.0)
                hf = min(d_flight * 0.45, _LAUNCH_FRONT_SU * su + _LAUNCH_FRONT_OBS * obs_extra)
                ht = _LAUNCH_TAIL_SU * su + _LAUNCH_TAIL_OBS * obs_extra
                for off, wt in _LAUNCH_SLICES:
                    dk = d_mid + (off * hf if off < 0.0 else off * ht)
                    if dk < eff_cd:
                        dk = eff_cd
                    events.append((dk, sign * wave_ships * wt, 0.0))
            else:
                events.append((d_mid, sign * wave_ships, 0.0))

    if tctx.fleets:
        sim = tctx.sim
        target_p = sim.planets[tctx.planet_ids[target_idx]]
        allow_redir = tctx.allow_redirect
        # Deduct any already-owned landing-tail ships that were spent by hypothetical captures in `state`
        init_inc = tctx.init_owned_inc_ships
        cur_inc = state.inflight_ships
        rem_deduct: Optional[Dict[int, float]] = None
        for idx_i in range(n):
            used = init_inc[idx_i] - cur_inc[idx_i]
            if used > 1e-4:
                if rem_deduct is None:
                    rem_deduct = {}
                rem_deduct[idx_i] = used

        for pf in tctx.fleets:
            fl_ships = pf.ships
            if rem_deduct is not None and pf.orig_tp_idx in rem_deduct and pf.owner == pf.orig_tp_owner:
                ded = min(fl_ships, rem_deduct[pf.orig_tp_idx])
                fl_ships -= ded
                rem_deduct[pf.orig_tp_idx] -= ded
                if fl_ships <= 1e-4:
                    continue

            is_def = pf.owner == defender
            t_own = t_def if is_def else t_att
            direct_t = pf.orig_tp_idx == target_idx
            if direct_t or allow_redir:
                eta_tup = pf.redir_cache.get(target_idx)
                if eta_tup is None:
                    t_m, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(
                        pf.fleet_obj, target_p, sim, include_turn=(not direct_t)
                    )
                    eta_tup = (t_m * speed, h_f * speed, h_t * speed, obs_dt * speed)
                    pf.redir_cache[target_idx] = eta_tup
                if len(eta_tup) == 4:
                    d_mid, hf_d, ht_d, obs_d = eta_tup
                else:
                    d_mid, hf_d, ht_d = eta_tup
                    obs_d = 0.0

                # Redirect-ON mid-flight tunneling (non-Euclidean Galcon tunnel space!):
                # Even with ZERO obstacles on F -> target, a chain of large owned planets H1->H2->...
                # can beat direct flight via 2*R radius-teleportation! So we NEVER skip on obs_d==0.
                # Instead, pre-filter owned hubs with the strict O(1) non-Euclidean lower bound:
                #   d_h_t = min(small_dist[H][T], tunnel_dist[H][T] + max(0, hop_count[H][T] - 1) * relay_dist)
                #   lb(H) = max(cap_dist[H], raw_to_H) + relay_dist + d_h_t
                # Check calibrated turn+obstacle ETA (cached per tick in pf.redir_cache[H]) on top 2
                # survivors, and only run exact multi-ship tunnel dist if it STILL beats d_mid after turn!
                if allow_redir and d_mid > relay_dist + 4.0:
                    fl_obj = pf.fleet_obj
                    fx = float(fl_obj.x)
                    fy = float(fl_obj.y)
                    td_own = t_own.tunnel_dist
                    hc_own = t_own.hop_count
                    sd_own = tctx.geom.small_dist
                    xs_a = tctx.xs
                    ys_a = tctx.ys
                    rad_a = tctx.geom.radii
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
                        raw_to_h = max(0.0, math.hypot(xs_a[hi] - fx, ys_a[hi] - fy) - rad_a[hi] - 4.0)
                        lb = (cd_h if cd_h > raw_to_h else raw_to_h) + relay_dist + d_h_t
                        if lb < d_mid - 1.0:
                            hub_cands.append((lb, hi))
                    if hub_cands:
                        if len(hub_cands) > 1:
                            hub_cands.sort(key=lambda x: x[0])
                        if len(hub_cands) > 2:
                            hub_cands = hub_cands[:2]
                        pids_a = tctx.planet_ids
                        for lb_h, hi in hub_cands:
                            if lb_h >= d_mid - 1.0:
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
                            hc_ht = hc_own[hi][target_idx]
                            d_small_rel = td_own[hi][target_idx] + (hc_ht - 1) * relay_dist if hc_ht > 1 else td_own[hi][target_idx]
                            d_sd = sd_own[hi][target_idx]
                            if d_sd < d_small_rel:
                                d_small_rel = d_sd
                            if arr_h + relay_dist + d_small_rel >= d_mid - 1.0:
                                continue
                            d_rest_h = t_own.dist_for_ships_with_relay_by_idx(hi, target_idx, fl_ships, relay_dist)
                            d_via_h = arr_h + relay_dist + d_rest_h
                            if d_via_h < d_mid - 1.0:
                                d_mid = d_via_h
                                hf_d = hf_h
                                ht_d = ht_h
            else:
                if pf.orig_tp_owner == 0:
                    fl_ships = max(0.0, fl_ships - pf.orig_tp_ships)
                    if fl_ships <= 1e-4:
                        continue
                d_tp, hf_d, ht_d = pf.orig_eta
                d_rest = t_own.dist_for_ships_with_relay_by_idx(pf.orig_tp_idx, target_idx, fl_ships, relay_dist)
                d_mid = d_tp + d_rest + relay_dist

            fl_sign = 1.0 if is_def else -1.0
            if fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5):
                for off, wt in _FLEET_SLICES:
                    dk = d_mid + (off * hf_d if off < 0.0 else off * ht_d)
                    if dk < 0.0:
                        dk = 0.0
                    events.append((dk, fl_sign * fl_ships * wt, 0.0))
            else:
                events.append((max(0.0, d_mid), fl_sign * fl_ships, 0.0))

    events.sort(key=lambda x: x[0])
    if events and tctx.settle_dist > 1e-6:
        events.append((events[-1][0] + tctx.settle_dist, 0.0, 0.0))

    t_end = (events[-1][0] / speed) if events else 0.0

    # Target starts either already owned at t=0 (friendly or enemy) or neutral.
    if live_owner == defender:
        def_owns = True
        is_neutral = False
        net_ships = ships_arr[target_idx]
        net_prod = target_prod
    elif live_owner == attacker:
        def_owns = False
        is_neutral = False
        net_ships = -ships_arr[target_idx]
        net_prod = -target_prod
    else:
        def_owns = False
        is_neutral = True
        net_ships = -tctx.init_neutral_cost[target_idx]
        net_prod = 0.0

    att_buf = 0.0
    att_prod_buf = 0.0
    ever_lost = False
    enemy_engaged = False
    last_dist = 0.0
    min_net = float("inf")

    def _advance_owned(dt_seg: float) -> None:
        nonlocal net_ships, net_prod, def_owns, ever_lost
        assert not is_neutral
        if dt_seg <= 0.0:
            return
        old_net = net_ships
        new_net = old_net + net_prod * prod_rate * dt_seg
        if def_owns and new_net < 0.0 and net_prod < -1e-9:
            t_flip = max(0.0, min(dt_seg, -old_net / (net_prod * prod_rate)))
            def_owns = False
            ever_lost = True
            net_prod -= 2.0 * target_prod
            net_ships = net_prod * prod_rate * max(0.0, dt_seg - t_flip)
        elif not def_owns and new_net > 0.0 and net_prod > 1e-9:
            t_flip = max(0.0, min(dt_seg, -old_net / (net_prod * prod_rate)))
            def_owns = True
            net_prod += 2.0 * target_prod
            net_ships = net_prod * prod_rate * max(0.0, dt_seg - t_flip)
        else:
            net_ships = new_net

    for dist, d_sh, d_pr in events:
        dt = (dist - last_dist) / speed
        if dt > 0.0:
            last_dist = dist
            if is_neutral:
                old_net = net_ships
                old_att = att_buf
                new_net = old_net + net_prod * prod_rate * dt
                if old_net <= 0.0 < new_net and net_prod > 1e-9:
                    t_flip = max(0.0, min(dt, -old_net / (net_prod * prod_rate)))
                    att_at_flip = old_att + att_prod_buf * prod_rate * t_flip
                    is_neutral = False
                    net_ships = -att_at_flip
                    net_prod -= att_prod_buf
                    att_buf = 0.0
                    att_prod_buf = 0.0
                    if net_ships >= 0.0:
                        def_owns = True
                        net_prod += target_prod
                    else:
                        def_owns = False
                        ever_lost = True
                        net_prod -= target_prod
                    _advance_owned(dt - t_flip)
                else:
                    net_ships = new_net
                    att_buf = old_att + att_prod_buf * prod_rate * dt
            else:
                _advance_owned(dt)
            if not is_neutral and enemy_engaged and net_ships < min_net:
                min_net = net_ships

        if d_sh < 0.0 or d_pr < 0.0:
            enemy_engaged = True

        if is_neutral:
            if d_sh > 0.0:
                net_ships += d_sh
            elif d_sh < 0.0:
                att_buf -= d_sh
            if d_pr > 0.0:
                net_prod += d_pr
            elif d_pr < 0.0:
                att_prod_buf -= d_pr
            if net_ships > 1e-6:
                is_neutral = False
                net_ships -= att_buf
                net_prod -= att_prod_buf
                att_buf = 0.0
                att_prod_buf = 0.0
                if net_ships >= 0.0:
                    def_owns = True
                    net_prod += target_prod
                else:
                    def_owns = False
                    ever_lost = True
                    net_prod -= target_prod
        else:
            net_ships += d_sh
            net_prod += d_pr
            if def_owns and net_ships < 0.0:
                def_owns = False
                ever_lost = True
                net_prod -= 2.0 * target_prod
            elif not def_owns and net_ships > 0.0:
                def_owns = True
                net_prod += 2.0 * target_prod

        if not is_neutral and enemy_engaged and net_ships < min_net:
            min_net = net_ships

    end_net = (net_ships - att_buf) if is_neutral else net_ships
    if min_net == float("inf"):
        min_net = end_net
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
        owns, end_net, _min_net, _lost, t_end = _simulate_full_attack_state(
            tctx, state, player, ci, root_player=root_player, redir_fork_scale=redir_fork_scale
        )
        eff = end_net if owns else min(end_net, -1.0)

        # Enclosing-circle pessimistic bound for enemy rush-tunnel neutrals N (only if base passed!)
        if eff >= margin and en_to_neutral_d:
            d_E_T = float("inf")
            for ei in en_idxs:
                dt_e = cap_d_arr[ei] + td_att[ei][ci]
                if dt_e < d_E_T:
                    d_E_T = dt_e
            if d_E_T < float("inf"):
                bound_suspects: List[Tuple[float, int]] = []
                for ni, d_E_N in en_to_neutral_d.items():
                    d_via_N = d_E_N + relay_dist + dd_raw[ni][ci]
                    time_saved = (d_E_T - d_via_N) / speed
                    if time_saved <= 1e-4:
                        continue
                    t_via_N = d_via_N / speed
                    pess_end = (
                        eff
                        + ships_arr[ni]
                        - (my_proj_prod * prod_rate) * time_saved
                        - (tctx.prod[ni] * prod_rate) * max(0.0, t_end - t_via_N)
                    )
                    if pess_end >= margin + tunnel_bound_cushion:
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
                        owns_t, end_t, _min_t, _lost_t, _tend_t = _simulate_full_attack_state(
                            tctx, st_en, player, ci, root_player=root_player, redir_fork_scale=redir_fork_scale
                        )
                        eff_t = end_t if owns_t else min(end_t, -1.0)
                        if eff_t < eff:
                            eff = eff_t
                        if eff < margin:
                            break

        if eff < worst_eff:
            worst_eff = eff
            worst_idx = ci

        if eff < margin:
            if ci == gained_idx:
                return False, eff, ci
            # Existing planet failed: is it significant vs what we gain?
            if gained_idx < 0 or ci in core_set or (2.0 * tctx.prod[ci] >= 0.65 * gained_prod):
                return False, eff, ci
            # Small outer outpost failed -> remember to test enemy tunneling through it!
            insignificant_failed.append(ci)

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
            )
            eff = end_net if owns else min(end_net, -1.0)
            if eff < core_worst:
                core_worst = eff
                core_widx = ci
            if eff < margin:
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
    if my_surplus < 15.0:
        return None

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
        if tctx.prod[ei] < 50.0 and len(en_idxs) > 1:
            continue
        # Run FullAttack from enemy's perspective as defender
        en_owns, base_en_end, _en_min, _lost, t_end = _simulate_full_attack_state(
            tctx, root, opp, ei, root_player=player, redir_fork_scale=redir_fork_scale
        )
        if not en_owns and (-base_en_end) > best_margin:
            best_margin = -base_en_end
            best_target = ei
            best_via_neutral = None

        # Rush-enabling tunnel check: can we capture neutral N on the way to E_T to win faster?
        if neutral_idxs:
            d_M_E = min(td_my[mi][ei] for mi in my_idxs)
            candidates_n: List[Tuple[float, int]] = []
            for ni in neutral_idxs:
                d_M_N = min(td_my[mi][ni] for mi in my_idxs)
                d_via_N = d_M_N + relay_dist + dd_raw[ni][ei]
                time_saved = (d_M_E - d_via_N) / speed
                if time_saved <= 1e-4:
                    continue
                t_via_N = d_via_N / speed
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
                        tctx, st_n, opp, ei, root_player=player, redir_fork_scale=redir_fork_scale
                    )
                    if not en_owns_n and (-en_end_n) > best_margin:
                        best_margin = -en_end_n
                        best_target = ei
                        best_via_neutral = ni

    if best_target is None:
        return None
    return best_target, best_margin, best_via_neutral
