"""Redirect-ON feint protection: conditional mirror pre-launch & automatic tunnel-aware abort-redirect."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Set, Tuple

from galcon_bot_arena.sim import Fleet

from ..core import Action, HiveContext
from ..future import _LAUNCH_FRONT_OBS, _LAUNCH_FRONT_SU
from ..tunnels import effective_physical_units, fleet_calibrated_eta_and_spread
from .combat import _check_condition1_safety
from .search import _candidate_neutrals
from .state import _ExpandState, _PreFleet, _TickExpandCtx


def _active_enemy_neutral_commitments(ctx: HiveContext) -> List[Tuple[int, float, float, float]]:
    """Return active uncontested enemy neutral-capture fleets: ``[(pid, t_front_sec, fl_ships, n_ships), ...]``.

    Used under Redirect ON to distinguish:
    - Enemy fleets that could still be feints (not yet impacting the neutral), vs
    - Timing windows where our own pre-launched capture starts crashing strictly AFTER
      the enemy fleet starts crashing into its neutral target (so we can abort in time!).
    """
    sim = ctx.sim
    opp = ctx.opp
    by_target: Dict[int, List[Fleet]] = {}
    for fl in sim.fleets.values():
        if fl.owner != opp or fl.ships <= 0.0:
            continue
        tp = sim.planets.get(fl.target)
        if tp is None or tp.owner != 0:
            continue
        by_target.setdefault(tp.id, []).append(fl)

    out: List[Tuple[int, float, float, float]] = []
    for pid, fls in by_target.items():
        tl = ctx.timelines.get(pid)
        if tl is None or tl.final_owner != opp or tl.inc_friendly > 1e-6:
            continue
        tp = sim.planets[pid]
        t_front = float("inf")
        tot_sh = 0.0
        for fl in fls:
            tot_sh += float(fl.ships)
            t_m, h_f, _h_t, _ = fleet_calibrated_eta_and_spread(fl, tp, sim, include_turn=False)
            tf = max(0.0, t_m - h_f)
            if tf < t_front:
                t_front = tf
        if t_front < float("inf"):
            out.append((pid, t_front, tot_sh, float(tp.ships)))
    out.sort(key=lambda x: x[1])
    return out


def _estimate_launch_front_eta(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    target_idx: int,
) -> float:
    """Estimate earliest front-impact ETA (seconds) if ``player`` launches to ``target_idx`` now."""
    need = state.ships[target_idx] + 1.0
    if need <= 0.5:
        return 0.0
    t_own = state.t1 if player == 1 else state.t2
    raw_dist = tctx.geom.raw_dist
    res_arr = tctx.reserved_by_idx
    relay_dist = tctx.relay_dist
    speed = tctx.speed

    srcs: List[Tuple[float, int, float]] = []
    for i in range(tctx.n):
        if state.owner[i] == player and state.cap_dist[i] <= 1e-6:
            av = max(0.0, state.ships[i] - res_arr[i])
            if av >= 1.0 - 1e-6:
                d_f = t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, av), relay_dist)
                srcs.append((d_f, i, av))
    if not srcs:
        return 0.0
    srcs.sort(key=lambda x: x[0])

    rem = need
    earliest_front = float("inf")
    for d_f, si, av in srcs:
        if rem <= 1e-6:
            break
        take = min(rem, av)
        if take < 1.0 - 1e-6:
            continue
        rem -= take
        d_flight = t_own.dist_for_ships_with_relay_by_idx(si, target_idx, take, relay_dist)
        u = effective_physical_units(take)
        if d_flight > 1e-3 and u >= 3 and take >= 6.0:
            obs_extra = max(0.0, d_flight - raw_dist[si][target_idx])
            su = math.sqrt(float(u) - 1.0)
            hf_d = min(d_flight * 0.45, _LAUNCH_FRONT_SU * su + _LAUNCH_FRONT_OBS * obs_extra)
        else:
            hf_d = 0.0
        t_front = max(0.0, (d_flight - hf_d) / speed)
        if t_front < earliest_front:
            earliest_front = t_front
    return 0.0 if earliest_front == float("inf") else earliest_front


def _check_abortable_world2_safety(
    tctx: _TickExpandCtx,
    root: _ExpandState,
    player: int,
    cand_idx: int,
    t_e_front: float,
    margin: float,
    *,
    redir_fork_scale: float = 1.0,
    tunnel_bound_cushion: float = 4.0,
) -> Tuple[bool, float]:
    """World-2 feint-proof safety check (Redirect ON):

    Suppose we launch to ``cand_idx`` right now, and the enemy ABORTS their neutral feint
    right before crashing (at ``t_e_front``) and full-attacks us with 100% of their unabsorbed
    fleet. Because our front impact is strictly after ``t_e_front + reaction_dt``, we abort our
    ``cand_idx``-bound fleet BEFORE a single ship hits ``cand_idx`` (0 neutral loss!) and
    redirect it straight back from its worst pre-impact detour point to defend.

    Returns ``(safe, worst_min_ships)``.
    """
    need = root.ships[cand_idx] + 1.0
    if need <= 0.5:
        return True, 99.0
    t_own = root.t1 if player == 1 else root.t2
    res_arr = tctx.reserved_by_idx
    relay_dist = tctx.relay_dist
    speed = tctx.speed
    cand_pid = tctx.planet_ids[cand_idx]
    cand_p = tctx.sim.planets[cand_pid]

    srcs: List[Tuple[float, int, float]] = []
    for i in range(tctx.n):
        if root.owner[i] == player and root.cap_dist[i] <= 1e-6:
            av = max(0.0, root.ships[i] - res_arr[i])
            if av >= 1.0 - 1e-6:
                d_f = t_own.dist_for_ships_with_relay_by_idx(i, cand_idx, min(need, av), relay_dist)
                srcs.append((d_f, i, av))
    if not srcs:
        return False, -999.0
    srcs.sort(key=lambda x: x[0])

    ships_w2 = list(root.ships)
    extra_fleets: List[_PreFleet] = []
    rem = need
    t_out_max = max(2.0 * tctx.tick_dt, t_e_front + tctx.tick_dt)
    for _d_f, si, av in srcs:
        if rem <= 1e-6:
            break
        take = min(rem, av)
        if take < 1.0 - 1e-6:
            continue
        rem -= take
        ships_w2[si] = max(0.0, ships_w2[si] - take)

        src_pid = tctx.planet_ids[si]
        sx, sy = tctx.xs[si], tctx.ys[si]
        dx = tctx.xs[cand_idx] - sx
        dy = tctx.ys[cand_idx] - sy
        seg = math.hypot(dx, dy)
        if seg > 1e-6:
            d_out = min(seg * 0.80, t_out_max * speed)
            ax = sx + dx * (d_out / seg)
            ay = sy + dy * (d_out / seg)
        else:
            ax, ay = sx, sy

        u_cnt = max(1, int(effective_physical_units(take)))
        vfl = Fleet(
            id=-(100000 + cand_pid * 1000 + src_pid),
            owner=player,
            ships=take,
            x=ax,
            y=ay,
            source=src_pid,
            target=cand_pid,
            radius=max(3.0, min(14.0, 2.5 + 1.1 * math.sqrt(float(u_cnt)))),
            num_units=u_cnt,
        )
        t_tp, h_f, h_t, _ = fleet_calibrated_eta_and_spread(vfl, cand_p, tctx.sim, include_turn=False)
        orig_eta = (t_tp * speed, h_f * speed, h_t * speed)
        extra_fleets.append(
            _PreFleet(
                owner=player,
                ships=take,
                orig_tp_idx=cand_idx,
                orig_tp_owner=0,
                orig_tp_ships=float(cand_p.ships),
                fleet_obj=vfl,
                redir_cache={cand_idx: orig_eta},
                orig_eta=orig_eta,
            )
        )

    if rem > 1e-3 or not extra_fleets:
        return False, -999.0

    root_w2 = _ExpandState(
        owner=root.owner,
        ships=ships_w2,
        cap_dist=root.cap_dist,
        inflight_ships=root.inflight_ships,
        inflight_dist=root.inflight_dist,
        t1=root.t1,
        t2=root.t2,
    )
    tctx_w2 = replace(tctx, fleets=list(tctx.fleets) + extra_fleets)
    safe, wmin, _ = _check_condition1_safety(
        tctx_w2,
        root_w2,
        player,
        margin=margin,
        root_player=player,
        redir_fork_scale=redir_fork_scale,
        tunnel_bound_cushion=tunnel_bound_cushion,
    )
    return safe, wmin


def try_abort_conditional_mirror(
    ctx: HiveContext,
    tctx: _TickExpandCtx,
    root: _ExpandState,
    *,
    mind_name: str,
    horizon_T: float,
    margin: float,
    t_start: float,
    en_commitments: List[Tuple[int, float, float, float]],
    t_e_front_min: float,
    get_commit_world: Callable[[], Tuple[_TickExpandCtx, _ExpandState, float]],
    conditional_mirror_pids: Set[int],
    redir_fork_scale: float,
    tunnel_bound_cushion: float,
) -> Optional[Tuple[List[Action], Dict[str, object], bool]]:
    """Piece 3 (Redirect ON): Automatic tunnel-aware abort-redirect or hold on conditional mirrors.

    Returns ``None`` if execution should proceed normally into expansion planning, or
    ``(actions, stats, did_abort)`` to return immediately from ``suggest_actions``.
    """
    sim = ctx.sim
    my_neutral_fleets: Dict[int, List[Fleet]] = {}
    for fl in sim.fleets.values():
        if fl.owner != ctx.player or fl.ships <= 0.0 or fl.id in ctx.redirected_fleets:
            continue
        tp = sim.planets.get(fl.target)
        if tp is None or tp.owner != 0:
            continue
        tl = ctx.timelines.get(tp.id)
        if tl is not None and tl.inc_enemy <= 1e-6 and (
            tl.final_owner == ctx.player or tp.id in conditional_mirror_pids
        ):
            my_neutral_fleets.setdefault(tp.id, []).append(fl)

    # Prune conditional-mirror tracking once a neutral flips or has no friendly fleet targeting it
    for c_pid in list(conditional_mirror_pids):
        if c_pid not in my_neutral_fleets:
            conditional_mirror_pids.discard(c_pid)

    if not conditional_mirror_pids:
        return None

    abort_margin = max(1.0, margin - 1.5)
    strict_ok, strict_wmin, strict_worst_idx = _check_condition1_safety(
        tctx,
        root,
        ctx.player,
        margin=abort_margin,
        root_player=ctx.player,
        redir_fork_scale=redir_fork_scale,
        tunnel_bound_cushion=tunnel_bound_cushion,
    )
    if strict_ok and strict_wmin >= margin:
        # Strictly safe at FULL margin (e.g. enemy actually burned their ships on E) -> promote!
        conditional_mirror_pids.clear()
        return None
    if strict_ok:
        # Inside hysteresis band [abort_margin, margin): hold steady without stacking
        # extra speculative expansions until enemy commitment resolves!
        stats: Dict[str, object] = {
            "horizon_T": float(horizon_T),
            "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            "cond1_calls": 1,
            "enemy_tunnel_bound_skips": int(tctx.enemy_tunnel_bound_skips),
            "enemy_tunnel_exact_calls": int(tctx.enemy_tunnel_exact_calls),
            "tunnel_stats": tctx.tunnel_cache.frame_stats(),
            "holding_conditional_mirror": sorted(conditional_mirror_pids),
        }
        return [], stats, False

    eligible: List[Tuple[float, int, List[Fleet]]] = []
    for x_pid in conditional_mirror_pids:
        fls = my_neutral_fleets.get(x_pid)
        if not fls:
            continue
        xp = sim.planets[x_pid]
        t_mf = min(
            max(
                0.0,
                fleet_calibrated_eta_and_spread(fl, xp, sim, include_turn=False)[0]
                - fleet_calibrated_eta_and_spread(fl, xp, sim, include_turn=False)[1],
            )
            for fl in fls
        )
        eligible.append((t_mf, x_pid, fls))
    eligible.sort(key=lambda item: -item[0])

    if not eligible:
        return None

    covered_by_enemy_commit = False
    if en_commitments:
        tc_c, rt_c, m_c = get_commit_world()
        c_ok, _c_wmin, _ = _check_condition1_safety(
            tc_c,
            rt_c,
            ctx.player,
            margin=max(1.0, m_c - 1.5),
            root_player=ctx.player,
            redir_fork_scale=redir_fork_scale,
            tunnel_bound_cushion=tunnel_bound_cushion,
        )
        # Still covered if World-1 is safe AND either:
        #   - enemy has ALREADY started crashing into their neutral (t_e_front <= 0.05s), OR
        #   - our conditional capture won't crash until strictly AFTER enemy starts crashing!
        if c_ok and (t_e_front_min <= 0.05 or eligible[0][0] >= t_e_front_min + 0.8 * tctx.tick_dt):
            covered_by_enemy_commit = True

    if covered_by_enemy_commit:
        stats = {
            "horizon_T": float(horizon_T),
            "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            "cond1_calls": 2,
            "enemy_tunnel_bound_skips": int(tctx.enemy_tunnel_bound_skips),
            "enemy_tunnel_exact_calls": int(tctx.enemy_tunnel_exact_calls),
            "tunnel_stats": tctx.tunnel_cache.frame_stats(),
            "holding_conditional_mirror": sorted(conditional_mirror_pids),
        }
        return [], stats, False

    _t_mf, abort_pid, abort_fls = eligible[0]
    owned_idxs = [
        i for i in range(tctx.n) if root.owner[i] == ctx.player and root.cap_dist[i] <= 1e-6
    ]
    if not owned_idxs:
        return None

    # Pick representative fleet (largest) for calibrated turn+obstacle ETA & tunnel routing
    rep_fl = max(abort_fls, key=lambda fl: fl.ships)
    tot_ab = sum(fl.ships for fl in abort_fls)
    if (
        0 <= strict_worst_idx < tctx.n
        and root.owner[strict_worst_idx] == ctx.player
        and root.cap_dist[strict_worst_idx] <= 1e-6
    ):
        dst_idx = strict_worst_idx
    else:
        dst_idx = min(
            owned_idxs,
            key=lambda i: fleet_calibrated_eta_and_spread(
                rep_fl, sim.planets[tctx.planet_ids[i]], sim, include_turn=True
            )[0],
        )
    # Check if redirecting to an intermediate owned hub H and tunneling H -> dst is faster!
    dst_pid = tctx.planet_ids[dst_idx]
    t_best = fleet_calibrated_eta_and_spread(rep_fl, sim.planets[dst_pid], sim, include_turn=True)[0]
    t_my_root = root.t1 if ctx.player == 1 else root.t2
    actual_dst_pid = dst_pid
    for h_idx in owned_idxs:
        if h_idx == dst_idx:
            continue
        h_pid = tctx.planet_ids[h_idx]
        t_to_h = fleet_calibrated_eta_and_spread(rep_fl, sim.planets[h_pid], sim, include_turn=True)[0]
        t_h_to_dst = (
            t_my_root.dist_for_ships_with_relay_by_idx(h_idx, dst_idx, tot_ab, tctx.relay_dist) / tctx.speed
        )
        t_via_h = t_to_h + tctx.relay_sec + t_h_to_dst
        if t_via_h < t_best - 1e-3:
            t_best = t_via_h
            actual_dst_pid = h_pid
    dst_pid = actual_dst_pid
    fids = [fl.id for fl in abort_fls]
    conditional_mirror_pids.discard(abort_pid)
    stats = {
        "horizon_T": float(horizon_T),
        "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
        "cond1_calls": 1,
        "enemy_tunnel_bound_skips": int(tctx.enemy_tunnel_bound_skips),
        "enemy_tunnel_exact_calls": int(tctx.enemy_tunnel_exact_calls),
        "tunnel_stats": tctx.tunnel_cache.frame_stats(),
        "aborted_neutral_id": abort_pid,
        "abort_redirect_dst": dst_pid,
    }
    action = Action.make_redirect(
        priority=120.0,
        mind=mind_name,
        description=(
            f"abort-expand P{abort_pid} -> P{dst_pid} "
            f"({tot_ab:.0f}s, enemy feint/rush, wmin={strict_wmin:+.1f})"
        ),
        target_id=dst_pid,
        fleet_ids=fids,
        tags=("expand_abort", "redirect", "defend"),
        meta={
            "aborted_neutral_id": abort_pid,
            "abort_wmin": strict_wmin,
        },
    )
    return [action], stats, True


def try_conditional_mirror_prelaunch(
    ctx: HiveContext,
    tctx: _TickExpandCtx,
    root: _ExpandState,
    *,
    plan_entries: List[Tuple[int, str, float, float]],
    final_state: _ExpandState,
    strict_nash_pv: List[int],
    horizon_T: float,
    margin: float,
    eff_w_ship: float,
    t_start: float,
    time_budget_ms: float,
    t_e_front_min: float,
    get_commit_world: Callable[[], Tuple[_TickExpandCtx, _ExpandState, float]],
    plan_fn: Callable[..., Tuple[List[Tuple[int, str, float, float]], _ExpandState]],
    get_last_nash_pv: Callable[[], List[int]],
    redir_fork_scale: float,
    tunnel_bound_cushion: float,
) -> Tuple[List[Tuple[int, str, float, float]], _ExpandState, List[int], bool]:
    """Piece 2 (Redirect ON): Feint-proof Conditional Mirror Pre-Launch (Timing Guard + World-1 + World-2)."""
    tc_c, rt_c, m_c = get_commit_world()
    rem_ms = max(2.5, time_budget_ms - (time.perf_counter() - t_start) * 1000.0)
    cond_entries, cond_state = plan_fn(
        ctx, tc_c, rt_c, horizon_T, m_c, budget_ms_override=rem_ms, max_steps=1
    )
    cond_nash_pv = list(get_last_nash_pv())
    if cond_entries:
        top_c_idx = cond_entries[0][0]
        strict_top_idx = plan_entries[0][0] if plan_entries else None
        if top_c_idx != strict_top_idx:
            t_m_front = _estimate_launch_front_eta(tctx, root, ctx.player, top_c_idx)
            if t_m_front >= t_e_front_min + 0.8 * tctx.tick_dt:
                w2_ok, _w2_wmin = _check_abortable_world2_safety(
                    tctx,
                    root,
                    ctx.player,
                    top_c_idx,
                    t_e_front_min,
                    margin,
                    redir_fork_scale=redir_fork_scale,
                    tunnel_bound_cushion=tunnel_bound_cushion,
                )
                if w2_ok:
                    prefer_cond = strict_top_idx is None
                    if not prefer_cond and strict_top_idx is not None:
                        cands_w1 = dict(
                            _candidate_neutrals(
                                tc_c, rt_c, ctx.player, ctx.player, horizon_T, top_k=None, w_ship=eff_w_ship
                            )
                        )
                        prefer_cond = cands_w1.get(top_c_idx, -1e9) > cands_w1.get(strict_top_idx, -1e9) + 1e-3
                    if prefer_cond:
                        safe_cond_entries = [cond_entries[0]]
                        for ent in cond_entries[1:]:
                            ei = ent[0]
                            if _estimate_launch_front_eta(tctx, root, ctx.player, ei) >= t_e_front_min + 0.8 * tctx.tick_dt:
                                safe_cond_entries.append(ent)
                        filtered_nash = [
                            ni
                            for ni in cond_nash_pv
                            if _estimate_launch_front_eta(tctx, root, ctx.player, ni)
                            >= t_e_front_min + 0.8 * tctx.tick_dt
                        ]
                        return safe_cond_entries, cond_state, filtered_nash, True
    return plan_entries, final_state, strict_nash_pv, False
