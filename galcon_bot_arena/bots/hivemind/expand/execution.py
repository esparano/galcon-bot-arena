"""Phase 0 Rush-Punish action builder and Phase 4 single-send tunnel-routed execution."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Set, Tuple

from galcon_bot_arena.sim import PRODUCTION_DIVISOR

from ..core import Action, HiveContext, Plan, SendLeg
from .combat import _check_condition3_rush_punish
from .search import _state_d_com
from .state import _ExpandState, _TickExpandCtx


def try_rush_punish_action(
    ctx: HiveContext,
    tctx: _TickExpandCtx,
    root: _ExpandState,
    *,
    mind_name: str,
    horizon_T: float,
    t_start: float,
    rush_win_margin: float,
    redir_fork_scale: float,
    commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None,
) -> Optional[Tuple[Action, Dict[str, object]]]:
    """Phase 0 (Condition 3): Build an all-out tunnel-routed Rush-Punish Action if enemy over-expanded."""
    rush = _check_condition3_rush_punish(
        tctx,
        root,
        ctx.player,
        rush_win_margin=rush_win_margin,
        redir_fork_scale=redir_fork_scale,
    )
    if rush is None:
        return None
    en_idx, win_m, via_n_idx = rush
    if commit_world is not None:
        tc_c, rt_c, _m_c = commit_world
        rush_c = _check_condition3_rush_punish(
            tc_c,
            rt_c,
            ctx.player,
            rush_win_margin=rush_win_margin,
            redir_fork_scale=redir_fork_scale,
        )
        if rush_c is None:
            return None
        win_m = min(win_m, rush_c[1])
    en_pid = tctx.planet_ids[en_idx]
    target_pid = tctx.planet_ids[via_n_idx] if via_n_idx is not None else en_pid
    legs: List[SendLeg] = []
    total_send = 0.0
    for i in range(tctx.n):
        if root.owner[i] == ctx.player and root.cap_dist[i] <= 1e-6:
            av = max(0.0, root.ships[i] - tctx.reserved_by_idx[i])
            if av >= 1.0:
                legs.append(
                    SendLeg(
                        src_id=tctx.planet_ids[i],
                        desired_ships=av,
                        use_tunnel=True,
                    )
                )
                total_send += av
    if not legs or total_send < 15.0:
        return None

    stats: Dict[str, object] = {
        "horizon_T": float(horizon_T),
        "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
        "cond1_calls": 0,
        "enemy_tunnel_bound_skips": int(tctx.enemy_tunnel_bound_skips),
        "enemy_tunnel_exact_calls": int(tctx.enemy_tunnel_exact_calls),
        "tunnel_stats": tctx.tunnel_cache.frame_stats(),
        "rush_punish_target": en_pid,
        "rush_via_neutral": tctx.planet_ids[via_n_idx] if via_n_idx is not None else None,
    }
    via_txt = f" via P{target_pid}" if via_n_idx is not None else ""
    action = Action.make_send(
        priority=42.0 + min(30.0, win_m),
        mind=mind_name,
        description=f"rush P{en_pid}{via_txt} (send={total_send:.0f}s, win_margin={win_m:+.1f})",
        target_id=target_pid,
        legs=legs,
        tags=("attack", "rush", "rush_punish"),
        meta={
            "rush_win_margin": win_m,
            "rush_target_id": en_pid,
            "rush_via_neutral_id": target_pid if via_n_idx is not None else None,
        },
    )
    return action, stats


def build_bundled_expand_action(
    ctx: HiveContext,
    tctx: _TickExpandCtx,
    root: _ExpandState,
    final_state: _ExpandState,
    plan_entries: List[Tuple[int, str, float, float]],
    *,
    mind_name: str,
    horizon_T: float,
    t_start: float,
    enable_planned_tunneling: bool,
    last_nash_pv_my_idxs: List[int],
    used_conditional_mirror: bool,
    active_relays: Dict[int, Tuple[int, float, int]],
    conditional_mirror_pids: Set[int],
    last_plan_stats: Dict[str, object],
) -> List[Action]:
    """Phase 4: Tunnel-routed single-send highest-production branch execution + Nash-PV pre-staging."""
    sim = ctx.sim
    t_plan = final_state.t1 if ctx.player == 1 else final_state.t2
    al_plan = t_plan.alias_idx
    relay_dist = tctx.relay_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

    # Working available ships at owned planets (`cap_dist == 0`) AND incoming relay surplus
    # (both on unflipped captures `cap_dist > 0` AND landing tails on already-owned hubs!)
    avail_owned: Dict[int, float] = {}
    avail_inflight: Dict[int, Tuple[float, float]] = {}  # idx -> (eta_dist, relayable_ships)
    for i in range(tctx.n):
        if root.owner[i] == ctx.player:
            if root.cap_dist[i] <= 1e-6:
                av = max(0.0, root.ships[i] - tctx.reserved_by_idx[i])
                if av >= 1.0 - 1e-6:
                    avail_owned[i] = av
                if root.inflight_ships[i] >= 1.0 - 1e-6:
                    avail_inflight[i] = (root.inflight_dist[i], root.inflight_ships[i])
            else:
                sur = root.ships[i] - 1.0
                if sur >= 1.0 - 1e-6:
                    avail_inflight[i] = (root.cap_dist[i], sur)

    # Atomic per-target records: emitted individually with their first-hop target_id so
    # HiveMindBot's universal consolidate_actions() naturally combines same-tunnel captures+relays
    # (e.g. P6 + P8 via P6) and cross-mind companions (e.g. Expand P10 + FeedFront P10).
    atomic_specs: List[Dict[str, object]] = []
    # Track all planned source ship needs per target_pid so on_executed reserves deferred targets cleanly.
    all_planned_reqs: List[Tuple[int, Dict[int, float], float]] = []  # (t_pid, {src_pid: amt}, val)
    emitted_hops_srcs: Dict[int, Set[int]] = {}  # hop_idx -> {src_idx, ...}

    for t_idx, stage_lbl, adv, wmin in plan_entries:
        t_pid = tctx.planet_ids[t_idx]
        need = root.ships[t_idx] + 1.0
        if need <= 0.5:
            continue

        cand_srcs: List[Tuple[float, float, bool, int, float]] = []  # (sort_d, arr_d, is_owned, src_idx, avail)
        for si, av in avail_owned.items():
            if av >= 1.0 - 1e-6:
                d_t = t_plan.dist_for_ships_with_relay_by_idx(si, t_idx, min(need, av), relay_dist)
                cand_srcs.append((d_t, d_t, True, si, av))
        for si, (cd, sur) in avail_inflight.items():
            if sur >= 1.0 - 1e-6:
                d_t = cd + t_plan.dist_for_ships_with_relay_by_idx(si, t_idx, min(need, sur), relay_dist)
                # Prefer already-flying relay surplus on a hub over sending duplicate fresh ships from behind
                cand_srcs.append((d_t - 0.5 * tctx.speed, d_t, False, si, sur))
        cand_srcs.sort(key=lambda x: x[0])

        rem = need
        cap_dist_t = 0.0
        target_owned_legs: List[Tuple[int, int, float]] = []  # (hop_idx, src_idx, take)
        target_inflight_used: List[Tuple[int, float]] = []    # (src_idx, take)

        for _sort_d, d_t, is_owned, si, av in cand_srcs:
            if rem <= 1e-6:
                break
            take = min(rem, av)
            if take < 1.0 - 1e-6:
                continue
            rem -= take
            if d_t > cap_dist_t:
                cap_dist_t = d_t

            if not is_owned:
                target_inflight_used.append((si, take))
                continue

            if enable_planned_tunneling:
                d_dir = tctx.geom.fleet_direct_dist_by_idx(si, t_idx, take)
                d_tun = t_plan.dist_for_ships_with_relay_by_idx(si, t_idx, take, relay_dist)
                first_hop = al_plan[si][t_idx]
                first_hop_pid = tctx.planet_ids[first_hop]
                # Never tunnel through an uncaptured conditional-mirror neutral (avoid crashing
                # extra ships into it before enemy commits; can redirect through it once captured).
                hop_is_cond_neutral = (
                    first_hop != t_idx
                    and first_hop_pid in conditional_mirror_pids
                    and sim.planets[first_hop_pid].owner == 0
                )
                if d_tun < d_dir - 1e-3 and final_state.owner[first_hop] == ctx.player and not hop_is_cond_neutral:
                    hop_idx = first_hop
                else:
                    hop_idx = t_idx
            else:
                hop_idx = t_idx

            target_owned_legs.append((hop_idx, si, take))

        if rem > 0.5:
            continue

        for si, take in target_inflight_used:
            cd_s, cur_sur = avail_inflight[si]
            avail_inflight[si] = (cd_s, max(0.0, cur_sur - take))
            # Protect landing tail on hub `si` so FeedFront/Attack don't steal it before it launches at `t_pid`!
            hub_pid = tctx.planet_ids[si]
            eta_hub_ticks = max(4, int(math.ceil((cd_s / tctx.speed) / sim.tick_dt)) + 4)
            prev_rel = active_relays.get(hub_pid)
            if prev_rel is None or prev_rel[0] == t_pid:
                active_relays[hub_pid] = (t_pid, need, sim.tick + min(16, eta_hub_ticks))
        for _hop_idx, si, take in target_owned_legs:
            avail_owned[si] = max(0.0, avail_owned[si] - take)

        if not target_owned_legs:
            continue

        # If a hub H is still waiting for its own landing tail (`si` in `target_inflight_used`),
        # hold H's owned ships for 1 tick instead of pre-splatting `t_idx` early!
        inflight_src_set = {si for si, _tk in target_inflight_used}
        if inflight_src_set:
            target_owned_legs = [
                (h, si, tk) for (h, si, tk) in target_owned_legs if not (h == t_idx and si in inflight_src_set)
            ]
            if not target_owned_legs:
                continue

        # If some ships are tunneling into an already-owned hub H while H itself also contributes
        # ships to `t_idx`, only feed the shortfall into H this tick and let H hold its ships!
        distinct_hops = {h for h, _si, _tk in target_owned_legs}
        if t_idx in distinct_hops and len(distinct_hops) > 1:
            feed_only = [(h, si, tk) for h, si, tk in target_owned_legs if h != t_idx]
            if feed_only:
                target_owned_legs = feed_only

        t_cap_sec = cap_dist_t / tctx.speed
        net_gain_t = (tctx.prod[t_idx] * prod_rate) * max(0.0, horizon_T - t_cap_sec) - root.ships[t_idx]
        score_t = max(adv, max(0.0, net_gain_t))

        # Group THIS single target's legs by first-hop destination (usually 1 hop).
        per_hop_srcs: Dict[int, Dict[int, float]] = {}
        for hop_idx, si, take in target_owned_legs:
            hmap = per_hop_srcs.setdefault(hop_idx, {})
            hmap[si] = hmap.get(si, 0.0) + take
            emitted_hops_srcs.setdefault(hop_idx, set()).add(si)

        for hop_idx, src_map in per_hop_srcs.items():
            hop_pid = tctx.planet_ids[hop_idx]
            is_capture = hop_idx == t_idx and root.owner[t_idx] == 0
            is_relay = hop_idx != t_idx
            # A relay through a hub NOT yet owned or in-flight-captured (`root.owner[hop_idx] != player`)
            # is combine_only so it executes strictly bundled with that hub's capture action.
            is_unowned_relay = is_relay and root.owner[hop_idx] != ctx.player
            plan_obj = (
                Plan(
                    mind=mind_name,
                    kind="expand_capture",
                    target_id=t_pid,
                    data={"cap_dist": cap_dist_t, "stage_val": max(0.0, net_gain_t)},
                )
                if is_capture
                else Plan(
                    mind=mind_name,
                    kind="expand_relay",
                    target_id=t_pid,
                    data={"hop_id": hop_pid},
                )
            )
            relay_info: Optional[Tuple[int, int, float, int, bool]] = None
            if is_relay:
                eta_hub_ticks = max(4, int(math.ceil((cap_dist_t / tctx.speed) / sim.tick_dt)) + 6)
                relay_info = (hop_pid, t_pid, need, sim.tick + min(16, eta_hub_ticks), False)
            src_pid_map = {tctx.planet_ids[si]: amt for si, amt in src_map.items() if amt >= 1.0 - 1e-6}
            all_planned_reqs.append((t_pid, src_pid_map, max(25.0, score_t + 14.0)))
            atomic_specs.append(
                {
                    "hop_idx": hop_idx,
                    "hop_pid": hop_pid,
                    "t_idx": t_idx,
                    "t_pid": t_pid,
                    "stage_lbl": stage_lbl,
                    "src_map": src_map,
                    "plan": plan_obj,
                    "relay_info": relay_info,
                    "is_capture": is_capture,
                    "combine_only": is_unowned_relay,
                    "score": score_t,
                    "net_gain": max(0.0, net_gain_t),
                    "wmin": wmin,
                    "prod": float(tctx.prod[t_idx]),
                    "neutral_cost": float(sim.planets[hop_pid].ships) if (is_capture and sim.planets[hop_pid].owner == 0) else 0.0,
                    "t_cap": t_cap_sec if is_capture else 0.0,
                }
            )

    last_plan_stats["elapsed_ms"] = (time.perf_counter() - t_start) * 1000.0
    last_plan_stats["tunnel_stats"] = tctx.tunnel_cache.frame_stats()

    if not atomic_specs:
        return []

    # Emit Nash-PV downstream same-tunnel relays as atomic combine_only Actions across ALL emitted
    # branches (consolidate_actions naturally bundles them with their first-hop capture!).
    if enable_planned_tunneling and last_nash_pv_my_idxs and not used_conditional_mirror:
        already_planned = {ti for ti, _s, _a, _w in plan_entries}
        nash_extras = [ni for ni in last_nash_pv_my_idxs if ni not in already_planned and root.owner[ni] == 0]
        if nash_extras:
            t_nash = tctx.tunnel_cache.with_planets_idx(t_plan, nash_extras)
            al_nash = t_nash.alias_idx
            nash_owner_set = set(nash_extras)
            avail_local = dict(avail_owned)
            for nt_idx in nash_extras:
                need_nt = root.ships[nt_idx] + 1.0
                if need_nt <= 0.5:
                    continue
                best_choice: Optional[Tuple[float, int, int]] = None  # (d_tun, hop_idx, src_idx)
                for hop_idx, hop_srcs in emitted_hops_srcs.items():
                    for si in hop_srcs:
                        av_si = avail_local.get(si, 0.0)
                        if av_si < need_nt - 1e-4:
                            continue
                        # Only pre-bundle Nash-PV relays onto nearby hubs (<= 2.5s direct flight)
                        if tctx.geom.fleet_direct_dist_by_idx(si, hop_idx, max(10.0, need_nt)) / tctx.speed > 2.5:
                            continue
                        d_dir = tctx.geom.fleet_direct_dist_by_idx(si, nt_idx, need_nt)
                        d_tun = t_nash.dist_for_ships_with_relay_by_idx(si, nt_idx, need_nt, relay_dist)
                        first_hop = al_nash[si][nt_idx]
                        if (
                            first_hop == hop_idx
                            and d_tun < d_dir - 1e-3
                            and (final_state.owner[first_hop] == ctx.player or first_hop in nash_owner_set)
                        ):
                            if best_choice is None or d_tun < best_choice[0]:
                                best_choice = (d_tun, hop_idx, si)
                if best_choice is None:
                    continue
                d_tun_nt, hop_idx, best_si = best_choice
                avail_local[best_si] = max(0.0, avail_local[best_si] - need_nt)
                hop_pid = tctx.planet_ids[hop_idx]
                nt_pid = tctx.planet_ids[nt_idx]
                t_cap_nt = d_tun_nt / tctx.speed
                net_gain_nt = max(0.0, (tctx.prod[nt_idx] * prod_rate) * max(0.0, horizon_T - t_cap_nt) - root.ships[nt_idx])
                atomic_specs.append(
                    {
                        "hop_idx": hop_idx,
                        "hop_pid": hop_pid,
                        "t_idx": nt_idx,
                        "t_pid": nt_pid,
                        "stage_lbl": "nash",
                        "src_map": {best_si: need_nt},
                        "plan": Plan(
                            mind=mind_name,
                            kind="expand_relay",
                            target_id=nt_pid,
                            data={"hop_id": hop_pid, "nash_bundled": True},
                        ),
                        "relay_info": (hop_pid, nt_pid, need_nt, sim.tick + 12, True),
                        "is_capture": False,
                        "combine_only": True,
                        "score": net_gain_nt,
                        "net_gain": net_gain_nt,
                        "wmin": 0.0,
                        "prod": float(tctx.prod[nt_idx]),
                        "neutral_cost": 0.0,
                        "t_cap": 0.0,
                    }
                )

    d_com_val = _state_d_com(tctx, root, ctx.player)
    planned_reqs_by_target: Dict[int, Dict[int, float]] = {}
    for req_tpid, req_srcs, _req_val in all_planned_reqs:
        cur_m = planned_reqs_by_target.setdefault(req_tpid, {})
        for spid, damt in req_srcs.items():
            cur_m[spid] = cur_m.get(spid, 0.0) + damt

    out_actions: List[Action] = []
    for spec in atomic_specs:
        hop_pid = int(spec["hop_pid"])
        t_pid = int(spec["t_pid"])
        stage_lbl = str(spec["stage_lbl"])
        src_map: Dict[int, float] = spec["src_map"]  # type: ignore[assignment]
        plan_obj: Plan = spec["plan"]  # type: ignore[assignment]
        relay_info: Optional[Tuple[int, int, float, int, bool]] = spec["relay_info"]  # type: ignore[assignment]
        is_capture = bool(spec["is_capture"])
        combine_only = bool(spec["combine_only"])
        score_t = float(spec["score"])
        net_gain_t = float(spec["net_gain"])
        wmin = float(spec["wmin"])
        t_prod = float(spec["prod"])

        legs = [
            SendLeg(src_id=tctx.planet_ids[si], desired_ships=amt, use_tunnel=False)
            for si, amt in src_map.items()
            if amt >= 1.0 - 1e-6
        ]
        if not legs:
            continue

        mark_cond_mirror = (
            used_conditional_mirror
            and is_capture
            and sim.planets[hop_pid].owner == 0
        )

        def _make_on_executed(
            _relay_info=relay_info,
            _mark_cond_mirror=mark_cond_mirror,
            _hop_pid=hop_pid,
            _this_t_pid=t_pid,
            _all_reqs=all_planned_reqs,
        ):
            def _on_expand_executed(_exec_ctx: HiveContext) -> None:
                if _relay_info is not None:
                    hub_id, dst_id, rel_need, exp_tick, force_overwrite = _relay_info
                    prev_rel = active_relays.get(hub_id)
                    if force_overwrite or prev_rel is None or prev_rel[0] == dst_id:
                        active_relays[hub_id] = (dst_id, rel_need, exp_tick)
                if _mark_cond_mirror:
                    conditional_mirror_pids.add(_hop_pid)
                    last_plan_stats["conditional_mirror_target"] = _hop_pid
                # Protect ships reserved for OTHER planned captures/relays not executed on this tick
                # (skip any target already executed in this action or consolidated into it).
                already_done = set(_exec_ctx.planned_captures.keys()) | set(_exec_ctx.expand_relayed_targets)
                already_done.add(_this_t_pid)
                for req_tpid, req_srcs, req_val in _all_reqs:
                    if req_tpid in already_done:
                        continue
                    for spid, damt in req_srcs.items():
                        if spid in _exec_ctx.live_ships and damt > 1e-4:
                            _exec_ctx.expand_staging_reserved[spid] = min(
                                _exec_ctx.live_ships[spid],
                                _exec_ctx.expand_staging_reserved.get(spid, 0.0) + damt,
                            )
                            _exec_ctx.expand_staging_value[spid] = max(
                                _exec_ctx.expand_staging_value.get(spid, 0.0),
                                req_val,
                            )

            return _on_expand_executed

        tot_s = sum(lg.desired_ships for lg in legs)
        # Per-source ship reserves needed by OTHER multi-tick planned targets (exposed on Action.meta
        # before Round-0 consolidation so FeedFrontMind.augment_candidates never drains planned reserves).
        deferred_src_reserves: Dict[int, float] = {}
        for req_tpid, req_srcs in planned_reqs_by_target.items():
            if req_tpid == t_pid:
                continue
            for spid, damt in req_srcs.items():
                deferred_src_reserves[spid] = deferred_src_reserves.get(spid, 0.0) + damt

        # Standalone captures/owned-hub relays get baseline +14.0; combine_only relays contribute
        # pure incremental ship gain so stacking (e.g. P6 + P8) never double-counts the baseline!
        prio = net_gain_t if combine_only else (score_t + 14.0)
        tag_str = f"P{t_pid}({stage_lbl})"
        out_actions.append(
            Action.make_send(
                priority=prio,
                mind=mind_name,
                description=(
                    f"plan {tag_str} via P{hop_pid} ({tot_s:.0f}s, prod={t_prod:.0f}, "
                    f"min={wmin:+.1f}, dCoM={d_com_val:.1f}s)"
                ),
                target_id=hop_pid,
                legs=legs,
                plans=[plan_obj],
                tags=("expand", "minimax_expand"),
                meta={
                    "min_margin": wmin,
                    "bundled_targets": tag_str,
                    "branch_total_prod": t_prod,
                    "horizon_T": horizon_T,
                    "neutral_cost": float(spec["neutral_cost"]),
                    "t_cap": float(spec["t_cap"]),
                    "deferred_src_reserves": deferred_src_reserves,
                    "planned_reqs_by_target": planned_reqs_by_target,
                },
                on_executed=_make_on_executed(),
                ship_merge="sum",
                prio_merge="sum",
                combine_only=combine_only,
            )
        )
    return out_actions
