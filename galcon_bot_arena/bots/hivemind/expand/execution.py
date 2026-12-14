"""Phase 0 Rush-Punish action builder and Phase 4 single-send tunnel-routed execution."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Set, Tuple

from galcon_bot_arena.sim import PRODUCTION_DIVISOR

from ..core import Action, HiveContext, Plan, SendLeg, exact_send_percent
from .combat import _check_condition1_safety, _check_condition3_rush_punish
from .search import _state_d_com
from .state import (
    SRC_FLEET_DIRECT,
    SRC_FLEET_REDIR,
    SRC_FUTURE_PROD,
    SRC_OWNED,
    SRC_SURPLUS,
    SRC_TAIL,
    _ExpandState,
    _TickExpandCtx,
    _append_future_prod_sources,
    _collect_expand_sources,
)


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
    if not legs:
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

    # Working mutable copy of root state (using final_state's planned tunnel graph) so each
    # planned target cleanly consumes ships, landing tails, live fleets, and future-prod budget.
    work_state = root.clone_shallow()
    if ctx.player == 1:
        work_state.t1 = t_plan
    else:
        work_state.t2 = t_plan

    # Working available ships at owned planets for Nash-PV relay pre-staging
    avail_owned: Dict[int, float] = {}
    for i in range(tctx.n):
        if root.owner[i] == ctx.player and root.cap_dist[i] <= 1e-6:
            av = max(0.0, root.ships[i] - tctx.reserved_by_idx[i])
            if av >= 1.0 - 1e-6:
                avail_owned[i] = av

    # Atomic per-target records: emitted individually with their first-hop target_id so
    # HiveMindBot's universal consolidate_actions() naturally combines same-tunnel captures+relays
    # (e.g. P6 + P8 via P6) and cross-mind companions (e.g. Expand P10 + FeedFront P10).
    atomic_specs: List[Dict[str, object]] = []
    # Track all planned source ship needs per target_pid so on_executed reserves deferred targets cleanly.
    all_planned_reqs: List[Tuple[int, Dict[int, float], float]] = []  # (t_pid, {src_pid: amt}, val)
    emitted_hops_srcs: Dict[int, Set[int]] = {}  # hop_idx -> {src_idx, ...}

    for t_idx, stage_lbl, adv, wmin in plan_entries:
        t_pid = tctx.planet_ids[t_idx]
        need = work_state.ships[t_idx] + 1.0
        if need <= 0.5:
            continue

        sources, total_avail = _collect_expand_sources(
            tctx, work_state, ctx.player, ctx.player, t_idx, need, fast_nom=False
        )
        if not sources:
            continue
        # Prefer already-flying relay surplus/tails on a hub slightly ahead of fresh ships from behind
        adjusted_sources: List[Tuple[float, float, int, int, float]] = []
        for sd, ad, sk, sid, av in sources:
            if sk in (SRC_TAIL, SRC_SURPLUS):
                adjusted_sources.append((sd - 0.5 * tctx.speed, ad, sk, sid, av))
            else:
                adjusted_sources.append((sd, ad, sk, sid, av))
        adjusted_sources, total_avail = _append_future_prod_sources(
            tctx, work_state, ctx.player, t_idx, need, adjusted_sources, total_avail
        )
        if total_avail < need - 1e-4:
            continue

        rem = need
        cap_dist_t = 0.0
        target_owned_legs: List[Tuple[int, int, float, float]] = []  # (hop_idx, src_idx, take, arr_d)
        target_inflight_used: List[Tuple[int, int, float]] = []      # (src_kind, src_idx, take)
        target_direct_fleets: List[int] = []                         # fleet indices already targeting t_idx
        target_redir_fleets: List[int] = []                          # fleet indices to redirect -> t_idx
        target_future_prod: List[Tuple[int, float]] = []             # (src_idx, future_ships)

        for _sort_d, d_t, sk, sid, av in adjusted_sources:
            if rem <= 1e-6:
                break
            if sk == SRC_FLEET_DIRECT:
                if (work_state.used_fleets >> sid) & 1:
                    continue
                pf = tctx.fleets[sid]
                rem = max(0.0, rem - pf.ships)
                if d_t > cap_dist_t:
                    cap_dist_t = d_t
                target_direct_fleets.append(sid)
                continue
            if sk == SRC_FLEET_REDIR:
                if (work_state.used_fleets >> sid) & 1:
                    continue
                pf = tctx.fleets[sid]
                rem = max(0.0, rem - pf.ships)
                if d_t > cap_dist_t:
                    cap_dist_t = d_t
                target_redir_fleets.append(sid)
                continue
            if sk == SRC_FUTURE_PROD:
                take = min(rem, av)
                if take < 1.0 - 1e-6:
                    continue
                rem -= take
                if d_t > cap_dist_t:
                    cap_dist_t = d_t
                target_future_prod.append((sid, take))
                continue

            take = min(rem, av)
            if take < 1.0 - 1e-6:
                continue
            rem -= take
            if d_t > cap_dist_t:
                cap_dist_t = d_t

            if sk in (SRC_TAIL, SRC_SURPLUS):
                target_inflight_used.append((sk, sid, take))
                continue

            if enable_planned_tunneling:
                d_dir = tctx.geom.fleet_direct_dist_by_idx(sid, t_idx, take)
                d_tun = t_plan.dist_for_ships_with_relay_by_idx(sid, t_idx, take, relay_dist)
                first_hop = al_plan[sid][t_idx]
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

            target_owned_legs.append((hop_idx, sid, take, d_t))

        if rem > 0.5:
            continue

        # Commit working-state deductions for this planned target
        for fi in target_direct_fleets:
            work_state.used_fleets |= 1 << fi
        for fi in target_redir_fleets:
            work_state.used_fleets |= 1 << fi
            pf = tctx.fleets[fi]
            if pf.orig_tp_owner == ctx.player and work_state.owner[pf.orig_tp_idx] == ctx.player:
                work_state.inflight_ships[pf.orig_tp_idx] = max(
                    0.0, work_state.inflight_ships[pf.orig_tp_idx] - pf.ships
                )
        for sid, fp_take in target_future_prod:
            if work_state.prod_debt is None:
                work_state.prod_debt = {}
            work_state.prod_debt[sid] = work_state.prod_debt.get(sid, 0.0) + fp_take
        for sk, sid, take in target_inflight_used:
            if sk == SRC_TAIL:
                work_state.inflight_ships[sid] = max(0.0, work_state.inflight_ships[sid] - take)
            else:
                work_state.ships[sid] = max(1.0, work_state.ships[sid] - take)
        for _hop_idx, sid, take, _dt in target_owned_legs:
            work_state.ships[sid] = max(0.0, work_state.ships[sid] - take)
            if sid in avail_owned:
                avail_owned[sid] = max(0.0, avail_owned[sid] - take)

        if not target_owned_legs and not target_redir_fleets:
            continue

        # If a hub H is still waiting for its own landing tail (`si` in `target_inflight_used`),
        # hold H's owned ships for 1 tick instead of pre-splatting `t_idx` early!
        inflight_src_set = {si for _sk, si, _tk in target_inflight_used}
        if inflight_src_set and target_owned_legs:
            target_owned_legs = [
                (h, si, tk, dt) for (h, si, tk, dt) in target_owned_legs if not (h == t_idx and si in inflight_src_set)
            ]

        # If some ships are tunneling into an already-owned hub H while H itself also contributes
        # ships to `t_idx`, only feed the shortfall into H this tick and let H hold its ships!
        distinct_hops = {h for h, _si, _tk, _dt in target_owned_legs}
        if t_idx in distinct_hops and len(distinct_hops) > 1:
            feed_only = [(h, si, tk, dt) for h, si, tk, dt in target_owned_legs if h != t_idx]
            if feed_only:
                target_owned_legs = feed_only

        if not target_owned_legs and not target_redir_fleets:
            continue

        t_cap_sec = cap_dist_t / tctx.speed
        net_gain_t = (tctx.prod[t_idx] * prod_rate) * max(0.0, horizon_T - t_cap_sec) - root.ships[t_idx]
        score_t = max(adv, max(0.0, net_gain_t))

        # Emit unified fleet-redirect capture spec if any redirectable fleets were selected
        if target_redir_fleets:
            redir_fids = [tctx.fleets[fi].fleet_obj.id for fi in target_redir_fleets]
            redir_sh = sum(tctx.fleets[fi].ships for fi in target_redir_fleets)
            plan_r = Plan(
                mind=mind_name,
                kind="expand_capture",
                target_id=t_pid,
                data={"cap_dist": cap_dist_t, "stage_val": max(0.0, net_gain_t)},
            )
            atomic_specs.append(
                {
                    "action_type": "redirect",
                    "hop_idx": t_idx,
                    "hop_pid": t_pid,
                    "t_idx": t_idx,
                    "t_pid": t_pid,
                    "stage_lbl": stage_lbl,
                    "fleet_ids": redir_fids,
                    "fleet_ships": redir_sh,
                    "src_map": {},
                    "src_dist": {},
                    "plan": plan_r,
                    "relay_info": None,
                    "is_capture": True,
                    "combine_only": False,
                    "score": score_t,
                    "net_gain": max(0.0, net_gain_t),
                    "wmin": wmin,
                    "prod": float(tctx.prod[t_idx]),
                    "neutral_cost": float(sim.planets[t_pid].ships) if sim.planets[t_pid].owner == 0 else 0.0,
                    "t_cap": t_cap_sec,
                }
            )

        # Group THIS single target's owned-planet legs by first-hop destination (usually 1 hop).
        per_hop_srcs: Dict[int, Dict[int, float]] = {}
        per_hop_dists: Dict[int, Dict[int, float]] = {}
        for hop_idx, si, take, arr_d in target_owned_legs:
            hmap = per_hop_srcs.setdefault(hop_idx, {})
            hmap[si] = hmap.get(si, 0.0) + take
            dmap = per_hop_dists.setdefault(hop_idx, {})
            dmap[si] = max(dmap.get(si, 0.0), arr_d)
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
                    "action_type": "send",
                    "hop_idx": hop_idx,
                    "hop_pid": hop_pid,
                    "t_idx": t_idx,
                    "t_pid": t_pid,
                    "stage_lbl": stage_lbl,
                    "src_map": src_map,
                    "src_dist": per_hop_dists.get(hop_idx, {}),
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
        act_type = str(spec.get("action_type", "send"))
        hop_pid = int(spec["hop_pid"])
        t_pid = int(spec["t_pid"])
        stage_lbl = str(spec["stage_lbl"])
        src_map: Dict[int, float] = spec["src_map"]  # type: ignore[assignment]
        src_dist: Dict[int, float] = spec.get("src_dist", {})  # type: ignore[assignment]
        plan_obj: Plan = spec["plan"]  # type: ignore[assignment]
        relay_info: Optional[Tuple[int, int, float, int, bool]] = spec["relay_info"]  # type: ignore[assignment]
        is_capture = bool(spec["is_capture"])
        combine_only = bool(spec["combine_only"])
        score_t = float(spec["score"])
        net_gain_t = float(spec["net_gain"])
        wmin = float(spec["wmin"])
        t_prod = float(spec["prod"])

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

        deferred_src_reserves: Dict[int, float] = {}
        for req_tpid, req_srcs in planned_reqs_by_target.items():
            if req_tpid == t_pid:
                continue
            for spid, damt in req_srcs.items():
                deferred_src_reserves[spid] = deferred_src_reserves.get(spid, 0.0) + damt

        prio = net_gain_t if combine_only else (score_t + 14.0)
        tag_str = f"P{t_pid}({stage_lbl})"

        if act_type == "redirect":
            fids: List[int] = list(spec.get("fleet_ids", ()))  # type: ignore[arg-type]
            fl_sh = float(spec.get("fleet_ships", 0.0))
            if not fids:
                continue
            fl_lbl = ",".join(f"fl#{fid}" for fid in fids)
            out_actions.append(
                Action.make_redirect(
                    priority=prio,
                    mind=mind_name,
                    description=(
                        f"plan {tag_str} redir {fl_lbl} ({fl_sh:.0f}s) -> P{t_pid} "
                        f"(eta={float(spec['t_cap']):.1f}s, min={wmin:+.1f})"
                    ),
                    target_id=t_pid,
                    fleet_ids=fids,
                    plans=[plan_obj],
                    tags=("expand", "minimax_expand", "redirect_expand"),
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
                )
            )
            continue

        # Sort multi-planet capture legs FARTHEST-ETA-FIRST (tie-break by largest contribution)
        # so under 1-move-per-tick the farthest planet launches first and closer planets finish
        # cleanly on the next tick for synchronized impact!
        sorted_srcs = sorted(
            ((si, amt) for si, amt in src_map.items() if amt >= 1.0 - 1e-6),
            key=lambda kv: (-src_dist.get(kv[0], 0.0), -kv[1]),
        )
        legs = [
            SendLeg(src_id=tctx.planet_ids[si], desired_ships=amt, use_tunnel=False)
            for si, amt in sorted_srcs
        ]
        if not legs:
            continue

        tot_s = sum(lg.desired_ships for lg in legs)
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


def suggest_capture_accelerations(
    ctx: HiveContext,
    tctx: _TickExpandCtx,
    root: _ExpandState,
    *,
    mind_name: str,
    margin: float,
    existing_actions: List[Action],
    redir_fork_scale: float = 1.0,
    tunnel_bound_cushion: float = 4.0,
    commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None,
) -> List[Action]:
    """Propose accelerating slow in-flight neutral captures when a closer planet gains >= 1 ship.

    When neutral ``T`` already has slow friendly ships en route (capturing at ``t_slow``), a
    newly available nearby planet (e.g. a freshly captured neighbor) can jump in with safe spare
    ships to flip ``T`` at ``t_fast < t_slow - 0.5s``. The trailing slow fleet simply lands later
    as reinforcement on our owned planet ``T``, so the net gain is ``prod(T)/50 * (t_slow - t_fast)``
    subject to the exact same Full-Attack safety check!
    """
    if not tctx.my_inflight_neutral_caps:
        return []
    sim = ctx.sim
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    t_own = root.t1 if ctx.player == 1 else root.t2
    al_own = t_own.alias_idx
    existing_tids = {a.target_id for a in existing_actions if a.target_id is not None}

    # Available currently owned unreserved planets
    owned_avail: List[Tuple[int, float]] = []
    for i in range(tctx.n):
        if root.owner[i] == ctx.player and root.cap_dist[i] <= 1e-6:
            av = max(0.0, root.ships[i] - tctx.reserved_by_idx[i])
            if av >= 1.0 - 1e-6:
                owned_avail.append((i, av))
    if not owned_avail:
        return []

    out: List[Action] = []
    for ti, slow_cap_dist, total_inc, my_arrs in tctx.my_inflight_neutral_caps:
        t_pid = tctx.planet_ids[ti]
        tp = sim.planets.get(t_pid)
        if tp is None or tp.owner != 0 or t_pid in ctx.planned_captures or t_pid in existing_tids:
            continue
        t_slow = slow_cap_dist / speed
        if t_slow < 0.75:
            continue
        pr_t = tctx.prod[ti]
        if pr_t <= 1e-6:
            continue

        # Sort available owned sources strictly faster than t_slow - 0.5s
        fast_srcs: List[Tuple[float, int, float]] = []
        for si, av in owned_avail:
            d_s = t_own.dist_for_ships_with_relay_by_idx(si, ti, min(float(tp.ships) + 1.0, av), relay_dist)
            if d_s / speed < t_slow - 0.5:
                fast_srcs.append((d_s, si, av))
        if not fast_srcs:
            continue
        fast_srcs.sort(key=lambda x: x[0])

        # Try fastest prefix of owned sources that covers remaining cost after earlier arrivals
        cum_av = 0.0
        chosen_legs: Optional[List[Tuple[int, float, float]]] = None  # (si, desired, d_s)
        chosen_t_fast = 0.0
        chosen_inc_before = 0.0
        for k, (d_k, _si_k, av_k) in enumerate(fast_srcs):
            cum_av += av_k
            t_fast = d_k / speed
            dt_saved = t_slow - t_fast
            if dt_saved < 0.5:
                break
            prod_gain = (pr_t * prod_rate) * dt_saved
            if prod_gain < 1.0:
                continue
            inc_before = sum(sh for eta, sh in my_arrs if eta <= t_fast + 1e-6)
            need_fast = max(1.0, float(tp.ships) + 1.0 - inc_before)
            if cum_av >= need_fast - 1e-4:
                rem = need_fast
                legs_try: List[Tuple[int, float, float]] = []
                for d_j, si_j, av_j in fast_srcs[: k + 1]:
                    if rem <= 1e-6:
                        break
                    take = min(rem, av_j)
                    if take >= 1.0 - 1e-6:
                        legs_try.append((si_j, take, d_j))
                        rem -= take
                if rem <= 1e-2 and legs_try:
                    chosen_legs = legs_try
                    chosen_t_fast = t_fast
                    chosen_inc_before = inc_before
                    break

        if not chosen_legs:
            continue

        prod_gain = (pr_t * prod_rate) * (t_slow - chosen_t_fast)
        # Build accelerated state and verify Full-Attack safety!
        acc_st = root.clone_shallow()
        tot_sent_q = 0.0
        for si, want, _ds in chosen_legs:
            _pct, sent_q = exact_send_percent(acc_st.ships[si], want, tctx.reserved_by_idx[si])
            if sent_q < 1.0 - 1e-6:
                tot_sent_q = 0.0
                break
            acc_st.ships[si] = max(0.0, acc_st.ships[si] - sent_q)
            tot_sent_q += sent_q
        if tot_sent_q < 1.0 - 1e-6:
            continue
        acc_st.cap_dist[ti] = chosen_t_fast * speed
        acc_st.ships[ti] = max(1.0, tot_sent_q + chosen_inc_before - float(tp.ships))
        trailing_reinf = max(0.0, total_inc - chosen_inc_before)
        if trailing_reinf >= 1.0 - 1e-6:
            acc_st.inflight_ships[ti] = acc_st.inflight_ships[ti] + trailing_reinf
            acc_st.inflight_dist[ti] = max(acc_st.inflight_dist[ti], slow_cap_dist)

        safe, wmin, _ = _check_condition1_safety(
            tctx,
            acc_st,
            ctx.player,
            margin,
            gained_idx=ti,
            gained_cost=0.0,
            root_player=ctx.player,
            redir_fork_scale=redir_fork_scale,
            tunnel_bound_cushion=tunnel_bound_cushion,
        )
        if not safe:
            continue
        if commit_world is not None:
            tc_c, rt_c, m_c = commit_world
            acc_c = rt_c.clone_shallow()
            ok_c = True
            tot_c = 0.0
            for si, want, _ds in chosen_legs:
                _pct, sq = exact_send_percent(acc_c.ships[si], want, tc_c.reserved_by_idx[si])
                if sq < 1.0 - 1e-6:
                    ok_c = False
                    break
                acc_c.ships[si] = max(0.0, acc_c.ships[si] - sq)
                tot_c += sq
            if not ok_c:
                continue
            acc_c.cap_dist[ti] = chosen_t_fast * speed
            acc_c.ships[ti] = max(1.0, tot_c + chosen_inc_before - float(tp.ships))
            if trailing_reinf >= 1.0 - 1e-6:
                acc_c.inflight_ships[ti] = acc_c.inflight_ships[ti] + trailing_reinf
                acc_c.inflight_dist[ti] = max(acc_c.inflight_dist[ti], slow_cap_dist)
            safe_c, wmin_c, _ = _check_condition1_safety(
                tc_c,
                acc_c,
                ctx.player,
                m_c,
                gained_idx=ti,
                gained_cost=0.0,
                root_player=ctx.player,
                redir_fork_scale=redir_fork_scale,
                tunnel_bound_cushion=tunnel_bound_cushion,
            )
            if not safe_c:
                continue
            wmin = min(wmin, wmin_c)

        # Group by first-hop (usually direct to t_pid) and sort farthest-first
        per_hop: Dict[int, List[Tuple[int, float, float]]] = {}
        for si, want, d_s in chosen_legs:
            d_dir = tctx.geom.fleet_direct_dist_by_idx(si, ti, want)
            d_tun = t_own.dist_for_ships_with_relay_by_idx(si, ti, want, relay_dist)
            first_hop = al_own[si][ti]
            hop_idx = first_hop if (d_tun < d_dir - 1e-3 and root.owner[first_hop] == ctx.player) else ti
            per_hop.setdefault(hop_idx, []).append((si, want, d_s))

        for hop_idx, h_legs in per_hop.items():
            hop_pid = tctx.planet_ids[hop_idx]
            h_legs.sort(key=lambda x: (-x[2], -x[1]))
            send_legs = [
                SendLeg(src_id=tctx.planet_ids[si], desired_ships=want, use_tunnel=False)
                for si, want, _ds in h_legs
            ]
            tot_s = sum(lg.desired_ships for lg in send_legs)
            out.append(
                Action.make_send(
                    priority=prod_gain + 14.0,
                    mind=mind_name,
                    description=(
                        f"accel P{t_pid} via P{hop_pid} ({tot_s:.0f}s, "
                        f"{t_slow:.1f}s->{chosen_t_fast:.1f}s, +{prod_gain:.1f}s, min={wmin:+.1f})"
                    ),
                    target_id=hop_pid,
                    legs=send_legs,
                    plans=[
                        Plan(
                            mind=mind_name,
                            kind="expand_capture",
                            target_id=t_pid,
                            data={"cap_dist": chosen_t_fast * speed, "stage_val": prod_gain},
                        )
                    ],
                    tags=("expand", "minimax_expand", "expand_accelerate"),
                    meta={
                        "min_margin": wmin,
                        "neutral_cost": float(tp.ships),
                        "t_cap": chosen_t_fast,
                        "accel_prod_gain": prod_gain,
                    },
                    ship_merge="sum",
                    prio_merge="sum",
                )
            )
    return out
