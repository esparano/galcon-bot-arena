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
        description=f"rush-punish P{en_pid}{via_txt} (send={total_send:.0f}s, win_margin={win_m:+.1f})",
        target_id=target_pid,
        legs=legs,
        tags=("attack", "rush_punish"),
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

    # Group immediate sends by first-hop destination: hop_idx -> {src_idx: ships, ...}
    bundled_legs: Dict[int, Dict[int, float]] = {}
    bundled_plans: Dict[int, List[Plan]] = {}
    bundled_meta: Dict[int, Tuple[float, float, str]] = {}  # hop_idx -> (max_adv, min_wmin, desc_parts)
    bundled_targets: Dict[int, set] = {}  # hop_idx -> set of planned target_idx in this branch
    # Deferred relay updates per branch (committed ONLY via Action.on_executed for the winning branch!)
    pending_relays_by_hop: Dict[int, Tuple[int, int, float, int, bool]] = {}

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
        for hop_idx, si, take in target_owned_legs:
            hop_map = bundled_legs.setdefault(hop_idx, {})
            hop_map[si] = hop_map.get(si, 0.0) + take
            bundled_targets.setdefault(hop_idx, set()).add(t_idx)

            if hop_idx == t_idx and root.owner[t_idx] == 0:
                existing_pids = {pl.target_id for pl in bundled_plans.get(hop_idx, []) if pl.kind == "expand_capture"}
                if t_pid not in existing_pids:
                    bundled_plans.setdefault(hop_idx, []).append(
                        Plan(
                            mind=mind_name,
                            kind="expand_capture",
                            target_id=t_pid,
                            data={"cap_dist": cap_dist_t, "stage_val": max(0.0, net_gain_t)},
                        )
                    )
            elif hop_idx != t_idx:
                hub_pid = tctx.planet_ids[hop_idx]
                existing_rel = {pl.target_id for pl in bundled_plans.get(hop_idx, []) if pl.kind == "expand_relay"}
                if t_pid not in existing_rel:
                    bundled_plans.setdefault(hop_idx, []).append(
                        Plan(
                            mind=mind_name,
                            kind="expand_relay",
                            target_id=t_pid,
                            data={"hop_id": hub_pid},
                        )
                    )
                    eta_hub_ticks = max(4, int(math.ceil((cap_dist_t / tctx.speed) / sim.tick_dt)) + 6)
                    prev_pend = pending_relays_by_hop.get(hop_idx)
                    if prev_pend is None or prev_pend[1] == t_pid:
                        pending_relays_by_hop[hop_idx] = (
                            hub_pid,
                            t_pid,
                            need,
                            sim.tick + min(16, eta_hub_ticks),
                            False,
                        )
            prev_adv, prev_wm, prev_lbl = bundled_meta.get(hop_idx, (0.0, 999.0, ""))
            tag_str = f"P{t_pid}({stage_lbl})"
            if tag_str not in prev_lbl:
                new_lbl = f"{prev_lbl}+{tag_str}" if prev_lbl else tag_str
            else:
                new_lbl = prev_lbl
            bundled_meta[hop_idx] = (
                max(prev_adv, adv, max(0.0, net_gain_t)),
                min(prev_wm, wmin),
                new_lbl,
            )

    last_plan_stats["elapsed_ms"] = (time.perf_counter() - t_start) * 1000.0
    last_plan_stats["tunnel_stats"] = tctx.tunnel_cache.frame_stats()

    if not bundled_legs:
        return []

    # Phase 4 (1-Send-Per-Tick Ordering — Smith's Rule):
    # Rank all bundled tunnel branches by TOTAL production of planned captures in that branch
    # descending, and emit ONLY the single highest-total-production tunnel branch on this tick!
    ranked_branches: List[Tuple[float, float, int]] = []
    for hop_idx, src_map in bundled_legs.items():
        if not any(amt >= 1.0 - 1e-6 for amt in src_map.values()):
            continue
        branch_prod = sum(tctx.prod[ti] for ti in bundled_targets.get(hop_idx, ()))
        best_score = bundled_meta.get(hop_idx, (0.0, 0.0, ""))[0]
        ranked_branches.append((branch_prod, best_score, hop_idx))

    if not ranked_branches:
        return []

    ranked_branches.sort(key=lambda x: (-x[0], -x[1]))
    top_prod = ranked_branches[0][0]
    d_com_val = _state_d_com(tctx, root, ctx.player)

    # Emit near-tied minimax-verified tunnel branches (within 15p of top_prod, up to top 4)
    # so CenterControl/ClusterControl/SnipeMind can steer ties without overriding a much higher-prod
    # tunnel chain on 26p maps (preserving Smith's Rule).
    out_actions: List[Action] = []
    emit_branches = [b for b in ranked_branches if b[0] >= top_prod - 15.0][:4]
    for branch_rank, (b_prod, _b_score, b_hop_idx) in enumerate(emit_branches):
        hop_pid = tctx.planet_ids[b_hop_idx]
        src_map = dict(bundled_legs[b_hop_idx])
        best_score, min_wm, desc_lbl = bundled_meta.get(b_hop_idx, (5.0, 0.0, f"P{hop_pid}"))
        win_plans = list(bundled_plans.get(b_hop_idx, []))
        win_relay: Optional[Tuple[int, int, float, int, bool]] = pending_relays_by_hop.get(b_hop_idx)
        win_prod = b_prod

        # Nash-PV same-tunnel ship bundling on the top branch (skip on conditional-mirror launches)
        if branch_rank == 0 and enable_planned_tunneling and last_nash_pv_my_idxs and not used_conditional_mirror:
            already_planned = {ti for ti, _s, _a, _w in plan_entries}
            nash_extras = [
                ni for ni in last_nash_pv_my_idxs if ni not in already_planned and root.owner[ni] == 0
            ]
            hub_close = all(
                tctx.geom.fleet_direct_dist_by_idx(si, b_hop_idx, max(10.0, amt)) / tctx.speed <= 2.5
                for si, amt in src_map.items()
            )
            if nash_extras and hub_close:
                t_nash = tctx.tunnel_cache.with_planets_idx(t_plan, nash_extras)
                al_nash = t_nash.alias_idx
                nash_owner_set = set(nash_extras)
                extra_relay_total = 0.0
                avail_local = dict(avail_owned)
                for nt_idx in nash_extras:
                    need_nt = root.ships[nt_idx] + 1.0
                    if need_nt <= 0.5:
                        continue
                    best_si = None
                    best_d = float("inf")
                    for si in src_map.keys():
                        av_si = avail_local.get(si, 0.0)
                        if av_si >= need_nt - 1e-4:
                            d_dir = tctx.geom.fleet_direct_dist_by_idx(si, nt_idx, need_nt)
                            d_tun = t_nash.dist_for_ships_with_relay_by_idx(si, nt_idx, need_nt, relay_dist)
                            first_hop = al_nash[si][nt_idx]
                            if (
                                first_hop == b_hop_idx
                                and d_tun < d_dir - 1e-3
                                and (final_state.owner[first_hop] == ctx.player or first_hop in nash_owner_set)
                                and d_tun < best_d
                            ):
                                best_d = d_tun
                                best_si = si
                    if best_si is None:
                        continue
                    avail_local[best_si] = max(0.0, avail_local[best_si] - need_nt)
                    src_map[best_si] = src_map.get(best_si, 0.0) + need_nt
                    extra_relay_total += need_nt
                    win_prod += tctx.prod[nt_idx]
                    nt_pid = tctx.planet_ids[nt_idx]
                    win_plans.append(
                        Plan(
                            mind=mind_name,
                            kind="expand_relay",
                            target_id=nt_pid,
                            data={"hop_id": hop_pid, "nash_bundled": True},
                        )
                    )
                    tag_str = f"P{nt_pid}(nash)"
                    if tag_str not in desc_lbl:
                        desc_lbl = f"{desc_lbl}+{tag_str}"
                if extra_relay_total > 0.0:
                    first_nt_pid = tctx.planet_ids[nash_extras[0]]
                    win_relay = (hop_pid, first_nt_pid, extra_relay_total, sim.tick + 12, True)

        legs = [
            SendLeg(src_id=tctx.planet_ids[si], desired_ships=amt, use_tunnel=False)
            for si, amt in src_map.items()
            if amt >= 1.0 - 1e-6
        ]
        if not legs:
            continue

        mark_cond_mirror = (
            used_conditional_mirror
            and sim.planets[hop_pid].owner == 0
            and any(pl.kind == "expand_capture" and pl.target_id == hop_pid for pl in win_plans)
        )

        # Protect ships reserved for the OTHER deferred Smith's-Rule branches if this branch wins
        deferred_reserves: Dict[int, float] = {}
        deferred_vals: Dict[int, float] = {}
        for _ob_prod, ob_score, ob_hop_idx in ranked_branches:
            if ob_hop_idx == b_hop_idx:
                continue
            ob_val = max(25.0, float(ob_score) + 14.0)
            for si, amt in bundled_legs.get(ob_hop_idx, {}).items():
                if amt >= 1.0 - 1e-6:
                    spid = tctx.planet_ids[si]
                    deferred_reserves[spid] = deferred_reserves.get(spid, 0.0) + float(amt)
                    deferred_vals[spid] = max(deferred_vals.get(spid, 0.0), ob_val)

        def _make_on_executed(
            _win_relay=win_relay,
            _mark_cond_mirror=mark_cond_mirror,
            _hop_pid=hop_pid,
            _deferred_reserves=deferred_reserves,
            _deferred_vals=deferred_vals,
        ):
            def _on_expand_executed(_exec_ctx: HiveContext) -> None:
                if _win_relay is not None:
                    hub_id, dst_id, rel_need, exp_tick, force_overwrite = _win_relay
                    prev_rel = active_relays.get(hub_id)
                    if force_overwrite or prev_rel is None or prev_rel[0] == dst_id:
                        active_relays[hub_id] = (dst_id, rel_need, exp_tick)
                if _mark_cond_mirror:
                    conditional_mirror_pids.add(_hop_pid)
                    last_plan_stats["conditional_mirror_target"] = _hop_pid
                for spid, damt in _deferred_reserves.items():
                    if spid in _exec_ctx.live_ships and damt > 1e-4:
                        _exec_ctx.expand_staging_reserved[spid] = min(
                            _exec_ctx.live_ships[spid],
                            _exec_ctx.expand_staging_reserved.get(spid, 0.0) + damt,
                        )
                        _exec_ctx.expand_staging_value[spid] = max(
                            _exec_ctx.expand_staging_value.get(spid, 0.0),
                            _deferred_vals.get(spid, 25.0),
                        )

            return _on_expand_executed

        hop_is_capture = any(pl.kind == "expand_capture" and pl.target_id == hop_pid for pl in win_plans)
        hop_neutral_cost = (
            float(sim.planets[hop_pid].ships)
            if (hop_is_capture and sim.planets[hop_pid].owner == 0)
            else 0.0
        )
        hop_cap_dist = float(
            next(
                (pl.data.get("cap_dist", 0.0) for pl in win_plans if pl.kind == "expand_capture" and pl.target_id == hop_pid),
                0.0,
            )
        )
        tot_s = sum(lg.desired_ships for lg in legs)
        prod_gap_pen = 0.08 * max(0.0, top_prod - b_prod)
        prio = best_score + 14.0 - prod_gap_pen
        out_actions.append(
            Action.make_send(
                priority=prio,
                mind=mind_name,
                description=(
                    f"plan {desc_lbl} via P{hop_pid} ({tot_s:.0f}s, prod={win_prod:.0f}, "
                    f"min={min_wm:+.1f}, dCoM={d_com_val:.1f}s)"
                ),
                target_id=hop_pid,
                legs=legs,
                plans=win_plans,
                tags=("expand", "minimax_expand"),
                meta={
                    "min_margin": min_wm,
                    "bundled_targets": desc_lbl,
                    "branch_total_prod": win_prod,
                    "horizon_T": horizon_T,
                    "neutral_cost": hop_neutral_cost,
                    "t_cap": hop_cap_dist / tctx.speed,
                },
                on_executed=_make_on_executed(),
            )
        )
    return out_actions
