"""HiveMind v2 Minds: Proposers, Hybrid Minds, and Grader-Only Minds.

Architecture:
- **Hybrid Minds** (both suggest Actions and grade others'):
  - ``DefendMind``: reserves threatened garrisons, proposes timed defenses & emergency
    defense redirects, and penalizes actions that expose threatened planets.
  - ``ExpandMind``: proposes Full-Attack-Safe neutral expansions & opportunistic snipes,
    and penalizes conflicting neutral actions.
  - ``AttackMind``: proposes coordinated captures & front pressure, and rewards moves
    that finish off contested enemy planets.
  - ``ExploitEmptyMind``: proposes fast strikes/redirects onto emptied enemy planets
    (countering floating deathballs) and rewards attacks on empty enemy planets.
  - ``FeedFrontMind``: computes owned front weights/forward tunnels, proposes rear
    feeds & forward redirects, and rewards moves advancing ships toward key fronts.
- **Proposer-Only Minds**:
  - ``RedirectMind``: contested-neutral abandonment (RedirectTrick), anti-overkill /
    hopeless-attack retargeting, and zero-planet survival floating.
  - ``PassMind``: zero-priority baseline anchor.
- **Grader-Only Minds** (never propose actions; purely contribute ``Opinion`` deltas):
  - ``CenterControlMind``: grades based on map-center control.
  - ``ClusterControlMind``: grades based on local production cluster density & synergy.
  - ``OvercaptureMind``: penalizes overkill sends/redirects to already-won targets.
  - ``DefendRushMind``: detects enemy rushes / floating deathballs, suppressing risky
    neutral over-expansion while rewarding counter-play and defense.
  - ``PressureMind``: rewards offensive moves that put the enemy on the back foot.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from galcon_bot_arena.sim import Fleet, PRODUCTION_DIVISOR, Planet

from .core import Action, HiveContext, Mind, Opinion, Plan, SendLeg, exact_send_percent
from .future import simulate_full_attack
from .tunnels import fleet_direct_distance

__all__ = [
    "exact_send_percent",
    "HiveContext",
    "DefendMind",
    "ExpandMind",
    "AttackMind",
    "ExploitEmptyMind",
    "FeedFrontMind",
    "FloatMind",
    "RedirectMind",
    "PassMind",
    "CenterControlMind",
    "ClusterControlMind",
    "OvercaptureMind",
    "DefendRushMind",
    "PressureMind",
]


def _effective_target_state(ctx: HiveContext, pid: int) -> Tuple[int, float]:
    """Return ``(projected_owner, projected_ships)`` including already-queued orders this tick."""
    tl = ctx.timelines[pid]
    extra = ctx.extra_inc_my.get(pid, 0.0)
    if tl.final_owner == ctx.player:
        s = tl.final_ships + extra
        if s >= 0.0:
            return ctx.player, s
        return ctx.opp, -s
    if tl.final_owner == ctx.opp:
        s = tl.final_ships - extra
        if s >= 0.0:
            return ctx.opp, s
        return ctx.player, -s
    s = tl.final_ships - extra
    if s >= 0.0:
        return 0, s
    return ctx.player, -s


def _score_offensive_target(ctx: HiveContext, fleet: Fleet, p: Planet) -> float:
    speed = max(1e-6, float(ctx.sim.fleet_speed))
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    d = fleet_direct_distance(fleet, p)
    tl = ctx.timelines[p.id]
    eta = d / speed
    proj_owner, proj_ships = _effective_target_state(ctx, p.id)
    if proj_owner == ctx.player and proj_ships > 5.0:
        return -1e9
    if proj_owner == ctx.opp:
        def_ships = proj_ships + p.production * prod_rate * eta
    else:
        def_ships = -proj_ships
    score = p.production * 0.28 - 1.9 * max(0.0, def_ships) - 0.11 * d
    if fleet.ships > def_ships + 1.0:
        score += 20.0 + p.production * 0.18
    return score


def _best_offensive_target_scored(
    ctx: HiveContext,
    fleet: Fleet,
    *,
    exclude_id: int,
    max_dist: float = 300.0,
) -> Tuple[Optional[int], float]:
    best_id: Optional[int] = None
    best_score = -1e18
    for p in ctx.sim.planets.values():
        if p.id == exclude_id or p.owner != ctx.opp:
            continue
        d = fleet_direct_distance(fleet, p)
        if d > max_dist:
            continue
        score = _score_offensive_target(ctx, fleet, p)
        if score > best_score:
            best_score = score
            best_id = p.id
    return best_id, best_score


# ---------------------------------------------------------------------------
# Hybrid Minds (Propose + Grade)
# ---------------------------------------------------------------------------


class DefendMind(Mind):
    """Reserves threatened garrisons, proposes timed defenses & defense redirects, and grades exposure."""

    name = "Defend"

    def __init__(self) -> None:
        self._threatened: List[Tuple[float, Planet, float]] = []
        self._jit_reserved_targets: set[int] = set()

    def prepare(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        self._threatened = []
        self._jit_reserved_targets = set()
        ctx.threatened_ids.clear()
        ctx.defended_need_remaining.clear()

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        for p in my_planets:
            tl = ctx.timelines[p.id]
            if tl.inc_enemy <= 0.0:
                continue
            if tl.max_deficit > 0.0:
                ctx.reservations.reserve(p.id, ctx.live_ships[p.id], max_ships=ctx.live_ships[p.id])
                ctx.threatened_ids.add(p.id)
                self._threatened.append((tl.first_loss_eta, p, tl.max_deficit))
            else:
                keep = max(0.0, ctx.live_ships[p.id] - max(0.0, tl.min_friendly_ships - 2.0))
                # Anti-feint taper: when redirects are ON and an enemy fleet is still far away (> 1.8s),
                # don't let a cross-map feint freeze 80% of our empire while enemy takes the map!
                if sim.allow_redirect and tl.first_enemy_eta > 1.8 and keep > 0.0:
                    urgency = max(0.30, min(1.0, (3.6 - tl.first_enemy_eta) / 1.8))
                    keep *= urgency
                if keep > 0.0:
                    ctx.reservations.reserve(p.id, keep, max_ships=ctx.live_ships[p.id])
                    if tl.min_friendly_ships < 10.0 and tl.first_enemy_eta <= 2.2:
                        ctx.threatened_ids.add(p.id)

        self._threatened.sort(key=lambda item: (item[0], -item[1].production))

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        actions: List[Action] = []

        # Recompute remaining unsaveable defense needs fresh on each deliberation round.
        ctx.defended_need_remaining.clear()

        # Pre-gather candidate defending fleets when redirects are enabled so DefendMind
        # evaluates JOINT planet + fleet defense (never abandoning a planet that planets +
        # nearby in-flight fleets can save together!).
        avail_def_fleets: List[Fleet] = (
            [
                fl
                for fl in sim.fleets.values()
                if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
            ]
            if sim.allow_redirect
            else []
        )
        used_def_fids: set[int] = set()

        for loss_eta, target, deficit in self._threatened:
            if target.id in self._jit_reserved_targets:
                continue
            tl = ctx.timelines[target.id]
            need = deficit + 1.5 - ctx.extra_inc_my.get(target.id, 0.0)
            if need <= 0.5:
                continue

            helpers: List[Tuple[float, bool, Planet, float]] = []
            for s in my_planets:
                if s.id == target.id:
                    continue
                avail = ctx.available_ships(s.id)
                if avail < 1.0:
                    continue
                d_tun = ctx.tunnels.dist(s.id, target.id)
                d_raw = ctx.tunnels.raw_dist(s.id, target.id)
                use_tun = d_tun <= d_raw + 1e-3 and (d_tun / speed) <= loss_eta - 0.08
                best_eta = (d_tun / speed) if use_tun else (d_raw / speed)
                if best_eta <= loss_eta - 0.08:
                    helpers.append((best_eta, use_tun, s, avail))
            helpers.sort(key=lambda h: h[0])

            fleet_helpers: List[Tuple[int, float, Fleet]] = []
            if sim.allow_redirect:
                max_lead = 1.65 if (target.id in ctx.front_ids or target.production >= 60.0) else 1.25
                for fl in avail_def_fleets:
                    if fl.id in used_def_fids or fl.target == target.id:
                        continue
                    cur_tl = ctx.timelines.get(fl.target)
                    if cur_tl is not None and cur_tl.start_owner == ctx.player and cur_tl.inc_enemy > 0.0:
                        continue
                    cur_tp = sim.planets.get(fl.target)
                    is_winning_cap = (
                        cur_tp is not None
                        and cur_tl is not None
                        and cur_tl.final_owner == ctx.player
                        and (cur_tp.owner == ctx.opp or (cur_tp.owner == 0 and cur_tl.inc_enemy == 0.0))
                    )
                    if (
                        is_winning_cap
                        and cur_tp is not None
                        and cur_tp.owner == ctx.opp
                        and cur_tp.production > target.production + 15.0
                    ):
                        continue
                    eta = fleet_direct_distance(fl, target) / speed
                    if eta <= loss_eta - 0.10 and (loss_eta - eta) <= max_lead:
                        # Prefer pulling non-capturing fleets (tier 0) before winning captures (tier 1)!
                        tier = 1 if is_winning_cap else 0
                        fleet_helpers.append((tier, eta, fl))
                fleet_helpers.sort(key=lambda item: (item[0], item[1]))

            total_planet_reach = sum(h[3] for h in helpers)
            total_fleet_reach = sum(fl.ships for _tier, _eta, fl in fleet_helpers)

            if total_planet_reach + total_fleet_reach >= need:
                # Planet IS saveable (via planets, fleets, or BOTH jointly)!
                legs: List[SendLeg] = []
                jit_reserves: List[Tuple[int, float]] = []
                chosen_fids: List[int] = []
                fleet_ships_used = 0.0
                rem = need

                # Pull in-flight fleets ONLY when planet helpers alone aren't enough!
                use_fleets_first = total_planet_reach < need
                if use_fleets_first and fleet_helpers:
                    for _tier, _f_eta, fl in fleet_helpers:
                        if rem <= 0.5:
                            break
                        chosen_fids.append(fl.id)
                        used_def_fids.add(fl.id)
                        fleet_ships_used += fl.ships
                        rem -= fl.ships

                for best_eta, use_tun, s, avail in helpers:
                    if rem <= 0.5:
                        break
                    want = min(rem, avail)
                    if want < 1.0:
                        continue
                    if sim.allow_redirect and (loss_eta - best_eta) > 0.65:
                        jit_reserves.append((s.id, want))
                        rem -= want
                    else:
                        legs.append(SendLeg(src_id=s.id, desired_ships=want, use_tunnel=use_tun))
                        rem -= want

                # If still short after planet helpers (e.g. due to rounding), top up with remaining fleets
                if rem > 0.5 and fleet_helpers:
                    for _tier, _f_eta, fl in fleet_helpers:
                        if rem <= 0.5:
                            break
                        if fl.id in used_def_fids:
                            continue
                        chosen_fids.append(fl.id)
                        used_def_fids.add(fl.id)
                        fleet_ships_used += fl.ships
                        rem -= fl.ships

                if jit_reserves:
                    for sid, amt in jit_reserves:
                        ctx.reservations.reserve(sid, amt, max_ships=ctx.live_ships[sid])
                    self._jit_reserved_targets.add(target.id)

                if chosen_fids:
                    prio = 58.0 + target.production * 0.65 + min(25.0, fleet_ships_used * 0.4)
                    actions.append(
                        Action.make_redirect(
                            priority=prio,
                            mind=self.name,
                            description=f"redir-defend P{target.id} ({fleet_ships_used:.0f}s, joint={bool(legs)})",
                            target_id=target.id,
                            fleet_ids=chosen_fids,
                            tags=("defend", "redirect_defend"),
                            meta={"need": need},
                        )
                    )

                if legs:
                    prio = 55.0 + target.production * 0.65 + min(30.0, need * 0.5)
                    actions.append(
                        Action.make_send(
                            priority=prio,
                            mind=self.name,
                            description=f"defend P{target.id} (need={need:.1f}, eta={loss_eta:.1f}s)",
                            target_id=target.id,
                            legs=legs,
                            tags=("defend",),
                            meta={"need": need, "loss_eta": loss_eta},
                        )
                    )
                if rem > 0.5:
                    ctx.defended_need_remaining[target.id] = rem
            else:
                # Truly unsaveable even jointly -> NEVER throw lone fleets into a doomed planet!
                # Check if an immediate high-prod recapture is viable right after enemy lands.
                ctx.defended_need_remaining[target.id] = need
                if target.production >= 40.0 and loss_eta < 6.0 and ctx.extra_inc_my.get(target.id, 0.0) < 1.0:
                    recap_helpers: List[Tuple[float, Planet, float]] = []
                    for s in my_planets:
                        if s.id == target.id:
                            continue
                        avail = ctx.available_ships(s.id)
                        if avail < 2.0:
                            continue
                        eta = ctx.tunnels.raw_dist(s.id, target.id) / speed
                        if loss_eta < eta <= loss_eta + 3.0:
                            recap_helpers.append((eta, s, avail))
                    recap_helpers.sort(key=lambda h: h[0])
                    if recap_helpers:
                        worst_eta = recap_helpers[-1][0]
                        enemy_after = (
                            tl.final_ships
                            + target.production * prod_rate * max(0.0, worst_eta - loss_eta)
                            + 2.0
                        )
                        if sum(h[2] for h in recap_helpers) >= enemy_after:
                            legs = []
                            rem = enemy_after
                            for _eta, s, avail in recap_helpers:
                                if rem <= 0.5:
                                    break
                                want = min(rem, avail)
                                if want >= 1.0:
                                    legs.append(SendLeg(src_id=s.id, desired_ships=want, use_tunnel=False))
                                    rem -= want
                            if legs:
                                prio = 26.0 + target.production * 0.35
                                actions.append(
                                    Action.make_send(
                                        priority=prio,
                                        mind=self.name,
                                        description=f"recapture P{target.id} (need={enemy_after:.1f})",
                                        target_id=target.id,
                                        legs=legs,
                                        tags=("defend", "recapture"),
                                        meta={"need": enemy_after},
                                    )
                                )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass":
            return None
        if action.target_id in ctx.threatened_ids and not action.has_tag("defend"):
            return Opinion(delta=10.0, mind=self.name, reason="reinforces threatened planet")
        if action.action_type == "send" and not action.has_tag("defend"):
            penalty = 0.0
            for leg in action.send_legs:
                if leg.src_id in ctx.threatened_ids:
                    penalty -= min(18.0, 4.0 + leg.desired_ships * 0.35)
                elif leg.src_id in ctx.front_ids and ctx.sim.allow_redirect and ctx.rush_threat_level > 0.45:
                    rem_after = ctx.live_ships.get(leg.src_id, 0.0) - leg.desired_ships
                    if rem_after < 5.0:
                        penalty -= 3.5 * ctx.rush_threat_level
            if penalty < -0.5:
                return Opinion(delta=penalty, mind=self.name, reason="drains threatened garrison")
        return None


class ExpandMind(Mind):
    """Full-Attack-Safe neutral expansion + opportunistic neutral sniping."""

    name = "Expand"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        neutrals = [p for p in sim.planets.values() if p.owner == 0]
        if not my_planets or not neutrals:
            return []

        actions: List[Action] = []

        # 1. Opportunistic snipes on enemy-targeted neutrals (land right after enemy pays neutral cost!).
        for n in neutrals:
            if n.id in ctx.planned_captures:
                continue
            tl = ctx.timelines[n.id]
            if tl.inc_enemy <= 0.0 or tl.final_owner != ctx.opp:
                continue
            if tl.inc_friendly + ctx.extra_inc_my.get(n.id, 0.0) > 0.0:
                continue
            if n.ships < 4.0:
                continue
            best_snipe: Optional[Tuple[float, Planet, float]] = None
            for s in my_planets:
                avail = ctx.available_ships(s.id)
                if avail < 2.0:
                    continue
                eta = ctx.tunnels.raw_dist(s.id, n.id) / speed
                if tl.first_enemy_eta + 0.12 <= eta <= tl.first_enemy_eta + 2.8:
                    dt_after = eta - tl.first_enemy_eta
                    need = tl.final_ships + n.production * prod_rate * dt_after + 2.0
                    if avail >= need and need < n.ships * 1.15:
                        if best_snipe is None or need < best_snipe[0]:
                            best_snipe = (need, s, eta)
            if best_snipe is not None:
                need, src, _eta = best_snipe
                prio = 26.0 + n.production * 0.28 + n.ships * 0.45 - need * 0.35
                actions.append(
                    Action.make_send(
                        priority=max(10.0, prio),
                        mind=self.name,
                        description=f"snipe P{n.id} (cost={need:.1f}, saved={n.ships:.0f})",
                        target_id=n.id,
                        legs=[SendLeg(src_id=src.id, desired_ships=need, use_tunnel=False)],
                        plans=[Plan(mind=self.name, kind="expand_capture", target_id=n.id, data={"cap_dist": ctx.tunnels.raw_dist(src.id, n.id)})],
                        tags=("snipe", "expand"),
                        meta={"neutral_cost": n.ships, "need": need},
                    )
                )

        # 2. Pre-rank remaining uncaptured neutrals by fast ROI heuristic.
        ranked_neutrals: List[Tuple[float, float, float, Planet]] = []
        for n in neutrals:
            if n.id in ctx.planned_captures:
                continue
            tl = ctx.timelines[n.id]
            already_inc = tl.inc_friendly + ctx.extra_inc_my.get(n.id, 0.0)
            if tl.final_owner == ctx.player or already_inc >= n.ships + 0.5:
                continue
            d_my = min(ctx.tunnels.dist(p.id, n.id) for p in my_planets)
            d_en = min((ctx.tunnels.dist(p.id, n.id) for p in en_planets), default=1e6)
            if d_my > d_en * 1.45 + 60.0 and n.ships > 8.0:
                continue
            roi = (n.production + 6.0) / (n.ships + 2.5 + d_my / 16.0)
            if d_my < d_en:
                roi *= 1.25
            ranked_neutrals.append((roi, d_my, d_en, n))

        ranked_neutrals.sort(key=lambda item: item[0], reverse=True)

        # 3. Evaluate top candidates with FullAttackSimulation + front-safety minimax!
        for roi, d_my, d_en, target in ranked_neutrals[:8]:
            tl = ctx.timelines[target.id]
            already_inc = tl.inc_friendly + ctx.extra_inc_my.get(target.id, 0.0)
            rem_cost = target.ships + 1.0 - already_inc
            if rem_cost <= 0.0:
                continue

            fa = ctx.get_full_attack(target.id)
            if not (fa.owns_at_end and fa.enemy_prod_from_target <= 0.5):
                continue

            needed_sources: List[Tuple[float, Planet, float]] = []
            for p in my_planets:
                avail = ctx.available_ships(p.id)
                if avail >= 1.0:
                    needed_sources.append((ctx.tunnels.dist(p.id, target.id), p, avail))
            needed_sources.sort(key=lambda item: item[0])

            plan_send: List[Tuple[Planet, float]] = []
            rem = rem_cost
            max_cap_dist = 0.0
            for d, p, avail in needed_sources:
                if d > 280.0 and plan_send:
                    break
                take = min(avail, rem)
                if take >= 1.0:
                    plan_send.append((p, take))
                    rem -= take
                    max_cap_dist = d
                if rem <= 0.1:
                    break
            if rem > 0.1 or not plan_send:
                continue

            if not self.is_expansion_front_safe(ctx, target.id, plan_send, max_cap_dist):
                continue

            legs = [SendLeg(src_id=p.id, desired_ships=take, use_tunnel=True) for p, take in plan_send]
            # Floor at 10.0 for FullAttackSafe expansions so spatial graders (Center/Cluster)
            # reorder close candidates without accidentally vetoing expansion below 0.0!
            prio = (
                12.0
                + target.production * 0.28
                - rem_cost * 0.45
                + min(14.0, max(-3.0, fa.net_ships * 0.22))
                + (4.5 if d_my < d_en else -2.0)
                + min(10.0, roi * 2.5)
            )
            prio = max(10.0, prio)
            actions.append(
                Action.make_send(
                    priority=prio,
                    mind=self.name,
                    description=f"expand P{target.id} (prod={target.production:.0f}, cost={rem_cost:.1f}, fa={fa.net_ships:+.0f})",
                    target_id=target.id,
                    legs=legs,
                    plans=[
                        Plan(
                            mind=self.name,
                            kind="expand_capture",
                            target_id=target.id,
                            data={"cap_dist": max_cap_dist},
                        )
                    ],
                    tags=("expand",),
                    meta={
                        "neutral_cost": rem_cost,
                        "cap_dist": max_cap_dist,
                        "fa_net": fa.net_ships,
                    },
                )
            )

        # 4. Passive stalemate breaker (tick >= 10, 1 planet each, no fleets in flight)
        if (
            sim.tick >= 10
            and not actions
            and not ctx.orders
            and not ctx.planned_captures
            and len(my_planets) == 1
            and not sim.fleets
            and ranked_neutrals
        ):
            src = my_planets[0]
            avail = ctx.available_ships(src.id)
            max_frac = 0.45 if sim.tick < 25 else 0.85
            for _roi, _d_my, _d_en, target in sorted(ranked_neutrals, key=lambda x: x[3].ships):
                need = target.ships + 1.0
                if need <= avail * max_frac:
                    actions.append(
                        Action.make_send(
                            priority=14.0,
                            mind=self.name,
                            description=f"stalemate-expand P{target.id} (cost={need:.1f})",
                            target_id=target.id,
                            legs=[SendLeg(src_id=src.id, desired_ships=need, use_tunnel=False)],
                            plans=[
                                Plan(
                                    mind=self.name,
                                    kind="expand_capture",
                                    target_id=target.id,
                                    data={"cap_dist": ctx.tunnels.dist(src.id, target.id)},
                                )
                            ],
                            tags=("expand", "expand_stalemate"),
                            meta={"neutral_cost": need, "cap_dist": ctx.tunnels.dist(src.id, target.id)},
                        )
                    )
                    break

        return actions

    @staticmethod
    def is_expansion_front_safe(
        ctx: HiveContext,
        target_id: int,
        plan_send: Sequence[Tuple[Planet, float]],
        max_cap_dist: float,
    ) -> bool:
        """Minimax front-safety check: simulate enemy all-out attack on every front after spending."""
        sim = ctx.sim
        test_res = ctx.reservations.copy()
        for p, take in plan_send:
            test_res.reserve(p.id, take, max_ships=ctx.live_ships[p.id])

        test_tunnels = ctx.tunnels.copy()
        test_tunnels.set_tunnelable(target_id)
        test_plans = dict(ctx.planned_captures)
        test_plans[target_id] = max_cap_dist

        fronts_after = test_tunnels.front_planets(sim, ctx.player, set(test_plans.keys()))
        for fp in fronts_after:
            if fp.id == target_id:
                continue
            fp_fa = simulate_full_attack(
                sim,
                test_tunnels,
                ctx.player,
                fp.id,
                reservations=test_res,
                planned_captures=test_plans,
                allow_enemy_redirect=sim.allow_redirect,
                planet_ships_override=ctx.live_ships,
                pending_sends=ctx.pending_sends,
            )
            if not fp_fa.owns_at_end or fp_fa.enemy_prod_from_target > 2.0:
                return False
        return True

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if action.target_id in ctx.planned_captures and not action.has_tag("expand"):
            return Opinion(delta=-16.0, mind=self.name, reason="target already planned for capture")
        return None


class AttackMind(Mind):
    """Front-line pressure, opportunistic enemy captures, and coordinated endgame push."""

    name = "Attack"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not en_planets:
            return []

        owned_fronts = [
            sim.planets[pid]
            for pid in ctx.front_ids
            if pid in sim.planets and sim.planets[pid].owner == ctx.player
        ]
        if not owned_fronts:
            owned_fronts = [p for p in sim.planets.values() if p.owner == ctx.player]
        if not owned_fronts:
            return []

        ahead = (ctx.my_total_ships > ctx.en_total_ships * 1.06) or (
            ctx.my_total_prod > ctx.en_total_prod + 15.0 and ctx.my_total_ships > ctx.en_total_ships * 0.96
        )

        actions: List[Action] = []

        # 1. Rank enemy targets for coordinated capture
        en_targets_ranked: List[Tuple[float, Planet]] = []
        for ep in en_planets:
            proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
            if proj_owner == ctx.player and proj_ships > 3.0:
                continue
            d_min = min(ctx.tunnels.dist(fp.id, ep.id) for fp in owned_fronts)
            eta = d_min / speed
            tl = ctx.timelines[ep.id]
            base_gar = (
                tl.final_ships if tl.final_owner == ctx.opp else max(0.0, ep.ships + tl.inc_enemy - tl.inc_friendly)
            )
            est_def = max(0.0, base_gar + ep.production * prod_rate * eta - ctx.extra_inc_my.get(ep.id, 0.0))
            is_front = ep.id in ctx.enemy_front_ids
            score = (ep.production * 0.45 + (15.0 if is_front else 0.0)) - 1.5 * est_def - 0.08 * d_min
            en_targets_ranked.append((score, ep))
        en_targets_ranked.sort(key=lambda item: item[0], reverse=True)

        # 2. Coordinated multi-front captures on top vulnerable enemy targets
        for _score, ep in en_targets_ranked[:4]:
            tl = ctx.timelines[ep.id]
            attackers: List[Tuple[float, Planet, float]] = []
            for fp in owned_fronts:
                avail = ctx.available_ships(fp.id)
                if avail < 2.0:
                    continue
                d = ctx.tunnels.dist(fp.id, ep.id)
                if d > 360.0 and not ahead:
                    continue
                attackers.append((d, fp, avail))
            attackers.sort(key=lambda item: item[0])
            if not attackers:
                continue

            fa_ep = ctx.get_full_attack(ep.id)
            can_win_contest = fa_ep.owns_at_end or (fa_ep.net_ships > -4.0 and ahead)

            cum_ships = 0.0
            chosen: List[Tuple[float, Planet, float]] = []
            for d, fp, avail in attackers:
                keep_buf = (
                    0.0
                    if (ahead and ctx.my_total_ships > ctx.en_total_ships * 1.25)
                    else (0.0 if fa_ep.owns_at_end and fa_ep.net_ships > 10.0 else min(avail * 0.25, 8.0))
                )
                spendable = max(0.0, avail - keep_buf)
                if spendable < 1.5:
                    continue
                chosen.append((d, fp, spendable))
                cum_ships += spendable
                eta = d / speed
                base_def = tl.final_ships if tl.final_owner == ctx.opp else ep.ships
                need = max(
                    1.0,
                    base_def + ep.production * prod_rate * eta + 2.0 - ctx.extra_inc_my.get(ep.id, 0.0),
                )
                if cum_ships >= need and (can_win_contest or need <= cum_ships * 0.85):
                    rem = min(cum_ships, need * 1.15)
                    legs: List[SendLeg] = []
                    for _cd, cfp, cspend in chosen:
                        if rem <= 0.5:
                            break
                        take = min(rem, cspend)
                        if take >= 1.0:
                            legs.append(SendLeg(src_id=cfp.id, desired_ships=take, use_tunnel=True))
                            rem -= take
                    if legs:
                        prio = (
                            16.0
                            + ep.production * 0.30
                            + (7.0 if ep.id in ctx.enemy_front_ids else 0.0)
                            + min(16.0, max(-8.0, fa_ep.net_ships * 0.25))
                            - need * 0.20
                        )
                        actions.append(
                            Action.make_send(
                                priority=max(6.0, prio),
                                mind=self.name,
                                description=f"attack P{ep.id} (need={need:.1f}, fa={fa_ep.net_ships:+.0f})",
                                target_id=ep.id,
                                legs=legs,
                                tags=("attack",),
                                meta={"need": need, "fa_net": fa_ep.net_ships},
                            )
                        )
                    break

        # 3. Sustained pressure from front planets with surplus or when ahead
        #    NEVER trickle-suicide small waves into a fortified enemy planet when not clearly winning!
        for fp in owned_fronts:
            avail = ctx.available_ships(fp.id)
            if avail < 6.0:
                continue
            fp_fa = ctx.get_full_attack(fp.id)
            surplus = fp_fa.net_ships if fp_fa.owns_at_end else 0.0
            clearly_ahead = ctx.my_total_ships > ctx.en_total_ships * 1.15
            if ahead and avail >= 8.0:
                send_amt = avail * 0.75 if ctx.my_total_ships > ctx.en_total_ships * 1.2 else avail * 0.55
            elif surplus > 10.0:
                send_amt = min(avail, surplus * 0.65)
            else:
                continue
            if send_amt < 2.0:
                continue

            best_ep: Optional[Planet] = None
            best_sc = -1e18
            best_def = 0.0
            best_d = 0.0
            for ep in en_planets:
                proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
                if proj_owner == ctx.player and proj_ships > 8.0:
                    continue
                tl = ctx.timelines[ep.id]
                d = ctx.tunnels.dist(fp.id, ep.id)
                eta = d / speed
                est_def = max(
                    0.0,
                    (tl.final_ships if tl.final_owner == ctx.opp else ep.ships)
                    + ep.production * prod_rate * eta
                    - ctx.extra_inc_my.get(ep.id, 0.0),
                )
                # Guard: never trickle-suicide into a fortified enemy Home on ticks 0..5,
                # while keeping strong mid-game pressure alive!
                can_capture = send_amt > est_def + 1.5
                if not can_capture:
                    if sim.tick < 6 and est_def > 35.0:
                        continue
                    if send_amt < 5.0 and est_def > 20.0:
                        continue
                sc = ep.production * 0.35 - 1.4 * est_def - 0.11 * d
                if can_capture:
                    sc += 24.0
                if sc > best_sc:
                    best_sc = sc
                    best_ep = ep
                    best_def = est_def
                    best_d = d
            if best_ep is not None:
                prio = (
                    8.0
                    + best_ep.production * 0.16
                    + (8.0 if ahead else 0.0)
                    + (10.0 if send_amt > best_def + 1.5 else -3.0)
                    - best_def * 0.16
                    - best_d * 0.025
                )
                if prio > 1.5:
                    actions.append(
                        Action.make_send(
                            priority=prio,
                            mind=self.name,
                            description=f"pressure P{best_ep.id} from P{fp.id} ({send_amt:.0f}s vs {best_def:.0f})",
                            target_id=best_ep.id,
                            legs=[SendLeg(src_id=fp.id, desired_ships=send_amt, use_tunnel=True)],
                            tags=("attack", "pressure_attack"),
                            meta={"need": best_def + 1.5},
                        )
                    )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        tp = ctx.sim.planets.get(action.target_id)
        if tp is None or tp.owner != ctx.opp:
            return None
        tl = ctx.timelines[tp.id]
        if tl.final_owner == ctx.opp and tl.inc_friendly > 0.0:
            ships = action.planned_ships(ctx.sim)
            if tl.final_ships > 0.0 and ships >= tl.final_ships + 1.0:
                bonus = min(9.0, 3.0 + tp.production * 0.06)
                return Opinion(delta=bonus, mind=self.name, reason="finishes contested enemy planet")
        return None


class ExploitEmptyMind(Mind):
    """Detects emptied high-value enemy planets (e.g., enemy floating 80-95% of home) and punishes them."""

    name = "ExploitEmpty"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not en_planets:
            return []

        actions: List[Action] = []
        for ep in en_planets:
            if ep.production < 40.0 or ep.ships > 9.0:
                continue
            proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
            if proj_owner == ctx.player and proj_ships > 2.0:
                continue
            tl = ctx.timelines[ep.id]
            if tl.inc_enemy > 10.0:
                continue

            # 1. Fast direct strike from closest friendly planet
            best_strike: Optional[Tuple[float, Planet, float]] = None
            for s in my_planets:
                avail = ctx.available_ships(s.id)
                if avail < 3.0:
                    continue
                d = ctx.tunnels.raw_dist(s.id, ep.id)
                if d > 250.0:
                    continue
                eta = d / speed
                need = max(
                    2.0,
                    tl.final_ships + ep.production * prod_rate * eta + 2.5 - ctx.extra_inc_my.get(ep.id, 0.0),
                )
                keep_min = 10.0 if (len(my_planets) == 1 and ctx.sim.allow_redirect) else 0.0
                if avail - keep_min >= need and need <= 28.0:
                    if best_strike is None or d < best_strike[0]:
                        best_strike = (d, s, need)
            if best_strike is not None:
                d, src, need = best_strike
                prio = 19.0 + ep.production * 0.28 - need * 0.50 - d * 0.035
                if ctx.enemy_float_ratio > 0.50:
                    prio += 6.0
                if prio > 5.0:
                    actions.append(
                        Action.make_send(
                            priority=prio,
                            mind=self.name,
                            description=f"exploit-empty P{ep.id} (prod={ep.production:.0f}, ships={ep.ships:.0f}, need={need:.1f})",
                            target_id=ep.id,
                            legs=[SendLeg(src_id=src.id, desired_ships=need, use_tunnel=False)],
                            tags=("attack", "exploit_empty"),
                            meta={"need": need},
                        )
                    )

            # 2. Fast redirect from a nearby non-defending fleet when redirects are enabled
            if sim.allow_redirect:
                for fl in sim.fleets.values():
                    if fl.owner != ctx.player or fl.id in ctx.redirected_fleets or fl.target == ep.id:
                        continue
                    if not ctx.can_soft_redirect(fl.id, ep.id):
                        continue
                    cur_tp = sim.planets.get(fl.target)
                    if cur_tp is None:
                        continue
                    cur_tl = ctx.timelines[cur_tp.id]
                    if cur_tp.owner == ctx.player and cur_tl.inc_enemy > 0.0:
                        continue
                    # Don't steal a fleet that's already about to cleanly capture an uncontested neutral or enemy!
                    if cur_tp.owner == 0 and cur_tl.final_owner == ctx.player and cur_tl.inc_enemy == 0.0:
                        continue
                    if cur_tp.owner == ctx.opp and cur_tl.final_owner == ctx.player and cur_tl.final_ships - fl.ships < 4.0:
                        continue
                    d_ep = fleet_direct_distance(fl, ep)
                    d_cur = fleet_direct_distance(fl, cur_tp)
                    if d_ep > 165.0 or d_ep > d_cur + 45.0:
                        continue
                    eta = d_ep / speed
                    est_def = max(
                        0.0,
                        tl.final_ships + ep.production * prod_rate * eta - ctx.extra_inc_my.get(ep.id, 0.0),
                    )
                    if fl.ships >= est_def + 2.0 and (
                        cur_tp.owner != ctx.opp
                        or cur_tp.production < ep.production - 12.0
                        or cur_tl.final_owner == ctx.opp
                    ):
                        prio = 17.0 + ep.production * 0.24 - est_def * 0.55 - d_ep * 0.04
                        if prio > 6.0:
                            actions.append(
                                Action.make_redirect(
                                    priority=prio,
                                    mind=self.name,
                                    description=f"redir-exploit P{ep.id} ({fl.ships:.0f}s)",
                                    target_id=ep.id,
                                    fleet_ids=[fl.id],
                                    tags=("attack", "exploit_empty", "redirect_exploit"),
                                    meta={"need": est_def + 1.5},
                                )
                            )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        tp = ctx.sim.planets.get(action.target_id)
        if tp is None or tp.owner != ctx.opp:
            return None
        if tp.ships <= 8.0 and tp.production >= 40.0 and ctx.timelines[tp.id].inc_enemy < 10.0:
            bonus = min(7.0, (tp.production / 100.0) * 4.5 + (8.0 - tp.ships) * 0.3)
            return Opinion(delta=bonus, mind=self.name, reason=f"empty high-prod enemy P{tp.id}")
        return None


class FeedFrontMind(Mind):
    """Shuttles excess ships from owned rear planets to weighted owned front planets."""

    name = "FeedFront"

    def prepare(self, ctx: HiveContext) -> None:
        self.refresh_fronts(ctx)

    def refresh_fronts(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        # Include planned captures and uncontested in-flight friendly neutral captures so
        # rear planets stage ships forward to our expanding front line (critical for tempo!).
        friendly_planned = set(ctx.planned_captures.keys())
        for p in sim.planets.values():
            if p.owner == 0 and p.id not in friendly_planned:
                tl = ctx.timelines[p.id]
                if tl.final_owner == ctx.player and tl.inc_enemy == 0.0:
                    friendly_planned.add(p.id)

        # Build a temporary tunnel view with planned captures tunnelable for front classification.
        t_view = ctx.tunnels.copy() if friendly_planned else ctx.tunnels
        for pid in friendly_planned:
            t_view.set_tunnelable(pid)

        front_planets = t_view.front_planets(sim, ctx.player, friendly_planned)
        ctx.front_ids = {p.id for p in front_planets}
        enemy_fronts = ctx.tunnels.front_planets(sim, ctx.opp)
        ctx.enemy_front_ids = {p.id for p in enemy_fronts}

        ctx.front_weights.clear()
        ctx.forward_targets.clear()
        if not front_planets:
            return

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        enemy_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]

        for fp in front_planets:
            w = 0.5 + fp.production / 50.0
            fa = ctx.get_full_attack(fp.id)
            if not fa.owns_at_end:
                w += 3.0 + max(0.0, -fa.net_ships) * 0.08
            else:
                w += max(0.0, 20.0 - fa.net_ships) * 0.04

            for ep in enemy_planets:
                d = max(15.0, t_view.dist(ep.id, fp.id))
                w += (ep.ships * 0.35 + ep.production * 0.25) / (d * 0.12)
            for fl in enemy_fleets:
                d = max(15.0, fleet_direct_distance(fl, fp))
                w += (fl.ships * 0.5) / (d * 0.10)
            ctx.front_weights[fp.id] = max(0.1, w)

        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in ctx.front_ids:
                continue
            best_fp: Optional[Planet] = None
            best_val = -1e18
            for fp in front_planets:
                d = max(10.0, t_view.dist(p.id, fp.id))
                val = ctx.front_weights[fp.id] / (d ** 1.15)
                if val > best_val:
                    best_val = val
                    best_fp = fp
            if best_fp is not None:
                alias = t_view.alias_id(p.id, best_fp.id)
                alias_p = sim.planets.get(alias)
                # Prefer routing via owned tunnel alias, or directly to the planned front capture!
                if alias_p is None or (alias_p.owner != ctx.player and alias != best_fp.id):
                    alias = best_fp.id
                ctx.forward_targets[p.id] = alias

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        actions: List[Action] = []

        # 1. Rear-to-front tunnel feeds (lower priority than Defense/Expand/Attack so surplus flows cleanly!)
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in ctx.front_ids:
                continue
            avail = ctx.available_ships(p.id)
            if avail < 2.0:
                continue
            target_id = ctx.forward_targets.get(p.id)
            if target_id is None or target_id == p.id:
                continue
            tp = sim.planets.get(target_id)
            send_amt = avail
            # When redirects are ON and target is an uncaptured neutral (tick-0 forward staging),
            # keep a light home garrison (~10%) so our front stays heavy while Home isn't 0-ship sniped!
            if sim.allow_redirect and tp is not None and tp.owner == 0:
                send_amt = max(0.0, avail - max(8.0, ctx.live_ships.get(p.id, 0.0) * 0.10))
                if send_amt < 4.0:
                    continue
            prio = 3.0 + min(6.0, send_amt * 0.08)
            actions.append(
                Action.make_send(
                    priority=prio,
                    mind=self.name,
                    description=f"feed P{p.id}->P{target_id} ({send_amt:.0f}s)",
                    target_id=target_id,
                    legs=[SendLeg(src_id=p.id, desired_ships=send_amt, use_tunnel=False)],
                    tags=("feed",),
                )
            )

        # 2. Forward-tunnel redirects for fleets heading to safe rear planets
        if sim.allow_redirect and ctx.forward_targets:
            enemy_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships >= 5.0]
            for fl in sim.fleets.values():
                if fl.owner != ctx.player or fl.ships < 1.0 or fl.id in ctx.redirected_fleets:
                    continue
                tp = sim.planets.get(fl.target)
                if tp is None or tp.owner != ctx.player or tp.id in ctx.front_ids:
                    continue
                tl = ctx.timelines[tp.id]
                if tl.inc_enemy > 0.0:
                    continue
                # Anti-feint guard: don't yank a fleet away from `tp` if a sizable enemy fleet is hovering near `tp`!
                if any(fleet_direct_distance(efl, tp) < 160.0 for efl in enemy_fleets):
                    continue
                fw_id = ctx.forward_targets.get(tp.id)
                if fw_id is None or fw_id == tp.id:
                    continue
                if not ctx.can_soft_redirect(fl.id, fw_id):
                    continue
                fw_p = sim.planets[fw_id]
                cur_d = fleet_direct_distance(fl, tp)
                d_tp_fw = ctx.tunnels.raw_dist(tp.id, fw_id)
                d_direct = fleet_direct_distance(fl, fw_p)
                if d_direct < (cur_d + d_tp_fw) * 0.92 and cur_d > 14.0:
                    prio = 12.0 + min(10.0, fl.ships * 0.22)
                    actions.append(
                        Action.make_redirect(
                            priority=prio,
                            mind=self.name,
                            description=f"fwd-redir fl#{fl.id} ({fl.ships:.0f}s) -> P{fw_id}",
                            target_id=fw_id,
                            fleet_ids=[fl.id],
                            tags=("feed", "redirect_forward"),
                        )
                    )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None or not ctx.front_weights:
            return None
        if action.has_tag("defend"):
            return None
        max_w = max(ctx.front_weights.values(), default=1.0)
        if action.target_id in ctx.front_weights:
            rel = ctx.front_weights[action.target_id] / max(0.1, max_w)
            return Opinion(delta=0.8 + 1.8 * rel, mind=self.name, reason="strengthens active front")
        tp = ctx.sim.planets.get(action.target_id)
        if tp is not None and tp.owner == 0 and ctx.front_ids:
            best_f = max(ctx.front_weights.items(), key=lambda kv: kv[1])[0]
            d_f = ctx.tunnels.raw_dist(tp.id, best_f)
            if d_f < 120.0:
                bonus = (1.0 - d_f / 120.0) * 2.0
                return Opinion(delta=bonus, mind=self.name, reason="extends main front")
        return None


# ---------------------------------------------------------------------------
# Proposer-Only Minds
# ---------------------------------------------------------------------------


class FloatMind(Mind):
    """Redirects-ON zero-planet survival floating & endgame fleet consolidation (``mod_hivemind_float.lua``)."""

    name = "Float"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        if not sim.allow_redirect:
            return []
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        if my_planets:
            return []

        # Zero-planet survival float: keep our last fleet(s) alive & strike the weakest capturable planet!
        actions: List[Action] = []
        for fl in sim.fleets.values():
            if fl.owner != ctx.player or fl.ships < 1.0 or fl.id in ctx.redirected_fleets:
                continue
            tp = sim.planets.get(fl.target)
            best_id: Optional[int] = None
            best_sc = -1e18
            for p in sim.planets.values():
                d = fleet_direct_distance(fl, p)
                eta = d / speed
                est = p.ships + (p.production * prod_rate * eta if p.owner != 0 else 0.0)
                sc = (40.0 if fl.ships > est + 1.0 else -20.0) + p.production * 0.25 - est * 1.5 - d * 0.08
                if sc > best_sc:
                    best_sc = sc
                    best_id = p.id
            if best_id is not None and (tp is None or best_id != tp.id):
                actions.append(
                    Action.make_redirect(
                        priority=30.0,
                        mind=self.name,
                        description=f"survival-float fl#{fl.id} -> P{best_id}",
                        target_id=best_id,
                        fleet_ids=[fl.id],
                        tags=("redirect_float",),
                    )
                )
        return actions


class RedirectMind(Mind):
    """Proposes RedirectTrick (neutral-trap escapes) and unified hysteresis-guarded offensive fleet steering."""

    name = "Redirect"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        if not sim.allow_redirect:
            return []
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        my_fleets = [
            fl
            for fl in sim.fleets.values()
            if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
        ]
        if not my_fleets:
            return []

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        if not my_planets or not enemy_planets:
            return []

        actions: List[Action] = []

        for fl in my_fleets:
            tp = sim.planets.get(fl.target)
            if tp is None:
                continue
            tl = ctx.timelines[tp.id]
            cur_d = fleet_direct_distance(fl, tp)
            fl_eta = cur_d / speed

            # 1. RedirectTrick: abandon contested neutral traps (enemy snipes right after us, or neutral won't flip)
            if tp.owner == 0:
                if tl.final_owner == ctx.opp and tl.inc_enemy > 0.0:
                    if fl_eta < tl.first_enemy_eta + 0.35:
                        best_alt, _sc = _best_offensive_target_scored(
                            ctx, fl, exclude_id=tp.id, max_dist=cur_d + 180.0
                        )
                        if best_alt is None and my_planets:
                            best_alt = min(my_planets, key=lambda p: fleet_direct_distance(fl, p)).id
                        if best_alt is not None:
                            prio = 34.0 + fl.ships * 0.65
                            actions.append(
                                Action.make_redirect(
                                    priority=prio,
                                    mind=self.name,
                                    description=f"redir-trick escape trap P{tp.id} -> P{best_alt}",
                                    target_id=best_alt,
                                    fleet_ids=[fl.id],
                                    tags=("redirect_trick",),
                                )
                            )
                            continue
                elif tl.final_owner == 0 and tp.ships > 4.0:
                    if fl_eta < 0.95 and (tl.inc_friendly + ctx.extra_inc_my.get(tp.id, 0.0) < tp.ships + 0.5):
                        best_alt, _sc = _best_offensive_target_scored(
                            ctx, fl, exclude_id=tp.id, max_dist=cur_d + 160.0
                        )
                        if best_alt is None and my_planets:
                            best_alt = min(my_planets, key=lambda p: fleet_direct_distance(fl, p)).id
                        if best_alt is not None:
                            prio = 30.0 + fl.ships * 0.55
                            actions.append(
                                Action.make_redirect(
                                    priority=prio,
                                    mind=self.name,
                                    description=f"abort-underkill neutral P{tp.id} -> P{best_alt}",
                                    target_id=best_alt,
                                    fleet_ids=[fl.id],
                                    tags=("redirect_trick",),
                                )
                            )
                            continue

            # 2. Offensive anti-overkill / immediate losing-target pivot / hopeless trickle retargeting
            elif tp.owner == ctx.opp:
                proj_owner, proj_ships = _effective_target_state(ctx, tp.id)
                overkilled = proj_owner == ctx.player and (proj_ships - fl.ships) > 7.0
                losing_target = proj_owner == ctx.opp and proj_ships >= 4.0
                hopeless = losing_target and proj_ships > 14.0 and fl.ships < proj_ships * 0.45 and cur_d > 25.0
                can_pivot = losing_target and fl.ships >= 8.0 and cur_d > 15.0

                if overkilled or hopeless or can_pivot:
                    max_d = min(240.0, cur_d + 90.0)
                    cur_score = _score_offensive_target(ctx, fl, tp)
                    best_alt, alt_score = _best_offensive_target_scored(
                        ctx, fl, exclude_id=tp.id, max_dist=max_d
                    )
                    if best_alt is not None and ctx.can_soft_redirect(fl.id, best_alt, min_cooldown=1, no_backtrack_ticks=4):
                        alt_p = sim.planets[best_alt]
                        alt_d = fleet_direct_distance(fl, alt_p)
                        alt_owner, alt_ships = _effective_target_state(ctx, best_alt)
                        alt_def = (
                            (alt_ships + alt_p.production * prod_rate * (alt_d / speed))
                            if alt_owner == ctx.opp
                            else 0.0
                        )
                        alt_capturable = fl.ships > alt_def + 2.0 and alt_d < 190.0
                        should_redir = (
                            overkilled
                            or (hopeless and alt_score > cur_score + 10.0)
                            or (can_pivot and alt_capturable and alt_score > cur_score + 12.0)
                        )
                        if should_redir:
                            prio = 17.0 + fl.ships * 0.32 + max(0.0, (alt_score - cur_score) * 0.25)
                            actions.append(
                                Action.make_redirect(
                                    priority=prio,
                                    mind=self.name,
                                    description=f"redir-offense fl#{fl.id} P{tp.id}->P{best_alt} ({'overkill' if overkilled else 'steer'})",
                                    target_id=best_alt,
                                    fleet_ids=[fl.id],
                                    tags=("redirect_attack",),
                                )
                            )

        # 3. Focus-fire finisher: if an enemy planet is already under friendly attack and slightly
        #    short of flipping, redirect a nearby losing/idle offensive fleet (NEVER a friendly-bound
        #    reinforcement fleet!) to finish the capture!
        for ep in enemy_planets:
            proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
            tl = ctx.timelines[ep.id]
            if proj_owner != ctx.opp or (tl.inc_friendly + ctx.extra_inc_my.get(ep.id, 0.0)) < 5.0:
                continue
            if proj_ships <= 0.0 or proj_ships > 30.0:
                continue
            for fl in my_fleets:
                if fl.target == ep.id or fl.ships < 5.0:
                    continue
                if not ctx.can_soft_redirect(fl.id, ep.id, min_cooldown=2, no_backtrack_ticks=5):
                    continue
                cur_tp = sim.planets.get(fl.target)
                if cur_tp is None or cur_tp.owner != ctx.opp:
                    # Only reallocate offensive fleets currently heading to a losing enemy target!
                    continue
                cur_owner, _cur_ships = _effective_target_state(ctx, cur_tp.id)
                if cur_owner == ctx.player:
                    continue
                d_ep = fleet_direct_distance(fl, ep)
                if d_ep > 155.0:
                    continue
                eta = d_ep / speed
                need = proj_ships + ep.production * prod_rate * eta + 1.5
                if fl.ships >= need and fl.ships <= need * 2.5:
                    prio = 19.0 + ep.production * 0.25 - d_ep * 0.05
                    actions.append(
                        Action.make_redirect(
                            priority=prio,
                            mind=self.name,
                            description=f"redir-finish fl#{fl.id} ({fl.ships:.0f}s) -> P{ep.id} (need={need:.1f})",
                            target_id=ep.id,
                            fleet_ids=[fl.id],
                            tags=("redirect_attack", "attack"),
                        )
                    )
                    break

        return actions


class PassMind(Mind):
    """Anchors the 0.0 priority floor so negative-overall-priority actions are rejected."""

    name = "Pass"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        return [Action.make_pass(priority=0.0, mind=self.name, description="pass")]


# ---------------------------------------------------------------------------
# Grader-Only Minds (NEVER suggest actions; purely adjust priorities via Opinion)
# ---------------------------------------------------------------------------


class CenterControlMind(Mind):
    """Grader-only Mind: rewards actions that strengthen control of the center of the map."""

    name = "CenterControl"

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if action.has_tag("defend"):
            return None

        geom = ctx.tunnels.geom
        t_cent = geom.centrality.get(action.target_id, 0.5)

        if action.has_tag("expand") or action.has_tag("attack") or action.has_tag("redirect_attack"):
            # Positive-leaning centrality preference (-0.8 edge to +4.5 center) so it ranks without vetoing!
            delta = (t_cent - 0.15) * 5.2
            if abs(delta) > 0.25:
                return Opinion(delta=delta, mind=self.name, reason=f"centrality={t_cent:.2f}")
        elif action.has_tag("feed") and action.send_legs:
            src_cent = geom.centrality.get(action.send_legs[0].src_id, 0.5)
            delta = (t_cent - src_cent) * 1.8
            if abs(delta) > 0.25:
                return Opinion(delta=delta, mind=self.name, reason=f"cent-shift={t_cent - src_cent:+.2f}")
        return None


class ClusterControlMind(Mind):
    """Grader-only Mind: rewards capturing/attacking planets in high-production clusters."""

    name = "ClusterControl"

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if action.has_tag("defend") or action.has_tag("feed"):
            return None

        geom = ctx.tunnels.geom
        c_dens = geom.cluster_prod.get(action.target_id, 0.5)

        friendly_near = 0.0
        for p in ctx.sim.planets.values():
            if p.owner == ctx.player and p.id != action.target_id:
                d = ctx.tunnels.raw_dist(p.id, action.target_id)
                if d < 120.0:
                    friendly_near += p.production * (1.0 - d / 120.0)
        synergy = min(2.5, friendly_near / 80.0)

        # Positive-leaning cluster preference (-0.8 isolated to +5.5 rich cluster)
        delta = (c_dens - 0.18) * 4.8 + (synergy if action.has_tag("expand") else 0.5 * synergy)
        if abs(delta) > 0.3:
            return Opinion(delta=delta, mind=self.name, reason=f"cluster={c_dens:.2f},syn={synergy:.1f}")
        return None


class OvercaptureMind(Mind):
    """Grader-only Mind: penalizes sends/redirects that overkill already-captured targets."""

    name = "Overcapture"

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if action.has_tag("defend") or action.has_tag("feed") or action.has_tag("redirect_trick"):
            return None

        tp = ctx.sim.planets.get(action.target_id)
        if tp is None:
            return None

        proj_owner, proj_ships = _effective_target_state(ctx, tp.id)
        ships = action.planned_ships(ctx.sim)

        if tp.owner == 0:
            if proj_owner == ctx.player and proj_ships >= 0.5:
                return Opinion(delta=-max(35.0, action.initial_priority + 12.0), mind=self.name, reason="neutral already captured")
            need = max(0.0, proj_ships + 1.0)
            excess = ships - need
            if excess > 4.0 and not action.has_tag("snipe"):
                return Opinion(delta=-min(22.0, excess * 0.70), mind=self.name, reason=f"neutral overkill +{excess:.0f}")
        elif tp.owner == ctx.opp:
            if proj_owner == ctx.player and proj_ships > 6.0:
                pen = -max(35.0, action.initial_priority + 12.0) if proj_ships > 10.0 else -min(35.0, 12.0 + (proj_ships - 6.0) * 1.5)
                return Opinion(delta=pen, mind=self.name, reason=f"enemy already overkilled (+{proj_ships:.0f})")
        return None


class DefendRushMind(Mind):
    """Grader-only Mind: detects enemy rushes / floating deathballs and curbs unsafe over-expansion."""

    name = "DefendRush"

    def prepare(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        en_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        en_float = sum(fl.ships for fl in en_fleets)
        ctx.enemy_floating_ships = en_float
        en_total = max(1.0, ctx.en_total_ships)
        ctx.enemy_float_ratio = en_float / en_total

        # Track the single largest enemy mobile fleet (true deathball signature vs normal scattered sends)
        max_en_fleet = max((fl.ships for fl in en_fleets), default=0.0)

        threat = 0.0
        # Signal 1: Redirects-ON large floating deathball (e.g., Waffle floating 40-95% in 1-2 big waves)
        if sim.allow_redirect and max_en_fleet >= 24.0 and ctx.enemy_float_ratio >= 0.48:
            threat = max(threat, min(1.0, (ctx.enemy_float_ratio - 0.35) * 1.5))
        # Signal 2: Direct enemy rush inbound toward our planets
        inc_on_me = sum(
            ctx.timelines[p.id].inc_enemy for p in sim.planets.values() if p.owner == ctx.player
        )
        if inc_on_me >= 20.0:
            threat = max(threat, min(1.0, inc_on_me / max(30.0, ctx.my_total_ships * 0.65)))

        ctx.rush_threat_level = max(0.0, min(1.0, threat))

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or ctx.rush_threat_level < 0.25:
            return None
        t = ctx.rush_threat_level

        # Curb expensive neutral expansion ONLY when facing a genuine rush/deathball AND it would put us behind!
        if action.has_tag("expand") and not action.has_tag("snipe") and not action.has_tag("expand_stalemate"):
            cost = float(action.meta.get("neutral_cost", action.planned_ships(ctx.sim)))
            if cost > 12.0 and (ctx.my_total_ships - cost) < ctx.en_total_ships - 4.0:
                pen = -t * (cost - 10.0) * 0.95
                if pen < -0.5:
                    return Opinion(delta=max(-26.0, pen), mind=self.name, reason=f"rush-threat={t:.2f},cost={cost:.0f}")

        if action.has_tag("exploit_empty") and ctx.enemy_float_ratio >= 0.50:
            return Opinion(delta=5.0 * t, mind=self.name, reason="punishes floating deathball")

        if action.has_tag("defend") or action.has_tag("redirect_trick"):
            return Opinion(delta=4.0 * t, mind=self.name, reason="anti-rush defense")

        return None


class PressureMind(Mind):
    """Grader-only Mind: rewards offensive moves that seize initiative and pressure enemy fronts."""

    name = "Pressure"

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if not (action.has_tag("attack") or action.has_tag("redirect_attack")):
            return None
        tp = ctx.sim.planets.get(action.target_id)
        if tp is None or tp.owner != ctx.opp:
            return None

        bonus = 0.0
        if tp.id in ctx.enemy_front_ids:
            bonus += 2.0 + tp.production * 0.02
        my_fronts = [
            ctx.sim.planets[pid]
            for pid in ctx.front_ids
            if pid in ctx.sim.planets and ctx.sim.planets[pid].owner == ctx.player
        ]
        if len(my_fronts) >= 2:
            near_cnt = sum(1 for fp in my_fronts if ctx.tunnels.dist(fp.id, tp.id) < 150.0)
            if near_cnt >= 2:
                bonus += 2.0
        if bonus > 0.5:
            return Opinion(delta=bonus, mind=self.name, reason="pressures enemy front")
        return None
