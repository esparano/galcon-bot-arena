"""Modular tactical Minds for HiveMind v1.

Each Mind operates on a shared per-tick ``HiveContext`` containing:
- ``tunnels`` (``MapTunnels``)
- ``timelines`` (exact chronological ``PlanetTimeline`` per planet)
- ``reservations`` (``ShipReservations``)
- ``live_ships`` (remaining ships on each owned planet after orders already queued this tick)
- ``orders`` (accumulated ``SendOrder`` / ``RedirOrder`` list for this tick)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from galcon_bot_arena.sim import (
    Fleet,
    GalconSim,
    Order,
    PRODUCTION_DIVISOR,
    Planet,
    RedirOrder,
    SendOrder,
)

from .future import (
    FullAttackResult,
    PlanetTimeline,
    ShipReservations,
    simulate_full_attack,
)
from .tunnels import MapTunnels, fleet_direct_distance


def exact_send_percent(planet_ships: float, desired_ships: float, reserved_ships: float = 0.0) -> Tuple[int, float]:
    """Return ``(percent, actual_ships_sent)`` matching Galcon 2's round-half-up send rule."""
    avail = max(0.0, float(planet_ships) - max(0.0, float(reserved_ships)))
    if planet_ships < 1.0 - 1e-9 or avail < 1.0 - 1e-9 or desired_ships < 1.0 - 1e-9:
        return 0, 0.0
    target = min(avail, float(desired_ships))
    if target < 1.0 - 1e-9:
        return 0, 0.0

    # Exact G2 send formula: min(p.ships, floor(p.ships * pct / 100 + 0.5))
    raw_pct = int(math.ceil((target / float(planet_ships)) * 100.0))
    pct = max(1, min(100, raw_pct))

    def _sent(p_val: int) -> float:
        return min(float(planet_ships), float(int(math.floor(float(planet_ships) * (p_val / 100.0) + 0.5))))

    sent = _sent(pct)
    # Don't accidentally exceed `avail` due to rounding up.
    while pct > 1 and sent > avail + 1e-6:
        pct -= 1
        sent = _sent(pct)
    if sent < 1.0 - 1e-9 or sent > avail + 1e-6:
        return 0, 0.0
    return pct, sent


@dataclass
class HiveContext:
    """Shared mutable per-tick planning state passed across HiveMind's tactical Minds."""

    sim: GalconSim
    player: int
    opp: int
    tunnels: MapTunnels
    timelines: Dict[int, PlanetTimeline]
    reservations: ShipReservations = field(default_factory=ShipReservations)
    live_ships: Dict[int, float] = field(default_factory=dict)
    extra_inc_my: Dict[int, float] = field(default_factory=dict)
    orders: List[Order] = field(default_factory=list)
    redirected_fleets: Set[int] = field(default_factory=set)
    planned_captures: Dict[int, float] = field(default_factory=dict)  # neutral_id -> capture_dist
    front_ids: Set[int] = field(default_factory=set)
    enemy_front_ids: Set[int] = field(default_factory=set)
    defended_need_remaining: Dict[int, float] = field(default_factory=dict)
    full_attack_cache: Dict[int, FullAttackResult] = field(default_factory=dict)

    def available_ships(self, planet_id: int) -> float:
        cur = self.live_ships.get(planet_id, 0.0)
        res = self.reservations.get(planet_id)
        return max(0.0, cur - res)

    def issue_send(
        self,
        src_id: int,
        dst_id: int,
        desired_ships: float,
        *,
        use_tunnel: bool = True,
        respect_reservations: bool = True,
    ) -> float:
        """Queue a ``SendOrder`` (optionally via tunnel alias) and update live ship accounting."""
        if src_id == dst_id:
            return 0.0
        cur_ships = self.live_ships.get(src_id, 0.0)
        res = self.reservations.get(src_id) if respect_reservations else 0.0
        pct, sent = exact_send_percent(cur_ships, desired_ships, res)
        if pct <= 0 or sent < 1.0 - 1e-9:
            return 0.0
        actual_dst = self.tunnels.alias_id(src_id, dst_id) if use_tunnel else dst_id
        if actual_dst == src_id:
            actual_dst = dst_id
        self.orders.append(SendOrder(src_id=src_id, dst_id=actual_dst, percent=pct))
        self.live_ships[src_id] = max(0.0, cur_ships - sent)
        self.extra_inc_my[actual_dst] = self.extra_inc_my.get(actual_dst, 0.0) + sent
        if actual_dst != dst_id:
            self.extra_inc_my[dst_id] = self.extra_inc_my.get(dst_id, 0.0) + sent
        return sent

    def issue_redirect(self, fleet: Fleet, new_dst_id: int) -> bool:
        """Queue a ``RedirOrder`` if redirects are allowed and this fleet hasn't moved yet."""
        if not self.sim.allow_redirect:
            return False
        if fleet.id in self.redirected_fleets or fleet.owner != self.player or fleet.target == new_dst_id:
            return False
        if new_dst_id not in self.sim.planets:
            return False
        self.orders.append(RedirOrder(fleet_id=fleet.id, dst_id=new_dst_id))
        self.redirected_fleets.add(fleet.id)
        self.extra_inc_my[fleet.target] = self.extra_inc_my.get(fleet.target, 0.0) - fleet.ships
        self.extra_inc_my[new_dst_id] = self.extra_inc_my.get(new_dst_id, 0.0) + fleet.ships
        return True

    def get_full_attack(self, target_id: int) -> FullAttackResult:
        res = self.full_attack_cache.get(target_id)
        if res is None:
            res = simulate_full_attack(
                self.sim,
                self.tunnels,
                self.player,
                target_id,
                reservations=self.reservations,
                planned_captures=self.planned_captures,
                allow_enemy_redirect=self.sim.allow_redirect,
            )
            self.full_attack_cache[target_id] = res
        return res


class DefendMind:
    """Reserves garrison ships on threatened planets and sends timed reinforcements."""

    def run(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        threatened: List[Tuple[float, Planet, PlanetTimeline]] = []

        for p in my_planets:
            tl = ctx.timelines[p.id]
            if tl.inc_enemy <= 0.0:
                continue
            # Reserve enough ships on `p` to hold against incoming enemy fleets.
            # Account for own production until the earliest threat (conservative).
            if tl.max_deficit > 0.0:
                ctx.reservations.reserve(p.id, ctx.live_ships[p.id], max_ships=ctx.live_ships[p.id])
                threatened.append((tl.first_loss_eta, p, tl))
            else:
                # Planet survives as-is; keep enough garrison so we don't accidentally drain below safety.
                keep = max(0.0, ctx.live_ships[p.id] - max(0.0, tl.min_friendly_ships - 2.0))
                if keep > 0.0:
                    ctx.reservations.reserve(p.id, keep, max_ships=ctx.live_ships[p.id])

        # Defend most urgent (soonest-falling) and highest-production planets first.
        threatened.sort(key=lambda item: (item[0], -item[1].production))

        for loss_eta, target, tl in threatened:
            need = tl.max_deficit + 1.5 - ctx.extra_inc_my.get(target.id, 0.0)
            if need <= 0.0:
                continue

            # Gather safe friendly planets that can arrive before `loss_eta`.
            helpers: List[Tuple[float, Planet, float]] = []
            for s in my_planets:
                if s.id == target.id:
                    continue
                avail = ctx.available_ships(s.id)
                if avail < 1.0:
                    continue
                d = ctx.tunnels.dist(s.id, target.id)
                eta = d / speed
                if eta <= loss_eta - 0.08:
                    helpers.append((eta, s, avail))
                else:
                    # Also check direct flight in case tunnel overhead slightly exceeded direct.
                    d_raw = ctx.tunnels.raw_dist(s.id, target.id)
                    eta_raw = d_raw / speed
                    if eta_raw <= loss_eta - 0.08:
                        helpers.append((eta_raw, s, avail))

            helpers.sort(key=lambda h: h[0])
            total_reachable = sum(h[2] for h in helpers)

            if total_reachable >= need:
                # Planet is saveable!
                # When redirects are enabled, enemies (especially Waffle) frequently feint a giant
                # fleet at a target and redirect away. Reserve the defense ships early, and only
                # actually LAUNCH each helper once it is close to the just-in-time deadline!
                rem = need
                for eta, s, _avail in helpers:
                    if rem <= 0.5:
                        break
                    avail_s = ctx.available_ships(s.id)
                    if avail_s < 1.0:
                        continue
                    want = min(rem, avail_s)
                    d_tun = ctx.tunnels.dist(s.id, target.id)
                    d_raw = ctx.tunnels.raw_dist(s.id, target.id)
                    use_tun = d_tun <= d_raw + 1e-3 and (d_tun / speed) <= loss_eta - 0.08
                    best_eta = (d_tun / speed) if use_tun else (d_raw / speed)
                    # Lead-time window: if enemy won't arrive for a long time yet and redirects are ON,
                    # reserve ships on `s` rather than launching prematurely into a feint!
                    if sim.allow_redirect and (loss_eta - best_eta) > 0.65:
                        ctx.reservations.reserve(s.id, want, max_ships=ctx.live_ships[s.id])
                        rem -= want
                    else:
                        sent = ctx.issue_send(s.id, target.id, want, use_tunnel=use_tun)
                        rem -= sent
                if rem > 0.5:
                    ctx.defended_need_remaining[target.id] = rem
            else:
                # Can't save from planets alone; record deficit so RedirectMind can try saving it
                # (or if already unsaveable and enemy will barely take it, prep a counter-recapture).
                ctx.defended_need_remaining[target.id] = need
                # If enemy is far enough and we can't save before loss_eta, still check if a slightly
                # later immediate recapture is worthwhile when target has high production.
                if target.production >= 40.0 and loss_eta < 6.0:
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
                        enemy_after = tl.final_ships + target.production * prod_rate * max(0.0, worst_eta - loss_eta) + 2.0
                        if sum(h[2] for h in recap_helpers) >= enemy_after:
                            rem = enemy_after
                            for _eta, s, _avail in recap_helpers:
                                if rem <= 0.5:
                                    break
                                sent = ctx.issue_send(s.id, target.id, min(rem, ctx.available_ships(s.id)), use_tunnel=False)
                                rem -= sent
                            ctx.defended_need_remaining.pop(target.id, None)


class RedirectMind:
    """High-value mid-flight fleet redirects (only active when ``sim.allow_redirect`` is True)."""

    def run(self, ctx: HiveContext, forward_targets: Dict[int, int]) -> None:
        sim = ctx.sim
        if not sim.allow_redirect:
            return
        speed = max(1e-6, float(sim.fleet_speed))
        my_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.player and fl.ships >= 1.0]
        if not my_fleets:
            return

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not enemy_planets:
            return

        # 1. Emergency defense redirects for planets that still need help (only when enemy is genuinely close!).
        if ctx.defended_need_remaining:
            for pid, need in sorted(ctx.defended_need_remaining.items(), key=lambda kv: -sim.planets[kv[0]].production):
                target = sim.planets[pid]
                tl = ctx.timelines[pid]
                rem = need
                # Candidate fleets not already defending a threatened friendly planet.
                cands: List[Tuple[float, Fleet]] = []
                for fl in my_fleets:
                    if fl.id in ctx.redirected_fleets or fl.target == pid:
                        continue
                    cur_tl = ctx.timelines.get(fl.target)
                    if cur_tl is not None and cur_tl.start_owner == ctx.player and cur_tl.inc_enemy > 0:
                        continue
                    eta = fleet_direct_distance(fl, target) / speed
                    # Just-in-time window: don't yank distant fleets back for a far-away feint!
                    if eta <= tl.first_loss_eta - 0.12 and (tl.first_loss_eta - eta) <= 1.25:
                        cands.append((eta, fl))
                cands.sort(key=lambda item: item[0])
                for _eta, fl in cands:
                    if rem <= 0.5:
                        break
                    if ctx.issue_redirect(fl, pid):
                        rem -= fl.ships

        # 2. Abandon doomed / sniped contested neutrals, forward-redirect safe rear reinforcements,
        #    and retarget overkill / hopeless enemy attacks (with locality & hysteresis to prevent ping-ponging).
        for fl in my_fleets:
            if fl.id in ctx.redirected_fleets:
                continue
            tp = sim.planets.get(fl.target)
            if tp is None:
                continue
            tl = ctx.timelines[tp.id]
            cur_d = fleet_direct_distance(fl, tp)

            # 2a. Contested neutral trap: enemy will take it after we soften it (or neutral won't be captured).
            if tp.owner == 0:
                if tl.final_owner == ctx.opp and tl.inc_enemy > 0.0:
                    fl_eta = cur_d / speed
                    if fl_eta < tl.first_enemy_eta + 0.35:
                        best_alt = self._best_offensive_target(ctx, fl, exclude_id=tp.id, max_dist=cur_d + 180.0)
                        if best_alt is not None:
                            ctx.issue_redirect(fl, best_alt)
                            continue
                elif tl.final_owner == 0 and tp.ships > 4.0:
                    fl_eta = cur_d / speed
                    if fl_eta < 0.95 and (tl.inc_friendly + ctx.extra_inc_my.get(tp.id, 0.0) < tp.ships + 0.5):
                        best_alt = self._best_offensive_target(ctx, fl, exclude_id=tp.id, max_dist=cur_d + 160.0)
                        if best_alt is not None:
                            ctx.issue_redirect(fl, best_alt)
                            continue

            # 2b. Forward-redirect friendly reinforcement fleets heading to safe rear planets.
            elif tp.owner == ctx.player:
                if tl.inc_enemy <= 0.0 and tp.id not in ctx.front_ids:
                    fw_id = forward_targets.get(tp.id)
                    if fw_id is not None and fw_id != tp.id:
                        fw_p = sim.planets[fw_id]
                        d_tp_fw = ctx.tunnels.raw_dist(tp.id, fw_id)
                        d_direct = fleet_direct_distance(fl, fw_p)
                        if d_direct < (cur_d + d_tp_fw) * 0.92 and cur_d > 14.0:
                            ctx.issue_redirect(fl, fw_id)
                            continue

            # 2c. Offensive retargeting: avoid heavy overkill or hopeless trickles, with strict hysteresis
            #     so large fleets stay near the active front and never ping-pong across the map.
            elif tp.owner == ctx.opp:
                eff_final = tl.final_ships + (
                    ctx.extra_inc_my.get(tp.id, 0.0)
                    if tl.final_owner == ctx.player
                    else -ctx.extra_inc_my.get(tp.id, 0.0)
                )
                overkilled = tl.final_owner == ctx.player and (eff_final - fl.ships) > 7.0
                hopeless = (
                    tl.final_owner == ctx.opp
                    and eff_final > 14.0
                    and fl.ships < eff_final * 0.45
                    and cur_d > 25.0
                )
                if overkilled or hopeless:
                    max_d = min(240.0, cur_d + 90.0)
                    cur_score = self._score_offensive_target(ctx, fl, tp)
                    best_alt, alt_score = self._best_offensive_target_scored(
                        ctx, fl, exclude_id=tp.id, max_dist=max_d
                    )
                    if best_alt is not None and (overkilled or alt_score > cur_score + 10.0):
                        ctx.issue_redirect(fl, best_alt)
                        continue

    def _score_offensive_target(self, ctx: HiveContext, fleet: Fleet, p: Planet) -> float:
        speed = max(1e-6, float(ctx.sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        d = fleet_direct_distance(fleet, p)
        tl = ctx.timelines[p.id]
        eta = d / speed
        if tl.final_owner == ctx.opp:
            def_ships = tl.final_ships + p.production * prod_rate * eta - ctx.extra_inc_my.get(p.id, 0.0)
        else:
            def_ships = -tl.final_ships - ctx.extra_inc_my.get(p.id, 0.0)
            if def_ships < -5.0:
                return -1e9
        score = p.production * 0.28 - 1.9 * max(0.0, def_ships) - 0.11 * d
        if fleet.ships > def_ships + 1.0:
            score += 18.0 + p.production * 0.15
        return score

    def _best_offensive_target_scored(
        self,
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
            score = self._score_offensive_target(ctx, fleet, p)
            if score > best_score:
                best_score = score
                best_id = p.id
        return best_id, best_score

    def _best_offensive_target(
        self,
        ctx: HiveContext,
        fleet: Fleet,
        *,
        exclude_id: int,
        max_dist: float = 300.0,
    ) -> Optional[int]:
        best_id, _ = self._best_offensive_target_scored(ctx, fleet, exclude_id=exclude_id, max_dist=max_dist)
        return best_id


class ExpandMind:
    """Full-Attack-Safe expansion ported from ``mod_hivemind_expand.lua`` + snipe detection."""

    def run(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        neutrals = [p for p in sim.planets.values() if p.owner == 0]
        if not my_planets or not neutrals:
            return

        # 1. Opportunistic snipes on enemy-targeted neutrals (land right after enemy pays the neutral cost!).
        for n in neutrals:
            tl = ctx.timelines[n.id]
            if tl.inc_enemy <= 0.0 or tl.final_owner != ctx.opp:
                continue
            if tl.inc_friendly + ctx.extra_inc_my.get(n.id, 0.0) > 0.0:
                continue
            if n.ships < 4.0:
                continue
            # Find closest available friendly planet that arrives just AFTER enemy captures `n`.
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
                ctx.issue_send(src.id, n.id, need, use_tunnel=False)

        # 2. Pre-rank remaining uncaptured neutrals by fast ROI heuristic.
        ranked_neutrals: List[Tuple[float, Planet]] = []
        for n in neutrals:
            tl = ctx.timelines[n.id]
            already_inc = tl.inc_friendly + ctx.extra_inc_my.get(n.id, 0.0)
            if tl.final_owner == ctx.player or already_inc >= n.ships + 0.5:
                continue
            # Distance from closest friendly planet vs closest enemy planet
            d_my = min(ctx.tunnels.dist(p.id, n.id) for p in my_planets)
            d_en = min((ctx.tunnels.dist(p.id, n.id) for p in en_planets), default=1e6)
            # Skip neutrals deep in enemy territory unless very cheap & already winning
            if d_my > d_en * 1.45 + 60.0 and n.ships > 8.0:
                continue
            roi = (n.production + 6.0) / (n.ships + 2.5 + d_my / 16.0)
            if d_my < d_en:
                roi *= 1.25
            ranked_neutrals.append((roi, n))

        ranked_neutrals.sort(key=lambda kv: kv[0], reverse=True)

        # 3. Evaluate top candidates using FullAttackSimulation + front-safety check.
        max_checks = 10
        for _roi, target in ranked_neutrals[:max_checks]:
            tl = ctx.timelines[target.id]
            already_inc = tl.inc_friendly + ctx.extra_inc_my.get(target.id, 0.0)
            rem_cost = target.ships + 1.0 - already_inc
            if rem_cost <= 0.0:
                continue

            fa = simulate_full_attack(
                sim,
                ctx.tunnels,
                ctx.player,
                target.id,
                reservations=ctx.reservations,
                planned_captures=ctx.planned_captures,
                allow_enemy_redirect=sim.allow_redirect,
            )
            if not (fa.owns_at_end and fa.enemy_prod_from_target <= 0.5):
                continue

            # Ensure we have enough immediate available ships from nearby planets to actually capture now
            # (or launch cleanly from the closest source without over-draining).
            needed_sources: List[Tuple[float, Planet, float]] = []
            for p in my_planets:
                avail = ctx.available_ships(p.id)
                if avail >= 1.0:
                    needed_sources.append((ctx.tunnels.dist(p.id, target.id), p, avail))
            needed_sources.sort(key=lambda item: item[0])

            # Check if the closest sources (within reasonable travel distance) can afford rem_cost.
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

            # Front-safety minimax check (ported from ExpandMind:isFullAttackViable):
            # Temporarily reserve `plan_send` ships and verify no friendly front planet collapses!
            test_res = ctx.reservations.copy()
            for p, take in plan_send:
                test_res.reserve(p.id, take, max_ships=ctx.live_ships[p.id])

            test_tunnels = ctx.tunnels.copy()
            test_tunnels.set_tunnelable(target.id)
            test_plans = dict(ctx.planned_captures)
            test_plans[target.id] = max_cap_dist

            fronts_after = test_tunnels.front_planets(sim, ctx.player, set(test_plans.keys()))
            front_safe = True
            for fp in fronts_after:
                if fp.id == target.id:
                    continue
                fp_fa = simulate_full_attack(
                    sim,
                    test_tunnels,
                    ctx.player,
                    fp.id,
                    reservations=test_res,
                    planned_captures=test_plans,
                    allow_enemy_redirect=sim.allow_redirect,
                )
                if not fp_fa.owns_at_end or fp_fa.enemy_prod_from_target > 2.0:
                    front_safe = False
                    break

            if not front_safe:
                continue

            # Commit expansion: launch coordinated ships and register planned capture + tunnel!
            launched = 0.0
            for p, take in plan_send:
                launched += ctx.issue_send(p.id, target.id, take, use_tunnel=True)
            if launched >= 1.0:
                ctx.planned_captures[target.id] = max_cap_dist
                ctx.tunnels.set_tunnelable(target.id)
                ctx.full_attack_cache.clear()

        # 4. Passive stalemate breaker: if neither side has expanded or launched by tick >= 10,
        #    safely take our single best cheap home-side neutral so we never timeout-draw passive bots.
        if (
            sim.tick >= 10
            and not ctx.orders
            and not ctx.planned_captures
            and len(my_planets) == 1
            and not sim.fleets
            and ranked_neutrals
        ):
            src = my_planets[0]
            avail = ctx.available_ships(src.id)
            for _roi, target in ranked_neutrals[:4]:
                need = target.ships + 1.0
                if need <= avail * 0.40:
                    ctx.issue_send(src.id, target.id, need, use_tunnel=False)
                    break


class AttackMind:
    """Front-line pressure, opportunistic enemy captures, and coordinated endgame push."""

    def run(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not en_planets:
            return

        my_total_ships = sim.total_ships(ctx.player)
        en_total_ships = sim.total_ships(ctx.opp)
        my_total_prod = sim.total_production(ctx.player)
        en_total_prod = sim.total_production(ctx.opp)

        # Front planets (recomputed if ExpandMind added new planned captures)
        front_planets = ctx.tunnels.front_planets(sim, ctx.player, set(ctx.planned_captures.keys()))
        ctx.front_ids = {p.id for p in front_planets}
        enemy_fronts = ctx.tunnels.front_planets(sim, ctx.opp)
        ctx.enemy_front_ids = {p.id for p in enemy_fronts}

        owned_fronts = [p for p in front_planets if p.owner == ctx.player]
        if not owned_fronts:
            owned_fronts = [p for p in sim.planets.values() if p.owner == ctx.player]
        if not owned_fronts:
            return

        # Compute nearby enemy threat for each front so we keep a smart defensive buffer
        # when behind/even, and push aggressively when ahead!
        ahead = (my_total_ships > en_total_ships * 1.06) or (
            my_total_prod > en_total_prod + 15.0 and my_total_ships > en_total_ships * 0.96
        )

        # 1. Opportunistic kill / cheap capture of vulnerable enemy planets (e.g., after enemy over-expands!)
        en_targets_ranked: List[Tuple[float, Planet, float]] = []
        for ep in en_planets:
            tl = ctx.timelines[ep.id]
            eff_inc_my = tl.inc_friendly + ctx.extra_inc_my.get(ep.id, 0.0)
            if tl.final_owner == ctx.player and tl.final_ships + ctx.extra_inc_my.get(ep.id, 0.0) > 3.0:
                continue
            d_min = min(ctx.tunnels.dist(fp.id, ep.id) for fp in owned_fronts)
            eta = d_min / speed
            # Expected garrison when our wave arrives
            base_garrison = (
                tl.final_ships if tl.final_owner == ctx.opp else max(0.0, ep.ships + tl.inc_enemy - eff_inc_my)
            )
            est_def = max(0.0, base_garrison + ep.production * prod_rate * eta)
            is_front = ep.id in ctx.enemy_front_ids
            score = (ep.production * 0.45 + (15.0 if is_front else 0.0)) - 1.5 * est_def - 0.08 * d_min
            en_targets_ranked.append((score, ep, est_def))

        en_targets_ranked.sort(key=lambda item: item[0], reverse=True)

        # 2. Coordinated multi-front attack on top vulnerable enemy target(s) if we can cleanly capture it.
        for _score, ep, _est_def in en_targets_ranked[:4]:
            tl = ctx.timelines[ep.id]
            if tl.final_owner == ctx.player and tl.final_ships + ctx.extra_inc_my.get(ep.id, 0.0) > 3.0:
                continue

            # Gather front attackers sorted by distance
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

            # Check if closest 1..3 attackers can overwhelm `ep` (accounting for travel growth).
            fa_ep = ctx.get_full_attack(ep.id)
            can_win_contest = fa_ep.owns_at_end or (fa_ep.net_ships > -4.0 and ahead)

            # Calculate immediate strike needed from closest attackers
            cum_ships = 0.0
            chosen: List[Tuple[float, Planet, float]] = []
            for d, fp, avail in attackers:
                # Keep a small garrison buffer on our front planet if we're not clearly winning the contest
                keep_buf = 0.0 if (ahead and my_total_ships > en_total_ships * 1.25) else (
                    0.0 if fa_ep.owns_at_end and fa_ep.net_ships > 10.0 else min(avail * 0.25, 8.0)
                )
                spendable = max(0.0, avail - keep_buf)
                if spendable < 1.5:
                    continue
                chosen.append((d, fp, spendable))
                cum_ships += spendable
                eta = d / speed
                need = max(1.0, (tl.final_ships if tl.final_owner == ctx.opp else ep.ships) + ep.production * prod_rate * eta + 2.0 - ctx.extra_inc_my.get(ep.id, 0.0))
                if cum_ships >= need and (can_win_contest or need <= cum_ships * 0.85):
                    # Verify launching doesn't suicide our own front planet on tick 0-20 unless it's a winning rush!
                    rem = min(cum_ships, need * 1.15)
                    for _cd, cfp, cspend in chosen:
                        if rem <= 0.5:
                            break
                        sent = ctx.issue_send(cfp.id, ep.id, min(rem, cspend), use_tunnel=True)
                        rem -= sent
                    break

        # 3. Sustained pressure when ahead or sitting on large excess front garrisons (never hoard!).
        for fp in owned_fronts:
            avail = ctx.available_ships(fp.id)
            if avail < 6.0:
                continue
            fp_fa = ctx.get_full_attack(fp.id)
            # Only push excess ships above what's needed to stay safe on this front (or always push when well ahead).
            surplus = fp_fa.net_ships if fp_fa.owns_at_end else 0.0
            if ahead and avail >= 8.0:
                send_amt = avail * 0.75 if my_total_ships > en_total_ships * 1.2 else avail * 0.55
            elif surplus > 10.0:
                send_amt = min(avail, surplus * 0.65)
            else:
                continue

            if send_amt < 2.0:
                continue

            # Pick best enemy planet from this front planet
            best_ep: Optional[Planet] = None
            best_sc = -1e18
            for ep in en_planets:
                tl = ctx.timelines[ep.id]
                if tl.final_owner == ctx.player and tl.final_ships + ctx.extra_inc_my.get(ep.id, 0.0) > 8.0:
                    continue
                d = ctx.tunnels.dist(fp.id, ep.id)
                eta = d / speed
                est_def = (tl.final_ships if tl.final_owner == ctx.opp else ep.ships) + ep.production * prod_rate * eta
                sc = ep.production * 0.35 - 1.4 * est_def - 0.11 * d
                if send_amt > est_def + 1.5:
                    sc += 22.0
                if sc > best_sc:
                    best_sc = sc
                    best_ep = ep
            if best_ep is not None:
                ctx.issue_send(fp.id, best_ep.id, send_amt, use_tunnel=True)


class FeedFrontMind:
    """Shuttles excess ships from rear planets along ``MapTunnels`` to weighted front planets."""

    def compute_forward_targets(self, ctx: HiveContext) -> Dict[int, int]:
        """Choose the best front planet (and first-hop tunnel alias) for every rear planet."""
        sim = ctx.sim
        front_planets = [sim.planets[pid] for pid in ctx.front_ids if pid in sim.planets]
        if not front_planets:
            front_planets = ctx.tunnels.front_planets(sim, ctx.player, set(ctx.planned_captures.keys()))
            ctx.front_ids = {p.id for p in front_planets}
        if not front_planets:
            return {}

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        enemy_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]

        # Score each front planet (ported from FeedFrontMind:getDesiredFrontWeight)
        front_weights: Dict[int, float] = {}
        for fp in front_planets:
            w = 0.5 + fp.production / 50.0
            fa = ctx.get_full_attack(fp.id)
            if not fa.owns_at_end:
                w += 3.0 + max(0.0, -fa.net_ships) * 0.08
            else:
                w += max(0.0, 20.0 - fa.net_ships) * 0.04

            for ep in enemy_planets:
                d = max(15.0, ctx.tunnels.dist(ep.id, fp.id))
                w += (ep.ships * 0.35 + ep.production * 0.25) / (d * 0.12)
            for fl in enemy_fleets:
                d = max(15.0, fleet_direct_distance(fl, fp))
                w += (fl.ships * 0.5) / (d * 0.10)
            front_weights[fp.id] = max(0.1, w)

        forward_alias: Dict[int, int] = {}
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in ctx.front_ids:
                continue
            best_fp: Optional[Planet] = None
            best_val = -1e18
            for fp in front_planets:
                d = max(10.0, ctx.tunnels.dist(p.id, fp.id))
                val = front_weights[fp.id] / (d ** 1.15)
                if val > best_val:
                    best_val = val
                    best_fp = fp
            if best_fp is not None:
                forward_alias[p.id] = ctx.tunnels.alias_id(p.id, best_fp.id)
        return forward_alias

    def run(self, ctx: HiveContext, forward_targets: Dict[int, int]) -> None:
        sim = ctx.sim
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in ctx.front_ids:
                continue
            avail = ctx.available_ships(p.id)
            if avail < 2.0:
                continue
            target_id = forward_targets.get(p.id)
            if target_id is None or target_id == p.id:
                continue
            # Forward all unreserved ships from safe rear planets to the tunnel alias toward the front.
            ctx.issue_send(p.id, target_id, avail, use_tunnel=False)
