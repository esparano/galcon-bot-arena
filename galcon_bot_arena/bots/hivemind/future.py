"""Future planet timelines, ship reservations, and FullAttackSimulation for HiveMind.

Combines:
- Exact per-planet incoming-fleet arrival timeline (``PlanetTimeline``) for crisp
  defense timing, sniping, and redirect decisions.
- ``FullAttackSimulation`` ported from ``mod_full_attack_simulation.lua`` to test
  whether a neutral expansion or front planet holds under an all-out mutual attack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import Fleet, GalconSim, PRODUCTION_DIVISOR, Planet

from .tunnels import MapTunnels, fleet_calibrated_eta_and_spread, fleet_direct_distance

# 5-slice Wigner semi-circle / bell flux density (peaked in the fleet center, tapering at
# leading & trailing edges; offsets scaled by asymmetric h_front / h_tail in PlanetTimeline).
_BELL_OFFSETS: Tuple[float, ...] = (-0.77, -0.39, 0.0, 0.39, 0.77)
_BELL_WEIGHTS: Tuple[float, ...] = (0.104, 0.244, 0.304, 0.244, 0.104)


@dataclass
class FleetArrival:
    eta: float
    owner: int
    ships: float
    fleet_id: int


@dataclass
class PlanetTimeline:
    """Exact chronological projection of a single planet under currently in-flight fleets."""

    planet_id: int
    start_owner: int
    start_ships: float
    production: float
    arrivals: List[FleetArrival] = field(default_factory=list)
    final_owner: int = 0
    final_ships: float = 0.0
    min_friendly_ships: float = 0.0
    first_enemy_eta: float = float("inf")
    first_loss_eta: float = float("inf")
    max_deficit: float = 0.0  # > 0 means friendly owner drops below 0 by this many ships
    inc_friendly: float = 0.0
    inc_enemy: float = 0.0
    will_flip_to_enemy: bool = False
    will_flip_to_friendly: bool = False
    # Chronological (eta, hold_ships) trace for currently-friendly planets assuming we keep ownership.
    # Enables multi-wave defense and tunable survival-buffer checks without hardcoding a single cutoff.
    hold_trace: List[Tuple[float, float]] = field(default_factory=list)


def build_planet_timelines(sim: GalconSim, player: int) -> Dict[int, PlanetTimeline]:
    """Simulate arrival-ordered gradual fleet landings (bell-flux + obstacle detour) + production."""
    opp = 2 if player == 1 else 1
    prod_rate_scale = 1.0 / float(PRODUCTION_DIVISOR)

    by_target: Dict[int, List[FleetArrival]] = {pid: [] for pid in sim.planets}
    for fl in sim.fleets.values():
        tp = sim.planets.get(fl.target)
        if tp is None or fl.ships <= 0.0:
            continue
        t_mid, h_front, h_tail, obs_dt = fleet_calibrated_eta_and_spread(fl, tp, sim)
        fl_ships = float(fl.ships)
        fl_units = int(getattr(fl, "num_units", 1) or 1)
        fl_rad = float(getattr(fl, "radius", 0.0))
        # Multi-unit clouds arrive gradually with peak ship flux at the center and right-skewed
        # tail stretching through obstacles; tiny/single-unit fleets remain a single arrival.
        if fl_units >= 3 and fl_ships >= 3.0 and (fl_rad > 1.5 or obs_dt > 0.08):
            for off, wt in zip(_BELL_OFFSETS, _BELL_WEIGHTS):
                eta_k = max(0.0, t_mid + (off * h_front if off < 0.0 else off * h_tail))
                by_target[tp.id].append(
                    FleetArrival(eta=eta_k, owner=fl.owner, ships=fl_ships * wt, fleet_id=fl.id)
                )
        else:
            by_target[tp.id].append(
                FleetArrival(eta=max(0.0, t_mid), owner=fl.owner, ships=fl_ships, fleet_id=fl.id)
            )

    timelines: Dict[int, PlanetTimeline] = {}
    for pid, p in sim.planets.items():
        arrs = by_target[pid]
        arrs.sort(key=lambda a: a.eta)

        owner = int(p.owner)
        ships = float(p.ships)
        prod_per_sec = float(p.production) * prod_rate_scale
        cur_t = 0.0

        inc_f = 0.0
        inc_e = 0.0
        first_enemy_eta = float("inf")
        first_loss_eta = float("inf")
        min_friendly = ships if owner == player else -ships
        max_deficit = 0.0
        will_flip_enemy = False
        will_flip_friendly = False
        hold_trace: List[Tuple[float, float]] = []

        # Track deficit assuming we want to hold a friendly planet (staying owned by `player`).
        hold_ships = ships
        hold_t = 0.0

        for ev in arrs:
            dt = max(0.0, ev.eta - cur_t)
            if owner != 0 and dt > 0.0:
                ships += prod_per_sec * dt
            cur_t = ev.eta

            if ev.owner == player:
                inc_f += ev.ships
            elif ev.owner == opp:
                inc_e += ev.ships
                if ev.eta < first_enemy_eta:
                    first_enemy_eta = ev.eta

            # Exact ownership transition
            if ev.owner == owner:
                ships += ev.ships
            else:
                ships -= ev.ships
                if ships < 0.0:
                    owner = ev.owner
                    ships = -ships
                    if owner == opp:
                        will_flip_enemy = True
                        if ev.eta < first_loss_eta:
                            first_loss_eta = ev.eta
                    elif owner == player:
                        will_flip_friendly = True

            if owner == player:
                if ships < min_friendly:
                    min_friendly = ships
            elif p.owner == player:
                # Lost to opponent at this point
                if -ships < min_friendly:
                    min_friendly = -ships

            # Continuous defense deficit tracking for currently-friendly planets
            if p.owner == player:
                h_dt = max(0.0, ev.eta - hold_t)
                hold_ships += prod_per_sec * h_dt
                hold_t = ev.eta
                if ev.owner == player:
                    hold_ships += ev.ships
                elif ev.owner == opp:
                    hold_ships -= ev.ships
                    if hold_ships < 0.0:
                        deficit = -hold_ships
                        if deficit > max_deficit:
                            max_deficit = deficit
                hold_trace.append((ev.eta, hold_ships))

        timelines[pid] = PlanetTimeline(
            planet_id=pid,
            start_owner=int(p.owner),
            start_ships=float(p.ships),
            production=float(p.production),
            arrivals=arrs,
            final_owner=owner,
            final_ships=ships,
            min_friendly_ships=min_friendly,
            first_enemy_eta=first_enemy_eta,
            first_loss_eta=first_loss_eta,
            max_deficit=max_deficit,
            inc_friendly=inc_f,
            inc_enemy=inc_e,
            will_flip_to_enemy=will_flip_enemy,
            will_flip_to_friendly=will_flip_friendly,
            hold_trace=hold_trace,
        )
    return timelines


class ShipReservations:
    """Tracks per-planet ship reservations across defense, expansion, and multi-orders."""

    __slots__ = ("_reserved",)

    def __init__(self, initial: Optional[Dict[int, float]] = None) -> None:
        self._reserved: Dict[int, float] = dict(initial) if initial else {}

    def copy(self) -> "ShipReservations":
        return ShipReservations(self._reserved)

    def get(self, planet_id: int) -> float:
        return self._reserved.get(planet_id, 0.0)

    def reserve(self, planet_id: int, amount: float, max_ships: Optional[float] = None) -> float:
        if amount <= 1e-6:
            return 0.0
        cur = self._reserved.get(planet_id, 0.0)
        new_val = cur + amount
        if max_ships is not None:
            new_val = min(float(max_ships), new_val)
        added = max(0.0, new_val - cur)
        if added > 0.0:
            self._reserved[planet_id] = new_val
        return added

    def update(self, extra: Dict[int, float], sim: GalconSim) -> None:
        for pid, amt in extra.items():
            p = sim.planets.get(pid)
            if p is not None:
                self.reserve(pid, amt, max_ships=p.ships)


@dataclass
class FullAttackResult:
    target_id: int
    owns_at_end: bool
    net_ships: float
    friendly_prod_from_target: float
    enemy_prod_from_target: float
    capturing_sources: List[Tuple[bool, int]]  # (is_planet, id)
    new_reservations: Dict[int, float]
    no_enemy_reservations: Dict[int, float]
    neutral_capture_dist: Optional[float]
    no_enemy_capture_dist: Optional[float]


def simulate_full_attack(
    sim: GalconSim,
    tunnels: MapTunnels,
    player: int,
    target_id: int,
    reservations: Optional[ShipReservations] = None,
    planned_captures: Optional[Dict[int, float]] = None,
    allow_enemy_redirect: bool = True,
    planet_ships_override: Optional[Dict[int, float]] = None,
    pending_sends: Optional[Sequence[Tuple[int, int, float]]] = None,
    enemy_planned_captures: Optional[Dict[int, float]] = None,
    pending_sends_owner: Optional[int] = None,
) -> FullAttackResult:
    """Port of ``FullAttackSimulation``: sweep all friendly & enemy forces into ``target_id``."""
    target = sim.planets[target_id]
    res = reservations if reservations is not None else ShipReservations()
    plans = planned_captures or {}
    enemy_plans = enemy_planned_captures or {}
    opp = 2 if player == 1 else 1
    ps_owner = player if pending_sends_owner is None else int(pending_sends_owner)
    speed = max(1e-6, float(sim.fleet_speed))
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

    # Collect (dist, is_planet, is_pseudo, owner, obj_id, ships, production)
    sources: List[Tuple[float, bool, bool, int, int, float, float]] = []

    for p in sim.planets.values():
        if p.owner == 0:
            continue
        p_ships = (
            float(planet_ships_override[p.id])
            if (planet_ships_override is not None and p.id in planet_ships_override)
            else float(p.ships)
        )
        d = tunnels.dist_for_ships(p.id, target_id, max(1.0, p_ships))
        sources.append((d, True, False, p.owner, p.id, p_ships, float(p.production)))

    # Conserve already-queued same-tick sends to non-neutral planets (neutral sends pay neutral capture cost).
    if pending_sends:
        for idx, (src_id, dst_id, sent_ships) in enumerate(pending_sends):
            if sent_ships <= 0.0:
                continue
            dst_p = sim.planets.get(dst_id)
            if dst_p is None:
                continue
            if dst_p.owner == 0 and dst_id != target_id:
                continue
            if sim.allow_redirect and (ps_owner == player or allow_enemy_redirect):
                d = tunnels.dist_for_ships(src_id, target_id, sent_ships)
            else:
                d = tunnels.dist_for_ships(src_id, dst_id, sent_ships) + tunnels.dist_for_ships(
                    dst_id, target_id, sent_ships
                )
            sources.append((d, False, False, ps_owner, -1000 - idx, float(sent_ships), 0.0))

    for fl in sim.fleets.values():
        if fl.ships <= 0.0:
            continue
        tp = sim.planets.get(fl.target)
        if tp is None:
            continue
        if (fl.owner != player and allow_enemy_redirect) or (
            sim.allow_redirect and fl.owner == player and tp.owner == 0 and tp.id not in plans
        ):
            d = tunnels.fleet_tunnel_dist(fl, target, sim)
        else:
            d = tunnels.fleet_tunnel_dist(fl, tp, sim) + tunnels.dist(tp.id, target_id)
        sources.append((d, False, False, fl.owner, fl.id, float(fl.ships), 0.0))

    for plan_pid, cap_dist in plans.items():
        if plan_pid == target_id:
            continue
        pp = sim.planets.get(plan_pid)
        if pp is not None and pp.owner == 0:
            d = float(cap_dist) + tunnels.dist(plan_pid, target_id)
            sources.append((d, True, True, player, plan_pid, 0.0, float(pp.production)))

    for plan_pid, cap_dist in enemy_plans.items():
        if plan_pid == target_id:
            continue
        pp = sim.planets.get(plan_pid)
        if pp is not None and pp.owner == 0:
            d = float(cap_dist) + tunnels.dist(plan_pid, target_id)
            sources.append((d, True, True, opp, plan_pid, 0.0, float(pp.production)))

    sources.sort(key=lambda x: x[0])

    owned = target.owner == player
    is_neutral = target.owner == 0
    is_neutral_no_enemy = is_neutral
    last_dist = 0.0

    friendly_prod = 0.0
    enemy_prod = 0.0
    friendly_ships = 0.0
    enemy_ships = 0.0

    friendly_prod_from_target = 0.0
    enemy_prod_from_target = 0.0

    capturing_sources: List[Tuple[bool, int]] = []
    new_reservations: Dict[int, float] = {}
    no_enemy_reservations: Dict[int, float] = {}
    neutral_capture_dist: Optional[float] = None
    no_enemy_capture_dist: Optional[float] = None

    cap_threshold = float(target.ships) + 1.0
    target_prod = float(target.production)

    def _detect_capture(
        dist: float,
        has_src: bool,
        is_planet: bool,
        owner: int,
        obj_id: int,
        contrib: float,
    ) -> None:
        nonlocal owned, is_neutral, is_neutral_no_enemy
        nonlocal friendly_ships, friendly_prod, enemy_prod
        nonlocal neutral_capture_dist, no_enemy_capture_dist

        net_ships = friendly_ships - enemy_ships

        if is_neutral_no_enemy:
            if friendly_ships > cap_threshold:
                overcap = friendly_ships - cap_threshold
                is_neutral_no_enemy = False
                no_enemy_capture_dist = dist
                if has_src and owner == player:
                    needed = contrib - overcap
                    if needed >= 0.0:
                        no_enemy_reservations[obj_id] = no_enemy_reservations.get(obj_id, 0.0) + needed
            elif has_src and owner == player and contrib > 0.0:
                no_enemy_reservations[obj_id] = no_enemy_reservations.get(obj_id, 0.0) + contrib

        if is_neutral:
            if net_ships > cap_threshold:
                overcap = net_ships - cap_threshold
                friendly_ships -= float(target.ships)
                friendly_prod += target_prod
                owned = True
                is_neutral = False
                neutral_capture_dist = dist
                if has_src and owner == player:
                    needed = contrib - overcap
                    if needed >= 0.0:
                        new_reservations[obj_id] = new_reservations.get(obj_id, 0.0) + needed
                        capturing_sources.append((is_planet, obj_id))
            elif has_src and owner == player and contrib > 0.0:
                new_reservations[obj_id] = new_reservations.get(obj_id, 0.0) + contrib
                capturing_sources.append((is_planet, obj_id))
        elif net_ships < 0.0 and owned:
            owned = False
            friendly_prod = max(0.0, friendly_prod - target_prod)
            enemy_prod += target_prod
        elif net_ships > 0.0 and not owned:
            owned = True
            friendly_prod += target_prod
            enemy_prod = max(0.0, enemy_prod - target_prod)

    def _advance_no_flip(dt: float) -> None:
        nonlocal friendly_ships, enemy_ships, friendly_prod_from_target, enemy_prod_from_target
        if dt <= 0.0:
            return
        friendly_ships += friendly_prod * prod_rate * dt
        enemy_ships += enemy_prod * prod_rate * dt
        if owned:
            friendly_prod_from_target += target_prod * prod_rate * dt
        elif not is_neutral:
            enemy_prod_from_target += target_prod * prod_rate * dt

    def _advance_prod(cur_dist: float, dt: float) -> None:
        if dt <= 0.0:
            return
        net_prod = friendly_prod - enemy_prod
        delta = net_prod * prod_rate * dt
        old_net = friendly_ships - enemy_ships
        new_net = old_net + delta
        thresh = cap_threshold if is_neutral else 0.0

        crossed = (old_net < thresh < new_net) or (old_net > thresh > new_net)
        if crossed and abs(delta) > 1e-9:
            t_flip = dt * (thresh - old_net) / delta + 1e-5
            t_flip = max(0.0, min(dt, t_flip))
            _advance_no_flip(t_flip)
            flip_dist = max(0.0, cur_dist - (dt - t_flip) * speed)
            _detect_capture(flip_dist, False, False, 0, -1, 0.0)
            _advance_no_flip(max(0.0, dt - t_flip))
        else:
            _advance_no_flip(dt)

    for dist, is_planet, is_pseudo, owner, obj_id, ships, prod in sources:
        dt = max(0.0, (dist - last_dist) / speed)
        last_dist = max(last_dist, dist)
        _advance_prod(dist, dt)

        is_friendly = owner == player
        if is_planet:
            if is_friendly or is_pseudo:
                friendly_prod += prod
            else:
                enemy_prod += prod

        if is_pseudo:
            contrib = 0.0
        elif is_friendly and is_planet:
            contrib = max(0.0, ships - res.get(obj_id))
        else:
            contrib = ships

        if is_friendly:
            friendly_ships += contrib
        else:
            enemy_ships += contrib

        _detect_capture(dist, True, is_planet, owner, obj_id, contrib)

    return FullAttackResult(
        target_id=target_id,
        owns_at_end=owned,
        net_ships=friendly_ships - enemy_ships,
        friendly_prod_from_target=friendly_prod_from_target,
        enemy_prod_from_target=enemy_prod_from_target,
        capturing_sources=capturing_sources,
        new_reservations=new_reservations,
        no_enemy_reservations=no_enemy_reservations,
        neutral_capture_dist=neutral_capture_dist,
        no_enemy_capture_dist=no_enemy_capture_dist,
    )
