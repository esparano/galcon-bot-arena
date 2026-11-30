"""Future planet timelines, ship reservations, and FullAttackSimulation for HiveMind.

Combines:
- Exact per-planet incoming-fleet arrival timeline (``PlanetTimeline``) for crisp
  defense timing, sniping, and redirect decisions.
- ``FullAttackSimulation`` ported from ``mod_full_attack_simulation.lua`` to test
  whether a neutral expansion or front planet holds under an all-out mutual attack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import Fleet, GalconSim, PRODUCTION_DIVISOR, Planet

from .tunnels import (
    MapTunnels,
    effective_physical_units,
    fleet_calibrated_eta_and_spread,
    fleet_direct_distance,
)

# 5-slice Wigner semi-circle / bell flux density (peaked in the fleet center, tapering at
# leading & trailing edges; offsets scaled by asymmetric h_front / h_tail in PlanetTimeline).
_BELL_OFFSETS: Tuple[float, ...] = (-0.77, -0.39, 0.0, 0.39, 0.77)
_BELL_WEIGHTS: Tuple[float, ...] = (0.104, 0.244, 0.304, 0.244, 0.104)

# Calibrated FullAttackSimulation multi-unit cloud arrival & relay parameters
# (validated on 683 real 20 Hz GalconSim rush cases across 16p/26p & mid-flight: 97.7% HoldAcc, 2.2-ship MinMAE).
FULL_ATTACK_RELAY_SEC: float = 0.30
FULL_ATTACK_SETTLE_SEC: float = 0.50
FULL_ATTACK_TRICKLE_LAG_MULT: float = 0.50
_LAUNCH_SLICES: Tuple[Tuple[float, float], ...] = (
    (-0.80, 0.22),
    (0.0, 0.38),
    (0.65, 0.27),
    (1.30, 0.13),
)
_FLEET_SLICES: Tuple[Tuple[float, float], ...] = (
    (-0.65, 0.25),
    (0.0, 0.50),
    (0.85, 0.25),
)
_LAUNCH_FRONT_SU: float = 4.5
_LAUNCH_TAIL_SU: float = 5.5
_LAUNCH_FRONT_OBS: float = 0.45
_LAUNCH_TAIL_OBS: float = 1.50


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
    min_net_ships: float = 0.0
    ever_lost: bool = False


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
    *,
    my_tunnels: Optional[MapTunnels] = None,
    en_tunnels: Optional[MapTunnels] = None,
    relay_sec: float = FULL_ATTACK_RELAY_SEC,
    settle_sec: float = FULL_ATTACK_SETTLE_SEC,
) -> FullAttackResult:
    """Calibrated all-out mutual attack simulation onto ``target_id``.

    Models strict owner-only planet tunneling with 4 Hz relay latency, discrete trickle
    launch lag, multi-unit launch & mid-flight cloud arrival spreads, exact mid-interval
    ownership flips, and minimum net-ship survival margin (``min_net_ships`` / ``ever_lost``).
    """
    target = sim.planets[target_id]
    res = reservations if reservations is not None else ShipReservations()
    plans = planned_captures or {}
    enemy_plans = enemy_planned_captures or {}
    opp = 2 if player == 1 else 1
    ps_owner = player if pending_sends_owner is None else int(pending_sends_owner)
    speed = max(1e-6, float(sim.fleet_speed))
    relay_dist = relay_sec * speed
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    geom = tunnels.geom
    id_to_idx = geom.id_to_idx
    raw_dist = geom.raw_dist
    t_idx = id_to_idx[target_id]

    # Strict owner-only tunnel graphs (never allow opponent to tunnel through our planets!).
    if my_tunnels is None:
        my_ids = [p.id for p in sim.planets.values() if p.owner == player]
        if plans:
            my_ids.extend(plans.keys())
        t_my = MapTunnels(geom, tunnelable_ids=my_ids)
    else:
        t_my = my_tunnels
        if plans and any(not t_my.is_tunnelable(pid) for pid in plans):
            t_my = t_my.copy()
            for pid in plans:
                t_my.set_tunnelable(pid)

    if en_tunnels is None:
        en_ids = [p.id for p in sim.planets.values() if p.owner == opp]
        if enemy_plans:
            en_ids.extend(enemy_plans.keys())
        t_en = MapTunnels(geom, tunnelable_ids=en_ids)
    else:
        t_en = en_tunnels
        if enemy_plans and any(not t_en.is_tunnelable(pid) for pid in enemy_plans):
            t_en = t_en.copy()
            for pid in enemy_plans:
                t_en.set_tunnelable(pid)

    # Events: (dist, kind, owner, is_planet, obj_id, ships, prod)
    # kind: 0 = ship arrival slice, 1 = production stream onset, 2 = settle sentinel
    events: List[Tuple[float, int, int, bool, int, float, float]] = []

    for p in sim.planets.values():
        p_owner = p.owner
        if p_owner == 0:
            continue
        is_my = p_owner == player
        t_own = t_my if is_my else t_en
        p_id = p.id
        p_ships = (
            float(planet_ships_override[p_id])
            if (planet_ships_override is not None and p_id in planet_ships_override)
            else float(p.ships)
        )
        contrib = max(0.0, p_ships - res.get(p_id)) if is_my else p_ships
        p_prod = float(p.production)

        if p_id == target_id:
            events.append((0.0, 1, p_owner, True, p_id, 0.0, p_prod))
            if contrib > 1e-6:
                events.append((0.0, 0, p_owner, True, p_id, contrib, 0.0))
            continue

        p_idx = id_to_idx[p_id]
        # Continuous production stream onset (trickle-size flight + discrete 1-ship launch quantization)
        d_prod = t_own.small_dist_with_relay_by_idx(p_idx, t_idx, relay_dist)
        d_prod += (FULL_ATTACK_TRICKLE_LAG_MULT * float(PRODUCTION_DIVISOR) / max(10.0, p_prod) + 0.125) * speed
        events.append((d_prod, 1, p_owner, True, p_id, 0.0, p_prod))

        if contrib > 1e-6:
            d_mid = t_own.dist_for_ships_with_relay_by_idx(p_idx, t_idx, contrib, relay_dist)
            u = effective_physical_units(contrib)
            if d_mid > 1e-3 and u >= 3 and contrib >= 6.0:
                obs_extra = max(0.0, d_mid - raw_dist[p_idx][t_idx])
                su = math.sqrt(float(u) - 1.0)
                hf = min(d_mid * 0.45, _LAUNCH_FRONT_SU * su + _LAUNCH_FRONT_OBS * obs_extra)
                ht = _LAUNCH_TAIL_SU * su + _LAUNCH_TAIL_OBS * obs_extra
                for off, wt in _LAUNCH_SLICES:
                    dk = d_mid + (off * hf if off < 0.0 else off * ht)
                    if dk < 0.0:
                        dk = 0.0
                    events.append((dk, 0, p_owner, True, p_id, contrib * wt, 0.0))
            else:
                events.append((d_mid, 0, p_owner, True, p_id, contrib, 0.0))

    # Conserve already-queued same-tick sends to non-neutral planets (neutral sends pay neutral capture cost).
    if pending_sends:
        t_ps = t_my if ps_owner == player else t_en
        ps_can_redir = bool(sim.allow_redirect and (ps_owner == player or allow_enemy_redirect))
        for idx, (src_id, dst_id, sent_ships) in enumerate(pending_sends):
            if sent_ships <= 0.0:
                continue
            dst_p = sim.planets.get(dst_id)
            if dst_p is None or (dst_p.owner == 0 and dst_id != target_id):
                continue
            s_idx = id_to_idx[src_id]
            if ps_can_redir or dst_id == target_id:
                d = t_ps.dist_for_ships_with_relay_by_idx(s_idx, t_idx, sent_ships, relay_dist)
            else:
                d_idx = id_to_idx[dst_id]
                d = (
                    t_ps.dist_for_ships_with_relay_by_idx(s_idx, d_idx, sent_ships, relay_dist)
                    + t_ps.dist_for_ships_with_relay_by_idx(d_idx, t_idx, sent_ships, relay_dist)
                    + relay_dist
                )
            events.append((d, 0, ps_owner, False, -1000 - idx, float(sent_ships), 0.0))

    # Mid-flight fleets (calibrated obstacle detour + turn-radius + bell spread, owner-only tunnels)
    for fl in sim.fleets.values():
        fl_ships = float(fl.ships)
        if fl_ships <= 0.0:
            continue
        tp = sim.planets.get(fl.target)
        if tp is None:
            continue
        is_my = fl.owner == player
        t_own = t_my if is_my else t_en
        direct_to_target = tp.id == target_id
        can_redir = direct_to_target or (
            (not is_my and allow_enemy_redirect)
            or (is_my and sim.allow_redirect and not (tp.owner == 0 and tp.id in plans))
        )
        if can_redir:
            t_mid, h_f, h_t, _obs = fleet_calibrated_eta_and_spread(
                fl, target, sim, include_turn=(not direct_to_target)
            )
            d_mid = t_mid * speed
            hf_d = h_f * speed
            ht_d = h_t * speed
        else:
            # Must land on `tp` first; deduct neutral garrison cost (neutrals don't launch their ships).
            # Owned planets already launch their garrisons at t=0 in FullAttack, so never double-count them!
            if tp.owner == 0:
                fl_ships = max(0.0, fl_ships - float(tp.ships))
                if fl_ships <= 1e-4:
                    continue
            t_tp, h_f, h_t, _obs = fleet_calibrated_eta_and_spread(fl, tp, sim, include_turn=False)
            d_rest = t_own.dist_for_ships_with_relay_by_idx(id_to_idx[tp.id], t_idx, fl_ships, relay_dist)
            d_mid = t_tp * speed + d_rest + relay_dist
            hf_d = h_f * speed
            ht_d = h_t * speed

        if fl_ships >= 4.0 and (hf_d > 1.5 or ht_d > 1.5):
            for off, wt in _FLEET_SLICES:
                dk = d_mid + (off * hf_d if off < 0.0 else off * ht_d)
                if dk < 0.0:
                    dk = 0.0
                events.append((dk, 0, fl.owner, False, fl.id, fl_ships * wt, 0.0))
        else:
            events.append((max(0.0, d_mid), 0, fl.owner, False, fl.id, fl_ships, 0.0))

    # Planned neutral captures (production stream starts at capture_dist + owner tunnel dist to target)
    for plan_pid, cap_dist in plans.items():
        if plan_pid == target_id:
            continue
        pp = sim.planets.get(plan_pid)
        if pp is not None and pp.owner == 0:
            p_prod = float(pp.production)
            d = (
                float(cap_dist)
                + t_my.small_dist_with_relay_by_idx(id_to_idx[plan_pid], t_idx, relay_dist)
                + (FULL_ATTACK_TRICKLE_LAG_MULT * float(PRODUCTION_DIVISOR) / max(10.0, p_prod) + 0.125) * speed
            )
            events.append((d, 1, player, True, plan_pid, 0.0, p_prod))

    for plan_pid, cap_dist in enemy_plans.items():
        if plan_pid == target_id:
            continue
        pp = sim.planets.get(plan_pid)
        if pp is not None and pp.owner == 0:
            p_prod = float(pp.production)
            d = (
                float(cap_dist)
                + t_en.small_dist_with_relay_by_idx(id_to_idx[plan_pid], t_idx, relay_dist)
                + (FULL_ATTACK_TRICKLE_LAG_MULT * float(PRODUCTION_DIVISOR) / max(10.0, p_prod) + 0.125) * speed
            )
            events.append((d, 1, opp, True, plan_pid, 0.0, p_prod))

    events.sort(key=lambda x: x[0])
    if events and settle_sec > 1e-6:
        events.append((events[-1][0] + settle_sec * speed, 2, 0, False, -1, 0.0, 0.0))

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
    seen_cap_sources: Set[Tuple[bool, int]] = set()
    new_reservations: Dict[int, float] = {}
    no_enemy_reservations: Dict[int, float] = {}
    neutral_capture_dist: Optional[float] = None
    no_enemy_capture_dist: Optional[float] = None

    cap_threshold = float(target.ships) + 1.0
    target_prod = float(target.production)

    ever_owned = owned
    ever_lost = False
    min_net_ships = float("inf")

    def _record_min() -> None:
        nonlocal min_net_ships
        if not is_neutral:
            cur_net = friendly_ships - enemy_ships
            if cur_net < min_net_ships:
                min_net_ships = cur_net

    def _add_cap_source(is_pl: bool, oid: int) -> None:
        key = (is_pl, oid)
        if key not in seen_cap_sources:
            seen_cap_sources.add(key)
            capturing_sources.append(key)

    def _detect_capture(
        dist: float,
        has_src: bool,
        is_planet: bool,
        owner: int,
        obj_id: int,
        contrib: float,
    ) -> None:
        nonlocal owned, is_neutral, is_neutral_no_enemy, ever_owned, ever_lost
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
                ever_owned = True
                is_neutral = False
                neutral_capture_dist = dist
                if has_src and owner == player:
                    needed = contrib - overcap
                    if needed >= 0.0:
                        new_reservations[obj_id] = new_reservations.get(obj_id, 0.0) + needed
                        _add_cap_source(is_planet, obj_id)
            elif has_src and owner == player and contrib > 0.0:
                new_reservations[obj_id] = new_reservations.get(obj_id, 0.0) + contrib
                _add_cap_source(is_planet, obj_id)
        elif net_ships < 0.0 and owned:
            owned = False
            if ever_owned:
                ever_lost = True
            friendly_prod = max(0.0, friendly_prod - target_prod)
            enemy_prod += target_prod
        elif net_ships > 0.0 and not owned:
            owned = True
            ever_owned = True
            friendly_prod += target_prod
            enemy_prod = max(0.0, enemy_prod - target_prod)
        _record_min()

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
            _record_min()
        else:
            _advance_no_flip(dt)
            _record_min()

    for dist, kind, owner, is_planet, obj_id, ships, prod in events:
        dt = (dist - last_dist) / speed
        if dt > 0.0:
            last_dist = dist
            _advance_prod(dist, dt)

        if kind == 2:
            continue
        is_friendly = owner == player
        if kind == 1:
            if is_friendly:
                friendly_prod += prod
            else:
                enemy_prod += prod
        else:
            if is_friendly:
                friendly_ships += ships
            else:
                enemy_ships += ships
            _detect_capture(dist, True, is_planet, owner, obj_id, ships)

    end_net = friendly_ships - enemy_ships
    if min_net_ships == float("inf"):
        min_net_ships = end_net if not is_neutral else (end_net - float(target.ships))

    return FullAttackResult(
        target_id=target_id,
        owns_at_end=owned,
        net_ships=end_net,
        friendly_prod_from_target=friendly_prod_from_target,
        enemy_prod_from_target=enemy_prod_from_target,
        capturing_sources=capturing_sources,
        new_reservations=new_reservations,
        no_enemy_reservations=no_enemy_reservations,
        neutral_capture_dist=neutral_capture_dist,
        no_enemy_capture_dist=no_enemy_capture_dist,
        min_net_ships=min_net_ships,
        ever_lost=ever_lost,
    )
