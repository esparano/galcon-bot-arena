"""HiveMind v1: modular tactical Galcon bot powered by tunneling & FullAttackSimulation.

Architecture ported and extended from ``GalconModVault/esparano/bots/bot_hivemind``:
- ``StaticMapGeometry`` & ``MapTunnels`` (``tunnels.py``): cached congestion-aware
  shortest-path tunneling and front-planet classification.
- ``PlanetTimeline`` & ``simulate_full_attack`` (``future.py``): exact arrival-sorted
  incoming fleet timelines and all-out mutual attack simulations with ship reservations.
- Modular Minds (``minds.py``): ``DefendMind``, ``ExpandMind``, ``AttackMind``,
  ``FeedFrontMind``, and ``RedirectMind``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from galcon_bot_arena.sim import GalconSim, Order

from .future import ShipReservations, build_planet_timelines
from .minds import AttackMind, DefendMind, ExpandMind, FeedFrontMind, HiveContext, RedirectMind
from .tunnels import MapTunnels, StaticMapGeometry


class HiveMindBot:
    """Modular Python HiveMind bot implementing the ``GalconBot`` protocol."""

    def __init__(self) -> None:
        self._geom: Optional[StaticMapGeometry] = None
        self._geom_sig: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
        self._defend = DefendMind()
        self._expand = ExpandMind()
        self._attack = AttackMind()
        self._feed = FeedFrontMind()
        self._redirect = RedirectMind()

    def reset(self) -> None:
        self._geom = None
        self._geom_sig = None

    def _get_geometry(self, sim: GalconSim) -> StaticMapGeometry:
        # Lightweight signature of planet positions/radii to detect a new map even if reset() wasn't called.
        sig = tuple(
            (p.id, int(round(p.x * 10)), int(round(p.y * 10)), int(round(p.production)))
            for p in sorted(sim.planets.values(), key=lambda x: x.id)
        )
        if self._geom is None or self._geom_sig != sig:
            self._geom = StaticMapGeometry(list(sim.planets.values()))
            self._geom_sig = sig
        return self._geom

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if player not in (1, 2) or not sim.planets:
            return []
        opp = 2 if player == 1 else 1

        has_my_planets = any(p.owner == player for p in sim.planets.values())
        has_my_fleets = any(fl.owner == player and fl.ships > 0.0 for fl in sim.fleets.values())
        if not has_my_planets and not (sim.allow_redirect and has_my_fleets):
            return []

        geom = self._get_geometry(sim)
        non_neutral_ids = [p.id for p in sim.planets.values() if p.owner != 0]
        tunnels = MapTunnels(geom, tunnelable_ids=non_neutral_ids)
        timelines = build_planet_timelines(sim, player)

        live_ships: Dict[int, float] = {
            p.id: float(p.ships) for p in sim.planets.values() if p.owner == player
        }
        fronts = tunnels.front_planets(sim, player)
        enemy_fronts = tunnels.front_planets(sim, opp)

        ctx = HiveContext(
            sim=sim,
            player=player,
            opp=opp,
            tunnels=tunnels,
            timelines=timelines,
            reservations=ShipReservations(),
            live_ships=live_ships,
            front_ids={p.id for p in fronts},
            enemy_front_ids={p.id for p in enemy_fronts},
        )

        # 1. Defense first: reserve threatened garrisons and dispatch timed reinforcements.
        self._defend.run(ctx)

        # 2. Full-Attack-Safe expansion + opportunistic neutral sniping.
        self._expand.run(ctx)

        # 3. Front-line attacks, weak-target captures, and coordinated pushes.
        self._attack.run(ctx)

        # 4. Rear-to-front tunnel feeding (and compute forward aliases for in-flight redirects).
        forward_targets = self._feed.compute_forward_targets(ctx)
        self._feed.run(ctx, forward_targets)

        # 5. Mid-flight redirects (emergency defense, abandon neutral traps, forward-tunnel, anti-overkill).
        self._redirect.run(ctx, forward_targets)

        return ctx.orders
