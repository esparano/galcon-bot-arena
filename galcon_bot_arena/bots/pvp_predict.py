"""Phil Hassey's official Galcon 3 ``pvp-predict`` bot for ``GalconSim``.

Faithful Python port of ``sim/bot/bot.go`` (from ``philhassey/galconai``),
including the exact APS/turn-credit scheduler, send + mid-flight redirect loop,
tunnel Dijkstra routing over owned planets, 30s winner/concede strategy, and
team/region/FlagNoEnemyTarget checks.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Tuple, Union

from galcon_bot_arena.sim import GalconSim, Order, RedirOrder, SendOrder

PVP_PREDICT_1APS_VERSION = "G3 pvp-predict (1 APS)"
PVP_PREDICT_4APS_VERSION = "G3 pvp-predict (4 APS)"

_INITIAL_DELAY = 0.5
_DEFAULT_APS = 1.0
_MAX_TURNS_PER_SECOND = 4.0
_SEND_MINIMUM = 5.0
_REDIRECT_ENEMY_WEIGHT = 1.0
_PREDICT_ENEMY_WEIGHT = 0.75
_WINNER_MINIMUM = 10.0
_WINNER_SEND_PERCENT = 65.0
_FLAG_NO_ENEMY_TARGET = 1 << 11  # 2048


class _WorkingPlanet:
    __slots__ = ("id", "owner", "ships", "x", "y", "production", "radius", "region", "flags")

    def __init__(
        self,
        id: int,
        owner: int,
        ships: float,
        x: float,
        y: float,
        production: float,
        radius: float,
        region: float = 0.0,
        flags: int = 0,
    ) -> None:
        self.id = int(id)
        self.owner = int(owner)
        self.ships = float(ships)
        self.x = float(x)
        self.y = float(y)
        self.production = float(production)
        self.radius = float(radius)
        self.region = float(region)
        self.flags = int(flags)


class _WorkingFleet:
    __slots__ = ("id", "owner", "ships", "x", "y", "source", "target", "radius", "region")

    def __init__(
        self,
        id: int,
        owner: int,
        ships: float,
        x: float,
        y: float,
        source: int,
        target: int,
        radius: float,
        region: float = 0.0,
    ) -> None:
        self.id = int(id)
        self.owner = int(owner)
        self.ships = float(ships)
        self.x = float(x)
        self.y = float(y)
        self.source = int(source)
        self.target = int(target)
        self.radius = float(radius)
        self.region = float(region)


def _gap(a: Union[_WorkingPlanet, _WorkingFleet], b: Union[_WorkingPlanet, _WorkingFleet]) -> float:
    return max(0.0, math.hypot(a.x - b.x, a.y - b.y) - a.radius - b.radius)


def _value(planet: _WorkingPlanet, travel: float, enemy_weight: float) -> float:
    v = planet.production * 0.5 - travel * 0.25
    if planet.owner == 0:
        return v - planet.ships * 5.0
    return v + planet.production * 0.1 - planet.ships * enemy_weight


class _Brain:
    """Stateless reasoning helpers operating on a mutable working world snapshot."""

    def __init__(
        self,
        planets: Dict[int, _WorkingPlanet],
        fleets: Dict[int, _WorkingFleet],
        user: int,
        unit_v: float,
        player_team: Any = None,
        planet_teams: Any = None,
        extra_owner_teams: Optional[Dict[int, int]] = None,
    ) -> None:
        self.planets = planets
        self.fleets = fleets
        self.user = int(user)
        self.unit_v = float(unit_v) if unit_v > 0.0 else 40.0
        self._owner_teams: Dict[int, int] = {0: 0}
        self._planet_teams: Dict[int, int] = {}

        if extra_owner_teams:
            for oid, tid in extra_owner_teams.items():
                if oid != 0:
                    self._owner_teams[int(oid)] = int(tid)

        if isinstance(planet_teams, Mapping):
            for pid, tid in planet_teams.items():
                pid_i = int(pid)
                p = planets.get(pid_i)
                if p is None or p.owner == 0:
                    continue
                tid_i = int(tid)
                self._planet_teams[pid_i] = tid_i
                self._owner_teams.setdefault(p.owner, tid_i)

        if isinstance(player_team, Mapping):
            for oid, tid in player_team.items():
                oid_i = int(oid)
                self._owner_teams[oid_i] = 0 if oid_i == 0 else int(tid)
        self._player_team_fn = player_team if callable(player_team) else None

    def team_of_owner(self, owner: int) -> int:
        if owner == 0:
            return 0
        if owner in self._owner_teams:
            return self._owner_teams[owner]
        if self._player_team_fn is not None:
            t = int(self._player_team_fn(owner))
            self._owner_teams[owner] = t
            return t
        return owner

    def team_of_planet(self, planet: _WorkingPlanet) -> int:
        if planet.owner == 0:
            return 0
        orig = self.planets.get(planet.id)
        if planet.id in self._planet_teams and orig is not None and planet.owner == orig.owner:
            return self._planet_teams[planet.id]
        return self.team_of_owner(planet.owner)

    def target_ok(self, planet: _WorkingPlanet, source: Union[_WorkingPlanet, _WorkingFleet]) -> bool:
        return (
            planet.region == source.region
            and self.team_of_planet(planet) != self.team_of_owner(self.user)
            and (planet.flags & _FLAG_NO_ENEMY_TARGET) == 0
        )

    def prep(self, full: bool) -> Dict[int, _WorkingPlanet]:
        w: Dict[int, _WorkingPlanet] = {
            pid: _WorkingPlanet(
                id=p.id,
                owner=p.owner,
                ships=p.ships,
                x=p.x,
                y=p.y,
                production=p.production,
                radius=p.radius,
                region=p.region,
                flags=p.flags,
            )
            for pid, p in self.planets.items()
        }
        if not full:
            return w

        ours = self.team_of_owner(self.user)
        sorted_fleet_ids = sorted(self.fleets.keys())
        sorted_planet_ids = sorted(w.keys())

        # Project friendly fleets onto non-friendly targets.
        for fid in sorted_fleet_ids:
            f = self.fleets[fid]
            if self.team_of_owner(f.owner) != ours:
                continue
            p = w.get(f.target)
            if p is None or self.team_of_planet(p) == ours:
                continue
            p.ships -= f.ships
            if p.ships < 0.0:
                p.owner = f.owner
                p.ships = -p.ships

        # Project enemy fleets onto the nearest planet ahead of their heading in the same region.
        for fid in sorted_fleet_ids:
            f = self.fleets[fid]
            fleet_team = self.team_of_owner(f.owner)
            to = self.planets.get(f.target)
            if fleet_team == 0 or fleet_team == ours or to is None:
                continue
            dx = to.x - f.x
            dy = to.y - f.y
            landing: Optional[_WorkingPlanet] = None
            best = 1e30
            for pid in sorted_planet_ids:
                p = w[pid]
                if p.region != f.region or (p.x - f.x) * dx + (p.y - f.y) * dy < 0.0:
                    continue
                d = math.hypot(f.x - p.x, f.y - p.y)
                if landing is None or d < best or (d == best and p.id < landing.id):
                    best = d
                    landing = p
            if landing is None or self.planets[landing.id].owner == 0:
                continue
            if self.team_of_planet(landing) == fleet_team:
                landing.ships += f.ships
            else:
                landing.ships -= f.ships
                if landing.ships < 0.0:
                    landing.owner = f.owner
                    landing.ships = -landing.ships

        return w

    def tunnel(
        self,
        w: Dict[int, _WorkingPlanet],
        source: Union[_WorkingPlanet, _WorkingFleet],
        target: _WorkingPlanet,
        *,
        is_fleet: bool,
    ) -> Tuple[float, int]:
        if not is_fleet and source.id == target.id:
            return 0.0, target.id

        ours = self.team_of_owner(self.user)
        excluded = source.source if is_fleet else None
        src_planet_id = None if is_fleet else source.id

        node_items: List[Union[_WorkingPlanet, _WorkingFleet]] = [source]
        node_keys: List[Tuple[int, int]] = [(1 if is_fleet else 0, source.id)]

        for pid in sorted(w.keys()):
            p = w[pid]
            if self.team_of_planet(p) == ours and pid != src_planet_id and pid != target.id and pid != excluded:
                node_items.append(p)
                node_keys.append((0, pid))

        target_idx = len(node_items)
        node_items.append(target)
        node_keys.append((0, target.id))

        n_nodes = len(node_items)
        open_set = {0}
        closed = [False] * n_nodes
        previous = [-1] * n_nodes
        cost = [math.inf] * n_nodes
        cost[0] = 0.0

        while open_set:
            current = -1
            best_c = math.inf
            best_k = (2, 0)
            for idx in open_set:
                c = cost[idx]
                k = node_keys[idx]
                if current == -1 or c < best_c or (c == best_c and k < best_k):
                    current = idx
                    best_c = c
                    best_k = k

            if current == target_idx:
                hop = target_idx
                while previous[hop] != 0:
                    hop = previous[hop]
                return cost[current] / self.unit_v, node_items[hop].id

            open_set.remove(current)
            closed[current] = True
            cur_item = node_items[current]
            cur_cost = cost[current]
            cur_key = node_keys[current]

            for nxt in range(n_nodes):
                if nxt == current or closed[nxt]:
                    continue
                nxt_cost = cur_cost + _gap(cur_item, node_items[nxt])
                old = cost[nxt]
                if old < math.inf:
                    if nxt_cost > old:
                        continue
                    if nxt_cost == old and previous[nxt] != -1 and cur_key >= node_keys[previous[nxt]]:
                        continue
                previous[nxt] = current
                cost[nxt] = nxt_cost
                open_set.add(nxt)

        return _gap(source, target) / self.unit_v, target.id

    def winner(self) -> Tuple[int, int, float, bool]:
        w = self.prep(True)
        source: Optional[_WorkingPlanet] = None
        for pid in sorted(w.keys()):
            p = w[pid]
            if (
                p.owner == self.user
                and self.planets[pid].owner == self.user
                and p.ships >= _WINNER_MINIMUM
            ):
                if source is None or p.ships > source.ships or (p.ships == source.ships and p.id < source.id):
                    source = p

        if source is None:
            return 0, 0, 0.0, True

        target: Optional[_WorkingPlanet] = None
        best = 0.0
        for pid in sorted(w.keys()):
            p = w[pid]
            if not self.target_ok(p, source) or p.owner == 0:
                continue
            eta, _ = self.tunnel(w, source, p, is_fleet=False)
            v = _value(p, eta * self.unit_v, _PREDICT_ENEMY_WEIGHT)
            if target is None or v > best or (v == best and p.id < target.id):
                target = p
                best = v

        if target is None:
            return 0, 0, 0.0, True

        _, hop = self.tunnel(w, source, target, is_fleet=False)
        return source.id, hop, _WINNER_SEND_PERCENT, True

    def strategy(self, elapsed: float) -> Tuple[int, int, float, bool]:
        ours = self.team_of_owner(self.user)
        if elapsed + 1e-9 < 30.0 or ours == 0:
            return 0, 0, 0.0, False

        ships: Dict[int, float] = {}
        planets_cnt: Dict[int, int] = {}
        for p in self.planets.values():
            t = self.team_of_planet(p)
            if t != 0:
                ships[t] = ships.get(t, 0.0) + p.ships
                planets_cnt[t] = planets_cnt.get(t, 0) + 1
        for f in self.fleets.values():
            t = self.team_of_owner(f.owner)
            if t != 0:
                ships[t] = ships.get(t, 0.0) + f.ships

        others = 0.0
        least = 1e30
        for t, s in ships.items():
            if t != ours:
                others += s
                if s < least:
                    least = s

        if least == 1e30:
            return 0, 0, 0.0, False
        if ships.get(ours, 0.0) >= others * 2.0:
            return self.winner()
        if planets_cnt.get(ours, 0) == 0 and ships.get(ours, 0.0) <= least * 0.5:
            return 0, 0, 0.0, True
        return 0, 0, 0.0, False

    def predict(self, elapsed: float) -> Tuple[int, int, float]:
        from_id, hop_id, pct, handled = self.strategy(elapsed)
        if handled:
            return from_id, hop_id, pct

        w = self.prep(False)
        ours = self.team_of_owner(self.user)
        threats: Dict[int, float] = {}
        for f in self.fleets.values():
            fleet_team = self.team_of_owner(f.owner)
            t = w.get(f.target)
            if fleet_team != 0 and fleet_team != ours and t is not None and self.team_of_planet(t) == ours:
                threats[t.id] = threats.get(t.id, 0.0) + f.ships

        best = -1e30
        available = 0.0
        source: Optional[_WorkingPlanet] = None
        target: Optional[_WorkingPlanet] = None
        sorted_pids = sorted(w.keys())

        for fid in sorted_pids:
            frm = w[fid]
            movable = frm.ships - threats.get(frm.id, 0.0)
            if frm.owner != self.user or movable < _SEND_MINIMUM:
                continue
            for gid in sorted_pids:
                goal = w[gid]
                if not self.target_ok(goal, frm) or (goal.owner == 0 and movable <= goal.ships):
                    continue
                eta, _ = self.tunnel(w, frm, goal, is_fleet=False)
                score = _value(goal, eta * self.unit_v, _PREDICT_ENEMY_WEIGHT)
                if (
                    source is None
                    or score > best
                    or (
                        score == best
                        and (goal.id < target.id or (goal.id == target.id and frm.id < source.id))  # type: ignore[union-attr]
                    )
                ):
                    best = score
                    available = movable
                    source = frm
                    target = goal

        if source is None or target is None:
            return 0, 0, 0.0

        _, hop = self.tunnel(w, source, target, is_fleet=False)
        return source.id, hop, available / max(source.ships, 1.0) * 100.0

    def redirect_target(self, fleet: _WorkingFleet) -> int:
        w = self.prep(False)
        target: Optional[_WorkingPlanet] = None
        best = 0.0
        for pid in sorted(w.keys()):
            p = w[pid]
            if not self.target_ok(p, fleet) or (p.owner == 0 and fleet.ships <= p.ships):
                continue
            eta, _ = self.tunnel(w, fleet, p, is_fleet=True)
            v = _value(p, eta * self.unit_v, _REDIRECT_ENEMY_WEIGHT)
            if target is None or v > best or (v == best and p.id < target.id):
                target = p
                best = v

        if target is None:
            return 0

        _, hop = self.tunnel(w, fleet, target, is_fleet=True)
        return hop


class PVPPredictBot:
    """Galcon 3's official ``pvp-predict`` heuristic bot ported from ``sim/bot/bot.go``."""

    def __init__(
        self,
        actions_per_second: float = _DEFAULT_APS,
        initial_delay: float = _INITIAL_DELAY,
        max_turns_per_second: float = _MAX_TURNS_PER_SECOND,
        seed: int = 0,
    ) -> None:
        aps = float(actions_per_second)
        self.actions_per_second: float = aps if aps > 0.0 else _DEFAULT_APS
        self.initial_delay: float = float(initial_delay)
        self.max_turns_per_second: float = max(1e-9, float(max_turns_per_second))
        self._seed: int = int(seed)
        self._rng = random.Random(self._seed)
        self._next: float = self.initial_delay
        self._credit: float = 0.0

    def reset(self) -> None:
        self._rng = random.Random(self._seed)
        self._next = self.initial_delay
        self._credit = 0.0

    def _turn(self, sim: GalconSim, player: int, actions: int, elapsed: float) -> List[Order]:
        extra_owner_teams: Dict[int, int] = {}
        planets: Dict[int, _WorkingPlanet] = {}
        for pid, p in sim.planets.items():
            team_attr = getattr(p, "team", None)
            if team_attr is not None and p.owner != 0:
                extra_owner_teams.setdefault(int(p.owner), int(team_attr))
            planets[int(pid)] = _WorkingPlanet(
                id=p.id,
                owner=p.owner,
                ships=p.ships,
                x=p.x,
                y=p.y,
                production=p.production,
                radius=p.radius,
                region=float(getattr(p, "region", 0.0)),
                flags=int(getattr(p, "flags", 0)),
            )

        fleets: Dict[int, _WorkingFleet] = {}
        for fid, f in sim.fleets.items():
            team_attr = getattr(f, "team", None)
            if team_attr is not None and f.owner != 0:
                extra_owner_teams.setdefault(int(f.owner), int(team_attr))
            fleets[int(fid)] = _WorkingFleet(
                id=f.id,
                owner=f.owner,
                ships=f.ships,
                x=f.x,
                y=f.y,
                source=f.source,
                target=f.target,
                radius=float(getattr(f, "radius", 6.0)),
                region=float(getattr(f, "region", 0.0)),
            )

        # Snapshot player's fleets BEFORE sends, matching bot.go lines 74-79.
        player_fleet_ids = sorted(fid for fid, f in fleets.items() if f.owner == player)

        unit_v = float(getattr(sim, "fleet_speed", 40.0))
        player_team = getattr(sim, "player_team", None)
        planet_teams = getattr(sim, "planet_teams", None)
        brain = _Brain(
            planets=planets,
            fleets=fleets,
            user=player,
            unit_v=unit_v,
            player_team=player_team,
            planet_teams=planet_teams,
            extra_owner_teams=extra_owner_teams,
        )

        orders: List[Order] = []
        synth_fid = max(fleets.keys(), default=0) + 1

        while actions > 0:
            from_id, hop_id, percent = brain.predict(elapsed)
            if from_id == 0 or hop_id == 0:
                break
            actions -= 1
            src = planets.get(from_id)
            dst = planets.get(hop_id)
            if src is None or dst is None or src.owner != player or src.id == dst.id:
                continue
            if not brain.target_ok(dst, src) and brain.team_of_planet(dst) != brain.team_of_owner(player):
                continue
            pct = max(1, min(100, int(round(percent))))
            send_ships = min(src.ships, src.ships * (pct / 100.0))
            if send_ships < 1.0 - 1e-9:
                continue
            orders.append(SendOrder(src_id=from_id, dst_id=hop_id, percent=pct))
            src.ships = max(0.0, src.ships - send_ships)
            fleets[synth_fid] = _WorkingFleet(
                id=synth_fid,
                owner=player,
                ships=send_ships,
                x=src.x,
                y=src.y,
                source=from_id,
                target=hop_id,
                radius=6.0,
                region=src.region,
            )
            synth_fid += 1

        if actions > 0 and getattr(sim, "allow_redirect", True) and player_fleet_ids:
            self._rng.shuffle(player_fleet_ids)
            for fid in player_fleet_ids:
                if actions <= 0:
                    break
                f = fleets.get(fid)
                if f is None:
                    continue
                to = brain.redirect_target(f)
                if to == 0 or to == f.target:
                    continue
                orders.append(RedirOrder(fleet_id=fid, dst_id=to))
                f.target = to
                actions -= 1

        return orders

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if getattr(sim, "done", False) or getattr(sim, "decided", False):
            return []

        elapsed = float(sim.tick) * float(sim.tick_dt)
        if elapsed + 1e-9 < self._next:
            return []

        aps = self.actions_per_second
        turns = min(aps, self.max_turns_per_second)
        self._credit += aps / turns
        actions = int(self._credit + 1e-9)
        self._credit -= float(actions)

        orders = self._turn(sim, player, max(actions, 1), elapsed)

        self._next += 1.0 / turns
        if self._next < elapsed:
            self._next = elapsed + 1.0 / turns

        return orders
