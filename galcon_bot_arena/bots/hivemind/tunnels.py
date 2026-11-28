"""Congestion-aware planet tunneling and front-planet classification for HiveMind.

Ported and streamlined from ``GalconModVault/esparano/utils/map/mod_map_tunnels.lua``.
Caches static pairwise planet distances and congestion corrections per map layout so
per-tick tunnel updates run in sub-millisecond time.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import Fleet, GalconSim, Planet, SHIP_RADIUS


def edge_distance(src: Planet, dst: Planet) -> float:
    """Surface-to-surface flight distance between two planets."""
    if src.id == dst.id:
        return 0.0
    raw = math.hypot(dst.x - src.x, dst.y - src.y)
    return max(0.0, raw - src.radius - dst.radius - 2.0 * SHIP_RADIUS)


def fleet_direct_distance(fleet: Fleet, target: Planet) -> float:
    """Direct remaining flight distance from a fleet centroid to a target planet."""
    raw = math.hypot(target.x - fleet.x, target.y - fleet.y)
    return max(0.0, raw - target.radius - SHIP_RADIUS)


class StaticMapGeometry:
    """Precomputed static pairwise planet distances and congestion corrections."""

    __slots__ = (
        "planet_ids",
        "id_to_idx",
        "n",
        "raw_dist",
        "direct_dist",
        "avg_congestion_ratio",
        "sorted_neighbors",
        "centrality",
        "cluster_prod",
        "map_center",
        "map_radius",
    )

    def __init__(self, planets: Sequence[Planet]) -> None:
        ordered = sorted(planets, key=lambda p: p.id)
        self.planet_ids: Tuple[int, ...] = tuple(p.id for p in ordered)
        self.id_to_idx: Dict[int, int] = {pid: i for i, pid in enumerate(self.planet_ids)}
        n = len(ordered)
        self.n: int = n

        raw_dist: List[List[float]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            pi = ordered[i]
            for j in range(i + 1, n):
                d = edge_distance(pi, ordered[j])
                raw_dist[i][j] = d
                raw_dist[j][i] = d
        self.raw_dist = raw_dist

        # Quadratic congestion penalty for planets obstructing a direct path (from mod_map_tunnels.lua).
        direct_dist: List[List[float]] = [[0.0] * n for _ in range(n)]
        sum_dist = 0.0
        sum_corr = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                d_ij = raw_dist[i][j]
                corr = 0.0
                for k in range(n):
                    if k == i or k == j:
                        continue
                    diff = d_ij - (raw_dist[i][k] + raw_dist[k][j])
                    if diff > 0.0:
                        corr += (diff * diff) / 120.0
                val = d_ij + corr
                direct_dist[i][j] = val
                direct_dist[j][i] = val
                sum_dist += 2.0 * d_ij
                sum_corr += 2.0 * corr

        self.direct_dist = direct_dist
        self.avg_congestion_ratio: float = (sum_corr / sum_dist) if sum_dist > 1e-9 else 0.0

        sorted_neighbors: List[Tuple[int, ...]] = []
        for i in range(n):
            nbrs = [j for j in range(n) if j != i]
            nbrs.sort(key=lambda j: raw_dist[i][j])
            sorted_neighbors.append(tuple(nbrs))
        self.sorted_neighbors = sorted_neighbors

        # Precompute spatial centrality (0 = corner/edge, 1 = map center of mass)
        # and local production cluster density for CenterControlMind & ClusterControlMind.
        if n > 0:
            total_w = sum(max(10.0, float(p.production)) for p in ordered)
            cx = sum(p.x * max(10.0, float(p.production)) for p in ordered) / total_w
            cy = sum(p.y * max(10.0, float(p.production)) for p in ordered) / total_w
            self.map_center: Tuple[float, float] = (cx, cy)
            dists_from_center = [math.hypot(p.x - cx, p.y - cy) for p in ordered]
            max_r = max(1.0, max(dists_from_center))
            self.map_radius: float = max_r
            self.centrality: Dict[int, float] = {
                ordered[i].id: max(0.0, 1.0 - dists_from_center[i] / max_r) for i in range(n)
            }

            raw_cluster: List[float] = []
            for i in range(n):
                c_val = 0.0
                for j in range(n):
                    if i == j:
                        continue
                    d_ij = raw_dist[i][j]
                    c_val += float(ordered[j].production) / ((1.0 + d_ij / 75.0) ** 1.5)
                raw_cluster.append(c_val)
            max_c = max(1.0, max(raw_cluster))
            self.cluster_prod: Dict[int, float] = {
                ordered[i].id: raw_cluster[i] / max_c for i in range(n)
            }
        else:
            self.map_center = (0.0, 0.0)
            self.map_radius = 1.0
            self.centrality = {}
            self.cluster_prod = {}


class MapTunnels:
    """Dynamic shortest-path tunnel graph over non-neutral (and planned-capture) planets."""

    __slots__ = ("geom", "tunnelable", "tunnel_dist", "alias_idx")

    def __init__(self, geom: StaticMapGeometry, tunnelable_ids: Optional[Iterable[int]] = None) -> None:
        self.geom = geom
        n = geom.n
        self.tunnelable: List[bool] = [False] * n
        self.tunnel_dist: List[List[float]] = [row[:] for row in geom.direct_dist]
        self.alias_idx: List[List[int]] = [list(range(n)) for _ in range(n)]
        if tunnelable_ids is not None:
            for pid in tunnelable_ids:
                self.set_tunnelable(pid)

    def copy(self) -> "MapTunnels":
        clone = MapTunnels.__new__(MapTunnels)
        clone.geom = self.geom
        clone.tunnelable = self.tunnelable[:]
        clone.tunnel_dist = [row[:] for row in self.tunnel_dist]
        clone.alias_idx = [row[:] for row in self.alias_idx]
        return clone

    def is_tunnelable(self, planet_id: int) -> bool:
        idx = self.geom.id_to_idx.get(planet_id)
        return False if idx is None else self.tunnelable[idx]

    def set_tunnelable(self, planet_id: int) -> None:
        idx = self.geom.id_to_idx.get(planet_id)
        if idx is None or self.tunnelable[idx]:
            return
        self.tunnelable[idx] = True
        self._relax_via(idx)

    def _relax_via(self, k: int) -> None:
        """One Floyd-Warshall pivot step through planet index ``k``."""
        n = self.geom.n
        td = self.tunnel_dist
        al = self.alias_idx
        row_k = td[k]
        for i in range(n):
            dik = td[i][k]
            row_i = td[i]
            al_i = al[i]
            al_ik = al_i[k]
            for j in range(i + 1, n):
                cand = dik + row_k[j]
                if cand < row_i[j] - 1e-5:
                    row_i[j] = cand
                    td[j][i] = cand
                    al_i[j] = al_ik
                    al[j][i] = al[j][k]

    def dist(self, src_id: int, dst_id: int) -> float:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        return self.tunnel_dist[i][j]

    def raw_dist(self, src_id: int, dst_id: int) -> float:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        return self.geom.raw_dist[i][j]

    def alias_id(self, src_id: int, dst_id: int) -> int:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        return self.geom.planet_ids[self.alias_idx[i][j]]

    def fleet_direct_dist(self, fleet: Fleet, target: Planet) -> float:
        return (1.0 + self.geom.avg_congestion_ratio) * fleet_direct_distance(fleet, target)

    def fleet_tunnel_dist(self, fleet: Fleet, target: Planet, sim: GalconSim) -> float:
        best = self.fleet_direct_dist(fleet, target)
        t_idx = self.geom.id_to_idx[target.id]
        td_t = self.tunnel_dist[t_idx]
        mul = 1.0 + self.geom.avg_congestion_ratio
        for k, is_tun in enumerate(self.tunnelable):
            if not is_tun:
                continue
            p = sim.planets[self.geom.planet_ids[k]]
            d = mul * fleet_direct_distance(fleet, p) + td_t[k]
            if d < best:
                best = d
        return best

    def front_planets(
        self,
        sim: GalconSim,
        player: int,
        friendly_planned: Optional[Set[int]] = None,
        enemy_planned: Optional[Set[int]] = None,
    ) -> List[Planet]:
        """Owned (or planned) planets whose tunnel alias to at least one enemy is not friendly."""
        opp = 2 if player == 1 else 1
        f_plan = friendly_planned or set()
        e_plan = enemy_planned or set()

        friendly_ids = [
            pid for pid in self.geom.planet_ids if sim.planets[pid].owner == player or pid in f_plan
        ]
        enemy_ids = [
            pid for pid in self.geom.planet_ids if sim.planets[pid].owner == opp or pid in e_plan
        ]
        if not friendly_ids or not enemy_ids:
            return []

        friendly_set = set(friendly_ids)
        fronts: List[Planet] = []
        id_to_idx = self.geom.id_to_idx
        pids = self.geom.planet_ids
        al = self.alias_idx
        for fid in friendly_ids:
            fi = id_to_idx[fid]
            al_f = al[fi]
            is_front = False
            for eid in enemy_ids:
                a_id = pids[al_f[id_to_idx[eid]]]
                if a_id not in friendly_set:
                    is_front = True
                    break
            if is_front:
                fronts.append(sim.planets[fid])
        return fronts
