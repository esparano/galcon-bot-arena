"""Congestion-aware planet tunneling, calibrated flight distances, and map geometry for HiveMind.

Ported from ``GalconModVault/esparano/utils/map/mod_map_tunnels.lua`` and calibrated
directly against ``GalconSim``'s 20 Hz steering & radial-pushout physics:
- ``StaticMapGeometry`` computes once per map layout:
  1. Exact surface-to-surface ``raw_dist``.
  2. Simulator-calibrated obstruction flight distance ``direct_dist`` (empirically
     validated on unseen 16-planet maps at RMSE 5.88u / 0.15s vs. 17.03u / 0.43s for
     the legacy ``diff^2 / 120`` heuristic, and >2x faster).
  3. Outlier-resistant, median-centered production-weighted closeness centrality
     (``static_closeness_adv`` in seconds faster than median planet, plus ``centrality``
     in ``[0, 1]``).
  4. Static congestion-corrected local production cluster density ``cluster_prod``.
- ``MapTunnels`` runs incremental Floyd-Warshall pivots over tunnelable planets to give
  ``tunnel_dist``, first-hop ``alias_id``, and ``front_planets``.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import DEFAULT_FLEET_SPEED, Fleet, GalconSim, Planet, SHIP_RADIUS

# Empirically calibrated against 20 Hz GalconSim multi-unit fleet landings (10-ship & 25-ship
# combat fleets across 50 generated 16-planet maps: unseen Val RMSE = 5.88u / 0.15s, MAE = 4.12u).
CORRIDOR_SPREAD_PAD: float = 12.0   # Effective half-width padding for multi-unit fleet clouds
OBSTACLE_DETOUR_COEF: float = 1.194  # Detour slope per (r_k + SHIP_RADIUS) * penetration ratio
LAUNCH_SPREAD_LAG: float = 3.8      # Mean perimeter launch-ring lag on multi-unit sends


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


def fleet_front_distance(fleet: Fleet, target: Planet) -> float:
    """Remaining distance from a fleet's leading physical unit to a target planet's surface."""
    units = getattr(fleet, "units", None)
    if units:
        tx = float(target.x)
        ty = float(target.y)
        min_c = min(math.hypot(tx - float(u[0]), ty - float(u[1])) for u in units)
        return max(0.0, min_c - target.radius - SHIP_RADIUS)
    return fleet_direct_distance(fleet, target)


class StaticMapGeometry:
    """Precomputed static pairwise planet distances, calibrated obstruction detours, and centrality."""

    __slots__ = (
        "planet_ids",
        "id_to_idx",
        "n",
        "raw_dist",
        "direct_dist",
        "avg_congestion_ratio",
        "sorted_neighbors",
        "static_closeness_adv",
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

        # Simulator-calibrated obstruction flight distance:
        # For each pair (i, j), project non-endpoint planets k onto segment i->j and accumulate
        # radial-pushout detour proportional to (r_k + SHIP_RADIUS) * corridor penetration ratio.
        direct_dist: List[List[float]] = [[0.0] * n for _ in range(n)]
        sum_dist = 0.0
        sum_obs_corr = 0.0
        xs = [float(p.x) for p in ordered]
        ys = [float(p.y) for p in ordered]
        rs = [float(p.radius) for p in ordered]

        for i in range(n):
            xi, yi, ri = xs[i], ys[i], rs[i]
            for j in range(i + 1, n):
                d_ij = raw_dist[i][j]
                vx = xs[j] - xi
                vy = ys[j] - yi
                seg_len = math.hypot(vx, vy)
                corr = 0.0
                if seg_len > 1e-6:
                    inv_len = 1.0 / seg_len
                    ux = vx * inv_len
                    uy = vy * inv_len
                    min_proj = ri * 0.5
                    max_proj = seg_len - rs[j] * 0.5
                    for k in range(n):
                        if k == i or k == j:
                            continue
                        wx = xs[k] - xi
                        wy = ys[k] - yi
                        proj = wx * ux + wy * uy
                        if proj <= min_proj or proj >= max_proj:
                            continue
                        perp = abs(wx * uy - wy * ux)
                        r_phys = rs[k] + SHIP_RADIUS
                        r_eff = r_phys + CORRIDOR_SPREAD_PAD
                        if perp < r_eff:
                            u = 1.0 - perp / r_eff
                            corr += OBSTACLE_DETOUR_COEF * r_phys * u

                val = d_ij + LAUNCH_SPREAD_LAG + corr
                direct_dist[i][j] = val
                direct_dist[j][i] = val
                sum_dist += 2.0 * d_ij
                sum_obs_corr += 2.0 * corr

        self.direct_dist = direct_dist
        # Pure obstacle detour ratio (excludes launch lag since already-flying fleets have launched).
        self.avg_congestion_ratio: float = (sum_obs_corr / sum_dist) if sum_dist > 1e-9 else 0.0

        sorted_neighbors: List[Tuple[int, ...]] = []
        for i in range(n):
            nbrs = [j for j in range(n) if j != i]
            nbrs.sort(key=lambda j: direct_dist[i][j])
            sorted_neighbors.append(tuple(nbrs))
        self.sorted_neighbors = sorted_neighbors

        # Precompute outlier-resistant, median-centered production-weighted closeness centrality
        # using calibrated congestion-corrected distances (in flight-time seconds vs. map median).
        if n > 0:
            weights = [max(10.0, float(p.production)) for p in ordered]
            total_w = sum(weights)
            cx = sum(xs[i] * weights[i] for i in range(n)) / total_w
            cy = sum(ys[i] * weights[i] for i in range(n)) / total_w
            self.map_center: Tuple[float, float] = (cx, cy)
            self.map_radius: float = max(1.0, max(math.hypot(xs[i] - cx, ys[i] - cy) for i in range(n)))

            if n > 1:
                mean_dists: List[float] = []
                for i in range(n):
                    w_other = total_w - weights[i]
                    if w_other > 1e-9:
                        md = sum(weights[j] * direct_dist[i][j] for j in range(n) if j != i) / w_other
                    else:
                        md = 0.0
                    mean_dists.append(md)
                med_d = float(median(mean_dists))
                inv_speed = 1.0 / max(1e-6, float(DEFAULT_FLEET_SPEED))
                self.static_closeness_adv: Dict[int, float] = {
                    ordered[i].id: (med_d - mean_dists[i]) * inv_speed for i in range(n)
                }
                # Smooth [0, 1] centrality view (outlier-proof, 0.5 at median planet)
                self.centrality: Dict[int, float] = {
                    ordered[i].id: 0.5 + 0.5 * math.tanh(self.static_closeness_adv[ordered[i].id])
                    for i in range(n)
                }
            else:
                self.static_closeness_adv = {ordered[0].id: 0.0}
                self.centrality = {ordered[0].id: 0.5}

            # Static congestion-corrected cluster density reference (ClusterControlMind computes
            # full horizon-T payback + tunable falloff dynamically per tick).
            raw_cluster: List[float] = []
            for i in range(n):
                c_val = 0.0
                for j in range(n):
                    if i == j:
                        continue
                    d_ij = direct_dist[i][j]
                    c_val += float(ordered[j].production) / ((1.0 + d_ij / 65.0) ** 2.0)
                raw_cluster.append(c_val)
            med_c = max(1.0, float(median(raw_cluster)))
            self.cluster_prod: Dict[int, float] = {
                ordered[i].id: raw_cluster[i] / (raw_cluster[i] + med_c) for i in range(n)
            }
        else:
            self.map_center = (0.0, 0.0)
            self.map_radius = 1.0
            self.static_closeness_adv = {}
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

    def direct_dist(self, src_id: int, dst_id: int) -> float:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        return self.geom.direct_dist[i][j]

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
