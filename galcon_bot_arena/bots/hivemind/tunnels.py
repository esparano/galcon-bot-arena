"""Congestion-aware planet tunneling, directed fleet-size-aware flight distances, and map geometry.

Ported from ``GalconModVault/esparano/utils/map/mod_map_tunnels.lua`` and calibrated
directly against ``GalconSim``'s 20 Hz multi-unit steering & radial-pushout physics
across the full 1..100 ship combat range:
- ``StaticMapGeometry`` computes once per map layout:
  1. Exact surface-to-surface ``raw_dist``.
  2. Directed (asymmetric ``t``-weighted) corridor obstacle descriptors ``corridor_obs[i][j]``
     and nominal combat-fleet ``direct_dist[i][j]``, plus ``O(1)`` fleet-size-aware
     ``fleet_direct_dist(src_id, dst_id, ships)`` (validated on 2,493 unseen directed
     flights across 5..100 ships at RMSE 5.34u / 0.13s, MAE 3.52u / 0.09s; 1..100 ships
     RMSE 7.16u, MAE 3.80u, bias -0.01u).
  3. Outlier-resistant, median-centered production-weighted closeness centrality
     (``static_closeness_adv`` in seconds faster than median planet, plus ``centrality``
     in ``[0, 1]``).
  4. Static congestion-corrected local production cluster density ``cluster_prod``.
- ``MapTunnels`` runs directed incremental Floyd-Warshall pivots over tunnelable planets
  to give ``tunnel_dist``, first-hop ``alias_id``, fleet-size-aware ``dist_for_ships``,
  and ``front_planets``.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from statistics import median
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import (
    DEFAULT_FLEET_SPEED,
    Fleet,
    GalconSim,
    Planet,
    SHIP_RADIUS,
    SPAWN_AREA_RADIUS,
)
from galcon_bot_arena.sim.sim import SHIP_TURN_RATE

# Empirically calibrated against 20 Hz GalconSim (G2 sys_loop parity) multi-unit flights across
# 1..100 ships, varying planet radii (14..30) and impact parameters / longitudinal placements (t in 0.2..0.8):
# Unseen validation (2,493 directed flights, 5..100 ships): RMSE = 5.34u (0.13s), MAE = 3.52u (0.09s).
SIZE_LAG_SU: float = 0.15          # Spawn-disc & separation lag slope per sqrt(U - 1)
SIZE_LAG_RSRC: float = 16.4        # Small-source-radius lag term (16.4 / r_src) * sqrt(U - 1)
SIZE_PAD_SU: float = 3.51          # Effective cloud corridor half-width per sqrt(U - 1)
ASYM_DETOUR_COEF: float = 1.048    # Detour slope per (r_k + SHIP_RADIUS) * penetration ratio
ASYM_T_SLOPE: float = 0.763        # Longitudinal asymmetry: obstacles near target hurt more than near source
SMALL_PEAK_COEF: float = 1.41      # Small-fleet (1-4 unit) dead-center antipode stagnation peak
SMALL_PEAK_DECAY: float = 4.17     # Exponential decay (in physical units) of dead-center stagnation peak
NOMINAL_COMBAT_SHIPS: float = 20.0 # Representative fleet size for static graph direct_dist[i][j]
MAX_CORRIDOR_PAD: float = 36.0     # Pre-filter pad covering fleets up to ~100 physical units

# Calibrated asymmetric 5-slice bell-flux landing spread for mid-flight fleets
# (fitted on 586 mid-flight landings in G2-aligned GalconSim: q10 MAE 0.112s, q50 0.096s, q90 0.277s):
FLEET_SPREAD_CENTER_SHIFT: float = 0.14  # Median shift in units of (fleet.radius / speed)
FLEET_SPREAD_FRONT_R: float = 1.96       # Front half-spread slope vs (fleet.radius / speed)
FLEET_SPREAD_FRONT_OBS: float = 0.87     # Front spread widening from obstacle detour (obs_dt)
FLEET_SPREAD_TAIL_R: float = 2.01        # Tail half-spread slope vs (fleet.radius / speed)
FLEET_SPREAD_TAIL_OBS: float = 1.98      # Right-skewed tail stretching from obstacle detour (obs_dt)

# Backwards-compatible constants retained for external callers/tests
CORRIDOR_SPREAD_PAD: float = 12.0
OBSTACLE_DETOUR_COEF: float = ASYM_DETOUR_COEF
LAUNCH_SPREAD_LAG: float = 3.8


def effective_physical_units(ships: float) -> int:
    """Approximate unthrottled Galcon 2 physical unit count ``min(N, sqrt(17*N))`` for ``ships``."""
    s = float(ships)
    if s <= 1.5:
        return 1
    return max(1, min(int(s), int(math.sqrt(17.0 * s))))


def _eval_directed_flight_dist(
    raw_d: float,
    r_src: float,
    obs_list: Tuple[Tuple[float, float, float], ...],
    ships: float,
) -> float:
    """Evaluate calibrated directed flight distance for a fleet of ``ships`` ships."""
    u = effective_physical_units(ships)
    if u <= 1:
        lag = 0.0
        pad = 0.0
        small_w = 1.0
    else:
        su = math.sqrt(float(u) - 1.0)
        lag = (SIZE_LAG_SU + SIZE_LAG_RSRC / max(10.0, r_src)) * su
        pad = SIZE_PAD_SU * su
        small_w = math.exp(-(float(u) - 1.0) / SMALL_PEAK_DECAY) if u <= 14 else 0.0

    if not obs_list:
        return raw_d + lag

    det = 0.0
    for r_phys, perp, t_mult in obs_list:
        r_eff = r_phys + pad
        if perp < r_eff:
            det += ASYM_DETOUR_COEF * r_phys * (1.0 - perp / r_eff) * t_mult
        if small_w > 1e-3 and perp < r_phys:
            pen0 = 1.0 - perp / r_phys
            det += SMALL_PEAK_COEF * small_w * r_phys * (pen0 * pen0 * pen0)
    return raw_d + lag + det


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


def fleet_obstruction_detour(
    fleet: Fleet,
    target: Planet,
    planets: Iterable[Planet],
) -> float:
    """Calibrated obstacle detour distance along the remaining segment ``fleet -> target``."""
    fx = float(fleet.x)
    fy = float(fleet.y)
    vx = float(target.x) - fx
    vy = float(target.y) - fy
    seg_len = math.hypot(vx, vy)
    if seg_len <= 1e-6:
        return 0.0

    ux = vx / seg_len
    uy = vy / seg_len
    max_proj = seg_len - float(target.radius) * 0.5
    if max_proj <= 0.0:
        return 0.0

    u_cnt = max(1, int(getattr(fleet, "num_units", 0) or effective_physical_units(fleet.ships)))
    su = math.sqrt(float(u_cnt) - 1.0) if u_cnt > 1 else 0.0
    pad = SIZE_PAD_SU * su
    small_w = math.exp(-(float(u_cnt) - 1.0) / SMALL_PEAK_DECAY) if u_cnt <= 14 else 0.0

    det = 0.0
    t_id = target.id
    for pk in planets:
        if pk.id == t_id:
            continue
        wx = float(pk.x) - fx
        wy = float(pk.y) - fy
        proj = wx * ux + wy * uy
        if proj <= 0.0 or proj >= max_proj:
            continue
        perp = abs(wx * uy - wy * ux)
        r_phys = float(pk.radius) + SHIP_RADIUS
        r_eff = r_phys + pad
        if perp < r_eff:
            t_frac = proj / seg_len
            t_mult = max(0.2, 1.0 + ASYM_T_SLOPE * (t_frac - 0.5))
            det += ASYM_DETOUR_COEF * r_phys * (1.0 - perp / r_eff) * t_mult
        if small_w > 1e-3 and perp < r_phys:
            pen0 = 1.0 - perp / r_phys
            det += SMALL_PEAK_COEF * small_w * r_phys * (pen0 * pen0 * pen0)
    return det


def _get_sim_tick_caches(sim: GalconSim) -> Tuple[Dict[tuple, float], Dict[tuple, Tuple[float, float, float, float]]]:
    """Return per-tick lossless ``(turn_cache, eta_cache)`` attached to ``sim``."""
    tick = sim.tick
    if getattr(sim, "_hm_eta_cache_tick", None) != tick:
        sim._hm_eta_cache_tick = tick  # type: ignore[attr-defined]
        turn_c: Dict[tuple, float] = {}
        eta_c: Dict[tuple, Tuple[float, float, float, float]] = {}
        sim._hm_turn_cache = turn_c  # type: ignore[attr-defined]
        sim._hm_eta_cache = eta_c  # type: ignore[attr-defined]
        return turn_c, eta_c
    return sim._hm_turn_cache, sim._hm_eta_cache  # type: ignore[attr-defined]


def fleet_redirect_turn_time(fleet: Fleet, target: Planet, sim: GalconSim) -> float:
    """Extra travel time (seconds) caused by turning ``fleet`` from its current heading toward ``target``.

    Under Galcon 2's constant-speed circular turn (radius ``R = v / omega``):
    turning through angle ``theta`` takes ``theta / omega`` seconds while advancing
    ``R * sin(theta)`` along the target axis, so the net time penalty is ``(theta - sin(theta)) / omega``
    (0.0s at 0 deg, ~0.15s at 90 deg, ~0.80s for a 180 deg U-turn).
    """
    turn_cache, _ = _get_sim_tick_caches(sim)
    ckey = (fleet.id, target.id, fleet.x, fleet.y, fleet.target)
    cached = turn_cache.get(ckey)
    if cached is not None:
        return cached

    dx = target.x - fleet.x
    dy = target.y - fleet.y
    dist = math.hypot(dx, dy)
    if dist <= 1e-6:
        turn_cache[ckey] = 0.0
        return 0.0

    hx = 0.0
    hy = 0.0
    headings = getattr(fleet, "unit_headings", None)
    if headings:
        # O(1) mean heading across up to 4 evenly spaced units
        n_h = len(headings)
        step = max(1, n_h // 4)
        for i in range(0, n_h, step):
            h = headings[i]
            hx += float(h[0])
            hy += float(h[1])
    elif fleet.target == target.id:
        turn_cache[ckey] = 0.0
        return 0.0
    else:
        cur_tp = sim.planets.get(fleet.target)
        if cur_tp is None:
            turn_cache[ckey] = 0.0
            return 0.0
        hx = cur_tp.x - fleet.x
        hy = cur_tp.y - fleet.y

    h_len = math.hypot(hx, hy)
    if h_len <= 1e-6:
        turn_cache[ckey] = 0.0
        return 0.0
    dot = max(-1.0, min(1.0, (hx * dx + hy * dy) / (h_len * dist)))
    theta = math.acos(dot)
    if theta <= 1e-4:
        turn_cache[ckey] = 0.0
        return 0.0
    res = (theta - math.sin(theta)) / SHIP_TURN_RATE
    turn_cache[ckey] = res
    return res


def fleet_calibrated_eta_and_spread(
    fleet: Fleet,
    target: Planet,
    sim: GalconSim,
    *,
    include_turn: bool = False,
) -> Tuple[float, float, float, float]:
    """Return ``(t_mid, h_front, h_tail, obs_dt)`` for a mid-flight fleet arriving at ``target``.

    Uses obstacle-aware corridor detour plus asymmetric bell-flux spread calibrated against
    G2-aligned ``GalconSim`` (front/median/tail MAEs 0.11s / 0.10s / 0.28s).
    When ``include_turn=True``, adds the exact circular turn-radius delay for redirecting
    from the fleet's current heading toward ``target``.
    """
    _, eta_cache = _get_sim_tick_caches(sim)
    ckey = (fleet.id, target.id, fleet.x, fleet.y, fleet.target, include_turn)
    cached = eta_cache.get(ckey)
    if cached is not None:
        return cached

    speed = max(1e-6, float(sim.fleet_speed))
    raw_t = fleet_direct_distance(fleet, target) / speed
    obs_dt = fleet_obstruction_detour(fleet, target, sim.planets.values()) / speed
    turn_dt = fleet_redirect_turn_time(fleet, target, sim) if include_turn else 0.0
    r_t = max(0.0, float(getattr(fleet, "radius", 0.0))) / speed
    t_mid = raw_t + obs_dt + turn_dt + FLEET_SPREAD_CENTER_SHIFT * r_t
    h_front = min(t_mid, FLEET_SPREAD_FRONT_R * r_t + FLEET_SPREAD_FRONT_OBS * obs_dt)
    h_tail = FLEET_SPREAD_TAIL_R * r_t + FLEET_SPREAD_TAIL_OBS * obs_dt
    res = (t_mid, h_front, h_tail, obs_dt)
    eta_cache[ckey] = res
    return res


def fleet_calibrated_eta(
    fleet: Fleet,
    target: Planet,
    sim: GalconSim,
    *,
    include_turn: bool = False,
) -> float:
    """Obstacle-aware calibrated median ETA (seconds) for ``fleet`` flying to ``target``."""
    t_mid, _hf, _ht, _obs = fleet_calibrated_eta_and_spread(fleet, target, sim, include_turn=include_turn)
    return t_mid


def planet_launch_front_eta(
    tunnels: "MapTunnels",
    src_id: int,
    dst_id: int,
    ships: float,
    speed: float = DEFAULT_FLEET_SPEED,
) -> Tuple[float, float]:
    """Return ``(t_mid, t_front)`` (seconds) for a freshly launched planet fleet of ``ships`` units.

    Accounts for the G2 Vogel spawn-disc radius (``SPAWN_AREA_RADIUS * sqrt(u - 1)``) and directed
    corridor obstacle stretching so timed neutral snipes land their *leading edge* right after the
    enemy finishes capturing the neutral rather than arriving early and helping them capture it.
    """
    spd = max(1e-6, float(speed))
    d_med = tunnels.direct_dist_for_ships(src_id, dst_id, ships)
    t_mid = d_med / spd
    u = effective_physical_units(max(1.0, float(ships)))
    if u <= 1:
        return t_mid, t_mid
    idx_map = tunnels.geom.id_to_idx
    if src_id in idx_map and dst_id in idx_map:
        i = idx_map[src_id]
        j = idx_map[dst_id]
        d_raw = tunnels.geom.raw_dist[i][j]
        r_src = tunnels.geom.radii[i]
        d_clear = _eval_directed_flight_dist(d_raw, r_src, (), ships)
        obs_dt = max(0.0, (d_med - d_clear) / spd)
    else:
        obs_dt = 0.0
    spawn_r = SPAWN_AREA_RADIUS * math.sqrt(max(0.0, float(u) - 1.0))
    # Calibrated against 20 Hz G2-aligned GalconSim across 5..60 ships (MAE ~0.04s):
    # front row starts at +spawn_r ahead of centroid plus ~0.30*spawn_r initial separation pushout.
    h_front = min(t_mid, (1.30 * spawn_r) / spd + FLEET_SPREAD_FRONT_OBS * obs_dt)
    t_front = max(0.0, t_mid - h_front)
    return t_mid, t_front


class StaticMapGeometry:
    """Precomputed static pairwise planet distances, directed corridor obstacles, and centrality."""

    __slots__ = (
        "planet_ids",
        "id_to_idx",
        "n",
        "radii",
        "raw_dist",
        "corridor_obs",
        "direct_dist",
        "small_dist",
        "avg_congestion_ratio",
        "sorted_neighbors",
        "static_closeness_adv",
        "centrality",
        "cluster_prod",
        "map_center",
        "map_radius",
        "_flow_small_dist",
    )

    def __init__(self, planets: Sequence[Planet]) -> None:
        ordered = sorted(planets, key=lambda p: p.id)
        self.planet_ids: Tuple[int, ...] = tuple(p.id for p in ordered)
        self.id_to_idx: Dict[int, int] = {pid: i for i, pid in enumerate(self.planet_ids)}
        n = len(ordered)
        self.n: int = n

        xs = [float(p.x) for p in ordered]
        ys = [float(p.y) for p in ordered]
        rs = [float(p.radius) for p in ordered]
        self.radii: Tuple[float, ...] = tuple(rs)

        raw_dist: List[List[float]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            pi = ordered[i]
            for j in range(i + 1, n):
                d = edge_distance(pi, ordered[j])
                raw_dist[i][j] = d
                raw_dist[j][i] = d
        self.raw_dist = raw_dist

        # Precompute directed corridor obstacle tuples `(r_phys, perp, t_mult)` for every (i, j)
        # and nominal combat-fleet directed distances `direct_dist[i][j]` (asymmetric: obstacles
        # near the destination impede more than obstacles near the source).
        empty_obs: Tuple[Tuple[float, float, float], ...] = ()
        corridor_obs: List[List[Tuple[Tuple[float, float, float], ...]]] = [
            [empty_obs] * n for _ in range(n)
        ]
        direct_dist: List[List[float]] = [[0.0] * n for _ in range(n)]
        small_dist: List[List[float]] = [[0.0] * n for _ in range(n)]
        sum_dist = 0.0
        sum_obs_corr = 0.0

        for i in range(n):
            xi, yi, ri = xs[i], ys[i], rs[i]
            for j in range(i + 1, n):
                d_ij = raw_dist[i][j]
                rj = rs[j]
                vx = xs[j] - xi
                vy = ys[j] - yi
                seg_len = math.hypot(vx, vy)
                obs_ij: List[Tuple[float, float, float]] = []
                obs_ji: List[Tuple[float, float, float]] = []
                if seg_len > 1e-6:
                    inv_len = 1.0 / seg_len
                    ux = vx * inv_len
                    uy = vy * inv_len
                    min_proj = ri * 0.5
                    max_proj = seg_len - rj * 0.5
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
                        if perp < r_phys + MAX_CORRIDOR_PAD:
                            t_frac = proj * inv_len
                            t_mult_ij = max(0.2, 1.0 + ASYM_T_SLOPE * (t_frac - 0.5))
                            t_mult_ji = max(0.2, 1.0 + ASYM_T_SLOPE * ((1.0 - t_frac) - 0.5))
                            obs_ij.append((r_phys, perp, t_mult_ij))
                            obs_ji.append((r_phys, perp, t_mult_ji))

                tup_ij = tuple(obs_ij) if obs_ij else empty_obs
                tup_ji = tuple(obs_ji) if obs_ji else empty_obs
                corridor_obs[i][j] = tup_ij
                corridor_obs[j][i] = tup_ji

                val_ij = _eval_directed_flight_dist(d_ij, ri, tup_ij, NOMINAL_COMBAT_SHIPS)
                val_ji = _eval_directed_flight_dist(d_ij, rj, tup_ji, NOMINAL_COMBAT_SHIPS)
                direct_dist[i][j] = val_ij
                direct_dist[j][i] = val_ji
                small_dist[i][j] = _eval_directed_flight_dist(d_ij, ri, tup_ij, 2.0)
                small_dist[j][i] = _eval_directed_flight_dist(d_ij, rj, tup_ji, 2.0)

                # Track pure obstacle detour ratio (excluding launch lag) for already-flying fleets
                clear_ij = _eval_directed_flight_dist(d_ij, ri, empty_obs, NOMINAL_COMBAT_SHIPS)
                clear_ji = _eval_directed_flight_dist(d_ij, rj, empty_obs, NOMINAL_COMBAT_SHIPS)
                sum_dist += 2.0 * d_ij
                sum_obs_corr += (val_ij - clear_ij) + (val_ji - clear_ji)

        self.corridor_obs = corridor_obs
        self.direct_dist = direct_dist
        self.small_dist = small_dist
        self._flow_small_dist: Optional[List[List[float]]] = None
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

    def fleet_direct_dist_by_idx(self, i: int, j: int, ships: float) -> float:
        """O(1) directed fleet-size-aware direct flight distance between indices ``i -> j``."""
        if i == j:
            return 0.0
        return _eval_directed_flight_dist(
            self.raw_dist[i][j],
            self.radii[i],
            self.corridor_obs[i][j],
            ships,
        )

    def fleet_direct_dist(self, src_id: int, dst_id: int, ships: float) -> float:
        """O(1) directed fleet-size-aware direct flight distance for ``src_id -> dst_id``."""
        if src_id == dst_id:
            return 0.0
        return self.fleet_direct_dist_by_idx(self.id_to_idx[src_id], self.id_to_idx[dst_id], ships)

    def fleet_obstacle_detour_dist(self, src_id: int, dst_id: int, ships: float) -> float:
        """Pure obstacle detour distance (excluding spawn lag) for ``ships`` along ``src_id -> dst_id``."""
        if src_id == dst_id:
            return 0.0
        i = self.id_to_idx[src_id]
        j = self.id_to_idx[dst_id]
        obs_ij = self.corridor_obs[i][j]
        if not obs_ij:
            return 0.0
        d_full = _eval_directed_flight_dist(self.raw_dist[i][j], self.radii[i], obs_ij, ships)
        d_clear = _eval_directed_flight_dist(self.raw_dist[i][j], self.radii[i], (), ships)
        return max(0.0, d_full - d_clear)

    def fleet_direct_dist_with_obs_tail(
        self, src_id: int, dst_id: int, ships: float, tail_weight: float = 0.5
    ) -> float:
        """Effective directed distance including ``tail_weight`` of calibrated obstacle split-cloud tail.

        Zero-obstacle corridors are unchanged; dead-center blockers (which stall/split trailing ships
        around the long side by ``FLEET_SPREAD_TAIL_OBS * obs_det``) pay their calibrated tail cost.
        """
        if src_id == dst_id:
            return 0.0
        i = self.id_to_idx[src_id]
        j = self.id_to_idx[dst_id]
        obs_ij = self.corridor_obs[i][j]
        if not obs_ij or tail_weight <= 0.0:
            return self.fleet_direct_dist_by_idx(i, j, ships)
        d_full = _eval_directed_flight_dist(self.raw_dist[i][j], self.radii[i], obs_ij, ships)
        d_clear = _eval_directed_flight_dist(self.raw_dist[i][j], self.radii[i], (), ships)
        obs_det = max(0.0, d_full - d_clear)
        return d_full + float(tail_weight) * FLEET_SPREAD_TAIL_OBS * obs_det


class MapTunnels:
    """Dynamic shortest-path tunnel graph over non-neutral (and planned-capture) planets.

    Uses owned-rows-only incremental relaxation with copy-on-write rows:
    - Adding planet ``k`` takes ``O(|S| * N)`` instead of ``O(N^2)``, where ``|S|`` is the
      number of tunnelable planets (1..10 instead of N=26..200).
    - ``copy()`` performs shallow row-pointer copies (O(N)) and untouched rows are never copied.
    - Queries from any tunnelable source ``i`` are O(1) array lookups; queries from a neutral
      source ``i`` compute the exact shortest path through ``S`` in O(|S|) on the fly, so
      results are 100% mathematically identical to full Floyd-Warshall for every ``(i, j)``.
    """

    __slots__ = (
        "geom",
        "tunnelable",
        "tunnelable_idxs",
        "tunnel_mask",
        "tunnel_dist",
        "alias_idx",
        "hop_count",
    )

    def __init__(self, geom: StaticMapGeometry, tunnelable_ids: Optional[Iterable[int]] = None) -> None:
        self.geom = geom
        n = geom.n
        self.tunnelable: List[bool] = [False] * n
        self.tunnelable_idxs: List[int] = []
        self.tunnel_mask: int = 0
        # Share static direct_dist rows read-only until a row is actually relaxed (copy-on-write!)
        self.tunnel_dist: List[List[float]] = list(geom.direct_dist)
        base_alias = list(range(n))
        self.alias_idx: List[List[int]] = [base_alias] * n
        base_hops = [1] * n
        self.hop_count: List[List[int]] = [base_hops] * n
        if tunnelable_ids is not None:
            for pid in tunnelable_ids:
                self.set_tunnelable(pid)

    def copy(self) -> "MapTunnels":
        clone = MapTunnels.__new__(MapTunnels)
        clone.geom = self.geom
        clone.tunnelable = self.tunnelable[:]
        clone.tunnelable_idxs = self.tunnelable_idxs[:]
        clone.tunnel_mask = self.tunnel_mask
        # Copy-on-write: shallow copy of outer row references; rows are copied only when mutated!
        clone.tunnel_dist = self.tunnel_dist[:]
        clone.alias_idx = self.alias_idx[:]
        clone.hop_count = self.hop_count[:]
        return clone

    def is_tunnelable(self, planet_id: int) -> bool:
        idx = self.geom.id_to_idx.get(planet_id)
        return False if idx is None else self.tunnelable[idx]

    def set_tunnelable_idx(self, idx: int) -> None:
        if idx < 0 or idx >= self.geom.n or self.tunnelable[idx]:
            return
        self._relax_via(idx)
        self.tunnelable[idx] = True
        self.tunnelable_idxs.append(idx)
        self.tunnel_mask |= 1 << idx

    def set_tunnelable(self, planet_id: int) -> None:
        idx = self.geom.id_to_idx.get(planet_id)
        if idx is None or self.tunnelable[idx]:
            return
        self.set_tunnelable_idx(idx)

    def _relax_via(self, k: int) -> None:
        """Exact O(|S| * N) directed shortest-path update when adding planet ``k`` to ``S``."""
        n = self.geom.n
        dd = self.geom.direct_dist
        td = self.tunnel_dist
        al = self.alias_idx
        hc = self.hop_count
        existing = self.tunnelable_idxs

        # 1. Build exact row `k` by relaxing direct edges `k -> m` against existing `m in S`
        row_k = dd[k][:]
        al_k = list(range(n))
        hc_k = [1] * n
        hc_k[k] = 0
        if existing:
            dd_k = dd[k]
            for m in existing:
                dkm = dd_k[m]
                row_m = td[m]
                hc_m = hc[m]
                for j in range(n):
                    if j == k or j == m:
                        continue
                    cand = dkm + row_m[j]
                    if cand < row_k[j] - 1e-5:
                        row_k[j] = cand
                        al_k[j] = m
                        hc_k[j] = 1 + hc_m[j]
        td[k] = row_k
        al[k] = al_k
        hc[k] = hc_k

        # 2. Relax each existing owned row `i in S` through `k` (copy-on-write: only copy if improved!)
        for i in existing:
            row_i = td[i]
            dik = row_i[k]
            al_i = al[i]
            hc_i = hc[i]
            al_ik = al_i[k]
            hc_ik = hc_i[k]
            copied = False
            for j in range(n):
                if j == i or j == k:
                    continue
                cand = dik + row_k[j]
                if cand < row_i[j] - 1e-5:
                    if not copied:
                        row_i = row_i[:]
                        al_i = al_i[:]
                        hc_i = hc_i[:]
                        td[i] = row_i
                        al[i] = al_i
                        hc[i] = hc_i
                        copied = True
                    row_i[j] = cand
                    al_i[j] = al_ik
                    hc_i[j] = hc_ik + hc_k[j]

    def _neutral_best_hop(self, i: int, j: int) -> Tuple[float, int]:
        """Exact O(|S|) shortest path and first hop from a non-tunnelable source ``i`` to ``j``."""
        dd_i = self.geom.direct_dist[i]
        best_d = dd_i[j]
        best_hop = j
        td = self.tunnel_dist
        for m in self.tunnelable_idxs:
            if m == i or m == j:
                continue
            cand = dd_i[m] + td[m][j]
            if cand < best_d - 1e-5:
                best_d = cand
                best_hop = m
        return best_d, best_hop

    def dist(self, src_id: int, dst_id: int) -> float:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        if i == j:
            return 0.0
        if self.tunnelable[i]:
            return self.tunnel_dist[i][j]
        best_d, _ = self._neutral_best_hop(i, j)
        return best_d

    def direct_dist(self, src_id: int, dst_id: int) -> float:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        return self.geom.direct_dist[i][j]

    def direct_dist_for_ships(self, src_id: int, dst_id: int, ships: float) -> float:
        """Directed fleet-size-aware direct flight distance for ``ships`` leaving ``src_id``."""
        return self.geom.fleet_direct_dist(src_id, dst_id, ships)

    def direct_dist_with_obs_tail(
        self, src_id: int, dst_id: int, ships: float, tail_weight: float = 0.5
    ) -> float:
        """Fleet-size-aware direct distance including calibrated obstacle split-cloud tail cost."""
        return self.geom.fleet_direct_dist_with_obs_tail(src_id, dst_id, ships, tail_weight=tail_weight)

    def dist_for_ships(self, src_id: int, dst_id: int, ships: float) -> float:
        """Directed fleet-size-aware shortest path (direct vs. multi-hop tunnel) for ``ships``."""
        if src_id == dst_id:
            return 0.0
        geom = self.geom
        i = geom.id_to_idx[src_id]
        j = geom.id_to_idx[dst_id]
        return self.dist_for_ships_with_relay_by_idx(i, j, ships, 0.0)

    def dist_for_ships_with_relay_by_idx(
        self,
        i: int,
        j: int,
        ships: float,
        relay_dist: float,
    ) -> float:
        """Fast index-based fleet-size-aware shortest path with per-intermediate-hop relay distance."""
        if i == j:
            return 0.0
        geom = self.geom
        d_dir = geom.fleet_direct_dist_by_idx(i, j, ships)
        al = self.alias_idx
        if self.tunnelable[i]:
            nxt = al[i][j]
        else:
            _, nxt = self._neutral_best_hop(i, j)
        if nxt == j:
            return d_dir
        tun = geom.fleet_direct_dist_by_idx(i, nxt, ships)
        cur = nxt
        hops = 1
        limit = geom.n
        while cur != j and hops < limit:
            hop = al[cur][j]
            if hop == cur:
                return d_dir
            tun += geom.fleet_direct_dist_by_idx(cur, hop, ships)
            cur = hop
            hops += 1
        if cur != j:
            return d_dir
        tun_tot = tun + (hops - 1) * relay_dist if hops > 1 else tun
        return tun_tot if tun_tot < d_dir else d_dir

    def small_dist_with_relay_by_idx(self, i: int, j: int, relay_dist: float) -> float:
        """O(1)-fast-path trickle-size shortest path with per-intermediate-hop relay distance."""
        if i == j:
            return 0.0
        sd = self.geom.small_dist
        d_dir = sd[i][j]
        al = self.alias_idx
        if self.tunnelable[i]:
            nxt = al[i][j]
        else:
            _, nxt = self._neutral_best_hop(i, j)
        if nxt == j:
            return d_dir
        tun = sd[i][nxt]
        cur = nxt
        hops = 1
        limit = self.geom.n
        while cur != j and hops < limit:
            hop = al[cur][j]
            if hop == cur:
                return d_dir
            tun += sd[cur][hop]
            cur = hop
            hops += 1
        if cur != j:
            return d_dir
        tun_tot = tun + (hops - 1) * relay_dist if hops > 1 else tun
        return tun_tot if tun_tot < d_dir else d_dir

    def raw_dist(self, src_id: int, dst_id: int) -> float:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        return self.geom.raw_dist[i][j]

    def alias_id(self, src_id: int, dst_id: int) -> int:
        i = self.geom.id_to_idx[src_id]
        j = self.geom.id_to_idx[dst_id]
        if i == j:
            return dst_id
        if self.tunnelable[i]:
            return self.geom.planet_ids[self.alias_idx[i][j]]
        _, hop = self._neutral_best_hop(i, j)
        return self.geom.planet_ids[hop]

    def fleet_direct_dist(self, fleet: Fleet, target: Planet) -> float:
        return (1.0 + self.geom.avg_congestion_ratio) * fleet_direct_distance(fleet, target)

    def fleet_tunnel_dist(self, fleet: Fleet, target: Planet, sim: GalconSim) -> float:
        best = self.fleet_direct_dist(fleet, target)
        t_idx = self.geom.id_to_idx[target.id]
        td = self.tunnel_dist
        mul = 1.0 + self.geom.avg_congestion_ratio
        for k in self.tunnelable_idxs:
            p = sim.planets[self.geom.planet_ids[k]]
            d = mul * fleet_direct_distance(fleet, p) + td[k][t_idx]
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
        tun = self.tunnelable
        for fid in friendly_ids:
            fi = id_to_idx[fid]
            is_front = False
            if tun[fi]:
                al_f = al[fi]
                for eid in enemy_ids:
                    a_id = pids[al_f[id_to_idx[eid]]]
                    if a_id not in friendly_set:
                        is_front = True
                        break
            else:
                for eid in enemy_ids:
                    _, hop = self._neutral_best_hop(fi, id_to_idx[eid])
                    if pids[hop] not in friendly_set:
                        is_front = True
                        break
            if is_front:
                fronts.append(sim.planets[fid])
        return fronts


class TunnelCache:
    """Per-match arbitrary-size bitmask cache of immutable ``MapTunnels`` snapshots + rebuild telemetry.

    Uses Python's arbitrary-precision ``int`` bitmasks (``1 << planet_index``), so maps with
    16, 26, 64, 100, or 500+ planets all work identically with O(1) dictionary lookups.
    Returned ``MapTunnels`` objects MUST be treated as immutable (derive extensions via
    ``with_planet`` / ``with_planet_idx`` instead of mutating in place).
    """

    __slots__ = (
        "geom",
        "max_entries",
        "_cache",
        "frame_hits",
        "frame_incremental_rebuilds",
        "frame_full_rebuilds",
        "frame_rebuild_ms",
        "total_hits",
        "total_incremental_rebuilds",
        "total_full_rebuilds",
        "total_rebuild_ms",
    )

    def __init__(self, geom: StaticMapGeometry, max_entries: int = 256) -> None:
        self.geom = geom
        self.max_entries = max(16, int(max_entries))
        self._cache: "OrderedDict[int, MapTunnels]" = OrderedDict()
        self.frame_hits: int = 0
        self.frame_incremental_rebuilds: int = 0
        self.frame_full_rebuilds: int = 0
        self.frame_rebuild_ms: float = 0.0
        self.total_hits: int = 0
        self.total_incremental_rebuilds: int = 0
        self.total_full_rebuilds: int = 0
        self.total_rebuild_ms: float = 0.0

    def clear(self) -> None:
        self._cache.clear()
        self.frame_hits = 0
        self.frame_incremental_rebuilds = 0
        self.frame_full_rebuilds = 0
        self.frame_rebuild_ms = 0.0
        self.total_hits = 0
        self.total_incremental_rebuilds = 0
        self.total_full_rebuilds = 0
        self.total_rebuild_ms = 0.0

    def begin_frame(self) -> None:
        self.frame_hits = 0
        self.frame_incremental_rebuilds = 0
        self.frame_full_rebuilds = 0
        self.frame_rebuild_ms = 0.0

    def _put(self, mask: int, tunnels: MapTunnels) -> None:
        cache = self._cache
        cache[mask] = tunnels
        cache.move_to_end(mask)
        if len(cache) > self.max_entries:
            cache.popitem(last=False)

    def mask_for_ids(self, planet_ids: Iterable[int]) -> int:
        id_to_idx = self.geom.id_to_idx
        mask = 0
        for pid in planet_ids:
            idx = id_to_idx.get(pid)
            if idx is not None:
                mask |= 1 << idx
        return mask

    def get_by_mask(self, mask: int) -> MapTunnels:
        cached = self._cache.get(mask)
        if cached is not None:
            self._cache.move_to_end(mask)
            self.frame_hits += 1
            self.total_hits += 1
            return cached

        t0 = time.perf_counter()
        # Check if any 1-planet subset is already cached -> cheap 1-pivot incremental rebuild!
        m = mask
        while m:
            lsb = m & -m
            parent = self._cache.get(mask ^ lsb)
            if parent is not None:
                idx = lsb.bit_length() - 1
                clone = parent.copy()
                clone.set_tunnelable_idx(idx)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.frame_incremental_rebuilds += 1
                self.total_incremental_rebuilds += 1
                self.frame_rebuild_ms += dt_ms
                self.total_rebuild_ms += dt_ms
                self._put(mask, clone)
                return clone
            m ^= lsb

        # Full rebuild from scratch
        tunnels = MapTunnels(self.geom)
        m = mask
        while m:
            lsb = m & -m
            tunnels.set_tunnelable_idx(lsb.bit_length() - 1)
            m ^= lsb
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.frame_full_rebuilds += 1
        self.total_full_rebuilds += 1
        self.frame_rebuild_ms += dt_ms
        self.total_rebuild_ms += dt_ms
        self._put(mask, tunnels)
        return tunnels

    def get(self, planet_ids: Iterable[int]) -> MapTunnels:
        return self.get_by_mask(self.mask_for_ids(planet_ids))

    def with_planet_idx(self, base: MapTunnels, idx: int) -> MapTunnels:
        if idx < 0 or idx >= self.geom.n or base.tunnelable[idx]:
            return base
        new_mask = base.tunnel_mask | (1 << idx)
        cached = self._cache.get(new_mask)
        if cached is not None:
            self._cache.move_to_end(new_mask)
            self.frame_hits += 1
            self.total_hits += 1
            return cached
        t0 = time.perf_counter()
        clone = base.copy()
        clone.set_tunnelable_idx(idx)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.frame_incremental_rebuilds += 1
        self.total_incremental_rebuilds += 1
        self.frame_rebuild_ms += dt_ms
        self.total_rebuild_ms += dt_ms
        self._put(new_mask, clone)
        return clone

    def with_planet(self, base: MapTunnels, planet_id: int) -> MapTunnels:
        idx = self.geom.id_to_idx.get(planet_id)
        if idx is None:
            return base
        return self.with_planet_idx(base, idx)

    def with_planets_idx(self, base: MapTunnels, idxs: Iterable[int]) -> MapTunnels:
        cur = base
        for idx in idxs:
            cur = self.with_planet_idx(cur, idx)
        return cur

    def frame_stats(self) -> Dict[str, float]:
        return {
            "hits": int(self.frame_hits),
            "incremental_rebuilds": int(self.frame_incremental_rebuilds),
            "full_rebuilds": int(self.frame_full_rebuilds),
            "total_rebuilds": int(self.frame_incremental_rebuilds + self.frame_full_rebuilds),
            "rebuild_ms": float(self.frame_rebuild_ms),
            "cache_size": int(len(self._cache)),
        }

    def total_stats(self) -> Dict[str, float]:
        return {
            "hits": int(self.total_hits),
            "incremental_rebuilds": int(self.total_incremental_rebuilds),
            "full_rebuilds": int(self.total_full_rebuilds),
            "total_rebuilds": int(self.total_incremental_rebuilds + self.total_full_rebuilds),
            "rebuild_ms": float(self.total_rebuild_ms),
            "cache_size": int(len(self._cache)),
        }
