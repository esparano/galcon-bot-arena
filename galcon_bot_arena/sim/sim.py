"""Fast continuous-coordinate Python Galcon simulator matching Phil Hassey's ``gbots`` physics.

Physics constants match real Galcon / ``gbots`` and ``esparano/LightZero``:
- Production rate: ``production / 50.0`` ships per second (``prod=100`` -> 2.0 ships/sec).
- Constant fleet speed: ``40.0`` units/sec.
- Default tick step: ``0.25`` seconds (4 ticks/sec, 240 ticks = 60s classic round).
- Actions: ``SendOrder(src_id, dst_id, percent)`` (1..100%) and ``RedirOrder(fleet_id, dst_id)``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .fast_sim_cpp import HAS_FAST_SIM_CPP, step_physics_cpp as _step_physics_cpp
from .rules import G2_CLASSIC, G3_STANDARD, RulesProfile, get_rules_profile, g3_calculate_bounds, g3_planet_radius

PRODUCTION_DIVISOR = 50.0  # production=100 => 2.0 ships/sec (120 ships/min)
SINGLE_OWNER_END_SECONDS = 3.0  # End match if <= 1 non-neutral player owns planets for 3.0s
DEFAULT_FLEET_SPEED = 40.0
DEFAULT_TICK_DT = 0.25
DEFAULT_MAX_TICKS = 240  # 60 seconds at 4 ticks/sec
SHIP_RADIUS = 6.0
PLANET_SETTLE_PADDING = 8.0 + math.sqrt(0.5)  # Real G2 planets_settle per-planet padding (~8.707)
PLANET_SETTLE_DELTA = 2.0 * PLANET_SETTLE_PADDING - 2.0 * SHIP_RADIUS  # 4 + sqrt(2) ~= 5.4142
MIN_PLANET_GAP = 2.0 * SHIP_RADIUS + PLANET_SETTLE_DELTA  # 16 + sqrt(2) ~= 17.4142
DEFAULT_MAP_WIDTH = 480.0   # Reasonable range: 300..1400 u (classic G2: 480, 600, 640, 840, 977, 1200)
DEFAULT_MAP_HEIGHT = 320.0  # Reasonable range: 200..900 u (classic G2: 320, 400, 480, 560, 652, 800)
DEFAULT_MAP_ASPECT_RATIO = 1.5  # Reasonable range: 1.0..2.0 (classic G2: 1.5 [3:2] or 4/3 [1.33]; wide 1v1: ~2.09)
MIN_MAP_ASPECT_RATIO = 0.5      # Hard validation lower bound for aspect_ratio
MAX_MAP_ASPECT_RATIO = 4.0      # Hard validation upper bound for aspect_ratio
DEFAULT_MIN_AUTO_WIDTH = 300.0  # Small-map floor (matches esparano fair_4-20; prevents N <= 8 collapse)
DEFAULT_MIN_AUTO_HEIGHT = 200.0
# Area-per-planet density bounds (world u^2 per planet; settled disc radius ~= r + 8.71 u,
# random-jammed packing cliff ~= 4,144 u^2/planet, fleet speed = 40 u/s):
#   - Hard lower floor:      4,500 u^2/planet (below ~4,500 symmetric placement drops planets)
#   - Tactical sweet spot:   6,000..15,000 u^2/planet (covers virtually all official & community G2 presets)
#   - Reasonable upper end:  ~20,000 u^2/planet (beyond this, inter-planet travel exceeds ~3.5s/hop)
MIN_AREA_PER_PLANET = 4500.0
RECOMMENDED_AREA_PER_PLANET_MIN = 6000.0
RECOMMENDED_AREA_PER_PLANET_MAX = 15000.0
DEFAULT_AREA_PER_PLANET = 9800.0  # Official G2 mod_botwar standard/large constant density

# Named planet-density presets -> target area per planet (u^2 / planet).
# Lower area_per_planet = denser map; higher = more open/sparse.
MAP_DENSITY_PRESETS: Dict[str, float] = {
    "dense": 6000.0,     # Tight/crowded (~G2 mod_server 480x320 25p = 6,144; mod_practice inner = 6,000)
    "tight": 7000.0,     # Competitive 1v1 (~G2 mod_botwar small = 6,678; waffle3z 1v1 = 6,900; sim.py 22p = 6,982)
    "standard": 9800.0,  # Official G2 standard/large (mod_botwar 840x560 48p & 977x652 65p = 9,800; SimArena 16p = 9,600)
    "open": 12000.0,     # Open tactical (~G2 mod_classic outer = 12,288; esparano fair_4-20 outer = 12,000)
    "sparse": 15000.0,   # Spacious/large FFA (~waffleServer /large = 14,545; server++ huge = 14,629)
}

# Named auto-size presets -> (area_per_planet, aspect_ratio, min_width, min_height).
# Automatically computes W = max(min_w, round(sqrt(A * N * ar))), H = max(min_h, round(sqrt(A * N / ar))).
MAP_AUTO_SIZE_PRESETS: Dict[str, Tuple[float, float, float, float]] = {
    "g2_botwar": (9800.0, 1.5, 300.0, 200.0),              # Official G2 mod_botwar: 48p -> 840x560, 65p -> 977x652
    "g2_1v1": (7000.0, 1.5, 300.0, 200.0),                 # Tight competitive 1v1 (3:2): 22p -> 481x320, 24p -> 502x335
    "g2_classic": (12000.0, 4.0 / 3.0, 320.0, 240.0),      # Classic G2 4:3 open layout: 25p -> 632x474
    "g2_wide_1v1": (6900.0, 480.0 / 230.0, 320.0, 160.0),  # Waffle3z wide 1v1 (~2.09:1): 26p -> 612x293
    "g2_large": (14500.0, 1.5, 360.0, 240.0),              # Spacious large/FFA layout (3:2): 66p -> 1198x799
}

DEFAULT_NUM_PLAYERS = 2     # Reasonable range: 2..12 (arena currently runs 2-player 1v1 matches)
DEFAULT_NUM_PLANETS = 22    # Reasonable range: 8..80 (1v1 competitive: 14..32; standard/large FFA: 36..65)
NEUTRAL_SHIPS_MIN = 0       # Reasonable range: 0..20 (standard G2/G3: 0)
NEUTRAL_SHIPS_MAX = 45      # Reasonable range: 20..100 (standard G2: 45..50; G3: 50)
NEUTRAL_PROD_MIN = 15       # Reasonable range: 5..50 (standard G2/G3: 15; fair 1v1: 20)
NEUTRAL_PROD_MAX = 100      # Reasonable range: 50..150 (standard G2/G3: 100)
TIE_EPS = 1e-9
ARRIVAL_EPS = 1e-9
ITEMS_MAX = 4096
ITEMS_RESERVED = 16
BASE_ITEM_USERS = 3  # neutral + P1 + P2
DEFAULT_PHYSICS_SUBSTEPS = 5  # 20 Hz physics at tick_dt=0.25s (sub_dt=0.05s, sub_step_dist=2.0u)
SHIP_SEP_DIST = 12.5  # ship-to-ship separation buffer (real G2 collide_do @0x43db40 uses 2*SHIP_RADIUS=12.0 at 40 Hz; 12.5 calibrated at 20 Hz)
SHIP_SEP_STIFFNESS = 1.0
SHIP_SEP_MAX_DISP = 6.0  # per-ship displacement cap (20 Hz substep separation)
SPAWN_AREA_RADIUS = 6.0  # exact G2 _fleet_init @0x442330 area-conserving disc: SPAWN_AREA_RADIUS * sqrt(parts)
SPAWN_SETTLE_ITERS = 0  # real G2 settles ship overlaps organically in collide_loop (verified via 60 Hz spawn probe)
SPAWN_SETTLE_TOL = 0.05  # early-exit tolerance if launch-tick settling is enabled
ANTIPODE_DOT_THRESHOLD = -0.995
ANTIPODE_ESCAPE_TANGENT = 0.0  # Replaced by G2 stuck-unit jitter rule (unit_move @0x453ac0)
SHIP_TURN_RATE = math.pi * 40.0 / 32.0  # Real G2 (unit_move @0x453ac0): 3.92699 rad/s (225 deg/s)
TURN_ESCALATE_PER_SEC = math.pi * 40.0 / 32.0  # Escalation per second after >1.0s sustained turning
SHIP_TURN_MIN_SPEED_FACTOR = 1.0  # real G2 ships maintain full 40 u/s speed through turns
STUCK_DIST_DIVISOR = 15.0  # Real G2 (unit_move @0x453ac0): |x-px|+|y-py| < travel / 15
STUCK_JITTER_MOD = 24  # Real G2 (unit_move @0x453ac0): 48 frames at 40 Hz = 1.20s => 24 substeps at 20 Hz
_GOLDEN_ANGLE = 2.399963229728653  # pi * (3 - sqrt(5))
_SPAWN_SPIRAL_STEP = 0.05
_EPS_DIST2 = 1e-12
FLAG_SHIELD = 1 << 10
FLAG_NO_ENEMY_TARGET = 1 << 11


@dataclass
class Planet:
    id: int
    owner: int  # 0 = neutral, 1..K = player IDs
    ships: float
    x: float
    y: float
    production: float
    radius: float
    flags: int = 0
    region: float = 0.0


@dataclass
class Fleet:
    id: int
    owner: int
    ships: float
    x: float
    y: float
    source: int
    target: int
    radius: float = SHIP_RADIUS
    num_units: int = 1
    units: Optional[List[List[float]]] = None
    unit_headings: Optional[List[List[float]]] = None
    region: float = 0.0

    @property
    def ships_per_unit(self) -> float:
        return self.ships / max(1, self.num_units)


def _spawn_hash_u01(seed: int) -> float:
    """Deterministic uint32 hash -> ``[0, 1)`` matching C++ ``spawn_hash_u01`` bit-for-bit."""
    x = seed & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return float(x) / 4294967296.0


def _materialize_fleet_units(cx: float, cy: float, count: int) -> List[List[float]]:
    """Build deterministic golden-angle micro-spiral unit coordinates centered at ``(cx, cy)``."""
    k = max(1, int(count))
    cx_f = float(cx)
    cy_f = float(cy)
    if k == 1:
        return [[cx_f, cy_f]]
    units: List[List[float]] = []
    for j in range(k):
        rj = _SPAWN_SPIRAL_STEP * math.sqrt(float(j))
        ang = _GOLDEN_ANGLE * float(j)
        units.append([cx_f + rj * math.cos(ang), cy_f + rj * math.sin(ang)])
    return units


def _materialize_unit_headings(
    units: Sequence[Sequence[float]],
    target_planet: Optional[Planet],
) -> List[List[float]]:
    """Build per-unit heading vectors pointing from each unit toward ``target_planet`` (fallback ``[1.0, 0.0]``)."""
    if target_planet is None:
        return [[1.0, 0.0] for _ in units]
    tx = float(target_planet.x)
    ty = float(target_planet.y)
    headings: List[List[float]] = []
    for u in units:
        dx = tx - float(u[0])
        dy = ty - float(u[1])
        d2 = dx * dx + dy * dy
        if d2 > _EPS_DIST2:
            d = math.sqrt(d2)
            headings.append([dx / d, dy / d])
        else:
            headings.append([1.0, 0.0])
    return headings


def spawn_fleet_units(
    fid: int,
    parts: int,
    src_x: float,
    src_y: float,
    src_radius: float,
    dst_x: float,
    dst_y: float,
    *,
    non_target_planets: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> Tuple[List[List[float]], List[List[float]], float, float, float]:
    """Spawn ``parts >= 1`` multi-unit fleet coordinates, headings, centroid, and spread radius.

    Matches real Galcon 2 launch geometry (``fleet_init @0x4425e0`` surface anchor at ``src_radius``,
    ``_fleet_init @0x442330`` area-conserving ``SPAWN_AREA_RADIUS * sqrt(parts)`` disc populated with
    a low-variance deterministic Vogel spiral rotated per fleet ID via ``_spawn_hash_u01``, followed by
    ``unit_init @0x454109``'s ``6.0u`` free pre-step along each unit's bearing toward ``dst``), and
    optionally runs launch-tick settling when ``SPAWN_SETTLE_ITERS > 0``.
    """
    _sqrt = math.sqrt
    _cos = math.cos
    _sin = math.sin
    dx = float(dst_x) - float(src_x)
    dy = float(dst_y) - float(src_y)
    raw_d = _sqrt(dx * dx + dy * dy)
    hx0 = (dx / raw_d) if raw_d > 1e-6 else 1.0
    hy0 = (dy / raw_d) if raw_d > 1e-6 else 0.0

    if parts <= 1:
        spawn_r = float(src_radius) + SHIP_RADIUS
        sx = float(src_x) + hx0 * spawn_r
        sy = float(src_y) + hy0 * spawn_r
        return [[sx, sy]], [[hx0, hy0]], sx, sy, 0.0

    lx = float(src_x) + hx0 * float(src_radius)
    ly = float(src_y) + hy0 * float(src_radius)
    tx = float(dst_x)
    ty = float(dst_y)
    eps_dist2 = _EPS_DIST2
    two_pi = 2.0 * math.pi
    seed_base = (int(fid) * 1000003) & 0xFFFFFFFF
    base_ang = two_pi * _spawn_hash_u01(seed_base)
    golden_angle = _GOLDEN_ANGLE
    ux = [0.0] * parts
    uy = [0.0] * parts
    spawn_disc_r = SPAWN_AREA_RADIUS * _sqrt(float(parts))
    parts_f = float(parts)
    for j in range(parts):
        r = spawn_disc_r * _sqrt((float(j) + 0.5) / parts_f)
        ang = base_ang + golden_angle * float(j)
        px = lx + r * _cos(ang)
        py = ly + r * _sin(ang)
        hdx = tx - px
        hdy = ty - py
        hd2 = hdx * hdx + hdy * hdy
        if hd2 > eps_dist2:
            hd = _sqrt(hd2)
            chx = hdx / hd
            chy = hdy / hd
        else:
            chx = hx0
            chy = hy0
        ux[j] = px + chx * SHIP_RADIUS
        uy[j] = py + chy * SHIP_RADIUS

    if SPAWN_SETTLE_ITERS > 0:
        min_sep = SHIP_SEP_DIST
        min_sep2 = min_sep * min_sep
        sep_k = SHIP_SEP_STIFFNESS
        half_k = 0.5 * sep_k
        max_sep_push = SHIP_SEP_MAX_DISP
        cap2 = max_sep_push * max_sep_push
        golden_angle = _GOLDEN_ANGLE
        obstacles = non_target_planets or ()

        for _it in range(SPAWN_SETTLE_ITERS):
            max_ov = 0.0
            if sep_k > 0.0:
                if max_sep_push > 0.0:
                    ox = ux[:]
                    oy = uy[:]
                for a in range(parts):
                    ax = ux[a]
                    ay = uy[a]
                    for b in range(a + 1, parts):
                        ddx = ux[b] - ax
                        ddy = uy[b] - ay
                        d2 = ddx * ddx + ddy * ddy
                        if d2 < min_sep2:
                            if d2 > eps_dist2:
                                dist = _sqrt(d2)
                                nx = ddx / dist
                                ny = ddy / dist
                            else:
                                dist = 0.0
                                ang = golden_angle * float(a * 31 + b + 1)
                                nx = _cos(ang)
                                ny = _sin(ang)
                            ov = min_sep - dist
                            if ov > max_ov:
                                max_ov = ov
                            push = half_k * ov
                            px_d = nx * push
                            py_d = ny * push
                            ax -= px_d
                            ay -= py_d
                            ux[b] += px_d
                            uy[b] += py_d
                    ux[a] = ax
                    uy[a] = ay
                if max_sep_push > 0.0:
                    for u in range(parts):
                        ddx = ux[u] - ox[u]
                        ddy = uy[u] - oy[u]
                        d2 = ddx * ddx + ddy * ddy
                        if d2 > cap2:
                            sc = max_sep_push / _sqrt(d2)
                            ux[u] = ox[u] + ddx * sc
                            uy[u] = oy[u] + ddy * sc

            max_pp = 0.0
            for u in range(parts):
                x = ux[u]
                y = uy[u]
                for px_i, py_i, mr, mr2 in obstacles:
                    ddx = x - px_i
                    ddy = y - py_i
                    d2 = ddx * ddx + ddy * ddy
                    if d2 < mr2:
                        if d2 > eps_dist2:
                            dist = _sqrt(d2)
                            pp = mr - dist
                            if pp > max_pp:
                                max_pp = pp
                            x = px_i + (ddx / dist) * mr
                            y = py_i + (ddy / dist) * mr
                        else:
                            if mr > max_pp:
                                max_pp = mr
                            tdx = tx - px_i
                            tdy = ty - py_i
                            td2 = tdx * tdx + tdy * tdy
                            if td2 > eps_dist2:
                                td = _sqrt(td2)
                                x = px_i + (tdx / td) * mr
                                y = py_i + (tdy / td) * mr
                            else:
                                x = px_i + mr
                                y = py_i
                ux[u] = x
                uy[u] = y

            if max_ov <= SPAWN_SETTLE_TOL and max_pp <= SPAWN_SETTLE_TOL:
                break

    sum_x = 0.0
    sum_y = 0.0
    units: List[List[float]] = []
    unit_headings: List[List[float]] = []
    for j in range(parts):
        xj = ux[j]
        yj = uy[j]
        units.append([xj, yj])
        sum_x += xj
        sum_y += yj
        hdx = tx - xj
        hdy = ty - yj
        hd2 = hdx * hdx + hdy * hdy
        if hd2 > eps_dist2:
            hd = _sqrt(hd2)
            unit_headings.append([hdx / hd, hdy / hd])
        else:
            unit_headings.append([hx0, hy0])
    cx = sum_x / float(parts)
    cy = sum_y / float(parts)
    fl_radius = (((max(ux) - min(ux)) + (max(uy) - min(uy))) / 5.0) if parts > 1 else 0.0
    return units, unit_headings, cx, cy, fl_radius


def physical_ship_count(
    ships: float,
    total_planet_ships: float,
    item_count: int,
    *,
    items_max: int = ITEMS_MAX,
    reserved: int = ITEMS_RESERVED,
) -> int:
    """Compute physical ship count for a launched fleet (Galcon 2 ``galcon_fleet.cpp`` / Galcon 3 ``galcon/fleet.go``).

    Matches the exact world item-table throttling formula:
    - ``items_max`` defaults to ``ITEMS_MAX = 4096`` and ``reserved`` defaults to ``ITEMS_RESERVED = 16``.
    - ``item_count`` is total occupied item-table slots: ``users + planets + fleets + physical_ship_units``.
    - ``total_planet_ships`` is the sum of non-negative ships on **planets only** (flying fleets excluded),
      counted **before** the fleet leaves its source planet.
    - Returns ``0`` if ``ships < 1.0 - TIE_EPS``; otherwise returns at least ``1`` (soft cap when table is full).
    """
    if ships < 1.0 - TIE_EPS:
        return 0
    avail = items_max - int(item_count) - int(reserved)
    if avail <= 0:
        avail = 0
    avail //= 2
    parts = int(ships)
    parts = int(min(parts, math.sqrt(17.0 * ships)))
    if total_planet_ships > 0.0:
        parts = int(min(parts, avail * ships / total_planet_ships))
    return max(1, parts)


def g3_effective_dt(sub_dt: float) -> float:
    """Galcon 3 tick-rate correction ``y(x)`` from ``galcon/swarm.go``."""
    x = max(1.0, 60.0 * float(sub_dt))
    y = 0.9402128 + (1.016817 - 0.9402128) / (1.0 + (x / 3.109748) ** 1.120355)
    return float(sub_dt) * y


def physical_ship_count_g3(ships: float) -> int:
    """Galcon 3 physical unit count: ``max(1, floor(min(ships, sqrt(17*ships))))`` (no item-table cap)."""
    if ships < 1.0 - TIE_EPS:
        return 0
    return max(1, int(math.floor(min(ships, math.sqrt(17.0 * ships)))))


_MASK64 = 0xFFFFFFFFFFFFFFFF


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _fleet_spawn_seed_g3(units: int, owner: int, fleet_id: int, source: int, target: int) -> int:
    h = 0x9E3779B97F4A7C15
    for v in (units & 0xFFFFFFFF, owner & 0xFFFFFFFF, fleet_id & 0xFFFFFFFF, source & 0xFFFFFFFF, target & 0xFFFFFFFF):
        h = _splitmix64(h ^ v)
    return h


def _trunc_div(a: int, b: int) -> int:
    """Integer division truncating toward zero, matching Go/C++ ``a / b``."""
    if a < 0:
        return -((-a) // b)
    return a // b


def _div_away(a: int, b: int) -> int:
    if a < 0:
        return -((-a + b - 1) // b)
    return (a + b - 1) // b


def spawn_fleet_units_g3(
    parts: int,
    owner: int,
    fid: int,
    src_id: int,
    dst_id: int,
    src_x: float,
    src_y: float,
    src_radius: float,
    dst_x: float,
    dst_y: float,
    *,
    ship_radius: float = SHIP_RADIUS,
    fleet_speed: float = DEFAULT_FLEET_SPEED,
    fleet_radius_base: float = 6.0,
) -> Tuple[List[List[float]], List[List[float]], List[float], List[float], float, float, float]:
    """Bit-exact Python port of Galcon 3 ``fleet_spawn.go`` + ``unitInit`` 6 pre-steps of ``1/40s``."""
    fx = 256
    spawn_gap = 1.0
    spawn_lead = 5.0
    settle_passes = 256

    px = int(src_x * fx)
    py = int(src_y * fx)
    r = int(src_radius * fx)

    ux_v = fx
    uy_v = 0
    dx = int(dst_x * fx) - px
    dy = int(dst_y * fx) - py
    d0 = math.isqrt(dx * dx + dy * dy)
    if d0 > 0:
        ux_v = _trunc_div(dx * fx, d0)
        uy_v = _trunc_div(dy * fx, d0)
    lead = int(spawn_lead * fx)

    rng_state = _fleet_spawn_seed_g3(parts, owner, fid, src_id, dst_id)
    edge = r + lead
    cx_i = _trunc_div(ux_v * edge, fx)
    cy_i = _trunc_div(uy_v * edge, fx)
    blast = int(ship_radius * math.sqrt(float(parts)) * fx)

    pos_x = [0] * parts
    pos_y = [0] * parts
    for i in range(parts):
        while True:
            rng_state = _splitmix64(rng_state)
            r1 = rng_state % 2000
            rng_state = _splitmix64(rng_state)
            r2 = rng_state % 2000
            ix = _trunc_div((r1 - 1000) * blast, 1000)
            iy = _trunc_div((r2 - 1000) * blast, 1000)
            if ix * ix + iy * iy <= blast * blast:
                pos_x[i] = cx_i + ix
                pos_y[i] = cy_i + iy
                break

    min_d = int((2.0 * ship_radius + spawn_gap) * fx)
    clear = r + int((ship_radius + spawn_gap) * fx)
    slack = int(spawn_gap * fx / 2.0)
    near_d = min_d - slack
    near_d2 = near_d * near_d
    inside_d2 = (clear - slack) * (clear - slack)

    order = list(range(parts))
    for _pass in range(settle_passes):
        moved = False
        order.sort(key=lambda idx: (pos_x[idx], idx))
        for oi in range(parts):
            i = order[oi]
            for oj in range(oi + 1, parts):
                j = order[oj]
                ddx = pos_x[j] - pos_x[i]
                if ddx >= min_d:
                    break
                ddy = pos_y[j] - pos_y[i]
                dd = ddx * ddx + ddy * ddy
                if dd >= near_d2:
                    continue
                d = math.isqrt(dd)
                if d == 0:
                    ddx = -uy_v
                    ddy = ux_v
                    d = fx
                push = ((min_d - d) // 2) + 1
                px_d = _div_away(ddx * push, d)
                py_d = _div_away(ddy * push, d)
                pos_x[i] -= px_d
                pos_y[i] -= py_d
                pos_x[j] += px_d
                pos_y[j] += py_d
                moved = True

        for i in range(parts):
            pxi = pos_x[i]
            pyi = pos_y[i]
            if pxi * pxi + pyi * pyi >= inside_d2:
                continue
            moved = True
            along = _trunc_div(pxi * ux_v + pyi * uy_v, fx)
            if along < 0:
                side = math.isqrt(clear * clear - along * along)
                if pyi * ux_v - pxi * uy_v < 0:
                    side = -side
                pxi = _trunc_div(along * ux_v - side * uy_v, fx)
                pyi = _trunc_div(along * uy_v + side * ux_v, fx)
            d = math.isqrt(pxi * pxi + pyi * pyi)
            if d == 0:
                pxi = ux_v
                pyi = uy_v
                d = fx
            pos_x[i] = _trunc_div(pxi * (clear + 2), d)
            pos_y[i] = _trunc_div(pyi * (clear + 2), d)

        if not moved:
            break

    order = list(range(parts))
    order.sort(key=lambda idx: (-(pos_x[idx] * ux_v + pos_y[idx] * uy_v), idx))

    lx = px - _trunc_div(ux_v * lead, fx)
    ly = py - _trunc_div(uy_v * lead, fx)
    pre_step = float(fleet_speed) * (1.0 / 40.0)
    tx = float(dst_x)
    ty = float(dst_y)

    units: List[List[float]] = []
    unit_headings: List[List[float]] = []
    u_px_out: List[float] = []
    u_py_out: List[float] = []
    sum_x = 0.0
    sum_y = 0.0
    min_x = 1e300
    max_x = -1e300
    min_y = 1e300
    max_y = -1e300
    _sqrt = math.sqrt
    fx_f = float(fx)

    for i in order:
        x = float(lx + pos_x[i]) / fx_f
        y = float(ly + pos_y[i]) / fx_f
        ppx = x
        ppy = y
        hx = 1.0
        hy = 0.0
        for _stp in range(6):
            ppx = x
            ppy = y
            hdx = tx - x
            hdy = ty - y
            hd2 = hdx * hdx + hdy * hdy
            if hd2 > _EPS_DIST2:
                hd = _sqrt(hd2)
                hx = hdx / hd
                hy = hdy / hd
            x += hx * pre_step
            y += hy * pre_step
        units.append([x, y])
        unit_headings.append([hx, hy])
        u_px_out.append(ppx)
        u_py_out.append(ppy)
        sum_x += x
        sum_y += y
        if x < min_x:
            min_x = x
        if x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        if y > max_y:
            max_y = y

    cx = sum_x / float(parts)
    cy = sum_y / float(parts)
    fl_radius = float(fleet_radius_base) + (((max_x - min_x) + (max_y - min_y)) / 5.0)
    return units, unit_headings, u_px_out, u_py_out, cx, cy, fl_radius


@dataclass(frozen=True)
class SendOrder:
    src_id: int
    dst_id: int
    percent: Union[int, float]  # [1..100] int in G2, (0..100] float/int in G3


@dataclass(frozen=True)
class RedirOrder:
    fleet_id: int
    dst_id: int  # matching gbots `/REDIR FLEET_ID TARGET`


Order = Union[SendOrder, RedirOrder]


def planet_radius_from_production(
    production: float,
    *,
    rules_profile: Optional[Union[str, RulesProfile]] = None,
) -> float:
    """Planet radius from production (G2 classic by default, or according to ``rules_profile``)."""
    if rules_profile is not None:
        return get_rules_profile(rules_profile).planet_radius_fn(float(production))
    return max(12.0, (float(production) * 12.0 / 5.0 + 168.0) / 17.0)


def _axis_bounds(radius: float, span: float) -> Tuple[float, float]:
    """Legal symmetric ``[lo, hi]`` planet-center bounds along one map axis."""
    margin = float(radius) + PLANET_SETTLE_PADDING
    if span - 2.0 * margin >= 0.0:
        return margin, span - margin
    fallback = float(radius) + 2.0
    if span - 2.0 * fallback >= 0.0:
        return fallback, span - fallback
    mid = span * 0.5
    return mid, mid


def _clone_planets(planets: Sequence[Planet]) -> List[Planet]:
    return [
        Planet(p.id, p.owner, float(p.ships), float(p.x), float(p.y), float(p.production), float(p.radius))
        for p in planets
    ]


def _planets_clearance_ok(
    planets: Sequence[Planet],
    min_gap: float = MIN_PLANET_GAP,
    tol: float = 1e-6,
) -> bool:
    n = len(planets)
    for i in range(n):
        pi = planets[i]
        for j in range(i + 1, n):
            pj = planets[j]
            if math.hypot(pi.x - pj.x, pi.y - pj.y) < pi.radius + pj.radius + min_gap - tol:
                return False
    return True


def settle_planets(
    planets: Sequence[Planet],
    width: float,
    height: float,
    min_gap: float = MIN_PLANET_GAP,
    symmetric: bool = True,
    max_iters: int = 30,
) -> bool:
    """Iteratively push overlapping / too-close planets apart to enforce ``min_gap`` clearance.

    Matches Galcon 2's ``planets_settle`` and ``origin/galcon-test2``'s relaxation loop:
    - Keeps every planet within ``[r + SHIP_RADIUS, span - r - SHIP_RADIUS]`` (falling back to
      ``[r + 2.0, span - r - 2.0]`` only if the map is too small for the full margin).
    - When ``symmetric=True``, preserves exact 180-degree rotational symmetry
      (``x_a + x_b == width``, ``y_a + y_b == height``) for symmetric pairs and pins any odd
      center planet at ``(width / 2, height / 2)``.

    Mutates ``planets`` in place and returns ``True`` if all pairs satisfy clearance.
    """
    n = len(planets)
    if n == 0:
        return True
    width = float(width)
    height = float(height)
    cx, cy = width * 0.5, height * 0.5
    min_gap = float(min_gap)

    pairs: List[Tuple[int, int]] = []
    center_indices: List[int] = []
    free_indices: List[int] = []

    if symmetric:
        used = [False] * n
        for i in range(0, n - 1, 2):
            pa, pb = planets[i], planets[i + 1]
            if (
                abs((pa.x + pb.x) - width) <= 1e-3
                and abs((pa.y + pb.y) - height) <= 1e-3
                and abs(pa.radius - pb.radius) <= 1e-3
            ):
                pairs.append((i, i + 1))
                used[i] = used[i + 1] = True
        for i in range(n):
            if used[i]:
                continue
            pa = planets[i]
            for j in range(i + 1, n):
                if used[j]:
                    continue
                pb = planets[j]
                if (
                    abs((pa.x + pb.x) - width) <= 1e-3
                    and abs((pa.y + pb.y) - height) <= 1e-3
                    and abs(pa.radius - pb.radius) <= 1e-3
                ):
                    pairs.append((i, j))
                    used[i] = used[j] = True
                    break
        for i in range(n):
            if used[i]:
                continue
            p = planets[i]
            if abs(p.x - cx) <= 1e-3 and abs(p.y - cy) <= 1e-3:
                center_indices.append(i)
            else:
                free_indices.append(i)
    else:
        free_indices = list(range(n))

    center_set = set(center_indices)

    # Snap bounds and exact 180-degree symmetry before iterating
    for i in center_indices:
        planets[i].x = cx
        planets[i].y = cy
    for a, b in pairs:
        pa, pb = planets[a], planets[b]
        lo_x, hi_x = _axis_bounds(pa.radius, width)
        lo_y, hi_y = _axis_bounds(pa.radius, height)
        pa.x = max(lo_x, min(hi_x, float(pa.x)))
        pa.y = max(lo_y, min(hi_y, float(pa.y)))
        pb.x = width - pa.x
        pb.y = height - pa.y
    for i in free_indices:
        pi = planets[i]
        lo_x, hi_x = _axis_bounds(pi.radius, width)
        lo_y, hi_y = _axis_bounds(pi.radius, height)
        pi.x = max(lo_x, min(hi_x, float(pi.x)))
        pi.y = max(lo_y, min(hi_y, float(pi.y)))

    eps_tol = 1e-7
    nudge_eps = 1e-3
    max_step = max(min_gap, 0.25 * min(width, height))

    def _repulsion_for(idx: int, it: int) -> Tuple[float, float, bool]:
        pi = planets[idx]
        dx_total = 0.0
        dy_total = 0.0
        hit = False
        for j in range(n):
            if j == idx:
                continue
            pj = planets[j]
            dx = pi.x - pj.x
            dy = pi.y - pj.y
            dist = math.hypot(dx, dy)
            min_dist = pi.radius + pj.radius + min_gap
            if dist < min_dist - eps_tol:
                overlap = min_dist - dist
                if dist < 1e-6:
                    angle = idx * 2.399963229728653 + j * 0.7319 + it * 1.13
                    ux, uy = math.cos(angle), math.sin(angle)
                else:
                    ux = dx / dist
                    uy = dy / dist
                frac = 1.0 if j in center_set else 0.5
                step = frac * overlap + nudge_eps
                dx_total += ux * step
                dy_total += uy * step
                hit = True
        mag = math.hypot(dx_total, dy_total)
        if mag > max_step:
            scale = max_step / mag
            dx_total *= scale
            dy_total *= scale
        return dx_total, dy_total, hit

    for it in range(max(1, int(max_iters))):
        moved = False
        pair_disp: List[Tuple[float, float]] = []
        free_disp: List[Tuple[float, float]] = []

        for a, b in pairs:
            dxa, dya, ha = _repulsion_for(a, it)
            if free_indices:
                dxb, dyb, hb = _repulsion_for(b, it)
                dx = 0.5 * (dxa - dxb)
                dy = 0.5 * (dya - dyb)
                if ha or hb:
                    moved = True
            else:
                dx, dy = dxa, dya
                if ha:
                    moved = True
            pair_disp.append((dx, dy))

        for idx in free_indices:
            dx, dy, hit = _repulsion_for(idx, it)
            if hit:
                moved = True
            free_disp.append((dx, dy))

        if not moved:
            return _planets_clearance_ok(planets, min_gap=min_gap)

        for (a, b), (dx, dy) in zip(pairs, pair_disp):
            if dx == 0.0 and dy == 0.0:
                continue
            pa, pb = planets[a], planets[b]
            lo_x, hi_x = _axis_bounds(pa.radius, width)
            lo_y, hi_y = _axis_bounds(pa.radius, height)
            pa.x = max(lo_x, min(hi_x, pa.x + dx))
            pa.y = max(lo_y, min(hi_y, pa.y + dy))
            pb.x = width - pa.x
            pb.y = height - pa.y

        for idx, (dx, dy) in zip(free_indices, free_disp):
            if dx == 0.0 and dy == 0.0:
                continue
            pi = planets[idx]
            lo_x, hi_x = _axis_bounds(pi.radius, width)
            lo_y, hi_y = _axis_bounds(pi.radius, height)
            pi.x = max(lo_x, min(hi_x, pi.x + dx))
            pi.y = max(lo_y, min(hi_y, pi.y + dy))

    return _planets_clearance_ok(planets, min_gap=min_gap)


def symmetric_planet_count(num_planets: int, num_players: int = DEFAULT_NUM_PLAYERS) -> int:
    """Round ``num_planets`` down modulo ``num_players`` (at least ``num_players``) for fair symmetric maps."""
    n_players = max(1, int(num_players))
    req = int(num_planets)
    return max(n_players, req - (req % n_players))


def resolve_map_dimensions(
    *,
    num_planets: int = DEFAULT_NUM_PLANETS,      # Reasonable range: 8..80 (1v1: 14..32; FFA/large: 36..65)
    num_players: int = DEFAULT_NUM_PLAYERS,      # Reasonable range: 2..12 (default: 2)
    symmetric: bool = True,                      # True for 180-deg fair 1v1, False for asymmetric maps
    width: Optional[float] = None,               # Reasonable range: 300..1400 u (default: 480 when not auto-sizing)
    height: Optional[float] = None,              # Reasonable range: 200..900 u (default: 320 when not auto-sizing)
    density: Optional[Union[str, float]] = None, # Preset ('dense','tight','standard','open','sparse') or u^2/planet (reasonable: 6,000..15,000; hard floor: >= 4,500)
    auto_size: Optional[Union[bool, str]] = None,# None/False (fixed WxH), True (default 9800 u^2/p, 3:2), or preset ('g2_botwar','g2_1v1','g2_classic','g2_wide_1v1','g2_large')
    aspect_ratio: Optional[float] = None,        # Reasonable range: 1.0..2.0 (classic G2: 1.5 [3:2] or 4/3 [1.33]; hard bounds: 0.5..4.0)
) -> Tuple[float, float]:
    """Resolve concrete ``(width, height)`` from explicit dimensions, ``density``, and/or ``auto_size`` presets.

    Auto-sizing scales map dimensions with ``sqrt(N)`` to hold area-per-planet constant::

        width  = max(min_width,  round(sqrt(area_per_planet * N * aspect_ratio)))
        height = max(min_height, round(sqrt(area_per_planet * N / aspect_ratio)))

    When neither ``density`` nor ``auto_size`` is set, missing ``width``/``height`` fall back to
    ``DEFAULT_MAP_WIDTH`` (480) and ``DEFAULT_MAP_HEIGHT`` (320) for full backwards compatibility.
    """
    use_auto = bool(auto_size) or (density is not None)
    if use_auto and (width is not None or height is not None):
        raise ValueError(
            "Cannot specify explicit width/height together with density or auto_size; "
            "omit width and height to let density/auto_size compute map dimensions."
        )

    if aspect_ratio is not None:
        ar_val = float(aspect_ratio)
        if not math.isfinite(ar_val) or ar_val < MIN_MAP_ASPECT_RATIO or ar_val > MAX_MAP_ASPECT_RATIO:
            raise ValueError(
                f"Invalid aspect_ratio={aspect_ratio!r} "
                f"(must be in [{MIN_MAP_ASPECT_RATIO:g}, {MAX_MAP_ASPECT_RATIO:g}]; "
                f"reasonable range: 1.0..2.0, classic G2: 1.5)."
            )
    else:
        ar_val = None

    if not use_auto:
        if width is not None:
            w = float(width)
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"Invalid map width={width!r} (must be positive; reasonable range: 300..1400).")
        else:
            w = None
        if height is not None:
            h = float(height)
            if not math.isfinite(h) or h <= 0.0:
                raise ValueError(f"Invalid map height={height!r} (must be positive; reasonable range: 200..900).")
        else:
            h = None

        if w is not None and h is not None:
            return w, h
        if w is not None:
            return w, float(round(w / ar_val)) if ar_val is not None else float(DEFAULT_MAP_HEIGHT)
        if h is not None:
            return float(round(h * ar_val)) if ar_val is not None else float(DEFAULT_MAP_WIDTH), h
        if ar_val is not None:
            base_area = float(DEFAULT_MAP_WIDTH) * float(DEFAULT_MAP_HEIGHT)
            return float(round(math.sqrt(base_area * ar_val))), float(round(math.sqrt(base_area / ar_val)))
        return float(DEFAULT_MAP_WIDTH), float(DEFAULT_MAP_HEIGHT)

    # Start from auto_size preset (if named) or standard defaults.
    area_per_planet = float(DEFAULT_AREA_PER_PLANET)
    resolved_ar = float(DEFAULT_MAP_ASPECT_RATIO)
    min_w = float(DEFAULT_MIN_AUTO_WIDTH)
    min_h = float(DEFAULT_MIN_AUTO_HEIGHT)

    if isinstance(auto_size, str):
        preset_key = auto_size.strip().lower()
        if preset_key not in MAP_AUTO_SIZE_PRESETS:
            valid = ", ".join(MAP_AUTO_SIZE_PRESETS.keys())
            raise ValueError(f"Unknown auto_size preset {auto_size!r} (valid presets: {valid}).")
        area_per_planet, resolved_ar, min_w, min_h = MAP_AUTO_SIZE_PRESETS[preset_key]
    elif auto_size is not None and not isinstance(auto_size, bool):
        raise ValueError(
            f"Invalid auto_size={auto_size!r} "
            f"(expected bool or preset name: {', '.join(MAP_AUTO_SIZE_PRESETS.keys())})."
        )

    # Explicit density overrides auto_size's default density.
    if density is not None:
        if isinstance(density, str):
            dens_key = density.strip().lower()
            if dens_key not in MAP_DENSITY_PRESETS:
                valid = ", ".join(MAP_DENSITY_PRESETS.keys())
                raise ValueError(
                    f"Unknown density preset {density!r} "
                    f"(valid presets: {valid}, or pass area-per-planet in u^2/planet, e.g. 7000 or 9800)."
                )
            area_per_planet = float(MAP_DENSITY_PRESETS[dens_key])
        else:
            area_per_planet = float(density)
            if not math.isfinite(area_per_planet) or area_per_planet < MIN_AREA_PER_PLANET:
                valid = ", ".join(MAP_DENSITY_PRESETS.keys())
                raise ValueError(
                    f"Invalid density={density!r} u^2/planet "
                    f"(must be >= {MIN_AREA_PER_PLANET:g}; reasonable tactical range: "
                    f"{RECOMMENDED_AREA_PER_PLANET_MIN:g}..{RECOMMENDED_AREA_PER_PLANET_MAX:g}, "
                    f"or use a preset: {valid})."
                )

    if ar_val is not None:
        resolved_ar = ar_val

    n_players = max(1, int(num_players))
    if symmetric:
        eff_n = symmetric_planet_count(num_planets, n_players)
        if eff_n % 2 == 1 and eff_n - n_players >= 2:
            eff_n -= n_players
    else:
        eff_n = max(n_players, int(num_planets))

    total_area = area_per_planet * float(eff_n)
    w = max(min_w, float(round(math.sqrt(total_area * resolved_ar))))
    h = max(min_h, float(round(math.sqrt(total_area / resolved_ar))))
    return w, h


def generate_galcon_map(
    *,
    seed: int = 42,
    num_planets: int = DEFAULT_NUM_PLANETS,      # Reasonable range: 8..80 (1v1 competitive: 14..32; FFA/large: 36..65)
    num_players: int = DEFAULT_NUM_PLAYERS,      # Reasonable range: 2..12 (currently 2P default)
    width: Optional[float] = None,               # Reasonable range: 300..1400 u (default: 480 when not auto-sizing)
    height: Optional[float] = None,              # Reasonable range: 200..900 u (default: 320 when not auto-sizing)
    density: Optional[Union[str, float]] = None, # Preset ('dense','tight','standard','open','sparse') or u^2/planet (reasonable: 6,000..15,000; floor >= 4,500)
    auto_size: Optional[Union[bool, str]] = None,# None/False, True, or preset ('g2_botwar','g2_1v1','g2_classic','g2_wide_1v1','g2_large')
    aspect_ratio: Optional[float] = None,        # Reasonable range: 1.0..2.0 (classic G2: 1.5 [3:2] or 4/3 [1.33])
    home_ships: float = 100.0,                   # Reasonable range: 50..200 (standard G2/G3: 100)
    home_prod: float = 100.0,                    # Reasonable range: 50..150 (standard G2/G3: 100; mod_botwar large: 125)
    neutral_ships_min: int = NEUTRAL_SHIPS_MIN,  # Reasonable range: 0..20 (standard G2/G3: 0)
    neutral_ships_max: int = NEUTRAL_SHIPS_MAX,  # Reasonable range: 20..100 (standard G2: 45..50; G3: 50)
    neutral_prod_min: int = NEUTRAL_PROD_MIN,    # Reasonable range: 5..50 (standard G2/G3: 15; fair 1v1: 20)
    neutral_prod_max: int = NEUTRAL_PROD_MAX,    # Reasonable range: 50..150 (standard G2/G3: 100)
    symmetric: bool = True,                      # True for 180-deg rotational symmetry (fair 1v1), False for asymmetric
    rules_profile: Optional[Union[str, RulesProfile]] = None,
) -> List[Planet]:
    """Generate a balanced 2P Galcon map (180-degree rotationally symmetric by default).

    When ``symmetric=True``, extra remainder planets modulo ``num_players`` are dropped so
    symmetric 1v1 maps always have strictly even planet counts with no central odd planet at
    ``(width / 2, height / 2)``.

    Pass ``density`` (preset name or u^2/planet) and/or ``auto_size`` (``True`` or preset name)
    instead of explicit ``width``/``height`` to derive dimensions automatically from ``num_planets``.
    """
    n_ships_lo = int(neutral_ships_min)
    n_ships_hi = int(neutral_ships_max)
    n_prod_lo = int(neutral_prod_min)
    n_prod_hi = int(neutral_prod_max)
    if n_ships_lo < 0 or n_ships_hi < n_ships_lo:
        raise ValueError(f"Invalid neutral ship range: [{n_ships_lo}, {n_ships_hi}]")
    if n_prod_lo < 0 or n_prod_hi < n_prod_lo:
        raise ValueError(f"Invalid neutral production range: [{n_prod_lo}, {n_prod_hi}]")

    width, height = resolve_map_dimensions(
        num_planets=num_planets,
        num_players=num_players,
        symmetric=symmetric,
        width=width,
        height=height,
        density=density,
        auto_size=auto_size,
        aspect_ratio=aspect_ratio,
    )

    rng = random.Random(seed)
    cx, cy = width * 0.5, height * 0.5
    min_gap = MIN_PLANET_GAP
    home_r = planet_radius_from_production(home_prod, rules_profile=rules_profile)

    # Place P1 and P2 homes symmetrically on an outer ellipse within legal map bounds
    h_min_x, _ = _axis_bounds(home_r, width)
    h_min_y, _ = _axis_bounds(home_r, height)
    rx_max = max(0.0, cx - h_min_x)
    ry_max = max(0.0, cy - h_min_y)
    min_home_center_dist = home_r + 0.5 * min_gap

    hx, hy = cx, cy
    placed_home = False
    for _ in range(64):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        rx = rx_max * rng.uniform(0.70, 0.90)
        ry = ry_max * rng.uniform(0.70, 0.90)
        dx = rx * math.cos(angle)
        dy = ry * math.sin(angle)
        d_center = math.hypot(dx, dy)
        if 1e-6 < d_center < min_home_center_dist:
            scale = min_home_center_dist / d_center
            cand_dx = dx * scale
            cand_dy = dy * scale
            if abs(cand_dx) <= rx_max + 1e-9 and abs(cand_dy) <= ry_max + 1e-9:
                dx, dy = cand_dx, cand_dy
                d_center = math.hypot(dx, dy)
        if d_center >= min_home_center_dist - 1e-9:
            hx = cx + max(-rx_max, min(rx_max, dx))
            hy = cy + max(-ry_max, min(ry_max, dy))
            placed_home = True
            break
    if not placed_home:
        if rx_max >= ry_max:
            hx, hy = cx + rx_max, cy
        else:
            hx, hy = cx, cy + ry_max

    home1 = Planet(id=1, owner=1, ships=float(home_ships), x=hx, y=hy, production=float(home_prod), radius=home_r)
    home2 = Planet(
        id=2,
        owner=2,
        ships=float(home_ships),
        x=width - hx,
        y=height - hy,
        production=float(home_prod),
        radius=home_r,
    )

    if symmetric:
        n_players = max(1, int(num_players))
        effective_planets = symmetric_planet_count(num_planets, n_players)
        # 2-player 180-degree rotational symmetry places planets strictly in mirror pairs with no center planet.
        if effective_planets % 2 == 1 and effective_planets - n_players >= 2:
            effective_planets -= n_players
        target_neutrals = max(0, effective_planets - 2)
        pairs = target_neutrals // 2
        pair_planets: List[Planet] = [home1, home2]

        for _ in range(pairs):
            prod = float(rng.randint(n_prod_lo, n_prod_hi))
            r = planet_radius_from_production(prod, rules_profile=rules_profile)
            ships = float(rng.randint(n_ships_lo, n_ships_hi))
            lo_x, hi_x = _axis_bounds(r, width)
            lo_y, hi_y = _axis_bounds(r, height)
            placed = False
            best_margin = -1e18
            best_xy: Optional[Tuple[float, float]] = None

            for _attempt in range(160):
                x = rng.uniform(lo_x, hi_x)
                y = rng.uniform(lo_y, hi_y)
                mx, my = width - x, height - y
                min_clear = math.hypot(x - mx, y - my) - (2.0 * r + min_gap)
                if min_clear > best_margin or min_clear >= 0.0:
                    for p in pair_planets:
                        c1 = math.hypot(x - p.x, y - p.y) - (r + p.radius + min_gap)
                        if c1 < min_clear:
                            min_clear = c1
                            if min_clear < best_margin and min_clear < 0.0:
                                break
                        c2 = math.hypot(mx - p.x, my - p.y) - (r + p.radius + min_gap)
                        if c2 < min_clear:
                            min_clear = c2
                            if min_clear < best_margin and min_clear < 0.0:
                                break
                    if min_clear >= 0.0:
                        pair_planets.append(Planet(id=0, owner=0, ships=ships, x=x, y=y, production=prod, radius=r))
                        pair_planets.append(Planet(id=0, owner=0, ships=ships, x=mx, y=my, production=prod, radius=r))
                        placed = True
                        break
                    if min_clear > best_margin:
                        best_margin = min_clear
                        best_xy = (x, y)

            if not placed and best_xy is not None:
                bx, by = best_xy
                trial = _clone_planets(pair_planets)
                trial.append(Planet(id=0, owner=0, ships=ships, x=bx, y=by, production=prod, radius=r))
                trial.append(
                    Planet(id=0, owner=0, ships=ships, x=width - bx, y=height - by, production=prod, radius=r)
                )
                if settle_planets(trial, width, height, min_gap=min_gap, symmetric=True, max_iters=30):
                    pair_planets = trial
                    placed = True
            if not placed:
                continue

        planets: List[Planet] = list(pair_planets)
    else:
        target_neutrals = max(2, int(num_planets) - 2)
        planets = [home1, home2]
        for _ in range(target_neutrals):
            prod = float(rng.randint(n_prod_lo, n_prod_hi))
            r = planet_radius_from_production(prod, rules_profile=rules_profile)
            ships = float(rng.randint(n_ships_lo, n_ships_hi))
            lo_x, hi_x = _axis_bounds(r, width)
            lo_y, hi_y = _axis_bounds(r, height)
            placed = False
            best_margin = -1e18
            best_xy = None

            for _attempt in range(160):
                x = rng.uniform(lo_x, hi_x)
                y = rng.uniform(lo_y, hi_y)
                min_clear = 1e18
                for p in planets:
                    c1 = math.hypot(x - p.x, y - p.y) - (r + p.radius + min_gap)
                    if c1 < min_clear:
                        min_clear = c1
                        if min_clear < best_margin and min_clear < 0.0:
                            break
                if min_clear >= 0.0:
                    planets.append(Planet(id=0, owner=0, ships=ships, x=x, y=y, production=prod, radius=r))
                    placed = True
                    break
                if min_clear > best_margin:
                    best_margin = min_clear
                    best_xy = (x, y)

            if not placed and best_xy is not None:
                bx, by = best_xy
                trial = _clone_planets(planets)
                trial.append(Planet(id=0, owner=0, ships=ships, x=bx, y=by, production=prod, radius=r))
                if settle_planets(trial, width, height, min_gap=min_gap, symmetric=False, max_iters=30):
                    planets = trial
                    placed = True
            if not placed:
                continue

    settle_planets(planets, width, height, min_gap=min_gap, symmetric=symmetric, max_iters=30)
    while len(planets) > 2 and not _planets_clearance_ok(planets, min_gap=min_gap):
        if symmetric:
            if len(planets) >= 4:
                planets.pop()
                planets.pop()
            else:
                break
        else:
            planets.pop()
        settle_planets(planets, width, height, min_gap=min_gap, symmetric=symmetric, max_iters=30)

    for idx, p in enumerate(planets, start=1):
        p.id = idx

    return planets


class GalconSim:
    """Fast, cloneable Galcon simulation engine with send & mid-flight redirect support."""

    def __init__(
        self,
        planets: Sequence[Planet],
        fleets: Sequence[Fleet] = (),
        *,
        width: float = DEFAULT_MAP_WIDTH,
        height: float = DEFAULT_MAP_HEIGHT,
        fleet_speed: float = DEFAULT_FLEET_SPEED,
        tick_dt: float = DEFAULT_TICK_DT,
        max_ticks: int = DEFAULT_MAX_TICKS,
        tick: int = 0,
        next_fleet_id: int = 1000,
        allow_redirect: bool = True,
        physics_substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
        use_cpp: Optional[bool] = None,
        single_owner_seconds: float = 0.0,
        rules_profile: Union[str, RulesProfile] = G2_CLASSIC,
        single_owner_end_seconds: Optional[float] = None,
        player_teams: Optional[Dict[int, int]] = None,
    ) -> None:
        prof = get_rules_profile(rules_profile)
        self.rules_profile: RulesProfile = prof
        self.rules_mode: int = int(prof.rules_mode)
        self.use_tangent_slide: bool = bool(prof.use_tangent_slide)
        self.use_g3_fleet_spawn: bool = bool(prof.use_g3_fleet_spawn)
        self.exact_float_sends: bool = bool(prof.exact_float_sends)
        self.use_item_table_cap: bool = bool(prof.use_item_table_cap)
        self.fleet_radius_base: float = float(prof.fleet_radius_base)
        self.stuck_jitter_seconds: float = float(prof.stuck_jitter_seconds)
        self.ship_sep_dist: float = float(prof.ship_sep_dist)
        self.tick_rate_correction: bool = bool(prof.tick_rate_correction)
        self.single_owner_end_seconds: float = (
            float(single_owner_end_seconds)
            if single_owner_end_seconds is not None
            else float(prof.single_owner_end_seconds)
        )
        self.player_teams: Dict[int, int] = {0: 0}
        if player_teams:
            for k, v in player_teams.items():
                self.player_teams[int(k)] = int(v)

        self.planets: Dict[int, Planet] = {
            p.id: Planet(
                p.id,
                p.owner,
                float(p.ships),
                float(p.x),
                float(p.y),
                float(p.production),
                float(p.radius),
                int(getattr(p, "flags", 0)),
                float(getattr(p, "region", 0.0)),
            )
            for p in planets
        }
        self.fleets: Dict[int, Fleet] = {}
        for f in fleets:
            fx = float(f.x)
            fy = float(f.y)
            if f.units:
                units = [[float(u[0]), float(u[1])] for u in f.units]
                num_units = len(units)
            else:
                num_units = max(1, int(f.num_units))
                units = _materialize_fleet_units(fx, fy, num_units)
            if f.unit_headings is not None and len(f.unit_headings) == num_units:
                unit_headings = [[float(h[0]), float(h[1])] for h in f.unit_headings]
            else:
                unit_headings = _materialize_unit_headings(units, self.planets.get(f.target))
            fl_new = Fleet(
                f.id,
                f.owner,
                float(f.ships),
                fx,
                fy,
                f.source,
                f.target,
                float(f.radius),
                num_units,
                units,
                unit_headings,
                float(getattr(f, "region", 0.0)),
            )
            for attr in ("_u_px", "_u_py", "_u_age", "_u_uid", "_u_tr", "_u_tc", "_u_slide_planet", "_u_collide_planet"):
                val = getattr(f, attr, None)
                if val is not None and len(val) == num_units:
                    setattr(fl_new, attr, list(val))
            self.fleets[f.id] = fl_new
        self.width = float(width)
        self.height = float(height)
        self.fleet_speed = float(fleet_speed)
        self.tick_dt = float(tick_dt)
        self.max_ticks = int(max_ticks)
        self.tick = int(tick)
        self.next_fleet_id = int(next_fleet_id)
        self.allow_redirect = bool(allow_redirect)
        self.physics_substeps = max(1, int(physics_substeps))
        self.use_cpp = bool(HAS_FAST_SIM_CPP) if use_cpp is None else bool(use_cpp and HAS_FAST_SIM_CPP)
        self.done = False
        self._winner = 0
        self.single_owner_seconds = max(0.0, float(single_owner_seconds))
        self.mode_state = None

    def team_of(self, owner: int) -> int:
        if owner <= 0:
            return 0
        return self.player_teams.get(owner, owner)

    def has_shared_teams(self) -> bool:
        return any(tm != pid and tm != 0 for pid, tm in self.player_teams.items() if pid > 0)

    def set_game_mode(
        self,
        mode: Union[str, int],
        *,
        mode_clock: float = 0.0,
        mode_timer: Optional[float] = None,
        rng_seed: int = 1,
        hill_idx: int = -1,
        player_teams: Optional[Dict[int, int]] = None,
    ) -> None:
        from .g3_modes import ModeState, parse_mode_name

        if player_teams:
            for k, v in player_teams.items():
                self.player_teams[int(k)] = int(v)
        mode_id = parse_mode_name(mode)
        timer_val = float(mode_timer) if mode_timer is not None else float(self.max_ticks) * self.tick_dt
        self.mode_state = ModeState.init_for_sim(
            self,
            mode_id,
            mode_clock=float(mode_clock),
            mode_timer=timer_val,
            rng_seed=int(rng_seed),
            hill_idx=int(hill_idx),
        )

    def get_mode_view(self):
        if self.mode_state is None:
            return None
        return self.mode_state.to_view(self)

    @classmethod
    def create(
        cls,
        *,
        seed: int = 42,
        num_planets: int = DEFAULT_NUM_PLANETS,      # Reasonable range: 8..80 (1v1: 14..32; FFA/large: 36..65)
        num_players: int = DEFAULT_NUM_PLAYERS,      # Reasonable range: 2..12 (default: 2)
        width: Optional[float] = None,               # Reasonable range: 300..1400 u (default: 480 when not auto-sizing)
        height: Optional[float] = None,              # Reasonable range: 200..900 u (default: 320 when not auto-sizing)
        density: Optional[Union[str, float]] = None, # Preset ('dense','tight','standard','open','sparse') or u^2/planet (reasonable: 6,000..15,000)
        auto_size: Optional[Union[bool, str]] = None,# None/False, True, or preset ('g2_botwar','g2_1v1','g2_classic','g2_wide_1v1','g2_large')
        aspect_ratio: Optional[float] = None,        # Reasonable range: 1.0..2.0 (classic G2: 1.5 [3:2] or 4/3 [1.33])
        fleet_speed: float = DEFAULT_FLEET_SPEED,
        tick_dt: float = DEFAULT_TICK_DT,
        max_ticks: int = DEFAULT_MAX_TICKS,
        symmetric: bool = True,
        allow_redirect: bool = True,
        physics_substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
        use_cpp: Optional[bool] = None,
        rules_profile: Union[str, RulesProfile] = G2_CLASSIC,
        game_mode: Optional[Union[str, int]] = None,
        map_generator: Optional[str] = None,
    ) -> "GalconSim":
        prof = get_rules_profile(rules_profile)
        if game_mode is not None:
            from .g3_modes import MODE_CLASSIC, create_g3_match, parse_mode_name

            mode_id = parse_mode_name(game_mode)
            if mode_id != MODE_CLASSIC:
                return create_g3_match(
                    mode_id,
                    seed=seed,
                    players=num_players,
                    planets=num_planets if num_planets != DEFAULT_NUM_PLANETS else None,
                    rules_profile=prof,
                    tick_dt=tick_dt,
                    physics_substeps=physics_substeps,
                    max_ticks=max_ticks if max_ticks != DEFAULT_MAX_TICKS else None,
                    use_cpp=use_cpp,
                )

        if map_generator is not None:
            gen_key = str(map_generator).strip().lower()
            if gen_key in ("saand", "philgen3", "g3_classic"):
                from .g3_maps import MapStyle, PresetConfig, g3_generate_map

                style_map = {
                    "saand": MapStyle.SAAND,
                    "philgen3": MapStyle.SYMMETRIC if symmetric else MapStyle.ASYMMETRIC,
                    "g3_classic": MapStyle.CLASSIC,
                }
                cfg = PresetConfig(
                    players=num_players,
                    planets=num_planets,
                    map_style=style_map[gen_key],
                    centered=False,
                    neutral_max_ships=float(prof.neutral_ships_max),
                )
                gmap = g3_generate_map(cfg, seed=int(seed))
                planets_g3 = [
                    Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius)
                    for p in gmap.planets
                ]
                return cls(
                    planets_g3,
                    width=gmap.bounds.w,
                    height=gmap.bounds.h,
                    fleet_speed=fleet_speed,
                    tick_dt=tick_dt,
                    max_ticks=max_ticks,
                    allow_redirect=allow_redirect,
                    physics_substeps=physics_substeps,
                    use_cpp=use_cpp,
                    rules_profile=prof,
                    single_owner_end_seconds=3.0 if num_players <= 2 else 30.0,
                )

        if prof.rules_mode != 0 and width is None and height is None and density is None and auto_size is None:
            resolved_w, resolved_h = g3_calculate_bounds(num_planets)
        else:
            resolved_w, resolved_h = resolve_map_dimensions(
                num_planets=num_planets,
                num_players=num_players,
                symmetric=symmetric,
                width=width,
                height=height,
                density=density,
                auto_size=auto_size,
                aspect_ratio=aspect_ratio,
            )
        planets = generate_galcon_map(
            seed=seed,
            num_planets=num_planets,
            num_players=num_players,
            width=resolved_w,
            height=resolved_h,
            neutral_ships_min=prof.neutral_ships_min,
            neutral_ships_max=prof.neutral_ships_max,
            neutral_prod_min=prof.neutral_prod_min,
            neutral_prod_max=prof.neutral_prod_max,
            symmetric=symmetric,
            rules_profile=prof,
        )
        return cls(
            planets,
            width=resolved_w,
            height=resolved_h,
            fleet_speed=fleet_speed,
            tick_dt=tick_dt,
            max_ticks=max_ticks,
            allow_redirect=allow_redirect,
            physics_substeps=physics_substeps,
            use_cpp=use_cpp,
            rules_profile=prof,
            single_owner_end_seconds=3.0 if num_players <= 2 else 30.0,
        )

    def clone(self, use_cpp: Optional[bool] = None) -> "GalconSim":
        sim = GalconSim(
            list(self.planets.values()),
            list(self.fleets.values()),
            width=self.width,
            height=self.height,
            fleet_speed=self.fleet_speed,
            tick_dt=self.tick_dt,
            max_ticks=self.max_ticks,
            tick=self.tick,
            next_fleet_id=self.next_fleet_id,
            allow_redirect=self.allow_redirect,
            physics_substeps=self.physics_substeps,
            use_cpp=self.use_cpp if use_cpp is None else use_cpp,
            rules_profile=self.rules_profile,
            single_owner_end_seconds=self.single_owner_end_seconds,
            player_teams=self.player_teams,
        )
        sim.done = self.done
        sim._winner = self._winner
        sim.single_owner_seconds = self.single_owner_seconds
        if hasattr(self, "_next_uid"):
            sim._next_uid = self._next_uid
        if self.mode_state is not None:
            sim.mode_state = self.mode_state.clone()
        return sim

    def item_count(self) -> int:
        """Current world item-table occupancy: users + planets + fleets + physical ship units."""
        return (
            BASE_ITEM_USERS
            + len(self.planets)
            + len(self.fleets)
            + sum(len(f.units) if f.units is not None else max(1, f.num_units) for f in self.fleets.values())
        )

    def eta_ticks(self, x1: float, y1: float, dst: Planet) -> int:
        """Exact unobstructed arrival ticks from ``(x1, y1)`` to ``dst`` touch-to-land boundary."""
        dx = dst.x - x1
        dy = dst.y - y1
        dist = max(0.0, math.sqrt(dx * dx + dy * dy) - dst.radius - SHIP_RADIUS)
        step_dist = self.fleet_speed * self.tick_dt
        return max(1, int(math.ceil((dist - ARRIVAL_EPS) / max(1e-6, step_dist))))

    def planet_eta_ticks(self, src: Planet, dst: Planet) -> int:
        """Exact unobstructed arrival ticks for a fleet launched from ``src`` edge to ``dst`` edge."""
        dx = dst.x - src.x
        dy = dst.y - src.y
        dist = max(0.0, math.sqrt(dx * dx + dy * dy) - src.radius - dst.radius - 2.0 * SHIP_RADIUS)
        step_dist = self.fleet_speed * self.tick_dt
        return max(1, int(math.ceil((dist - ARRIVAL_EPS) / max(1e-6, step_dist))))

    def _step_physics_python(self) -> None:
        """Advance production, physical ship separation, movement, planet pushout, and gradual combat."""
        planet_ids = sorted(self.planets.keys())
        planets = [self.planets[pid] for pid in planet_ids]
        n_planets = len(planets)
        if n_planets <= 0:
            return

        substeps = max(1, int(self.physics_substeps))
        nom_sub_dt = self.tick_dt / float(substeps)
        sub_dt = g3_effective_dt(nom_sub_dt) if self.tick_rate_correction else nom_sub_dt
        sub_step_dist = self.fleet_speed * sub_dt
        ship_radius = SHIP_RADIUS
        min_sep = float(self.ship_sep_dist)
        min_sep2 = min_sep * min_sep
        sep_k = SHIP_SEP_STIFFNESS
        half_k = 0.5 * sep_k
        max_sep_push = SHIP_SEP_MAX_DISP
        cap2 = max_sep_push * max_sep_push
        esc_eps = ANTIPODE_ESCAPE_TANGENT
        antipode_dot = ANTIPODE_DOT_THRESHOLD
        eps_dist2 = _EPS_DIST2
        golden_angle = _GOLDEN_ANGLE
        tie_eps = TIE_EPS
        rules_mode = int(self.rules_mode)
        use_tangent_slide = bool(self.use_tangent_slide)
        fleet_radius_base = float(self.fleet_radius_base)
        stuck_jitter_mod = (
            max(1, int(math.floor(float(self.stuck_jitter_seconds) / nom_sub_dt + 0.5)))
            if rules_mode != 0
            else STUCK_JITTER_MOD
        )
        has_shared_teams = self.has_shared_teams()
        team_of = self.team_of

        _sqrt = math.sqrt
        _cos = math.cos
        _sin = math.sin

        turn_rate = SHIP_TURN_RATE
        min_speed_factor = SHIP_TURN_MIN_SPEED_FACTOR
        max_turn = turn_rate * sub_dt
        instant_turn = turn_rate <= 0.0 or max_turn >= math.pi
        if instant_turn:
            cos_max = -2.0
            sin_max = 0.0
        else:
            cos_max = _cos(max_turn)
            sin_max = _sin(max_turn)

        p_x = [p.x for p in planets]
        p_y = [p.y for p in planets]
        p_radius = [p.radius for p in planets]
        p_flags = [int(p.flags) for p in planets]
        p_min_r = [p.radius + ship_radius for p in planets]
        p_min_r2 = [mr * mr for mr in p_min_r]
        p_land_r = [mr + ARRIVAL_EPS for mr in p_min_r]
        p_land_r2_guard = [(lr + 1e-6) * (lr + 1e-6) for lr in p_land_r]
        p_prod_sub = [(p.production / PRODUCTION_DIVISOR) * sub_dt for p in planets]
        max_mr = max(p_min_r)

        fleets = list(self.fleets.values())
        n_fleets = len(fleets)

        if n_fleets == 0:
            for _s in range(substeps):
                for i in range(n_planets):
                    p = planets[i]
                    if p.owner > 0:
                        p.ships += p_prod_sub[i]
            return

        id_to_idx = {p.id: i for i, p in enumerate(planets)}
        fl_ux: List[List[float]] = []
        fl_uy: List[List[float]] = []
        fl_uhx: List[List[float]] = []
        fl_uhy: List[List[float]] = []
        fl_upx: List[List[float]] = []
        fl_upy: List[List[float]] = []
        fl_uage: List[List[int]] = []
        fl_uuid: List[List[int]] = []
        fl_utr: List[List[float]] = []
        fl_utc: List[List[float]] = []
        fl_uslide: List[List[int]] = []
        fl_ucollide: List[List[int]] = []
        fl_alive: List[List[bool]] = []
        fl_alive_cnt: List[int] = []
        fl_tgt_idx: List[int] = []
        fl_spu: List[float] = []
        fl_owner: List[int] = []

        next_uid = int(getattr(self, "_next_uid", 0))
        for fl in fleets:
            if not fl.units:
                fl.units = _materialize_fleet_units(fl.x, fl.y, fl.num_units)
            m = len(fl.units)
            fl.num_units = m
            if fl.unit_headings is None or len(fl.unit_headings) != m:
                fl.unit_headings = _materialize_unit_headings(fl.units, self.planets.get(fl.target))
            ux_l = [u[0] for u in fl.units]
            uy_l = [u[1] for u in fl.units]
            fl_ux.append(ux_l)
            fl_uy.append(uy_l)
            fl_uhx.append([h[0] for h in fl.unit_headings])
            fl_uhy.append([h[1] for h in fl.unit_headings])
            f_px = getattr(fl, "_u_px", None)
            f_py = getattr(fl, "_u_py", None)
            f_age = getattr(fl, "_u_age", None)
            f_uid = getattr(fl, "_u_uid", None)
            f_tr = getattr(fl, "_u_tr", None)
            f_tc = getattr(fl, "_u_tc", None)
            if (
                f_px is not None
                and f_py is not None
                and f_age is not None
                and f_uid is not None
                and f_tr is not None
                and f_tc is not None
                and len(f_px) == m
            ):
                fl_upx.append(list(f_px))
                fl_upy.append(list(f_py))
                fl_uage.append(list(f_age))
                fl_uuid.append(list(f_uid))
                fl_utr.append(list(f_tr))
                fl_utc.append(list(f_tc))
            else:
                fl_upx.append(list(ux_l))
                fl_upy.append(list(uy_l))
                fl_uage.append([0] * m)
                uids = list(range(next_uid, next_uid + m))
                next_uid += m
                fl_uuid.append(uids)
                fl_utr.append([turn_rate] * m)
                fl_utc.append([0.0] * m)
            f_slide = getattr(fl, "_u_slide_planet", None)
            f_collide = getattr(fl, "_u_collide_planet", None)
            fl_uslide.append(list(f_slide) if f_slide is not None and len(f_slide) == m else [-1] * m)
            fl_ucollide.append(list(f_collide) if f_collide is not None and len(f_collide) == m else [-1] * m)
            fl_alive.append([True] * m)
            fl_alive_cnt.append(m)
            fl_tgt_idx.append(id_to_idx.get(fl.target, -1))
            fl_spu.append(fl.ships_per_unit)
            fl_owner.append(fl.owner)
        self._next_uid = next_uid

        owner_tgt_fleets: Dict[Tuple[int, int], List[int]] = {}
        for fi, ti in enumerate(fl_tgt_idx):
            if 0 <= ti < n_planets:
                owner_tgt_fleets.setdefault((fl_owner[fi], ti), []).append(fi)

        for _s in range(substeps):
            # 1. Production on owned planets
            for i in range(n_planets):
                p = planets[i]
                if p.owner > 0:
                    p.ships += p_prod_sub[i]

            # 2. Exact Galcon 2 sys_loop (@0x442e40) order:
            #    unit_loop (move -> touch-to-land) then collide_loop (planet pushout -> ship separation).
            arrivals: Dict[int, Dict[int, float]] = {}
            for fi in range(n_fleets):
                alive_c = fl_alive_cnt[fi]
                if alive_c <= 0:
                    continue
                tgt = fl_tgt_idx[fi]
                if tgt < 0:
                    fl_alive_cnt[fi] = 0
                    continue
                dst = planets[tgt]
                tx = p_x[tgt]
                ty = p_y[tgt]
                ux = fl_ux[fi]
                uy = fl_uy[fi]
                uhx = fl_uhx[fi]
                uhy = fl_uhy[fi]
                upx = fl_upx[fi]
                upy = fl_upy[fi]
                uage = fl_uage[fi]
                uuid = fl_uuid[fi]
                utr = fl_utr[fi]
                utc = fl_utc[fi]
                uslide = fl_uslide[fi]
                ucollide = fl_ucollide[fi]
                alive = fl_alive[fi]
                m = len(ux)
                all_alive = alive_c == m

                # 2a. G2/G3 stuck-unit jitter + move toward target with heading turn limit + tangent slide + exact fleet AABB
                min_x = 1e300
                max_x = -1e300
                min_y = 1e300
                max_y = -1e300
                stuck_thresh = sub_step_dist / STUCK_DIST_DIVISOR
                for u in range(m):
                    if not all_alive and not alive[u]:
                        continue
                    x = ux[u]
                    y = uy[u]
                    age_u = uage[u]
                    if age_u > 0:
                        if (abs(x - upx[u]) + abs(y - upy[u]) < stuck_thresh) and ((uuid[u] + age_u) % stuck_jitter_mod == 0):
                            hseed = ((uuid[u] * 1000003) & 0xFFFFFFFF) ^ ((age_u * 2654435761) & 0xFFFFFFFF)
                            x += (_spawn_hash_u01((hseed + 1) & 0xFFFFFFFF) * 2.0 - 1.0) * sub_step_dist
                            y += (_spawn_hash_u01((hseed + 2) & 0xFFFFFFFF) * 2.0 - 1.0) * sub_step_dist
                    upx[u] = x
                    upy[u] = y
                    if use_tangent_slide:
                        cp = ucollide[u]
                        if cp >= 0:
                            uslide[u] = cp
                        ucollide[u] = -1
                    dx = tx - x
                    dy = ty - y
                    dist = _sqrt(dx * dx + dy * dy)
                    if dist > 0.0:
                        des_x = dx / dist
                        des_y = dy / dist
                        hx = uhx[u]
                        hy = uhy[u]
                        dot = hx * des_x + hy * des_y
                        u_tr = utr[u]
                        if u_tr == turn_rate:
                            u_cos = cos_max
                            u_sin = sin_max
                            u_instant = instant_turn
                        else:
                            u_max_turn = u_tr * sub_dt
                            u_instant = u_tr <= 0.0 or u_max_turn >= math.pi
                            if u_instant:
                                u_cos = -2.0
                                u_sin = 0.0
                            else:
                                u_cos = _cos(u_max_turn)
                                u_sin = _sin(u_max_turn)
                        can_snap = u_instant or dot >= u_cos
                        step = sub_step_dist
                        if can_snap:
                            hx = des_x
                            hy = des_y
                            utc[u] = 0.0
                        else:
                            cross = hx * des_y - hy * des_x
                            turn_sign = 1.0 if cross >= 0.0 else -1.0
                            s_rot = turn_sign * u_sin
                            nhx = hx * u_cos - hy * s_rot
                            nhy = hx * s_rot + hy * u_cos
                            hn = _sqrt(nhx * nhx + nhy * nhy)
                            if hn > 0.0:
                                hx = nhx / hn
                                hy = nhy / hn
                            else:
                                hx = des_x
                                hy = des_y
                            tc = utc[u] + sub_dt
                            utc[u] = tc
                            if tc > 1.0:
                                utr[u] = u_tr + sub_dt * TURN_ESCALATE_PER_SEC
                            align = hx * des_x + hy * des_y
                            speed_scale = min_speed_factor + (1.0 - min_speed_factor) * (
                                align if align > 0.0 else 0.0
                            )
                            step = sub_step_dist * speed_scale
                        vx = hx
                        vy = hy
                        sliding_active = False
                        if use_tangent_slide:
                            sp = uslide[u]
                            if sp >= 0 and sp != tgt:
                                rx = x - p_x[sp]
                                ry = y - p_y[sp]
                                d_sp = _sqrt(rx * rx + ry * ry)
                                if d_sp > ship_radius + p_radius[sp] + 1.0:
                                    uslide[u] = -1
                                else:
                                    sliding_active = True
                                    if d_sp > 1e-9 and (vx * rx + vy * ry) < 0.0:
                                        tx_s = -ry / d_sp
                                        ty_s = rx / d_sp
                                        along = vx * tx_s + vy * ty_s
                                        if along < 0.0:
                                            tx_s = -tx_s
                                            ty_s = -ty_s
                                            along = -along
                                        slide_speed = (1.0 + along * along * along) * 0.5
                                        vx = tx_s * slide_speed
                                        vy = ty_s * slide_speed
                        if not sliding_active and can_snap and dist <= step:
                            x = tx
                            y = ty
                        else:
                            x += vx * step
                            y += vy * step
                        uhx[u] = hx
                        uhy[u] = hy
                        ux[u] = x
                        uy[u] = y
                    uage[u] = age_u + 1
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    if y < min_y:
                        min_y = y
                    if y > max_y:
                        max_y = y

                # 2b. Touch-to-land check (before collide_loop, matching real G2 unit_loop @0x453e50)
                lr = p_land_r[tgt]
                lr2_g = p_land_r2_guard[tgt]
                spu = fl_spu[fi]
                own = fl_owner[fi]
                alive_left = alive_c
                for u in range(m):
                    if not all_alive and not alive[u]:
                        continue
                    dx = tx - ux[u]
                    dy = ty - uy[u]
                    d2 = dx * dx + dy * dy
                    if d2 <= lr2_g and _sqrt(d2) <= lr:
                        alive[u] = False
                        alive_left -= 1
                        forces = arrivals.get(tgt)
                        if forces is None:
                            forces = {}
                            if dst.ships > 0.0:
                                forces[dst.owner] = dst.ships
                            arrivals[tgt] = forces
                        forces[own] = forces.get(own, 0.0) + spu
                fl_alive_cnt[fi] = alive_left
                if alive_left <= 0:
                    continue
                all_alive_after = alive_left == m

                # 3. collide_loop phase 1: Planet collider radial pushout (zero-margin AABB broadphase)
                any_exact_hit = False
                for pi in range(n_planets):
                    if pi == tgt:
                        continue
                    mr = p_min_r[pi]
                    px_i = p_x[pi]
                    py_i = p_y[pi]
                    if px_i + mr >= min_x and px_i - mr <= max_x and py_i + mr >= min_y and py_i - mr <= max_y:
                        any_exact_hit = True
                        break

                if any_exact_hit:
                    near_planets: List[int] = []
                    pad_min_x = min_x - max_mr
                    pad_max_x = max_x + max_mr
                    pad_min_y = min_y - max_mr
                    pad_max_y = max_y + max_mr
                    for pi in range(n_planets):
                        if pi == tgt:
                            continue
                        mr = p_min_r[pi]
                        px_i = p_x[pi]
                        py_i = p_y[pi]
                        if (
                            px_i + mr >= pad_min_x
                            and px_i - mr <= pad_max_x
                            and py_i + mr >= pad_min_y
                            and py_i - mr <= pad_max_y
                        ):
                            near_planets.append(pi)
                    ucollide = fl_ucollide[fi]
                    for u in range(m):
                        if not all_alive_after and not alive[u]:
                            continue
                        x = ux[u]
                        y = uy[u]
                        for pi in near_planets:
                            px_i = p_x[pi]
                            py_i = p_y[pi]
                            dx = x - px_i
                            dy = y - py_i
                            d2 = dx * dx + dy * dy
                            if d2 < p_min_r2[pi]:
                                if use_tangent_slide:
                                    prev_cp = ucollide[u]
                                    if prev_cp < 0 or p_radius[pi] > p_radius[prev_cp]:
                                        ucollide[u] = pi
                                mr = p_min_r[pi]
                                if d2 > eps_dist2:
                                    dist = _sqrt(d2)
                                    nx = dx / dist
                                    ny = dy / dist
                                    if esc_eps > 0.0:
                                        tdx = tx - px_i
                                        tdy = ty - py_i
                                        td = _sqrt(tdx * tdx + tdy * tdy)
                                        if td > 1e-6:
                                            tnx = tdx / td
                                            tny = tdy / td
                                            if nx * tnx + ny * tny < antipode_dot:
                                                cross = tnx * ny - tny * nx
                                                if abs(cross) > 1e-9:
                                                    sign = 1.0 if cross > 0.0 else -1.0
                                                else:
                                                    sign = 1.0 if (u & 1) == 0 else -1.0
                                                nx += (-tny) * sign * esc_eps
                                                ny += tnx * sign * esc_eps
                                                nn = _sqrt(nx * nx + ny * ny)
                                                nx /= nn
                                                ny /= nn
                                    x = px_i + nx * mr
                                    y = py_i + ny * mr
                                else:
                                    tdx = tx - px_i
                                    tdy = ty - py_i
                                    td2 = tdx * tdx + tdy * tdy
                                    if td2 > eps_dist2:
                                        td = _sqrt(td2)
                                        x = px_i + (tdx / td) * mr
                                        y = py_i + (tdy / td) * mr
                                    else:
                                        x = px_i + mr
                                        y = py_i
                        ux[u] = x
                        uy[u] = y

            # 2c. Resolve gradual combat on planets with arrivals
            for pi, forces in arrivals.items():
                p = planets[pi]
                n_forces = len(forces)
                if (p_flags[pi] & FLAG_SHIELD) != 0 and team_of(p.owner) > 0:
                    pt = team_of(p.owner)
                    p.ships = sum(v for o, v in forces.items() if team_of(o) == pt)
                    continue
                if has_shared_teams and n_forces >= 1:
                    cur_own = p.owner
                    cur_tm = team_of(cur_own)
                    tm_ships: Dict[int, float] = {}
                    tm_rep: Dict[int, int] = {}
                    tm_rep_ships: Dict[int, float] = {}
                    for o, v in forces.items():
                        tm = team_of(o)
                        tm_ships[tm] = tm_ships.get(tm, 0.0) + v
                        if o == cur_own and cur_own > 0:
                            tm_rep[tm] = o
                            tm_rep_ships[tm] = 1e300
                        elif cur_tm == tm and cur_own > 0:
                            tm_rep[tm] = cur_own
                            tm_rep_ships[tm] = 1e300
                        else:
                            prev_best = tm_rep_ships.get(tm, -1.0)
                            if v > prev_best or (v == prev_best and o < tm_rep[tm]):
                                tm_rep[tm] = o
                                tm_rep_ships[tm] = v
                    if len(tm_ships) == 1:
                        only_tm, only_v = next(iter(tm_ships.items()))
                        p.owner = tm_rep[only_tm]
                        p.ships = only_v
                    elif len(tm_ships) >= 2:
                        top_v = -1.0
                        sec_v = -1.0
                        top_rep = cur_own
                        for tm, v in tm_ships.items():
                            if v > top_v:
                                sec_v = top_v
                                top_v = v
                                top_rep = tm_rep[tm]
                            elif v > sec_v:
                                sec_v = v
                        if abs(top_v - sec_v) <= tie_eps:
                            p.ships = 0.0
                        else:
                            p.owner = top_rep
                            p.ships = top_v - sec_v
                    continue
                if n_forces == 1:
                    only_o, only_v = next(iter(forces.items()))
                    p.owner = only_o
                    p.ships = only_v
                elif n_forces >= 2:
                    top_v = -1.0
                    sec_v = -1.0
                    top_o = p.owner
                    for o, v in forces.items():
                        if v > top_v:
                            sec_v = top_v
                            top_v = v
                            top_o = o
                        elif v > sec_v:
                            sec_v = v
                    if abs(top_v - sec_v) <= tie_eps:
                        p.ships = 0.0
                    else:
                        p.owner = top_o
                        p.ships = top_v - sec_v

            # 4. collide_loop phase 2: Same-owner same-target ship-ship circle separation
            if sep_k > 0.0:
                for grp in owner_tgt_fleets.values():
                    n_grp = len(grp)
                    if n_grp == 0:
                        continue
                    if n_grp == 1:
                        fi = grp[0]
                        alive_c = fl_alive_cnt[fi]
                        if alive_c <= 1:
                            continue
                        ux = fl_ux[fi]
                        uy = fl_uy[fi]
                        m = len(ux)
                        all_alive = alive_c == m
                        if max_sep_push > 0.0:
                            ox = ux[:]
                            oy = uy[:]
                        if all_alive:
                            for a in range(m):
                                ax = ux[a]
                                ay = uy[a]
                                for b in range(a + 1, m):
                                    dx = ux[b] - ax
                                    dy = uy[b] - ay
                                    d2 = dx * dx + dy * dy
                                    if d2 < min_sep2:
                                        if d2 > eps_dist2:
                                            dist = _sqrt(d2)
                                            nx = dx / dist
                                            ny = dy / dist
                                        else:
                                            dist = 0.0
                                            ang = golden_angle * float(a * 31 + b + 1)
                                            nx = _cos(ang)
                                            ny = _sin(ang)
                                        push = half_k * (min_sep - dist)
                                        px_d = nx * push
                                        py_d = ny * push
                                        ax -= px_d
                                        ay -= py_d
                                        ux[b] += px_d
                                        uy[b] += py_d
                                ux[a] = ax
                                uy[a] = ay
                            if max_sep_push > 0.0:
                                for u in range(m):
                                    dx = ux[u] - ox[u]
                                    dy = uy[u] - oy[u]
                                    d2 = dx * dx + dy * dy
                                    if d2 > cap2:
                                        sc = max_sep_push / _sqrt(d2)
                                        ux[u] = ox[u] + dx * sc
                                        uy[u] = oy[u] + dy * sc
                        else:
                            alive = fl_alive[fi]
                            for a in range(m):
                                if not alive[a]:
                                    continue
                                ax = ux[a]
                                ay = uy[a]
                                for b in range(a + 1, m):
                                    if not alive[b]:
                                        continue
                                    dx = ux[b] - ax
                                    dy = uy[b] - ay
                                    d2 = dx * dx + dy * dy
                                    if d2 < min_sep2:
                                        if d2 > eps_dist2:
                                            dist = _sqrt(d2)
                                            nx = dx / dist
                                            ny = dy / dist
                                        else:
                                            dist = 0.0
                                            ang = golden_angle * float(a * 31 + b + 1)
                                            nx = _cos(ang)
                                            ny = _sin(ang)
                                        push = half_k * (min_sep - dist)
                                        px_d = nx * push
                                        py_d = ny * push
                                        ax -= px_d
                                        ay -= py_d
                                        ux[b] += px_d
                                        uy[b] += py_d
                                ux[a] = ax
                                uy[a] = ay
                            if max_sep_push > 0.0:
                                for u in range(m):
                                    if not alive[u]:
                                        continue
                                    dx = ux[u] - ox[u]
                                    dy = uy[u] - oy[u]
                                    d2 = dx * dx + dy * dy
                                    if d2 > cap2:
                                        sc = max_sep_push / _sqrt(d2)
                                        ux[u] = ox[u] + dx * sc
                                        uy[u] = oy[u] + dy * sc
                    else:
                        gx: List[float] = []
                        gy: List[float] = []
                        g_ref: List[Tuple[int, int]] = []
                        for fi in grp:
                            alive_c = fl_alive_cnt[fi]
                            if alive_c <= 0:
                                continue
                            ux = fl_ux[fi]
                            uy = fl_uy[fi]
                            m_f = len(ux)
                            if alive_c == m_f:
                                for u in range(m_f):
                                    gx.append(ux[u])
                                    gy.append(uy[u])
                                    g_ref.append((fi, u))
                            else:
                                alive = fl_alive[fi]
                                for u in range(m_f):
                                    if alive[u]:
                                        gx.append(ux[u])
                                        gy.append(uy[u])
                                        g_ref.append((fi, u))
                        m_g = len(gx)
                        if m_g <= 1:
                            continue
                        if max_sep_push > 0.0:
                            ox = gx[:]
                            oy = gy[:]
                        for a in range(m_g):
                            ax = gx[a]
                            ay = gy[a]
                            for b in range(a + 1, m_g):
                                dx = gx[b] - ax
                                dy = gy[b] - ay
                                d2 = dx * dx + dy * dy
                                if d2 < min_sep2:
                                    if d2 > eps_dist2:
                                        dist = _sqrt(d2)
                                        nx = dx / dist
                                        ny = dy / dist
                                    else:
                                        dist = 0.0
                                        ang = golden_angle * float(a * 31 + b + 1)
                                        nx = _cos(ang)
                                        ny = _sin(ang)
                                    push = half_k * (min_sep - dist)
                                    px_d = nx * push
                                    py_d = ny * push
                                    ax -= px_d
                                    ay -= py_d
                                    gx[b] += px_d
                                    gy[b] += py_d
                            gx[a] = ax
                            gy[a] = ay
                        if max_sep_push > 0.0:
                            for idx_g in range(m_g):
                                dx = gx[idx_g] - ox[idx_g]
                                dy = gy[idx_g] - oy[idx_g]
                                d2 = dx * dx + dy * dy
                                if d2 > cap2:
                                    sc = max_sep_push / _sqrt(d2)
                                    gx[idx_g] = ox[idx_g] + dx * sc
                                    gy[idx_g] = oy[idx_g] + dy * sc
                        for idx_g in range(m_g):
                            fi_r, u_r = g_ref[idx_g]
                            fl_ux[fi_r][u_r] = gx[idx_g]
                            fl_uy[fi_r][u_r] = gy[idx_g]

        # 6. Compact surviving units & update fleet summaries
        for fi in range(n_fleets):
            fl = fleets[fi]
            alive_c = fl_alive_cnt[fi]
            if alive_c <= 0:
                del self.fleets[fl.id]
                continue
            ux = fl_ux[fi]
            uy = fl_uy[fi]
            uhx = fl_uhx[fi]
            uhy = fl_uhy[fi]
            upx = fl_upx[fi]
            upy = fl_upy[fi]
            uage = fl_uage[fi]
            uuid = fl_uuid[fi]
            utr = fl_utr[fi]
            utc = fl_utc[fi]
            uslide = fl_uslide[fi]
            ucollide = fl_ucollide[fi]
            m = len(ux)
            if alive_c == m:
                new_ux = ux
                new_uy = uy
                new_uhx = uhx
                new_uhy = uhy
                new_upx = upx
                new_upy = upy
                new_uage = uage
                new_uuid = uuid
                new_utr = utr
                new_utc = utc
                new_uslide = uslide
                new_ucollide = ucollide
            else:
                alive = fl_alive[fi]
                new_ux = [ux[u] for u in range(m) if alive[u]]
                new_uy = [uy[u] for u in range(m) if alive[u]]
                new_uhx = [uhx[u] for u in range(m) if alive[u]]
                new_uhy = [uhy[u] for u in range(m) if alive[u]]
                new_upx = [upx[u] for u in range(m) if alive[u]]
                new_upy = [upy[u] for u in range(m) if alive[u]]
                new_uage = [uage[u] for u in range(m) if alive[u]]
                new_uuid = [uuid[u] for u in range(m) if alive[u]]
                new_utr = [utr[u] for u in range(m) if alive[u]]
                new_utc = [utc[u] for u in range(m) if alive[u]]
                new_uslide = [uslide[u] for u in range(m) if alive[u]]
                new_ucollide = [ucollide[u] for u in range(m) if alive[u]]
            kept = len(new_ux)
            sum_x = 0.0
            sum_y = 0.0
            min_x = 1e300
            max_x = -1e300
            min_y = 1e300
            max_y = -1e300
            for u in range(kept):
                xu = new_ux[u]
                yu = new_uy[u]
                sum_x += xu
                sum_y += yu
                if xu < min_x:
                    min_x = xu
                if xu > max_x:
                    max_x = xu
                if yu < min_y:
                    min_y = yu
                if yu > max_y:
                    max_y = yu
            fl.units = [[new_ux[u], new_uy[u]] for u in range(kept)]
            fl.unit_headings = [[new_uhx[u], new_uhy[u]] for u in range(kept)]
            if hasattr(fl, "__dict__"):
                fl._u_px = new_upx
                fl._u_py = new_upy
                fl._u_age = new_uage
                fl._u_uid = new_uuid
                fl._u_tr = new_utr
                fl._u_tc = new_utc
                fl._u_slide_planet = new_uslide
                fl._u_collide_planet = new_ucollide
            fl.num_units = kept
            fl.ships = float(kept) * fl_spu[fi]
            fl.x = sum_x / float(kept)
            fl.y = sum_y / float(kept)
            fl.radius = fleet_radius_base + ((((max_x - min_x) + (max_y - min_y)) / 5.0) if kept > 1 else 0.0)

    def _non_target_planet_obstacles(self, dst_id: int) -> List[Tuple[float, float, float, float]]:
        obstacles: List[Tuple[float, float, float, float]] = []
        for pid_p in sorted(self.planets.keys()):
            if pid_p == dst_id:
                continue
            pl = self.planets[pid_p]
            mr = pl.radius + SHIP_RADIUS
            obstacles.append((pl.x, pl.y, mr, mr * mr))
        return obstacles

    def can_send(self, player: int, src_id: int, dst_id: int) -> bool:
        src = self.planets.get(src_id)
        dst = self.planets.get(dst_id)
        if src is None or dst is None or src.id == dst.id or src.owner != player:
            return False
        if src.region != dst.region:
            return False
        if (dst.flags & FLAG_NO_ENEMY_TARGET) and self.team_of(player) != self.team_of(dst.owner):
            return False
        return True

    def can_redirect(self, player: int, fleet_id: int, dst_id: int) -> bool:
        if not self.allow_redirect:
            return False
        fl = self.fleets.get(fleet_id)
        dst = self.planets.get(dst_id)
        if fl is None or dst is None or fl.owner != player or fl.target == dst.id:
            return False
        if fl.region != dst.region:
            return False
        if (dst.flags & FLAG_NO_ENEMY_TARGET) and self.team_of(player) != self.team_of(dst.owner):
            return False
        return True

    def apply_orders(self, orders_by_player: Dict[int, Sequence[Order]]) -> None:
        """Execute player orders simultaneously (deterministic by player ID) without advancing physics."""
        for pid in sorted(orders_by_player.keys()):
            for order in orders_by_player[pid]:
                if isinstance(order, SendOrder):
                    if not self.can_send(pid, order.src_id, order.dst_id):
                        continue
                    src = self.planets[order.src_id]
                    dst = self.planets[order.dst_id]
                    if src.ships < 1.0 - TIE_EPS:
                        continue
                    if self.exact_float_sends:
                        pct_f = float(order.percent)
                        if pct_f <= 0.0:
                            continue
                        if pct_f > 100.0:
                            pct_f = 100.0
                        send_ships = min(src.ships, src.ships * (pct_f / 100.0))
                    else:
                        pct = max(1, min(100, int(order.percent)))
                        # Exact Galcon 2 send formula (verified via send_rounding_edges + prod_and_rounding):
                        # min(src.ships, floor(src.ships * pct / 100 + 0.5))
                        send_ships = min(src.ships, float(int(math.floor(src.ships * (pct / 100.0) + 0.5))))
                    if send_ships < 1.0 - TIE_EPS:
                        continue
                    if self.use_item_table_cap:
                        total_planet_ships = sum(max(0.0, p.ships) for p in self.planets.values())
                        parts = physical_ship_count(send_ships, total_planet_ships, self.item_count())
                    else:
                        parts = physical_ship_count_g3(send_ships)
                    src.ships = max(0.0, src.ships - send_ships)
                    fid = self.next_fleet_id
                    self.next_fleet_id += 1
                    if self.use_g3_fleet_spawn:
                        units, unit_headings, u_px_out, u_py_out, cx, cy, fl_radius = spawn_fleet_units_g3(
                            parts,
                            pid,
                            fid,
                            src.id,
                            dst.id,
                            src.x,
                            src.y,
                            src.radius,
                            dst.x,
                            dst.y,
                            fleet_speed=self.fleet_speed,
                            fleet_radius_base=self.fleet_radius_base,
                        )
                        fl_obj = Fleet(
                            id=fid,
                            owner=pid,
                            ships=send_ships,
                            x=cx,
                            y=cy,
                            source=src.id,
                            target=dst.id,
                            radius=fl_radius,
                            num_units=parts,
                            units=units,
                            unit_headings=unit_headings,
                            region=src.region,
                        )
                        next_uid = int(getattr(self, "_next_uid", 0))
                        fl_obj._u_px = u_px_out
                        fl_obj._u_py = u_py_out
                        fl_obj._u_age = [0] * parts
                        fl_obj._u_uid = list(range(next_uid, next_uid + parts))
                        self._next_uid = next_uid + parts
                        fl_obj._u_tr = [SHIP_TURN_RATE] * parts
                        fl_obj._u_tc = [0.0] * parts
                        fl_obj._u_slide_planet = [-1] * parts
                        fl_obj._u_collide_planet = [-1] * parts
                        self.fleets[fid] = fl_obj
                    else:
                        obstacles = self._non_target_planet_obstacles(dst.id) if SPAWN_SETTLE_ITERS > 0 else None
                        units, unit_headings, cx, cy, fl_radius = spawn_fleet_units(
                            fid,
                            parts,
                            src.x,
                            src.y,
                            src.radius,
                            dst.x,
                            dst.y,
                            non_target_planets=obstacles,
                        )
                        if self.fleet_radius_base != 0.0:
                            fl_radius += self.fleet_radius_base
                        self.fleets[fid] = Fleet(
                            id=fid,
                            owner=pid,
                            ships=send_ships,
                            x=cx,
                            y=cy,
                            source=src.id,
                            target=dst.id,
                            radius=fl_radius,
                            num_units=parts,
                            units=units,
                            unit_headings=unit_headings,
                            region=src.region,
                        )
                elif isinstance(order, RedirOrder):
                    if self.can_redirect(pid, order.fleet_id, order.dst_id):
                        self.fleets[order.fleet_id].target = order.dst_id

    def step(self, orders_by_player: Dict[int, Sequence[Order]]) -> None:
        """Advance the Galcon world by one tick (orders -> 20 Hz substeps of production, movement, collisions, combat)."""
        if self.done:
            return

        # 1. Execute player orders simultaneously (deterministic by player ID)
        self.apply_orders(orders_by_player)

        # 2. Advance physical ship & planet dynamics across physics_substeps
        if self.use_cpp and HAS_FAST_SIM_CPP:
            _step_physics_cpp(self)
        else:
            self._step_physics_python()

        self.tick += 1
        mode_handled = False
        if self.mode_state is not None:
            mode_handled = self.mode_state.step_mode(self, self.tick_dt)
        if not mode_handled:
            self._check_terminal()

    def total_ships(self, player: int) -> float:
        s = sum(p.ships for p in self.planets.values() if p.owner == player)
        s += sum(f.ships for f in self.fleets.values() if f.owner == player)
        return s

    def total_production(self, player: int) -> float:
        return sum(p.production for p in self.planets.values() if p.owner == player)

    def total_ships_team(self, team: int) -> float:
        team_of = self.team_of
        s = sum(p.ships for p in self.planets.values() if team_of(p.owner) == team)
        s += sum(f.ships for f in self.fleets.values() if team_of(f.owner) == team)
        return s

    def total_production_team(self, team: int) -> float:
        team_of = self.team_of
        return sum(p.production for p in self.planets.values() if team_of(p.owner) == team)

    def _score_by_prod_then_ships(self, alive: Sequence[int], by_team: bool = False) -> int:
        """Official Galcon scoring rule: highest total production wins, tiebreak: total ships (rounded to 0.01), else draw (0)."""
        best_pid = 0
        best_prod = -1.0
        best_ships = -1.0
        tie = False
        for pid in sorted(alive):
            pr_raw = self.total_production_team(pid) if by_team else self.total_production(pid)
            sh_raw = self.total_ships_team(pid) if by_team else self.total_ships(pid)
            pr = math.floor(pr_raw * 100.0 + 0.5) / 100.0
            sh = math.floor(sh_raw * 100.0 + 0.5) / 100.0
            if pr > best_prod or (pr == best_prod and sh > best_ships):
                best_pid = pid
                best_prod = pr
                best_ships = sh
                tie = False
            elif pr == best_prod and sh == best_ships:
                tie = True
        return 0 if tie else best_pid

    def _check_terminal(self) -> None:
        by_team = self.has_shared_teams()
        team_of = self.team_of
        planet_owners = {
            (team_of(p.owner) if by_team else p.owner)
            for p in self.planets.values()
            if p.owner > 0
        }
        planet_owners.discard(0)
        alive = set(planet_owners)
        for f in self.fleets.values():
            if f.owner > 0 and f.ships > 0.0:
                eid = team_of(f.owner) if by_team else f.owner
                if eid > 0:
                    alive.add(eid)

        if len(alive) == 1:
            self.done = True
            self._winner = next(iter(alive))
            return
        if len(alive) == 0:
            self.done = True
            self._winner = 0
            return

        # Traditional Galcon rule (generalized to 2+ players/teams): if all planets are owned
        # by at most 1 non-neutral player/team for single_owner_end_seconds, end and score.
        if len(planet_owners) <= 1:
            self.single_owner_seconds += self.tick_dt
        else:
            self.single_owner_seconds = 0.0
        if self.single_owner_seconds >= self.single_owner_end_seconds - 1e-9:
            self.done = True
            self._winner = self._score_by_prod_then_ships(alive, by_team=by_team)
            return

        # Official Galcon timeout rule (matches Galcon 2 / Galcon 3 / MiniZero):
        # highest total production wins, tiebreak: total ships (planets + in-flight fleets), else draw.
        if self.tick >= self.max_ticks:
            self.done = True
            self._winner = self._score_by_prod_then_ships(alive, by_team=by_team)

    def winner(self) -> int:
        return self._winner


def project_planet_future(
    sim: GalconSim,
    planet_id: int,
    player: int,
    horizon: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a single planet's exact future ownership/ship trajectory over ``horizon`` ticks.

    Returns ``(my_arr, en_arr, proj_owner, proj_ships)`` each of shape ``(horizon,)``.
    ``proj_owner`` is ``+1`` (mine), ``-1`` (enemy), ``0`` (neutral).
    """
    p = sim.planets[planet_id]
    my_arr = np.zeros(horizon, dtype=np.float32)
    en_arr = np.zeros(horizon, dtype=np.float32)
    for fl in sim.fleets.values():
        if fl.target != planet_id:
            continue
        eta = sim.eta_ticks(fl.x, fl.y, p)
        idx = eta - 1
        if 0 <= idx < horizon:
            if fl.owner == player:
                my_arr[idx] += float(fl.ships)
            else:
                en_arr[idx] += float(fl.ships)

    proj_owner = np.zeros(horizon, dtype=np.float32)
    proj_ships = np.zeros(horizon, dtype=np.float32)

    cur_owner = 1 if p.owner == player else (0 if p.owner == 0 else -1)
    cur_ships = float(p.ships)
    growth_per_tick = (p.production / PRODUCTION_DIVISOR) * sim.tick_dt

    for t in range(horizon):
        if cur_owner != 0:
            cur_ships += growth_per_tick
        ma = float(my_arr[t])
        ea = float(en_arr[t])
        if ma > 0.0 or ea > 0.0:
            # Resolve 3-way (neutral / mine / enemy)
            f_my = ma + (cur_ships if cur_owner == 1 else 0.0)
            f_en = ea + (cur_ships if cur_owner == -1 else 0.0)
            f_nu = cur_ships if cur_owner == 0 else 0.0
            cands = [(f_my, 1), (f_en, -1), (f_nu, 0)]
            cands.sort(key=lambda kv: -kv[0])
            if abs(cands[0][0] - cands[1][0]) <= TIE_EPS:
                cur_ships = 0.0
            else:
                cur_owner = cands[0][1]
                cur_ships = cands[0][0] - cands[1][0]
        proj_owner[t] = float(cur_owner)
        proj_ships[t] = float(cur_ships)

    return my_arr, en_arr, proj_owner, proj_ships


def project_all_planet_futures(
    sim: GalconSim,
    planets: Sequence[Planet],
    player: int,
    horizon: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact future ownership/ship trajectories for all planets in ``(N, horizon)`` arrays.

    Fast-paths planets with zero incoming fleets in pure NumPy and runs exact 3-way combat only
    on planets that actually have incoming fleets. Matches ``project_planet_future`` bit-for-bit.
    """
    n = len(planets)
    my_arrs = np.zeros((n, horizon), dtype=np.float32)
    en_arrs = np.zeros((n, horizon), dtype=np.float32)
    if n == 0:
        z = np.zeros((0, horizon), dtype=np.float32)
        return my_arrs, en_arrs, z, z.copy()

    id_to_idx = {p.id: i for i, p in enumerate(planets)}
    has_inc = np.zeros(n, dtype=bool)
    step_dist = max(1e-6, sim.fleet_speed * sim.tick_dt)
    for fl in sim.fleets.values():
        idx_p = id_to_idx.get(fl.target)
        if idx_p is None:
            continue
        dst = planets[idx_p]
        dx = dst.x - fl.x
        dy = dst.y - fl.y
        dist = max(0.0, math.sqrt(dx * dx + dy * dy) - dst.radius - SHIP_RADIUS)
        eta = max(1, int(math.ceil((dist - ARRIVAL_EPS) / step_dist)))
        t_i = eta - 1
        if 0 <= t_i < horizon:
            has_inc[idx_p] = True
            if fl.owner == player:
                my_arrs[idx_p, t_i] += float(fl.ships)
            else:
                en_arrs[idx_p, t_i] += float(fl.ships)

    owners_i = np.array(
        [1.0 if p.owner == player else (0.0 if p.owner == 0 else -1.0) for p in planets],
        dtype=np.float64,
    )
    ships_0 = np.array([float(p.ships) for p in planets], dtype=np.float64)
    growth = np.array([(p.production / PRODUCTION_DIVISOR) * sim.tick_dt for p in planets], dtype=np.float64)
    t_steps = np.arange(1, horizon + 1, dtype=np.float64)[None, :]  # (1, H)

    # Exact fast-path for all planets (exact wherever has_inc is False)
    proj_owner = np.broadcast_to(owners_i[:, None], (n, horizon)).astype(np.float32).copy()
    proj_ships = (ships_0[:, None] + np.where(owners_i[:, None] != 0.0, growth[:, None] * t_steps, 0.0)).astype(
        np.float32
    )

    # Exact tick-by-tick 3-way combat only for planets with incoming fleets
    for i in np.flatnonzero(has_inc):
        cur_owner = int(owners_i[i])
        cur_ships = float(ships_0[i])
        g_i = float(growth[i])
        ma_row = my_arrs[i]
        ea_row = en_arrs[i]
        po_row = proj_owner[i]
        ps_row = proj_ships[i]
        for t in range(horizon):
            if cur_owner != 0:
                cur_ships += g_i
            ma = float(ma_row[t])
            ea = float(ea_row[t])
            if ma > 0.0 or ea > 0.0:
                f_my = ma + (cur_ships if cur_owner == 1 else 0.0)
                f_en = ea + (cur_ships if cur_owner == -1 else 0.0)
                f_nu = cur_ships if cur_owner == 0 else 0.0
                if f_my >= f_en and f_my >= f_nu:
                    top_v, top_o = f_my, 1
                    sec_v = f_en if f_en >= f_nu else f_nu
                elif f_en >= f_my and f_en >= f_nu:
                    top_v, top_o = f_en, -1
                    sec_v = f_my if f_my >= f_nu else f_nu
                else:
                    top_v, top_o = f_nu, 0
                    sec_v = f_my if f_my >= f_en else f_en
                if abs(top_v - sec_v) <= TIE_EPS:
                    cur_ships = 0.0
                else:
                    cur_owner = top_o
                    cur_ships = top_v - sec_v
            po_row[t] = float(cur_owner)
            ps_row[t] = float(cur_ships)

    return my_arrs, en_arrs, proj_owner, proj_ships


def evaluate_galcon_state(sim: GalconSim, player: int, horizon: int = 24) -> float:
    """Fast tactical value estimate in ``[-1, +1]`` (matches C++ ``sim_eval_heuristic``)."""
    if sim.done:
        w = sim.winner()
        return 1.0 if w == player else (0.0 if w == 0 else -1.0)
    H = horizon if (0 < horizon <= 64) else 24
    opp = 2 if player == 1 else 1
    my_ships = sim.total_ships(player)
    en_ships = sim.total_ships(opp)
    my_prod = sim.total_production(player)
    en_prod = sim.total_production(opp)
    ship_adv = (my_ships - en_ships) / max(30.0, my_ships + en_ships)
    prod_adv = (my_prod - en_prod) / max(40.0, my_prod + en_prod)
    # Also value future projected ownership & post-landing ships after in-flight fleets land
    planets = list(sim.planets.values())
    _, _, po_all, ps_all = project_all_planet_futures(sim, planets, player, horizon=H)
    prods = np.array([p.production for p in planets], dtype=np.float64)
    po_end = po_all[:, -1]
    ps_end = ps_all[:, -1].astype(np.float64)
    fut_my_prod = float(prods[po_end > 0].sum())
    fut_en_prod = float(prods[po_end < 0].sum())
    fut_my_ships = float(ps_end[po_end > 0].sum())
    fut_en_ships = float(ps_end[po_end < 0].sum())
    # Include fleets still in flight beyond horizon H
    id_to_planet = {p.id: p for p in planets}
    step_dist = max(1e-6, sim.fleet_speed * sim.tick_dt)
    for fl in sim.fleets.values():
        dst = id_to_planet.get(fl.target)
        in_horizon = False
        if dst is not None:
            dist = max(0.0, math.hypot(dst.x - fl.x, dst.y - fl.y) - dst.radius - SHIP_RADIUS)
            eta = max(1, int(math.ceil((dist - ARRIVAL_EPS) / step_dist)))
            in_horizon = (0 <= (eta - 1) < H)
        if not in_horizon:
            if fl.owner == player:
                fut_my_ships += float(fl.ships)
            elif fl.owner == opp:
                fut_en_ships += float(fl.ships)
    fut_ship_adv = (fut_my_ships - fut_en_ships) / max(30.0, fut_my_ships + fut_en_ships)
    fut_prod_adv = (fut_my_prod - fut_en_prod) / max(40.0, fut_my_prod + fut_en_prod)
    raw = 0.45 * ship_adv + 0.90 * fut_ship_adv + 0.50 * prod_adv + 1.10 * fut_prod_adv
    return float(math.tanh(raw))
