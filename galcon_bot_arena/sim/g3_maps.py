"""Exact Python port of Phil Hassey's official Galcon 3 (G3) map generation stack.

Includes:
- Go ``math/rand/v2`` PCG-DXSM PRNG (``PCG(seed, seed ^ 0x9e3779b97f4a7c15)``)
- ``g3_production_to_radius``, ``g3_calculate_bounds``, ``g3_settle``
- ``philgen3`` (asymmetric, symmetric, fair_asymmetric)
- ``SAAND V17.3 "Wild Core Matrix"`` (``SaandRotation`` passed explicitly, no global state)
- ``classic`` (``classicMap``, perimeter/team-side homes)
- ``delaunay`` (Bowyer-Watson + ``pi/8`` boundary pruning + ``g3_empires_triangle_area``)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple


TAU = 6.283185307179586
_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1
_MASK53 = (1 << 53) - 1
_PCG_MUL = (2549297995355413924 << 64) | 4865540595714422341
_PCG_INC = (6364136223846793005 << 64) | 1442695040888963407
_PCG_CHEAP_MUL = 0xDA942042E4DD58B5
_PCG_SEED_MIX = 0x9E3779B97F4A7C15


def go_round(x: float) -> float:
    """Round half away from zero, matching Go ``math.Round`` and C++ ``std::round``."""
    return math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5)


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


# ---------------------------------------------------------------------------
# Exact Go math/rand/v2 PCG-DXSM PRNG
# ---------------------------------------------------------------------------
class PCG:
    """Exact port of Go ``math/rand/v2`` PCG-DXSM."""

    __slots__ = ("hi", "lo")

    def __init__(self, seed1: int, seed2: Optional[int] = None) -> None:
        if seed2 is None:
            seed2 = seed1 ^ _PCG_SEED_MIX
        self.hi: int = seed1 & _MASK64
        self.lo: int = seed2 & _MASK64

    def seed(self, seed1: int, seed2: int) -> None:
        self.hi = seed1 & _MASK64
        self.lo = seed2 & _MASK64

    def next(self) -> Tuple[int, int]:
        state = ((self.hi << 64) | self.lo) * _PCG_MUL + _PCG_INC
        state &= _MASK128
        self.hi = state >> 64
        self.lo = state & _MASK64
        return self.hi, self.lo

    def uint64(self) -> int:
        h, l = self.next()
        h ^= h >> 32
        h = (h * _PCG_CHEAP_MUL) & _MASK64
        h ^= h >> 48
        h = (h * (l | 1)) & _MASK64
        return h

    def float64(self) -> float:
        """Matches Go ``math/rand/v2 (*Rand).Float64``."""
        return float(self.uint64() & _MASK53) / float(1 << 53)

    def uint64n(self, n: int) -> int:
        """Matches Go ``math/rand/v2 (*Rand).uint64n`` (Lemire fast range)."""
        if n <= 0:
            raise ValueError("uint64n: n must be > 0")
        prod = self.uint64() * n
        h = prod >> 64
        l = prod & _MASK64
        if l < n:
            thresh = ((1 << 64) - n) % n
            while l < thresh:
                prod = self.uint64() * n
                h = prod >> 64
                l = prod & _MASK64
        return h

    def intn(self, n: int) -> int:
        if n <= 0:
            raise ValueError("intn: n must be > 0")
        return int(self.uint64n(n))

    def shuffle(self, arr: List) -> None:
        for i in range(len(arr) - 1, 0, -1):
            j = self.intn(i + 1)
            arr[i], arr[j] = arr[j], arr[i]


# ---------------------------------------------------------------------------
# Core Geometry & Galcon Primitives
# ---------------------------------------------------------------------------
@dataclass
class Bounds:
    x: float
    y: float
    w: float
    h: float


@dataclass
class PlanetSpec:
    id: int = 0
    x: float = 0.0
    y: float = 0.0
    production: float = 0.0
    ships: float = 0.0
    owner: int = 0  # 0 = neutral, 1..K = players
    radius: float = 0.0
    team: int = 0


@dataclass
class PlayerSpec:
    id: int = 1
    team: int = 1


class MapStyle(IntEnum):
    ASYMMETRIC = 0
    SYMMETRIC = 1
    FAIR_ASYMMETRIC = 2
    CLASSIC = 3
    SAAND = 4


@dataclass
class PresetConfig:
    players: int = 2
    teams: int = 0
    planets: int = 0  # 0 = category default
    homes: int = 1
    home_production: float = 100.0
    home_ships: float = 100.0
    neutral_max_ships: float = 0.0  # 0 = category default
    philgen_category: str = ""
    mode: str = "elim"
    map_style: MapStyle = MapStyle.ASYMMETRIC
    skip_settle: bool = False
    perimeter_homes: bool = True
    corner_homes: bool = True
    team_side_homes: bool = False
    margin_radius_factor: float = 0.5
    centered: bool = True


@dataclass
class GeneratedMap:
    bounds: Bounds
    planets: List[PlanetSpec]
    saand_core: int = -1
    saand_generator: int = -1


_G3_LEAST_PROD = 15.0
_G3_R_LEAST = 10.0
_G3_R_FULL = 25.0
_G3_R_EXP = math.log(_G3_R_LEAST / _G3_R_FULL) / math.log(_G3_LEAST_PROD / 100.0)


def g3_production_to_radius(prod: float) -> float:
    return _G3_R_FULL * (max(_G3_LEAST_PROD, float(prod)) / 100.0) ** _G3_R_EXP


def g3_calculate_bounds(total_planets: int, centered: bool = True) -> Bounds:
    base_height = 320.0
    base_aspect = 16.0 / 9.0
    base_width = base_height * base_aspect
    base_planets = 23.0
    scale = math.sqrt(float(total_planets) / base_planets)
    width = base_width * scale
    height = base_height * scale
    if centered:
        return Bounds(-width / 2.0, -height / 2.0, width, height)
    return Bounds(0.0, 0.0, width, height)


def g3_hill_radius() -> float:
    return 12.0 + (200.0 - 15.0) * (24.0 - 12.0) / 85.0


def g3_preset_home_count(preset: PresetConfig) -> int:
    return max(int(preset.homes), 1)


def g3_derived_category(preset: PresetConfig) -> str:
    if preset.mode == "zap" or preset.mode == "king":
        return "zap"
    if preset.mode == "teams" or preset.teams > 0:
        return "teams"
    if preset.mode == "elim" or preset.players <= 2:
        return "elim"
    if preset.mode == "classic":
        return "ffa"
    return ""


def g3_category(preset: PresetConfig) -> str:
    if preset.philgen_category:
        return preset.philgen_category
    return g3_derived_category(preset)


def g3_default_neutral_max_ships(preset: PresetConfig) -> float:
    cat = g3_category(preset)
    if cat == "elim":
        return 35.0
    if cat == "ffa":
        return 50.0
    if cat == "zap":
        return 50.0
    if cat == "teams":
        return 35.0
    if cat == "empires":
        return 25.0
    if cat == "vacuum":
        return 35.0
    return 50.0


def g3_default_planets(preset: PresetConfig) -> int:
    cat = g3_category(preset)
    if cat == "elim":
        return 24
    if cat == "ffa":
        return 35
    if cat == "zap":
        return 35
    if cat == "teams":
        return 24
    if cat == "empires":
        return 24
    if cat == "vacuum":
        return 24
    return 24


def g3_preset(name: str, players: Optional[int] = None) -> PresetConfig:
    if name == "ffa":
        p = PresetConfig(
            players=4, teams=0, planets=0, homes=1, mode="classic",
            philgen_category="ffa", map_style=MapStyle.ASYMMETRIC,
            perimeter_homes=True, corner_homes=True,
        )
    elif name == "zap":
        p = PresetConfig(
            players=4, teams=0, planets=0, homes=1, mode="zap",
            philgen_category="zap", map_style=MapStyle.ASYMMETRIC,
            perimeter_homes=True, corner_homes=True,
        )
    elif name == "king":
        p = PresetConfig(
            players=4, teams=0, planets=0, homes=1, mode="king",
            philgen_category="zap", map_style=MapStyle.ASYMMETRIC,
            perimeter_homes=True, corner_homes=True,
        )
    elif name == "teams":
        p = PresetConfig(
            players=4, teams=2, planets=0, homes=1, mode="teams",
            philgen_category="teams", map_style=MapStyle.FAIR_ASYMMETRIC,
            perimeter_homes=True, corner_homes=True, team_side_homes=True,
        )
    elif name == "empires":
        p = PresetConfig(
            players=4, teams=2, planets=0, homes=1, mode="empires",
            philgen_category="empires", map_style=MapStyle.SYMMETRIC,
            perimeter_homes=True, corner_homes=True, team_side_homes=True,
        )
    elif name == "elim":
        p = PresetConfig(
            players=2, teams=0, planets=0, homes=1, mode="elim",
            philgen_category="elim", map_style=MapStyle.SAAND,
            perimeter_homes=True, corner_homes=True,
        )
    elif name == "divide":
        p = PresetConfig(
            players=2, teams=0, planets=0, homes=1, mode="elim",
            philgen_category="vacuum", map_style=MapStyle.SYMMETRIC,
            perimeter_homes=True, corner_homes=True,
        )
    else:
        raise ValueError(f"Unknown preset: {name}")
    if players is not None:
        p.players = players
    return p


# ---------------------------------------------------------------------------
# galcon.Settle exact port
# ---------------------------------------------------------------------------
def g3_settle(planets: List[PlanetSpec], bounds: Bounds, rng: PCG) -> None:
    gc_pad = 8.0 + math.sqrt(0.5)

    # [index, x, y, radius, weight, dx, dy]
    res: List[List[float]] = []
    for _ in range(4):
        res.append([-1, 0.0, 0.0, 72.0, 1000.0 * 1000.0 * 1000.0, 0.0, 0.0])

    for i, o in enumerate(planets):
        res.append([i, o.x, o.y, o.radius + gc_pad, o.radius * o.radius, 0.0, 0.0])
        o.production = go_round(o.production)
        o.ships = go_round(o.ships)

    x1 = bounds.x
    y1 = bounds.y
    x2 = bounds.x + bounds.w
    y2 = bounds.y + bounds.h
    n_res = len(res)

    for _ in range(16):
        for j in range(n_res):
            rj = res[j]
            rj[1] = min(x2 - rj[3], max(x1 + rj[3], rj[1]))
            rj[2] = min(y2 - rj[3], max(y1 + rj[3], rj[2]))
            rj[5] = 0.0
            rj[6] = 0.0
        res[0][1], res[0][2] = x1, y1
        res[1][1], res[1][2] = x2, y1
        res[2][1], res[2][2] = x1, y2
        res[3][1], res[3][2] = x2, y2

        for j in range(n_res):
            a = res[j]
            ax, ay, ar, wa = a[1], a[2], a[3], a[4]
            for k in range(j + 1, n_res):
                b = res[k]
                dx = b[1] - ax
                dy = b[2] - ay
                r = ar + b[3]
                rr = r * r
                dd = dx * dx + dy * dy
                if dd <= rr:
                    d = math.sqrt(dd)
                    if d < 0.001:
                        d = 1.0
                        dx = 2.0 * rng.float64() - 1.0
                        dy = 2.0 * rng.float64() - 1.0
                    wb = b[4]
                    w = wa + wb
                    mx = (ax * wa + b[1] * wb) / w
                    my = (ay * wa + b[2] * wb) / w
                    a[5] += (mx - (r * wb * dx) / (d * w)) - ax
                    a[6] += (my - (r * wb * dy) / (d * w)) - ay
                    b[5] += (mx + (r * wa * dx) / (d * w)) - b[1]
                    b[6] += (my + (r * wa * dy) / (d * w)) - b[2]

        for j in range(n_res):
            rj = res[j]
            rj[1] = go_round(rj[1] + rj[5])
            rj[2] = go_round(rj[2] + rj[6])
            rj[3] = go_round(rj[3])

    for e in res:
        idx = int(e[0])
        if idx < 0:
            continue
        planets[idx].x = e[1]
        planets[idx].y = e[2]


# ---------------------------------------------------------------------------
# Shared Generator Helpers (gen/classic.vex)
# ---------------------------------------------------------------------------
def _make_neutral(x: float, y: float, production: float, ships: float) -> PlanetSpec:
    return PlanetSpec(
        x=x,
        y=y,
        owner=0,
        production=production,
        ships=ships,
        radius=g3_production_to_radius(production),
    )


def _make_home_planet(
    player_idx: int,
    pos: Tuple[float, float],
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
) -> PlanetSpec:
    pl = players[player_idx]
    return PlanetSpec(
        x=pos[0],
        y=pos[1],
        owner=pl.id,
        team=pl.team,
        production=preset.home_production,
        ships=preset.home_ships,
        radius=g3_production_to_radius(preset.home_production),
    )


def _generator_team_side_homes(
    width: float,
    height: float,
    players: Sequence[PlayerSpec],
    home_count: int,
    radius_scale: float,
    rng: PCG,
) -> List[Tuple[int, Tuple[float, float]]]:
    team_players: Dict[int, List[int]] = {}
    teams: List[int] = []
    for i, pl in enumerate(players):
        if pl.team not in team_players:
            teams.append(pl.team)
            team_players[pl.team] = []
        team_players[pl.team].append(i)
    if len(teams) != 2:
        raise ValueError("team-side generators require exactly two teams")
    teams.sort()
    if rng.float64() < 0.5:
        teams[0], teams[1] = teams[1], teams[0]
    homes: List[Tuple[int, Tuple[float, float]]] = []
    for side_i, team in enumerate(teams):
        group = list(team_players[team])
        if len(group) > 1:
            rng.shuffle(group)
        glen = len(group)
        for group_i, player_i in enumerate(group):
            base_y = 0.0
            if glen > 1:
                base_y = (-0.3 + 0.6 * float(group_i) / float(glen - 1)) * height
            for home in range(home_count):
                x = (1.0 if side_i == 1 else -1.0) * (width / 2.0) * radius_scale
                y = base_y + (float(home) - float(home_count - 1) / 2.0) * height * 0.08
                homes.append((player_i, (x, y)))
    return homes


def _generator_perimeter_homes(
    width: float,
    height: float,
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
    start_angle: float,
    radius_scale: float,
    rng: PCG,
) -> List[Tuple[int, Tuple[float, float]]]:
    home_count = g3_preset_home_count(preset)
    n_players = len(players)
    if home_count == 0 or n_players == 0:
        return []
    if preset.team_side_homes:
        return _generator_team_side_homes(width, height, players, home_count, radius_scale, rng)
    order = list(range(n_players))
    if n_players > 1:
        rng.shuffle(order)
    homes: List[Tuple[int, Tuple[float, float]]] = []
    for pos_i, player_i in enumerate(order):
        for home in range(home_count):
            angle = start_angle + float(pos_i) * TAU / float(n_players)
            if home_count > 1:
                step = min(TAU / float(n_players) / float(home_count + 1), TAU / 24.0)
                angle += (float(home) - float(home_count - 1) / 2.0) * step
            x = math.cos(angle) * width / 2.0 * radius_scale
            y = math.sin(angle) * height / 2.0 * radius_scale
            if abs(x) < 0.0001:
                x = 0.0
            if abs(y) < 0.0001:
                y = 0.0
            homes.append((player_i, (x, y)))
    return homes


# ---------------------------------------------------------------------------
# Classic Generator (gen/classic.vex)
# ---------------------------------------------------------------------------
def g3_classic_map(
    width: float,
    height: float,
    total_planets: int,
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
    rng: PCG,
) -> List[PlanetSpec]:
    homes = _generator_perimeter_homes(width, height, preset, players, rng.float64() * TAU, 1.0, rng)
    neutral_count = total_planets - len(homes)
    if neutral_count < 0:
        raise ValueError("classic maps require enough slots for every home")
    max_ships = (
        preset.neutral_max_ships
        if preset.neutral_max_ships > 0.0
        else g3_default_neutral_max_ships(preset)
    )
    out: List[PlanetSpec] = []
    for _ in range(neutral_count):
        prod = math.floor(15.0 + rng.float64() * 86.0)
        ships = math.floor(rng.float64() * (max_ships + 1.0))
        x = -width / 2.0 + rng.float64() * width
        y = -height / 2.0 + rng.float64() * height
        out.append(_make_neutral(x, y, prod, ships))
    for player_i, pos in homes:
        out.append(_make_home_planet(player_i, pos, preset, players))
    return out


# ---------------------------------------------------------------------------
# Philgen3 Generator (gen/philgen3.vex)
# ---------------------------------------------------------------------------
_PHILGEN3_MIN_PROD = 20.0
_PHILGEN3_MAX_PROD = 90.0
_PHILGEN3_MIN_SHIPS = 0.0
_PHILGEN3_SHIP_PROD_FACTOR = 0.15
_PHILGEN3_FAIR_CANDIDATE_COUNT = 64
_PHILGEN3_PROD_RATE = 0.02
_PHILGEN3_FLEET_SPEED = 40.0
_PHILGEN3_HOME_TARGET_SCALE = 8.0


def _philgen3_grid(width: float, height: float, planets: float, symmetric: bool) -> Tuple[int, int]:
    if width <= 0.0 or height <= 0.0 or planets <= 0.0:
        return 0, 0
    target = int(math.ceil(planets))
    rows = max(1, int(go_round(math.sqrt(float(target) * height / width))))
    if symmetric and target % 2 != 0 and rows % 2 == 0:
        rows += 1
    columns = max(1, int(math.ceil(float(target) / float(rows))))
    if symmetric and target % 2 == 0 and columns % 2 != 0:
        columns += 1
    elif symmetric and target % 2 != 0 and columns % 2 == 0:
        columns += 1
    return columns, rows


class _Philgen3Grid:
    def __init__(
        self,
        width: float,
        height: float,
        planets: int,
        symmetric: bool,
        margin_factor: float,
        max_ships: float,
    ) -> None:
        self.width = width
        self.height = height
        self.margin_radius_factor = margin_factor
        self.min_production = _PHILGEN3_MIN_PROD
        self.max_production = _PHILGEN3_MAX_PROD
        self.min_ships = _PHILGEN3_MIN_SHIPS
        self.max_ships = max_ships
        self.ship_production_factor = _PHILGEN3_SHIP_PROD_FACTOR
        self.columns, self.rows = _philgen3_grid(width, height, float(planets), symmetric)

    def stats(self, prod_n: float, ships_n: float) -> Tuple[float, float]:
        prod_n = _clamp(prod_n, 0.0, 1.0)
        ships_n = _clamp(ships_n, 0.0, 1.0)
        prod = prod_n * (self.max_production - self.min_production) + self.min_production
        ships_factor = self.ship_production_factor * prod_n + (1.0 - self.ship_production_factor) * ships_n
        ships = self.min_ships + (self.max_ships - self.min_ships) * ships_factor
        return prod, ships

    def neutral(self, x: float, y: float, rng: PCG) -> PlanetSpec:
        prod, ships = self.stats(rng.float64(), rng.float64())
        return _make_neutral(x, y, prod, ships)

    def place(self, planet: PlanetSpec, row: int, col: int, rng: PCG) -> PlanetSpec:
        cw = self.width / float(self.columns)
        ch = self.height / float(self.rows)
        margin = planet.radius * self.margin_radius_factor
        inset_x = min(margin, cw / 2.0)
        inset_y = min(margin, ch / 2.0)
        left = -self.width / 2.0 + float(col) * cw
        top = -self.height / 2.0 + float(row) * ch
        planet.x = left + inset_x + rng.float64() * (cw - 2.0 * inset_x)
        planet.y = top + inset_y + rng.float64() * (ch - 2.0 * inset_y)
        return planet


def _philgen3_mirror(p: PlanetSpec) -> PlanetSpec:
    return PlanetSpec(
        id=p.id,
        x=-p.x,
        y=-p.y,
        production=p.production,
        ships=p.ships,
        owner=p.owner,
        radius=p.radius,
        team=p.team,
    )


def _philgen3_raw_planets(gen: _Philgen3Grid, total_planets: int, symmetric: bool, rng: PCG) -> List[PlanetSpec]:
    planets: List[PlanetSpec] = []
    if not symmetric:
        skip = min(gen.columns * gen.rows - total_planets, gen.columns)
        skip_start = (gen.columns - skip) // 2
        last_row = gen.rows - 1
        for row in range(gen.rows):
            if len(planets) >= total_planets:
                break
            for col in range(gen.columns):
                if len(planets) >= total_planets:
                    break
                if row == last_row and skip_start <= col < skip_start + skip:
                    continue
                planets.append(gen.place(gen.neutral(0.0, 0.0, rng), row, col, rng))
    else:
        pair_target = total_planets
        if total_planets % 2 != 0:
            if gen.columns % 2 == 0 or gen.rows % 2 == 0:
                raise RuntimeError("odd symmetric philgen3 maps require an odd-by-odd grid")
            pair_target -= 1
        gen_cols = gen.columns // 2
        for row in range(gen.rows):
            if len(planets) >= pair_target:
                break
            for col in range(gen_cols):
                if len(planets) >= pair_target:
                    break
                p = gen.place(gen.neutral(0.0, 0.0, rng), row, col, rng)
                planets.append(p)
                planets.append(_philgen3_mirror(p))
        if gen.columns % 2 != 0:
            center_col = gen.columns // 2
            for row in range(gen.rows // 2):
                if len(planets) >= pair_target:
                    break
                p = gen.place(gen.neutral(0.0, 0.0, rng), row, center_col, rng)
                planets.append(p)
                planets.append(_philgen3_mirror(p))
        if len(planets) < total_planets:
            planets.append(gen.neutral(0.0, 0.0, rng))
    return planets


def _philgen3_nearest_home_slots(
    planets: Sequence[PlanetSpec],
    target_players: Sequence[int],
    target_positions: Sequence[Tuple[float, float]],
) -> Dict[int, int]:
    home_slots: Dict[int, int] = {}
    used_slots = set()
    for target_i, (tx, ty) in enumerate(target_positions):
        best_slot = -1
        best_dist = 0.0
        for slot_n, planet in enumerate(planets):
            if slot_n in used_slots:
                continue
            dx = planet.x - tx
            dy = planet.y - ty
            d = dx * dx + dy * dy
            if best_slot < 0 or d < best_dist:
                best_slot = slot_n
                best_dist = d
        if best_slot < 0:
            raise RuntimeError("perimeter home selection requires an unused grid planet")
        used_slots.add(best_slot)
        home_slots[best_slot] = target_players[target_i]
    return home_slots


def _philgen3_assign_homes(
    planets: Sequence[PlanetSpec],
    home_slots: Dict[int, int],
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
) -> List[PlanetSpec]:
    out: List[PlanetSpec] = []
    for slot_n, p in enumerate(planets):
        if slot_n in home_slots:
            pl = players[home_slots[slot_n]]
            out.append(
                PlanetSpec(
                    id=p.id,
                    x=p.x,
                    y=p.y,
                    production=preset.home_production,
                    ships=preset.home_ships,
                    owner=pl.id,
                    team=pl.team,
                    radius=g3_production_to_radius(preset.home_production),
                )
            )
        else:
            out.append(
                PlanetSpec(
                    id=p.id,
                    x=p.x,
                    y=p.y,
                    production=p.production,
                    ships=p.ships,
                    owner=p.owner,
                    team=p.team,
                    radius=p.radius,
                )
            )
    return out


def _philgen3_fair_groups(preset: PresetConfig, players: Sequence[PlayerSpec]) -> List[List[int]]:
    groups: List[List[int]] = []
    teams: List[int] = []
    for pl in players:
        if preset.teams <= 0:
            groups.append([pl.id])
            continue
        if pl.team in teams:
            groups[teams.index(pl.team)].append(pl.id)
        else:
            teams.append(pl.team)
            groups.append([pl.id])
    return groups


def _philgen3_travel_time(p_from: PlanetSpec, p_to: PlanetSpec) -> float:
    gap = math.hypot(p_from.x - p_to.x, p_from.y - p_to.y) - p_from.radius - p_to.radius
    return max(0.0, gap) / _PHILGEN3_FLEET_SPEED


def _philgen3_group_home_horizon(planets: Sequence[PlanetSpec], groups: Sequence[Sequence[int]]) -> float:
    total = 0.0
    pairs = 0
    for i in range(len(groups)):
        gi = set(groups[i])
        for j in range(i + 1, len(groups)):
            gj = set(groups[j])
            closest = 1e30
            for pf in planets:
                if pf.owner not in gi:
                    continue
                for pt in planets:
                    if pt.owner in gj:
                        closest = min(closest, _philgen3_travel_time(pf, pt))
            if closest < 1e30:
                total += closest
                pairs += 1
    return 0.0 if pairs == 0 else total / float(pairs)


def _philgen3_group_opportunity(planets: Sequence[PlanetSpec], owners: Sequence[int], horizon: float) -> float:
    owner_set = set(owners)
    homes = [p for p in planets if p.owner in owner_set]
    total = 0.0
    for neutral in planets:
        if neutral.owner != 0:
            continue
        travel = 1e30
        for home in homes:
            travel = min(travel, _philgen3_travel_time(home, neutral))
        if travel < horizon:
            produced = neutral.production * _PHILGEN3_PROD_RATE * (horizon - travel)
            total += max(0.0, produced - neutral.ships)
    return total


def _philgen3_fair_group_score(
    planets: Sequence[PlanetSpec], groups: Sequence[Sequence[int]]
) -> Tuple[float, float]:
    horizon = _philgen3_group_home_horizon(planets, groups)
    if horizon <= 0.0:
        return 0.0, 0.0
    richness = 0.0
    imbalance = 0.0
    for factor in (1.0, 2.0, 4.0):
        min_val = 1e30
        max_val = -1e30
        total = 0.0
        for group in groups:
            val = _philgen3_group_opportunity(planets, group, horizon * factor)
            min_val = min(min_val, val)
            max_val = max(max_val, val)
            total += val
        mean = total / float(len(groups))
        richness += mean
        imbalance = max(imbalance, (max_val - min_val) / max(1.0, mean))
    return richness, imbalance


def _philgen3_fair_attempts(group_count: int) -> int:
    multiplier = max(1, group_count - 1)
    if group_count >= 4:
        multiplier = 4
    return _PHILGEN3_FAIR_CANDIDATE_COUNT * multiplier


def _philgen3_select_fair_candidate_index(
    candidates: Sequence[Tuple[List[PlanetSpec], float, float]]
) -> int:
    richnesses = sorted(c[1] for c in candidates)
    n = len(richnesses)
    low = richnesses[int(float(n) * 0.2)]
    high = richnesses[min(n - 1, int(float(n) * 0.8))]
    median = richnesses[n // 2]
    best = -1
    best_imb = 1e30
    best_med_dist = 1e30
    for i, (_, richness, imbalance) in enumerate(candidates):
        if richness < low or richness > high:
            continue
        med_dist = abs(richness - median)
        if best < 0 or imbalance < best_imb or (imbalance == best_imb and med_dist < best_med_dist):
            best = i
            best_imb = imbalance
            best_med_dist = med_dist
    return best


def g3_philgen3_map(
    width: float,
    height: float,
    total_planets: int,
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
    rng: PCG,
) -> List[PlanetSpec]:
    home_count = g3_preset_home_count(preset)
    n_players = len(players)
    total_homes = n_players * home_count
    symmetric = preset.map_style == MapStyle.SYMMETRIC
    fair_asym = preset.map_style == MapStyle.FAIR_ASYMMETRIC

    if total_planets < total_homes:
        raise ValueError("philgen3 maps require at least one slot per home")
    if fair_asym and (n_players < 2 or home_count <= 0):
        raise ValueError("fair-asym philgen3 maps require at least two players with homes")

    max_ships = (
        preset.neutral_max_ships
        if preset.neutral_max_ships > 0.0
        else g3_default_neutral_max_ships(preset)
    )
    margin_factor = preset.margin_radius_factor if preset.margin_radius_factor > 0.0 else 0.5
    gen = _Philgen3Grid(width, height, total_planets, symmetric, margin_factor, max_ships)

    planets = _philgen3_raw_planets(gen, total_planets, symmetric, rng)

    home_players = list(range(n_players))
    if home_count > 0 and n_players > 1 and not preset.team_side_homes:
        rng.shuffle(home_players)

    target_players: List[int] = []
    target_positions: List[Tuple[float, float]] = []
    if home_count > 0 and n_players > 0:
        if preset.team_side_homes:
            team_players: Dict[int, List[int]] = {}
            teams: List[int] = []
            for player_i, player in enumerate(players):
                if player.team not in team_players:
                    teams.append(player.team)
                    team_players[player.team] = []
                team_players[player.team].append(player_i)
            if len(teams) != 2:
                raise ValueError("team-side homes require exactly two teams")
            teams.sort()
            if rng.float64() < 0.5:
                teams[0], teams[1] = teams[1], teams[0]
            for side_i, team in enumerate(teams):
                group = list(team_players[team])
                if len(group) > 1:
                    rng.shuffle(group)
                glen = len(group)
                for group_i, player_i in enumerate(group):
                    player_y = 0.0
                    if glen > 1:
                        player_y = (-0.35 + 0.7 * float(group_i) / float(glen - 1)) * height
                    for home in range(home_count):
                        x = (1.0 if side_i == 1 else -1.0) * height * _PHILGEN3_HOME_TARGET_SCALE / 2.0
                        y = (
                            (player_y + (float(home) - float(home_count - 1) / 2.0) * height * 0.08)
                            * width
                            / height
                            * _PHILGEN3_HOME_TARGET_SCALE
                        )
                        target_players.append(player_i)
                        target_positions.append((x, y))
        else:
            if preset.corner_homes and n_players == 4:
                start_angle = TAU / 8.0
            elif preset.corner_homes and n_players <= 2:
                start_angle = TAU / 8.0 + math.floor(rng.float64() * 4.0) * TAU / 4.0
            elif preset.perimeter_homes:
                start_angle = rng.float64() * TAU
            else:
                start_angle = TAU / 2.0
            for pos_i, player_i in enumerate(home_players):
                for home in range(home_count):
                    angle = start_angle + float(pos_i) * TAU / float(n_players)
                    if home_count > 1:
                        step = min(TAU / float(n_players) / float(home_count + 1), TAU / 24.0)
                        angle += (float(home) - float(home_count - 1) / 2.0) * step
                    target_players.append(player_i)
                    target_positions.append(
                        (
                            math.cos(angle) * height * _PHILGEN3_HOME_TARGET_SCALE / 2.0,
                            math.sin(angle) * width * _PHILGEN3_HOME_TARGET_SCALE / 2.0,
                        )
                    )

    home_slots: Dict[int, int] = {}
    if target_positions:
        home_slots = _philgen3_nearest_home_slots(planets, target_players, target_positions)

    fair_groups = _philgen3_fair_groups(preset, players)
    attempts = _philgen3_fair_attempts(len(fair_groups)) if fair_asym else 1
    candidates: List[Tuple[List[PlanetSpec], float, float]] = []
    settle_bounds = Bounds(-width / 2.0, -height / 2.0, width, height)

    for _ in range(attempts):
        cand_planets = planets
        cand_home_slots = home_slots
        if fair_asym:
            cand_planets = _philgen3_raw_planets(gen, total_planets, symmetric, rng)
            if target_positions:
                cand_home_slots = _philgen3_nearest_home_slots(cand_planets, target_players, target_positions)
        assigned = _philgen3_assign_homes(cand_planets, cand_home_slots, preset, players)
        richness = 0.0
        imbalance = 0.0
        if fair_asym:
            g3_settle(assigned, settle_bounds, rng)
            richness, imbalance = _philgen3_fair_group_score(assigned, fair_groups)
        candidates.append((assigned, richness, imbalance))

    if fair_asym:
        return candidates[_philgen3_select_fair_candidate_index(candidates)][0]
    return candidates[0][0]


# ---------------------------------------------------------------------------
# SAAND V17.3 "Wild Core Matrix" (gen/saand.vex)
# ---------------------------------------------------------------------------
@dataclass
class SaandRotation:
    last_core: int = 0
    core_streak: int = 0
    last_generator: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    last_distance_change: bool = False
    distance_streak: int = 0
    wild: List[bool] = field(default_factory=lambda: [False] * 15)
    slot: int = 0
    last_wild: bool = False


def saand_keeps_authored_geometry(preset: PresetConfig, player_count: int) -> bool:
    return preset.map_style == MapStyle.SAAND and player_count == 2 and g3_preset_home_count(preset) == 1


_SAAND_CORE_1 = 0
_SAAND_CORE_2 = 1
_SAAND_CORE_3 = 2
_SAAND_CORE_4 = 3
_SAAND_CORE_5 = 4

_SAAND_V1 = 0
_SAAND_V3 = 1
_SAAND_V5 = 2
_SAAND_V7 = 3
_SAAND_V11 = 4
_SAAND_V12 = 5
_SAAND_V13 = 6
_SAAND_V4 = 7
_SAAND_V6 = 8
_SAAND_V8 = 9
_SAAND_V9 = 10
_SAAND_V10 = 11
_SAAND_FRACTION = 12
_SAAND_V160 = 13
_SAAND_V161 = 14
_SAAND_V167 = 15

_SAAND_NO_CAT = -1
_SAAND_BALANCED = 0
_SAAND_PRODUCTION = 1
_SAAND_PRESSURE = 2
_SAAND_POSITION = 3

_SAAND_V14 = 0
_SAAND_V142 = 1
_SAAND_V15 = 2
_SAAND_V16_HYBRID = 3
_SAAND_V16_FORTRESS = 4

_SAAND_RADIAL = 0
_SAAND_SPINE = 1
_SAAND_HYBRID = 2
_SAAND_FLANK = 3
_SAAND_CORE_LENS = 4

_SAAND_ROOMY = 1
_SAAND_PROCEDURAL = 2

_SAAND_PLACE_LAYOUT = 0
_SAAND_PLACE_RADIUS = 1
_SAAND_PLACE_LOOSE = 2

_SAAND_GAMBIT_NONE = 0
_SAAND_GAMBIT_DISCOUNT = 1
_SAAND_GAMBIT_PREMIUM = 2

_SAAND_REF_WIDTH = 1460.0
_SAAND_REF_HEIGHT = 650.0
_SAAND_COST_MIN = 0.0
_SAAND_COST_MAX = 65.0
_SAAND_EPSILON = 0.000001
_SAAND_PLACEMENT_GAP = 9.0
_SAAND_MAX_ATTEMPTS = 4096
_SAAND_LEGACY_DRAWS = 1000
_SAAND_MAP_ATTEMPTS = 24
_SAAND_PLACEMENT_RETRIES = 12
_SAAND_MAX_GAMBIT_PAIRS = 1
_SAAND_MAX_STREAK = 2
_SAAND_BLOCK_MAPS = 15
_SAAND_BLOCK_WILDS = 5
_SAAND_HIGH_PRODUCTION = 80.0
_SAAND_GAMBIT_PRODUCTION = 85.0
_SAAND_ROOMY_CHANCE = 0.50
_SAAND_GAMBIT_CHANCE = 0.12
_SAAND_DISTANCE_CHANCE = 0.50
_SAAND_WILD_DISTANCE = 0.75
_SAAND_CORE5_PROFILE = 0.40
_SAAND_CONTESTED_BALANCE = 0.35
_SAAND_NEAR_HOME = 420.0
_SAAND_FLANK_OFFSET = 100.0
_SAAND_DENSITY_RADIUS = 120.0
_SAAND_V160_REACH = 1.5
_SAAND_LEGACY_DENSITY = 0.15
_SAAND_LEGACY_NEAR_HOME = 0.45
_SAAND_HOME_ORBIT_Y = 0.4333333
_SAAND_TIER_LIMIT = -1.0

_SAAND_CORE_GENERATORS = (
    (_SAAND_V1, _SAAND_V3, _SAAND_V5, _SAAND_V7),
    (_SAAND_V11, _SAAND_V12, _SAAND_V13, _SAAND_FRACTION),
    (_SAAND_V160, _SAAND_V161, _SAAND_V167),
    (_SAAND_V4, _SAAND_V6, _SAAND_V8),
    (_SAAND_V9, _SAAND_V10),
)

_SAAND_TIERS = (
    ((30, 51, 5, 10), (51, 76, 11, 30), (76, 90, 30, 45), (90, _SAAND_TIER_LIMIT, 45, 60)),
    ((30, 46, 1, 5), (46, 61, 5, 10), (61, 75, 11, 29), (75, 90, 30, 45), (90, _SAAND_TIER_LIMIT, 45, 60)),
    ((20, 41, 0, 5), (41, 61, 5, 10), (61, 81, 20, 35), (81, 100, 36, 55), (100, _SAAND_TIER_LIMIT, 56, 65)),
    ((30, 51, 5, 10), (51, 71, 10, 20), (71, 81, 20, 30), (81, 100, 30, 60), (100, _SAAND_TIER_LIMIT, 40, 70)),
    ((0, 0.60, 0, 8), (0.60, 0.90, 8, 20), (0.90, 1.20, 20, 40), (1.20, _SAAND_TIER_LIMIT, 40, 70)),
    ((15, 40, 0, 8), (40, 60, 8, 18), (60, 80, 20, 28), (80, 100, 35, 45), (100, _SAAND_TIER_LIMIT, 50, 60)),
    ((_SAAND_TIER_LIMIT, 40, 0, 8), (40, 60, 8, 20), (60, 80, 20, 35), (80, _SAAND_TIER_LIMIT, 35, 60)),
    ((20, 40, 0, 5), (40, 66, 6, 15), (66, 86, 16, 40), (86, 100, 41, 60), (100, _SAAND_TIER_LIMIT, 60, 70)),
    ((20, 41, 0, 5), (41, 66, 5, 15), (66, 81, 12, 30), (81, 100, 25, 60), (100, _SAAND_TIER_LIMIT, 30, 70)),
    ((20, 41, 0, 5), (41, 61, 10, 20), (61, 81, 20, 30), (81, _SAAND_TIER_LIMIT, 35, 70)),
    ((15, 41, 0, 5), (41, 61, 5, 10), (61, 71, 11, 20), (71, _SAAND_TIER_LIMIT, 20, 40)),
    ((15, 30, 0, 3), (30, 51, 4, 9), (51, 71, 10, 20), (71, 80, 20, 35), (80, _SAAND_TIER_LIMIT, 30, 40)),
)

_SAAND_TOPOLOGIES = (
    (0.14, 0.38),
    (0.20, 0.18),
    (0.84, 0.26),
    (0.17, 0.73),
    (0.83, 0.72),
)

_SAAND_CATEGORY_TOPOLOGIES = (
    (_SAAND_V14, _SAAND_V16_HYBRID),
    (_SAAND_V14, _SAAND_V142),
    (_SAAND_V15, _SAAND_V16_HYBRID),
    (_SAAND_V142, _SAAND_V16_FORTRESS, _SAAND_V16_HYBRID),
)


@dataclass(frozen=True)
class _SaandProfile:
    name: str
    category: int
    lens: int
    weight: float = 0.0
    radial_weight: float = 0.0
    spine_weight: float = 0.0
    density_weight: float = 0.0
    tunnel_bonus: float = 0.0


_SAAND_PROFILES = (
    _SaandProfile("Equilibrium", _SAAND_BALANCED, _SAAND_RADIAL, density_weight=4.0),
    _SaandProfile("Centrifugal", _SAAND_PRODUCTION, _SAAND_RADIAL, weight=-0.20, density_weight=3.0),
    _SaandProfile("Inward Squeeze", _SAAND_PRESSURE, _SAAND_SPINE, weight=-0.30, density_weight=3.0),
    _SaandProfile("Singularity", _SAAND_PRESSURE, _SAAND_CORE_LENS, weight=-0.22, density_weight=3.0),
    _SaandProfile("Fortress Bastion", _SAAND_POSITION, _SAAND_SPINE, weight=0.25, density_weight=5.0),
    _SaandProfile("Flank Market", _SAAND_POSITION, _SAAND_FLANK, weight=-0.24, density_weight=3.0),
    _SaandProfile("V16-Hybrid", _SAAND_POSITION, _SAAND_HYBRID, radial_weight=-0.12, spine_weight=-0.16, density_weight=4.0),
)

_SAAND_V160_PROFILES = (
    _SaandProfile("Equilibrium", _SAAND_BALANCED, _SAAND_RADIAL, density_weight=5.0, tunnel_bonus=0.15),
    _SaandProfile("Centrifugal", _SAAND_PRODUCTION, _SAAND_RADIAL, radial_weight=-0.25, density_weight=3.0, tunnel_bonus=0.20),
    _SaandProfile("Inward Squeeze", _SAAND_PRESSURE, _SAAND_SPINE, spine_weight=-0.35, density_weight=3.0, tunnel_bonus=0.25),
    _SaandProfile("Hybrid Crucible", _SAAND_POSITION, _SAAND_HYBRID, radial_weight=-0.15, spine_weight=-0.20, density_weight=4.0, tunnel_bonus=0.30),
    _SaandProfile("Fortress Bastion", _SAAND_POSITION, _SAAND_HYBRID, radial_weight=0.20, spine_weight=0.20, density_weight=6.0, tunnel_bonus=0.35),
)


@dataclass
class _SaandDesign:
    core: int = 0
    generator: int = 0
    wild: bool = False
    distance_change: bool = False
    category: int = _SAAND_NO_CAT
    topology: int = 0
    profile: _SaandProfile = _SAAND_PROFILES[0]
    profiled: bool = False
    layout: int = _SAAND_PROCEDURAL


def _saand_rand_int(lo: int, hi: int, rng: PCG) -> int:
    return min(lo + int(math.floor(rng.float64() * float(hi - lo + 1))), hi)


def _saand_uniform(lo: float, hi: float, rng: PCG) -> float:
    return lo + (hi - lo) * rng.float64()


def _saand_hill_radius(preset: PresetConfig) -> float:
    if preset.mode == "zap" or preset.mode == "king":
        return g3_hill_radius()
    return 0.0


def _saand_roll_wild_block(after_wild: bool, rng: PCG) -> List[bool]:
    first = 1 if after_wild else 0
    gaps = list(range(_SAAND_BLOCK_MAPS - _SAAND_BLOCK_WILDS + 1 - first))
    rng.shuffle(gaps)
    picks = sorted(gaps[:_SAAND_BLOCK_WILDS])
    block = [False] * _SAAND_BLOCK_MAPS
    for i, pick in enumerate(picks):
        block[first + pick + i] = True
    return block


def _saand_roll_category(rng: PCG) -> int:
    weights = (40, 20, 20, 20)
    roll = _saand_rand_int(1, 100, rng)
    category = 0
    while roll > weights[category]:
        roll -= weights[category]
        category += 1
    return category


def _saand_roll_v167_profile(rng: PCG) -> _SaandProfile:
    category = _saand_roll_category(rng)
    matches = [p for p in _SAAND_PROFILES if p.category == category]
    return matches[_saand_rand_int(0, len(matches) - 1, rng)]


def _saand_roll_spatial_design(design: _SaandDesign, rng: PCG) -> _SaandDesign:
    if design.generator == _SAAND_V160:
        design.profile = _SAAND_V160_PROFILES[_saand_rand_int(0, len(_SAAND_V160_PROFILES) - 1, rng)]
    elif design.generator == _SAAND_V167:
        design.profile = _saand_roll_v167_profile(rng)
    else:
        design.profile = _SAAND_PROFILES[_saand_rand_int(0, 2, rng)]
    design.category = design.profile.category
    topos = _SAAND_CATEGORY_TOPOLOGIES[design.category]
    design.topology = topos[_saand_rand_int(0, len(topos) - 1, rng)]
    if rng.float64() < _SAAND_ROOMY_CHANCE:
        design.layout = _SAAND_ROOMY
    return design


def _saand_roll_design(history: SaandRotation, rng: PCG) -> _SaandDesign:
    if history.slot == 0 or history.slot >= _SAAND_BLOCK_MAPS:
        history.wild = _saand_roll_wild_block(history.last_wild, rng)
        history.slot = 0
    wild = history.wild[history.slot]
    if wild:
        cores = [_SAAND_CORE_4, _SAAND_CORE_5]
    else:
        cores = [
            core
            for core in range(_SAAND_CORE_1, _SAAND_CORE_3 + 1)
            if history.core_streak < _SAAND_MAX_STREAK or history.last_core != core
        ]
    core = cores[_saand_rand_int(0, len(cores) - 1, rng)]
    generators = [
        gen
        for gen in _SAAND_CORE_GENERATORS[core]
        if history.core_streak == 0 or history.last_core != core or history.last_generator[core] != gen
    ]
    design = _SaandDesign(
        core=core,
        generator=generators[_saand_rand_int(0, len(generators) - 1, rng)],
        wild=wild,
        category=_SAAND_NO_CAT,
        layout=_SAAND_PROCEDURAL,
    )
    if core == _SAAND_CORE_3:
        return _saand_roll_spatial_design(design, rng)
    if core == _SAAND_CORE_5 and rng.float64() < _SAAND_CORE5_PROFILE:
        design.profile = _saand_roll_v167_profile(rng)
        design.profiled = True
        return design
    chance = _SAAND_WILD_DISTANCE if core == _SAAND_CORE_4 else _SAAND_DISTANCE_CHANCE
    design.distance_change = rng.float64() < chance
    if history.distance_streak >= _SAAND_MAX_STREAK and history.last_distance_change == design.distance_change:
        design.distance_change = not design.distance_change
    return design


def _saand_distance_eligible(design: _SaandDesign) -> bool:
    return design.core != _SAAND_CORE_3 and not design.profiled


def _saand_advance_rotation(history: SaandRotation, design: _SaandDesign) -> None:
    if history.core_streak > 0 and history.last_core == design.core:
        history.core_streak += 1
    else:
        history.last_core = design.core
        history.core_streak = 1
    history.last_generator[design.core] = design.generator
    if _saand_distance_eligible(design):
        if history.distance_streak > 0 and history.last_distance_change == design.distance_change:
            history.distance_streak += 1
        else:
            history.last_distance_change = design.distance_change
            history.distance_streak = 1
    history.slot += 1
    history.last_wild = design.wild


def _saand_homes(
    width: float,
    height: float,
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
    design: _SaandDesign,
    rng: PCG,
) -> List[Tuple[int, Tuple[float, float]]]:
    if not saand_keeps_authored_geometry(preset, len(players)):
        return _generator_perimeter_homes(width, height, preset, players, 0.0, 0.7, rng)
    if design.core == _SAAND_CORE_3:
        fx, fy = _SAAND_TOPOLOGIES[design.topology]
        hx = (fx - 0.5) * width
        hy = (fy - 0.5) * height
    else:
        theta = float(_saand_rand_int(0, 359, rng)) * TAU / 360.0
        margin = g3_production_to_radius(preset.home_production) + _SAAND_PLACEMENT_GAP
        hx = _clamp(width / 2.0 * math.cos(theta), -width / 2.0 + margin, width / 2.0 - margin)
        hy = _clamp(height * _SAAND_HOME_ORBIT_Y * math.sin(theta), -height / 2.0 + margin, height / 2.0 - margin)
    first = 1 if rng.float64() < 0.5 else 0
    return [(first, (hx, hy)), (1 - first, (-hx, -hy))]


def _saand_min_spacing(design: _SaandDesign, pairs: int, planets: int, width: float, height: float) -> float:
    if design.core != _SAAND_CORE_3:
        return 0.0
    spacing = 145.0 if design.layout == _SAAND_ROOMY else 105.0
    ref_planets = 24.0
    if pairs > 12:
        spacing = 125.0 if design.layout == _SAAND_ROOMY else 95.0
        ref_planets = 30.0
    area = width * height / (_SAAND_REF_WIDTH * _SAAND_REF_HEIGHT)
    return spacing * math.sqrt(area * ref_planets / max(float(planets), 1.0))


def _saand_nearest_anchor(anchors: Sequence[Tuple[float, float]], px: float, py: float) -> float:
    nearest = 1e30
    for ax, ay in anchors:
        d = math.hypot(px - ax, py - ay)
        if d < nearest:
            nearest = d
    return nearest


def _saand_max_nearest_anchor(anchors: Sequence[Tuple[float, float]], width: float, height: float) -> float:
    maximum = 0.0
    for cx, cy in (
        (-width / 2.0, -height / 2.0),
        (width / 2.0, -height / 2.0),
        (-width / 2.0, height / 2.0),
        (width / 2.0, height / 2.0),
    ):
        maximum = max(maximum, _saand_nearest_anchor(anchors, cx, cy))
    n = len(anchors)
    for i in range(n):
        h1x, h1y = anchors[i]
        for j in range(i + 1, n):
            h2x, h2y = anchors[j]
            dx = h2x - h1x
            dy = h2y - h1y
            mx = (h1x + h2x) / 2.0
            my = (h1y + h2y) / 2.0
            if abs(dy) > _SAAND_EPSILON:
                for edge_x in (-width / 2.0, width / 2.0):
                    edge_y = my - (edge_x - mx) * dx / dy
                    if -height / 2.0 <= edge_y <= height / 2.0:
                        maximum = max(maximum, _saand_nearest_anchor(anchors, edge_x, edge_y))
            if abs(dx) > _SAAND_EPSILON:
                for edge_y in (-height / 2.0, height / 2.0):
                    edge_x = mx - (edge_y - my) * dy / dx
                    if -width / 2.0 <= edge_x <= width / 2.0:
                        maximum = max(maximum, _saand_nearest_anchor(anchors, edge_x, edge_y))
    for i in range(n):
        ax, ay = anchors[i]
        for j in range(i + 1, n):
            bx, by = anchors[j]
            for k in range(j + 1, n):
                cx, cy = anchors[k]
                d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                if abs(d) <= _SAAND_EPSILON:
                    continue
                aa = ax * ax + ay * ay
                bb = bx * bx + by * by
                cc = cx * cx + cy * cy
                ux = (aa * (by - cy) + bb * (cy - ay) + cc * (ay - by)) / d
                uy = (aa * (cx - bx) + bb * (ax - cx) + cc * (bx - ax)) / d
                if -width / 2.0 <= ux <= width / 2.0 and -height / 2.0 <= uy <= height / 2.0:
                    maximum = max(maximum, _saand_nearest_anchor(anchors, ux, uy))
    return maximum


def _saand_spine_axis(
    homes: Sequence[Tuple[int, Tuple[float, float]]], team_sides: bool
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if team_sides:
        lx = ly = rx = ry = 0.0
        ln = rn = 0.0
        for _, (hx, hy) in homes:
            if hx < 0.0:
                lx += hx
                ly += hy
                ln += 1.0
            else:
                rx += hx
                ry += hy
                rn += 1.0
        if ln > 0.0 and rn > 0.0:
            return (lx / ln, ly / ln), (rx / rn, ry / rn)
    a = homes[0][1]
    b = homes[1][1]
    maximum = math.hypot(a[0] - b[0], a[1] - b[1])
    for i in range(len(homes)):
        for j in range(i + 1, len(homes)):
            d = math.hypot(homes[i][1][0] - homes[j][1][0], homes[i][1][1] - homes[j][1][1])
            if d > maximum:
                maximum = d
                a, b = homes[i][1], homes[j][1]
    return a, b


@dataclass
class _SaandGeometry:
    width: float
    height: float
    scale: float
    homes: List[Tuple[float, float]]
    anchors: List[Tuple[float, float]]
    a: Tuple[float, float]
    b: Tuple[float, float]
    u: Tuple[float, float]
    n: Tuple[float, float]
    half: float
    max_home: float
    max_spine: float
    max_flank: float
    max_core: float


def _saand_make_geometry(
    width: float,
    height: float,
    homes: Sequence[Tuple[int, Tuple[float, float]]],
    team_sides: bool,
) -> _SaandGeometry:
    scale = min(width / _SAAND_REF_WIDTH, height / _SAAND_REF_HEIGHT)
    a = (width * 0.35, 0.0)
    b = (-width * 0.35, 0.0)
    home_pts = [pos for _, pos in homes]
    if len(homes) >= 2:
        a, b = _saand_spine_axis(homes, team_sides)
    anchors = list(home_pts) if home_pts else [a, b]
    half = math.hypot(a[0] - b[0], a[1] - b[1]) / 2.0
    if half <= _SAAND_EPSILON:
        raise RuntimeError("saand homes cannot share one position")
    ux = (a[0] - b[0]) / (2.0 * half)
    uy = (a[1] - b[1]) / (2.0 * half)
    nx, ny = -uy, ux
    max_home = _saand_max_nearest_anchor(anchors, width, height)
    max_spine = max_flank = max_core = 0.0
    for cx, cy in (
        (-width / 2.0, -height / 2.0),
        (width / 2.0, -height / 2.0),
        (-width / 2.0, height / 2.0),
        (width / 2.0, height / 2.0),
    ):
        max_spine = max(max_spine, abs(cx * ux + cy * uy))
        max_flank = max(max_flank, abs(cx * nx + cy * ny))
        max_core = max(max_core, math.hypot(cx, cy))
    return _SaandGeometry(
        width=width,
        height=height,
        scale=scale,
        homes=home_pts,
        anchors=anchors,
        a=a,
        b=b,
        u=(ux, uy),
        n=(nx, ny),
        half=half,
        max_home=max_home,
        max_spine=max_spine,
        max_flank=max_flank,
        max_core=max_core,
    )


def _saand_production_range(generator: int) -> Tuple[float, float]:
    if generator in (_SAAND_V4, _SAAND_V6, _SAAND_V8):
        return 20.0, 120.0
    if generator == _SAAND_V5:
        return 20.0, 110.0
    if generator == _SAAND_V7:
        return 30.0, 120.0
    if generator == _SAAND_V9:
        return 15.0, 80.0
    if generator == _SAAND_V10:
        return 15.0, 90.0
    if generator in (_SAAND_V160, _SAAND_V161, _SAAND_V167):
        return 18.0, 100.0
    return 30.0, 100.0


def _saand_planets_separated(a: PlanetSpec, b: PlanetSpec) -> bool:
    minimum = a.radius + b.radius + _SAAND_PLACEMENT_GAP
    return math.hypot(a.x - b.x, a.y - b.y) + _SAAND_EPSILON >= minimum


def _saand_can_place(planet: PlanetSpec, occupied: Sequence[PlanetSpec], width: float, height: float) -> bool:
    margin = planet.radius + _SAAND_PLACEMENT_GAP
    if (
        planet.x < -width / 2.0 + margin
        or planet.x > width / 2.0 - margin
        or planet.y < -height / 2.0 + margin
        or planet.y > height / 2.0 - margin
    ):
        return False
    for other in occupied:
        if not _saand_planets_separated(planet, other):
            return False
    return True


def _saand_random_neutral(
    width: float, height: float, production: float, occupied: Sequence[PlanetSpec], rng: PCG
) -> PlanetSpec:
    radius = g3_production_to_radius(production)
    margin = radius + _SAAND_PLACEMENT_GAP
    span_x = width - 2.0 * margin
    span_y = height - 2.0 * margin
    if span_x <= 0.0 or span_y <= 0.0:
        raise RuntimeError("saand map bounds are too small for a neutral")
    for _ in range(_SAAND_MAX_ATTEMPTS):
        planet = _make_neutral(
            -width / 2.0 + margin + rng.float64() * span_x,
            -height / 2.0 + margin + rng.float64() * span_y,
            production,
            0.0,
        )
        if _saand_can_place(planet, occupied, width, height):
            return planet
    raise RuntimeError("saand could not place an unpaired neutral without overlap")


def _saand_roll_productions(pairs: int, rng: PCG) -> List[float]:
    low = int(math.floor(float(pairs) * 0.30 + 0.5))
    medium = int(math.floor(float(pairs) * 0.36 + 0.5))
    productions = [0.0] * pairs
    for i in range(pairs):
        if i < low:
            productions[i] = float(_saand_rand_int(18, 49, rng))
        elif i < low + medium:
            productions[i] = float(_saand_rand_int(50, 79, rng))
        else:
            productions[i] = float(_saand_rand_int(80, 100, rng))
    rng.shuffle(productions)
    return productions


def _saand_roll_legacy_productions(generator: int, pairs: int, rng: PCG) -> List[float]:
    lo, hi = _saand_production_range(generator)
    return [float(_saand_rand_int(int(lo), int(hi), rng)) for _ in range(pairs)]


def _saand_mean_production(productions: Sequence[float], extras: Sequence[PlanetSpec]) -> float:
    total = 2.0 * sum(productions) + sum(p.production for p in extras)
    count = 2.0 * float(len(productions)) + float(len(extras))
    return total / max(count, 1.0)


def _saand_tier_edge(edge: float, limit: float, scale: float) -> float:
    if edge == _SAAND_TIER_LIMIT:
        return limit
    return edge * scale


def _saand_legacy_tier(
    generator: int, production: float, mean_production: float, bias: float
) -> Tuple[float, float, float, float]:
    lo, hi = _saand_production_range(generator)
    if generator == _SAAND_FRACTION:
        return lo, hi, math.floor(production / 20.0), math.floor(production * 2.0 / 3.0)
    scale = mean_production if generator == _SAAND_V11 else 1.0
    rows = _SAAND_TIERS[generator]
    row = rows[-1]
    for cand in rows:
        if (
            production >= _saand_tier_edge(cand[0], lo, scale)
            and production < _saand_tier_edge(cand[1], hi, scale)
        ):
            row = cand
            break
    cost_lo = max(0.0, row[2] + bias)
    return (
        max(lo, _saand_tier_edge(row[0], lo, scale)),
        _saand_tier_edge(row[1], hi, scale),
        cost_lo,
        max(cost_lo, row[3] + bias),
    )


def _saand_roll_tier(
    generator: int, production: float, mean_production: float, rng: PCG
) -> Tuple[float, float, float, float]:
    bias = float(_saand_rand_int(-5, 5, rng)) if generator == _SAAND_V13 else 0.0
    return _saand_legacy_tier(generator, production, mean_production, bias)


def _saand_ratio(value: float, maximum: float) -> float:
    return _clamp(value / max(maximum, _SAAND_EPSILON), 0.0, 1.0)


def _saand_home_ratio(g: _SaandGeometry, px: float, py: float) -> float:
    return _saand_ratio(_saand_nearest_anchor(g.anchors, px, py), g.max_home)


def _saand_slide_production(tier: Tuple[float, float, float, float], home: float) -> float:
    return math.floor(tier[0] + home * (tier[1] - tier[0]) + 0.5)


def _saand_sample_topology(topology: int, rng: PCG) -> Tuple[float, float]:
    if topology == _SAAND_V14:
        return _saand_uniform(0.10, 1.20, rng), _saand_uniform(-1.18, 1.18, rng)
    if topology == _SAAND_V142:
        u = _saand_uniform(0.08, 1.20, rng)
        mag = _saand_uniform(0.02, 0.60, rng)
        if rng.float64() < 0.70:
            mag = _saand_uniform(0.50, 1.15, rng)
        if rng.float64() < 0.5:
            mag = -mag
        return u, mag
    if topology == _SAAND_V15:
        u = _saand_uniform(0.68, 1.20, rng)
        if rng.float64() < 0.70:
            u = _saand_uniform(0.06, 0.68, rng)
        return u, _saand_uniform(-1.17, 1.17, rng)
    if topology == _SAAND_V16_HYBRID:
        lane = rng.float64()
        u = _saand_uniform(0.06, 1.20, rng)
        if lane < 0.30:
            return u, _saand_uniform(0.40, 1.12, rng)
        if lane < 0.60:
            return u, _saand_uniform(-1.12, -0.40, rng)
        return u, _saand_uniform(-0.40, 0.40, rng)
    region = rng.float64()
    if region < 0.40:
        return _saand_uniform(0.42, 1.18, rng), _saand_uniform(0.16, 1.14, rng)
    if region < 0.80:
        return _saand_uniform(0.42, 1.18, rng), _saand_uniform(-1.14, -0.16, rng)
    return _saand_uniform(0.05, 0.59, rng), _saand_uniform(-0.70, 0.70, rng)


def _saand_sample_candidate(g: _SaandGeometry, topology: int, bias: float, rng: PCG) -> Tuple[float, float]:
    if rng.float64() < bias:
        uvx, uvy = _saand_sample_topology(topology, rng)
        return (
            g.u[0] * (uvx * g.half) + g.n[0] * (uvy * g.height * 0.48),
            g.u[1] * (uvx * g.half) + g.n[1] * (uvy * g.height * 0.48),
        )
    px = (rng.float64() - 0.5) * g.width
    py = (rng.float64() - 0.5) * g.height
    if px * g.u[0] + py * g.u[1] < 0.0:
        px, py = -px, -py
    return px, py


def _saand_candidate_separation(
    g: _SaandGeometry,
    px: float,
    py: float,
    radius: float,
    placed: Sequence[PlanetSpec],
    spaced: Sequence[Tuple[float, float]],
    spacing: float,
) -> Tuple[float, bool]:
    margin = radius + _SAAND_PLACEMENT_GAP
    if abs(px) > g.width / 2.0 - margin or abs(py) > g.height / 2.0 - margin or math.hypot(px, py) <= margin:
        return 0.0, False
    qx, qy = -px, -py
    nearest = math.hypot(px - qx, py - qy)
    for ox, oy in spaced:
        nearest = min(nearest, min(math.hypot(px - ox, py - oy), math.hypot(qx - ox, qy - oy)))
    if nearest < spacing:
        return 0.0, False
    for item in placed:
        gap = radius + item.radius + _SAAND_PLACEMENT_GAP
        if math.hypot(px - item.x, py - item.y) < gap or math.hypot(qx - item.x, qy - item.y) < gap:
            return 0.0, False
    return nearest, True


def _saand_place_pairs(
    g: _SaandGeometry,
    topology: int,
    layout: int,
    productions: Sequence[float],
    blocked: Sequence[PlanetSpec],
    spacing: float,
    radius_only: bool,
    rng: PCG,
) -> Tuple[List[Tuple[float, float]], bool]:
    draws = 35
    bias = 0.75
    retries = _SAAND_PLACEMENT_RETRIES
    if radius_only:
        layout = _SAAND_PROCEDURAL
        draws = _SAAND_MAX_ATTEMPTS
        retries = 1
    elif layout == _SAAND_ROOMY:
        draws = 120
        bias = 0.60
    for _ in range(retries):
        seeds: List[Tuple[float, float]] = []
        placed = list(blocked)
        spaced = list(g.homes)
        for production in productions:
            radius = g3_production_to_radius(production)
            candidates: List[Tuple[float, float, float]] = []
            for _ in range(draws):
                px, py = _saand_sample_candidate(g, topology, bias, rng)
                sep, ok = _saand_candidate_separation(g, px, py, radius, placed, spaced, spacing)
                if ok:
                    candidates.append((px, py, sep))
                    if layout != _SAAND_ROOMY:
                        break
            if not candidates:
                break
            pick = (candidates[0][0], candidates[0][1])
            if layout == _SAAND_ROOMY:
                candidates.sort(key=lambda c: c[2])
                top = min(5, len(candidates))
                c = candidates[len(candidates) - 1 - _saand_rand_int(0, top - 1, rng)]
                pick = (c[0], c[1])
            mirror = (-pick[0], -pick[1])
            seeds.append(pick)
            spaced.append(pick)
            spaced.append(mirror)
            placed.append(_make_neutral(pick[0], pick[1], production, 0.0))
            placed.append(_make_neutral(mirror[0], mirror[1], production, 0.0))
        if len(seeds) == len(productions):
            return seeds, True
    return [], False


def _saand_place_legacy(
    g: _SaandGeometry,
    distance_change: bool,
    tiers: Sequence[Tuple[float, float, float, float]],
    nominal: Sequence[float],
    blocked: Sequence[PlanetSpec],
    draws: int,
    loose: bool,
    rng: PCG,
) -> Tuple[List[Tuple[float, float]], List[float], bool]:
    n = len(tiers)
    seeds: List[Tuple[float, float]] = [(0.0, 0.0)] * n
    productions: List[float] = [0.0] * n
    placed = list(blocked)
    for i, tier in enumerate(tiers):
        found = False
        for _ in range(draws):
            if found:
                break
            px, py = _saand_sample_candidate(g, _SAAND_V14, 0.0, rng)
            production = nominal[i]
            if distance_change:
                production = _saand_slide_production(tier, _saand_home_ratio(g, px, py))
            _, ok = _saand_candidate_separation(
                g, px, py, g3_production_to_radius(production), placed, (), 0.0
            )
            if ok or loose:
                seeds[i] = (px, py)
                productions[i] = production
                found = True
        if not found:
            return [], [], False
        placed.append(_make_neutral(seeds[i][0], seeds[i][1], productions[i], 0.0))
        placed.append(_make_neutral(-seeds[i][0], -seeds[i][1], productions[i], 0.0))
    return seeds, productions, True


def _saand_loose_pairs(
    g: _SaandGeometry, productions: Sequence[float], rng: PCG
) -> List[Tuple[float, float]]:
    seeds: List[Tuple[float, float]] = []
    for prod in productions:
        margin = g3_production_to_radius(prod) + _SAAND_PLACEMENT_GAP
        px = (rng.float64() - 0.5) * (g.width - 2.0 * margin)
        py = (rng.float64() - 0.5) * (g.height - 2.0 * margin)
        if px * g.u[0] + py * g.u[1] < 0.0:
            px, py = -px, -py
        seeds.append((px, py))
    return seeds


def _saand_pairs_fit(
    g: _SaandGeometry,
    seeds: Sequence[Tuple[float, float]],
    productions: Sequence[float],
    blocked: Sequence[PlanetSpec],
) -> bool:
    placed = list(blocked)
    for (sx, sy), prod in zip(seeds, productions):
        planet = _make_neutral(sx, sy, prod, 0.0)
        mirror = _make_neutral(-sx, -sy, prod, 0.0)
        if (
            not _saand_can_place(planet, placed, g.width, g.height)
            or not _saand_can_place(mirror, placed, g.width, g.height)
            or not _saand_planets_separated(planet, mirror)
        ):
            return False
        placed.append(planet)
        placed.append(mirror)
    return True


def _saand_try_swap(
    g: _SaandGeometry,
    seeds: Sequence[Tuple[float, float]],
    productions: List[float],
    a: int,
    b: int,
    blocked: Sequence[PlanetSpec],
) -> bool:
    productions[a], productions[b] = productions[b], productions[a]
    if _saand_pairs_fit(g, seeds, productions, blocked):
        return True
    productions[a], productions[b] = productions[b], productions[a]
    return False


def _saand_balance(g: _SaandGeometry, px: float, py: float) -> float:
    da = math.hypot(px - g.a[0], py - g.a[1])
    db = math.hypot(px - g.b[0], py - g.b[1])
    return abs(da - db) / (2.0 * g.half)


def _saand_tune_productions(
    category: int,
    g: _SaandGeometry,
    seeds: Sequence[Tuple[float, float]],
    productions: List[float],
    blocked: Sequence[PlanetSpec],
) -> None:
    near_home = _SAAND_NEAR_HOME * g.scale
    n = len(seeds)
    if category == _SAAND_PRODUCTION:
        high_near = 0
        for i in range(n):
            if _saand_nearest_anchor(g.anchors, seeds[i][0], seeds[i][1]) <= near_home and productions[i] >= _SAAND_HIGH_PRODUCTION:
                high_near += 1
        for target in range(n):
            if high_near >= 2:
                break
            if _saand_nearest_anchor(g.anchors, seeds[target][0], seeds[target][1]) > near_home or productions[target] >= _SAAND_HIGH_PRODUCTION:
                continue
            for source in range(n):
                if (
                    productions[source] >= _SAAND_HIGH_PRODUCTION
                    and _saand_nearest_anchor(g.anchors, seeds[source][0], seeds[source][1]) > near_home
                    and _saand_try_swap(g, seeds, productions, target, source, blocked)
                ):
                    high_near += 1
                    break
    elif category == _SAAND_PRESSURE:
        target = -1
        best = _SAAND_CONTESTED_BALANCE
        for i in range(n):
            bal = _saand_balance(g, seeds[i][0], seeds[i][1])
            if bal < best:
                target = i
                best = bal
        if target >= 0 and productions[target] < _SAAND_HIGH_PRODUCTION:
            for source in range(n):
                if productions[source] >= _SAAND_HIGH_PRODUCTION and _saand_try_swap(
                    g, seeds, productions, target, source, blocked
                ):
                    break


def _saand_neighbors(px: float, py: float, planets: Sequence[PlanetSpec], radius: float) -> int:
    count = 0
    for pl in planets:
        d = math.hypot(px - pl.x, py - pl.y)
        if _SAAND_EPSILON < d <= radius:
            count += 1
    return count


def _saand_spatial_data(
    g: _SaandGeometry, px: float, py: float, neutrals: Sequence[PlanetSpec], radius: float
) -> Tuple[float, float, float, float, float]:
    return (
        _saand_home_ratio(g, px, py),
        _saand_ratio(abs(px * g.u[0] + py * g.u[1]), g.max_spine),
        _saand_ratio(abs(px * g.n[0] + py * g.n[1]), g.max_flank),
        _saand_ratio(math.hypot(px, py), g.max_core),
        float(_saand_neighbors(px, py, neutrals, radius)) / 4.0,
    )


def _saand_v160_spatial(
    g: _SaandGeometry, px: float, py: float, neutrals: Sequence[PlanetSpec], radius: float
) -> Tuple[float, float, float, float, float]:
    neighbors = _saand_neighbors(px, py, neutrals, radius)
    for hx, hy in g.homes:
        d = math.hypot(px - hx, py - hy)
        if _SAAND_EPSILON < d <= radius:
            neighbors += 1
    return (
        _saand_ratio(_saand_nearest_anchor(g.anchors, px, py), g.max_core),
        _saand_ratio(abs(px * g.u[0] + py * g.u[1]), g.max_spine),
        0.0,
        0.0,
        float(neighbors) / 4.0,
    )


def _saand_cost_band(production: float, mean_production: float) -> Tuple[int, int]:
    ratio = production / max(mean_production, _SAAND_EPSILON)
    if ratio < 0.60:
        return 0, 8
    if ratio < 0.90:
        return 6, 16
    if ratio < 1.15:
        return 15, 28
    if ratio < 1.40:
        return 26, 44
    return 40, 65


def _saand_roll_base(production: float, mean_production: float, rng: PCG) -> float:
    lo, hi = _saand_cost_band(production, mean_production)
    return float(_saand_rand_int(lo, hi, rng))


def _saand_max_cost(production: float) -> float:
    return min(_SAAND_COST_MAX, math.floor(production * 4.0 / 5.0))


def _saand_v160_cost(
    production: float,
    profile: _SaandProfile,
    spatial: Tuple[float, float, float, float, float],
    base: float,
    jitter: float,
) -> float:
    s_home, s_spine, _, _, s_density = spatial
    scale = _clamp(
        1.0 + profile.radial_weight * (s_home - 0.5) * 2.0 + profile.spine_weight * (0.5 - s_spine) * 2.0,
        0.60,
        1.45,
    )
    adjust = 0.0
    if s_density > 1.20:
        adjust = profile.density_weight
    elif s_density < 0.80:
        adjust = -profile.density_weight
    tunnel = 0.0
    if production <= 40.0 and s_density >= 0.75:
        tunnel = math.floor(profile.tunnel_bonus * 16.0)
    cost = math.floor(base * scale + adjust - tunnel + jitter)
    if 16.0 <= cost <= 18.0:
        cost = 19.0
    elif 32.0 <= cost <= 34.0:
        cost = 35.0
    elif 49.0 <= cost <= 52.0:
        cost = 53.0
    return _clamp(cost, _SAAND_COST_MIN, _saand_max_cost(production))


def _saand_spatial_modifier(
    profile: _SaandProfile, spatial: Tuple[float, float, float, float, float]
) -> Tuple[float, float]:
    s_home, s_spine, s_flank, s_core, s_density = spatial
    if profile.lens == _SAAND_RADIAL:
        scale = 1.0 + profile.weight * (s_home - 0.5) * 2.0
    elif profile.lens == _SAAND_SPINE:
        scale = 1.0 + profile.weight * (0.5 - s_spine) * 2.0
    elif profile.lens == _SAAND_HYBRID:
        scale = (
            1.0
            + profile.radial_weight * (s_home - 0.5) * 2.0
            + profile.spine_weight * (0.5 - s_spine) * 2.0
        )
    elif profile.lens == _SAAND_FLANK:
        scale = 1.0 + profile.weight * (s_flank - 0.5) * 2.0
    else:
        scale = 1.0 + profile.weight * (0.5 - s_core) * 2.0
    adjust = 0.0
    if s_density > 1.20:
        adjust = profile.density_weight
    elif s_density < 0.80:
        adjust = -profile.density_weight
    return _clamp(scale, 0.65, 1.35), adjust


def _saand_standard_cost(
    production: float,
    base: float,
    profile: _SaandProfile,
    spatial: Tuple[float, float, float, float, float],
    jitter: float,
) -> float:
    scale, adjust = _saand_spatial_modifier(profile, spatial)
    return _clamp(math.floor(base * scale + adjust + 0.5) + jitter, _SAAND_COST_MIN, _saand_max_cost(production))


def _saand_spatial_cost(
    design: _SaandDesign,
    production: float,
    mean_production: float,
    spatial: Tuple[float, float, float, float, float],
    rng: PCG,
) -> float:
    base = _saand_roll_base(production, mean_production, rng)
    jitter = float(_saand_rand_int(-2, 2, rng)) if design.generator == _SAAND_V167 else 0.0
    return _saand_standard_cost(production, base, design.profile, spatial, jitter)


def _saand_legacy_cost(
    design: _SaandDesign,
    tier: Tuple[float, float, float, float],
    production: float,
    home: float,
    rng: PCG,
) -> float:
    if design.distance_change:
        lo, hi = tier[2], tier[3]
        if design.generator == _SAAND_FRACTION:
            lo, hi = math.floor(production / 20.0), math.floor(production * 2.0 / 3.0)
        cost = math.floor(hi - home * (hi - lo) + 0.5)
    else:
        cost = float(_saand_rand_int(int(tier[2]), int(tier[3]), rng))
    return _clamp(cost, _SAAND_COST_MIN, _SAAND_COST_MAX)


def _saand_profiled_cost(
    cost: float, profile: _SaandProfile, spatial: Tuple[float, float, float, float, float]
) -> float:
    scale, adjust = _saand_spatial_modifier(profile, spatial)
    return _clamp(math.floor(cost * scale + adjust + 0.5), _SAAND_COST_MIN, _SAAND_COST_MAX)


def _saand_planet_cost(
    g: _SaandGeometry,
    design: _SaandDesign,
    tier: Tuple[float, float, float, float],
    production: float,
    mean_production: float,
    px: float,
    py: float,
    neutrals: Sequence[PlanetSpec],
    density_radius: float,
    rng: PCG,
) -> float:
    if design.generator == _SAAND_V160:
        return _saand_v160_cost(
            production,
            design.profile,
            _saand_v160_spatial(g, px, py, neutrals, density_radius * _SAAND_V160_REACH),
            _saand_roll_base(_clamp(production, 15.0, 100.0), mean_production, rng),
            float(_saand_rand_int(-2, 2, rng)),
        )
    if design.core == _SAAND_CORE_3:
        return _saand_spatial_cost(
            design,
            production,
            mean_production,
            _saand_spatial_data(g, px, py, neutrals, density_radius),
            rng,
        )
    cost = _saand_legacy_cost(design, tier, production, _saand_home_ratio(g, px, py), rng)
    if design.profiled:
        cost = _saand_profiled_cost(
            cost, design.profile, _saand_spatial_data(g, px, py, neutrals, density_radius)
        )
    return cost


def _saand_roll_gambit(rng: PCG) -> Tuple[int, float]:
    if rng.float64() < 0.5:
        return _SAAND_GAMBIT_DISCOUNT, float(_saand_rand_int(70, 85, rng))
    return _SAAND_GAMBIT_PREMIUM, float(_saand_rand_int(10, 18, rng))


def _saand_gambit_cost(standard: float, production: float, gambit: Tuple[int, float]) -> Tuple[float, int]:
    kind, val = gambit
    actual = standard
    if kind == _SAAND_GAMBIT_DISCOUNT:
        actual = math.floor(standard * val / 100.0)
    elif kind == _SAAND_GAMBIT_PREMIUM:
        actual = standard + val
    actual = _clamp(actual, _SAAND_COST_MIN, _saand_max_cost(production))
    if actual == standard:
        return standard, _SAAND_GAMBIT_NONE
    return actual, kind


def _saand_assess_quality(
    category: int,
    g: _SaandGeometry,
    seeds: Sequence[Tuple[float, float]],
    productions: Sequence[float],
    costs: Sequence[float],
    near_home: float,
) -> str:
    flank_offset = _SAAND_FLANK_OFFSET * g.scale
    near_options = contested = contested_high = high_accessible = flank_pos = flank_neg = windfalls = 0
    for (px, py), prod, cost in zip(seeds, productions, costs):
        near = _saand_nearest_anchor(g.anchors, px, py) <= near_home
        if near and prod >= 35.0 and cost <= 50.0:
            near_options += 1
        if near and prod >= _SAAND_HIGH_PRODUCTION:
            high_accessible += 1
        if _saand_balance(g, px, py) <= _SAAND_CONTESTED_BALANCE:
            contested += 1
            if prod >= _SAAND_HIGH_PRODUCTION:
                contested_high += 1
        lateral = px * g.n[0] + py * g.n[1]
        if lateral > flank_offset:
            flank_pos += 1
        elif lateral < -flank_offset:
            flank_neg += 1
        if near and prod >= _SAAND_GAMBIT_PRODUCTION and cost <= math.ceil(prod * 0.16):
            windfalls += 1
    if near_options < 2:
        return "insufficient opening options"
    if contested < 1:
        return "no central contest"
    if windfalls > 1:
        return "too many economic windfalls"
    if category == _SAAND_BALANCED:
        if contested < 2 or flank_pos < 1 or flank_neg < 1:
            return "core lacks balanced positional variety"
    elif category == _SAAND_PRODUCTION:
        if high_accessible < 2:
            return "production has too few reachable investments"
    elif category == _SAAND_PRESSURE:
        if contested < 3 or contested_high < 1:
            return "pressure lacks significant central contest"
    elif category == _SAAND_POSITION:
        if flank_pos < 2 or flank_neg < 2:
            return "position lacks distinct flank options"
    return ""


def _saand_attempt(
    g: _SaandGeometry,
    design: _SaandDesign,
    pairs: int,
    blocked: Sequence[PlanetSpec],
    extras: Sequence[PlanetSpec],
    spacing: float,
    density_radius: float,
    max_ships: float,
    placement: int,
    rng: PCG,
) -> Tuple[Optional[Tuple[List[PlanetSpec], str]], bool]:
    tiers: List[Tuple[float, float, float, float]] = []
    placed = True
    if design.core == _SAAND_CORE_3:
        productions = _saand_roll_productions(pairs, rng)
        seeds = _saand_loose_pairs(g, productions, rng)
        if placement != _SAAND_PLACE_LOOSE:
            seeds, placed = _saand_place_pairs(
                g, design.topology, design.layout, productions, blocked, spacing, placement == _SAAND_PLACE_RADIUS, rng
            )
        if placed:
            _saand_tune_productions(design.category, g, seeds, productions, blocked)
            mean_production = _saand_mean_production(productions, extras)
        else:
            mean_production = 0.0
    else:
        nominal = _saand_roll_legacy_productions(design.generator, pairs, rng)
        mean_production = _saand_mean_production(nominal, extras)
        tiers = [_saand_roll_tier(design.generator, prod, mean_production, rng) for prod in nominal]
        draws = _SAAND_LEGACY_DRAWS
        if placement == _SAAND_PLACE_RADIUS:
            draws = _SAAND_MAX_ATTEMPTS
        elif placement == _SAAND_PLACE_LOOSE:
            draws = 1
        seeds, productions, placed = _saand_place_legacy(
            g, design.distance_change, tiers, nominal, blocked, draws, placement == _SAAND_PLACE_LOOSE, rng
        )
    if not placed:
        return None, False

    neutrals: List[PlanetSpec] = []
    for (px, py), prod in zip(seeds, productions):
        neutrals.append(_make_neutral(px, py, prod, 0.0))
        neutrals.append(_make_neutral(-px, -py, prod, 0.0))
    for ex in extras:
        neutrals.append(
            PlanetSpec(
                id=ex.id,
                x=ex.x,
                y=ex.y,
                production=ex.production,
                ships=ex.ships,
                owner=ex.owner,
                radius=ex.radius,
                team=ex.team,
            )
        )

    gambits = 0
    costs = [0.0] * pairs
    for i, (px, py) in enumerate(seeds):
        prod = productions[i]
        tier = tiers[i] if design.core != _SAAND_CORE_3 else (0.0, 0.0, 0.0, 0.0)
        cost = _saand_planet_cost(
            g, design, tier, prod, mean_production, px, py, neutrals, density_radius, rng
        )
        if (
            design.generator == _SAAND_V167
            and prod >= _SAAND_GAMBIT_PRODUCTION
            and gambits < _SAAND_MAX_GAMBIT_PAIRS
            and rng.float64() < _SAAND_GAMBIT_CHANCE
        ):
            cost, kind = _saand_gambit_cost(cost, prod, _saand_roll_gambit(rng))
            if kind != _SAAND_GAMBIT_NONE:
                gambits += 1
        c = min(cost, max_ships)
        costs[i] = c
        neutrals[2 * i].ships = c
        neutrals[2 * i + 1].ships = c

    for i in range(2 * pairs, len(neutrals)):
        pl = neutrals[i]
        tier = (
            _saand_roll_tier(design.generator, pl.production, mean_production, rng)
            if design.core != _SAAND_CORE_3
            else (0.0, 0.0, 0.0, 0.0)
        )
        cost = _saand_planet_cost(
            g, design, tier, pl.production, mean_production, pl.x, pl.y, neutrals, density_radius, rng
        )
        pl.ships = min(cost, max_ships)

    near_home = _SAAND_NEAR_HOME * g.scale if design.core == _SAAND_CORE_3 else _SAAND_LEGACY_NEAR_HOME * g.width
    failure = _saand_assess_quality(design.category, g, seeds, productions, costs, near_home)
    return (neutrals, failure), True


def _saand_build(
    g: _SaandGeometry,
    design: _SaandDesign,
    pairs: int,
    reserved: Sequence[PlanetSpec],
    extras: Sequence[PlanetSpec],
    spacing: float,
    max_ships: float,
    settles: bool,
    rng: PCG,
) -> List[PlanetSpec]:
    density_radius = (
        max(_SAAND_DENSITY_RADIUS * g.scale, spacing * 1.55)
        if design.core == _SAAND_CORE_3
        else _SAAND_LEGACY_DENSITY * g.width
    )
    blocked = list(reserved) + list(extras)
    fallback: Optional[List[PlanetSpec]] = None
    for _ in range(_SAAND_MAP_ATTEMPTS):
        res, placed = _saand_attempt(
            g, design, pairs, blocked, extras, spacing, density_radius, max_ships, _SAAND_PLACE_LAYOUT, rng
        )
        if not placed:
            spacing *= 0.9
            continue
        assert res is not None
        neutrals, failure = res
        if not failure:
            return neutrals
        fallback = neutrals
    if fallback is not None:
        return fallback
    res2, placed2 = _saand_attempt(
        g, design, pairs, blocked, extras, 0.0, density_radius, max_ships, _SAAND_PLACE_RADIUS, rng
    )
    if placed2 and res2 is not None:
        return res2[0]
    if settles:
        res3, placed3 = _saand_attempt(
            g, design, pairs, blocked, extras, 0.0, density_radius, max_ships, _SAAND_PLACE_LOOSE, rng
        )
        if placed3 and res3 is not None:
            return res3[0]
    raise RuntimeError("saand could not place mirrored neutral pairs without overlap")


def g3_saand_map(
    width: float,
    height: float,
    total_planets: int,
    preset: PresetConfig,
    players: Sequence[PlayerSpec],
    rng: PCG,
    rotation: SaandRotation,
    return_meta: bool = False,
):
    design = _saand_roll_design(rotation, rng)
    homes = _saand_homes(width, height, preset, players, design, rng)
    neutral_count = total_planets - len(homes)
    if neutral_count < 0:
        raise ValueError("saand maps require enough slots for every home")

    reserved: List[PlanetSpec] = []
    home_radius = g3_production_to_radius(preset.home_production)
    for _, (hx, hy) in homes:
        reserved.append(PlanetSpec(x=hx, y=hy, radius=home_radius))
    hill_r = _saand_hill_radius(preset)
    if hill_r > 0.0:
        reserved.append(PlanetSpec(x=0.0, y=0.0, radius=hill_r))

    extras: List[PlanetSpec] = []
    if neutral_count % 2 != 0:
        lo, hi = _saand_production_range(design.generator)
        prod = float(_saand_rand_int(int(lo), int(hi), rng))
        if hill_r > 0.0:
            singleton = _saand_random_neutral(width, height, prod, reserved, rng)
        else:
            singleton = _make_neutral(0.0, 0.0, prod, 0.0)
            if not _saand_can_place(singleton, reserved, width, height):
                raise RuntimeError("saand centered neutral overlaps a home")
        extras.append(singleton)

    pairs = neutral_count // 2
    geometry = _saand_make_geometry(width, height, homes, preset.team_side_homes)
    settles = not preset.skip_settle and not saand_keeps_authored_geometry(preset, len(players))
    max_ships_cfg = (
        preset.neutral_max_ships
        if preset.neutral_max_ships > 0.0
        else g3_default_neutral_max_ships(preset)
    )
    neutrals = _saand_build(
        geometry,
        design,
        pairs,
        reserved,
        extras,
        _saand_min_spacing(design, pairs, neutral_count + len(reserved), width, height),
        min(_SAAND_COST_MAX, max_ships_cfg),
        settles,
        rng,
    )
    _saand_advance_rotation(rotation, design)

    out = list(neutrals)
    for player_i, pos in homes:
        out.append(_make_home_planet(player_i, pos, preset, players))
    if return_meta:
        return out, design.core, design.generator
    return out


# ---------------------------------------------------------------------------
# Unified Map Generator (matches modes.vex Start())
# ---------------------------------------------------------------------------
def g3_generate_map(
    preset: PresetConfig,
    seed: int,
    rotation: Optional[SaandRotation] = None,
    players: Optional[Sequence[PlayerSpec]] = None,
) -> GeneratedMap:
    resolved_margin = 0.5 if preset.margin_radius_factor == 0.0 else preset.margin_radius_factor
    resolved_max_ships = (
        preset.neutral_max_ships
        if preset.neutral_max_ships > 0.0
        else g3_default_neutral_max_ships(preset)
    )
    resolved_planets = preset.planets if preset.planets > 0 else g3_default_planets(preset)
    cfg = PresetConfig(
        players=preset.players,
        teams=preset.teams,
        planets=resolved_planets,
        homes=preset.homes,
        home_production=preset.home_production,
        home_ships=preset.home_ships,
        neutral_max_ships=resolved_max_ships,
        philgen_category=preset.philgen_category,
        mode=preset.mode,
        map_style=preset.map_style,
        skip_settle=preset.skip_settle,
        perimeter_homes=preset.perimeter_homes,
        corner_homes=preset.corner_homes,
        team_side_homes=preset.team_side_homes,
        margin_radius_factor=resolved_margin,
        centered=preset.centered,
    )

    if players is None:
        resolved_players = [
            PlayerSpec(
                id=i + 1,
                team=((i % cfg.teams) + 1) if cfg.teams > 0 else (i + 1),
            )
            for i in range(cfg.players)
        ]
    else:
        resolved_players = list(players)

    rng = PCG(seed)
    # galcon.Reset() draws and discards one random number after seeding
    rng.float64()

    rot = rotation if rotation is not None else SaandRotation()
    home_count = g3_preset_home_count(cfg)
    total_homes = len(resolved_players) * home_count
    total_planets = max(cfg.planets, total_homes)
    centered_bounds = g3_calculate_bounds(total_planets, centered=True)

    saand_core = -1
    saand_gen = -1
    if cfg.map_style == MapStyle.CLASSIC:
        planets = g3_classic_map(centered_bounds.w, centered_bounds.h, total_planets, cfg, resolved_players, rng)
    elif cfg.map_style == MapStyle.SAAND:
        planets, saand_core, saand_gen = g3_saand_map(
            centered_bounds.w, centered_bounds.h, total_planets, cfg, resolved_players, rng, rot, return_meta=True
        )
    else:
        planets = g3_philgen3_map(centered_bounds.w, centered_bounds.h, total_planets, cfg, resolved_players, rng)

    if not cfg.skip_settle and not saand_keeps_authored_geometry(cfg, len(resolved_players)):
        g3_settle(planets, centered_bounds, rng)

    for i, p in enumerate(planets):
        p.id = i + 1

    if not cfg.centered:
        ox = centered_bounds.w / 2.0
        oy = centered_bounds.h / 2.0
        for p in planets:
            p.x += ox
            p.y += oy
        bounds = Bounds(0.0, 0.0, centered_bounds.w, centered_bounds.h)
    else:
        bounds = centered_bounds

    return GeneratedMap(bounds=bounds, planets=planets, saand_core=saand_core, saand_generator=saand_gen)


# ---------------------------------------------------------------------------
# Delaunay Triangulation & Boundary Pruning (modes/delaunay*.vex + empires.vex)
# ---------------------------------------------------------------------------
_MINIMUM_BOUNDARY_ANGLE = 0.39269908169872414  # pi / 8


@dataclass(frozen=True)
class DelaunayPoint:
    id: int
    x: float
    y: float


@dataclass(frozen=True)
class DelaunayTriangle:
    a: int
    b: int
    c: int


def _normalized_mesh_edge(a: int, b: int) -> Tuple[int, int]:
    return (b, a) if a > b else (a, b)


def _add_mesh_edge(edges: List[List[int]], a: int, b: int) -> None:
    ea, eb = _normalized_mesh_edge(a, b)
    for e in edges:
        if e[0] == ea and e[1] == eb:
            e[2] += 1
            return
    edges.append([ea, eb, 1])


def _mesh_edge_count(edges: Sequence[Sequence[int]], a: int, b: int) -> int:
    ea, eb = _normalized_mesh_edge(a, b)
    for e in edges:
        if e[0] == ea and e[1] == eb:
            return e[2]
    return 0


def _circumcircle_contains(
    pts: Sequence[DelaunayPoint], tri: Tuple[int, int, int], p: DelaunayPoint
) -> bool:
    a, b, c = pts[tri[0]], pts[tri[1]], pts[tri[2]]
    d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) < 1e-9:
        return False
    aa = a.x * a.x + a.y * a.y
    bb = b.x * b.x + b.y * b.y
    cc = c.x * c.x + c.y * c.y
    ux = (aa * (b.y - c.y) + bb * (c.y - a.y) + cc * (a.y - b.y)) / d
    uy = (aa * (c.x - b.x) + bb * (a.x - c.x) + cc * (b.x - a.x)) / d
    r2 = (ux - a.x) * (ux - a.x) + (uy - a.y) * (uy - a.y)
    dist2 = (ux - p.x) * (ux - p.x) + (uy - p.y) * (uy - p.y)
    return dist2 <= r2 + max(1.0, r2) * 1e-9


def _insert_point(
    pts: Sequence[DelaunayPoint], triangles: List[Tuple[int, int, int]], point_n: int
) -> List[Tuple[int, int, int]]:
    bad = set()
    boundary: List[List[int]] = []
    pt = pts[point_n]
    for tri_n, tri in enumerate(triangles):
        if not _circumcircle_contains(pts, tri, pt):
            continue
        bad.add(tri_n)
        _add_mesh_edge(boundary, tri[0], tri[1])
        _add_mesh_edge(boundary, tri[1], tri[2])
        _add_mesh_edge(boundary, tri[2], tri[0])
    kept = [tri for tri_n, tri in enumerate(triangles) if tri_n not in bad]
    for ea, eb, count in boundary:
        if count == 1:
            kept.append((ea, eb, point_n))
    return kept


def _vertex_angle(a: DelaunayPoint, b: DelaunayPoint, c: DelaunayPoint) -> float:
    ax, ay = a.x - b.x, a.y - b.y
    cx, cy = c.x - b.x, c.y - b.y
    lengths = math.sqrt(ax * ax + ay * ay) * math.sqrt(cx * cx + cy * cy)
    if lengths < 1e-9:
        return 0.0
    return math.acos(_clamp((ax * cx + ay * cy) / lengths, -1.0, 1.0))


def _tri_min_angle(pts: Sequence[DelaunayPoint], tri: Tuple[int, int, int]) -> float:
    a, b, c = pts[tri[0]], pts[tri[1]], pts[tri[2]]
    return min(_vertex_angle(b, a, c), _vertex_angle(a, b, c), _vertex_angle(a, c, b))


def _prune_boundary(
    pts: Sequence[DelaunayPoint], triangles: List[Tuple[int, int, int]]
) -> List[Tuple[int, int, int]]:
    n_pts = len(pts)
    while True:
        edges: List[List[int]] = []
        for a, b, c in triangles:
            _add_mesh_edge(edges, a, b)
            _add_mesh_edge(edges, b, c)
            _add_mesh_edge(edges, c, a)
        remove = set()
        for tri_n, tri in enumerate(triangles):
            a, b, c = tri
            boundary = (
                _mesh_edge_count(edges, a, b) == 1
                or _mesh_edge_count(edges, b, c) == 1
                or _mesh_edge_count(edges, c, a) == 1
            )
            if boundary and _tri_min_angle(pts, tri) < _MINIMUM_BOUNDARY_ANGLE:
                remove.add(tri_n)
        for point_n in range(n_pts):
            total = 0
            rem_pt = 0
            for tri_n, tri in enumerate(triangles):
                if point_n in tri:
                    total += 1
                    if tri_n in remove:
                        rem_pt += 1
            if total == 0 or rem_pt < total:
                continue
            for tri_n, tri in enumerate(triangles):
                if tri_n in remove and point_n in tri:
                    remove.remove(tri_n)
                    break
        if not remove:
            return triangles
        triangles = [tri for tri_n, tri in enumerate(triangles) if tri_n not in remove]


def g3_delaunay_triangulate(input_points: Sequence[DelaunayPoint]) -> List[DelaunayTriangle]:
    ordered = sorted(input_points, key=lambda p: (p.id, p.x, p.y))
    points: List[DelaunayPoint] = []
    seen_ids = set()
    seen_xy = set()
    for cand in ordered:
        if cand.id == 0:
            continue
        if cand.id in seen_ids or (cand.x, cand.y) in seen_xy:
            continue
        seen_ids.add(cand.id)
        seen_xy.add((cand.x, cand.y))
        points.append(cand)

    count = len(points)
    if count < 3:
        return []

    min_x = min(p.x for p in points)
    max_x = max(p.x for p in points)
    min_y = min(p.y for p in points)
    max_y = max(p.y for p in points)
    span = max(max_x - min_x, max_y - min_y)
    if span < 1.0:
        span = 1.0
    mid_x = (min_x + max_x) / 2.0
    mid_y = (min_y + max_y) / 2.0

    mesh_points = list(points) + [
        DelaunayPoint(0, mid_x - 20.0 * span, mid_y - span),
        DelaunayPoint(0, mid_x, mid_y + 20.0 * span),
        DelaunayPoint(0, mid_x + 20.0 * span, mid_y - span),
    ]
    triangles: List[Tuple[int, int, int]] = [(count, count + 1, count + 2)]
    for point_n in range(count):
        triangles = _insert_point(mesh_points, triangles, point_n)

    finite = [tri for tri in triangles if tri[0] < count and tri[1] < count and tri[2] < count]
    finite = _prune_boundary(points, finite)

    out: List[DelaunayTriangle] = []
    for a, b, c in finite:
        ids = sorted((points[a].id, points[b].id, points[c].id))
        out.append(DelaunayTriangle(ids[0], ids[1], ids[2]))
    out.sort(key=lambda t: (t.a, t.b, t.c))
    return out


def g3_empires_triangle_area(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> float:
    return abs(ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)) / 2.0
