"""Game rules and physics profiles for Galcon 2 (verified via probe mod) and Galcon 3."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Tuple, Union


@dataclass(frozen=True)
class RulesProfile:
    """Configurable physics and map-generation constants for a Galcon version."""

    name: str
    production_divisor: float
    fleet_speed: float
    tick_dt: float
    physics_substeps: int
    ship_radius: float
    planet_radius_fn: Callable[[float], float]
    map_width: float
    map_height: float
    neutral_ships_min: int
    neutral_ships_max: int
    neutral_prod_min: int
    neutral_prod_max: int
    rules_mode: int = 0  # 0 = G2, 1 = G3
    use_tangent_slide: bool = False
    use_g3_fleet_spawn: bool = False
    exact_float_sends: bool = False
    use_item_table_cap: bool = True
    fleet_radius_base: float = 0.0
    stuck_jitter_seconds: float = 1.20
    ship_sep_dist: float = 12.5
    tick_rate_correction: bool = False
    single_owner_end_seconds: float = 3.0


def g2_planet_radius(production: float) -> float:
    """Galcon 2 planet radius from production (15..100 -> 12.0..24.0, clamped below 15)."""
    return max(12.0, (float(production) * 12.0 / 5.0 + 168.0) / 17.0)


_G3_LEAST_SIZED_PRODUCTION = 15.0
_G3_RADIUS_AT_LEAST_PRODUCTION = 10.0
_G3_RADIUS_AT_FULL_PRODUCTION = 25.0
_G3_RADIUS_EXPONENT = math.log(
    _G3_RADIUS_AT_LEAST_PRODUCTION / _G3_RADIUS_AT_FULL_PRODUCTION
) / math.log(_G3_LEAST_SIZED_PRODUCTION / 100.0)


def g3_planet_radius(production: float) -> float:
    """Galcon 3 planet radius from production: ``25 * (max(15, production) / 100)^0.483``."""
    return _G3_RADIUS_AT_FULL_PRODUCTION * (
        max(_G3_LEAST_SIZED_PRODUCTION, float(production)) / 100.0
    ) ** _G3_RADIUS_EXPONENT


def g3_calculate_bounds(num_planets: int) -> Tuple[float, float]:
    """Galcon 3 official 16:9 bounds scaled by ``sqrt(num_planets / 23)`` (320px tall at 23p)."""
    base_h = 320.0
    base_w = base_h * 16.0 / 9.0
    scale = math.sqrt(max(0.0, float(num_planets)) / 23.0)
    return base_w * scale, base_h * scale


G2_CLASSIC = RulesProfile(
    name="g2_classic",
    production_divisor=50.0,
    fleet_speed=40.0,
    tick_dt=0.25,
    physics_substeps=5,
    ship_radius=6.0,
    planet_radius_fn=g2_planet_radius,
    map_width=480.0,
    map_height=320.0,
    neutral_ships_min=0,
    neutral_ships_max=45,
    neutral_prod_min=15,
    neutral_prod_max=100,
    rules_mode=0,
    use_tangent_slide=False,
    use_g3_fleet_spawn=False,
    exact_float_sends=False,
    use_item_table_cap=True,
    fleet_radius_base=0.0,
    stuck_jitter_seconds=1.20,
    ship_sep_dist=12.5,
    tick_rate_correction=False,
    single_owner_end_seconds=3.0,
)

G3_STANDARD = RulesProfile(
    name="g3_standard",
    production_divisor=50.0,
    fleet_speed=40.0,
    tick_dt=0.25,
    physics_substeps=5,
    ship_radius=6.0,
    planet_radius_fn=g3_planet_radius,
    map_width=581.1,
    map_height=326.9,
    neutral_ships_min=0,
    neutral_ships_max=35,
    neutral_prod_min=20,
    neutral_prod_max=90,
    rules_mode=1,
    use_tangent_slide=True,
    use_g3_fleet_spawn=True,
    exact_float_sends=True,
    use_item_table_cap=False,
    fleet_radius_base=6.0,
    stuck_jitter_seconds=0.80,
    ship_sep_dist=12.0,
    tick_rate_correction=False,
    single_owner_end_seconds=3.0,
)


def get_rules_profile(profile: Union[str, RulesProfile]) -> RulesProfile:
    """Resolve a profile name (``'g2'``, ``'g2_classic'``, ``'g3'``, ``'g3_standard'``) or ``RulesProfile``."""
    if isinstance(profile, RulesProfile):
        return profile
    key = str(profile).strip().lower()
    if key in ("g2", "g2_classic"):
        return G2_CLASSIC
    if key in ("g3", "g3_standard"):
        return G3_STANDARD
    raise ValueError(f"Unknown rules profile: {profile!r}")
