"""Game rules and physics profiles for Galcon 2 (verified via probe mod) and Galcon 3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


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


def g2_planet_radius(production: float) -> float:
    """Galcon 2 planet radius from production (15..100 -> 12.0..24.0, clamped below 15)."""
    return max(12.0, (float(production) * 12.0 / 5.0 + 168.0) / 17.0)


def g3_planet_radius(production: float) -> float:
    """Galcon 3 planet radius from production."""
    return (float(production) + 50.0) * 16.0 / 100.0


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
)

# TODO(galcon3): Verify full Galcon 3 engine parity against the real Galcon 3 executable /
# Playtest mod source & physics probes. Currently only `g3_planet_radius` (`ProductionToRadius`),
# `physical_ship_count` (`galcon/fleet.go`), and neutral ship range (0..50) are reflected here;
# turn rate, ship-to-ship separation forces/distances, opposing-owner separation, stuck-unit
# jitter, spawn settle gap, send rounding edges, and G3 map generation still assume G2 physics.
G3_STANDARD = RulesProfile(
    name="g3_standard",
    production_divisor=50.0,
    fleet_speed=40.0,
    tick_dt=0.25,
    physics_substeps=5,
    ship_radius=6.0,
    planet_radius_fn=g3_planet_radius,
    map_width=480.0,
    map_height=320.0,
    neutral_ships_min=0,
    neutral_ships_max=50,
    neutral_prod_min=15,
    neutral_prod_max=100,
)
