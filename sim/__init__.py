"""Galcon continuous-physics simulator (Python + auto-compiled C++17 core)."""

from sim.fast_sim_cpp import FastGalconCppSim, HAS_FAST_SIM_CPP
from sim.rules import G2_CLASSIC, G3_STANDARD, RulesProfile
from sim.sim import (
    DEFAULT_FLEET_SPEED,
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    DEFAULT_MAX_TICKS,
    DEFAULT_PHYSICS_SUBSTEPS,
    DEFAULT_TICK_DT,
    PRODUCTION_DIVISOR,
    SHIP_RADIUS,
    Fleet,
    GalconSim,
    Order,
    Planet,
    RedirOrder,
    SendOrder,
    evaluate_galcon_state,
    generate_galcon_map,
    planet_radius_from_production,
)

__all__ = [
    "DEFAULT_FLEET_SPEED",
    "DEFAULT_MAP_HEIGHT",
    "DEFAULT_MAP_WIDTH",
    "DEFAULT_MAX_TICKS",
    "DEFAULT_PHYSICS_SUBSTEPS",
    "DEFAULT_TICK_DT",
    "PRODUCTION_DIVISOR",
    "SHIP_RADIUS",
    "Fleet",
    "FastGalconCppSim",
    "G2_CLASSIC",
    "G3_STANDARD",
    "GalconSim",
    "HAS_FAST_SIM_CPP",
    "Order",
    "Planet",
    "RedirOrder",
    "RulesProfile",
    "SendOrder",
    "evaluate_galcon_state",
    "generate_galcon_map",
    "planet_radius_from_production",
]
