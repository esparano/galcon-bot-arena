"""Tests for the standalone C++/Python Galcon simulator and G2 physics probe verifier."""

from __future__ import annotations

import json
import re
from pathlib import Path

from probes.verify_physics import (
    DEFAULT_SCENARIOS,
    compare_scenario,
    extract_probe_json_from_log,
    generate_sim_trace,
)
from sim import FastGalconCppSim, G2_CLASSIC, G3_STANDARD, GalconSim, HAS_FAST_SIM_CPP, Planet, SendOrder
from sim.sim import physical_ship_count


def test_physical_ship_count_is_one_to_one_up_to_17() -> None:
    for n in range(1, 18):
        assert physical_ship_count(float(n), 200.0, 20) == n
    assert physical_ship_count(18.0, 200.0, 20) == 17  # int(sqrt(17*18)) = 17
    assert physical_ship_count(20.0, 200.0, 20) == 18  # int(sqrt(17*20)) = 18
    assert physical_ship_count(100.0, 200.0, 20) == 41  # int(sqrt(17*100)) = 41


def test_fast_cpp_sim_apply_send_matches_python_bit_for_bit() -> None:
    if not HAS_FAST_SIM_CPP:
        return
    planets = [
        Planet(1, 1, 13.7, 80.0, 160.0, 50.0, 16.9412),
        Planet(2, 2, 100.4, 360.0, 160.0, 100.0, 24.0),
        Planet(3, 0, 500.0, 220.0, 160.0, 100.0, 24.0),
    ]
    sim_py = GalconSim(planets, tick_dt=0.25, physics_substeps=5, use_cpp=False)
    sim_fast = FastGalconCppSim.from_sim(sim_py)
    orders = {1: [SendOrder(1, 3, 25)], 2: [SendOrder(2, 3, 100)]}
    for _ in range(12):
        sim_py.step(orders)
        sim_fast.step(orders)
        orders = {1: [], 2: []}
    snap = sim_fast.to_sim(use_cpp=False)
    for pid in sim_py.planets:
        assert abs(sim_py.planets[pid].ships - snap.planets[pid].ships) < 1e-9
        assert sim_py.planets[pid].owner == snap.planets[pid].owner
    assert len(sim_py.fleets) == len(snap.fleets)
    for fid, fp in sim_py.fleets.items():
        fc = snap.fleets[fid]
        assert abs(fp.ships - fc.ships) < 1e-9
        assert abs(fp.x - fc.x) < 1e-9 and abs(fp.y - fc.y) < 1e-9


def test_cpp_simulator_available_on_linux() -> None:
    import sys

    if sys.platform.startswith("linux"):
        assert HAS_FAST_SIM_CPP, "Expected sim/sim_core.cpp to auto-compile with g++ on Linux/WSL"


def test_rules_profiles_radii() -> None:
    assert abs(G2_CLASSIC.planet_radius_fn(15.0) - 12.0) < 1e-9
    assert abs(G2_CLASSIC.planet_radius_fn(100.0) - 24.0) < 1e-9
    assert abs(G3_STANDARD.planet_radius_fn(100.0) - 24.0) < 1e-9
    assert abs(G3_STANDARD.planet_radius_fn(50.0) - 16.0) < 1e-9


def test_cpp_and_python_parity_across_all_probe_scenarios() -> None:
    cpp_trace = generate_sim_trace(use_cpp=True)
    assert len(cpp_trace["scenarios"]) == len(DEFAULT_SCENARIOS)

    for sc in cpp_trace["scenarios"]:
        # Ensure every scenario actually ran physics and launched fleets (didn't short-circuit on done=True).
        assert any(len(s["fleets"]) > 0 for s in sc["samples"]), f"{sc['name']}: no fleets observed in trace"
        # Replaying C++ trace with pure-Python physics must match bit-for-bit (within 1e-3 rounding).
        report_py = compare_scenario(sc, use_cpp=False)
        assert report_py.max_radius_err < 1e-4, f"{sc['name']}: radius err {report_py.max_radius_err}"
        assert report_py.max_ship_err < 1e-3, f"{sc['name']}: C++ vs Py ship err {report_py.max_ship_err}"
        assert report_py.owner_mismatches == 0, f"{sc['name']}: owner mismatches {report_py.owner_mismatches}"
        assert report_py.fleet_pairs_matched > 0, f"{sc['name']}: expected matched fleets during flight"
        assert report_py.fleet_centroid_max is not None and report_py.fleet_centroid_max < 1e-3, (
            f"{sc['name']}: C++ vs Py fleet centroid max {report_py.fleet_centroid_max}"
        )


def test_log_chunk_extraction_roundtrip(tmp_path: Path) -> None:
    payload = generate_sim_trace(scenarios=DEFAULT_SCENARIOS[:2], use_cpp=True)
    encoded = json.dumps(payload, separators=(",", ":"))
    chunk_size = 750
    chunks = [encoded[i : i + chunk_size] for i in range(0, len(encoded), chunk_size)]

    log_lines = [
        "[cuz_driver] startup noise",
        f"[lua] G2_PROBE_BEGIN:{len(chunks)}",
        *[f"[lua] G2_PROBE_CHUNK:{i}:{c}" for i, c in enumerate(chunks, start=1)],
        f"[lua] G2_PROBE_END:{len(encoded)}",
        "[cuz_driver] shutdown",
    ]
    log_file = tmp_path / "cuzcode.log"
    log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    extracted = extract_probe_json_from_log(log_file)
    assert extracted == payload


def test_lua_probe_scenario_names_match_python() -> None:
    lua_path = Path(__file__).resolve().parent.parent / "probes" / "mod_physics_probe.lua"
    lua_text = lua_path.read_text(encoding="utf-8")
    lua_names = re.findall(r'name\s*=\s*"([^"]+)"', lua_text)
    py_names = [sc["name"] for sc in DEFAULT_SCENARIOS]
    assert lua_names == py_names
