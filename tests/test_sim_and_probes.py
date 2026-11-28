"""Tests for the standalone C++/Python Galcon simulator and G2 physics probe verifier."""

from __future__ import annotations

import json
import re
from pathlib import Path

from galcon_bot_arena.probes.verify_physics import (
    DEFAULT_SCENARIOS,
    compare_scenario,
    extract_probe_json_from_log,
    generate_sim_trace,
)
from galcon_bot_arena.sim import (
    FastGalconCppSim,
    G2_CLASSIC,
    G3_STANDARD,
    GalconSim,
    HAS_FAST_SIM_CPP,
    Planet,
    SendOrder,
    physical_ship_count,
)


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


def test_g2_send_rounding_exact_edge_cases() -> None:
    planets = [
        Planet(1, 1, 10.924, 80.0, 70.0, 0.0, 24.0),
        Planet(2, 1, 10.924, 80.0, 135.0, 0.0, 24.0),
        Planet(3, 1, 1.924, 80.0, 200.0, 0.0, 24.0),
        Planet(4, 1, 0.924, 80.0, 265.0, 0.0, 24.0),
        Planet(5, 1, 100.112, 150.0, 265.0, 0.0, 24.0),
        Planet(6, 0, 500.0, 380.0, 160.0, 0.0, 16.9412),
    ]
    orders = {
        1: [
            SendOrder(1, 6, 100),  # min(10.924, 11) -> 10.924
            SendOrder(2, 6, 50),   # min(10.924, 5)  -> 5.0
            SendOrder(3, 6, 50),   # min(1.924, 1)   -> 1.0
            SendOrder(4, 6, 100),  # < 1.0           -> 0 (no send)
            SendOrder(5, 6, 100),  # min(100.112,100)-> 100.0
        ]
    }
    sim_py = GalconSim(planets, tick_dt=0.05, physics_substeps=1, use_cpp=False)
    sim_py.step(orders)
    by_src = {f.source: f.ships for f in sim_py.fleets.values()}
    assert abs(by_src[1] - 10.924) < 1e-9
    assert abs(by_src[2] - 5.0) < 1e-9
    assert abs(by_src[3] - 1.0) < 1e-9
    assert 4 not in by_src
    assert abs(by_src[5] - 100.0) < 1e-9

    if HAS_FAST_SIM_CPP:
        sim_fast = FastGalconCppSim.from_sim(GalconSim(planets, tick_dt=0.05, physics_substeps=1, use_cpp=False))
        sim_fast.step(orders)
        snap = sim_fast.to_sim(use_cpp=False)
        by_src_cpp = {f.source: f.ships for f in snap.fleets.values()}
        assert set(by_src_cpp.keys()) == set(by_src.keys())
        for k in by_src:
            assert abs(by_src_cpp[k] - by_src[k]) < 1e-9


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
    lua_path = Path(__file__).resolve().parent.parent / "galcon_bot_arena" / "probes" / "mod_physics_probe.lua"
    lua_text = lua_path.read_text(encoding="utf-8")
    lua_names = re.findall(r'name\s*=\s*"([^"]+)"', lua_text)
    py_names = [sc["name"] for sc in DEFAULT_SCENARIOS]
    assert lua_names == py_names


def test_spawn_fleet_units_single_and_multi_unit_deterministic() -> None:
    from galcon_bot_arena.sim import SHIP_RADIUS, spawn_fleet_units

    u1, h1, cx1, cy1, r1 = spawn_fleet_units(7, 1, 0.0, 0.0, 24.0, 100.0, 0.0)
    assert len(u1) == 1 and len(h1) == 1
    assert abs(cx1 - (24.0 + SHIP_RADIUS)) < 1e-9 and abs(cy1) < 1e-9
    assert r1 == 0.0
    assert abs(h1[0][0] - 1.0) < 1e-9 and abs(h1[0][1]) < 1e-9

    u_a, h_a, cxa, cya, ra = spawn_fleet_units(7, 12, 0.0, 0.0, 24.0, 100.0, 0.0)
    u_b, h_b, cxb, cyb, rb = spawn_fleet_units(7, 12, 0.0, 0.0, 24.0, 100.0, 0.0)
    assert len(u_a) == 12 and len(h_a) == 12
    assert u_a == u_b and h_a == h_b
    assert (cxa, cya, ra) == (cxb, cyb, rb)
    assert ra > 0.0
