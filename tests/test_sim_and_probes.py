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
from sim import G2_CLASSIC, G3_STANDARD, HAS_FAST_SIM_CPP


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
