"""Tests for the standalone C++/Python Galcon simulator and G2 physics probe verifier."""

from __future__ import annotations

import json
import math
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
    Fleet,
    G2_CLASSIC,
    G3_STANDARD,
    GalconSim,
    HAS_FAST_SIM_CPP,
    Planet,
    RedirOrder,
    SINGLE_OWNER_END_SECONDS,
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
    exp_r = math.log(10.0 / 25.0) / math.log(15.0 / 100.0)
    assert abs(G2_CLASSIC.planet_radius_fn(15.0) - 12.0) < 1e-9
    assert abs(G2_CLASSIC.planet_radius_fn(100.0) - 24.0) < 1e-9
    assert abs(G3_STANDARD.planet_radius_fn(15.0) - 10.0) < 1e-9
    assert abs(G3_STANDARD.planet_radius_fn(100.0) - 25.0) < 1e-9
    assert abs(G3_STANDARD.planet_radius_fn(50.0) - 25.0 * (0.5**exp_r)) < 1e-9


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


def test_single_owner_3s_rule_2p_kiting_and_cpp_parity() -> None:
    """Sole planet owner wins after 3.0s (12 ticks) even if kiter has more ships in space."""
    assert abs(SINGLE_OWNER_END_SECONDS - 3.0) < 1e-9
    planets = [
        Planet(1, 1, 5.0, 60.0, 160.0, 50.0, 16.0),
        Planet(2, 0, 500.0, 420.0, 160.0, 50.0, 16.0),
    ]
    # P2 has 0 planets but 80 ships flying toward planet 2 (far away, > 3s flight, plus kiting redirects).
    fleets = [Fleet(1000, 2, 80.0, 240.0, 160.0, 1, 2, 0.0, 1, [[240.0, 160.0]], [[1.0, 0.0]])]

    sim_py = GalconSim(planets, fleets, tick_dt=0.25, max_ticks=200, physics_substeps=5, use_cpp=False)
    sim_cpp_phys = GalconSim(planets, fleets, tick_dt=0.25, max_ticks=200, physics_substeps=5, use_cpp=True)
    sim_fast = FastGalconCppSim.from_sim(sim_py) if HAS_FAST_SIM_CPP else None

    for t in range(1, 12):
        target = 1 if (t % 2 == 1) else 2
        orders = {2: [RedirOrder(1000, target)]}
        sim_py.step(orders)
        sim_cpp_phys.step(orders)
        if sim_fast is not None:
            sim_fast.step(orders)
        assert not sim_py.done, f"Should not end early at tick {t}"
        assert not sim_cpp_phys.done
        assert abs(sim_py.single_owner_seconds - t * 0.25) < 1e-9
        if sim_fast is not None:
            assert not sim_fast.done
            assert abs(sim_fast.single_owner_seconds - t * 0.25) < 1e-9

    # Clone & round-trip at t=11 (2.75s) must preserve single_owner_seconds and end in 1 more tick.
    cloned = sim_py.clone()
    assert abs(cloned.single_owner_seconds - 2.75) < 1e-9
    cloned.step({2: [RedirOrder(1000, 2)]})
    assert cloned.done and cloned.winner() == 1

    if sim_fast is not None:
        roundtrip = sim_fast.to_sim(use_cpp=False)
        assert abs(roundtrip.single_owner_seconds - 2.75) < 1e-9
        re_fast = FastGalconCppSim.from_sim(roundtrip)
        assert abs(re_fast.single_owner_seconds - 2.75) < 1e-9
        re_fast.step({2: [RedirOrder(1000, 2)]})
        assert re_fast.done and re_fast.winner() == 1

    # 12th tick (3.0s) triggers termination; P1 wins by production (50 > 0) despite fewer ships.
    sim_py.step({2: [RedirOrder(1000, 2)]})
    sim_cpp_phys.step({2: [RedirOrder(1000, 2)]})
    if sim_fast is not None:
        sim_fast.step({2: [RedirOrder(1000, 2)]})
    assert sim_py.done and sim_py.winner() == 1
    assert sim_cpp_phys.done and sim_cpp_phys.winner() == 1
    if sim_fast is not None:
        assert sim_fast.done and sim_fast.winner() == 1


def test_single_owner_3s_rule_recapture_resets_timer() -> None:
    """Capturing a planet before 3.0s resets single_owner_seconds back to 0."""
    planets = [
        Planet(1, 1, 50.0, 60.0, 160.0, 50.0, 16.0),
        Planet(2, 0, 1.0, 140.0, 160.0, 50.0, 16.0),
    ]
    # P2 fleet starts ~2.0s away from weak neutral planet 2 (dist=80u, land_r=22u -> ~58u -> ~6 ticks).
    fleets = [Fleet(1000, 2, 10.0, 220.0, 160.0, 1, 2, 0.0, 1, [[220.0, 160.0]], [[-1.0, 0.0]])]
    sim_py = GalconSim(planets, fleets, tick_dt=0.25, max_ticks=200, physics_substeps=5, use_cpp=False)
    sim_fast = FastGalconCppSim.from_sim(sim_py) if HAS_FAST_SIM_CPP else None

    for _ in range(15):
        sim_py.step({})
        if sim_fast is not None:
            sim_fast.step({})

    assert not sim_py.done
    assert sim_py.planets[2].owner == 2
    assert sim_py.single_owner_seconds == 0.0
    if sim_fast is not None:
        assert not sim_fast.done
        assert sim_fast.single_owner_seconds == 0.0


def test_single_owner_3s_rule_3player_ffa() -> None:
    """In 3+ player games, 2 planet owners + 1 kiter continues; 1 planet owner + 2 kiters ends at 3.0s."""
    # Case A: P1 & P2 own planets, P3 kites with 0 planets -> must NOT end after 3.0s.
    planets_2owners = [
        Planet(1, 1, 20.0, 60.0, 160.0, 50.0, 16.0),
        Planet(2, 2, 20.0, 420.0, 160.0, 50.0, 16.0),
    ]
    fleets_p3 = [Fleet(1000, 3, 5.0, 240.0, 160.0, 1, 2, 0.0, 1, [[240.0, 160.0]], [[1.0, 0.0]])]
    sim_a = GalconSim(planets_2owners, fleets_p3, tick_dt=0.25, max_ticks=200, physics_substeps=5, use_cpp=False)
    sim_a_fast = FastGalconCppSim.from_sim(sim_a) if HAS_FAST_SIM_CPP else None
    for t in range(16):
        orders = {3: [RedirOrder(1000, 1 if (t % 2 == 0) else 2)]}
        sim_a.step(orders)
        if sim_a_fast is not None:
            sim_a_fast.step(orders)
    assert not sim_a.done and sim_a.single_owner_seconds == 0.0
    if sim_a_fast is not None:
        assert not sim_a_fast.done and sim_a_fast.single_owner_seconds == 0.0

    # Case B: Only P1 owns planets, both P2 and P3 kite with 0 planets -> ends at 3.0s, P1 wins.
    planets_1owner = [
        Planet(1, 1, 10.0, 60.0, 160.0, 50.0, 16.0),
        Planet(2, 0, 500.0, 420.0, 160.0, 50.0, 16.0),
    ]
    fleets_p2_p3 = [
        Fleet(1000, 2, 40.0, 240.0, 120.0, 1, 2, 0.0, 1, [[240.0, 120.0]], [[1.0, 0.0]]),
        Fleet(1001, 3, 60.0, 240.0, 200.0, 1, 2, 0.0, 1, [[240.0, 200.0]], [[1.0, 0.0]]),
    ]
    sim_b = GalconSim(planets_1owner, fleets_p2_p3, tick_dt=0.25, max_ticks=200, physics_substeps=5, use_cpp=False)
    sim_b_fast = FastGalconCppSim.from_sim(sim_b) if HAS_FAST_SIM_CPP else None
    for t in range(12):
        tgt = 1 if (t % 2 == 0) else 2
        orders = {2: [RedirOrder(1000, tgt)], 3: [RedirOrder(1001, tgt)]}
        sim_b.step(orders)
        if sim_b_fast is not None:
            sim_b_fast.step(orders)
    assert sim_b.done and sim_b.winner() == 1
    if sim_b_fast is not None:
        assert sim_b_fast.done and sim_b_fast.winner() == 1


def test_timeout_official_galcon_prod_rule_and_cpp_parity() -> None:
    """At max_ticks, official Galcon rules award the win to highest total production,
    tie-breaking by total ships (planets + in-flight fleets, rounded to 0.01), else draw (0).
    """

    def _run_case(planets: list[Planet], fleets: list[Fleet], expected_winner: int) -> None:
        sim_py = GalconSim(planets, fleets, tick_dt=0.25, max_ticks=1, physics_substeps=5, use_cpp=False)
        sim_cpp_phys = GalconSim(planets, fleets, tick_dt=0.25, max_ticks=1, physics_substeps=5, use_cpp=True)
        sim_fast = FastGalconCppSim.from_sim(sim_py) if HAS_FAST_SIM_CPP else None
        sim_py.step({})
        sim_cpp_phys.step({})
        if sim_fast is not None:
            sim_fast.step({})
        assert sim_py.done and sim_py.winner() == expected_winner
        assert sim_cpp_phys.done and sim_cpp_phys.winner() == expected_winner
        if sim_fast is not None:
            assert sim_fast.done and sim_fast.winner() == expected_winner

    # Case 1: Higher production (60 vs 40) beats a huge ship lead (10 vs 200).
    # (Would have flipped to P2 under the legacy ships + 12*(prod/50) rule.)
    _run_case(
        [
            Planet(1, 1, 10.0, 60.0, 160.0, 60.0, 18.0),
            Planet(2, 2, 200.0, 420.0, 160.0, 40.0, 15.0),
        ],
        [],
        expected_winner=1,
    )

    # Case 2: Equal production (50 vs 50) tie-breaks by total ships including in-flight fleets.
    _run_case(
        [
            Planet(1, 1, 25.0, 60.0, 160.0, 50.0, 16.0),
            Planet(2, 2, 10.0, 420.0, 160.0, 50.0, 16.0),
            Planet(3, 0, 500.0, 240.0, 60.0, 50.0, 16.0),
        ],
        [
            Fleet(1000, 2, 40.0, 240.0, 280.0, 2, 3, 0.0, 1, [[240.0, 280.0]], [[0.0, -1.0]]),
        ],
        expected_winner=2,
    )

    # Case 3: Exact tie in production and ships (after 0.01 rounding) returns draw (0).
    _run_case(
        [
            Planet(1, 1, 20.001, 60.0, 160.0, 50.0, 16.0),
            Planet(2, 2, 20.002, 420.0, 160.0, 50.0, 16.0),
        ],
        [],
        expected_winner=0,
    )

    # Case 4: 3-player FFA: tie at top production & ships -> draw (0); higher ships among tied top prod -> wins.
    _run_case(
        [
            Planet(1, 1, 10.0, 60.0, 160.0, 80.0, 20.0),
            Planet(2, 2, 150.0, 240.0, 160.0, 60.0, 18.0),
            Planet(3, 3, 10.0, 420.0, 160.0, 80.0, 20.0),
        ],
        [],
        expected_winner=0,
    )
    _run_case(
        [
            Planet(1, 1, 10.0, 60.0, 160.0, 80.0, 20.0),
            Planet(2, 2, 150.0, 240.0, 160.0, 60.0, 18.0),
            Planet(3, 3, 20.0, 420.0, 160.0, 80.0, 20.0),
        ],
        [],
        expected_winner=3,
    )
