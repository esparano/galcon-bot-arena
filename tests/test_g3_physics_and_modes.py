"""Comprehensive tests for G2/G3 physics switching, teams/shields/regions, and all 7 official G3 modes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import pytest

from galcon_bot_arena.arena.sim_arena import BotSpec, play_sim_match
from galcon_bot_arena.ladders import (
    ladder_filename_for_config,
    normalize_sim_config,
    sim_config_from_minizero_cfg,
)
from galcon_bot_arena.probes.verify_physics import replay_scenario_in_sim
from galcon_bot_arena.sim import (
    FLAG_NO_ENEMY_TARGET,
    FLAG_SHIELD,
    FastGalconCppSim,
    G2_CLASSIC,
    G3_STANDARD,
    GalconSim,
    HAS_FAST_SIM_CPP,
    MODE_DIVIDE,
    MODE_ELIM,
    MODE_EMPIRES,
    MODE_FFA,
    MODE_KING,
    MODE_TEAMS,
    MODE_ZAP,
    Planet,
    RedirOrder,
    SendOrder,
    create_g3_match,
    g3_calculate_bounds,
    g3_planet_radius,
    generate_g3_map_cpp,
    generate_g3_mode_map,
    get_rules_profile,
    physical_ship_count_g3,
)


def _greedy_closest_bot(sim: GalconSim, player: int):
    mine = [p for p in sim.planets.values() if p.owner == player and p.ships >= 10.0]
    if not mine:
        return []
    src = max(mine, key=lambda p: p.ships)
    targets = [
        p
        for p in sim.planets.values()
        if p.id != src.id
        and sim.team_of(p.owner) != sim.team_of(player)
        and sim.can_send(player, src.id, p.id)
    ]
    if not targets:
        return []
    dst = min(targets, key=lambda p: (p.x - src.x) ** 2 + (p.y - src.y) ** 2)
    return [SendOrder(src.id, dst.id, 50)]


def test_rules_profile_formulas_and_bounds() -> None:
    exp_r = math.log(10.0 / 25.0) / math.log(15.0 / 100.0)
    assert abs(g3_planet_radius(0.0) - 10.0) < 1e-12
    assert abs(g3_planet_radius(15.0) - 10.0) < 1e-12
    assert abs(g3_planet_radius(100.0) - 25.0) < 1e-12
    assert abs(g3_planet_radius(50.0) - 25.0 * (0.5**exp_r)) < 1e-12
    assert G3_STANDARD.tick_rate_correction is False

    w23, h23 = g3_calculate_bounds(23)
    assert abs(h23 - 320.0) < 1e-9
    assert abs(w23 - 320.0 * 16.0 / 9.0) < 1e-9

    assert get_rules_profile("g2") is G2_CLASSIC
    assert get_rules_profile("g2_classic") is G2_CLASSIC
    assert get_rules_profile("g3") is G3_STANDARD
    assert get_rules_profile("g3_standard") is G3_STANDARD
    assert G2_CLASSIC.rules_mode == 0
    assert G3_STANDARD.rules_mode == 1


def test_g3_exact_float_sends_and_no_item_cap() -> None:
    # G3 physical ship count has no 4096 item-table cap.
    assert physical_ship_count_g3(10000.0) == int(math.floor(math.sqrt(17.0 * 10000.0)))

    for use_cpp in (False, True) if HAS_FAST_SIM_CPP else (False,):
        planets = [
            Planet(1, 1, 10.9, 100.0, 160.0, 100.0, g3_planet_radius(100.0)),
            Planet(2, 1, 1.9, 100.0, 260.0, 100.0, g3_planet_radius(100.0)),
            Planet(3, 2, 100.0, 400.0, 160.0, 100.0, g3_planet_radius(100.0)),
        ]
        sim = GalconSim(planets, rules_profile="g3_standard", use_cpp=use_cpp, physics_substeps=5)
        # 55% of 10.9 = 5.995 (not rounded to 6), 50% of 1.9 = 0.95 (< 1.0 -> refused)
        sim.apply_orders(
            {
                1: [
                    SendOrder(1, 3, 55.0),
                    SendOrder(2, 3, 50.0),
                ]
            }
        )
        assert abs(sim.planets[1].ships - (10.9 - 5.995)) < 1e-12
        assert abs(sim.planets[2].ships - 1.9) < 1e-12
        assert len(sim.fleets) == 1
        fl = next(iter(sim.fleets.values()))
        assert abs(fl.ships - 5.995) < 1e-12
        assert fl.num_units == 5
        assert fl.radius >= 6.0


def test_g3_tangent_slide_and_symmetric_turning() -> None:
    # Single ship offset 10 above centerline vs offset 10 below centerline should be mirror-symmetric.
    for use_cpp in (False, True) if HAS_FAST_SIM_CPP else (False,):
        def _run_offset(dy: float) -> float:
            planets = [
                Planet(1, 1, 1.0, 80.0, 160.0, 100.0, 24.0),
                Planet(2, 0, 10.0, 240.0, 160.0 + dy, 100.0, 24.0),
                Planet(3, 2, 20.0, 400.0, 160.0, 100.0, 24.0),
            ]
            sim = GalconSim(planets, rules_profile="g3_standard", tick_dt=0.05, physics_substeps=1, use_cpp=use_cpp)
            sim.apply_orders({1: [SendOrder(1, 3, 100)]})
            # Aim unit horizontally right from edge to verify symmetric obstacle slide.
            fl = next(iter(sim.fleets.values()))
            fl.units = [[110.0, 160.0 + (1.0 if dy < 0 else -1.0)]]
            fl.unit_headings = [[1.0, 0.0]]
            fl._u_px = [110.0]
            fl._u_py = [fl.units[0][1]]
            fl._u_age = [0]
            fl._u_uid = [0]
            fl._u_tr = [math.pi * 40.0 / 32.0]
            fl._u_tc = [0.0]
            fl._u_slide_planet = [-1]
            fl._u_collide_planet = [-1]
            for _ in range(200):
                sim.step({})
                if sim.planets[3].owner == 1:
                    break
            return float(sim.tick)

        t_pos = _run_offset(10.0)
        t_neg = _run_offset(-10.0)
        assert abs(t_pos - t_neg) <= 1.0


def test_locked_termination_preferences() -> None:
    # 1. Sole owner + no enemy fleets -> 0s immediate termination.
    planets = [
        Planet(1, 1, 50.0, 100.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 10.0, 300.0, 160.0, 50.0, 17.5),
    ]
    sim = GalconSim(planets, rules_profile="g3_standard", use_cpp=False)
    sim.step({})
    assert sim.done is True
    assert sim.winner() == 1

    # 2. Sole owner + enemy fleet in flight -> 3.0s for 2-player, 30.0s for >2 players.
    s2 = GalconSim(
        [
            Planet(1, 1, 100.0, 100.0, 160.0, 100.0, 24.0),
            Planet(2, 2, 10.0, 400.0, 160.0, 100.0, 24.0),
        ],
        rules_profile="g3_standard",
        single_owner_end_seconds=3.0,
        tick_dt=0.25,
        use_cpp=False,
    )
    s2.apply_orders({2: [SendOrder(2, 1, 50)]})
    s2.planets[2].owner = 0
    for _ in range(11):
        s2.step({})
        assert not s2.done
    s2.step({})
    assert s2.done and s2.winner() == 1

    s3 = create_g3_match("ffa", seed=7, players=3, use_cpp=False)
    assert s3.single_owner_end_seconds == 30.0


def test_teams_flags_regions_and_shield_combat() -> None:
    for use_cpp in (False, True) if HAS_FAST_SIM_CPP else (False,):
        planets = [
            Planet(1, 1, 40.0, 100.0, 160.0, 100.0, 24.0, flags=0, region=1.0),
            Planet(2, 2, 40.0, 180.0, 160.0, 100.0, 24.0, flags=FLAG_SHIELD, region=1.0),
            Planet(3, 3, 40.0, 260.0, 160.0, 100.0, 24.0, flags=FLAG_SHIELD | FLAG_NO_ENEMY_TARGET, region=1.0),
            Planet(4, 3, 40.0, 340.0, 160.0, 100.0, 24.0, flags=0, region=2.0),
        ]
        sim = GalconSim(
            planets,
            rules_profile="g3_standard",
            player_teams={1: 1, 2: 1, 3: 2},
            tick_dt=0.25,
            physics_substeps=5,
            use_cpp=use_cpp,
        )
        # Region mismatch blocked; FLAG_NO_ENEMY_TARGET blocked for enemy P1
        assert sim.can_send(1, 1, 2) is True
        assert sim.can_send(1, 1, 3) is False
        assert sim.can_send(1, 1, 4) is False

        # Send P1 (team 1) -> P2 (team 1, shielded): should reinforce, NOT damage
        before_p2 = sim.planets[2].ships
        sim.apply_orders({1: [SendOrder(1, 2, 50)]})
        for _ in range(15):
            sim.step({})
        assert sim.planets[2].owner == 2
        assert sim.planets[2].ships > before_p2 + 15.0

        # Redirect P1 fleet to enemy shielded P3: blocked by FLAG_NO_ENEMY_TARGET
        sim.planets[1].ships = 20.0
        sim.apply_orders({1: [SendOrder(1, 2, 50)]})
        fid = max(sim.fleets)
        assert sim.can_redirect(1, fid, 3) is False


@pytest.mark.parametrize("rules_profile", ["g2_classic", "g3_standard"])
@pytest.mark.parametrize("substeps", [1, 3])
def test_python_vs_cpp_exact_parity_all_23_trace_scenarios(rules_profile: str, substeps: int) -> None:
    if not HAS_FAST_SIM_CPP:
        pytest.skip("C++ sim_core not available on this platform")
    trace_path = Path(__file__).resolve().parents[1] / "galcon_bot_arena" / "probes" / "traces" / "g3_phil_reference.json"
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    worst_diff = 0.0
    for sc in data["scenarios"]:
        py_s, _ = replay_scenario_in_sim(sc, use_cpp=False, rules_profile=rules_profile, substeps=substeps)
        cp_s, _ = replay_scenario_in_sim(sc, use_cpp=True, rules_profile=rules_profile, substeps=substeps)
        assert len(py_s) == len(cp_s)
        for ps, cs in zip(py_s, cp_s):
            for pp, cp in zip(ps["planets"], cs["planets"]):
                assert pp["owner"] == cp["owner"]
                worst_diff = max(worst_diff, abs(pp["ships"] - cp["ships"]))
            assert len(ps["fleets"]) == len(cs["fleets"])
            for pf, cf in zip(ps["fleets"], cs["fleets"]):
                assert pf["owner"] == cf["owner"] and pf["target"] == cf["target"]
                for k in ("ships", "x", "y", "r"):
                    worst_diff = max(worst_diff, abs(pf[k] - cf[k]))
    assert worst_diff < 1e-12


@pytest.mark.parametrize("mode_name", ["elim", "ffa", "zap", "king", "teams", "empires", "divide"])
def test_all_7_official_modes_python_and_cpp_parity(mode_name: str) -> None:
    n_players = 4 if mode_name in ("ffa", "teams") else 2
    s_py = create_g3_match(mode_name, seed=99, players=n_players, use_cpp=False)
    s_cp = create_g3_match(mode_name, seed=99, players=n_players, use_cpp=True)
    f_cp = FastGalconCppSim.from_sim(create_g3_match(mode_name, seed=99, players=n_players, use_cpp=False)) if HAS_FAST_SIM_CPP else None

    for tick in range(80):
        orders: Dict[int, List[SendOrder]] = {}
        if tick in (1, 15, 30, 50, 70):
            for pid in range(1, n_players + 1):
                orders[pid] = _greedy_closest_bot(s_py, pid)
        s_py.step(orders)
        s_cp.step(orders)
        if f_cp is not None:
            f_cp.step(orders)
            f_snap = f_cp.to_sim(use_cpp=False)
            assert s_py.done == s_cp.done == f_snap.done
            assert s_py.winner() == s_cp.winner() == f_snap.winner()
            for pid in sorted(s_py.planets):
                pp, cp, fp = s_py.planets[pid], s_cp.planets[pid], f_snap.planets[pid]
                assert pp.owner == cp.owner == fp.owner
                assert pp.flags == cp.flags == fp.flags
                assert pp.region == cp.region == fp.region
                assert abs(pp.ships - cp.ships) < 1e-12
                assert abs(pp.ships - fp.ships) < 1e-12
            mv_py = s_py.get_mode_view()
            mv_cp = f_cp.get_mode_view()
            assert mv_py.hill_owner == mv_cp.hill_owner
            assert mv_py.divide_enabled == bool(mv_cp.divide_enabled)


def test_divide_shatter_and_empires_unlock_and_zap_king_mechanics() -> None:
    # Divide: initially split regions block cross-lane sends; after 30s clock shatter unlocks region=0.
    div = create_g3_match("divide", seed=12, players=2, use_cpp=False)
    p1_home = next(p for p in div.planets.values() if p.owner == 1)
    p2_home = next(p for p in div.planets.values() if p.owner == 2)
    assert p1_home.region != p2_home.region
    assert not div.can_send(1, p1_home.id, p2_home.id)
    for _ in range(120):  # 30.0s at 0.25s/tick
        div.step({})
    assert div.planets[p1_home.id].region == 0.0
    assert div.planets[p2_home.id].region == 0.0
    assert div.can_send(1, p1_home.id, p2_home.id)

    # Empires: shielded homes + triangles + 0.25s delay + 15s unlock when neither player expands.
    emp = create_g3_match("empires", seed=5, players=2, use_cpp=False)
    mv = emp.get_mode_view()
    assert mv.n_triangles > 0
    e1 = next(p for p in emp.planets.values() if p.owner == 1)
    assert (e1.flags & FLAG_SHIELD) != 0
    assert (e1.flags & FLAG_NO_ENEMY_TARGET) != 0
    for _ in range(62):  # 15.5s > 15.0s unlock delay
        emp.step({})
    assert not emp.done
    assert (emp.planets[e1.id].flags & FLAG_SHIELD) == 0

    # Zap: holding hill transfers weighted enemy/neutral planet and nukes fleets when <=1 enemy planet remains.
    zap = create_g3_match("zap", seed=4, players=2, use_cpp=False)
    hill_pid = zap.mode_state.zap_hill_id
    zap.planets[hill_pid].owner = 1
    zap.planets[hill_pid].ships = 50.0
    p1_before = sum(1 for p in zap.planets.values() if p.owner == 1)
    for _ in range(45):
        zap.step({})
    assert sum(1 for p in zap.planets.values() if p.owner == 1) > p1_before

    # When only 1 non-P1 planet remains, next zap sets zap_nuked_fleets and clears enemy fleets.
    zap2 = create_g3_match("zap", seed=4, players=2, use_cpp=False)
    hz2 = zap2.mode_state.zap_hill_id
    zap2.planets[hz2].owner = 1
    zap2.planets[hz2].ships = 50.0
    p2_z = next(p for p in zap2.planets.values() if p.owner == 2)
    for pl in zap2.planets.values():
        if pl.id not in (hz2, p2_z.id) and pl.owner != 1:
            pl.owner = 1
            pl.ships = 20.0
    far_p1 = max((p for p in zap2.planets.values() if p.owner == 1), key=lambda q: (q.x - p2_z.x) ** 2 + (q.y - p2_z.y) ** 2)
    zap2.apply_orders({2: [SendOrder(p2_z.id, far_p1.id, 50)]})
    assert len(zap2.fleets) == 1
    nuked_seen = False
    for _ in range(50):
        zap2.step({})
        if zap2.get_mode_view().zap_nuked_fleets:
            nuked_seen = True
            break
    assert nuked_seen
    assert len(zap2.fleets) == 0

    # King: holding hill for >= 15s nukes non-winning players/fleets and wins!
    king = create_g3_match("king", seed=4, players=2, use_cpp=False)
    khill_pid = king.mode_state.king_hill_id
    king.planets[khill_pid].owner = 1
    king.planets[khill_pid].ships = 20.0
    for _ in range(65):
        king.step({})
        if king.done:
            break
    assert king.done and king.winner() == 1


def test_cpp_mapgen_and_arena_and_ladders_compat() -> None:
    # Existing G2 ladder filename MUST stay 100% identical!
    g2_cfg = normalize_sim_config({"width": 200, "height": 200, "num_planets": 6, "max_ticks": 100, "neutral_ships_max": 10, "allow_redirect": False})
    assert ladder_filename_for_config(g2_cfg) == "g2_200x200_6p_sym_ns0-10_np15-100_t100_noredir.json"

    g3_cfg = normalize_sim_config({"rules_profile": "g3", "game_mode": "empires", "width": 581.1, "height": 326.9, "num_planets": 24})
    assert g3_cfg["rules_profile"] == "g3_standard"
    assert g3_cfg["game_mode"] == "empires"
    assert "empires" in ladder_filename_for_config(g3_cfg)

    mz_cfg = sim_config_from_minizero_cfg({"env_galcon_num_planets": "6"})
    assert mz_cfg["rules_profile"] == "g2_classic"
    assert mz_cfg["game_mode"] == "classic"

    if HAS_FAST_SIM_CPP:
        py_planets, py_bounds, py_hill, py_teams = generate_g3_map_cpp("zap", seed=42, num_players=2, num_planets=24)
        gmap_py = generate_g3_mode_map(MODE_ZAP, seed=42, num_players=2, num_planets=24)
        assert len(py_planets) == len(gmap_py.planets)
        assert py_hill == gmap_py.hill_idx
        for cp, pp in zip(py_planets, gmap_py.planets):
            assert abs(cp.x - pp.x) < 1e-12 and abs(cp.y - pp.y) < 1e-12

    res = play_sim_match(
        BotSpec("b1", lambda: _greedy_closest_bot),
        BotSpec("b2", lambda: _greedy_closest_bot),
        seeds=[1],
        num_planets=12,
        max_ticks=40,
        rules_profile="g3_standard",
        game_mode="elim",
    )
    assert res.wins_a + res.draws + res.losses_a == 2
