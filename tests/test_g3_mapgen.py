"""Tests for Phil's official Galcon 3 (G3) map generators & Delaunay port."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from galcon_bot_arena.sim.g3_maps import (
    PCG,
    DelaunayPoint,
    MapStyle,
    PlayerSpec,
    PresetConfig,
    SaandRotation,
    g3_calculate_bounds,
    g3_delaunay_triangulate,
    g3_empires_triangle_area,
    g3_generate_map,
    g3_preset,
    g3_production_to_radius,
    _philgen3_fair_group_score,
    _philgen3_fair_groups,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HPP_PATH = REPO_ROOT / "galcon_bot_arena" / "sim" / "g3_mapgen.hpp"


def _format_vex_map(planets) -> str:
    ordered = sorted(planets, key=lambda p: (p.x, p.y))
    parts = []
    for p in ordered:
        star = "*" if p.owner != 0 else ""
        parts.append(f"{int(p.x)} {int(p.y)} {int(p.production)} {int(p.ships)}{star}  ")
    return "".join(parts)


def _assert_no_overlaps(planets, min_gap: float = 8.0, eps: float = 1e-6) -> None:
    for i in range(len(planets)):
        a = planets[i]
        for j in range(i + 1, len(planets)):
            b = planets[j]
            d = math.hypot(a.x - b.x, a.y - b.y)
            assert d + eps >= a.radius + b.radius + min_gap, (
                f"overlap between planets {i} and {j}: d={d:.4f} < {a.radius + b.radius + min_gap:.4f}"
            )


def _assert_in_bounds(planets, bounds, margin_pad: float = 0.0, eps: float = 1e-6) -> None:
    x1, y1 = bounds.x, bounds.y
    x2, y2 = bounds.x + bounds.w, bounds.y + bounds.h
    for p in planets:
        m = p.radius + margin_pad
        assert p.x >= x1 + m - eps and p.x <= x2 - m + eps
        assert p.y >= y1 + m - eps and p.y <= y2 - m + eps


def test_the_map_is_vexs():
    want = (
        "-136 -35 100 100*  -113 75 64 17  -109 15 30 11  -70 -52 38 23  -58 95 20 19  "
        "-30 -15 75 13  27 -26 67 7  47 -72 24 10  67 64 79 13  122 -67 43 14  126 -20 28 10  128 43 100 100*  "
    )
    cfg = PresetConfig(
        players=2,
        planets=12,
        homes=1,
        neutral_max_ships=35.0,
        philgen_category="elim",
        mode="elim",
        map_style=MapStyle.ASYMMETRIC,
        centered=True,
    )
    res = g3_generate_map(cfg, seed=2)
    assert len(res.planets) == 12
    assert _format_vex_map(res.planets) == want


def test_production_to_radius_and_bounds():
    assert math.isclose(g3_production_to_radius(0.0), 10.0, rel_tol=1e-12)
    assert math.isclose(g3_production_to_radius(15.0), 10.0, rel_tol=1e-12)
    assert math.isclose(g3_production_to_radius(100.0), 25.0, rel_tol=1e-12)

    b_centered = g3_calculate_bounds(23, centered=True)
    assert math.isclose(b_centered.w, 320.0 * 16.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(b_centered.h, 320.0, rel_tol=1e-12)
    assert math.isclose(b_centered.x, -b_centered.w / 2.0, rel_tol=1e-12)
    assert math.isclose(b_centered.y, -b_centered.h / 2.0, rel_tol=1e-12)

    b_shifted = g3_calculate_bounds(23, centered=False)
    assert b_shifted.x == 0.0 and b_shifted.y == 0.0
    assert math.isclose(b_shifted.w, b_centered.w, rel_tol=1e-12)
    assert math.isclose(b_shifted.h, b_centered.h, rel_tol=1e-12)


def test_symmetric_maps_mirror():
    for centered in (True, False):
        for total_planets in (24, 25):
            cfg = PresetConfig(
                players=2,
                planets=total_planets,
                map_style=MapStyle.SYMMETRIC,
                centered=centered,
            )
            res = g3_generate_map(cfg, seed=3)
            assert len(res.planets) == total_planets
            cx = 0.0 if centered else res.bounds.w / 2.0
            cy = 0.0 if centered else res.bounds.h / 2.0
            for p in res.planets:
                mx = 2.0 * cx - p.x
                my = 2.0 * cy - p.y
                assert any(
                    abs(q.x - mx) < 1e-9
                    and abs(q.y - my) < 1e-9
                    and q.production == p.production
                    and q.ships == p.ships
                    for q in res.planets
                )


def test_fair_asymmetric_reduces_imbalance():
    teams_players = [
        PlayerSpec(id=1, team=1),
        PlayerSpec(id=2, team=1),
        PlayerSpec(id=3, team=2),
        PlayerSpec(id=4, team=2),
    ]
    fair_imbalances = []
    asym_imbalances = []
    for seed in range(1, 13):
        fair_cfg = g3_preset("teams")
        asym_cfg = g3_preset("teams")
        asym_cfg.map_style = MapStyle.ASYMMETRIC
        fair_map = g3_generate_map(fair_cfg, seed=seed, players=teams_players)
        asym_map = g3_generate_map(asym_cfg, seed=seed, players=teams_players)
        groups = _philgen3_fair_groups(fair_cfg, teams_players)
        _, f_imb = _philgen3_fair_group_score(fair_map.planets, groups)
        _, a_imb = _philgen3_fair_group_score(asym_map.planets, groups)
        fair_imbalances.append(f_imb)
        asym_imbalances.append(a_imb)
        _assert_no_overlaps(fair_map.planets)
        _assert_in_bounds(fair_map.planets, fair_map.bounds)

    assert sum(fair_imbalances) / len(fair_imbalances) < sum(asym_imbalances) / len(asym_imbalances)
    assert max(fair_imbalances) < 0.25


def test_all_seven_preset_categories():
    expected = {
        "elim": (2, 24, 65.0),  # SAAND max cost is 65 (preset neutral cap 35 for elim, but homes=2)
        "ffa": (4, 35, 50.0),
        "zap": (4, 35, 50.0),
        "king": (4, 35, 50.0),
        "teams": (4, 24, 35.0),
        "empires": (4, 24, 25.0),
        "divide": (2, 24, 35.0),
    }
    for name, (players, count, max_neutral_ships) in expected.items():
        cfg = g3_preset(name, players=players)
        cfg.centered = False
        res = g3_generate_map(cfg, seed=17)
        assert len(res.planets) == count, name
        assert res.bounds.x == 0.0 and res.bounds.y == 0.0
        homes = [p for p in res.planets if p.owner != 0]
        neutrals = [p for p in res.planets if p.owner == 0]
        assert len(homes) == players, name
        for h in homes:
            assert h.production == 100.0 and h.ships == 100.0
        for n in neutrals:
            assert n.ships <= max_neutral_ships + 1e-9, (name, n.ships)
        _assert_no_overlaps(res.planets)
        _assert_in_bounds(res.planets, res.bounds)


def test_saand_v173_50_seeds_and_rotation():
    rot = SaandRotation()
    cores_seen = set()
    cfg = g3_preset("elim", players=2)

    for seed in range(1, 51):
        res = g3_generate_map(cfg, seed=seed, rotation=rot)
        assert len(res.planets) == 24
        cores_seen.add(res.saand_core)
        homes = [p for p in res.planets if p.owner != 0]
        neutrals = [p for p in res.planets if p.owner == 0]
        assert len(homes) == 2
        assert len(neutrals) == 22
        assert abs(homes[0].x + homes[1].x) <= 1e-6 and abs(homes[0].y + homes[1].y) <= 1e-6
        for i in range(0, len(neutrals), 2):
            a, b = neutrals[i], neutrals[i + 1]
            assert abs(a.x + b.x) <= 1e-6 and abs(a.y + b.y) <= 1e-6
            assert a.production == b.production and a.ships == b.ships
            assert 0.0 <= a.ships <= 65.0
        _assert_no_overlaps(res.planets, min_gap=9.0)
        _assert_in_bounds(res.planets, res.bounds, margin_pad=9.0)

        # Standalone determinism check (fresh rotation)
        a1 = g3_generate_map(cfg, seed=seed)
        a2 = g3_generate_map(cfg, seed=seed)
        assert a1.planets == a2.planets

    assert cores_seen == {0, 1, 2, 3, 4}

    # Test 4-player SAAND (triggers settle) and odd 25-planet SAAND
    cfg_4p = g3_preset("elim", players=4)
    cfg_4p.planets = 25
    res_4p = g3_generate_map(cfg_4p, seed=11)
    assert len(res_4p.planets) == 25
    _assert_no_overlaps(res_4p.planets)
    _assert_in_bounds(res_4p.planets, res_4p.bounds)


def test_classic_generator():
    cfg = PresetConfig(
        players=4,
        planets=28,
        homes=1,
        neutral_max_ships=45.0,
        map_style=MapStyle.CLASSIC,
        perimeter_homes=True,
    )
    r1 = g3_generate_map(cfg, seed=77)
    r2 = g3_generate_map(cfg, seed=77)
    assert r1 == r2
    assert len(r1.planets) == 28
    homes = [p for p in r1.planets if p.owner != 0]
    neutrals = [p for p in r1.planets if p.owner == 0]
    assert len(homes) == 4
    assert all(15.0 <= n.production <= 100.0 and 0.0 <= n.ships <= 45.0 for n in neutrals)
    _assert_no_overlaps(r1.planets)
    _assert_in_bounds(r1.planets, r1.bounds)


def test_delaunay_triangulation_and_pruning():
    assert g3_delaunay_triangulate([]) == []
    assert g3_delaunay_triangulate([DelaunayPoint(1, 0, 0), DelaunayPoint(2, 10, 0)]) == []
    # Collinear points have no triangles
    assert (
        g3_delaunay_triangulate(
            [DelaunayPoint(1, 0, 0), DelaunayPoint(2, 10, 0), DelaunayPoint(3, 20, 0)]
        )
        == []
    )
    # Unit square -> 2 triangles
    sq = [
        DelaunayPoint(1, 0.0, 0.0),
        DelaunayPoint(2, 100.0, 0.0),
        DelaunayPoint(3, 100.0, 100.0),
        DelaunayPoint(4, 0.0, 100.0),
    ]
    tris = g3_delaunay_triangulate(sq)
    assert len(tris) == 2
    for t in tris:
        assert t.a < t.b < t.c
        pa = next(p for p in sq if p.id == t.a)
        pb = next(p for p in sq if p.id == t.b)
        pc = next(p for p in sq if p.id == t.c)
        assert math.isclose(g3_empires_triangle_area(pa.x, pa.y, pb.x, pb.y, pc.x, pc.y), 5000.0)

    # Skinny boundary triangle (< pi/8) gets pruned when non-orphaning
    pts = [
        DelaunayPoint(1, 0.0, 0.0),
        DelaunayPoint(2, 100.0, 0.0),
        DelaunayPoint(3, 50.0, 50.0),
        DelaunayPoint(4, 50.0, -2.0),  # creates skinny boundary sliver with (1, 2)
        DelaunayPoint(5, 0.0, 100.0),
        DelaunayPoint(6, 100.0, 100.0),
    ]
    pruned = g3_delaunay_triangulate(pts)
    assert len(pruned) >= 2
    assert all(t.a < t.b < t.c for t in pruned)
    # Every valid vertex participates in at least one triangle (no orphans)
    present = {v for t in pruned for v in (t.a, t.b, t.c)}
    assert present == {1, 2, 3, 4, 5, 6}

    # Triangulate a full 24-planet empires map
    emp_map = g3_generate_map(g3_preset("empires"), seed=19)
    emp_pts = [DelaunayPoint(p.id, p.x, p.y) for p in emp_map.planets]
    emp_tris = g3_delaunay_triangulate(emp_pts)
    assert len(emp_tris) > 10
    assert emp_tris == sorted(emp_tris, key=lambda t: (t.a, t.b, t.c))


def test_cpp_and_python_exact_parity():
    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not available in this environment")

    driver_src = r'''
#include <iomanip>
#include <iostream>
#include <vector>
#include "g3_mapgen.hpp"

using namespace g3_mapgen;

static void print_map(const GeneratedMap& m) {
    std::cout << std::setprecision(17)
              << "BOUNDS " << m.bounds.x << " " << m.bounds.y << " " << m.bounds.w << " " << m.bounds.h
              << " CORE " << m.saand_core << " GEN " << m.saand_generator << "\n";
    for (const auto& p : m.planets) {
        std::cout << "P " << p.id << " " << p.owner << " " << p.team << " "
                  << p.x << " " << p.y << " " << p.production << " " << p.ships << " " << p.radius << "\n";
    }
}

int main() {
    // 1. TestTheMapIsVEXs
    {
        PresetConfig cfg;
        cfg.players = 2; cfg.planets = 12; cfg.homes = 1;
        cfg.neutral_max_ships = 35.0; cfg.philgen_category = "elim"; cfg.mode = "elim";
        cfg.map_style = MapStyle::Asymmetric; cfg.centered = true;
        std::cout << "CASE vex\n";
        print_map(g3_generate_map(cfg, 2));
    }
    // 2. Presets across styles
    for (const char* name : {"ffa", "zap", "king", "teams", "empires", "divide"}) {
        PresetConfig cfg = g3_preset(name);
        cfg.centered = (std::string(name) != "teams");
        std::cout << "CASE preset_" << name << "\n";
        print_map(g3_generate_map(cfg, 17));
    }
    // 3. Classic
    {
        PresetConfig cfg;
        cfg.players = 4; cfg.planets = 28; cfg.homes = 1; cfg.neutral_max_ships = 45.0;
        cfg.map_style = MapStyle::Classic; cfg.perimeter_homes = true;
        std::cout << "CASE classic\n";
        print_map(g3_generate_map(cfg, 77));
    }
    // 4. SAAND 20-seed rotation
    {
        SaandRotation rot;
        PresetConfig cfg = g3_preset("elim", 2);
        for (uint64_t s = 1; s <= 20; ++s) {
            std::cout << "CASE saand_" << s << "\n";
            print_map(g3_generate_map(cfg, s, &rot));
        }
    }
    // 5. Delaunay on empires seed 19
    {
        PresetConfig cfg = g3_preset("empires");
        GeneratedMap m = g3_generate_map(cfg, 19);
        std::vector<DelaunayPoint> pts;
        for (const auto& p : m.planets) pts.push_back({p.id, p.x, p.y});
        auto tris = g3_delaunay_triangulate(pts);
        std::cout << "CASE delaunay " << tris.size() << "\n";
        for (const auto& t : tris) {
            std::cout << "T " << t.a << " " << t.b << " " << t.c << "\n";
        }
    }
    return 0;
}
'''

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cpp_file = tmp / "parity_test.cpp"
        bin_file = tmp / "parity_test"
        cpp_file.write_text(driver_src, encoding="utf-8")
        subprocess.run(
            [gpp, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(HPP_PATH.parent), str(cpp_file), "-o", str(bin_file)],
            check=True,
        )
        proc = subprocess.run([str(bin_file)], check=True, capture_output=True, text=True)

    # Parse C++ output and compare against Python
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    idx = 0

    def read_case(expected_name: str):
        nonlocal idx
        assert lines[idx] == f"CASE {expected_name}"
        idx += 1
        b_parts = lines[idx].split()
        assert b_parts[0] == "BOUNDS"
        bx, by, bw, bh = float(b_parts[1]), float(b_parts[2]), float(b_parts[3]), float(b_parts[4])
        core = int(b_parts[6])
        gen = int(b_parts[8])
        idx += 1
        planets = []
        while idx < len(lines) and lines[idx].startswith("P "):
            ps = lines[idx].split()
            planets.append((
                int(ps[1]), int(ps[2]), int(ps[3]),
                float(ps[4]), float(ps[5]), float(ps[6]), float(ps[7]), float(ps[8]),
            ))
            idx += 1
        return (bx, by, bw, bh, core, gen, planets)

    def assert_matches_py(name: str, py_res):
        bx, by, bw, bh, core, gen, cpp_planets = read_case(name)
        assert math.isclose(bx, py_res.bounds.x, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(by, py_res.bounds.y, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(bw, py_res.bounds.w, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(bh, py_res.bounds.h, rel_tol=1e-12, abs_tol=1e-12)
        assert core == py_res.saand_core
        assert gen == py_res.saand_generator
        assert len(cpp_planets) == len(py_res.planets)
        for cp, pp in zip(cpp_planets, py_res.planets):
            assert cp[0] == pp.id and cp[1] == pp.owner and cp[2] == pp.team
            assert math.isclose(cp[3], pp.x, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(cp[4], pp.y, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(cp[5], pp.production, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(cp[6], pp.ships, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(cp[7], pp.radius, rel_tol=1e-12, abs_tol=1e-12)

    cfg_vex = PresetConfig(
        players=2, planets=12, homes=1, neutral_max_ships=35.0,
        philgen_category="elim", mode="elim", map_style=MapStyle.ASYMMETRIC, centered=True,
    )
    assert_matches_py("vex", g3_generate_map(cfg_vex, seed=2))

    for name in ("ffa", "zap", "king", "teams", "empires", "divide"):
        cfg = g3_preset(name)
        cfg.centered = name != "teams"
        assert_matches_py(f"preset_{name}", g3_generate_map(cfg, seed=17))

    cfg_classic = PresetConfig(
        players=4, planets=28, homes=1, neutral_max_ships=45.0,
        map_style=MapStyle.CLASSIC, perimeter_homes=True,
    )
    assert_matches_py("classic", g3_generate_map(cfg_classic, seed=77))

    py_rot = SaandRotation()
    cfg_elim = g3_preset("elim", players=2)
    for s in range(1, 21):
        assert_matches_py(f"saand_{s}", g3_generate_map(cfg_elim, seed=s, rotation=py_rot))

    # Delaunay parity
    assert lines[idx].startswith("CASE delaunay ")
    n_tris = int(lines[idx].split()[2])
    idx += 1
    cpp_tris = []
    for _ in range(n_tris):
        ts = lines[idx].split()
        assert ts[0] == "T"
        cpp_tris.append((int(ts[1]), int(ts[2]), int(ts[3])))
        idx += 1
    emp_map = g3_generate_map(g3_preset("empires"), seed=19)
    py_tris = [
        (t.a, t.b, t.c)
        for t in g3_delaunay_triangulate([DelaunayPoint(p.id, p.x, p.y) for p in emp_map.planets])
    ]
    assert cpp_tris == py_tris
