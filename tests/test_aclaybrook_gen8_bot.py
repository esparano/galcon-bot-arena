"""Unit tests for AClaybrook Gen 8.5 Lean bot integration (gen8_pure, gen8_search)."""

from __future__ import annotations

import pytest

from galcon_bot_arena.arena import SimArena
from galcon_bot_arena.bots import (
    AClaybrookGen8Bot,
    GEN8_MAX_PLANETS,
    get_bot_version,
    list_bots,
    make_bot,
    make_bot_spec,
)
from galcon_bot_arena.bots.aclaybrook import resolve_aclaybrook_root
from galcon_bot_arena.sim import GalconSim, Planet, generate_galcon_map


def _has_aclaybrook_gen8() -> bool:
    try:
        root = resolve_aclaybrook_root()
        if not (root / "checkpoints" / "galcon_gen8_pure.pt").is_file():
            return False
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def test_gen8_registered_in_bot_registry():
    bots = list_bots()
    assert "gen8_pure" in bots
    assert "gen8_search" in bots
    assert "gen8.5_lean_v3_pure" in get_bot_version("gen8_pure")
    assert "099e192" in get_bot_version("gen8_pure")
    assert "gen8.5_lean_v3_search_v3_clean" in get_bot_version("gen8_search")
    assert "099e192" in get_bot_version("gen8_search")
    assert get_bot_version("aclaybrook_gen8") == get_bot_version("gen8_pure")
    assert get_bot_version("aclaybrook_gen8_5_lean_v3_pure") == get_bot_version("gen8_pure")
    assert get_bot_version("aclaybrook_gen8_search") == get_bot_version("gen8_search")
    assert get_bot_version("aclaybrook_gen8_5_lean_v3_search_v3_clean") == get_bot_version("gen8_search")


@pytest.mark.skipif(not _has_aclaybrook_gen8(), reason="AClaybrook/galcon checkpoint or PyTorch unavailable")
def test_gen8_pure_and_search_act_and_planet_cap():
    b_pure = make_bot("gen8_pure")
    b_search = make_bot("gen8_search")
    assert isinstance(b_pure, AClaybrookGen8Bot)
    assert isinstance(b_search, AClaybrookGen8Bot)

    planets = generate_galcon_map(seed=101, num_planets=16, width=480.0, height=320.0, symmetric=True)
    sim = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [],
        width=480.0,
        height=320.0,
        max_ticks=240,
        allow_redirect=True,
    )
    o1 = b_pure.act(sim, 1)
    o2 = b_search.act(sim, 2)
    assert isinstance(o1, list)
    assert isinstance(o2, list)
    sim.step({1: o1, 2: o2})
    assert sim.tick == 1

    # >32 planets should raise clearly instead of silently truncating
    planets_big = generate_galcon_map(seed=102, num_planets=GEN8_MAX_PLANETS + 4, width=840.0, height=560.0, symmetric=True)
    sim_big = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets_big],
        [],
        width=840.0,
        height=560.0,
        max_ticks=240,
        allow_redirect=True,
    )
    with pytest.raises(ValueError, match="at most 32 planets"):
        b_pure.act(sim_big, 1)


@pytest.mark.skipif(not _has_aclaybrook_gen8(), reason="AClaybrook/galcon checkpoint or PyTorch unavailable")
def test_gen8_beats_random_in_sim_arena():
    arena = SimArena(num_planets=16, width=480.0, height=320.0, max_ticks=120, allow_redirect=True, max_workers=1)
    res = arena.run_round_robin(
        [make_bot_spec("random"), make_bot_spec("gen8_pure")],
        seeds=[200, 201],
    )
    assert res.estimates["gen8_pure"].elo > 100.0
