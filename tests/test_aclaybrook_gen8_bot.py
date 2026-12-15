"""Unit tests for static AClaybrook Gen 8.5 & Gen 8.6 bot integration."""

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
from galcon_bot_arena.bots.aclaybrook import (
    GEN8_5_WEIGHTS_PATH,
    GEN8_6_SOUP4_WEIGHTS_PATH,
    GEN8_6_WEIGHTS_PATH,
    GEN8_7D_SOUP3_WEIGHTS_PATH,
)
from galcon_bot_arena.sim import GalconSim, Planet, generate_galcon_map


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def test_gen8_5_and_gen8_6_static_checkpoints_and_registry():
    # Static frozen checkpoints must exist inside galcon-bot-arena (never dynamic external repo paths)
    assert GEN8_5_WEIGHTS_PATH.is_file() and "gen8_5" in GEN8_5_WEIGHTS_PATH.name
    assert GEN8_6_WEIGHTS_PATH.is_file() and "gen8_6" in GEN8_6_WEIGHTS_PATH.name
    assert GEN8_6_SOUP4_WEIGHTS_PATH.is_file() and "gen8_6_soup4" in GEN8_6_SOUP4_WEIGHTS_PATH.name
    assert GEN8_7D_SOUP3_WEIGHTS_PATH.is_file() and "gen8_7d_soup3" in GEN8_7D_SOUP3_WEIGHTS_PATH.name

    bots = list_bots()
    for name in (
        "gen8_5_pure",
        "gen8_5_search",
        "gen8_6_pure",
        "gen8_6_search",
        "gen8_6_mcts",
        "gen8_6_soup4_pure",
        "gen8_6_soup4_search",
        "gen8_6_soup4_mcts",
        "gen8_7d_soup3_pure",
        "gen8_7d_soup3_search",
        "gen8_7d_soup3_mcts",
        "gen8_7d_soup3_beam",
    ):
        assert name in bots
    # Bare unversioned names must not be canonical registry entries
    assert "gen8_pure" not in bots
    assert "gen8_search" not in bots

    assert "gen8.5" in get_bot_version("gen8_5_pure") and "099e192" in get_bot_version("gen8_5_pure")
    assert "gen8.5" in get_bot_version("gen8_5_search") and "099e192" in get_bot_version("gen8_5_search")
    assert "gen8.6" in get_bot_version("gen8_6_pure") and "a93bb71" in get_bot_version("gen8_6_pure")
    assert "gen8.6" in get_bot_version("gen8_6_search") and "a93bb71" in get_bot_version("gen8_6_search")
    assert "gen8.6" in get_bot_version("gen8_6_mcts") and "b08bff6" in get_bot_version("gen8_6_mcts")
    assert "gen8.6_soup4" in get_bot_version("gen8_6_soup4_pure") and "92bbc26" in get_bot_version("gen8_6_soup4_pure")
    assert "gen8.7d_soup3" in get_bot_version("gen8_7d_soup3_pure") and "7ceeeb0" in get_bot_version("gen8_7d_soup3_pure")
    assert "gen8.7d_soup3" in get_bot_version("gen8_7d_soup3_search") and "7ceeeb0" in get_bot_version("gen8_7d_soup3_search")
    assert "gen8.7d_soup3" in get_bot_version("gen8_7d_soup3_mcts") and "7ceeeb0" in get_bot_version("gen8_7d_soup3_mcts")
    assert "gen8.7d_soup3" in get_bot_version("gen8_7d_soup3_beam") and "f76fa7f" in get_bot_version("gen8_7d_soup3_beam")

    # Legacy bare aliases remain strictly pinned to frozen Gen 8.5 (099e192), never a moving target
    assert get_bot_version("gen8_pure") == get_bot_version("gen8_5_pure")
    assert get_bot_version("gen8_search") == get_bot_version("gen8_5_search")
    assert get_bot_version("aclaybrook_gen8_5_lean_v3_pure") == get_bot_version("gen8_5_pure")
    assert get_bot_version("aclaybrook_gen8_5_lean_v3_search_v3_clean") == get_bot_version("gen8_5_search")
    assert get_bot_version("aclaybrook_gen8_6_pure") == get_bot_version("gen8_6_pure")
    assert get_bot_version("aclaybrook_gen8_6_search_v3") == get_bot_version("gen8_6_search")
    assert get_bot_version("aclaybrook_gen8_6_mcts_v4") == get_bot_version("gen8_6_mcts")
    assert get_bot_version("hydra") == get_bot_version("gen8_7d_soup3_pure")
    assert get_bot_version("hydra_pure") == get_bot_version("gen8_7d_soup3_pure")
    assert get_bot_version("hydra_search") == get_bot_version("gen8_7d_soup3_search")
    assert get_bot_version("hydra_mcts") == get_bot_version("gen8_7d_soup3_mcts")
    assert get_bot_version("hydra_beam") == get_bot_version("gen8_7d_soup3_beam")
    assert get_bot_version("gen8_beam") == get_bot_version("gen8_7d_soup3_beam")


@pytest.mark.skipif(not _has_torch(), reason="PyTorch unavailable")
def test_gen8_5_and_gen8_6_act_and_planet_cap():
    bots = {
        name: make_bot(name, device="cpu")
        for name in (
            "gen8_5_pure",
            "gen8_5_search",
            "gen8_6_pure",
            "gen8_6_search",
            "gen8_6_mcts",
            "gen8_7d_soup3_pure",
            "gen8_7d_soup3_search",
            "gen8_7d_soup3_mcts",
            "gen8_7d_soup3_beam",
        )
    }
    for name, b in bots.items():
        assert isinstance(b, AClaybrookGen8Bot)
        assert b._agent.use_v2_norm == name.startswith("gen8_7d_")

    planets = generate_galcon_map(seed=101, num_planets=16, width=480.0, height=320.0, symmetric=True)
    sim = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [],
        width=480.0,
        height=320.0,
        max_ticks=240,
        allow_redirect=True,
    )
    for name, b in bots.items():
        o = b.act(sim, 1)
        assert isinstance(o, list), f"{name} returned non-list"
    # Verify determinism of Hydra Beam Search both at tick 0 and during active beam search (t >= 2.0s)
    o_beam_1 = bots["gen8_7d_soup3_beam"].act(sim, 1)
    o_beam_2 = bots["gen8_7d_soup3_beam"].act(sim, 1)
    assert o_beam_1 == o_beam_2
    sim.step({1: bots["gen8_6_pure"].act(sim, 1), 2: bots["gen8_5_search"].act(sim, 2)})
    assert sim.tick == 1
    for _ in range(9):
        sim.step({1: bots["gen8_7d_soup3_pure"].act(sim, 1), 2: bots["gen8_7d_soup3_pure"].act(sim, 2)})
    o_beam_mid1 = bots["gen8_7d_soup3_beam"].act(sim, 1)
    o_beam_mid2 = bots["gen8_7d_soup3_beam"].act(sim, 1)
    assert o_beam_mid1 == o_beam_mid2
    assert isinstance(bots["gen8_7d_soup3_beam"]._agent.last_stats, dict)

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
        bots["gen8_6_pure"].act(sim_big, 1)


@pytest.mark.skipif(not _has_torch(), reason="PyTorch unavailable")
def test_gen8_6_beats_random_in_sim_arena():
    arena = SimArena(num_planets=16, width=480.0, height=320.0, max_ticks=120, allow_redirect=True, max_workers=1)
    res = arena.run_round_robin(
        [make_bot_spec("random"), make_bot_spec("gen8_6_pure")],
        seeds=[200, 201],
    )
    assert res.estimates["gen8_6_pure"].elo > 100.0
