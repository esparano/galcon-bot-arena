"""Tests for native C++ bots, HiveMind scaffold, bot registry, and SimArena integration."""

from __future__ import annotations

import pytest
from galcon_bot_arena.arena import SimArena
from galcon_bot_arena.replay import record_sim_match_20hz, render_replay_html
from galcon_bot_arena.sim import GalconSim, generate_galcon_map

from galcon_bot_arena.bots import CPP_BOT_TYPES, HAS_CPP_BOTS, HiveMindBot, make_bot, make_bot_spec


@pytest.mark.parametrize("bot_type", CPP_BOT_TYPES)
def test_cpp_sim_bots_play_cleanly(bot_type: str) -> None:
    if not HAS_CPP_BOTS:
        pytest.skip("C++ bots compiler unavailable")
    planets = generate_galcon_map(seed=17, num_planets=10)
    sim = GalconSim(planets, [], max_ticks=25, allow_redirect=True)
    bot = make_bot(bot_type)
    for _ in range(25):
        if sim.done:
            break
        o1 = bot.act(sim, player=1)
        o2 = bot.act(sim, player=2)
        sim.step({1: o1, 2: o2})
    assert sim.tick > 0


def test_hivemind_scaffold_and_sim_arena_tournament(tmp_path) -> None:
    hm = HiveMindBot()
    planets = generate_galcon_map(seed=9, num_planets=8)
    sim = GalconSim(planets, [], max_ticks=20)
    orders = hm.act(sim, player=1)
    assert isinstance(orders, list)

    bots = [make_bot_spec("pass"), make_bot_spec("mcts:16")]
    if HAS_CPP_BOTS:
        bots.append(make_bot_spec("waffle"))
    arena = SimArena(num_planets=8, max_ticks=80, max_workers=1)
    res = arena.run_round_robin(bots, seeds=[5], anchor_name="pass")
    assert res.estimates["pass"].elo == 0.0
    assert res.estimates["mcts:16"].elo > 0.0
    if HAS_CPP_BOTS:
        assert res.estimates["waffle"].elo > 0.0

    # Verify 20 Hz HTML replay works directly with galcon_bots
    b1 = make_bot("waffle" if HAS_CPP_BOTS else "mcts:16")
    b2 = make_bot("mcts:16")
    rec = record_sim_match_20hz(b1.act, b2.act, p1_name="p1", p2_name="p2", seed=5, num_planets=8, max_ticks=15)
    html = render_replay_html([rec], g2_data_dir=tmp_path / "missing")
    assert "data:image/png;base64," in html
