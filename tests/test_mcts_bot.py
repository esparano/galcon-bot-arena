"""Unit tests for the standalone C++-backed MCTS baseline bot."""

from __future__ import annotations

from bots import GalconMCTSSearch, GalconSimMCTSBot
from sim import GalconSim, Planet, SendOrder, generate_galcon_map


def test_mcts_bot_captures_juicy_neutral() -> None:
    planets = [
        Planet(id=0, owner=1, ships=100.0, x=100.0, y=200.0, production=100.0, radius=24.0),
        Planet(id=1, owner=2, ships=100.0, x=500.0, y=200.0, production=100.0, radius=24.0),
        Planet(id=2, owner=0, ships=5.0, x=170.0, y=200.0, production=95.0, radius=23.3),
    ]
    sim = GalconSim(planets, [], width=600.0, height=400.0, max_ticks=200)
    bot = GalconSimMCTSBot(num_simulations=24, send_percents=(50,))

    orders = bot.act(sim, player=1)
    assert len(orders) == 1
    assert isinstance(orders[0], SendOrder)
    assert orders[0].src_id == 0
    assert orders[0].dst_id == 2


def test_mcts_bot_beats_idle_opponent_on_generated_map() -> None:
    planets = generate_galcon_map(seed=42, num_planets=10)
    sim = GalconSim(planets, [], max_ticks=200)
    bot = GalconSimMCTSBot(num_simulations=32, send_percents=(50,))

    while not sim.done:
        orders_p1 = bot.act(sim, player=1)
        sim.step({1: orders_p1, 2: []})

    assert sim.done
    assert sim.winner() == 1


def test_mcts_bot_mirror_match_with_redirects_and_multi_percents() -> None:
    planets = generate_galcon_map(seed=7, num_planets=8)
    sim = GalconSim(planets, [], max_ticks=30, allow_redirect=True)
    bot = GalconSimMCTSBot(num_simulations=12, send_percents=(30, 60), allow_redirect=True)

    for _ in range(30):
        if sim.done:
            break
        o1 = bot.act(sim, player=1)
        o2 = bot.act(sim, player=2)
        sim.step({1: o1, 2: o2})

    assert sim.done or sim.tick == 30


def test_mcts_search_python_fallback_matches_interface() -> None:
    planets = [
        Planet(id=0, owner=1, ships=80.0, x=100.0, y=200.0, production=100.0, radius=24.0),
        Planet(id=1, owner=2, ships=80.0, x=500.0, y=200.0, production=100.0, radius=24.0),
        Planet(id=2, owner=0, ships=4.0, x=165.0, y=200.0, production=90.0, radius=22.6),
    ]
    sim = GalconSim(planets, [], width=600.0, height=400.0, max_ticks=100, use_cpp=False)
    search = GalconMCTSSearch(num_simulations=16)
    best_act, stats = search.search(sim, player=1)

    assert isinstance(stats, dict)
    assert len(stats) >= 2
    assert isinstance(best_act, SendOrder)
    assert best_act.dst_id == 2


def test_future_ships_eval_cpp_python_parity_and_defaults() -> None:
    from sim import FastGalconCppSim, HAS_FAST_SIM_CPP, evaluate_galcon_state

    bot = GalconSimMCTSBot()
    assert bot.search_engine.num_simulations == 16
    assert bot.search_engine.rollout_ticks == 0

    def _eval_after_send(neutral_ships: float) -> float:
        planets = [
            Planet(id=0, owner=1, ships=100.0, x=100.0, y=200.0, production=100.0, radius=24.0),
            Planet(id=1, owner=2, ships=100.0, x=500.0, y=200.0, production=100.0, radius=24.0),
            Planet(id=2, owner=0, ships=neutral_ships, x=170.0, y=200.0, production=20.0, radius=13.0),
        ]
        sim = GalconSim(planets, [], width=600.0, height=400.0)
        sim.step({1: [SendOrder(0, 2, 50)]})
        py_val = evaluate_galcon_state(sim, player=1, horizon=40)
        if HAS_FAST_SIM_CPP:
            cpp = FastGalconCppSim.from_sim(sim)
            try:
                cpp_val = cpp.evaluate_heuristic(1, horizon=40)
            finally:
                cpp.close()
            assert abs(cpp_val - py_val) < 1e-5
        return py_val

    assert _eval_after_send(5.0) > _eval_after_send(49.0) + 0.05

