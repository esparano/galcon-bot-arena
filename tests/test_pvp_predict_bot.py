"""Unit and smoke tests for Phil Hassey's ``pvp-predict`` bot port."""

from __future__ import annotations

import pickle
from typing import Any, List

import pytest

from galcon_bot_arena.arena import BotSpec, play_sim_match
from galcon_bot_arena.bots import (
    BOT_VERSIONS,
    PVP_PREDICT_1APS_VERSION,
    PVP_PREDICT_4APS_VERSION,
    PVPPredictBot,
    get_bot_version,
    list_bots,
    make_bot,
    make_bot_spec,
)
from galcon_bot_arena.sim import Fleet, GalconSim, Planet, RedirOrder, SendOrder


def _make_simple_sim(
    planets: List[Planet],
    fleets: List[Fleet] = (),
    *,
    tick: int = 0,
    tick_dt: float = 0.25,
    allow_redirect: bool = True,
    fleet_speed: float = 40.0,
) -> GalconSim:
    return GalconSim(
        planets,
        list(fleets),
        width=480.0,
        height=320.0,
        fleet_speed=fleet_speed,
        tick_dt=tick_dt,
        max_ticks=240,
        tick=tick,
        allow_redirect=allow_redirect,
        use_cpp=False,
    )


def test_registry_and_versions() -> None:
    bots = list_bots()
    assert "pvp_predict" in bots
    assert "pvp_predict_4aps" in bots
    assert BOT_VERSIONS["pvp_predict"] == PVP_PREDICT_1APS_VERSION
    assert BOT_VERSIONS["pvp_predict_4aps"] == PVP_PREDICT_4APS_VERSION
    assert get_bot_version("pvp_predict") == "G3 pvp-predict (1 APS)"
    assert get_bot_version("pvp-predict") == "G3 pvp-predict (1 APS)"
    assert get_bot_version("pvp_predict_1aps") == "G3 pvp-predict (1 APS)"
    assert get_bot_version("pvp_predict_4aps") == "G3 pvp-predict (4 APS)"
    assert get_bot_version("pvp_predict_3aps") == "G3 pvp-predict (3 APS)"
    assert get_bot_version("pvp_predict:2") == "G3 pvp-predict (2 APS)"
    assert get_bot_version("pvp_predict:2.5") == "G3 pvp-predict (2.5 APS)"

    b1 = make_bot("pvp-predict")
    assert isinstance(b1, PVPPredictBot)
    assert b1.actions_per_second == 1.0
    assert b1.initial_delay == 0.5

    b4 = make_bot("pvp_predict_4aps")
    assert isinstance(b4, PVPPredictBot)
    assert b4.actions_per_second == 4.0
    assert b4.initial_delay == 0.0

    b3 = make_bot("pvp_predict_3aps")
    assert isinstance(b3, PVPPredictBot)
    assert b3.actions_per_second == 3.0

    b2 = make_bot("pvp_predict:2")
    assert isinstance(b2, PVPPredictBot)
    assert b2.actions_per_second == 2.0

    spec = make_bot_spec("pvp_predict")
    spec2: BotSpec = pickle.loads(pickle.dumps(spec))
    assert isinstance(spec2.create(), PVPPredictBot)

    with pytest.raises(ValueError):
        make_bot("pvp_predict:0")
    with pytest.raises(ValueError):
        make_bot("pvp_predict:bad")


def test_scheduler_timing_and_reset() -> None:
    planets = [
        Planet(id=1, owner=1, ships=50.0, x=80.0, y=160.0, production=100.0, radius=24.0),
        Planet(id=2, owner=2, ships=10.0, x=380.0, y=160.0, production=100.0, radius=24.0),
    ]

    # 1 APS with initial_delay=0.5: fires at t=0.5 (tick 2) and t=1.5 (tick 6).
    bot_1 = PVPPredictBot(actions_per_second=1.0, initial_delay=0.5)
    sim = _make_simple_sim(planets, tick=0, tick_dt=0.25)
    fired_ticks = []
    for t in range(8):
        sim.tick = t
        orders = bot_1.act(sim, 1)
        if orders:
            fired_ticks.append(t)
    assert fired_ticks == [2, 6]

    # reset() restores initial schedule.
    bot_1.reset()
    sim.tick = 0
    assert bot_1.act(sim, 1) == []
    sim.tick = 2
    assert len(bot_1.act(sim, 1)) == 1

    # 4 APS with initial_delay=0.0: fires every 0.25s tick starting at tick 0.
    bot_4 = PVPPredictBot(actions_per_second=4.0, initial_delay=0.0)
    fired_4 = []
    for t in range(5):
        sim.tick = t
        if bot_4.act(sim, 1):
            fired_4.append(t)
    assert fired_4 == [0, 1, 2, 3, 4]


def test_multi_action_turn_deducts_working_ships() -> None:
    # Two owned planets; at 8 APS (2 actions on one turn), the bot should send from
    # planet 1 first, then planet 2 (not planet 1 twice).
    planets = [
        Planet(id=1, owner=1, ships=40.0, x=80.0, y=120.0, production=100.0, radius=24.0),
        Planet(id=2, owner=1, ships=40.0, x=80.0, y=200.0, production=100.0, radius=24.0),
        Planet(id=3, owner=2, ships=10.0, x=300.0, y=160.0, production=100.0, radius=24.0),
    ]
    bot = PVPPredictBot(actions_per_second=8.0, initial_delay=0.0)
    sim = _make_simple_sim(planets, tick=0, tick_dt=0.25)
    orders = bot.act(sim, 1)
    assert len(orders) == 2
    assert all(isinstance(o, SendOrder) for o in orders)
    src_ids = {o.src_id for o in orders if isinstance(o, SendOrder)}
    assert src_ids == {1, 2}


def test_threat_subtraction_and_neutral_capture_threshold() -> None:
    # Planet 1 has 20 ships, incoming enemy fleet of 16 -> movable = 4 < 5.0 -> hold!
    planets = [
        Planet(id=1, owner=1, ships=20.0, x=80.0, y=160.0, production=100.0, radius=24.0),
        Planet(id=2, owner=2, ships=5.0, x=300.0, y=160.0, production=100.0, radius=24.0),
    ]
    fleets = [
        Fleet(id=100, owner=2, ships=16.0, x=150.0, y=160.0, source=2, target=1),
    ]
    bot = PVPPredictBot(actions_per_second=4.0, initial_delay=0.0)
    sim = _make_simple_sim(planets, fleets, tick=0)
    assert bot.act(sim, 1) == []

    # With 25 ships vs 10 incoming threat -> movable = 15 -> 60% send.
    bot.reset()
    planets[0].ships = 25.0
    fleets[0].ships = 10.0
    sim = _make_simple_sim(planets, fleets, tick=0)
    orders = bot.act(sim, 1)
    assert orders == [SendOrder(src_id=1, dst_id=2, percent=60)]

    # Neutral planet with 15 ships is skipped when movable == 15 (must be strictly >),
    # and attacked when movable > 15.
    bot.reset()
    planets = [
        Planet(id=1, owner=1, ships=15.0, x=80.0, y=160.0, production=100.0, radius=24.0),
        Planet(id=2, owner=0, ships=15.0, x=200.0, y=160.0, production=100.0, radius=24.0),
    ]
    sim = _make_simple_sim(planets, tick=0)
    assert bot.act(sim, 1) == []

    bot.reset()
    planets[0].ships = 16.0
    sim = _make_simple_sim(planets, tick=0)
    orders = bot.act(sim, 1)
    assert orders == [SendOrder(src_id=1, dst_id=2, percent=100)]


def test_tunnel_routing_through_friendly_relay() -> None:
    # Direct gap(1, 3) = 200 - 20 - 20 = 160.
    # Relay gap(1, 2) + gap(2, 3) = (100 - 20 - 20) + (100 - 20 - 20) = 60 + 60 = 120 < 160.
    planets = [
        Planet(id=1, owner=1, ships=50.0, x=50.0, y=160.0, production=50.0, radius=20.0),
        Planet(id=2, owner=1, ships=2.0, x=150.0, y=160.0, production=50.0, radius=20.0),
        Planet(id=3, owner=2, ships=10.0, x=250.0, y=160.0, production=100.0, radius=20.0),
    ]
    bot = PVPPredictBot(actions_per_second=4.0, initial_delay=0.0)
    sim = _make_simple_sim(planets, tick=0)
    orders = bot.act(sim, 1)
    assert orders == [SendOrder(src_id=1, dst_id=2, percent=100)]


def test_redirect_and_allow_redirect_and_snapshot_semantics() -> None:
    # Fleet 100 is targeting neutral planet 2 (with 100 ships, uncapturable by fleet's 20 ships),
    # while enemy planet 3 has 5 ships -> redirect to 3.
    # Also test that a planet send in the same turn is NOT redirected in the same turn.
    planets = [
        Planet(id=1, owner=1, ships=30.0, x=60.0, y=160.0, production=50.0, radius=20.0),
        Planet(id=2, owner=0, ships=100.0, x=200.0, y=60.0, production=50.0, radius=20.0),
        Planet(id=3, owner=2, ships=5.0, x=220.0, y=160.0, production=100.0, radius=20.0),
    ]
    fleets = [
        Fleet(id=100, owner=1, ships=20.0, x=120.0, y=120.0, source=1, target=2, radius=6.0),
    ]
    bot = PVPPredictBot(actions_per_second=8.0, initial_delay=0.0, seed=7)
    sim = _make_simple_sim(planets, fleets, tick=0, allow_redirect=True)
    orders = bot.act(sim, 1)
    assert SendOrder(src_id=1, dst_id=3, percent=100) in orders
    assert RedirOrder(fleet_id=100, dst_id=3) in orders
    # Only the pre-existing fleet (100) can be redirected, never the newly sent fleet.
    redir_ids = [o.fleet_id for o in orders if isinstance(o, RedirOrder)]
    assert redir_ids == [100]

    # When allow_redirect=False, no RedirOrder is emitted.
    bot.reset()
    sim_no_redir = _make_simple_sim(planets, fleets, tick=0, allow_redirect=False)
    orders_no_redir = bot.act(sim_no_redir, 1)
    assert all(isinstance(o, SendOrder) for o in orders_no_redir)


def test_strategy_winner_and_concede_after_30s() -> None:
    # At t >= 30s with >= 2x enemy ships, winner() sends 65% from strongest planet (>= 10 ships)
    # to best non-neutral enemy planet (skipping neutral even if closer/cheaper).
    planets = [
        Planet(id=1, owner=1, ships=80.0, x=60.0, y=160.0, production=100.0, radius=24.0),
        Planet(id=2, owner=0, ships=1.0, x=120.0, y=160.0, production=100.0, radius=24.0),
        Planet(id=3, owner=2, ships=30.0, x=350.0, y=160.0, production=80.0, radius=20.0),
    ]
    bot = PVPPredictBot(actions_per_second=4.0, initial_delay=0.0)
    sim = _make_simple_sim(planets, tick=120, tick_dt=0.25)  # elapsed = 30.0s
    orders = bot.act(sim, 1)
    assert orders == [SendOrder(src_id=1, dst_id=3, percent=65)]

    # Concede: t >= 30s, 0 planets, and <= 0.5 * least enemy ships -> no sends.
    bot.reset()
    planets_lost = [
        Planet(id=1, owner=2, ships=100.0, x=60.0, y=160.0, production=100.0, radius=24.0),
    ]
    fleets_lost = [
        Fleet(id=100, owner=1, ships=10.0, x=200.0, y=160.0, source=1, target=1),
    ]
    sim_lost = _make_simple_sim(planets_lost, fleets_lost, tick=120, tick_dt=0.25)
    assert bot.act(sim_lost, 1) == []


def test_team_region_and_flag_no_enemy_target() -> None:
    planets = [
        Planet(id=1, owner=1, ships=50.0, x=50.0, y=160.0, production=50.0, radius=20.0),
        # Player 2 is a teammate of Player 1 -> should not be attacked!
        Planet(id=2, owner=2, ships=5.0, x=150.0, y=160.0, production=100.0, radius=20.0),
        # Player 3 protected by FlagNoEnemyTarget (2048) -> should not be attacked!
        Planet(id=3, owner=3, ships=5.0, x=200.0, y=160.0, production=100.0, radius=20.0),
        # Player 3 in different region (2.0) -> should not be attacked!
        Planet(id=4, owner=3, ships=5.0, x=220.0, y=160.0, production=100.0, radius=20.0),
        # Player 3 valid target in region 1.0, unprotected -> routed via teammate planet 2!
        Planet(id=5, owner=3, ships=15.0, x=250.0, y=160.0, production=100.0, radius=20.0),
    ]
    sim = _make_simple_sim(planets, tick=0)
    for pid, reg, flg in ((1, 1.0, 0), (2, 1.0, 0), (3, 1.0, 2048), (4, 2.0, 0), (5, 1.0, 0)):
        setattr(sim.planets[pid], "region", reg)
        setattr(sim.planets[pid], "flags", flg)
    setattr(sim, "player_team", {1: 10, 2: 10, 3: 20})

    bot = PVPPredictBot(actions_per_second=4.0, initial_delay=0.0)
    orders = bot.act(sim, 1)
    # Tunnels through teammate planet 2 to reach enemy planet 5!
    assert orders == [SendOrder(src_id=1, dst_id=2, percent=100)]


def test_smoke_matches() -> None:
    # 1. vs pass bot -> pvp_predict should win both seats cleanly.
    res_pass = play_sim_match(
        make_bot_spec("pvp_predict"),
        make_bot_spec("pass"),
        seeds=[42],
        num_planets=16,
    )
    assert res_pass.wins_a == 2 and res_pass.losses_a == 0

    # 2. pvp_predict vs greedy and pvp_predict_4aps vs waffle (1 seed = 2 paired games each).
    res_greedy = play_sim_match(
        make_bot_spec("pvp_predict"),
        make_bot_spec("greedy"),
        seeds=[7],
        num_planets=16,
    )
    assert res_greedy.wins_a + res_greedy.draws + res_greedy.losses_a == 2

    res_waffle = play_sim_match(
        make_bot_spec("pvp_predict_4aps"),
        make_bot_spec("waffle"),
        seeds=[7],
        num_planets=16,
    )
    assert res_waffle.wins_a + res_waffle.draws + res_waffle.losses_a == 2
