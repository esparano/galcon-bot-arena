"""Unit and integration tests for Waffle's extracted neural network bot (``wafflenn``)."""

from __future__ import annotations

import numpy as np

from galcon_bot_arena.arena import SimArena
from galcon_bot_arena.bots import (
    WaffleNNBot,
    WaffleNNModel,
    get_bot_version,
    list_bots,
    make_bot,
    make_bot_spec,
)
from galcon_bot_arena.bots.wafflenn import IM5_CTL_WEIGHTS_PATH
from galcon_bot_arena.sim import GalconSim, RedirOrder, SendOrder, generate_galcon_map


def test_wafflenn_weights_metadata_and_net_selection() -> None:
    model = WaffleNNModel()
    assert model.d_model == 96
    assert model.heads == 4
    assert model.n_layers == 2
    assert model.tf == 38
    assert model.num_nets == 2
    assert model.swap_t == 10.0

    # Opening net before swap_t, main net at/after swap_t
    assert model.net_index_for(0.0, use_opening_net=True) == 1
    assert model.net_index_for(9.75, use_opening_net=True) == 1
    assert model.net_index_for(10.0, use_opening_net=True) == 0
    assert model.net_index_for(30.0, use_opening_net=True) == 0
    assert model.net_index_for(0.0, use_opening_net=False) == 0

    im5_model = WaffleNNModel(IM5_CTL_WEIGHTS_PATH)
    assert im5_model.d_model == 96
    assert im5_model.heads == 4
    assert im5_model.n_layers == 2
    assert im5_model.tf == 38
    assert im5_model.num_nets == 1
    assert im5_model.swap_t == 0.0
    assert im5_model.net_index_for(0.0, use_opening_net=True) == 0
    assert im5_model.net_index_for(30.0, use_opening_net=False) == 0


def test_wafflenn_registered_as_default_bot() -> None:
    bots = list_bots()
    assert "wafflenn" in bots
    assert "wafflenn_main" in bots
    assert "wafflenn_im5" in bots

    b_default = make_bot("wafflenn")
    assert isinstance(b_default, WaffleNNBot)
    assert b_default.use_opening_net is True

    b_main = make_bot("wafflenn_main")
    assert isinstance(b_main, WaffleNNBot)
    assert b_main.use_opening_net is False

    b_main_alias = make_bot("wafflenn:main")
    assert isinstance(b_main_alias, WaffleNNBot)
    assert b_main_alias.use_opening_net is False

    b_im5 = make_bot("wafflenn_im5")
    assert isinstance(b_im5, WaffleNNBot)
    assert b_im5.use_opening_net is False
    assert b_im5.weights_path.resolve() == IM5_CTL_WEIGHTS_PATH.resolve()
    assert "im5_ctl" in b_im5.version

    b_im5_alias = make_bot("im5_ctl")
    assert isinstance(b_im5_alias, WaffleNNBot)
    assert b_im5_alias.weights_path.resolve() == IM5_CTL_WEIGHTS_PATH.resolve()

    assert "reach6+opl1" in get_bot_version("wafflenn")
    assert "reach6" in get_bot_version("wafflenn_main")
    assert "im5_ctl" in get_bot_version("wafflenn_im5")
    assert "im5_ctl" in get_bot_version("im5_ctl")
    assert "1.6" in get_bot_version("sparky")
    assert "1.6" in get_bot_version("sparkyn")


def test_wafflenn_observe_and_redirect_masking() -> None:
    planets = generate_galcon_map(seed=42, num_planets=16, symmetric=True)
    sim = GalconSim(planets, [], max_ticks=120, allow_redirect=True)
    bot = WaffleNNBot()

    # Run a few ticks so both planets and fleets are present
    for _ in range(16):
        o1 = bot.act(sim, player=1)
        o2 = bot.act(sim, player=2)
        sim.step({1: o1, 2: o2})
        if len(sim.fleets) >= 4:
            break

    assert len(sim.fleets) > 0
    pids, fids, tok, ftgt, selok, glob = bot.observe(sim, player=1)
    assert len(pids) == 16
    assert len(fids) == len(sim.fleets)
    assert tok.shape == (len(pids) + len(fids), 38)
    assert ftgt.shape == (len(pids) + len(fids),)
    assert selok.shape == (len(pids) + len(fids),)
    assert glob.shape == (10,)
    assert np.all(np.isfinite(tok))
    assert np.all(np.isfinite(glob))

    # When allow_redirect=False, fleet selection must be masked out and no RedirOrder emitted
    sim_nr = sim.clone()
    sim_nr.allow_redirect = False
    pids_nr, fids_nr, _, _, selok_nr, _ = bot.observe(sim_nr, player=1)
    assert np.all(selok_nr[len(pids_nr) :] == 0.0)
    orders_nr = bot.act(sim_nr, player=1)
    assert all(not isinstance(o, RedirOrder) for o in orders_nr)


def test_wafflenn_plays_cleanly_and_beats_baseline_in_arena() -> None:
    arena = SimArena(num_planets=16, max_ticks=240, allow_redirect=True, max_workers=1)
    res = arena.run_round_robin(
        [make_bot_spec("random"), make_bot_spec("wafflenn"), make_bot_spec("wafflenn_im5")],
        seeds=[100, 101],
        anchor_name="random",
    )
    assert res.estimates["wafflenn"].elo > 200.0
    assert res.estimates["wafflenn_im5"].elo > 200.0
    h2h_random = {(o.player_a, o.player_b): (o.wins_a, o.losses_a) for o in res.outcomes}
    assert h2h_random[("random", "wafflenn")] == (0, 4)
    assert h2h_random[("random", "wafflenn_im5")] == (0, 4)


def test_wafflenn_returns_empty_when_no_planets_owned() -> None:
    planets = generate_galcon_map(seed=7, num_planets=8, symmetric=True)
    for p in planets:
        if p.owner == 1:
            p.owner = 2
    sim = GalconSim(planets, [], max_ticks=40)
    bot = WaffleNNBot()
    assert bot.act(sim, player=1) == []


def test_wafflenn_mirror_latches_across_reconstructed_sim_snapshots() -> None:
    planets = generate_galcon_map(seed=1002, num_planets=16, width=480.0, height=320.0, symmetric=True)
    sim0 = GalconSim(planets, [], width=480.0, height=320.0, tick=0, max_ticks=240)
    bot = WaffleNNBot()

    pids0 = sorted(sim0.planets.keys())
    initial_mirror_p1 = bot._get_mirror(sim0, 1, pids0)

    # Reconstruct a brand-new GalconSim at tick=20 where P1 lost its starting home
    # and now only owns a planet on the opposite half of the map.
    sim_later = sim0.clone()
    sim_later.tick = 20
    opp_half = [p for p in sim_later.planets.values() if (p.x > 240.0) != initial_mirror_p1]
    assert opp_half
    for p in sim_later.planets.values():
        if p.owner == 1:
            p.owner = 2
    opp_half[0].owner = 1
    opp_half[0].ships = 50.0

    # Mirror must stay latched to the starting side despite the new GalconSim object
    assert bot._get_mirror(sim_later, 1, sorted(sim_later.planets.keys())) == initial_mirror_p1
