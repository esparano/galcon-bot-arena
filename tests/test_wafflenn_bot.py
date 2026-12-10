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
from galcon_bot_arena.bots.wafflenn import (
    AV1_S5_WEIGHTS_PATH,
    EXPAND1_WEIGHTS_PATH,
    IM5_CTL_WEIGHTS_PATH,
    IM7_CTL_WEIGHTS_PATH,
    NS1_WEIGHTS_PATH,
    TUN2_WEIGHTS_PATH,
)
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
    assert "wafflenn_im7" in bots
    assert "wafflenn_tun2" in bots
    assert "wafflenn_ns1" in bots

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
    assert "im7_ctl" in get_bot_version("wafflenn_im7")
    assert "tun2" in get_bot_version("wafflenn_tun2")
    assert "ns1" in get_bot_version("wafflenn_ns1")
    assert "1.6" in get_bot_version("sparky")
    assert "1.6" in get_bot_version("sparkyn")


def test_wafflenn_im7_tun2_ns1_behavior() -> None:
    for path in (IM7_CTL_WEIGHTS_PATH, TUN2_WEIGHTS_PATH, NS1_WEIGHTS_PATH):
        m = WaffleNNModel(path)
        assert m.d_model == 96 and m.heads == 4 and m.n_layers == 2 and m.tf == 38 and m.num_nets == 1

    b_tun = make_bot("wafflenn_tun2")
    assert b_tun.limited is True
    sim = GalconSim(generate_galcon_map(seed=42, num_planets=20, width=542.0, height=361.0, symmetric=True), [], width=542.0, height=361.0, max_ticks=60, allow_redirect=True)
    opp = make_bot("waffle")
    for _ in range(30):
        o1 = b_tun.act(sim, 1)
        assert len(o1) <= 1
        assert all(isinstance(o, SendOrder) for o in o1)
        sim.step({1: o1, 2: opp.act(sim, 2)})
        if sim.done:
            break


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


def test_wafflenn_av1_s5_and_expand1_metadata_and_behavior() -> None:
    bots = list_bots()
    assert "wafflenn_av1_s5" in bots
    assert "wafflenn_expand1" in bots

    m_av1 = WaffleNNModel(AV1_S5_WEIGHTS_PATH)
    assert m_av1.d_model == 96
    assert m_av1.heads == 4
    assert m_av1.n_layers == 2
    assert m_av1.tf == 73
    assert m_av1.gf == 21
    assert m_av1.num_nets == 1

    m_exp = WaffleNNModel(EXPAND1_WEIGHTS_PATH)
    assert m_exp.tf == 73
    assert m_exp.gf == 21

    b_av1 = make_bot("wafflenn_av1_s5")
    b_exp = make_bot("wafflenn_expand1")
    assert b_av1.locked is False
    assert b_exp.locked is True
    assert "av1_s5" in get_bot_version("wafflenn_av1_s5")
    assert "expand1" in get_bot_version("wafflenn_expand1")

    planets = generate_galcon_map(seed=42, num_planets=20, width=542.0, height=361.0, symmetric=True)
    sim = GalconSim(planets, [], width=542.0, height=361.0, max_ticks=60, allow_redirect=True)
    b_av1.reset()
    b_exp.reset()
    pids, fids, tok, ftgt, selok, glob = b_av1.observe(sim, 1)
    assert tok.shape == (20, 73)
    assert glob.shape == (21,)
    assert glob[18] == 1.0  # no planet lost yet & neutrals remain

    # Verify expand1 lead-lock masks enemy planets when leading in ships with neutrals present
    sim_lead = sim.clone()
    for p in sim_lead.planets.values():
        if p.owner == 1:
            p.ships = 150.0
    pids_e, fids_e, tok_e, ftgt_e, selok_e, glob_e = b_exp.observe(sim_lead, 1)
    assert glob_e[18] == 1.0
    res_e = b_exp._model.forward(len(pids_e), len(fids_e), tok_e, ftgt_e, selok_e, glob_e, locked=True)
    for idx, pid in enumerate(pids_e):
        if sim_lead.planets[pid].owner == 2:
            assert res_e.target_logits[idx] <= -1e8

