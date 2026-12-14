"""Unit tests for HiveMind v2 modules (tunnels, timelines, FullAttack, Propose+Grade Minds, bot)."""

from __future__ import annotations

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.bots.hivemind import (
    Action,
    CenterControlMind,
    ClusterControlMind,
    DefendRushMind,
    EvacuateMind,
    HiveMindBot,
    HiveMindParams,
    LinearWeightPolicy,
    Mind,
    MindWeights,
    Opinion,
    OvercaptureMind,
    PressureMind,
    FloatDefenseMind,
    RedirectStabilityMind,
    SendLeg,
    SnipeMind,
    SurrenderMind,
    compute_cluster_tie_down,
    extract_game_features,
)
from galcon_bot_arena.bots.hivemind.future import (
    ShipReservations,
    build_planet_timelines,
    simulate_full_attack,
)
from galcon_bot_arena.bots.hivemind.minds import exact_send_percent
from galcon_bot_arena.bots.hivemind.tunnels import MapTunnels, StaticMapGeometry
from galcon_bot_arena.sim import Fleet, GalconSim, Planet, RedirOrder, SendOrder, generate_galcon_map


def test_map_tunnels_and_front_planets() -> None:
    # Linear 4-planet layout: P1 (mine, rear) - P2 (mine, front) - P3 (enemy, front) - P4 (enemy, rear)
    planets = [
        Planet(1, 1, 50.0, 40.0, 160.0, 100.0, 24.0),
        Planet(2, 1, 50.0, 180.0, 160.0, 100.0, 24.0),
        Planet(3, 2, 50.0, 320.0, 160.0, 100.0, 24.0),
        Planet(4, 2, 50.0, 440.0, 160.0, 100.0, 24.0),
    ]
    sim = GalconSim(planets, [], use_cpp=True)
    geom = StaticMapGeometry(planets)
    tunnels = MapTunnels(geom, tunnelable_ids=[1, 2, 3, 4])

    # P1 should tunnel through P2 to reach P3
    assert tunnels.alias_id(1, 3) == 2
    assert tunnels.dist(1, 3) < geom.direct_dist[geom.id_to_idx[1]][geom.id_to_idx[3]]

    # Only P2 is a friendly front planet; P1 tunnels through P2 to reach all enemy planets
    fronts = tunnels.front_planets(sim, player=1)
    assert [p.id for p in fronts] == [2]


def test_planet_timeline_and_full_attack_simulation() -> None:
    # P1 (x=80) -> P2 (x=170) is 34u (0.85s); P3 (x=400) -> P2 is 174u (4.35s).
    # In the 3.5s window, P1 (100 prod) + P2 (80 prod) produce 12.6 ships:
    # so a 10-ship neutral pays back (+2.6 net) while a 15-ship neutral loses (-2.4 net)!
    planets_safe = [
        Planet(1, 1, 80.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 10.0, 170.0, 160.0, 80.0, 20.0),
        Planet(3, 2, 80.0, 400.0, 160.0, 100.0, 24.0),
    ]
    sim = GalconSim(planets_safe, [], use_cpp=True)
    timelines = build_planet_timelines(sim, player=1)
    assert timelines[1].final_owner == 1
    assert timelines[2].final_owner == 0

    geom = StaticMapGeometry(planets_safe)
    tunnels = MapTunnels(geom, tunnelable_ids=[1, 3])
    res_safe = simulate_full_attack(sim, tunnels, player=1, target_id=2, reservations=ShipReservations())
    assert res_safe.owns_at_end is True
    assert res_safe.enemy_prod_from_target == 0.0
    assert res_safe.net_ships > 0.0

    # With 18 neutral ships (exceeding payback including multi-unit cloud arrival spread,
    # verified in 20 Hz GalconSim where 15 holds and 18 flips), P1 cannot hold it!
    sim.planets[2].ships = 18.0
    res_unsafe = simulate_full_attack(sim, tunnels, player=1, target_id=2, reservations=ShipReservations())
    assert res_unsafe.owns_at_end is False
    assert res_unsafe.net_ships < 0.0


def test_exact_send_percent_respects_reservations() -> None:
    pct, sent = exact_send_percent(planet_ships=100.0, desired_ships=40.0, reserved_ships=70.0)
    assert 1 <= pct <= 30
    assert sent <= 30.0 + 1e-6

    pct0, sent0 = exact_send_percent(planet_ships=10.0, desired_ships=5.0, reserved_ships=10.0)
    assert pct0 == 0 and sent0 == 0.0


def test_hivemind_defends_threatened_planet_and_beats_idle() -> None:
    # Threaten P2 with an incoming enemy fleet that P1 can save just in time
    planets = [
        Planet(1, 1, 60.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 1, 5.0, 150.0, 160.0, 80.0, 20.0),
        Planet(3, 2, 40.0, 420.0, 160.0, 100.0, 24.0),
    ]
    # Enemy fleet 1.8s away (~72u) with 20 ships -> P1 (70u away) must launch defense immediately!
    enemy_fleet = Fleet(
        id=900,
        owner=2,
        ships=20.0,
        x=248.0,
        y=160.0,
        source=3,
        target=2,
        radius=4.0,
        num_units=1,
        units=[[248.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [enemy_fleet], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot()
    orders = bot.act(sim, player=1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 2 for o in orders)


def test_hivemind_beats_pass_and_greedy_cleanly() -> None:
    sim_pass = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, use_cpp=True)
    h, o = make_bot("hivemind"), make_bot("pass")
    h.reset()
    o.reset()
    while not sim_pass.done and sim_pass.tick < sim_pass.max_ticks:
        sim_pass.step({1: h.act(sim_pass, 1), 2: o.act(sim_pass, 2)})
    assert sim_pass.winner() == 1

    greedy_wins = 0
    for seed in (2000, 2001, 2002, 2003, 2004):
        sim = GalconSim(generate_galcon_map(seed=seed, num_planets=16), [], allow_redirect=True, use_cpp=True)
        h, o = make_bot("hivemind"), make_bot("greedy")
        h.reset()
        o.reset()
        while not sim.done and sim.tick < sim.max_ticks:
            sim.step({1: h.act(sim, 1), 2: o.act(sim, 2)})
        if sim.winner() == 1:
            greedy_wins += 1
    assert greedy_wins >= 4


def test_hivemind_redirects_away_from_doomed_contested_neutral() -> None:
    planets = [
        Planet(1, 1, 40.0, 60.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 30.0, 240.0, 160.0, 50.0, 16.0),
        Planet(3, 2, 10.0, 360.0, 160.0, 100.0, 24.0),
    ]
    # Our fleet (25 ships) is about to hit neutral P2 (30 ships) right before enemy's 20-ship fleet snipes it!
    my_fl = Fleet(
        id=101,
        owner=1,
        ships=25.0,
        x=180.0,
        y=160.0,
        source=1,
        target=2,
        radius=4.0,
        num_units=1,
        units=[[180.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    en_fl = Fleet(
        id=102,
        owner=2,
        ships=20.0,
        x=310.0,
        y=160.0,
        source=3,
        target=2,
        radius=4.0,
        num_units=1,
        units=[[310.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [my_fl, en_fl], allow_redirect=True, use_cpp=True)
    # Default-param HiveMind executes the counter-snipe redirect directly.
    bot_base = HiveMindBot(params=HiveMindParams())
    orders = bot_base.act(sim, player=1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 101 and o.dst_id == 3 for o in orders)

    # Tuned preset (v1.0.13+) still proposes the anti-snipe redirect candidate
    # (even when Attack/Pressure from the 40-ship home scores higher on this board).
    bot_tuned = HiveMindBot(record_trace=True)
    bot_tuned.act(sim, player=1)
    assert bot_tuned.last_decision_trace is not None
    assert any(
        c.action_type == "redirect" and 101 in c.fleet_ids and c.target_id == 3
        for c in bot_tuned.last_decision_trace.candidates
    )


def test_propose_and_grade_architecture_and_grader_only_minds() -> None:
    # Two equidistant, identical neutrals: P2 is near map center/cluster; P3 is on the top edge.
    planets = [
        Planet(1, 1, 100.0, 100.0, 160.0, 100.0, 24.0),  # My home
        Planet(2, 0, 3.0, 210.0, 160.0, 80.0, 18.0),     # Central neutral (dist ~110)
        Planet(3, 0, 3.0, 100.0, 50.0, 80.0, 18.0),      # Edge neutral (dist ~110)
        Planet(4, 2, 100.0, 440.0, 160.0, 100.0, 24.0),  # Enemy home
        Planet(5, 0, 40.0, 250.0, 220.0, 80.0, 20.0),    # High-prod central cluster neighbor
        Planet(6, 0, 40.0, 240.0, 100.0, 80.0, 20.0),    # High-prod central cluster neighbor
    ]
    sim = GalconSim(planets, [], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(params=HiveMindParams(), record_trace=True)
    orders = bot.act(sim, player=1)
    trace = bot.last_decision_trace
    assert trace is not None
    assert len(trace.candidates) > 0

    # Verify grader-only minds never propose actions, only attach Opinions!
    grader_only_names = {
        "CenterControl",
        "ClusterControl",
        "Overcapture",
        "DefendRush",
        "Pressure",
        "FloatDefense",
        "RedirectStability",
    }
    for cand in trace.candidates:
        assert cand.mind_name not in grader_only_names

    # Find candidate expand actions for P2 (center) vs P3 (edge)
    cand_p2 = next((a for a in trace.candidates if a.has_tag("expand") and a.target_id == 2), None)
    cand_p3 = next((a for a in trace.candidates if a.has_tag("expand") and a.target_id == 3), None)
    assert cand_p2 is not None and cand_p3 is not None

    cc_p2 = sum(o.delta for o in cand_p2.opinions if o.mind == "CenterControl")
    cc_p3 = sum(o.delta for o in cand_p3.opinions if o.mind == "CenterControl")
    cl_p2 = sum(o.delta for o in cand_p2.opinions if o.mind == "ClusterControl")
    cl_p3 = sum(o.delta for o in cand_p3.opinions if o.mind == "ClusterControl")
    assert cc_p2 > cc_p3
    assert cl_p2 > cl_p3
    assert cand_p2.overall_priority() > cand_p3.overall_priority()

    # Home must NEVER be dumped 100% into an uncaptured neutral on tick 0!
    assert all(not (isinstance(o, SendOrder) and o.src_id == 1 and o.percent == 100) for o in orders)


def test_custom_grader_mind_can_veto_action() -> None:
    class VetoAllExpands(Mind):
        name = "TestVeto"

        def grade_action(self, action: Action, ctx) -> Opinion | None:
            if action.has_tag("expand"):
                return Opinion(delta=-1000.0, mind=self.name, reason="vetoed by test")
            return None

    planets = [
        Planet(1, 1, 100.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 5.0, 150.0, 160.0, 80.0, 20.0),
        Planet(3, 2, 100.0, 420.0, 160.0, 100.0, 24.0),
    ]
    sim = GalconSim(planets, [], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(record_trace=True)
    bot.minds.append(VetoAllExpands())
    orders = bot.act(sim, player=1)
    assert not any(isinstance(o, SendOrder) and o.dst_id == 2 for o in orders)
    assert bot.last_decision_trace is not None
    expand_cands = [a for a in bot.last_decision_trace.candidates if a.has_tag("expand")]
    assert expand_cands and all(a.overall_priority() < 0.0 for a in expand_cands)


def test_defend_rush_grader_penalizes_expensive_expand_against_deathball() -> None:
    planets = [
        Planet(1, 1, 100.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 30.0, 170.0, 160.0, 70.0, 18.0),
        Planet(3, 2, 15.0, 400.0, 160.0, 100.0, 24.0),
    ]
    # Enemy floating an 85-ship redirectable deathball!
    deathball = Fleet(
        id=501,
        owner=2,
        ships=85.0,
        x=320.0,
        y=160.0,
        source=3,
        target=2,
        radius=6.0,
        num_units=1,
        units=[[320.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [deathball], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(record_trace=True)
    bot.act(sim, player=1)
    assert bot.last_decision_trace is not None

    # Directly verify DefendRushMind detects high rush_threat_level and penalizes expensive expand actions.
    dr = DefendRushMind()
    # Reconstruct via a synthetic expand action graded under the same context
    geom = StaticMapGeometry(planets)
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 3]),
        timelines=build_planet_timelines(sim, 1),
        live_ships={1: 100.0},
        my_total_ships=100.0,
        en_total_ships=100.0,
        my_total_prod=100.0,
        en_total_prod=100.0,
    )
    dr.prepare(ctx)
    assert ctx.rush_threat_level > 0.5
    exp_action = Action.make_send(
        priority=15.0,
        mind="Expand",
        description="expensive expand",
        target_id=2,
        legs=[SendLeg(src_id=1, desired_ships=31.0)],
        tags=("expand",),
        meta={"neutral_cost": 31.0},
    )
    op = dr.grade_action(exp_action, ctx)
    assert op is not None and op.delta < -10.0


def test_exploit_empty_strikes_emptied_enemy_home() -> None:
    planets = [
        Planet(1, 1, 80.0, 120.0, 160.0, 100.0, 24.0),
        Planet(2, 2, 2.0, 300.0, 160.0, 100.0, 24.0),  # Enemy emptied its home!
    ]
    sim = GalconSim(planets, [], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(params=HiveMindParams(), record_trace=True)
    orders = bot.act(sim, player=1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 2 for o in orders)
    assert bot.last_decision_trace is not None
    assert any(a.mind_name == "ExploitEmpty" for a in bot.last_decision_trace.candidates)


def test_float_mind_survival_and_redirect_cooldown() -> None:
    # Player 1 has 0 planets left, 1 fleet of 25 ships heading toward fortified P2 (40 ships),
    # while weak neutral P3 (5 ships) is nearby -> FloatMind redirects to capture P3!
    planets = [
        Planet(2, 2, 40.0, 380.0, 160.0, 100.0, 24.0),
        Planet(3, 0, 5.0, 220.0, 160.0, 70.0, 18.0),
    ]
    fl = Fleet(
        id=701,
        owner=1,
        ships=25.0,
        x=150.0,
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[150.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    sim = GalconSim(planets, [fl], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(record_trace=True)
    orders = bot.act(sim, player=1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 701 and o.dst_id == 3 for o in orders)
    assert 701 in bot._fleet_redir_history
    assert bot._fleet_redir_history[701] == (sim.tick, 2)


def test_hivemind_params_vector_json_and_linear_weight_policy(tmp_path) -> None:
    params = HiveMindParams()
    specs = HiveMindParams.param_specs()
    assert len(specs) > 50

    vec = params.to_vector()
    assert len(vec) == len(specs)

    # Filtered group roundtrip + bounds clamping
    rd_specs = HiveMindParams.param_specs(groups=["redirect_defense"])
    rd_vec = [9999.0] * len(rd_specs)
    clamped = params.with_vector(rd_vec, groups=["redirect_defense"], clamp=True)
    for sp in rd_specs:
        assert abs(getattr(clamped, sp.name) - sp.high) < 1e-9

    # JSON save/load roundtrip
    json_path = tmp_path / "hm_params.json"
    clamped.save_json(json_path)
    reloaded = HiveMindParams.load_json(json_path, strict=True)
    assert reloaded.to_dict() == clamped.to_dict()

    # Position-conditioned LinearWeightPolicy responds to GameFeatures
    mod_params = HiveMindParams(ctx_expand_early=1.2, ctx_defend_prod_adv=1.5)
    policy = LinearWeightPolicy(mod_params)
    planets = [
        Planet(1, 1, 100.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 10.0, 200.0, 160.0, 100.0, 24.0),
        Planet(3, 0, 10.0, 280.0, 160.0, 100.0, 24.0),
        Planet(4, 2, 100.0, 400.0, 160.0, 50.0, 18.0),
    ]
    sim = GalconSim(planets, [], allow_redirect=True, use_cpp=True)
    geom = StaticMapGeometry(planets)
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 4]),
        timelines=build_planet_timelines(sim, 1),
        params=mod_params,
        live_ships={1: 100.0},
        my_total_ships=100.0,
        en_total_ships=100.0,
        my_total_prod=100.0,
        en_total_prod=50.0,
    )
    feats = extract_game_features(ctx)
    assert feats.early_game > 0.5
    assert feats.prod_advantage > 0.25
    weights = policy.compute_weights(feats, ["Expand", "Defend"])
    assert weights["Expand"].propose_weight > 1.5
    assert weights["Defend"].propose_weight > 1.3


def test_redirect_defense_cluster_falloff_and_symmetric_enemy_tiedown() -> None:
    # Friendly cluster P1 (nearest), P2 (mid), P3 (far) near an enemy 50-ship fleet
    planets = [
        Planet(1, 1, 50.0, 160.0, 160.0, 50.0, 18.0),
        Planet(2, 1, 50.0, 110.0, 160.0, 50.0, 18.0),
        Planet(3, 1, 50.0, 60.0, 160.0, 50.0, 18.0),
        Planet(4, 2, 50.0, 420.0, 160.0, 100.0, 24.0),
    ]
    en_fl = Fleet(
        id=801,
        owner=2,
        ships=50.0,
        x=205.0,
        y=160.0,
        source=4,
        target=4,
        radius=12.0,
        num_units=10,
        units=[[205.0, 160.0]] * 10,
        unit_headings=[[-1.0, 0.0]] * 10,
    )
    sim = GalconSim(planets, [en_fl], allow_redirect=True, use_cpp=True)
    par = HiveMindParams(
        redir_def_cluster_budget_mult=0.80,
        redir_def_prod_credit=0.0,
        redir_def_neighbor_credit=0.0,
    )
    geom = StaticMapGeometry(planets)
    tunnels = MapTunnels(geom, [1, 2, 3, 4])
    cover = compute_cluster_tie_down(
        sim,
        defender_owner=1,
        attacker_fleets=[en_fl],
        budget_mult=par.redir_def_cluster_budget_mult,
        threat_tau_sec=par.redir_def_threat_tau_sec,
        reaction_sec=par.redir_def_reaction_sec,
        edge_frac=par.redir_def_edge_frac,
        edge_buffer_ships=par.redir_def_edge_buffer_ships,
        prod_credit=par.redir_def_prod_credit,
        neighbor_credit=par.redir_def_neighbor_credit,
        tunnels=tunnels,
    )
    # Nearest planet reserves strictly more than next-nearest, which reserves more than farthest,
    # and total reserved never exceeds budget_mult * fleet_ships (40.0).
    r1 = cover.reserved_by_planet[1]
    r2 = cover.reserved_by_planet[2]
    r3 = cover.reserved_by_planet[3]
    assert r1 > r2 > r3 > 0.0
    assert (r1 + r2 + r3) <= 40.0 + 0.25

    # Verify FloatDefenseMind uses soft reserves (never hard-blocks available_ships when soft_frac=1.0)
    # and penalizes draining the covered cluster in PV ship units!
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=tunnels,
        timelines=build_planet_timelines(sim, 1),
        params=par,
        live_ships={1: 50.0, 2: 50.0, 3: 50.0},
    )
    rd_mind = FloatDefenseMind()
    rd_mind.prepare(ctx)
    assert ctx.redir_def_reserved[1] > ctx.redir_def_reserved[2] > 0.0
    assert ctx.reservations.get(1) == 0.0  # 100% soft reserve by default!
    assert ctx.available_ships(1) == 50.0
    assert ctx.surplus_ships(1) < 50.0
    drain_action = Action.make_send(
        priority=10.0,
        mind="Attack",
        description="drain P1",
        target_id=4,
        legs=[SendLeg(src_id=1, desired_ships=45.0)],
        tags=("attack",),
    )
    op = rd_mind.grade_action(drain_action, ctx)
    assert op is not None and op.delta < 0.0


def test_redirect_stability_soft_penalty_allows_urgent_counter_redirect() -> None:
    planets = [
        Planet(1, 1, 20.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 2, 20.0, 360.0, 160.0, 100.0, 24.0),
        Planet(3, 2, 20.0, 360.0, 80.0, 60.0, 18.0),
    ]
    fl = Fleet(
        id=901,
        owner=1,
        ships=20.0,
        x=220.0,
        y=160.0,
        source=1,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[220.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    sim = GalconSim(planets, [fl], allow_redirect=True, use_cpp=True)
    sim.tick = 10
    geom = StaticMapGeometry(planets)
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # Fleet 901 was redirected 1 tick ago away from P3!
    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 2, 3]),
        timelines=build_planet_timelines(sim, 1),
        fleet_redir_history={901: (9, 3)},
    )
    stab = RedirectStabilityMind()

    # Backtracking to P3 immediately gets a stronger penalty than redirecting to a new target P1
    backtrack_act = Action.make_redirect(
        priority=15.0,
        mind="Redirect",
        description="marginal backtrack",
        target_id=3,
        fleet_ids=[901],
        tags=("redirect_attack",),
    )
    urgent_def_act = Action.make_redirect(
        priority=85.0,
        mind="Defend",
        description="urgent home defense",
        target_id=1,
        fleet_ids=[901],
        tags=("defend", "redirect_defend"),
    )
    op_bt = stab.grade_action(backtrack_act, ctx)
    op_def = stab.grade_action(urgent_def_act, ctx)
    assert op_bt is not None and op_def is not None
    assert op_bt.delta < op_def.delta < 0.0

    # Marginal backtrack is filtered below 0.0, while urgent defense easily breaks through!
    backtrack_act.add_opinion(op_bt)
    urgent_def_act.add_opinion(op_def)
    assert backtrack_act.overall_priority() < 0.0
    assert urgent_def_act.overall_priority() > 50.0


def test_calibrated_obstruction_detour_in_static_geometry() -> None:
    # Clear path vs. planet directly on the corridor vs. planet off to the side
    p_src = Planet(1, 1, 40.0, 60.0, 160.0, 100.0, 22.0)
    p_dst = Planet(2, 0, 5.0, 300.0, 160.0, 80.0, 22.0)
    p_far = Planet(4, 2, 40.0, 180.0, 290.0, 100.0, 22.0)

    geom_clear = StaticMapGeometry([p_src, p_dst, p_far])
    i_s, i_d = geom_clear.id_to_idx[1], geom_clear.id_to_idx[2]
    assert geom_clear.direct_dist[i_s][i_s] == 0.0
    assert geom_clear.direct_dist[i_s][i_d] == geom_clear.direct_dist[i_d][i_s]
    assert geom_clear.avg_congestion_ratio == 0.0
    clear_detour = geom_clear.direct_dist[i_s][i_d] - geom_clear.raw_dist[i_s][i_d]

    p_block_center = Planet(3, 0, 20.0, 180.0, 160.0, 80.0, 24.0)
    p_block_edge = Planet(3, 0, 20.0, 180.0, 178.0, 80.0, 24.0)

    geom_center = StaticMapGeometry([p_src, p_dst, p_block_center, p_far])
    geom_edge = StaticMapGeometry([p_src, p_dst, p_block_edge, p_far])

    d_center = geom_center.direct_dist[geom_center.id_to_idx[1]][geom_center.id_to_idx[2]]
    d_edge = geom_edge.direct_dist[geom_edge.id_to_idx[1]][geom_edge.id_to_idx[2]]
    d_clear = geom_clear.direct_dist[i_s][i_d]
    assert d_center > d_edge > d_clear
    assert (d_center - geom_center.raw_dist[geom_center.id_to_idx[1]][geom_center.id_to_idx[2]]) > clear_detour + 25.0
    assert geom_center.avg_congestion_ratio > 0.0

    # End-to-end physics check: simulate an actual 20-ship fleet flying past p_block_center in GalconSim
    # (10-ship neutral flips right at the 50% median ship arrival of the 20-ship cloud)
    sim = GalconSim(
        [
            Planet(1, 1, 40.0, 60.0, 160.0, 100.0, 22.0),
            Planet(2, 0, 10.0, 300.0, 160.0, 80.0, 22.0),
            Planet(3, 0, 20.0, 180.0, 160.0, 80.0, 24.0),
            Planet(4, 2, 40.0, 180.0, 290.0, 100.0, 22.0),
        ],
        [],
        allow_redirect=True,
        use_cpp=True,
    )
    sim.step({1: [SendOrder(src_id=1, dst_id=2, percent=50)], 2: []})
    for _ in range(100):
        if sim.planets[2].owner == 1:
            break
        sim.step({1: [], 2: []})
    assert sim.planets[2].owner == 1
    actual_dist = float(sim.tick) * float(sim.tick_dt) * float(sim.fleet_speed)
    assert abs(d_center - actual_dist) < 15.0


def test_dual_centrality_outlier_resistance_and_inplay_shift() -> None:
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    base_planets = [
        Planet(1, 1, 50.0, 200.0, 160.0, 100.0, 22.0),  # True center
        Planet(2, 0, 10.0, 100.0, 160.0, 80.0, 18.0),
        Planet(3, 0, 10.0, 300.0, 160.0, 80.0, 18.0),
        Planet(4, 0, 10.0, 200.0, 60.0, 80.0, 18.0),
        Planet(5, 2, 50.0, 200.0, 260.0, 100.0, 22.0),
    ]
    geom_base = StaticMapGeometry(base_planets)
    adv_base = geom_base.static_closeness_adv[1]
    assert adv_base > 0.5

    # Adding an extreme far-away low-prod outlier must NOT collapse P1's median-centered closeness advantage
    with_outlier = base_planets + [Planet(6, 0, 45.0, 1400.0, 1200.0, 15.0, 14.0)]
    geom_out = StaticMapGeometry(with_outlier)
    adv_out = geom_out.static_closeness_adv[1]
    assert adv_out > 0.5
    assert abs(adv_out - adv_base) < 0.6

    # Dynamic in-play centrality: symmetric map where West cluster is active/cheap and East cluster is
    # expensive low-prod neutrals (not in play over 22s horizon) -> P_west beats P_east dynamically!
    planets = [
        Planet(1, 1, 80.0, 120.0, 160.0, 100.0, 22.0),   # My home (West, owned)
        Planet(2, 0, 3.0, 180.0, 160.0, 70.0, 18.0),     # Candidate P_west (near active cluster)
        Planet(3, 0, 3.0, 300.0, 160.0, 70.0, 18.0),     # Candidate P_east (near dead expensive cluster)
        Planet(4, 2, 80.0, 120.0, 230.0, 100.0, 22.0),   # Enemy planet (West, owned/active)
        Planet(5, 0, 45.0, 360.0, 160.0, 15.0, 14.0),    # Expensive low-prod neutral (East, dead)
        Planet(6, 0, 45.0, 360.0, 230.0, 15.0, 14.0),    # Expensive low-prod neutral (East, dead)
    ]
    sim = GalconSim(planets, [], allow_redirect=True, use_cpp=True)
    geom = StaticMapGeometry(planets)
    par = HiveMindParams(center_static_scale=0.0, center_dynamic_scale=1.5, center_inplay_horizon_sec=22.0)
    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 4]),
        timelines=build_planet_timelines(sim, 1),
        params=par,
    )
    cc = CenterControlMind()
    cc.prepare(ctx)
    assert ctx.dynamic_closeness_adv[2] > ctx.dynamic_closeness_adv[3]

    act_w = Action.make_send(priority=10.0, mind="Expand", description="w", target_id=2, legs=[SendLeg(1, 4.0)], tags=("expand",))
    act_e = Action.make_send(priority=10.0, mind="Expand", description="e", target_id=3, legs=[SendLeg(1, 4.0)], tags=("expand",))
    op_w = cc.grade_action(act_w, ctx)
    op_e = cc.grade_action(act_e, ctx)
    dw = op_w.delta if op_w is not None else 0.0
    de = op_e.delta if op_e is not None else 0.0
    assert dw > de


def test_horizon_cluster_control_and_smooth_synergy() -> None:
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # Three neutral candidates:
    # - P2 sits next to cheap high-prod neutrals (P5, P6: 2 ships, 80 prod) -> strong at BOTH T_short and T_long
    # - P3 sits next to expensive high-prod neutrals (P7, P8: 42 ships, 100 prod) -> ~0 at T_short=12s, strong at T_long=45s
    # - P4 is isolated far from everyone -> negative relative to median
    planets = [
        Planet(1, 1, 100.0, 240.0, 310.0, 100.0, 22.0),  # My home (equidistant south)
        Planet(9, 2, 100.0, 240.0, 10.0, 100.0, 22.0),   # Enemy home (equidistant north)
        Planet(2, 0, 5.0, 80.0, 160.0, 60.0, 16.0),      # Candidate: cheap cluster
        Planet(5, 0, 2.0, 60.0, 110.0, 80.0, 18.0),
        Planet(6, 0, 2.0, 60.0, 210.0, 80.0, 18.0),
        Planet(3, 0, 5.0, 400.0, 160.0, 60.0, 16.0),     # Candidate: expensive cluster
        Planet(7, 0, 42.0, 420.0, 110.0, 100.0, 22.0),
        Planet(8, 0, 42.0, 420.0, 210.0, 100.0, 22.0),
        Planet(4, 0, 5.0, 240.0, 160.0, 60.0, 16.0),     # Candidate: isolated middle
    ]
    sim = GalconSim(planets, [], allow_redirect=True, use_cpp=True)
    geom = StaticMapGeometry(planets)
    par = HiveMindParams(cluster_horizon_short_sec=12.0, cluster_horizon_long_sec=45.0)
    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 9]),
        timelines=build_planet_timelines(sim, 1),
        params=par,
    )
    cl = ClusterControlMind()
    cl.prepare(ctx)

    s_cheap, l_cheap, _ = ctx.cluster_metrics[2]
    s_exp, l_exp, _ = ctx.cluster_metrics[3]
    s_iso, l_iso, _ = ctx.cluster_metrics[4]

    # At short horizon T=12s, cheap cluster decisively beats expensive cluster (which can't pay back yet)
    assert s_cheap > s_exp
    # At long horizon T=45s, the expensive 100-prod cluster turns strongly positive vs. isolated P4
    assert l_exp > l_iso + 10.0

    # Friendly synergy falls off smoothly across the old 120u boundary with no cliff discontinuity
    syns: list[float] = []
    for dist_x in (80.0, 115.0, 125.0, 170.0):
        ps = [
            Planet(1, 1, 50.0, 50.0, 160.0, 100.0, 20.0),
            Planet(2, 0, 5.0, 50.0 + dist_x + 40.0, 160.0, 60.0, 16.0),
            Planet(3, 2, 50.0, 450.0, 160.0, 100.0, 20.0),
        ]
        s2 = GalconSim(ps, [], allow_redirect=True, use_cpp=True)
        g2 = StaticMapGeometry(ps)
        c2 = HiveContext(
            sim=s2,
            player=1,
            opp=2,
            tunnels=MapTunnels(g2, [1, 3]),
            timelines=build_planet_timelines(s2, 1),
            params=par,
        )
        cl.prepare(c2)
        syns.append(c2.cluster_metrics[2][2])
    assert syns[0] > syns[1] > syns[2] > syns[3] > 0.0
    # Change across 115->125 (10u) must be small and smooth, not a sharp cliff!
    assert (syns[1] - syns[2]) < 0.25 * syns[1]


def test_evacuate_mind_fires_100pct_harasser_only_when_doomed_and_imminent() -> None:
    # Scenario 1: P2 (20 ships) is about to be hit in ~0.55s by a 50-ship enemy fleet;
    # our only other planet P1 is far away (220u = 5.5s) -> zero backup possible -> 100% evac harasser!
    planets_doomed = [
        Planet(1, 1, 30.0, 40.0, 160.0, 100.0, 22.0),    # Far rear planet (too far to save P2)
        Planet(2, 1, 20.0, 280.0, 160.0, 60.0, 18.0),    # Doomed front planet
        Planet(3, 2, 35.0, 420.0, 100.0, 90.0, 22.0),    # Enemy cluster planet A
        Planet(4, 2, 35.0, 420.0, 220.0, 90.0, 22.0),    # Enemy cluster planet B
    ]
    en_imminent = Fleet(
        id=950,
        owner=2,
        ships=50.0,
        x=316.0,  # ~14u from P2 surface -> 0.35s ETA
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[324.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    default_p = HiveMindParams()
    sim_doomed = GalconSim(planets_doomed, [en_imminent], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(params=default_p, record_trace=True)
    orders = bot.act(sim_doomed, player=1)
    evac_orders = [o for o in orders if isinstance(o, SendOrder) and o.src_id == 2]
    assert len(evac_orders) == 1
    assert evac_orders[0].percent == 100
    assert evac_orders[0].dst_id in (3, 4)  # Fired as Redirects-ON harasser into enemy cluster!
    assert bot.last_decision_trace is not None
    assert any(a.mind_name == "Evacuate" for a in bot.last_decision_trace.chosen)

    # Scenario 2: Same doomed geometry, but enemy fleet is still FAR away (~3.5s) -> wait & collect prod!
    en_far = Fleet(
        id=951,
        owner=2,
        ships=50.0,
        x=445.0,  # ~143u from P2 surface -> ~3.6s ETA
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[445.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim_far = GalconSim(planets_doomed, [en_far], allow_redirect=True, use_cpp=True)
    orders_far = HiveMindBot(params=default_p).act(sim_far, player=1)
    assert not any(isinstance(o, SendOrder) and o.src_id == 2 and o.percent == 100 for o in orders_far)

    # Scenario 3: Backup CAN save P2 (P1 sits right next door with 60 ships, arriving before impact) -> NO evac!
    planets_saveable = [
        Planet(1, 1, 60.0, 220.0, 160.0, 100.0, 22.0),  # Right next to P2 (~12u edge dist = 0.30s!)
        Planet(2, 1, 20.0, 280.0, 160.0, 60.0, 18.0),
        Planet(3, 2, 35.0, 420.0, 160.0, 90.0, 22.0),
    ]
    en_saveable = Fleet(
        id=952,
        owner=2,
        ships=50.0,
        x=335.0,  # ~33u from P2 surface -> ~0.82s ETA (> 0.30s backup ETA from P1)
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[335.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim_save = GalconSim(planets_saveable, [en_saveable], allow_redirect=True, use_cpp=True)
    orders_save = HiveMindBot(params=default_p).act(sim_save, player=1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 2 for o in orders_save)
    assert not any(isinstance(o, SendOrder) and o.src_id == 2 and o.percent == 100 for o in orders_save)

    # Scenario 4: Redirects OFF with fortified enemy planets -> evacuates 100% safely to friendly planet P1!
    sim_noredir = GalconSim(planets_doomed, [en_imminent], allow_redirect=False, use_cpp=True)
    orders_nr = HiveMindBot(params=default_p).act(sim_noredir, player=1)
    evac_nr = [o for o in orders_nr if isinstance(o, SendOrder) and o.src_id == 2]
    assert len(evac_nr) == 1
    assert evac_nr[0].percent == 100
    assert evac_nr[0].dst_id == 1

    # Scenario 5: Very last planet alive must NOT evacuate (avoid stalling out lost games!)
    planets_last = [
        Planet(2, 1, 22.0, 180.0, 160.0, 80.0, 20.0),
        Planet(3, 2, 35.0, 360.0, 160.0, 90.0, 22.0),
    ]
    en_last = Fleet(
        id=953,
        owner=2,
        ships=55.0,
        x=218.0,  # ~14u from P2 surface -> 0.35s ETA
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[218.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim_last = GalconSim(planets_last, [en_last], allow_redirect=True, use_cpp=True)
    orders_last = HiveMindBot(params=default_p).act(sim_last, player=1)
    assert not any(isinstance(o, SendOrder) and o.src_id == 2 and o.percent == 100 for o in orders_last)

    # Scenario 7: Doomed planet embedded inside OUR OWN cluster (closer to friendly P1 than enemy P3)
    # must NOT evacuate by default, avoiding handing an undamaged fortress inside our core cluster!
    planets_own_cluster = [
        Planet(1, 1, 10.0, 80.0, 160.0, 100.0, 22.0),   # Friendly neighbor 50u away (too few ships to save P2)
        Planet(2, 1, 20.0, 170.0, 160.0, 80.0, 18.0),   # Doomed planet inside our cluster (d_my=50 << d_en=210)
        Planet(3, 2, 40.0, 420.0, 160.0, 100.0, 22.0),  # Enemy planet far away
    ]
    en_own = Fleet(
        id=955,
        owner=2,
        ships=50.0,
        x=206.0,  # 0.35s ETA on P2
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[206.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim_own = GalconSim(planets_own_cluster, [en_own], allow_redirect=True, use_cpp=True)
    orders_own = HiveMindBot(params=default_p).act(sim_own, player=1)
    assert not any(isinstance(o, SendOrder) and o.src_id == 2 and o.percent == 100 for o in orders_own)

    # Scenario 6: JIT-defended planet (DefendMind reserves nearby P1 for JIT launch) must NEVER be evacuated!
    planets_jit = [
        Planet(1, 1, 65.0, 220.0, 160.0, 100.0, 22.0),  # 0.30s away from P2; enough spare ships for JIT save
        Planet(2, 1, 20.0, 280.0, 160.0, 60.0, 18.0),
        Planet(3, 2, 35.0, 420.0, 160.0, 90.0, 22.0),
    ]
    # Enemy arrives in 1.15s -> (1.15 - 0.30) = 0.85s > defend_jit_window_sec (0.65s) -> DefendMind JIT-reserves P1!
    en_jit = Fleet(
        id=954,
        owner=2,
        ships=50.0,
        x=348.0,  # ~46u from P2 surface -> 1.15s ETA
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[348.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    # Even with a wide evac_trigger_eta_sec=1.5s, EvacuateMind respects ctx.jit_defended_ids!
    sim_jit = GalconSim(planets_jit, [en_jit], allow_redirect=True, use_cpp=True)
    bot_jit = HiveMindBot(params=HiveMindParams(evac_trigger_eta_sec=1.50), record_trace=True)
    orders_jit = bot_jit.act(sim_jit, player=1)
    assert not any(isinstance(o, SendOrder) and o.src_id == 2 and o.percent == 100 for o in orders_jit)


def test_snipe_mind_split_second_planet_and_fleet_snipe() -> None:
    # Enemy 32-ship fleet lands on 28-ship neutral P2 in 1.00s (leaving ~4 enemy ships).
    # Our planet P1's *leading edge* lands at ~1.30s (+0.30s post-capture) -> SnipeMind sends ~7 ships to steal P2!
    planets = [
        Planet(1, 1, 50.0, 114.0, 160.0, 100.0, 22.0),  # Leading edge of 7-ship launch arrives at ~1.30s (> 1.12s)!
        Planet(2, 0, 28.0, 240.0, 160.0, 90.0, 20.0),   # High-cost neutral
        Planet(3, 2, 40.0, 420.0, 160.0, 100.0, 22.0),
    ]
    en_cap = Fleet(
        id=960,
        owner=2,
        ships=32.0,
        x=304.0,  # dist to P2 surface = 64 - 20 - 4 = 40u -> 1.00s ETA
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[304.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [en_cap], allow_redirect=True, use_cpp=True)
    bot = HiveMindBot(params=HiveMindParams(), record_trace=True)
    orders = bot.act(sim, player=1)
    snipe_sends = [o for o in orders if isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 2]
    assert len(snipe_sends) == 1
    # Should send a small snipe (~7 ships = ~14%), NOT pay the full 29-ship neutral cost (~58%)!
    assert snipe_sends[0].percent <= 25
    assert bot.last_decision_trace is not None
    assert any(a.mind_name == "Snipe" for a in bot.last_decision_trace.chosen)

    # Fleet-redirect snipe: our planet is far away, but a nearby 10-ship friendly fleet heading toward
    # fortified enemy P3 can redirect onto P2 and land +0.30s after the enemy pays 28 ships!
    planets_fl = [
        Planet(1, 1, 20.0, 20.0, 160.0, 100.0, 22.0),   # Far away (>4s)
        Planet(2, 0, 28.0, 240.0, 160.0, 90.0, 20.0),
        Planet(3, 2, 60.0, 420.0, 160.0, 100.0, 22.0),
    ]
    my_fl = Fleet(
        id=961,
        owner=1,
        ships=10.0,
        x=158.0,  # leading-edge ETA ~1.27s (+0.25s after enemy flip!)
        y=160.0,
        source=1,
        target=3,
        radius=4.0,
        num_units=1,
        units=[[164.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    sim_fl = GalconSim(planets_fl, [en_cap, my_fl], allow_redirect=True, use_cpp=True)
    bot_fl = HiveMindBot(params=HiveMindParams(), record_trace=True)
    orders_fl = bot_fl.act(sim_fl, player=1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 961 and o.dst_id == 2 for o in orders_fl)


def test_snipe_mind_jit_wait_and_blocks_premature_expand() -> None:
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # Enemy lands on 30-ship neutral P2 in 2.20s, while our P1 is only 1.10s away (1.10s too early!)
    planets = [
        Planet(1, 1, 50.0, 146.0, 160.0, 100.0, 22.0),  # edge dist to P2 = 94 - 22 - 20 - 8 = 44u -> 1.10s
        Planet(2, 0, 30.0, 240.0, 160.0, 90.0, 20.0),
        Planet(3, 2, 40.0, 440.0, 160.0, 100.0, 22.0),
    ]
    en_cap = Fleet(
        id=962,
        owner=2,
        ships=34.0,
        x=352.0,  # dist to P2 surface = 112 - 20 - 4 = 88u -> 2.20s ETA
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[352.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [en_cap], allow_redirect=True, use_cpp=True)
    geom = StaticMapGeometry(planets)
    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 3]),
        timelines=build_planet_timelines(sim, 1),
        live_ships={1: 50.0},
    )
    sm = SnipeMind()
    sm.prepare(ctx)
    # Must record snipe opportunity and hold a JIT snipe reserve on P1 (instead of firing early!)
    assert 2 in ctx.snipe_targets
    assert ctx.snipe_reserved.get(1, 0.0) > 4.0
    assert not any(a.has_tag("snipe") and a.target_id == 2 for a in sm.suggest_actions(ctx))

    # Must penalize premature full-cost Expand on P2 so we let the enemy pay 30 ships first!
    premature_exp = Action.make_send(
        priority=16.0,
        mind="Expand",
        description="premature expand P2",
        target_id=2,
        legs=[SendLeg(1, 31.0)],
        tags=("expand",),
    )
    op = sm.grade_action(premature_exp, ctx)
    assert op is not None and op.delta < -10.0


def test_snipe_mind_last_second_anti_snipe_leading_edge() -> None:
    # Neutral P2 (22 ships) at x=240, r=18. Enemy P3 (weak, emptied to 3 ships!) at x=360.
    # Our 25-ship fleet approaches P2 while an enemy 18-ship snipe fleet trails right behind us!
    planets = [
        Planet(1, 1, 40.0, 40.0, 160.0, 100.0, 22.0),
        Planet(2, 0, 22.0, 240.0, 160.0, 80.0, 18.0),
        Planet(3, 2, 3.0, 360.0, 160.0, 100.0, 22.0),  # Weak snipe source!
    ]
    # Case 1: Still FAR away (front_eta = 2.40s > trigger) -> hold the bait, do NOT peel off early!
    my_far = Fleet(
        id=970,
        owner=1,
        ships=25.0,
        x=122.0,  # dist to P2 surface = 118 - 18 - 4 = 96u -> 2.40s ETA
        y=160.0,
        source=1,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[122.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    en_far = Fleet(
        id=971,
        owner=2,
        ships=18.0,
        x=370.0,  # dist to P2 surface = 130 - 18 - 4 = 108u -> 2.70s ETA
        y=160.0,
        source=3,
        target=2,
        radius=4.0,
        num_units=1,
        units=[[370.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    default_p = HiveMindParams()
    sim_far = GalconSim(planets, [my_far, en_far], allow_redirect=True, use_cpp=True)
    orders_far = HiveMindBot(params=default_p).act(sim_far, player=1)
    assert not any(isinstance(o, RedirOrder) and o.fleet_id == 970 for o in orders_far)

    # Case 2: Centroid is at 1.40s (outside default 1.05s trigger), BUT leading physical unit is at 0.45s!
    # Leading-edge anti-snipe must catch it in time and counter-punch the enemy's weak snipe source P3!
    my_lead = Fleet(
        id=972,
        owner=1,
        ships=25.0,
        x=162.0,  # centroid dist = 56u -> 1.40s
        y=160.0,
        source=1,
        target=2,
        radius=5.0,
        num_units=2,
        units=[[124.0, 160.0], [200.0, 160.0]],  # Leading unit at x=200 -> dist=18u -> 0.45s front_eta!
        unit_headings=[[1.0, 0.0], [1.0, 0.0]],
    )
    en_close = Fleet(
        id=973,
        owner=2,
        ships=18.0,
        x=326.0,  # dist = 64u -> 1.60s ETA (right behind us to snipe!)
        y=160.0,
        source=3,
        target=2,
        radius=4.0,
        num_units=1,
        units=[[326.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim_close = GalconSim(planets, [my_lead, en_close], allow_redirect=True, use_cpp=True)
    bot_close = HiveMindBot(params=default_p, record_trace=True)
    orders_close = bot_close.act(sim_close, player=1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 972 and o.dst_id == 3 for o in orders_close)
    assert bot_close.last_decision_trace is not None
    assert any(a.mind_name == "Snipe" and a.has_tag("anti_snipe") for a in bot_close.last_decision_trace.chosen)


def test_surrender_mind_passes_all_planets_disables_evac_and_crashes_fleets_into_neutral() -> None:
    # Hopeless blowout at tick 50: we have 2 weak planets (15 ships total, 60 prod) + 12-ship fleet
    # vs enemy 200 ships & 300 prod. Neutral P5 (8 ships) would flip if hit; Neutral P6 (35 ships, 90 prod)
    # cleanly absorbs our 12-ship fleet without flipping!
    planets = [
        Planet(1, 1, 7.0, 60.0, 160.0, 30.0, 14.0),
        Planet(2, 1, 8.0, 260.0, 160.0, 30.0, 14.0),   # Even under imminent attack, Evacuate must stay OFF!
        Planet(3, 2, 100.0, 400.0, 100.0, 150.0, 24.0),
        Planet(4, 2, 100.0, 400.0, 220.0, 150.0, 24.0),
        Planet(5, 0, 8.0, 160.0, 120.0, 80.0, 18.0),   # Too weak: 12-ship fleet would capture it!
        Planet(6, 0, 35.0, 180.0, 220.0, 90.0, 20.0),  # Absorbs 12-ship fleet cleanly without capturing!
    ]
    my_fl = Fleet(
        id=980,
        owner=1,
        ships=12.0,
        x=150.0,
        y=160.0,
        source=1,
        target=3,
        radius=4.0,
        num_units=1,
        units=[[150.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    en_kill = Fleet(
        id=981,
        owner=2,
        ships=40.0,
        x=290.0,  # 0.30s ETA on P2
        y=160.0,
        source=3,
        target=2,
        radius=5.0,
        num_units=1,
        units=[[290.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [my_fl, en_kill], allow_redirect=True, use_cpp=True)
    sim.tick = 50
    bot = HiveMindBot(record_trace=True)
    orders = bot.act(sim, player=1)

    # All planets must pass (zero SendOrders — EvacuateMind is disabled!)
    assert not any(isinstance(o, SendOrder) for o in orders)
    # Existing 12-ship fleet must crash into absorbing neutral P6 (NOT P5 which it would capture!)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 980 and o.dst_id == 6 for o in orders)
    assert bot.last_decision_trace is not None
    assert any(a.mind_name == "Surrender" for a in bot.last_decision_trace.chosen)


def test_surrender_mind_prefers_nearest_absorbing_enemy_over_distant_neutral() -> None:
    # Enemy planet P3 (50 ships) is right next to our 8-ship fleet, while the only absorbing
    # neutral P6 (40 ships) is across the map — SurrenderMind must crash into P3, not stall!
    planets = [
        Planet(1, 1, 5.0, 40.0, 160.0, 20.0, 14.0),
        Planet(3, 2, 50.0, 175.0, 160.0, 100.0, 20.0),   # Nearest absorbing (enemy, 35u away)
        Planet(4, 2, 80.0, 300.0, 100.0, 100.0, 22.0),
        Planet(5, 2, 4.0, 130.0, 130.0, 40.0, 14.0),     # Weak enemy (would flip if hit by 8s!)
        Planet(6, 0, 40.0, 440.0, 160.0, 90.0, 20.0),    # Distant neutral (300u away)
    ]
    my_fl = Fleet(
        id=982,
        owner=1,
        ships=8.0,
        x=120.0,
        y=160.0,
        source=1,
        target=1,
        radius=4.0,
        num_units=1,
        units=[[120.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    sim = GalconSim(planets, [my_fl], allow_redirect=True, use_cpp=True)
    sim.tick = 50
    bot = HiveMindBot(record_trace=True)
    orders = bot.act(sim, player=1)

    assert not any(isinstance(o, SendOrder) for o in orders)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 982 and o.dst_id == 3 for o in orders)


def test_surrender_mind_splits_multi_fleet_crash_across_enemy_planets_without_flipping() -> None:
    # Zero neutrals left: enemy owns P3 (8s, nearest) and P4 (40s, farther).
    # Two 6-ship friendly fleets must split across P3 and P4 instead of both hitting P3 and flipping it.
    planets = [
        Planet(3, 2, 8.0, 170.0, 160.0, 20.0, 16.0),
        Planet(4, 2, 40.0, 260.0, 160.0, 100.0, 22.0),
        Planet(5, 2, 100.0, 400.0, 160.0, 100.0, 24.0),
    ]
    fl1 = Fleet(
        id=985,
        owner=1,
        ships=6.0,
        x=100.0,
        y=150.0,
        source=3,
        target=5,
        radius=4.0,
        num_units=1,
        units=[[100.0, 150.0]],
        unit_headings=[[1.0, 0.0]],
    )
    fl2 = Fleet(
        id=986,
        owner=1,
        ships=6.0,
        x=100.0,
        y=170.0,
        source=3,
        target=5,
        radius=4.0,
        num_units=1,
        units=[[100.0, 170.0]],
        unit_headings=[[1.0, 0.0]],
    )
    sim = GalconSim(planets, [fl1, fl2], allow_redirect=True, use_cpp=True)
    sim.tick = 60
    bot = HiveMindBot(record_trace=True)
    orders0 = bot.act(sim, player=1)
    redirs = {o.fleet_id: o.dst_id for o in orders0 if isinstance(o, RedirOrder)}
    assert len(redirs) == 1, f"Under 1-move-per-tick, T0 redirects 1 fleet to one target: {orders0}"
    sim.step({1: orders0, 2: []})
    orders1 = bot.act(sim, player=1)
    for o in orders1:
        if isinstance(o, RedirOrder):
            redirs[o.fleet_id] = o.dst_id
    assert set(redirs.keys()) == {985, 986}
    assert set(redirs.values()) == {3, 4}


def test_surrender_mind_caps_redirects_without_infinite_loop_when_enemy_drains_targets() -> None:
    # Enemy owns all planets and adversarially drains whichever planet fl#990 targets down to 2 ships
    # while refilling the other enemy planets to 25 ships. SurrenderMind must cap redirects and finish!
    planets = [
        Planet(2, 2, 25.0, 120.0, 80.0, 50.0, 18.0),
        Planet(3, 2, 25.0, 360.0, 80.0, 50.0, 18.0),
        Planet(4, 2, 25.0, 240.0, 260.0, 50.0, 18.0),
    ]
    fl = Fleet(
        id=990,
        owner=1,
        ships=6.0,
        x=240.0,
        y=160.0,
        source=2,
        target=2,
        radius=4.0,
        num_units=1,
        units=[[240.0, 160.0]],
        unit_headings=[[0.0, -1.0]],
    )
    sim = GalconSim(planets, [fl], allow_redirect=True, use_cpp=True)
    sim.tick = 40
    bot = HiveMindBot(record_trace=False)

    total_redirs = 0
    for _ in range(25):
        if sim.done or 990 not in sim.fleets:
            break
        cur_tgt = sim.fleets[990].target
        for pid, p in sim.planets.items():
            p.ships = 2.0 if pid == cur_tgt else 25.0
        orders = bot.act(sim, player=1)
        total_redirs += sum(1 for o in orders if isinstance(o, RedirOrder) and o.fleet_id == 990)
        sim.step({1: orders, 2: []})

    assert total_redirs <= SurrenderMind._MAX_CRASH_REDIRECTS_PER_FLEET
    # Under the 3.0s single-planet-owner rule, the match ends at 3.0s (winner=2) even if fl#990 is still flying.
    assert sim.done or 990 not in sim.fleets
    if sim.done:
        assert sim.winner() == 2


def test_surrender_mind_is_fixed_unweighted_and_excluded_from_optimizer_vectors() -> None:
    from galcon_bot_arena.bots.hivemind.params import FIXED_MIND_NAMES, MIND_NAMES, MindWeights

    # 1. Surrender has no weight entry and none of its settings appear in optimizer param_specs/vectors.
    assert "Surrender" in FIXED_MIND_NAMES
    assert "Surrender" not in MIND_NAMES
    specs = HiveMindParams.param_specs()
    assert all(sp.group != "surrender" and not sp.name.startswith("surrender_") for sp in specs)
    assert HiveMindParams.param_specs(groups=["surrender"]) == []

    # Even zeroing the entire optimizer vector cannot disable or alter SurrenderMind thresholds.
    base = HiveMindParams()
    zeroed = base.with_vector([0.0] * len(specs), clamp=True)
    assert zeroed.surrender_enabled == base.surrender_enabled == 1.0
    assert zeroed.surrender_min_sec == base.surrender_min_sec
    assert zeroed.surrender_min_enemy_ships == base.surrender_min_enemy_ships
    assert zeroed.surrender_ship_ratio == base.surrender_ship_ratio
    assert zeroed.surrender_prod_ratio == base.surrender_prod_ratio

    # 2. Even a hostile MindWeightPolicy attempting to zero out "Surrender" cannot silence it.
    class ZeroSurrenderPolicy:
        def compute_weights(self, features, mind_names):
            assert "Surrender" not in mind_names
            out = {name: MindWeights(propose_weight=1.0, grade_weight=1.0) for name in mind_names}
            out["Surrender"] = MindWeights(propose_weight=0.0, grade_weight=0.0)
            return out

    planets = [
        Planet(1, 1, 5.0, 40.0, 160.0, 20.0, 14.0),
        Planet(3, 2, 60.0, 180.0, 160.0, 120.0, 20.0),
        Planet(4, 2, 80.0, 320.0, 160.0, 120.0, 22.0),
    ]
    my_fl = Fleet(
        id=991,
        owner=1,
        ships=6.0,
        x=110.0,
        y=160.0,
        source=1,
        target=1,
        radius=4.0,
        num_units=1,
        units=[[110.0, 160.0]],
        unit_headings=[[1.0, 0.0]],
    )
    sim = GalconSim(planets, [my_fl], allow_redirect=True, use_cpp=True)
    sim.tick = 50
    bot = HiveMindBot(weight_policy=ZeroSurrenderPolicy(), record_trace=True)
    orders = bot.act(sim, player=1)

    assert not any(isinstance(o, SendOrder) for o in orders)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 991 and o.dst_id == 3 for o in orders)
    assert bot.last_decision_trace is not None
    assert "Surrender" not in bot.last_decision_trace.mind_weights


def test_asymmetric_and_fleet_size_aware_tunnels() -> None:
    # Obstacle P3 sits near P2 (t=0.80 from P1->P2, t=0.20 from P2->P1)
    p1 = Planet(1, 1, 100.0, 40.0, 160.0, 100.0, 22.0)
    p2 = Planet(2, 2, 100.0, 320.0, 160.0, 100.0, 22.0)
    p3_near_dst = Planet(3, 0, 20.0, 264.0, 160.0, 80.0, 22.0)  # t = (264-40)/280 = 0.80
    geom = StaticMapGeometry([p1, p2, p3_near_dst])
    tunnels = MapTunnels(geom, tunnelable_ids=[1, 2])

    # Directed asymmetry: obstacle close to destination hurts strictly more than close to source!
    d_12 = tunnels.direct_dist(1, 2)
    d_21 = tunnels.direct_dist(2, 1)
    assert d_12 > d_21 + 5.0
    assert tunnels.dist(1, 2) > tunnels.dist(2, 1) + 5.0

    # Clear flight size-awareness: 1 ship has 0 lag; 100 ships has larger lag on small r=14 than large r=28
    g_small = StaticMapGeometry([Planet(1, 1, 100.0, 40.0, 160.0, 20.0, 14.0), Planet(2, 2, 100.0, 260.0, 160.0, 80.0, 22.0)])
    g_large = StaticMapGeometry([Planet(1, 1, 100.0, 40.0, 160.0, 100.0, 28.0), Planet(2, 2, 100.0, 260.0, 160.0, 80.0, 22.0)])
    assert abs(g_small.fleet_direct_dist(1, 2, 1.0) - g_small.raw_dist[0][1]) < 1e-9
    lag_small_100 = g_small.fleet_direct_dist(1, 2, 100.0) - g_small.raw_dist[0][1]
    lag_large_100 = g_large.fleet_direct_dist(1, 2, 100.0) - g_large.raw_dist[0][1]
    assert lag_small_100 > lag_large_100 > 4.0

    # Wide-flank obstacle (b = 1.25 * R_phys): 1 ship clears it with 0 detour; 100 ships still clip it!
    r_obs = 22.0
    b_flank = 1.25 * (r_obs + 4.0)
    g_flank = StaticMapGeometry([
        Planet(1, 1, 100.0, 40.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 100.0, 320.0, 160.0, 100.0, 22.0),
        Planet(3, 0, 20.0, 180.0, 160.0 + b_flank, 80.0, r_obs),
    ])
    g_no_flank = StaticMapGeometry([
        Planet(1, 1, 100.0, 40.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 100.0, 320.0, 160.0, 100.0, 22.0),
    ])
    det_1 = g_flank.fleet_direct_dist(1, 2, 1.0) - g_no_flank.fleet_direct_dist(1, 2, 1.0)
    det_100 = g_flank.fleet_direct_dist(1, 2, 100.0) - g_no_flank.fleet_direct_dist(1, 2, 100.0)
    assert det_1 < 1e-6
    assert det_100 > 5.0


def test_planet_timeline_bell_flux_and_obstacle_eta() -> None:
    p1 = Planet(1, 1, 50.0, 60.0, 160.0, 100.0, 24.0)
    p2 = Planet(2, 2, 50.0, 380.0, 160.0, 100.0, 24.0)
    p_obs = Planet(3, 0, 50.0, 200.0, 160.0, 80.0, 22.0)

    fl_cloud = Fleet(
        id=501,
        owner=2,
        ships=60.0,
        x=300.0,
        y=160.0,
        source=2,
        target=1,
        radius=30.0,
        num_units=31,
    )
    sim_clr = GalconSim([p1, p2], [fl_cloud], allow_redirect=True, use_cpp=True)
    sim_blk = GalconSim([p1, p2, p_obs], [fl_cloud], allow_redirect=True, use_cpp=True)

    tl_clr = build_planet_timelines(sim_clr, player=1)[1]
    tl_blk = build_planet_timelines(sim_blk, player=1)[1]

    # Multi-unit cloud splits into 5 bell-weighted arrival slices (peaked in the middle!)
    assert len(tl_clr.arrivals) == 5
    assert abs(sum(ev.ships for ev in tl_clr.arrivals) - 60.0) < 1e-6
    assert tl_clr.arrivals[2].ships > tl_clr.arrivals[1].ships > tl_clr.arrivals[0].ships
    assert tl_clr.arrivals[0].eta < tl_clr.arrivals[2].eta < tl_clr.arrivals[4].eta
    assert len(tl_clr.hold_trace) == 5

    # Blocking obstacle shifts median arrival later and stretches the tail asymmetrically!
    assert tl_blk.arrivals[2].eta > tl_clr.arrivals[2].eta + 0.4
    tail_clr = tl_clr.arrivals[4].eta - tl_clr.arrivals[2].eta
    tail_blk = tl_blk.arrivals[4].eta - tl_blk.arrivals[2].eta
    assert tail_blk > tail_clr + 0.5


def test_defend_mind_barely_surviving_buffer_and_tapping_soft_cover() -> None:
    from galcon_bot_arena.bots.hivemind import DefendMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # Case A: P1 (10 ships, prod=0) faces 9.5 enemy ships (max_deficit==0, min_friendly=0.5 < survival_buffer=1.5).
    # Helper P2 (30 ships) has ships locked in FloatDefenseMind soft cover due to nearby enemy fleet fl_feint.
    # DefendMind MUST flag P1 as threatened AND tap P2's soft cluster cover to save P1!
    planets = [
        Planet(1, 1, 10.0, 140.0, 160.0, 0.0, 16.0),
        Planet(2, 1, 20.0, 80.0, 160.0, 50.0, 16.0),
        Planet(3, 2, 50.0, 420.0, 160.0, 100.0, 24.0),
    ]
    fl_bare = Fleet(
        id=601,
        owner=2,
        ships=9.5,
        x=218.0,  # ~1.40s ETA to P1; P2 -> P1 is ~0.55s (inside JIT window if no redirect, or immediate with allow_redirect=False)
        y=160.0,
        source=3,
        target=1,
        radius=1.0,
        num_units=1,
    )
    fl_feint = Fleet(
        id=602,
        owner=2,
        ships=40.0,
        x=115.0,
        y=220.0,
        source=3,
        target=3,  # Triggers FloatDefenseMind soft cover on P2!
        radius=1.0,
        num_units=1,
    )
    sim = GalconSim(planets, [fl_bare, fl_feint], allow_redirect=True, use_cpp=True)
    geom = StaticMapGeometry(planets)
    # Test tapping soft cluster cover even when a partial hard fraction is configured
    params = HiveMindParams(defend_jit_window_sec=1.5, redir_def_cluster_budget_mult=1.2, redir_def_soft_frac=0.05)
    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 2, 3]),
        timelines=build_planet_timelines(sim, 1),
        params=params,
        live_ships={1: 10.0, 2: 20.0, 3: 50.0},
    )
    dm = DefendMind()
    rd = FloatDefenseMind()
    dm.prepare(ctx)
    rd.prepare(ctx)

    # Barely-surviving P1 (0.5 ships left < 1.5 buffer) MUST be flagged threatened
    assert 1 in ctx.threatened_ids
    # FloatDefenseMind reserved almost all of P2
    assert ctx.redir_def_reserved.get(2, 0.0) > 10.0
    assert ctx.available_ships(2) < 5.0
    assert ctx.available_ships_for_defense(2) > 15.0

    # DefendMind taps P2's soft cover to reinforce barely-surviving P1!
    acts = dm.suggest_actions(ctx)
    def_sends = [a for a in acts if a.action_type == "send" and a.target_id == 1]
    assert def_sends, "DefendMind must back up barely-surviving planet using soft cluster reserves"
    assert any(lg.src_id == 2 and lg.tap_soft_reserves for lg in def_sends[0].send_legs)


def test_defend_mind_multi_wave_pv_pricing_and_soft_payback() -> None:
    from galcon_bot_arena.bots.hivemind import DefendMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # 1. Multi-wave defense: P1 (10 ships, prod=0) faces wave 1 (14s at ~1.5s) and wave 2 (20s at ~4.0s).
    # Close helper P2 (10 ships, eta ~0.8s) covers wave 1; rear helper P3 (25 ships, eta ~2.8s > 1.5s, < 4.0s)
    # covers wave 2 -> planet IS savable across waves!
    planets = [
        Planet(1, 1, 10.0, 220.0, 160.0, 0.0, 16.0),
        Planet(2, 1, 10.0, 148.0, 160.0, 50.0, 16.0),  # ~0.7s to P1
        Planet(3, 1, 25.0, 60.0, 160.0, 50.0, 16.0),   # ~2.9s to P1 (misses wave 1, beats wave 2!)
        Planet(4, 2, 50.0, 440.0, 160.0, 100.0, 24.0),
    ]
    fl_w1 = Fleet(id=701, owner=2, ships=14.0, x=302.0, y=160.0, source=4, target=1, radius=1.0, num_units=1)  # 1.5s
    fl_w2 = Fleet(id=702, owner=2, ships=20.0, x=402.0, y=160.0, source=4, target=1, radius=1.0, num_units=1)  # 4.0s
    sim = GalconSim(planets, [fl_w1, fl_w2], allow_redirect=False, use_cpp=True)
    geom = StaticMapGeometry(planets)
    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim, 1),
        live_ships={1: 10.0, 2: 10.0, 3: 25.0, 4: 50.0},
    )
    dm = DefendMind()
    dm.prepare(ctx)
    acts = dm.suggest_actions(ctx)
    def_sends = [a for a in acts if a.action_type == "send" and a.target_id == 1]
    assert def_sends, "Multi-wave DefendMind must save P1 using close P2 (wave 1) + rear P3 (wave 2)"
    src_ids = {lg.src_id for lg in def_sends[0].send_legs}
    assert src_ids == {2, 3}
    # Single-type actions only (never mixes send legs and fleet redirects)
    for a in acts:
        assert not (a.send_legs and a.fleet_ids)

    # 2. Discounted future-production PV pricing: high-prod planet >> low-prod planet, and early >> end-of-round!
    p_hi = Planet(1, 1, 5.0, 200.0, 100.0, 100.0, 24.0)
    p_lo = Planet(2, 1, 5.0, 200.0, 220.0, 15.0, 12.0)
    p_hp = Planet(3, 1, 60.0, 110.0, 160.0, 50.0, 16.0)
    p_en = Planet(4, 2, 50.0, 420.0, 160.0, 100.0, 24.0)
    f_hi = Fleet(id=711, owner=2, ships=20.0, x=320.0, y=100.0, source=4, target=1, radius=1.0, num_units=1)
    f_lo = Fleet(id=712, owner=2, ships=20.0, x=320.0, y=220.0, source=4, target=2, radius=1.0, num_units=1)

    sim_early = GalconSim([p_hi, p_lo, p_hp, p_en], [f_hi, f_lo], allow_redirect=False, use_cpp=True)
    sim_early.tick = 10
    ctx_e = HiveContext(
        sim=sim_early, player=1, opp=2,
        tunnels=MapTunnels(StaticMapGeometry([p_hi, p_lo, p_hp, p_en]), [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim_early, 1),
        live_ships={1: 5.0, 2: 5.0, 3: 60.0, 4: 50.0},
    )
    dm_e = DefendMind()
    dm_e.prepare(ctx_e)
    acts_e = {a.target_id: a.initial_priority for a in dm_e.suggest_actions(ctx_e)}
    assert acts_e[1] > acts_e[2] + 25.0  # prod=100 worth far more than prod=15!

    # Grade reinforce bonus is also proportional to PV (not flat +10!)
    op_hi = dm_e.grade_action(
        Action.make_send(priority=10.0, mind="FeedFront", description="r", target_id=1, legs=[SendLeg(3, 15.0)]),
        ctx_e,
    )
    op_lo = dm_e.grade_action(
        Action.make_send(priority=10.0, mind="FeedFront", description="r", target_id=2, legs=[SendLeg(3, 15.0)]),
        ctx_e,
    )
    assert op_hi is not None and op_lo is not None and op_hi.delta > op_lo.delta + 10.0

    # Near round end (2s remaining), PV shrinks sharply so priority drops!
    sim_late = GalconSim([p_hi, p_lo, p_hp, p_en], [f_hi, f_lo], allow_redirect=False, use_cpp=True)
    sim_late.tick = sim_late.max_ticks - 8
    ctx_l = HiveContext(
        sim=sim_late, player=1, opp=2,
        tunnels=MapTunnels(StaticMapGeometry([p_hi, p_lo, p_hp, p_en]), [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim_late, 1),
        live_ships={1: 5.0, 2: 5.0, 3: 60.0, 4: 50.0},
    )
    dm_l = DefendMind()
    dm_l.prepare(ctx_l)
    acts_l = {a.target_id: a.initial_priority for a in dm_l.suggest_actions(ctx_l)}
    assert acts_e[1] > acts_l[1] + 20.0

    # 3. Soft-reserve payback exception in grade_action: expanding from threatened P1 to a cheap nearby high-prod
    # neutral P5 that pays back net positive ships BEFORE the enemy arrives incurs less penalty than a bad drain!
    p_src = Planet(1, 1, 30.0, 100.0, 160.0, 100.0, 24.0)
    p_pay = Planet(5, 0, 2.0, 156.0, 160.0, 100.0, 20.0)   # 0.05s away, pays back >10 ships before enemy arrives in 7s!
    p_bad = Planet(6, 0, 25.0, 300.0, 260.0, 15.0, 12.0)   # Far & expensive, zero payback before enemy arrives
    p_en2 = Planet(4, 2, 50.0, 420.0, 160.0, 100.0, 24.0)
    fl_far = Fleet(id=721, owner=2, ships=45.0, x=410.0, y=160.0, source=4, target=1, radius=1.0, num_units=1)  # ~7s ETA
    sim_pb = GalconSim([p_src, p_pay, p_bad, p_en2], [fl_far], allow_redirect=False, use_cpp=True)
    ctx_pb = HiveContext(
        sim=sim_pb, player=1, opp=2,
        tunnels=MapTunnels(StaticMapGeometry([p_src, p_pay, p_bad, p_en2]), [1, 4]),
        timelines=build_planet_timelines(sim_pb, 1),
        live_ships={1: 30.0, 4: 50.0},
    )
    dm_pb = DefendMind()
    dm_pb.prepare(ctx_pb)
    op_pay = dm_pb.grade_action(
        Action.make_send(priority=15.0, mind="Expand", description="pb", target_id=5, legs=[SendLeg(1, 5.0)]),
        ctx_pb,
    )
    op_bad = dm_pb.grade_action(
        Action.make_send(priority=15.0, mind="Expand", description="no", target_id=6, legs=[SendLeg(1, 5.0)]),
        ctx_pb,
    )
    pen_pay = op_pay.delta if op_pay is not None else 0.0
    pen_bad = op_bad.delta if op_bad is not None else 0.0
    assert pen_pay > pen_bad + 2.0  # Payback pickup is penalized strictly less (or zero)!


def test_redirect_defense_mind_multi_fleet_budget_turn_friendly_fleets_and_reposition() -> None:
    from galcon_bot_arena.bots.hivemind import DefendMind, FloatDefenseMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.tunnels import fleet_redirect_turn_time

    # 1. Multi-small-fleet aggregation (4 x 8-ship enemy fleets = 32 ships, NO 14-ship blind spot!)
    #    + Connected-component budget cap (never exceeds budget_mult * 32 across 3 equidistant planets!)
    planets = [
        Planet(1, 1, 40.0, 150.0, 110.0, 100.0, 22.0),
        Planet(2, 1, 40.0, 150.0, 210.0, 20.0, 14.0),
        Planet(3, 1, 40.0, 250.0, 160.0, 20.0, 14.0),
        Planet(4, 2, 50.0, 440.0, 160.0, 100.0, 24.0),
    ]
    small_fleets = [
        Fleet(id=810 + i, owner=2, ships=8.0, x=195.0, y=155.0 + i * 3.0, source=4, target=4, radius=4.0, num_units=2)
        for i in range(4)
    ]
    sim_sm = GalconSim(planets, small_fleets, allow_redirect=True, use_cpp=True)
    tunnels_sm = MapTunnels(StaticMapGeometry(planets), [1, 2, 3, 4])
    cover_sm = compute_cluster_tie_down(
        sim_sm,
        defender_owner=1,
        attacker_fleets=small_fleets,
        budget_mult=1.10,
        prod_credit=0.0,
        neighbor_credit=0.0,
        tunnels=tunnels_sm,
    )
    tot_target = sum(cover_sm.target_garrison_by_planet.values())
    assert tot_target > 20.0, "Multiple small enemy fleets (<14 each) must aggregate cleanly!"
    assert tot_target <= 1.10 * 32.0 + 0.25, "Connected-component budget cap must hold!"
    # Higher-PV P1 (prod=100) gets strictly higher allocation than lower-PV P2 (prod=20)
    assert cover_sm.target_garrison_by_planet[1] > cover_sm.target_garrison_by_planet[2]

    # 2. Fleet turn-radius kinematics: approaching (0 deg) vs fleeing (180 deg)
    p_tgt = Planet(1, 1, 40.0, 140.0, 160.0, 60.0, 18.0)
    p_en = Planet(2, 2, 40.0, 420.0, 160.0, 100.0, 24.0)
    fl_toward = Fleet(
        id=821, owner=2, ships=35.0, x=210.0, y=160.0, source=2, target=1, radius=6.0, num_units=4,
        units=[[210.0, 160.0]] * 4, unit_headings=[[-1.0, 0.0]] * 4,
    )
    fl_away = Fleet(
        id=822, owner=2, ships=35.0, x=210.0, y=160.0, source=2, target=2, radius=6.0, num_units=4,
        units=[[210.0, 160.0]] * 4, unit_headings=[[1.0, 0.0]] * 4,
    )
    sim_t = GalconSim([p_tgt, p_en], [fl_toward], allow_redirect=True, use_cpp=True)
    sim_a = GalconSim([p_tgt, p_en], [fl_away], allow_redirect=True, use_cpp=True)
    assert fleet_redirect_turn_time(fl_toward, p_tgt, sim_t) < 0.02
    assert 0.70 < fleet_redirect_turn_time(fl_away, p_tgt, sim_a) < 0.90
    cov_t = compute_cluster_tie_down(sim_t, defender_owner=1, attacker_fleets=[fl_toward])
    cov_a = compute_cluster_tie_down(sim_a, defender_owner=1, attacker_fleets=[fl_away])
    assert cov_t.target_garrison_by_planet[1] > cov_a.target_garrison_by_planet[1] + 2.0

    # 3. Friendly redirectable fleet defense credit: idle fleet covers more than busy winning-capture fleet!
    p_neu = Planet(3, 0, 5.0, 260.0, 80.0, 50.0, 16.0)
    en_hover = Fleet(id=831, owner=2, ships=35.0, x=220.0, y=160.0, source=2, target=2, radius=6.0, num_units=4)
    my_help = Fleet(id=832, owner=1, ships=25.0, x=170.0, y=140.0, source=1, target=3, radius=5.0, num_units=4)
    sim_f = GalconSim([p_tgt, p_en, p_neu], [en_hover, my_help], allow_redirect=True, use_cpp=True)
    cov_none = compute_cluster_tie_down(sim_f, defender_owner=1, attacker_fleets=[en_hover], defender_fleets=[])
    cov_busy = compute_cluster_tie_down(
        sim_f, defender_owner=1, attacker_fleets=[en_hover], defender_fleets=[my_help], busy_defender_fleet_ids={832}
    )
    cov_idle = compute_cluster_tie_down(
        sim_f, defender_owner=1, attacker_fleets=[en_hover], defender_fleets=[my_help], busy_defender_fleet_ids=set()
    )
    g_none = cov_none.target_garrison_by_planet.get(1, 0.0)
    g_busy = cov_busy.target_garrison_by_planet.get(1, 0.0)
    g_idle = cov_idle.target_garrison_by_planet.get(1, 0.0)
    assert g_none > g_busy > g_idle >= 0.0

    # 3b. Unbounded PV grading + pre-arrival neutral payback credit in FloatDefenseMind.grade_action
    p_pay_src = Planet(1, 1, 30.0, 120.0, 160.0, 100.0, 24.0)
    p_pay_neu = Planet(2, 0, 1.0, 120.0, 212.0, 100.0, 20.0)   # Right next door (0.2s RT) -> fast payback before enemy arrives!
    p_bad_neu = Planet(3, 0, 25.0, 320.0, 260.0, 15.0, 12.0)   # Far & expensive -> zero payback
    p_en_pb = Planet(4, 2, 50.0, 420.0, 160.0, 100.0, 24.0)
    fl_pb = Fleet(
        id=835, owner=2, ships=65.0, x=240.0, y=160.0, source=4, target=4, radius=6.0, num_units=6,
        units=[[240.0, 160.0]] * 6, unit_headings=[[-1.0, 0.0]] * 6,
    )
    sim_rd_pb = GalconSim([p_pay_src, p_pay_neu, p_bad_neu, p_en_pb], [fl_pb], allow_redirect=True, use_cpp=True)
    ctx_rd_pb = HiveContext(
        sim=sim_rd_pb,
        player=1,
        opp=2,
        tunnels=MapTunnels(StaticMapGeometry([p_pay_src, p_pay_neu, p_bad_neu, p_en_pb]), [1, 4]),
        timelines=build_planet_timelines(sim_rd_pb, 1),
        live_ships={1: 30.0, 4: 50.0},
    )
    rd_pb = FloatDefenseMind()
    rd_pb.prepare(ctx_rd_pb)
    assert ctx_rd_pb.redir_def_target.get(1, 0.0) > 15.0
    op_rd_pay = rd_pb.grade_action(
        Action.make_send(priority=15.0, mind="Expand", description="payback", target_id=2, legs=[SendLeg(1, 20.0)]),
        ctx_rd_pb,
    )
    op_rd_bad = rd_pb.grade_action(
        Action.make_send(priority=15.0, mind="Expand", description="bad", target_id=3, legs=[SendLeg(1, 20.0)]),
        ctx_rd_pb,
    )
    pen_rd_pay = op_rd_pay.delta if op_rd_pay is not None else 0.0
    pen_rd_bad = op_rd_bad.delta if op_rd_bad is not None else 0.0
    assert pen_rd_pay > pen_rd_bad + 1.0, "Pre-arrival neutral payback must reduce RedirectDefense drain penalty"

    # 4. Surrounded 0-ship planet triggers proactive single-type cluster repositioning from surplus neighbor!
    p_exposed = Planet(1, 1, 0.0, 200.0, 160.0, 90.0, 22.0)   # 0 ships right next to enemy fleet!
    p_backup = Planet(2, 1, 55.0, 110.0, 160.0, 60.0, 18.0)   # Safe surplus neighbor
    p_e2 = Planet(3, 2, 40.0, 420.0, 160.0, 100.0, 24.0)
    fl_surround = Fleet(id=841, owner=2, ships=38.0, x=225.0, y=160.0, source=3, target=3, radius=20.0, num_units=12)
    sim_rep = GalconSim([p_exposed, p_backup, p_e2], [fl_surround], allow_redirect=True, use_cpp=True)
    ctx_rep = HiveContext(
        sim=sim_rep,
        player=1,
        opp=2,
        tunnels=MapTunnels(StaticMapGeometry([p_exposed, p_backup, p_e2]), [1, 2, 3]),
        timelines=build_planet_timelines(sim_rep, 1),
        live_ships={1: 0.0, 2: 55.0, 3: 40.0},
    )
    rd = FloatDefenseMind()
    rd.prepare(ctx_rep)
    assert ctx_rep.redir_def_deficit.get(1, 0.0) > 20.0
    rep_acts = rd.suggest_actions(ctx_rep)
    rep_sends = [a for a in rep_acts if a.action_type == "send" and a.target_id == 1]
    assert rep_sends and rep_sends[0].initial_priority > 0.0
    assert rep_sends[0].send_legs[0].src_id == 2
    for a in rep_acts:
        assert not (a.send_legs and a.fleet_ids)  # strictly single-type actions

    # 5. DefendMind minimum-overshoot fleet selection: picks 10-ship fleet over 45-ship fleet for an 8-ship deficit!
    p_d1 = Planet(1, 1, 10.0, 180.0, 160.0, 80.0, 20.0)
    p_de = Planet(2, 2, 50.0, 420.0, 160.0, 100.0, 24.0)
    fl_att = Fleet(id=851, owner=2, ships=17.0, x=280.0, y=160.0, source=2, target=1, radius=1.0, num_units=1)
    fl_big = Fleet(id=852, owner=1, ships=45.0, x=210.0, y=130.0, source=1, target=2, radius=1.0, num_units=1)
    fl_sml = Fleet(id=853, owner=1, ships=10.0, x=215.0, y=195.0, source=1, target=2, radius=1.0, num_units=1)
    sim_min = GalconSim([p_d1, p_de], [fl_att, fl_big, fl_sml], allow_redirect=True, use_cpp=True)
    ctx_min = HiveContext(
        sim=sim_min,
        player=1,
        opp=2,
        tunnels=MapTunnels(StaticMapGeometry([p_d1, p_de]), [1, 2]),
        timelines=build_planet_timelines(sim_min, 1),
        live_ships={1: 10.0, 2: 50.0},
    )
    dm_min = DefendMind()
    dm_min.prepare(ctx_min)
    min_acts = [a for a in dm_min.suggest_actions(ctx_min) if a.action_type == "redirect" and a.target_id == 1]
    assert min_acts and min_acts[0].fleet_ids == (853,), f"Expected smallest covering fleet 853, got {min_acts}"


def test_evacuate_leading_edge_and_snipe_soft_range_lookahead() -> None:
    from galcon_bot_arena.bots.hivemind import DefendMind, EvacuateMind, SnipeMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.minds import _lethal_wave_edge_eta

    # 1. EvacuateMind triggers off leading edge of a wide multi-unit cloud (conserving 100% of garrison!)
    #    even when the flip slice (first_loss_eta) is still > evac_trigger_eta_sec!
    planets_ev = [
        Planet(1, 1, 30.0, 40.0, 160.0, 100.0, 22.0),    # Far rear planet (cannot save P2)
        Planet(2, 1, 22.0, 280.0, 160.0, 60.0, 18.0),    # Outpost near enemy cluster
        Planet(3, 2, 40.0, 420.0, 100.0, 90.0, 22.0),
        Planet(4, 2, 40.0, 420.0, 220.0, 90.0, 22.0),
    ]
    # Wide 60-ship cloud (radius=24u -> h_front ~ 1.18s!) centered ~48u from P2 surface (~1.2s center, ~0.2s edge!)
    wide_cloud = Fleet(
        id=981,
        owner=2,
        ships=60.0,
        x=350.0,
        y=160.0,
        source=3,
        target=2,
        radius=24.0,
        num_units=20,
        units=[[350.0, 160.0]] * 20,
        unit_headings=[[-1.0, 0.0]] * 20,
    )
    sim_ev = GalconSim(planets_ev, [wide_cloud], allow_redirect=True, use_cpp=True)
    tl_ev = build_planet_timelines(sim_ev, 1)[2]
    edge_eta = _lethal_wave_edge_eta(tl_ev, 2)
    assert tl_ev.first_loss_eta > 0.60, "Flip slice should be > 0.6s away"
    assert edge_eta < 0.40, "Leading edge should already be < 0.4s away"
    ctx_ev = HiveContext(
        sim=sim_ev,
        player=1,
        opp=2,
        tunnels=MapTunnels(StaticMapGeometry(planets_ev), [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim_ev, 1),
        live_ships={1: 30.0, 2: 22.0, 3: 40.0, 4: 40.0},
    )
    ev_acts = EvacuateMind().suggest_actions(ctx_ev)
    assert any(a.has_tag("evacuate") and a.send_legs[0].src_id == 2 and a.initial_priority > 0.0 for a in ev_acts)

    # 2. SnipeMind soft JIT ambush reserves (never hard-blocks available_ships, graded by ambush PV)
    planets_sn = [
        Planet(1, 1, 25.0, 146.0, 160.0, 100.0, 22.0),
        Planet(2, 0, 30.0, 240.0, 160.0, 90.0, 20.0),
        Planet(3, 2, 40.0, 440.0, 160.0, 100.0, 22.0),
    ]
    en_cap_wait = Fleet(id=982, owner=2, ships=34.0, x=352.0, y=160.0, source=3, target=2, radius=5.0, num_units=1)
    sim_sn = GalconSim(planets_sn, [en_cap_wait], allow_redirect=True, use_cpp=True)
    ctx_sn = HiveContext(
        sim=sim_sn,
        player=1,
        opp=2,
        tunnels=MapTunnels(StaticMapGeometry(planets_sn), [1, 3]),
        timelines=build_planet_timelines(sim_sn, 1),
        live_ships={1: 25.0},
    )
    sm = SnipeMind()
    sm.prepare(ctx_sn)
    assert ctx_sn.snipe_reserved.get(1, 0.0) > 4.0
    assert ctx_sn.reservations.get(1) == 0.0  # 100% soft!
    assert ctx_sn.available_ships(1) == 25.0
    assert ctx_sn.surplus_ships(1) < 25.0
    drain_op = sm.grade_action(
        Action.make_send(priority=10.0, mind="Attack", description="drain", target_id=3, legs=[SendLeg(1, 24.0)]),
        ctx_sn,
    )
    assert drain_op is not None and drain_op.delta < -2.0

    # 3. Short/mid-range snipe with presence >> cross-map snipe into reinforced enemy territory
    p_short = [
        Planet(1, 1, 50.0, 114.0, 160.0, 100.0, 22.0),  # Leading edge arrives ~1.30s (+0.30s after enemy flip!)
        Planet(2, 0, 28.0, 240.0, 160.0, 90.0, 20.0),
        Planet(3, 2, 40.0, 440.0, 160.0, 100.0, 22.0),
    ]
    p_cross = [
        Planet(1, 1, 50.0, 40.0, 160.0, 100.0, 22.0),   # Cross-map (~3.95s away!)
        Planet(2, 0, 28.0, 240.0, 160.0, 90.0, 20.0),
        Planet(3, 2, 60.0, 320.0, 160.0, 100.0, 22.0),  # Enemy reinforcement 1.0s away!
    ]
    fl_s = Fleet(id=983, owner=2, ships=32.0, x=304.0, y=160.0, source=3, target=2, radius=5.0, num_units=1)
    fl_c = Fleet(id=984, owner=2, ships=32.0, x=404.0, y=160.0, source=3, target=2, radius=5.0, num_units=1)
    sim_s = GalconSim(p_short, [fl_s], allow_redirect=True, use_cpp=True)
    sim_c = GalconSim(p_cross, [fl_c], allow_redirect=True, use_cpp=True)
    ctx_s = HiveContext(
        sim=sim_s, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_short), [1, 3]),
        timelines=build_planet_timelines(sim_s, 1), live_ships={1: 50.0},
    )
    ctx_c = HiveContext(
        sim=sim_c, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_cross), [1, 3]),
        timelines=build_planet_timelines(sim_c, 1), live_ships={1: 50.0},
    )
    sm.prepare(ctx_s)
    sm.prepare(ctx_c)
    a_s = [a for a in sm.suggest_actions(ctx_s) if a.has_tag("snipe") and a.action_type == "send"]
    a_c = [a for a in sm.suggest_actions(ctx_c) if a.has_tag("snipe") and a.action_type == "send"]
    assert a_s and a_s[0].initial_priority > 10.0
    if a_c:
        assert a_s[0].initial_priority > a_c[0].initial_priority + 8.0

    # 4. Anti-snipe competing-deadline lookahead: peels off 1 tick earlier when another urgent
    #    threatened-planet deadline looms in the same window!
    p_lk = [
        Planet(1, 1, 20.0, 60.0, 160.0, 100.0, 22.0),
        Planet(2, 0, 22.0, 240.0, 160.0, 80.0, 18.0),
        Planet(3, 2, 10.0, 380.0, 160.0, 100.0, 22.0),
    ]
    # Our fleet front_eta ~ 1.17s (> base trigger 1.00s, < padded trigger 1.25s!)
    my_trap = Fleet(id=985, owner=1, ships=25.0, x=164.0, y=160.0, source=1, target=2, radius=4.0, num_units=1)
    en_sniper = Fleet(id=986, owner=2, ships=18.0, x=330.0, y=160.0, source=3, target=2, radius=4.0, num_units=1)
    # Without competing deadline -> holds bait (does NOT peel off yet at 1.15s > 1.00s)
    sim_calm = GalconSim(p_lk, [my_trap, en_sniper], allow_redirect=True, use_cpp=True)
    ctx_calm = HiveContext(
        sim=sim_calm, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_lk), [1, 3]),
        timelines=build_planet_timelines(sim_calm, 1), live_ships={1: 20.0},
    )
    DefendMind().prepare(ctx_calm)
    sm.prepare(ctx_calm)
    assert not any(a.has_tag("anti_snipe") for a in sm.suggest_actions(ctx_calm))

    # With competing lethal enemy wave hitting P1 at ~1.0s -> deadline_pad activates and anti-snipe peels off early!
    en_crisis = Fleet(id=987, owner=2, ships=40.0, x=126.0, y=160.0, source=3, target=1, radius=4.0, num_units=1)
    sim_busy = GalconSim(p_lk, [my_trap, en_sniper, en_crisis], allow_redirect=True, use_cpp=True)
    ctx_busy = HiveContext(
        sim=sim_busy, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_lk), [1, 3]),
        timelines=build_planet_timelines(sim_busy, 1), live_ships={1: 20.0},
    )
    DefendMind().prepare(ctx_busy)
    sm.prepare(ctx_busy)
    busy_anti = [a for a in sm.suggest_actions(ctx_busy) if a.has_tag("anti_snipe")]
    assert busy_anti, "Competing urgent planet deadline must pad anti-snipe trigger earlier!"
    assert busy_anti[0].meta["competing"] >= 1


def test_snipe_front_edge_defend_rush_and_feed_front_upgrades() -> None:
    from galcon_bot_arena.bots.hivemind import DefendRushMind, FeedFrontMind, SnipeMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.tunnels import planet_launch_front_eta

    # 1. SnipeMind leading-edge timing: P1 at x=140 has median ETA ~1.22s (> 1.00s),
    #    BUT its 7-ship launch leading edge arrives at ~0.75s (< 1.00s!) -> MUST hold JIT wait
    #    instead of firing early and helping the enemy pay the neutral cost!
    p_early = [
        Planet(1, 1, 50.0, 140.0, 160.0, 100.0, 22.0),
        Planet(2, 0, 28.0, 240.0, 160.0, 90.0, 20.0),
        Planet(3, 2, 40.0, 420.0, 160.0, 100.0, 22.0),
    ]
    en_fl = Fleet(id=990, owner=2, ships=32.0, x=304.0, y=160.0, source=3, target=2, radius=5.0, num_units=1)
    sim_e = GalconSim(p_early, [en_fl], allow_redirect=True, use_cpp=True)
    tun_e = MapTunnels(StaticMapGeometry(p_early), [1, 3])
    t_mid, t_front = planet_launch_front_eta(tun_e, 1, 2, 7.0)
    assert t_mid > 1.12 and t_front < 1.00, f"Expected t_mid={t_mid:.2f}>1.12 and t_front={t_front:.2f}<1.00"
    ctx_e = HiveContext(
        sim=sim_e, player=1, opp=2, tunnels=tun_e, timelines=build_planet_timelines(sim_e, 1), live_ships={1: 50.0}
    )
    sm = SnipeMind()
    sm.prepare(ctx_e)
    assert ctx_e.snipe_reserved.get(1, 0.0) > 4.0, "Must hold soft JIT ambush instead of launching early!"
    assert not any(a.has_tag("snipe") and a.action_type == "send" for a in sm.suggest_actions(ctx_e))

    # 2. DefendRushMind: detects multi-fleet rush (4 x 20-ship fleets, no >=24 single-fleet blind spot!)
    #    and relieves penalty on cheap high-prod contested mid planets vs expensive slow neutrals!
    p_rush = [
        Planet(1, 1, 100.0, 80.0, 160.0, 100.0, 24.0),
        Planet(2, 0, 8.0, 240.0, 120.0, 95.0, 22.0),   # Cheap huge contested mid planet (enemy catch-up threat!)
        Planet(3, 0, 35.0, 110.0, 260.0, 25.0, 14.0),  # Expensive slow corner planet
        Planet(4, 2, 20.0, 400.0, 160.0, 100.0, 24.0),
    ]
    multi_rush = [
        Fleet(id=991 + i, owner=2, ships=20.0, x=310.0, y=140.0 + i * 10.0, source=4, target=1, radius=4.0, num_units=2)
        for i in range(4)
    ]
    sim_r = GalconSim(p_rush, multi_rush, allow_redirect=True, use_cpp=True)
    ctx_r = HiveContext(
        sim=sim_r, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_rush), [1, 4]),
        timelines=build_planet_timelines(sim_r, 1), live_ships={1: 100.0},
        my_total_ships=100.0, en_total_ships=100.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    dr = DefendRushMind()
    dr.prepare(ctx_r)
    assert ctx_r.rush_threat_level > 0.5, "Must detect multi-fleet rush (4x20s) without single-fleet cutoff!"
    op_mid = dr.grade_action(
        Action.make_send(priority=15.0, mind="Expand", description="mid", target_id=2, legs=[SendLeg(1, 9.0)], tags=("expand",), meta={"neutral_cost": 9.0}),
        ctx_r,
    )
    op_slow = dr.grade_action(
        Action.make_send(priority=15.0, mind="Expand", description="slow", target_id=3, legs=[SendLeg(1, 36.0)], tags=("expand",), meta={"neutral_cost": 36.0}),
        ctx_r,
    )
    pen_mid = op_mid.delta if op_mid is not None else 0.0
    pen_slow = op_slow.delta if op_slow is not None else 0.0
    assert pen_mid > pen_slow + 12.0, "Cheap high-prod mid neutral must be penalized far less than slow expensive neutral!"

    # 3. FeedFrontMind: allows 1.5-ship trickle sends (no trickle cutoff!), proposes strong->weak front
    #    rebalancing, and proposes calibrated ship-seconds-saved forward redirects!
    p_ff = [
        Planet(1, 1, 1.5, 40.0, 160.0, 50.0, 16.0),     # Rear planet with 1.5-ship trickle
        Planet(2, 1, 60.0, 160.0, 60.0, 60.0, 18.0),    # Strong quiet top front
        Planet(3, 1, 10.0, 180.0, 260.0, 90.0, 22.0),   # Weak pressured bottom front!
        Planet(4, 2, 70.0, 320.0, 260.0, 100.0, 24.0),  # Strong enemy right next to P3!
    ]
    # Fleet heading to rear P1 from off-axis -> forward redirect saves flight time!
    fl_rear = Fleet(id=998, owner=1, ships=15.0, x=80.0, y=220.0, source=2, target=1, radius=4.0, num_units=2)
    sim_ff = GalconSim(p_ff, [fl_rear], allow_redirect=True, use_cpp=True)
    ctx_ff = HiveContext(
        sim=sim_ff, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_ff), [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim_ff, 1), live_ships={1: 1.5, 2: 60.0, 3: 10.0},
    )
    ff = FeedFrontMind()
    ff.prepare(ctx_ff)
    ff_acts = ff.suggest_actions(ctx_ff)
    # 1.5-ship trickle send from rear P1 is proposed (not blocked by a >=2.0 cutoff!)
    assert any(a.action_type == "send" and a.send_legs[0].src_id == 1 for a in ff_acts)
    # Front planets do NOT shuttle sideways to other front planets in FeedFrontMind!
    assert not any(a.has_tag("feed_rebalance") and a.send_legs[0].src_id == 2 for a in ff_acts)
    # Forward-tunnel redirect proposed smoothly for rear-bound fleet!
    assert any(a.has_tag("redirect_forward") and a.fleet_ids == (998,) for a in ff_acts)


def test_expand_mind_vacuum_time_circle_soft_safety_and_minimax() -> None:
    from galcon_bot_arena.bots.hivemind import ExpandMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.minds import discounted_future_prod, solve_vacuum_capture

    # 1. Exact time-discounted PV integral: faster T_cap yields strictly higher PV than slower T_cap!
    p_pv = [Planet(1, 1, 50.0, 80.0, 160.0, 100.0, 22.0), Planet(2, 2, 50.0, 420.0, 160.0, 100.0, 22.0)]
    sim_pv = GalconSim(p_pv, [], allow_redirect=True, use_cpp=True)
    ctx_pv = HiveContext(
        sim=sim_pv, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_pv), [1, 2]),
        timelines=build_planet_timelines(sim_pv, 1), live_ships={1: 50.0},
    )
    pv_fast = discounted_future_prod(ctx_pv, 100.0, 12.0, delay_sec=1.0)
    pv_slow = discounted_future_prod(ctx_pv, 100.0, 12.0, delay_sec=5.0)
    assert pv_fast > pv_slow + 5.0

    # 2. Contracting time-circle solver:
    #    P1 (inner, closer to T, 10 ships, prod=100) + P2 (outer, farther from T, 25 ships)
    #    capturing neutral T (28 ships) -> P2 is on the outer edge (launches NOW, busy_until=0!),
    #    while P1 is strictly INSIDE the circle (does NOT pre-splat early; holds soft reserve &
    #    exact busy_until = T_cap - tau_P1 < T_cap)!
    p_vac = [
        Planet(2, 1, 25.0, 40.0, 160.0, 60.0, 18.0),    # Outer planet (~2.8s to T)
        Planet(1, 1, 10.0, 140.0, 160.0, 100.0, 20.0),  # Inner planet (~1.1s to T)
        Planet(3, 0, 28.0, 225.0, 160.0, 90.0, 20.0),   # Neutral target T (needs 29 ships)
        Planet(4, 2, 40.0, 440.0, 160.0, 100.0, 22.0),
    ]
    sim_vac = GalconSim(p_vac, [], allow_redirect=True, use_cpp=True)
    ctx_vac = HiveContext(
        sim=sim_vac, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_vac), [1, 2, 4]),
        timelines=build_planet_timelines(sim_vac, 1), live_ships={1: 10.0, 2: 25.0},
    )
    plan_v = solve_vacuum_capture(ctx_vac, p_vac[2], {1: 10.0, 2: 25.0}, sync_window_sec=0.30)
    assert plan_v is not None
    # Outer planet P2 launches immediately (exact minimum ships, NOT all 25!); inner P1 does NOT pre-splat!
    assert len(plan_v.immediate_legs) == 1 and plan_v.immediate_legs[0].src_id == 2
    assert plan_v.immediate_legs[0].desired_ships < 20.0
    assert 1 in plan_v.inner_reserves and 2 not in plan_v.inner_reserves
    # Exact busy_until fix: inner P1 unfreezes at T_cap - tau_P1 (strictly less than T_cap!), outer P2 is free now!
    assert 0.5 < plan_v.busy_until[1] < plan_v.t_cap - 0.5
    assert 2 not in plan_v.busy_until

    # 3. Incoming tunnel fleet already heading to intermediate P1 is credited automatically!
    fl_tun = Fleet(id=999, owner=1, ships=20.0, x=90.0, y=160.0, source=2, target=1, radius=4.0, num_units=3)
    sim_tun = GalconSim(p_vac, [fl_tun], allow_redirect=True, use_cpp=True)
    ctx_tun = HiveContext(
        sim=sim_tun, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_vac), [1, 2, 4]),
        timelines=build_planet_timelines(sim_tun, 1), live_ships={1: 10.0, 2: 5.0},
    )
    plan_t = solve_vacuum_capture(ctx_tun, p_vac[2], {1: 10.0, 2: 5.0}, sync_window_sec=0.30)
    assert plan_t is not None
    assert plan_t.sunk_in_flight >= 19.5
    assert plan_t.t_cap < plan_v.t_cap  # Tunnel fleet already halfway to P1 captures T strictly faster!

    # 4. Tunable minimax enemy-neutral-response check reduces priority when expanding unlocks a better neutral for enemy!
    p_mm = [
        Planet(1, 1, 55.0, 120.0, 160.0, 100.0, 22.0),
        Planet(2, 0, 28.0, 175.0, 80.0, 50.0, 16.0),    # Mediocre side neutral (cost 28)
        Planet(3, 0, 12.0, 260.0, 160.0, 100.0, 22.0),  # Huge mid neutral (cost 12, contested!)
        Planet(4, 2, 50.0, 360.0, 160.0, 100.0, 22.0),
    ]
    sim_mm = GalconSim(p_mm, [], allow_redirect=True, use_cpp=True)
    tun_mm = MapTunnels(StaticMapGeometry(p_mm), [1, 4])
    ctx_mm_on = HiveContext(
        sim=sim_mm, player=1, opp=2, tunnels=tun_mm, timelines=build_planet_timelines(sim_mm, 1),
        params=HiveMindParams(expand_enemy_response_weight=1.0), live_ships={1: 55.0},
    )
    ctx_mm_off = HiveContext(
        sim=sim_mm, player=1, opp=2, tunnels=tun_mm, timelines=build_planet_timelines(sim_mm, 1),
        params=HiveMindParams(expand_enemy_response_weight=0.0), live_ships={1: 55.0},
    )
    em_on, em_off = ExpandMind(), ExpandMind()
    em_on.prepare(ctx_mm_on)
    em_off.prepare(ctx_mm_off)
    act_on = next((a for a in em_on.suggest_actions(ctx_mm_on) if a.target_id == 2), None)
    act_off = next((a for a in em_off.suggest_actions(ctx_mm_off) if a.target_id == 2), None)
    assert act_on is not None and act_off is not None
    assert act_on.initial_priority <= act_off.initial_priority  # Minimax never rewards unlocking enemy neutrals!


def test_defend_distant_prod_credit_exploit_recapture_and_attack_upgrades() -> None:
    from galcon_bot_arena.bots.hivemind import AttackMind, DefendMind, ExploitEmptyMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # 1. Far-away enemy fleet doesn't lock up our planet when closer neighbor pre-launch future prod covers it!
    p_far = [
        Planet(1, 1, 15.0, 140.0, 160.0, 50.0, 16.0),   # Targeted by 30-ship fleet from 6.5s away
        Planet(2, 1, 10.0, 80.0, 160.0, 100.0, 22.0),   # Close neighbor (0.55s away, produces +12 ships before launch!)
        Planet(3, 1, 10.0, 140.0, 95.0, 100.0, 22.0),   # Close neighbor (0.68s away, produces +11 ships before launch!)
        Planet(4, 2, 50.0, 440.0, 160.0, 100.0, 22.0),
    ]
    fl_distant = Fleet(id=911, owner=2, ships=30.0, x=418.0, y=160.0, source=4, target=1, radius=4.0, num_units=2)
    sim_far = GalconSim(p_far, [fl_distant], allow_redirect=True, use_cpp=True)
    ctx_far = HiveContext(
        sim=sim_far, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_far), [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim_far, 1), live_ships={1: 15.0, 2: 10.0, 3: 10.0},
    )
    DefendMind().prepare(ctx_far)
    assert ctx_far.defend_desired_reserved.get(1, 0.0) < 10.0, "Neighbor pre-launch prod must prevent locking up P1!"

    # 2. ExploitEmptyMind recapture hold-time model: wide-open empty enemy cluster >> enemy planet with 60-ship guard next door!
    p_open = [
        Planet(1, 1, 50.0, 120.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 2.0, 260.0, 160.0, 90.0, 20.0),    # Empty enemy planet
        Planet(3, 2, 1.0, 320.0, 160.0, 90.0, 20.0),    # Neighbor is ALSO empty -> explodes into empty cluster!
    ]
    p_guarded = [
        Planet(1, 1, 50.0, 120.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 2.0, 260.0, 160.0, 90.0, 20.0),    # Empty enemy planet...
        Planet(3, 2, 65.0, 315.0, 160.0, 90.0, 20.0),   # ...BUT 65-ship guard 0.4s away recaptures instantly!
    ]
    sim_op = GalconSim(p_open, [], allow_redirect=True, use_cpp=True)
    sim_gd = GalconSim(p_guarded, [], allow_redirect=True, use_cpp=True)
    ctx_op = HiveContext(
        sim=sim_op, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_open), [1, 2, 3]),
        timelines=build_planet_timelines(sim_op, 1), live_ships={1: 50.0},
    )
    ctx_gd = HiveContext(
        sim=sim_gd, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_guarded), [1, 2, 3]),
        timelines=build_planet_timelines(sim_gd, 1), live_ships={1: 50.0},
    )
    ee = ExploitEmptyMind()
    act_op = next((a for a in ee.suggest_actions(ctx_op) if a.target_id == 2), None)
    act_gd = next((a for a in ee.suggest_actions(ctx_gd) if a.target_id == 2), None)
    assert act_op is not None and act_gd is not None
    assert act_op.meta["hold_sec"] > act_gd.meta["hold_sec"] + 10.0
    assert act_op.initial_priority > act_gd.initial_priority + 20.0

    # 3. AttackMind: strictly planet sends (no redirects!), attrition push beats fruitless splat,
    #    and Redirects-ON proposes back-planet harasser launch when facing fortified enemy front!
    p_atk = [
        Planet(1, 1, 35.0, 100.0, 160.0, 100.0, 22.0),  # Single front (behind on total ships!)
        Planet(2, 2, 55.0, 230.0, 160.0, 90.0, 20.0),   # Fortified enemy front
        Planet(3, 2, 30.0, 410.0, 160.0, 100.0, 22.0),  # Enemy back planet (good hang-time harasser target)
    ]
    sim_atk = GalconSim(p_atk, [], allow_redirect=True, use_cpp=True)
    ctx_atk = HiveContext(
        sim=sim_atk, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_atk), [1, 2, 3]),
        timelines=build_planet_timelines(sim_atk, 1), live_ships={1: 35.0},
        front_ids={1}, enemy_front_ids={2}, my_total_ships=35.0, en_total_ships=85.0,
    )
    atk_acts = AttackMind().suggest_actions(ctx_atk)
    assert all(a.action_type == "send" for a in atk_acts), "AttackMind must emit planet sends only!"
    harass = next((a for a in atk_acts if a.has_tag("harass_launch") and a.target_id == 3), None)
    splat = next((a for a in atk_acts if a.has_tag("pressure_attack") and a.target_id == 2), None)
    assert harass is not None and splat is not None
    assert harass.initial_priority > splat.initial_priority, "Back-planet harasser must beat fruitless front splat when behind!"


def test_float_mind_overkill_bounce_dive_retreat_and_focus_fire() -> None:
    from galcon_bot_arena.bots.hivemind import FloatMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # 1. Anti-overkill: NO -1e9 -> 250M explosion, and multi-round redirects keep the capturing fleet on target!
    p_ok = [
        Planet(1, 1, 40.0, 80.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 4.0, 260.0, 160.0, 80.0, 20.0),    # Weak enemy target already covered by fl1 alone
        Planet(3, 2, 6.0, 260.0, 250.0, 100.0, 22.0),   # Juicy nearby alternative enemy planet!
    ]
    fl1 = Fleet(
        id=101, owner=1, ships=18.0, x=210.0, y=160.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[210.0, 160.0]], unit_headings=[[1.0, 0.0]],
    )
    fl2 = Fleet(
        id=102, owner=1, ships=16.0, x=200.0, y=190.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[200.0, 190.0]], unit_headings=[[1.0, -0.4]],
    )
    sim_ok = GalconSim(p_ok, [fl1, fl2], allow_redirect=True, use_cpp=True)
    ctx_ok = HiveContext(
        sim=sim_ok, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_ok), [1, 2, 3]),
        timelines=build_planet_timelines(sim_ok, 1), live_ships={1: 40.0},
    )
    fm = FloatMind()
    acts_ok = fm.suggest_actions(ctx_ok)
    dives_p3 = [a for a in acts_ok if a.target_id == 3 and a.action_type == "redirect"]
    assert dives_p3, "Overkill fleet should redirect onto nearby capturable P3!"
    assert all(a.initial_priority < 250.0 for a in acts_ok), "Priority must be calibrated ship units, NEVER ~250M!"
    # Execute top redirect (one excess fleet leaves P2 -> P3), then verify the remaining fleet stays on P2!
    bot_ok = HiveMindBot(record_trace=True)
    orders_ok = bot_ok.act(sim_ok, player=1)
    redir_off_p2 = [o for o in orders_ok if isinstance(o, RedirOrder) and o.fleet_id in (101, 102)]
    assert len(redir_off_p2) == 1, f"Exactly 1 excess fleet should divert off P2, got {redir_off_p2}"
    assert redir_off_p2[0].dst_id == 3

    # 2. Imminent-splat harasser bounce vs steady distant glide:
    #    Approaching fortified P2 (0.35s to impact) urgently bounces to vulnerable flank P3;
    #    far-away harasser (3.5s away) has much lower redirect urgency (no jitter!).
    p_bn = [
        Planet(1, 1, 30.0, 60.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 70.0, 260.0, 160.0, 90.0, 20.0),   # Heavily fortified enemy planet
        Planet(3, 2, 24.0, 320.0, 290.0, 100.0, 22.0),  # Lighter vulnerable flank planet
    ]
    fl_near = Fleet(
        id=201, owner=1, ships=18.0, x=226.0, y=160.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[226.0, 160.0]], unit_headings=[[1.0, 0.0]],
    )
    fl_far = Fleet(
        id=202, owner=1, ships=18.0, x=100.0, y=160.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[100.0, 160.0]], unit_headings=[[1.0, 0.0]],
    )
    sim_near = GalconSim(p_bn, [fl_near], allow_redirect=True, use_cpp=True)
    sim_far = GalconSim(p_bn, [fl_far], allow_redirect=True, use_cpp=True)
    ctx_near = HiveContext(
        sim=sim_near, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_bn), [1, 2, 3]),
        timelines=build_planet_timelines(sim_near, 1), live_ships={1: 30.0},
    )
    ctx_far = HiveContext(
        sim=sim_far, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_bn), [1, 2, 3]),
        timelines=build_planet_timelines(sim_far, 1), live_ships={1: 30.0},
    )
    act_near = max((a for a in fm.suggest_actions(ctx_near) if a.fleet_ids == (201,)), key=lambda a: a.initial_priority)
    far_cands = [a for a in fm.suggest_actions(ctx_far) if a.fleet_ids == (202,)]
    far_max = max((a.initial_priority for a in far_cands), default=-99.0)
    assert act_near.target_id == 3 and act_near.has_tag("float_feint"), "Imminent splat should prefer bouncing to vulnerable flank P3!"
    assert act_near.initial_priority > far_max + 8.0, "Imminent splat must urgently bounce/retreat vs steady far glide!"

    # 3. Retreat home: losing fleet about to splat into lone enemy fortress retreats cleanly to friendly P1
    p_ret = [
        Planet(1, 1, 20.0, 140.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 90.0, 260.0, 160.0, 100.0, 22.0),  # Only enemy planet is a 90-ship fortress
    ]
    fl_ret = Fleet(
        id=301, owner=1, ships=20.0, x=224.0, y=160.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[224.0, 160.0]], unit_headings=[[1.0, 0.0]],
    )
    sim_ret = GalconSim(p_ret, [fl_ret], allow_redirect=True, use_cpp=True)
    ctx_ret = HiveContext(
        sim=sim_ret, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_ret), [1, 2]),
        timelines=build_planet_timelines(sim_ret, 1), live_ships={1: 20.0}, front_weights={1: 10.0},
    )
    ret_acts = [a for a in fm.suggest_actions(ctx_ret) if a.target_id == 1 and a.has_tag("float_retreat")]
    assert ret_acts and ret_acts[0].initial_priority > 15.0, "Losing fleet about to splat should retreat home!"

    # 4. Coordinated multi-fleet focus-fire redirect: two 14-ship losing fleets (neither captures P3 alone)
    #    combine as ONE multi-fleet redirect (fleet_ids={401, 402}) to flip P3 (18 ships, 100p),
    #    and priority scales properly with enemy recapture hold time!
    p_ff = [
        Planet(1, 1, 20.0, 60.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 80.0, 440.0, 40.0, 80.0, 20.0),    # Distant enemy fortress (long hold time on P3!)
        Planet(3, 2, 18.0, 260.0, 180.0, 100.0, 22.0),  # Juicy target needing ~22s (beats 14s, loses to 28s!)
    ]
    fl_a = Fleet(
        id=401, owner=1, ships=14.0, x=210.0, y=140.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[210.0, 140.0]], unit_headings=[[0.8, -0.6]],
    )
    fl_b = Fleet(
        id=402, owner=1, ships=14.0, x=205.0, y=210.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[205.0, 210.0]], unit_headings=[[0.8, -0.6]],
    )
    sim_ff = GalconSim(p_ff, [fl_a, fl_b], allow_redirect=True, use_cpp=True)
    ctx_ff = HiveContext(
        sim=sim_ff, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(p_ff), [1, 2, 3]),
        timelines=build_planet_timelines(sim_ff, 1), live_ships={1: 20.0},
    )
    ff_acts = [a for a in fm.suggest_actions(ctx_ff) if a.target_id == 3 and len(a.fleet_ids) == 2]
    assert ff_acts and set(ff_acts[0].fleet_ids) == {401, 402}
    assert ff_acts[0].initial_priority > 8.0, "Coordinated 2-fleet focus-fire on well-held P3 should score strong PV!"


def test_five_grader_minds_seconds_signed_commitment_and_tunnel_overcapture() -> None:
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    # 1. RedirectStabilityMind: seconds-based decay is invariant to tick_dt (0.25s vs 0.05s)!
    ps_rs = [
        Planet(1, 1, 30.0, 80.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 30.0, 340.0, 160.0, 100.0, 22.0),
        Planet(3, 2, 30.0, 340.0, 260.0, 100.0, 22.0),
    ]
    fl_rs = Fleet(
        id=901, owner=1, ships=15.0, x=200.0, y=160.0, source=1, target=2,
        radius=5.0, num_units=1, units=[[200.0, 160.0]], unit_headings=[[1.0, 0.0]],
    )
    sim_4hz = GalconSim(ps_rs, [fl_rs], allow_redirect=True, use_cpp=False, tick_dt=0.25)
    sim_4hz.tick = 12  # 2 ticks * 0.25s = 0.50s since last_tick=10
    sim_20hz = GalconSim(ps_rs, [fl_rs], allow_redirect=True, use_cpp=False, tick_dt=0.05)
    sim_20hz.tick = 20  # 10 ticks * 0.05s = 0.50s since last_tick=10
    ctx_4hz = HiveContext(
        sim=sim_4hz, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(ps_rs), [1, 2, 3]),
        timelines=build_planet_timelines(sim_4hz, 1), fleet_redir_history={901: (10, 3)},
    )
    ctx_20hz = HiveContext(
        sim=sim_20hz, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(ps_rs), [1, 2, 3]),
        timelines=build_planet_timelines(sim_20hz, 1), fleet_redir_history={901: (10, 3)},
    )
    stab = RedirectStabilityMind()
    act_bt = Action.make_redirect(priority=10.0, mind="Float", description="bt", target_id=3, fleet_ids=[901], tags=("redirect_attack",))
    op_4 = stab.grade_action(act_bt, ctx_4hz)
    op_20 = stab.grade_action(act_bt, ctx_20hz)
    assert op_4 is not None and op_20 is not None
    assert abs(op_4.delta - op_20.delta) < 1e-6, "RedirectStability decay must be invariant in seconds!"

    # 2. CenterControlMind: signed scales (negative prefers flank), commitment scaling (no 1-ship flat bonus!), unbounded
    ps_cc = [
        Planet(1, 1, 60.0, 100.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 50.0, 220.0, 160.0, 100.0, 22.0),  # Central enemy fortress
        Planet(3, 0, 5.0, 220.0, 40.0, 80.0, 18.0),
        Planet(4, 0, 5.0, 220.0, 280.0, 80.0, 18.0),
        Planet(5, 2, 50.0, 360.0, 160.0, 100.0, 22.0),  # Flank enemy planet
    ]
    sim_cc = GalconSim(ps_cc, [], allow_redirect=True, use_cpp=True)
    ctx_cc_pos = HiveContext(
        sim=sim_cc, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(ps_cc), [1, 2, 5]),
        timelines=build_planet_timelines(sim_cc, 1),
        params=HiveMindParams(center_static_scale=8.0, center_dynamic_scale=8.0),
    )
    ctx_cc_neg = HiveContext(
        sim=sim_cc, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(ps_cc), [1, 2, 5]),
        timelines=build_planet_timelines(sim_cc, 1),
        params=HiveMindParams(center_static_scale=-2.0, center_dynamic_scale=-2.0),
    )
    cc = CenterControlMind()
    cc.prepare(ctx_cc_pos)
    cc.prepare(ctx_cc_neg)
    act_1sh = Action.make_send(priority=5.0, mind="Attack", description="1s poke", target_id=2, legs=[SendLeg(1, 1.0)], tags=("attack",))
    act_full = Action.make_send(priority=5.0, mind="Attack", description="full cap", target_id=2, legs=[SendLeg(1, 55.0)], tags=("attack",))
    op_1 = cc.grade_action(act_1sh, ctx_cc_pos)
    op_full = cc.grade_action(act_full, ctx_cc_pos)
    assert op_1 is not None and op_full is not None
    assert op_full.delta > 6.5, "CenterControl must be unbounded (no 6.5 cap)!"
    assert op_1.delta < op_full.delta * 0.20, "1-ship poke must NOT receive flat center bonus!"
    op_neg_c = cc.grade_action(act_full, ctx_cc_neg)
    act_flank = Action.make_send(priority=5.0, mind="Attack", description="flank", target_id=5, legs=[SendLeg(1, 55.0)], tags=("attack",))
    op_neg_f = cc.grade_action(act_flank, ctx_cc_neg)
    assert (op_neg_f.delta if op_neg_f else 0.0) > (op_neg_c.delta if op_neg_c else 0.0), "Negative center scale should prefer flank!"

    # 3. ClusterControlMind: ignores float_retreat & scales unboundedly
    cl = ClusterControlMind()
    cl.prepare(ctx_cc_pos)
    act_ret = Action.make_redirect(priority=5.0, mind="Float", description="ret", target_id=1, fleet_ids=[901], tags=("float_retreat",))
    assert cl.grade_action(act_ret, ctx_cc_pos) is None, "ClusterControl must skip float_retreat!"

    # 4. OvercaptureMind: gateway neutral tunneling into desirable cluster vs dead-end corner neutral!
    ps_oc = [
        Planet(1, 1, 100.0, 60.0, 160.0, 100.0, 22.0),   # My home
        Planet(2, 0, 10.0, 160.0, 160.0, 80.0, 18.0),    # Gateway neutral directly in front of juicy cluster!
        Planet(3, 0, 30.0, 230.0, 130.0, 100.0, 22.0),   # Desirable follow-on neutral behind P2
        Planet(4, 2, 45.0, 240.0, 190.0, 100.0, 22.0),   # Enemy planet behind P2 (also front threat!)
        Planet(5, 0, 10.0, 60.0, 320.0, 80.0, 18.0),     # Dead-end corner neutral with nothing behind it!
    ]
    sim_oc = GalconSim(ps_oc, [], allow_redirect=True, use_cpp=True)
    ctx_oc = HiveContext(
        sim=sim_oc, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(ps_oc), [1, 4]),
        timelines=build_planet_timelines(sim_oc, 1), live_ships={1: 100.0},
    )
    oc = OvercaptureMind()
    act_gw = Action.make_send(priority=10.0, mind="Expand", description="gw 80s", target_id=2, legs=[SendLeg(1, 80.0)], tags=("expand",))
    act_de = Action.make_send(priority=10.0, mind="Expand", description="dead 80s", target_id=5, legs=[SendLeg(1, 80.0)], tags=("expand",))
    op_gw = oc.grade_action(act_gw, ctx_oc)
    op_de = oc.grade_action(act_de, ctx_oc)
    pen_gw = op_gw.delta if op_gw is not None else 0.0
    pen_de = op_de.delta if op_de is not None else 0.0
    assert pen_de < -25.0, f"Stranding 70 excess ships in a dead-end corner should draw strong penalty, got {pen_de}"
    assert pen_gw > pen_de + 20.0, f"Tunneling 80s through gateway P2 into rich cluster should be heavily exempted: gw={pen_gw}, de={pen_de}"

    # 5. PressureMind: commitment-scaled (1-ship poke << 25-ship push) AND rewards float_feint tie-down leverage!
    ps_pr = [
        Planet(1, 1, 40.0, 80.0, 100.0, 100.0, 22.0),
        Planet(2, 1, 40.0, 80.0, 220.0, 100.0, 22.0),
        Planet(3, 2, 45.0, 220.0, 160.0, 100.0, 22.0),
        Planet(4, 2, 35.0, 270.0, 160.0, 100.0, 22.0),
    ]
    fl_feint = Fleet(
        id=950, owner=1, ships=20.0, x=150.0, y=160.0, source=1, target=4,
        radius=5.0, num_units=1, units=[[150.0, 160.0]], unit_headings=[[1.0, 0.0]],
    )
    sim_pr = GalconSim(ps_pr, [fl_feint], allow_redirect=True, use_cpp=True)
    ctx_pr = HiveContext(
        sim=sim_pr, player=1, opp=2, tunnels=MapTunnels(StaticMapGeometry(ps_pr), [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim_pr, 1), front_ids={1, 2}, enemy_front_ids={3},
    )
    pr = PressureMind()
    pr.prepare(ctx_pr)
    act_p1 = Action.make_send(priority=5.0, mind="Attack", description="1s", target_id=3, legs=[SendLeg(1, 1.0)], tags=("attack",))
    act_p25 = Action.make_send(priority=5.0, mind="Attack", description="25s", target_id=3, legs=[SendLeg(1, 25.0)], tags=("attack",))
    act_fn = Action.make_redirect(priority=5.0, mind="Float", description="feint", target_id=3, fleet_ids=[950], tags=("float_feint",))
    op_p1 = pr.grade_action(act_p1, ctx_pr)
    op_p25 = pr.grade_action(act_p25, ctx_pr)
    op_fn = pr.grade_action(act_fn, ctx_pr)
    assert op_p1 is not None and op_p25 is not None and op_fn is not None
    assert op_p1.delta < 0.75, f"1-ship poke must NOT receive flat +6 pressure bonus, got {op_p1.delta}"
    assert op_p25.delta > op_p1.delta * 4.0, "25-ship push must strongly outscore 1-ship poke!"
    assert op_fn.delta > 1.0, "float_feint targeting dense enemy cluster should earn tie-down leverage credit!"


def test_v1_dual_profiles_and_version() -> None:
    from galcon_bot_arena.bots.hivemind import (
        HIVEMIND_VERSION_OFF,
        HIVEMIND_VERSION_ON,
        PROFILES_DIR,
        load_default_params,
    )

    assert HIVEMIND_VERSION_ON.startswith("1.0.")
    assert HIVEMIND_VERSION_OFF.startswith("1.0.") and HIVEMIND_VERSION_OFF.endswith("-nr")
    assert (PROFILES_DIR / "v1.0.0.json").is_file()
    assert (PROFILES_DIR / "v1.0.0-nr.json").is_file()
    p_on = HiveMindParams(expand_base_bias=3.25)
    p_off = HiveMindParams(expand_base_bias=-1.75)
    bot = HiveMindBot(params_redir_on=p_on, params_redir_off=p_off)

    ps = [
        Planet(1, 1, 50.0, 80.0, 160.0, 100.0, 22.0),
        Planet(2, 0, 5.0, 180.0, 160.0, 80.0, 18.0),
        Planet(3, 2, 50.0, 380.0, 160.0, 100.0, 22.0),
    ]
    sim_on = GalconSim(ps, [], allow_redirect=True, use_cpp=True)
    bot.act(sim_on, 1)
    assert bot.params.expand_base_bias == 3.25

    sim_off = GalconSim(ps, [], allow_redirect=False, use_cpp=True)
    bot.act(sim_off, 1)
    assert bot.params.expand_base_bias == -1.75

    assert isinstance(load_default_params(True), HiveMindParams)
    assert isinstance(load_default_params(False), HiveMindParams)


def test_full_attack_owner_only_tunneling_and_hop_count() -> None:
    """Enemy must NEVER tunnel through friendly planets in simulate_full_attack."""
    # P1 (mine) -> P2 (mine, blocking obstacle directly in line!) <- P3 (enemy)
    planets = [
        Planet(1, 1, 30.0, 60.0, 160.0, 100.0, 24.0),
        Planet(2, 1, 10.0, 200.0, 160.0, 100.0, 26.0),
        Planet(3, 2, 70.0, 440.0, 160.0, 100.0, 24.0),
    ]
    sim = GalconSim(planets, [], use_cpp=True)
    geom = StaticMapGeometry(planets)
    shared = MapTunnels(geom, [1, 2, 3])
    t_my = MapTunnels(geom, [1, 2])
    t_en = MapTunnels(geom, [3])

    # Shared graph lets P3 tunnel through P2 (2 hops), whereas owner-only t_en forces direct detour (1 hop).
    assert shared.hop_count[geom.id_to_idx[3]][geom.id_to_idx[1]] == 2
    assert t_en.hop_count[geom.id_to_idx[3]][geom.id_to_idx[1]] == 1
    assert t_en.dist(3, 1) > shared.dist(3, 1) + 10.0

    # Even when caller passes shared `tunnels`, simulate_full_attack enforces strict owner-only tunnels.
    res_auto = simulate_full_attack(sim, shared, player=1, target_id=1)
    res_explicit = simulate_full_attack(sim, shared, player=1, target_id=1, my_tunnels=t_my, en_tunnels=t_en)
    assert abs(res_auto.net_ships - res_explicit.net_ships) < 1e-6
    assert res_auto.owns_at_end is True
    assert res_auto.ever_lost is False
    assert res_auto.min_net_ships > 0.0


def test_full_attack_enemy_planned_captures_credit_enemy_prod() -> None:
    """enemy_planned_captures must add production to enemy_prod, not friendly_prod."""
    planets = [
        Planet(1, 1, 50.0, 80.0, 160.0, 100.0, 22.0),
        Planet(2, 2, 50.0, 360.0, 160.0, 100.0, 22.0),
        Planet(3, 0, 10.0, 310.0, 160.0, 100.0, 22.0),
    ]
    sim = GalconSim(planets, [], use_cpp=True)
    geom = StaticMapGeometry(planets)
    tunnels = MapTunnels(geom, [1, 2])
    res_base = simulate_full_attack(sim, tunnels, player=1, target_id=1)
    res_en_plan = simulate_full_attack(
        sim, tunnels, player=1, target_id=1, enemy_planned_captures={3: 10.0}
    )
    assert res_en_plan.net_ships < res_base.net_ships - 1.0


def test_full_attack_tracks_temporary_flip_min_net_ships() -> None:
    """min_net_ships and ever_lost must detect a temporary flip even if target is retaken later."""
    planets = [
        Planet(1, 1, 5.0, 180.0, 160.0, 80.0, 20.0),   # weak front
        Planet(2, 1, 90.0, 30.0, 160.0, 100.0, 22.0),  # strong rear arriving later
        Planet(3, 2, 25.0, 250.0, 160.0, 40.0, 16.0),  # close enemy striker arriving first
    ]
    sim = GalconSim(planets, [], use_cpp=True)
    geom = StaticMapGeometry(planets)
    tunnels = MapTunnels(geom, [1, 2, 3])
    res = simulate_full_attack(sim, tunnels, player=1, target_id=1)
    assert res.owns_at_end is True
    assert res.ever_lost is True
    assert res.min_net_ships < 0.0


def test_full_attack_discrete_flow_timeline_and_planned_captures() -> None:
    """DiscreteFlow FullAttack produces 0.5s timelines, conserves obstacle tails, and never freezes planned relays."""
    # 1. Temporary flip + 0.5s timeline output
    planets = [
        Planet(1, 1, 5.0, 180.0, 160.0, 80.0, 20.0),
        Planet(2, 1, 90.0, 30.0, 160.0, 100.0, 22.0),
        Planet(3, 2, 25.0, 250.0, 160.0, 40.0, 16.0),
    ]
    sim = GalconSim(planets, [], use_cpp=True)
    geom = StaticMapGeometry(planets)
    tunnels = MapTunnels(geom, [1, 2, 3])
    res = simulate_full_attack(
        sim, tunnels, player=1, target_id=1, use_discrete_flow=True, min_horizon_sec=8.0
    )
    assert res.owns_at_end is True
    assert res.ever_lost is True
    assert res.min_net_ships < 0.0
    assert len(res.timeline_05s) >= 16
    assert min(res.timeline_05s) < 0.0 and res.timeline_05s[-1] > 0.0

    # 2. Planned neutral sitting between owned rear P2 and owned front P1 must NOT freeze P2's ships
    planets_plan = [
        Planet(1, 1, 10.0, 260.0, 160.0, 80.0, 20.0),   # front
        Planet(2, 1, 60.0, 40.0, 160.0, 100.0, 22.0),   # rear
        Planet(3, 0, 15.0, 150.0, 160.0, 50.0, 22.0),   # planned neutral directly on line P2->P1
        Planet(4, 2, 40.0, 360.0, 160.0, 80.0, 20.0),   # enemy striker
    ]
    sim_p = GalconSim(planets_plan, [], use_cpp=True)
    geom_p = StaticMapGeometry(planets_plan)
    t_my_plan = MapTunnels(geom_p, [1, 2, 3])
    t_en_plan = MapTunnels(geom_p, [4])
    res_no_plan = simulate_full_attack(
        sim_p, t_my_plan, player=1, target_id=1, my_tunnels=MapTunnels(geom_p, [1, 2]), en_tunnels=t_en_plan, use_discrete_flow=True
    )
    res_with_plan = simulate_full_attack(
        sim_p,
        t_my_plan,
        player=1,
        target_id=1,
        planned_captures={3: 200.0},  # captured late (5.0s)
        my_tunnels=t_my_plan,
        en_tunnels=t_en_plan,
        use_discrete_flow=True,
    )
    assert res_with_plan.owns_at_end is True
    assert res_with_plan.min_net_ships >= res_no_plan.min_net_ships - 2.0


def test_feed_front_network_topologies_and_cop_urgency() -> None:
    """Verify redesigned tunnel-network FeedFrontMind across key multi-front topologies:
    1. 1:1 multi-hop chain: deep rear P1 (15s) strictly outranks closer rear P2 (15s) via
       tunnel-ETA to enemy CoP urgency bonus, sending to next hop P2 with zero short-hop penalty.
    2. 2:1 triangle: equidistant rear P1 proposes BOTH F1 & F2 and rescues weak top F1 first.
    3. 2:2 split flanks rescue: theater isolation lets strong South rear P2 deviate from South F2
       to rescue weak North F1 (plus unpinned South F2 pitches in).
    4. 2:2 avoid doomed sunk cost: P1 refuses doomed North (5 vs 130) even though closer, and
       reinforces winnable South instead.
    5. 2:2 dual-weak split rescue: big shared home P1(70s) splits rescue across R0 (P1->P2) and
       R1 (P1->P3) on the exact same tick via live multi-round refresh.
    6. 2:3 with planned-capture center neutral: P1 recognizes in-flight neutral capture P4 as a
       new weak center front and feeds P4 immediately.
    """
    from galcon_bot_arena.bots.hivemind import FeedFrontMind, HiveMindBot, HiveMindParams, PassMind

    def _run_t0(planets, fleets=None, *, one_move_per_tick: bool = True):
        sim = GalconSim(planets, fleets or [], width=480.0, height=320.0, allow_redirect=True, use_cpp=True)
        bot = HiveMindBot(
            minds=[FeedFrontMind(), PassMind()],
            params=HiveMindParams(),
            record_trace=True,
            one_move_per_tick=one_move_per_tick,
        )
        bot.reset()
        ords = bot.act(sim, 1)
        return ords, bot.last_decision_trace, sim, bot

    # 1. 1:1 Multi-hop chain: deep rear P1 outranks closer rear P2 on T0, and P2 forwards to P3 on T1!
    ords1, tr1, sim1, bot1 = _run_t0([
        Planet(1, 1, 15.0, 55.0, 160.0, 60.0, 18.0),
        Planet(2, 1, 15.0, 145.0, 160.0, 60.0, 18.0),
        Planet(3, 1, 30.0, 235.0, 160.0, 80.0, 20.0),
        Planet(4, 2, 30.0, 355.0, 160.0, 80.0, 20.0),
        Planet(5, 2, 15.0, 445.0, 160.0, 60.0, 18.0),
    ])
    assert len(ords1) == 1 and isinstance(ords1[0], SendOrder) and ords1[0].src_id == 1 and ords1[0].dst_id == 2, (
        f"1:1 chain T0: deeper P1 must launch first via next hop P2 (1 move/tick), got {ords1}"
    )
    sim1.step({1: ords1, 2: []})
    ords1_t1 = bot1.act(sim1, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 2 and o.dst_id == 3 for o in ords1_t1), (
        f"1:1 chain T1: P2 must forward to P3 on next tick, got {ords1_t1}"
    )

    # 2. 2:1 Triangle: P1 proposes both F1(2) & F2(3) and rescues weak F1(2) first
    ords2, tr2, _, _ = _run_t0([
        Planet(1, 1, 28.0, 90.0, 160.0, 70.0, 19.0),
        Planet(2, 1, 18.0, 220.0, 75.0, 85.0, 21.0),
        Planet(3, 1, 60.0, 220.0, 245.0, 85.0, 21.0),
        Planet(4, 2, 55.0, 355.0, 160.0, 95.0, 22.0),
        Planet(5, 2, 20.0, 440.0, 160.0, 60.0, 18.0),
    ])
    r0_targets = {c.target_id for c in tr2.rounds[0][0] if c.mind_name == "FeedFront" and c.action_type == "send"}
    assert {2, 3}.issubset(r0_targets), f"2:1 must propose one action per (S, F) pair, got targets {r0_targets}"
    assert isinstance(ords2[0], SendOrder) and ords2[0].src_id == 1 and ords2[0].dst_id == 2, (
        f"2:1 must balance weak top front P2 first, got {ords2}"
    )

    # 3. 2:2 Split Flanks Rescue: South rear P2 AND North rear P1 BOTH piggyback 100% -> P3 in ONE
    #    single Galcon multi-select click, while front planet P4 never sends sideways to P3!
    ords3, _, _, _ = _run_t0([
        Planet(1, 1, 12.0, 85.0, 60.0, 60.0, 18.0),
        Planet(2, 1, 25.0, 95.0, 260.0, 65.0, 18.0),
        Planet(3, 1, 18.0, 205.0, 60.0, 90.0, 22.0),
        Planet(4, 1, 72.0, 205.0, 260.0, 85.0, 21.0),
        Planet(5, 2, 52.0, 345.0, 60.0, 90.0, 22.0),
        Planet(6, 2, 28.0, 345.0, 260.0, 75.0, 20.0),
        Planet(7, 2, 15.0, 435.0, 60.0, 60.0, 18.0),
        Planet(8, 2, 10.0, 435.0, 260.0, 55.0, 17.0),
    ])
    assert {o.src_id for o in ords3 if isinstance(o, SendOrder)} == {1, 2}, (
        f"2:2 Rescue: both P2 and P1 must multi-select rescue weak North P3 on T0, got {ords3}"
    )
    assert {o.dst_id for o in ords3 if isinstance(o, SendOrder)} == {3}
    assert {o.percent for o in ords3 if isinstance(o, SendOrder)} == {100}
    assert all(not (isinstance(o, SendOrder) and o.src_id == 4) for o in ords3), (
        f"2:2 Rescue: Front planet P4 must NOT shuttle sideways to P3, got {ords3}"
    )

    # 4. 2:2 Avoid doomed sunk cost (5 vs 130): P1 feeds winnable South P3 instead of doomed North P2
    ords4, _, _, _ = _run_t0([
        Planet(1, 1, 20.0, 95.0, 145.0, 70.0, 19.0),
        Planet(2, 1, 5.0, 210.0, 65.0, 75.0, 20.0),
        Planet(3, 1, 36.0, 210.0, 255.0, 85.0, 21.0),
        Planet(4, 2, 130.0, 340.0, 65.0, 100.0, 24.0),
        Planet(5, 2, 46.0, 340.0, 255.0, 85.0, 21.0),
    ])
    assert len(ords4) == 1 and isinstance(ords4[0], SendOrder) and ords4[0].src_id == 1 and ords4[0].dst_id == 3, (
        f"2:2 Avoid Doomed: P1 must send cleanly to winnable South P3 (not doomed P2), got {ords4}"
    )

    # 5. 2:2 Dual-Weak Split Rescue: P1(70s) sends exact 50% (35s) -> P2 on T0, 100% (35s) -> P3 on T1,
    #    and keeps P2 & P3 evenly balanced across 18 ticks! Also verify multi-move coalescing mode.
    s5_planets = [
        Planet(1, 1, 70.0, 95.0, 160.0, 95.0, 22.0),
        Planet(2, 1, 20.0, 215.0, 60.0, 85.0, 21.0),
        Planet(3, 1, 22.0, 215.0, 260.0, 85.0, 21.0),
        Planet(4, 2, 42.0, 345.0, 60.0, 85.0, 21.0),
        Planet(5, 2, 42.0, 345.0, 260.0, 85.0, 21.0),
    ]
    ords5_t0, _, sim5, bot5 = _run_t0([Planet(**vars(p)) for p in s5_planets])
    assert len(ords5_t0) == 1 and isinstance(ords5_t0[0], SendOrder) and ords5_t0[0].dst_id == 2 and ords5_t0[0].percent == 50, (
        f"2:2 Split Rescue T0: expected exact 50% P1->P2, got {ords5_t0}"
    )
    sim5.step({1: ords5_t0, 2: []})
    ords5_t1 = bot5.act(sim5, 1)
    assert len(ords5_t1) == 1 and isinstance(ords5_t1[0], SendOrder) and ords5_t1[0].dst_id == 3 and ords5_t1[0].percent == 100, (
        f"2:2 Split Rescue T1: expected 100% P1->P3, got {ords5_t1}"
    )
    sim5.step({1: ords5_t1, 2: []})
    for _ in range(16):
        sim5.step({1: bot5.act(sim5, 1), 2: []})
    p2_tot = sim5.planets[2].ships + sum(fl.ships for fl in sim5.fleets.values() if fl.owner == 1 and fl.target == 2)
    p3_tot = sim5.planets[3].ships + sum(fl.ships for fl in sim5.fleets.values() if fl.owner == 1 and fl.target == 3)
    assert abs(p2_tot - p3_tot) <= 3.5, f"2:2 Split Rescue must keep P2 & P3 balanced, got {p2_tot:.1f} vs {p3_tot:.1f}"

    ords5_mm, _, _, _ = _run_t0([Planet(**vars(p)) for p in s5_planets], one_move_per_tick=False)
    assert len(ords5_mm) == 2 and {o.dst_id for o in ords5_mm if isinstance(o, SendOrder)} == {2, 3}

    # 6. 2:3 Even Multi-Front (~128 vs 129): P1(70s) splits 50% -> P3 (T0) and 100% -> P4 (T1),
    #    and inverse-distance enemy allocation keeps P3 & P4 evenly balanced across 18 ticks!
    ords6_t0, _, sim6, bot6 = _run_t0([
        Planet(1, 1, 70.0, 115.0, 160.0, 95.0, 22.0),
        Planet(2, 1, 16.0, 45.0, 100.0, 55.0, 17.0),
        Planet(3, 1, 20.0, 215.0, 95.0, 85.0, 21.0),
        Planet(4, 1, 22.0, 215.0, 225.0, 85.0, 21.0),
        Planet(5, 2, 42.0, 355.0, 55.0, 80.0, 20.0),
        Planet(6, 2, 45.0, 350.0, 160.0, 85.0, 21.0),
        Planet(7, 2, 42.0, 355.0, 265.0, 80.0, 20.0),
        Planet(8, 0, 50.0, 225.0, 160.0, 35.0, 20.0),
    ])
    assert len(ords6_t0) == 1 and isinstance(ords6_t0[0], SendOrder) and ords6_t0[0].src_id == 1 and ords6_t0[0].percent == 50
    first_f = ords6_t0[0].dst_id
    sim6.step({1: ords6_t0, 2: []})
    ords6_t1 = bot6.act(sim6, 1)
    assert len(ords6_t1) == 1 and isinstance(ords6_t1[0], SendOrder) and ords6_t1[0].src_id == 1
    assert {first_f, ords6_t1[0].dst_id} == {3, 4}, f"2:3 Multi-Front must split across P3 & P4 on T0/T1, got {ords6_t0}, {ords6_t1}"
    sim6.step({1: ords6_t1, 2: []})
    for _ in range(16):
        sim6.step({1: bot6.act(sim6, 1), 2: []})
    p3_s6 = sim6.planets[3].ships + sum(fl.ships for fl in sim6.fleets.values() if fl.owner == 1 and fl.target == 3)
    p4_s6 = sim6.planets[4].ships + sum(fl.ships for fl in sim6.fleets.values() if fl.owner == 1 and fl.target == 4)
    assert abs(p3_s6 - p4_s6) <= 4.0, f"2:3 Multi-Front must keep P3 & P4 evenly balanced, got {p3_s6:.1f} vs {p4_s6:.1f}"

    # 7. 2:3 With Planned-Capture Center Neutral P4 + Obstacle P8 blocking P1->P2:
    #    P1 routes around dead-center obstacle P8 through planned-capture P4 (zero direct P1->P2 sends!)
    ords7, _, _, _ = _run_t0(
        [
            Planet(1, 1, 40.0, 85.0, 160.0, 85.0, 21.0),
            Planet(2, 1, 28.0, 205.0, 65.0, 80.0, 20.0),
            Planet(3, 1, 28.0, 205.0, 255.0, 80.0, 20.0),
            Planet(4, 0, 1.0, 235.0, 160.0, 95.0, 22.0),
            Planet(5, 2, 26.0, 365.0, 55.0, 75.0, 20.0),
            Planet(6, 2, 42.0, 365.0, 160.0, 90.0, 22.0),
            Planet(7, 2, 26.0, 365.0, 265.0, 75.0, 20.0),
            Planet(8, 0, 35.0, 150.0, 105.0, 40.0, 18.0),
        ],
        [Fleet(id=900, owner=1, ships=3.0, x=198.0, y=160.0, source=1, target=4, radius=2.0, num_units=3)],
    )
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 4 for o in ords7), (
        f"2:3 Planned Front: P1 must route through planned-capture P4, got {ords7}"
    )
    assert all(not (isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 2) for o in ords7), (
        f"2:3 Planned Front: P1->P2 must avoid dead-center obstacle P8 via P4, got {ords7}"
    )


def test_one_move_per_tick_galcon_legality_and_snap_regrade() -> None:
    """Verify HiveMindBot's default-on ``one_move_per_tick=True`` mode:
    1. ``exact_send_percent`` never double-rounds up (70s wanting 39s stays at 55%, not 60%).
    2. Snap-and-regrade piggybacking: Round 0 sends P1->P3 @ 50%; Round 1 snaps P2->P3 (wanting 100%)
       down to 50% so P1 & P2 share one Galcon click, while a sensitive small 2s send is NOT snapped UP.
    3. Joint Send + Redirect to the SAME target in the SAME tick (Galcon & MiniZero
       ``multiselect_allow_joint=True``), both Redir->Send and Send->Redir.
    4. Multi-leg Round 0 preservation: primary leg executes at its exact unmodified percentage,
       never warping sensitive percentages.
    5. Full 40-tick 16p match invariant: every tick has <=1 distinct dst_id across sends+redirects,
       <=1 distinct send percent, unique src_ids, and unique fleet_ids.
    """
    from galcon_bot_arena.bots import make_bot
    from galcon_bot_arena.bots.hivemind import HiveMindBot, HiveMindParams, PassMind
    from galcon_bot_arena.bots.hivemind.core import Action, Mind, SendLeg, exact_send_percent
    from galcon_bot_arena.sim import generate_galcon_map

    # 1. exact_send_percent idempotence (no overshoot from 55% to 60%!)
    assert exact_send_percent(70.0, 39.0, 0.0) == (55, 39.0)
    assert exact_send_percent(70.0, 35.0, 0.0) == (50, 35.0)

    # 2. Snap-and-regrade: P1 sends 50% -> P3 in R0; P2 (wanting 100% -> P3) snaps to 50% and joins!
    #    P4 (wanting only 2s -> P3 out of 40s = 5%) must NOT be snapped UP to 50% (20s)!
    class _SnapTestMind(Mind):
        name = "SnapTest"

        def suggest_actions(self, ctx):
            out = []
            if ctx.live_ships.get(1, 0.0) >= 35.0:
                out.append(Action.make_send(priority=30.0, mind=self.name, description="p1_half", target_id=3, legs=[SendLeg(1, 35.0, use_tunnel=False)]))
            if ctx.live_ships.get(2, 0.0) >= 20.0:
                out.append(Action.make_send(priority=20.0, mind=self.name, description="p2_full", target_id=3, legs=[SendLeg(2, 20.0, use_tunnel=False)]))
            if ctx.live_ships.get(4, 0.0) >= 40.0:
                out.append(Action.make_send(priority=15.0, mind=self.name, description="p4_tiny", target_id=3, legs=[SendLeg(4, 2.0, use_tunnel=False)]))
            if ctx.live_ships.get(5, 0.0) >= 20.0:
                out.append(Action.make_send(priority=25.0, mind=self.name, description="p5_other_dst", target_id=6, legs=[SendLeg(5, 20.0, use_tunnel=False)]))
            return out

    sim_s = GalconSim(
        [
            Planet(1, 1, 70.0, 80.0, 80.0, 80.0, 20.0),
            Planet(2, 1, 20.0, 80.0, 160.0, 60.0, 18.0),
            Planet(3, 1, 20.0, 220.0, 120.0, 80.0, 20.0),
            Planet(4, 1, 40.0, 80.0, 240.0, 60.0, 18.0),
            Planet(5, 1, 20.0, 140.0, 260.0, 60.0, 18.0),
            Planet(6, 2, 50.0, 380.0, 160.0, 80.0, 20.0),
        ],
        [],
        allow_redirect=True,
        use_cpp=True,
    )
    bot_s = HiveMindBot(minds=[_SnapTestMind(), PassMind()], one_move_per_tick=True, record_trace=True)
    ords_s = bot_s.act(sim_s, 1)
    assert {(o.src_id, o.dst_id, o.percent) for o in ords_s if isinstance(o, SendOrder)} == {
        (1, 3, 50),
        (2, 3, 50),
    }, f"Expected P1 & snapped P2 at 50% -> P3 (rejecting tiny P4 snap-UP and other-dst P5), got {ords_s}"

    # 3. Joint Send + Redirect to the SAME target in the SAME tick (both R0=Redir->R1=Send and R0=Send->R1=Redir)
    class _JointTestMind(Mind):
        name = "JointTest"

        def __init__(self, redir_first: bool):
            self.redir_first = redir_first

        def suggest_actions(self, ctx):
            out = []
            if 501 not in ctx.redirected_fleets:
                out.append(
                    Action.make_redirect(
                        priority=40.0 if self.redir_first else 20.0,
                        mind=self.name,
                        description="redir_to_3",
                        target_id=3,
                        fleet_ids=[501],
                    )
                )
            if ctx.live_ships.get(1, 0.0) >= 20.0:
                out.append(
                    Action.make_send(
                        priority=20.0 if self.redir_first else 40.0,
                        mind=self.name,
                        description="send_to_3",
                        target_id=3,
                        legs=[SendLeg(1, 10.0, use_tunnel=False)],
                    )
                )
            if 502 not in ctx.redirected_fleets:
                out.append(Action.make_redirect(priority=10.0, mind=self.name, description="redir_other_dst", target_id=6, fleet_ids=[502]))
            return out

    for redir_first in (True, False):
        sim_j = GalconSim(
            [
                Planet(1, 1, 20.0, 80.0, 120.0, 80.0, 20.0),
                Planet(3, 1, 20.0, 220.0, 120.0, 80.0, 20.0),
                Planet(6, 2, 50.0, 380.0, 160.0, 80.0, 20.0),
            ],
            [
                Fleet(id=501, owner=1, ships=10.0, x=150.0, y=80.0, source=1, target=6, radius=3.0, num_units=1),
                Fleet(id=502, owner=1, ships=10.0, x=150.0, y=200.0, source=1, target=1, radius=3.0, num_units=1),
            ],
            allow_redirect=True,
            use_cpp=True,
        )
        bot_j = HiveMindBot(minds=[_JointTestMind(redir_first), PassMind()], one_move_per_tick=True)
        ords_j = bot_j.act(sim_j, 1)
        sends_j = [o for o in ords_j if isinstance(o, SendOrder)]
        redirs_j = [o for o in ords_j if isinstance(o, RedirOrder)]
        assert len(sends_j) == 1 and (sends_j[0].src_id, sends_j[0].dst_id, sends_j[0].percent) == (1, 3, 50)
        assert len(redirs_j) == 1 and (redirs_j[0].fleet_id, redirs_j[0].dst_id) == (501, 3)

    # 4. Multi-leg Round 0 preservation: P1 needs 40% (12s/30s) & P2 needs 75% (15s/20s) ->
    #    R0 executes P1 at EXACT 40% (never warping P1!), and R1 snaps P2 down to 40% (8s) for free early help!
    class _MultiLegMind(Mind):
        name = "MultiLeg"

        def suggest_actions(self, ctx):
            legs = []
            if ctx.live_ships.get(1, 0.0) >= 12.0:
                legs.append(SendLeg(1, 12.0, use_tunnel=False))
            if ctx.live_ships.get(2, 0.0) >= 15.0:
                legs.append(SendLeg(2, 15.0, use_tunnel=False))
            return [Action.make_send(priority=50.0, mind=self.name, description="joint_def", target_id=3, legs=legs)] if legs else []

    sim_m = GalconSim(
        [
            Planet(1, 1, 30.0, 80.0, 80.0, 80.0, 20.0),
            Planet(2, 1, 20.0, 80.0, 180.0, 60.0, 18.0),
            Planet(3, 1, 10.0, 220.0, 130.0, 80.0, 20.0),
            Planet(4, 2, 50.0, 380.0, 130.0, 80.0, 20.0),
        ],
        [],
        allow_redirect=True,
        use_cpp=True,
    )
    bot_m = HiveMindBot(minds=[_MultiLegMind(), PassMind()], one_move_per_tick=True)
    ords_m = bot_m.act(sim_m, 1)
    assert {(o.src_id, o.dst_id, o.percent) for o in ords_m if isinstance(o, SendOrder)} == {
        (1, 3, 40),
        (2, 3, 40),
    }, f"Expected R0 P1 at exact 40% + R1 snapped P2 at 40%, got {ords_m}"

    # 5. Full 40-tick 16p match Galcon single-move invariant on default HiveMindBot
    sim_g = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=60, use_cpp=True)
    hm = HiveMindBot(params=HiveMindParams())
    opp = make_bot("waffleopt")
    hm.reset()
    opp.reset()
    assert hm.one_move_per_tick is True
    for t in range(40):
        ords = hm.act(sim_g, 1)
        dsts = {o.dst_id for o in ords}
        pcts = {o.percent for o in ords if isinstance(o, SendOrder)}
        srcs = [o.src_id for o in ords if isinstance(o, SendOrder)]
        fids = [o.fleet_id for o in ords if isinstance(o, RedirOrder)]
        assert len(dsts) <= 1, f"Tick {t}: multiple destinations in 1-move mode: {ords}"
        assert len(pcts) <= 1, f"Tick {t}: multiple send percentages in 1-move mode: {ords}"
        assert len(srcs) == len(set(srcs)), f"Tick {t}: duplicate source planet in 1-move mode: {ords}"
        assert len(fids) == len(set(fids)), f"Tick {t}: duplicate fleet redirect in 1-move mode: {ords}"
        sim_g.step({1: ords, 2: opp.act(sim_g, 2)})
        if sim_g.done:
            break


def test_quantize_before_grade_and_feedfront_detour_calibration() -> None:
    """Verify:
    1. All three ``SendLeg.rounding`` modes (``at_least``, ``nearest``, ``at_most``) and
       ``at_least`` + ``at_most`` consolidation floor protection.
    2. Pre-grade quantization: consolidation sums ideal ships BEFORE rounding (1s + 2s on 100s
       planet -> 5% = 5s, NOT double-rounded 10% = 10s), and graders see exact quantized
       ``actual_ships`` / ``percent`` (zero regrading, real 5% Galcon guardrail on output).
    3. ``FeedFront`` closest-front depth anchor (cannot game base priority by picking a farther
       front) + Tab 5 detour calibration (exact Tab 5 detours to P3; +70px wider or weaker P4
       keeps P2 on its own closer front P4).
    """
    from galcon_bot_arena.bots.hivemind import FeedFrontMind, HiveMindBot, HiveMindParams, PassMind
    from galcon_bot_arena.bots.hivemind.core import Action, Mind, Plan, SendLeg, quantize_send_percent

    # 1. All 3 rounding modes + at_least+at_most floor protection
    assert quantize_send_percent(100.0, 94.5, 0.0, rounding="at_most") == (90, 90.0)
    assert quantize_send_percent(100.0, 94.5, 0.0, rounding="at_least") == (95, 95.0)
    assert quantize_send_percent(70.0, 35.3, 0.0, rounding="nearest") == (50, 35.0)
    assert quantize_send_percent(100.0, 3.0, 0.0, rounding="at_most", min_ships=2.0) == (5, 5.0)

    # 2. Consolidate ideal ships BEFORE quantizing, and confirm graders see quantized actual_ships!
    seen_in_grader: List[Tuple[str, int, float, float]] = []

    class _TwoTinyTunnelMind(Mind):
        name = "TinyTunnel"

        def suggest_actions(self, ctx):
            return [
                Action.make_send(
                    priority=10.0,
                    mind=self.name,
                    description="hop_a",
                    target_id=2,
                    legs=[SendLeg(1, 1.0, use_tunnel=False, rounding="at_least")],
                    plans=[Plan(self.name, "expand_capture", 2)],
                    ship_merge="sum",
                    prio_merge="sum",
                ),
                Action.make_send(
                    priority=8.0,
                    mind=self.name,
                    description="hop_b",
                    target_id=2,
                    legs=[SendLeg(1, 2.0, use_tunnel=False, rounding="at_least")],
                    plans=[Plan(self.name, "expand_relay", 3)],
                    ship_merge="sum",
                    prio_merge="sum",
                ),
            ]

    class _InspectGraderMind(Mind):
        name = "InspectGrader"

        def grade_action(self, action, ctx):
            if action.action_type == "send" and action.send_legs:
                lg = action.send_legs[0]
                seen_in_grader.append(
                    (
                        action.description,
                        int(lg.percent),
                        float(lg.desired_ships),
                        float(lg.ideal_ships if lg.ideal_ships is not None else -1.0),
                    )
                )
            return None

    sim_q = GalconSim(
        [
            Planet(1, 1, 100.0, 80.0, 160.0, 100.0, 24.0),
            Planet(2, 0, 1.0, 180.0, 160.0, 60.0, 18.0),
            Planet(3, 0, 1.0, 280.0, 160.0, 60.0, 18.0),
            Planet(4, 2, 100.0, 420.0, 160.0, 100.0, 24.0),
        ],
        [],
        allow_redirect=True,
        use_cpp=True,
    )
    bot_q = HiveMindBot(minds=[_TwoTinyTunnelMind(), _InspectGraderMind(), PassMind()])
    ords_q = bot_q.act(sim_q, 1)
    # Consolidated 1.0 + 2.0 = 3.0 ideal ships -> quantized ONCE to 5% (5.0 ships), NOT 10% (10.0)!
    assert len(ords_q) == 1 and isinstance(ords_q[0], SendOrder) and ords_q[0].percent == 5, (
        f"Expected 1s + 2s consolidated before rounding to 5% (5s), got {ords_q}"
    )
    assert any(pct == 5 and abs(sh - 5.0) < 1e-6 and abs(ideal - 3.0) < 1e-6 for _, pct, sh, ideal in seen_in_grader), (
        f"Grader must see quantized 5% / 5.0 actual_ships (ideal=3.0), saw {seen_in_grader}"
    )

    # 3. FeedFront closest-front depth anchor + Tab 5 detour calibration
    base_tab5 = [
        Planet(1, 1, 12.0, 85.0, 60.0, 60.0, 18.0),
        Planet(2, 1, 25.0, 95.0, 260.0, 65.0, 18.0),
        Planet(3, 1, 18.0, 205.0, 60.0, 90.0, 22.0),
        Planet(4, 1, 72.0, 205.0, 260.0, 85.0, 21.0),
        Planet(5, 2, 52.0, 345.0, 60.0, 90.0, 22.0),
        Planet(6, 2, 28.0, 345.0, 260.0, 75.0, 20.0),
        Planet(7, 2, 15.0, 435.0, 60.0, 60.0, 18.0),
        Planet(8, 2, 10.0, 435.0, 260.0, 55.0, 17.0),
    ]

    def _p2_best_dst(planets_in):
        s_t = GalconSim(planets_in, [], width=480.0, height=380.0, allow_redirect=True, use_cpp=True)
        b_t = HiveMindBot(minds=[FeedFrontMind(), PassMind()], params=HiveMindParams(), record_trace=True)
        b_t.reset()
        b_t.act(s_t, 1)
        p2_cands = [
            c for c in b_t.last_decision_trace.rounds[0][0]
            if c.mind_name == "FeedFront" and c.send_legs and c.send_legs[0].src_id == 2
        ]
        p2_cands.sort(key=lambda a: a.overall_priority(), reverse=True)
        return p2_cands[0].target_id, p2_cands

    # 3a. Exact Tab 5 (~75% of cutoff): P2 detours to rescue weak North P3
    dst_exact, _ = _p2_best_dst([Planet(**vars(p)) for p in base_tab5])
    assert dst_exact == 3, f"Tab 5 exact: expected P2->P3 rescue, got P2->P{dst_exact}"

    # 3b. Wider separation (+70px): detour exceeds cutoff -> P2 stays on own closer front P4!
    far_tab5 = [Planet(**vars(p)) for p in base_tab5]
    for p in far_tab5:
        if p.id in (2, 4, 6, 8):
            p.y += 70.0
    dst_far, _ = _p2_best_dst(far_tab5)
    assert dst_far == 4, f"Tab 5 +70px wider: expected P2 to feed own closer front P4, got P2->P{dst_far}"

    # 3c. Moderately weaker South front P4 (45s vs 38s): P2 feeds own closer front P4!
    mod_tab5 = [Planet(**vars(p)) for p in base_tab5]
    for p in mod_tab5:
        if p.id == 4:
            p.ships = 45.0
    dst_mod, _ = _p2_best_dst(mod_tab5)
    assert dst_mod == 4, f"Tab 5 weaker P4(45s): expected P2->P4, got P2->P{dst_mod}"
