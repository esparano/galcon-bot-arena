"""Unit tests for HiveMind v2 modules (tunnels, timelines, FullAttack, Propose+Grade Minds, bot)."""

from __future__ import annotations

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.bots.hivemind import (
    Action,
    CenterControlMind,
    ClusterControlMind,
    DefendRushMind,
    HiveMindBot,
    HiveMindParams,
    LinearWeightPolicy,
    Mind,
    MindWeights,
    Opinion,
    OvercaptureMind,
    PressureMind,
    RedirectDefenseMind,
    RedirectStabilityMind,
    SendLeg,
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

    # With 15 neutral ships (exceeding the 12.6 payback before P3 arrives), P1 cannot hold it!
    sim.planets[2].ships = 15.0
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
    for opp_name in ("pass", "greedy"):
        sim = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, use_cpp=True)
        h = make_bot("hivemind")
        o = make_bot(opp_name)
        h.reset()
        o.reset()
        while not sim.done and sim.tick < sim.max_ticks:
            sim.step({1: h.act(sim, 1), 2: o.act(sim, 2)})
        assert sim.winner() == 1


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
    bot = HiveMindBot()
    orders = bot.act(sim, player=1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 101 and o.dst_id == 3 for o in orders)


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
    bot = HiveMindBot(record_trace=True)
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
        "RedirectDefense",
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
    bot = HiveMindBot(record_trace=True)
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
    # Friendly cluster P1 (nearest, d~30), P2 (mid, d~70), P3 (far, d~110) near an enemy 50-ship fleet
    planets = [
        Planet(1, 1, 50.0, 160.0, 160.0, 50.0, 18.0),
        Planet(2, 1, 50.0, 120.0, 160.0, 50.0, 18.0),
        Planet(3, 1, 50.0, 80.0, 160.0, 50.0, 18.0),
        Planet(4, 2, 50.0, 420.0, 160.0, 100.0, 24.0),
    ]
    en_fl = Fleet(
        id=801,
        owner=2,
        ships=50.0,
        x=210.0,
        y=160.0,
        source=4,
        target=4,  # Not explicitly aimed at P1..P3 -> RedirectDefenseMind handles cluster cover!
        radius=5.0,
        num_units=1,
        units=[[210.0, 160.0]],
        unit_headings=[[-1.0, 0.0]],
    )
    sim = GalconSim(planets, [en_fl], allow_redirect=True, use_cpp=True)
    par = HiveMindParams(
        redir_def_range=160.0,
        redir_def_falloff_scale=50.0,
        redir_def_falloff_exp=1.8,
        redir_def_coverage=0.80,
        redir_def_prod_credit=0.0,
        redir_def_max_reserve_frac=0.80,
    )
    cover = compute_cluster_tie_down(
        sim,
        defender_owner=1,
        attacker_fleets=[en_fl],
        attack_range=par.redir_def_range,
        falloff_scale=par.redir_def_falloff_scale,
        falloff_exp=par.redir_def_falloff_exp,
        coverage_ratio=par.redir_def_coverage,
        prod_credit=par.redir_def_prod_credit,
        max_reserve_frac=par.redir_def_max_reserve_frac,
        min_fleet_ships=par.redir_def_min_fleet_ships,
    )
    # Nearest planet reserves strictly more than next-nearest, which reserves more than farthest,
    # and total reserved stops cleanly at coverage * fleet_ships (40.0).
    r1 = cover.reserved_by_planet[1]
    r2 = cover.reserved_by_planet[2]
    r3 = cover.reserved_by_planet[3]
    assert r1 > r2 > r3 > 0.0
    assert abs((r1 + r2 + r3) - 40.0) < 0.5

    # Verify RedirectDefenseMind applies reservations and penalizes draining the covered cluster
    geom = StaticMapGeometry(planets)
    from galcon_bot_arena.bots.hivemind.core import HiveContext

    ctx = HiveContext(
        sim=sim,
        player=1,
        opp=2,
        tunnels=MapTunnels(geom, [1, 2, 3, 4]),
        timelines=build_planet_timelines(sim, 1),
        params=par,
        live_ships={1: 50.0, 2: 50.0, 3: 50.0},
    )
    rd_mind = RedirectDefenseMind()
    rd_mind.prepare(ctx)
    assert ctx.reservations.get(1) > ctx.reservations.get(2) > 0.0
    drain_action = Action.make_send(
        priority=10.0,
        mind="Attack",
        description="drain P1",
        target_id=4,
        legs=[SendLeg(src_id=1, desired_ships=20.0)],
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



