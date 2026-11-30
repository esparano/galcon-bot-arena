"""Unit tests for the modular MinimaxExpandMind engine (expand/, TunnelCache, Full-Attack)."""

from __future__ import annotations

from galcon_bot_arena.bots.hivemind import HiveMindBot
from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
from galcon_bot_arena.bots.hivemind.tunnels import MapTunnels, StaticMapGeometry
from galcon_bot_arena.sim import Fleet, GalconSim, Planet, RedirOrder, SendOrder, generate_galcon_map


def test_minimax_expand_closed_opening_and_rush_guard() -> None:
    """MinimaxExpandMind takes rush-proof closed opening (Seed 2001: P22 -> P23) and stops at rush line."""
    from galcon_bot_arena.bots.hivemind import AttackMind, DefendMind, DefendRushMind, FeedFrontMind, PassMind, SurrenderMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind

    ps = generate_galcon_map(seed=2001, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    bot = HiveMindBot(
        minds=[SurrenderMind(), DefendMind(), DefendRushMind(), FeedFrontMind(), MinimaxExpandMind(), AttackMind(), PassMind()],
        record_trace=True,
    )
    orders = bot.act(sim, 1)
    assert orders, "Expected opening orders on closed 26p Seed 2001"
    tr = bot.last_decision_trace
    assert tr is not None
    expand_targets = [a.target_id for a in tr.chosen if a.has_tag("expand")]
    assert 22 in expand_targets, f"Expected P22 (21s/83p) in opening expansions, got {expand_targets}"
    assert 4 not in expand_targets and 12 not in expand_targets and 13 not in expand_targets, (
        f"Should reject risky P4/P12/P13 on tick 0, got {expand_targets}"
    )


def test_tunnel_cache_arbitrary_size_and_owned_rows_exactness() -> None:
    """TunnelCache handles >64 planets without overflow and owned-rows MapTunnels matches full Floyd-Warshall."""
    from galcon_bot_arena.bots.hivemind.tunnels import MapTunnels, StaticMapGeometry, TunnelCache

    # 1. Exact equivalence vs full O(N^3) Floyd-Warshall across ALL (i, j) pairs (owned + neutral)
    ps26 = generate_galcon_map(seed=2001, num_planets=26, width=618.0, height=412.0, symmetric=True)
    geom26 = StaticMapGeometry(ps26)
    tc26 = TunnelCache(geom26)
    tc26.begin_frame()
    sub_ids = [1, 22, 23, 26, 4]
    mt = tc26.get(sub_ids)
    # Cache hit on exact same set
    mt_hit = tc26.get(sub_ids)
    assert mt_hit is mt
    assert tc26.frame_hits == 1
    # 1-planet superset uses incremental rebuild (not full)
    mt_plus = tc26.get(sub_ids + [18])
    assert tc26.frame_incremental_rebuilds >= 1

    # Naive O(N^3) reference Floyd-Warshall over `sub_ids`
    n = geom26.n
    ref = [row[:] for row in geom26.direct_dist]
    for pid in sub_ids:
        k = geom26.id_to_idx[pid]
        for i in range(n):
            for j in range(n):
                if ref[i][k] + ref[k][j] < ref[i][j] - 1e-5:
                    ref[i][j] = ref[i][k] + ref[k][j]
    for i, pi in enumerate(geom26.planet_ids):
        for j, pj in enumerate(geom26.planet_ids):
            assert abs(mt.dist(pi, pj) - ref[i][j]) < 1e-4, f"Mismatch on ({pi}->{pj})"

    # 2. >64 planets (72 planets): arbitrary-precision Python int bitmask works with zero overflow
    ps72 = [
        Planet(pid, 1 if pid == 1 else (2 if pid == 72 else 0), 50.0, float((pid % 12) * 55), float((pid // 12) * 55), 60.0, 16.0)
        for pid in range(1, 73)
    ]
    geom72 = StaticMapGeometry(ps72)
    tc72 = TunnelCache(geom72)
    tc72.begin_frame()
    t72_a = tc72.get([1, 65, 70, 72])
    t72_b = tc72.get([1, 65, 70, 72])
    assert t72_a is t72_b
    assert t72_a.tunnel_mask > (1 << 64)
    assert tc72.frame_hits == 1
    tc72.clear()
    assert tc72.frame_stats()["cache_size"] == 0


def test_minimax_enemy_rush_tunnel_bound_and_horizon_stalemate() -> None:
    """Enclosing-circle pessimistic bound catches Seed 2012 P11->P17 and horizon T solves stalemate."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
    from galcon_bot_arena.bots.hivemind.minimax_expand import (
        MinimaxExpandMind,
        _ExpandState,
        _apply_expand,
        _check_condition1_safety,
        _eval_horizon_lead,
        compute_horizon_T,
    )
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. Seed 2012 Frame 0 P17 fails under enemy P11 (0s/94p) tunnel rush; expensive neutrals skip in O(1)
    ps = generate_galcon_map(seed=2012, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    geom = StaticMapGeometry(list(sim.planets.values()))
    tc = TunnelCache(geom)
    tc.begin_frame()
    ctx = HiveContext(
        sim=sim, player=1, opp=2,
        tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1),
        reservations=ShipReservations(),
        live_ships={1: 100.0},
        my_tunnels=tc.get([1]),
        en_tunnels=tc.get([2]),
        tunnel_cache=tc,
        my_total_ships=100.0, en_total_ships=100.0,
        my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind()
    tctx, root = mm._build_state(ctx)
    p17_idx = tctx.id_to_idx[17]
    nxt, _ = _apply_expand(tctx, root, 1, 1, p17_idx)
    safe, eff, _widx = _check_condition1_safety(
        tctx, nxt, 1, margin=4.0, gained_idx=p17_idx, gained_cost=root.ships[p17_idx], root_player=1
    )
    assert not safe and eff < 0.0, f"Expected P17 to fail under enemy P11 tunnel rush, got safe={safe}, eff={eff}"
    assert tctx.enemy_tunnel_exact_calls >= 1

    # 2. Projected ship lead at horizon T: 2 x (15s/50p) beats 1 x (5s/50p) at T=30s
    p_list = [
        Planet(1, 1, 95.0, 50.0, 100.0, 100.0, 22.0),
        Planet(2, 1, 1.0, 80.0, 100.0, 50.0, 18.0),   # Us took 1 efficient (5s/50p) -> 95+1 = 96 ships, 150p
        Planet(3, 2, 70.0, 550.0, 100.0, 100.0, 22.0),
        Planet(4, 2, 1.0, 520.0, 80.0, 50.0, 18.0),   # Enemy took 2 x (15s/50p) -> 70+1+1 = 72 ships, 200p
        Planet(5, 2, 1.0, 520.0, 120.0, 50.0, 18.0),
    ]
    sim_s = GalconSim(p_list, [], width=618.0, height=412.0, allow_redirect=False, use_cpp=True)
    g_s = StaticMapGeometry(p_list)
    tc_s = TunnelCache(g_s)
    ctx_s = HiveContext(
        sim=sim_s, player=1, opp=2,
        tunnels=tc_s.get([1, 2, 3, 4, 5]),
        timelines=build_planet_timelines(sim_s, 1),
        reservations=ShipReservations(),
        live_ships={1: 95.0, 2: 1.0},
        my_tunnels=tc_s.get([1, 2]),
        en_tunnels=tc_s.get([3, 4, 5]),
        tunnel_cache=tc_s,
    )
    tctx_s, st_s = mm._build_state(ctx_s)
    # At T=30s: Us = 96 + 3*30 = 186; Enemy = 72 + 4*30 = 192 -> negative lead for Us (-6)
    lead_30 = _eval_horizon_lead(tctx_s, st_s, 1, horizon_T=30.0)
    assert lead_30 < 0.0, f"Expected enemy's +50p to overtake +24 ship lead by T=30s, got {lead_30}"

    # Horizon T shrinks when ahead on both ships & prod, and ignores float pressure
    t_even = compute_horizon_T(sim_s, 1, 2, my_total_prod=100.0, en_total_prod=100.0, my_total_ships=100.0, en_total_ships=100.0)
    t_ahead = compute_horizon_T(sim_s, 1, 2, my_total_prod=200.0, en_total_prod=100.0, my_total_ships=180.0, en_total_ships=100.0)
    assert t_ahead < t_even and t_ahead >= 8.0


def test_minimax_single_send_ordering_and_tick1_landing_tail() -> None:
    """Single-send emits highest-prod branch first, and Tick-1 landing tail prevents P1 double-sends."""
    from galcon_bot_arena.bots.hivemind import PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind

    # 1. Seed 2012 Frame 0: emits ONLY 1 send (highest total-prod branch P15+P21=147p, not P12=94p too)
    ps = generate_galcon_map(seed=2012, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    mm = MinimaxExpandMind()
    bot = HiveMindBot(minds=[mm, PassMind()], record_trace=True)
    orders = bot.act(sim, 1)
    assert len(orders) == 1, f"Expected single highest-prod branch send on Tick 0, got {orders}"
    assert orders[0].dst_id == 15 and orders[0].percent % 5 == 0

    # 2. Landing-tail relay accounting: P22 just flipped to P1 (1 ship) with 14 ships landing in 0.15s,
    #    and P23 (12s/61p) sits right behind P22 -> P1 must NOT double-send!
    p1 = Planet(1, 1, 65.0, 80.0, 200.0, 100.0, 22.0)
    p22 = Planet(22, 1, 1.0, 150.0, 200.0, 83.0, 20.0)
    p23 = Planet(23, 0, 12.0, 220.0, 200.0, 61.0, 18.0)
    p2 = Planet(2, 2, 100.0, 540.0, 200.0, 100.0, 22.0)
    tail_fl = Fleet(
        id=99, owner=1, ships=14.0,
        x=124.0, y=200.0, source=1, target=22,
        radius=4.0,
    )
    sim_t1 = GalconSim([p1, p22, p23, p2], [tail_fl], width=618.0, height=412.0, allow_redirect=False, use_cpp=True)
    mm_t1 = MinimaxExpandMind()
    bot_t1 = HiveMindBot(minds=[mm_t1, PassMind()], record_trace=True)
    orders_t1 = bot_t1.act(sim_t1, 1)
    assert not any(o.src_id == 1 for o in orders_t1), (
        f"P1 should NOT double-send when P22 already has 14 relay ships landing in 0.15s! Got {orders_t1}"
    )


def test_minimax_phase0_rush_punish_via_neutral_tunnel() -> None:
    """Phase 0 Rush-Punish detects winning rush through a cheap neutral tunnel around an obstacle."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind, _check_condition3_rush_punish
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # P1 (100s) -> huge blocking obstacle P4 (90s neutral) directly in line with P2 (60s enemy).
    # Cheap neutral P3 (1s/80p) slightly off-axis lets P1 tunnel around P4 much faster!
    planets = [
        Planet(1, 1, 100.0, 60.0, 200.0, 100.0, 22.0),
        Planet(4, 0, 90.0, 260.0, 200.0, 20.0, 30.0),
        Planet(3, 0, 1.0, 260.0, 145.0, 80.0, 22.0),
        Planet(2, 2, 60.0, 460.0, 200.0, 100.0, 22.0),
    ]
    sim = GalconSim(planets, [], width=618.0, height=412.0, allow_redirect=False, use_cpp=True)
    geom = StaticMapGeometry(planets)
    tc = TunnelCache(geom)
    ctx = HiveContext(
        sim=sim, player=1, opp=2,
        tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1),
        reservations=ShipReservations(),
        live_ships={1: 100.0},
        my_tunnels=tc.get([1]),
        en_tunnels=tc.get([2]),
        tunnel_cache=tc,
    )
    mm = MinimaxExpandMind()
    tctx, root = mm._build_state(ctx)
    rush = _check_condition3_rush_punish(tctx, root, 1, rush_win_margin=10.0)
    assert rush is not None, "Expected Phase 0 Rush-Punish to trigger against weakened P2"
    en_idx, win_m, via_n = rush
    assert tctx.planet_ids[en_idx] == 2
    assert win_m > 10.0
    assert via_n is not None and tctx.planet_ids[via_n] == 3, (
        f"Expected rush to tunnel via cheap P3 around obstacle P4, got via_n={via_n}"
    )


def test_minimax_ship_unit_leaf_score_rejects_far_p18_and_junk() -> None:
    """Ship-unit leaf score (regen over d_CoM - t_cap + w_ship * ships) rejects far P18/P17 and slow junk."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
    from galcon_bot_arena.bots.hivemind.minimax_expand import (
        MinimaxExpandMind,
        _apply_expand,
        _eval_leaf_score,
    )
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    ps = generate_galcon_map(seed=2001, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    geom = StaticMapGeometry(list(sim.planets.values()))
    tc = TunnelCache(geom)
    ctx = HiveContext(
        sim=sim, player=1, opp=2,
        tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1),
        reservations=ShipReservations(),
        live_ships={1: 100.0},
        my_tunnels=tc.get([1]),
        en_tunnels=tc.get([2]),
        tunnel_cache=tc,
        my_total_ships=100.0, en_total_ships=100.0,
        my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind(w_ship=0.5)
    tctx, root = mm._build_state(ctx)

    s_root = _eval_leaf_score(tctx, root, 1, w_ship=0.5)
    assert abs(s_root) < 1e-6

    st22, _ = _apply_expand(tctx, root, 1, 1, tctx.id_to_idx[22], 0.0)
    st18, _ = _apply_expand(tctx, root, 1, 1, tctx.id_to_idx[18], 0.0)
    st6, _ = _apply_expand(tctx, root, 1, 1, tctx.id_to_idx[6], 0.0)

    sc22 = _eval_leaf_score(tctx, st22, 1, w_ship=0.5)
    sc18 = _eval_leaf_score(tctx, st18, 1, w_ship=0.5)
    sc6 = _eval_leaf_score(tctx, st6, 1, w_ship=0.5)
    assert sc22 > 3.0, f"Expected close high-prod P22 strongly positive, got {sc22}"
    assert sc18 < 0.0, f"Expected 4.66s-away P18 negative on its own, got {sc18}"
    assert sc6 < -5.0, f"Expected slow 44s junk P6 strongly negative, got {sc6}"

    # Multi-ply t_cap: P22 + P23 (via P22) beats P21 + P17 (4.91s) cleanly!
    st_mix, _ = _apply_expand(tctx, st22, 2, 1, tctx.id_to_idx[21], 0.0)
    st_mix, _ = _apply_expand(tctx, st_mix, 1, 1, tctx.id_to_idx[23], 0.0)
    st_mix, _ = _apply_expand(tctx, st_mix, 2, 1, tctx.id_to_idx[17], 0.25 * tctx.speed)
    sc_mix = _eval_leaf_score(tctx, st_mix, 1, w_ship=0.5)
    assert sc_mix > 4.0, f"Expected P22+P23 to beat P21+P17 cleanly, got {sc_mix}"


def test_minimax_redirect_on_feint_proof_and_abort_mirror() -> None:
    """Redirect ON must never be baited by an unlanded enemy neutral feint, yet can pre-launch
    abortable conditional mirrors (crashing strictly after enemy) and abort-redirect on pullback!"""
    from galcon_bot_arena.bots.hivemind import HiveMindBot, PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind

    # 1. Seed 29523 Enemy Feint -> terrible P16 (39s/27p):
    #    - Under Redirect ON, Frame 1 must NOT trigger suicidal 100% Rush-Punish!
    #    - Under Redirect OFF, fleets are irrevocable, so Frame 1 DOES Rush-Punish!
    for allow_redir in (True, False):
        ps = generate_galcon_map(seed=29523, num_planets=26, width=618.0, height=412.0, symmetric=True)
        sim = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=allow_redir, max_ticks=240, use_cpp=True)
        mm = MinimaxExpandMind()
        bot = HiveMindBot(minds=[mm, PassMind()])
        o1_f0 = bot.act(sim, 1)
        sim.step({1: o1_f0, 2: [SendOrder(src_id=2, dst_id=16, percent=45)]})
        o1_f1 = bot.act(sim, 1)
        if allow_redir:
            assert "rush_punish_target" not in mm.last_plan_stats, (
                f"Redirect ON must NOT be baited into Rush-Punish by unlanded P16 feint: {o1_f1}"
            )
            assert not any(isinstance(o, SendOrder) and o.percent >= 80 for o in o1_f1)
        else:
            assert mm.last_plan_stats.get("rush_punish_target") == 2, (
                f"Redirect OFF should punish irrevocable P16 blunder: {mm.last_plan_stats}"
            )

    # 2. Symmetric Redirect-ON Conditional Mirror Pre-Launch + Automatic Abort-Redirect on Pullback:
    #    P3 (34s/95p) is strictly UNSAFE against idle 100-ship P2, so we hold when P2 is idle.
    #    When P2 launches 40% toward mirror P4 on F0, our F1 pre-launch to P3 impacts strictly AFTER
    #    P2's fleet hits P4, so we pre-launch P1->P3 immediately. When P2 cancels its feint on F2
    #    (redirects back to P2), we IMMEDIATELY abort-redirect our P3 fleet back to P1 with 0 ships lost!
    def _make_mirror_sim() -> GalconSim:
        # 560px apart (~7.8s d_CoM) with P3/P4 slightly forward (closer to enemy so P3 is unsafe
        # against idle P2 under Redirect ON, yet passes World-1 when P2 commits to P4 + World-2 abort!).
        planets = [
            Planet(1, 1, 70.0, 60.0, 200.0, 100.0, 24.0),
            Planet(2, 2, 70.0, 620.0, 200.0, 100.0, 24.0),
            Planet(3, 0, 34.0, 165.0, 95.0, 100.0, 22.0),
            Planet(4, 0, 34.0, 515.0, 305.0, 100.0, 22.0),
        ]
        return GalconSim(planets, [], width=680.0, height=400.0, allow_redirect=True, max_ticks=240, use_cpp=True)

    # 2a. Against idle P2, P3 is strictly unsafe -> bot holds (PASS)
    sim_idle = _make_mirror_sim()
    mm_idle = MinimaxExpandMind()
    bot_idle = HiveMindBot(minds=[mm_idle, PassMind()])
    assert bot_idle.act(sim_idle, 1) == []

    # 2b. P2 sends 55% to P4 on F0 -> F1 we pre-launch P1->P3 conditionally -> F2 P2 pulls back -> F3 we ABORT!
    sim_feint = _make_mirror_sim()
    mm_f = MinimaxExpandMind()
    bot_f = HiveMindBot(minds=[mm_f, PassMind()])
    o1_0 = bot_f.act(sim_feint, 1)
    assert o1_0 == []
    sim_feint.step({1: o1_0, 2: [SendOrder(src_id=2, dst_id=4, percent=55)]})

    # Frame 1: Conditional Mirror Pre-Launch to P3!
    o1_1 = bot_f.act(sim_feint, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 3 for o in o1_1), (
        f"Expected conditional mirror pre-launch P1->P3 on F1, got {o1_1}"
    )
    assert mm_f.last_plan_stats.get("conditional_mirror_target") == 3
    sim_feint.step({1: o1_1, 2: []})

    # Frame 2: Enemy cancels its P4 feint (redirects back to P2)!
    en_fls = [fl for fl in sim_feint.fleets.values() if fl.owner == 2 and fl.target == 4]
    assert en_fls
    o1_2 = bot_f.act(sim_feint, 1)
    sim_feint.step({1: o1_2, 2: [RedirOrder(fleet_id=fl.id, dst_id=2) for fl in en_fls]})

    # Frame 3: Bot IMMEDIATELY aborts our P3 fleet back to P1 before a single ship crashes into P3!
    o1_3 = bot_f.act(sim_feint, 1)
    assert any(isinstance(o, RedirOrder) and o.dst_id == 1 for o in o1_3), (
        f"Expected immediate abort-redirect of P3 fleet back to P1 after enemy pullback, got {o1_3}"
    )
    assert mm_f.last_plan_stats.get("aborted_neutral_id") == 3
    assert sim_feint.planets[3].owner == 0 and sim_feint.planets[3].ships == 34.0


def test_full_attack_redirect_on_fleet_tunneling_and_lb_pruning() -> None:
    """In Redirect-ON Full-Attack, a floating fleet blocked by obstacles tunnels through an owned
    flank hub H when faster, while owned hubs failing the O(1) lower bound are skipped cleanly."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
    from galcon_bot_arena.bots.hivemind.minimax_expand import (
        MinimaxExpandMind,
        _simulate_full_attack_state,
    )
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # P1 (our defended target at x=420) vs P2 (enemy base at x=80).
    # Two huge neutral obstacles P5/P6 sit directly between floating enemy fleet fl (at x=140) and P1!
    # Enemy owns flank hub P3 (above obstacles) AND rear planet P4 (far behind at x=20).
    # Redirecting fl -> P3 -> P1 tunnels cleanly around both obstacles faster than flying direct!
    def _run(with_hub_p3: bool):
        planets = [
            Planet(1, 1, 20.0, 420.0, 200.0, 100.0, 22.0),   # Our target
            Planet(2, 2, 10.0, 80.0, 200.0, 50.0, 20.0),     # Enemy base
            Planet(3, 2 if with_hub_p3 else 0, 5.0 if with_hub_p3 else 80.0, 260.0, 130.0, 40.0, 18.0),  # Flank hub
            Planet(4, 2, 1.0, 20.0, 360.0, 10.0, 14.0),      # Far rear enemy planet (must fail O(1) LB!)
            Planet(5, 0, 90.0, 220.0, 200.0, 100.0, 26.0),   # Big obstacle 1 on direct line
            Planet(6, 0, 90.0, 320.0, 200.0, 100.0, 26.0),   # Big obstacle 2 on direct line
        ]
        en_fl = Fleet(
            id=501,
            owner=2,
            ships=40.0,
            x=140.0,
            y=185.0,
            source=2,
            target=3,
            radius=8.0,
            num_units=12,
        )
        sim = GalconSim(planets, [en_fl], width=500.0, height=400.0, allow_redirect=True, use_cpp=True)
        geom = StaticMapGeometry(planets)
        tc = TunnelCache(geom)
        en_ids = [2, 3, 4] if with_hub_p3 else [2, 4]
        ctx = HiveContext(
            sim=sim,
            player=1,
            opp=2,
            tunnels=tc.get([1] + en_ids),
            timelines=build_planet_timelines(sim, 1),
            reservations=ShipReservations(),
            live_ships={1: 20.0},
            my_tunnels=tc.get([1]),
            en_tunnels=tc.get(en_ids),
            tunnel_cache=tc,
            my_total_ships=20.0,
            en_total_ships=56.0,
            my_total_prod=100.0,
            en_total_prod=100.0,
        )
        mm = MinimaxExpandMind()
        tctx, root = mm._build_state(ctx)
        res = _simulate_full_attack_state(tctx, root, defender=1, target_idx=tctx.id_to_idx[1], root_player=1)
        return tctx, res

    tctx_no_hub, (_own_no, end_no, _min_no, _lost_no, tend_no) = _run(with_hub_p3=False)
    tctx_hub, (_own_hub, end_hub, _min_hub, _lost_hub, tend_hub) = _run(with_hub_p3=True)

    # With owned flank hub P3, the 40-ship enemy fleet tunnels via P3 around both obstacles -> arrives faster!
    assert tend_hub < tend_no - 0.15, f"Expected fleet tunneling via P3 to arrive earlier: hub={tend_hub:.2f}s vs direct={tend_no:.2f}s"
    assert end_hub < end_no, f"Expected earlier tunneled arrival to hurt defender more: hub={end_hub:.1f} vs direct={end_no:.1f}"
    # Far rear planet P4 fails O(1) straight-line LB -> must NOT even be evaluated in pf.redir_cache!
    p4_idx = tctx_hub.id_to_idx[4]
    assert p4_idx not in tctx_hub.fleets[0].redir_cache

    # Case 2 (Non-Euclidean Galcon wormhole chain with ZERO obstacles on F -> P1!):
    # Three large owned planets (r=28 -> 56u diameter each!) sit offset at y=160 (clear of F->P1 at y=200),
    # so obs_d == 0 on F->P1, yet tunneling H1->H2->H3->P1 teleports across their radii faster than direct!
    def _run_wormhole(owned_chain: bool):
        planets = [
            Planet(1, 1, 20.0, 440.0, 200.0, 100.0, 22.0),  # Target
            Planet(2, 2, 1.0, 40.0, 200.0, 10.0, 16.0),     # Enemy base
            Planet(3, 2 if owned_chain else 0, 1.0 if owned_chain else 90.0, 165.0, 152.0, 10.0, 28.0),
            Planet(4, 2 if owned_chain else 0, 1.0 if owned_chain else 90.0, 255.0, 152.0, 10.0, 28.0),
            Planet(5, 2 if owned_chain else 0, 1.0 if owned_chain else 90.0, 345.0, 152.0, 10.0, 28.0),
        ]
        en_fl = Fleet(id=502, owner=2, ships=30.0, x=90.0, y=200.0, source=2, target=1, radius=5.0, num_units=6)
        sim = GalconSim(planets, [en_fl], width=500.0, height=400.0, allow_redirect=True, use_cpp=True)
        geom = StaticMapGeometry(planets)
        tc = TunnelCache(geom)
        en_ids = [2, 3, 4, 5] if owned_chain else [2]
        ctx = HiveContext(
            sim=sim, player=1, opp=2, tunnels=tc.get([1] + en_ids),
            timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
            live_ships={1: 20.0}, my_tunnels=tc.get([1]), en_tunnels=tc.get(en_ids),
            tunnel_cache=tc, my_total_ships=20.0, en_total_ships=34.0, my_total_prod=100.0, en_total_prod=40.0,
        )
        mm = MinimaxExpandMind()
        tctx, root = mm._build_state(ctx)
        res = _simulate_full_attack_state(tctx, root, defender=1, target_idx=tctx.id_to_idx[1], root_player=1)
        return tctx, res

    _, (_, _, _, _, tend_clear_dir) = _run_wormhole(owned_chain=False)
    tctx_wh, (_, _, _, _, tend_wh) = _run_wormhole(owned_chain=True)
    # Confirm direct path F -> P1 truly had ~0 obstacle detour, yet wormhole chain still arrived strictly faster!
    p1_idx_wh = tctx_wh.id_to_idx[1]
    assert tctx_wh.fleets[0].redir_cache[p1_idx_wh][3] < 2.0
    assert tend_wh < tend_clear_dir - 0.15, (
        f"Non-Euclidean wormhole chain must beat clear direct flight: wh={tend_wh:.2f}s vs dir={tend_clear_dir:.2f}s"
    )


def test_minimax_budget_expiry_no_inf_and_soft_hard_grace(monkeypatch) -> None:
    """Exhaustively test Bug #1 failure modes (val=inf, truncated minimizer overwrite) and Soft/Hard budget grace."""
    import math
    import time
    import galcon_bot_arena.bots.hivemind.minimax_expand as me
    from galcon_bot_arena.bots.hivemind.minds import HiveContext
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache
    from galcon_bot_arena.sim import generate_galcon_map

    def _make_ctx(planets):
        sim = GalconSim(planets, [], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
        geom = StaticMapGeometry(list(sim.planets.values()))
        tc = TunnelCache(geom)
        p1_ids = [p.id for p in sim.planets.values() if p.owner == 1]
        p2_ids = [p.id for p in sim.planets.values() if p.owner == 2]
        ctx = HiveContext(
            sim=sim,
            player=1,
            opp=2,
            tunnels=tc.get(p1_ids + p2_ids),
            timelines=build_planet_timelines(sim, 1),
            reservations=ShipReservations(),
            live_ships={p.id: p.ships for p in sim.planets.values() if p.owner == 1},
            my_tunnels=tc.get(p1_ids),
            en_tunnels=tc.get(p2_ids),
            tunnel_cache=tc,
            my_total_ships=sum(p.ships for p in sim.planets.values() if p.owner == 1),
            en_total_ships=sum(p.ships for p in sim.planets.values() if p.owner == 2),
            my_total_prod=sum(p.production for p in sim.planets.values() if p.owner == 1),
            en_total_prod=sum(p.production for p in sim.planets.values() if p.owner == 2),
        )
        return ctx

    # --- Case 1: Empty branches_to_eval + budget expiry before Enemy PASS must NEVER return val=inf ---
    planets_a = [
        Planet(1, 1, 100.0, 60.0, 200.0, 100.0, 22.0),
        Planet(2, 2, 100.0, 440.0, 200.0, 100.0, 22.0),
        Planet(3, 0, 15.0, 120.0, 200.0, 50.0, 16.0),
        Planet(4, 0, 32.0, 380.0, 200.0, 80.0, 18.0),
    ]
    ctx_a = _make_ctx(planets_a)
    for grace_frac in (0.0, 0.25):
        mm_a = MinimaxExpandMind(max_cond1_calls=16, time_budget_ms=5000.0, budget_grace_frac=grace_frac)
        tctx_a, root_a = mm_a._build_state(ctx_a)
        full_a = mm_a._step2_pick_next(tctx_a, root_a, 1, 12.0, 3.0, budget_state=[0.0, time.perf_counter() + 5.0])
        assert full_a[0] is not None and math.isfinite(full_a[1])

        # Exhaustive call-budget sweep
        for start_c in range(0, 22):
            res = mm_a._step2_pick_next(
                tctx_a, root_a, 1, 12.0, 3.0, budget_state=[float(start_c), time.perf_counter() + 5.0]
            )
            assert math.isfinite(res[1]), f"Non-finite best_val on call sweep start_c={start_c}: {res}"
            if res[0] is not None:
                assert abs(res[1] - full_a[1]) < 1e-6, f"Corrupted val on start_c={start_c}: {res} vs {full_a}"

        # Exhaustive deterministic wall-clock sweep (previously produced best_val=inf at expire_at=2!)
        for expire_at in range(1, 45):
            cnt = [0]

            def fake_pc():
                cnt[0] += 1
                return 100.0 if cnt[0] < expire_at else 200.0

            monkeypatch.setattr(me.time, "perf_counter", fake_pc)
            res = mm_a._step2_pick_next(tctx_a, root_a, 1, 12.0, 3.0, budget_state=[0.0, 150.0, 150.0])
            monkeypatch.undo()
            assert math.isfinite(res[1]), f"Non-finite best_val on time sweep expire_at={expire_at}: {res}"
            if res[0] is not None:
                assert abs(res[1] - full_a[1]) < 1e-6, f"Corrupted val on expire_at={expire_at}: {res} vs {full_a}"

    # --- Case 2: Real 26p symmetric map (Seed 2001) — truncated Ply-2 minimizer must NEVER emit optimistic val ---
    planets_b = generate_galcon_map(seed=2001, num_planets=26, symmetric=True)
    ctx_b = _make_ctx(planets_b)
    mm_b_ref = MinimaxExpandMind(max_cond1_calls=200, time_budget_ms=5000.0, budget_grace_frac=0.0)
    tctx_b, root_b = mm_b_ref._build_state(ctx_b)
    h_b = mm_b_ref._effective_horizon(ctx_b)
    full_bstate = [0.0, time.perf_counter() + 5.0]
    full_b = mm_b_ref._step2_pick_next(tctx_b, root_b, 1, h_b, 3.0, budget_state=full_bstate)
    full_calls_b = int(full_bstate[0])
    assert full_b[0] is not None and math.isfinite(full_b[1]) and full_calls_b >= 15

    # Call-budget sweep across EVERY single interruption point (previously emitted +0.305 > 0.00!)
    for start_c in range(200 - full_calls_b - 2, 202):
        res = mm_b_ref._step2_pick_next(
            tctx_b, root_b, 1, h_b, 3.0, budget_state=[float(start_c), time.perf_counter() + 5.0]
        )
        assert math.isfinite(res[1]), f"Non-finite val on Seed 2001 start_c={start_c}: {res}"
        if res[0] is not None:
            assert res[1] <= full_b[1] + 1e-6, (
                f"Optimistic truncated Ply-2 score leaked on start_c={start_c}: {res} > full {full_b}"
            )

    # Wall-clock sweep across EVERY single perf_counter tick (previously emitted +0.305 at expire_at=54,55!)
    for expire_at in range(1, 160):
        cnt = [0]

        def fake_pc_b():
            cnt[0] += 1
            return 100.0 if cnt[0] < expire_at else 200.0

        monkeypatch.setattr(me.time, "perf_counter", fake_pc_b)
        res = mm_b_ref._step2_pick_next(tctx_b, root_b, 1, h_b, 3.0, budget_state=[0.0, 150.0, 150.0])
        monkeypatch.undo()
        assert math.isfinite(res[1]), f"Non-finite val on Seed 2001 expire_at={expire_at}: {res}"
        if res[0] is not None:
            assert res[1] <= full_b[1] + 1e-6, (
                f"Optimistic truncated Ply-2 score leaked on expire_at={expire_at}: {res} > full {full_b}"
            )

    # --- Case 3: Soft vs Hard budget graceful completion ---
    # 3a) Call-budget grace: allow candidate #1 to start before soft cap, cross soft cap mid-candidate,
    #     gracefully finish candidate #1 using hard grace, and stop BEFORE starting all remaining candidates!
    mm_soft_calls = MinimaxExpandMind(
        max_cond1_calls=16,
        time_budget_ms=5000.0,
        budget_grace_frac=0.5,
        budget_grace_max_calls=12,
    )
    # Find a start_c where strict (zero grace) aborts candidate #1 to PASS (None),
    # while soft+hard grace lets candidate #1 finish cleanly AND uses strictly fewer calls than full search!
    found_call_grace = False
    for start_c in range(0, 16):
        mm_strict = MinimaxExpandMind(max_cond1_calls=16, time_budget_ms=5000.0, budget_grace_frac=0.0)
        b_strict = [float(start_c), time.perf_counter() + 5.0]
        res_strict = mm_strict._step2_pick_next(tctx_b, root_b, 1, h_b, 3.0, budget_state=b_strict)

        b_grace = [float(start_c), time.perf_counter() + 5.0]
        res_grace = mm_soft_calls._step2_pick_next(tctx_b, root_b, 1, h_b, 3.0, budget_state=b_grace)
        used_grace = b_grace[0] - float(start_c)
        if res_strict[0] is None and res_grace[0] is not None:
            assert math.isfinite(res_grace[1]) and res_grace[1] <= full_b[1] + 1e-6
            assert b_grace[0] >= 16.0, "Expected soft cap to have been crossed mid-candidate"
            assert used_grace < full_calls_b, (
                f"Soft budget should stop before evaluating all remaining root candidates: used={used_grace}, full={full_calls_b}"
            )
            found_call_grace = True
            break
    assert found_call_grace, "Expected at least one call offset demonstrating soft->hard graceful candidate finish"

    # 3b) Wall-clock grace: soft deadline fires mid-candidate #1, hard deadline gives room to finish candidate #1
    #     and then stops starting candidate #2!
    found_time_grace = False
    for soft_tick in range(10, 80):
        # Zero-grace hard cutoff at soft_tick
        cnt_s = [0]

        def fake_pc_strict():
            cnt_s[0] += 1
            return 100.0 if cnt_s[0] < soft_tick else 200.0

        monkeypatch.setattr(me.time, "perf_counter", fake_pc_strict)
        res_t_strict = mm_b_ref._step2_pick_next(tctx_b, root_b, 1, h_b, 3.0, budget_state=[0.0, 150.0, 150.0])
        monkeypatch.undo()

        # Soft deadline = 150.0 (crosses to 160.0 at soft_tick), Hard deadline = 180.0 (never hit!)
        cnt_g = [0]

        def fake_pc_grace():
            cnt_g[0] += 1
            return 100.0 if cnt_g[0] < soft_tick else 160.0

        b_tg = [0.0, 150.0, 180.0]
        monkeypatch.setattr(me.time, "perf_counter", fake_pc_grace)
        res_t_grace = mm_b_ref._step2_pick_next(tctx_b, root_b, 1, h_b, 3.0, budget_state=b_tg)
        monkeypatch.undo()

        if res_t_strict[0] is None and res_t_grace[0] is not None:
            assert math.isfinite(res_t_grace[1]) and res_t_grace[1] <= full_b[1] + 1e-6
            assert b_tg[0] < full_calls_b, (
                f"Soft wall-clock expiry should stop starting new candidates: used={b_tg[0]}, full={full_calls_b}"
            )
            found_time_grace = True
            break
    assert found_time_grace, "Expected at least one wall-clock tick demonstrating soft->hard graceful candidate finish"


def test_full_attack_fleet_tunneling_relay_lb_no_double_count() -> None:
    """Bug #2: Mid-flight fleet tunneling LB must use (hop_count - 1) * relay_dist clamped by small_dist."""
    from galcon_bot_arena.bots.hivemind.minds import HiveContext
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind, _simulate_full_attack_state
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache, fleet_calibrated_eta_and_spread

    en_fl = Fleet(id=601, owner=2, ships=30.0, x=110.0, y=195.0, source=2, target=1, radius=6.0, num_units=8)
    mm = MinimaxExpandMind()

    def _run_case(add_m: bool):
        planets = [
            Planet(1, 1, 20.0, 340.0, 200.0, 100.0, 20.0),   # Target
            Planet(2, 2, 0.0, 40.0, 200.0, 0.0, 16.0),       # Enemy base (0 ships/prod)
            Planet(3, 2, 0.0, 210.0, 105.0, 0.0, 22.0),      # Owned hub H: saves ~8.6u (< 12u relay_dist!)
            Planet(5, 0, 90.0, 220.0, 200.0, 100.0, 24.0),   # Obstacle on direct F -> P1
        ]
        en_ids = [2, 3]
        if add_m:
            # Owned planet M makes zero-relay H->M->P1 2-hop (hc==2), while td+(hc-1)*relay_dist > small_dist[H][P1]
            planets.append(Planet(4, 2, 0.0, 275.0, 94.0, 0.0, 14.0))
            en_ids.append(4)
        sim = GalconSim(planets, [en_fl], width=500.0, height=400.0, allow_redirect=True, use_cpp=True)
        tc = TunnelCache(StaticMapGeometry(planets))
        ctx = HiveContext(
            sim=sim,
            player=1,
            opp=2,
            tunnels=tc.get([1] + en_ids),
            timelines=build_planet_timelines(sim, 1),
            reservations=ShipReservations(),
            live_ships={1: 20.0},
            my_tunnels=tc.get([1]),
            en_tunnels=tc.get(en_ids),
            tunnel_cache=tc,
            my_total_ships=20.0,
            en_total_ships=30.0,
            my_total_prod=100.0,
            en_total_prod=0.0,
        )
        tctx, root = mm._build_state(ctx)
        p1_i = tctx.id_to_idx[1]
        p3_i = tctx.id_to_idx[3]
        res = _simulate_full_attack_state(tctx, root, defender=1, target_idx=p1_i, root_player=1)
        # Also compute exact direct-only outcome (allow_redirect=False with same planets/fleet) for comparison
        sim_dir = GalconSim(planets, [en_fl], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
        ctx_dir = HiveContext(
            sim=sim_dir,
            player=1,
            opp=2,
            tunnels=tc.get([1] + en_ids),
            timelines=build_planet_timelines(sim_dir, 1),
            reservations=ShipReservations(),
            live_ships={1: 20.0},
            my_tunnels=tc.get([1]),
            en_tunnels=tc.get(en_ids),
            tunnel_cache=tc,
            my_total_ships=20.0,
            en_total_ships=30.0,
            my_total_prod=100.0,
            en_total_prod=0.0,
        )
        tctx_d, root_d = mm._build_state(ctx_dir)
        res_dir = _simulate_full_attack_state(tctx_d, root_d, defender=1, target_idx=tctx_d.id_to_idx[1], root_player=1)
        tm_d, _, _, _ = fleet_calibrated_eta_and_spread(en_fl, sim.planets[1], sim, include_turn=False)
        tm_h, _, _, _ = fleet_calibrated_eta_and_spread(en_fl, sim.planets[3], sim, include_turn=True)
        d_rest = root.t2.dist_for_ships_with_relay_by_idx(p3_i, p1_i, 30.0, tctx.relay_dist)
        savings = tm_d * tctx.speed - (tm_h * tctx.speed + tctx.relay_dist + d_rest)
        return tctx, root, p3_i, p1_i, res, res_dir, savings

    # Case 2a: Single-hub tunnel (hc==1) saves ~8.6u (< 12u relay_dist) — previously falsely pruned by double relay_dist!
    tctx_a, root_a, p3_a, p1_a, res_a, res_a_dir, sav_a = _run_case(add_m=False)
    assert root_a.t2.hop_count[p3_a][p1_a] == 1
    assert 2.0 < sav_a < tctx_a.relay_dist, f"Expected savings within 1*relay_dist band: {sav_a:.2f} vs {tctx_a.relay_dist}"
    assert p3_a in tctx_a.fleets[0].redir_cache, "Single-hub P3 must NOT be pruned by double-counted relay_dist"
    assert res_a[2] < res_a_dir[2] - 0.1, f"Earlier tunneled arrival must reduce defender min: {res_a[2]:.3f} vs {res_a_dir[2]:.3f}"

    # Case 2b: 2-hop zero-relay tunnel H->M->P1 (hc==2) has td+(hc-1)*relay_dist > small_dist[H][P1],
    # yet dist_for_ships_with_relay falls back to direct H->P1; small_dist clamp must prevent false pruning!
    tctx_b, root_b, p3_b, p1_b, res_b, res_b_dir, sav_b = _run_case(add_m=True)
    assert root_b.t2.hop_count[p3_b][p1_b] == 2
    assert root_b.t2.tunnel_dist[p3_b][p1_b] + tctx_b.relay_dist > tctx_b.geom.small_dist[p3_b][p1_b] + 2.0
    assert 2.0 < sav_b < tctx_b.relay_dist
    assert p3_b in tctx_b.fleets[0].redir_cache, "Hub P3 must NOT be pruned when 2-hop td+relay_dist > small_dist"
    assert res_b[2] < res_b_dir[2] - 0.1, f"Earlier tunneled arrival must reduce defender min: {res_b[2]:.3f} vs {res_b_dir[2]:.3f}"


def test_full_attack_signed_timeline_order_invariant_and_neutral_buffer() -> None:
    """Bug #3 + unified signed timeline: order-invariance at tied timestamps, neutral att_buf snipe, early flip, and mid-interval flip."""
    from galcon_bot_arena.bots.hivemind.minds import HiveContext
    from galcon_bot_arena.bots.hivemind.minimax_expand import (
        FULL_ATTACK_SETTLE_SEC,
        MinimaxExpandMind,
        _apply_expand,
        _simulate_full_attack_state,
    )
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache
    from galcon_bot_arena.sim import PRODUCTION_DIVISOR

    mm = MinimaxExpandMind()

    # --- Case 1: Bug #3 exact reproducer — swapping planet IDs when enemy/friendly prod lands at dist == target_cap_d ---
    def _run_tied_prod(other_id: int, tgt_id: int, other_owner: int):
        planets = [
            Planet(1, 1, 50.0, 100.0, 200.0, 50.0, 18.0),
            Planet(other_id, other_owner, 10.0, 300.0, 200.0, 50.0, 18.0),
            Planet(tgt_id, 0, 10.0, 200.0, 200.0, 200.0, 20.0),  # Huge prod=200 neutral!
            Planet(10, 2, 30.0, 240.0, 200.0, 10.0, 16.0),       # Early enemy sniping target
        ]
        sim = GalconSim(planets, [], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
        tc = TunnelCache(StaticMapGeometry(planets))
        p1_ids = [p.id for p in planets if p.owner == 1]
        p2_ids = [p.id for p in planets if p.owner == 2]
        ctx = HiveContext(
            sim=sim, player=1, opp=2, tunnels=tc.get(p1_ids + p2_ids),
            timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
            live_ships={p.id: p.ships for p in planets if p.owner == 1},
            my_tunnels=tc.get(p1_ids), en_tunnels=tc.get(p2_ids), tunnel_cache=tc,
            my_total_ships=sum(p.ships for p in planets if p.owner == 1),
            en_total_ships=sum(p.ships for p in planets if p.owner == 2),
            my_total_prod=sum(p.production for p in planets if p.owner == 1),
            en_total_prod=sum(p.production for p in planets if p.owner == 2),
        )
        tctx, root = mm._build_state(ctx)
        tgt_idx = tctx.id_to_idx[tgt_id]
        other_idx = tctx.id_to_idx[other_id]
        st, _ = _apply_expand(tctx, root, 1, 1, tgt_idx)
        t_other = st.t1 if other_owner == 1 else st.t2
        base_delay = tctx.reaction_dist if other_owner == 1 else 0.0
        d_prod_other = (
            base_delay
            + t_other.small_dist_with_relay_by_idx(other_idx, tgt_idx, tctx.relay_dist)
            + tctx.trickle_lag_dist[other_idx]
        )
        st.cap_dist[tgt_idx] = d_prod_other
        return _simulate_full_attack_state(tctx, st, defender=1, target_idx=tgt_idx, root_player=1)

    # Enemy prod tied with planned capture (previously 7.71-ship discrepancy from double-credited target_prod!)
    r_en_before = _run_tied_prod(other_id=2, tgt_id=5, other_owner=2)
    r_en_after = _run_tied_prod(other_id=5, tgt_id=2, other_owner=2)
    assert r_en_before[0] == r_en_after[0]
    assert abs(r_en_before[1] - r_en_after[1]) < 1e-6, f"Planet ID order changed end_net: {r_en_before} vs {r_en_after}"

    # Friendly prod tied with planned capture
    r_my_before = _run_tied_prod(other_id=2, tgt_id=5, other_owner=1)
    r_my_after = _run_tied_prod(other_id=5, tgt_id=2, other_owner=1)
    assert r_my_before[0] == r_my_after[0]
    assert abs(r_my_before[1] - r_my_after[1]) < 1e-6, f"Friendly ID order changed end_net: {r_my_before} vs {r_my_after}"

    # --- Case 2: Multiple simultaneous ship + prod events at identical dist across ALL planet-ID permutations ---
    import itertools

    perm_results = []
    for ids in itertools.permutations([2, 3, 4]):
        p_def_id, p_en_id, p_tgt_id = ids
        # Both P_def and P_en sit at exact symmetric distance 100u from P_tgt -> identical arrival dists!
        planets_p = [
            Planet(p_def_id, 1, 25.0, 150.0, 200.0, 60.0, 18.0),
            Planet(p_en_id, 2, 20.0, 350.0, 200.0, 60.0, 18.0),
            Planet(p_tgt_id, 0, 10.0, 250.0, 200.0, 150.0, 20.0),
        ]
        sim_p = GalconSim(planets_p, [], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
        tc_p = TunnelCache(StaticMapGeometry(planets_p))
        ctx_p = HiveContext(
            sim=sim_p, player=1, opp=2, tunnels=tc_p.get([p_def_id, p_en_id]),
            timelines=build_planet_timelines(sim_p, 1), reservations=ShipReservations(),
            live_ships={p_def_id: 25.0}, my_tunnels=tc_p.get([p_def_id]), en_tunnels=tc_p.get([p_en_id]),
            tunnel_cache=tc_p, my_total_ships=25.0, en_total_ships=20.0, my_total_prod=60.0, en_total_prod=60.0,
        )
        tctx_p, root_p = mm._build_state(ctx_p)
        ti = tctx_p.id_to_idx[p_tgt_id]
        st_p, _ = _apply_expand(tctx_p, root_p, 1, 1, ti)
        perm_results.append(_simulate_full_attack_state(tctx_p, st_p, defender=1, target_idx=ti, root_player=1))
    ref_p = perm_results[0]
    for r in perm_results[1:]:
        assert r[0] == ref_p[0] and abs(r[1] - ref_p[1]) < 1e-6, f"Permutation changed result: {r} vs {ref_p}"

    # --- Case 3: Raw neutral att_buf snipe flush (enemy arrives BEFORE defender, then snipes right on capture!) ---
    planets_n = [
        Planet(1, 1, 25.0, 60.0, 200.0, 0.0, 16.0),     # Defender arrives later (~4s) with 25 ships
        Planet(2, 2, 30.0, 280.0, 200.0, 0.0, 16.0),    # Enemy arrives earlier (~1s) with 30 ships -> sits in att_buf!
        Planet(3, 0, 20.0, 220.0, 200.0, 150.0, 20.0),  # Neutral target: cost=20, prod=150 (3 ships/s!)
    ]
    sim_n = GalconSim(planets_n, [], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
    tc_n = TunnelCache(StaticMapGeometry(planets_n))
    ctx_n = HiveContext(
        sim=sim_n, player=1, opp=2, tunnels=tc_n.get([1, 2]),
        timelines=build_planet_timelines(sim_n, 1), reservations=ShipReservations(),
        live_ships={1: 25.0}, my_tunnels=tc_n.get([1]), en_tunnels=tc_n.get([2]),
        tunnel_cache=tc_n, my_total_ships=25.0, en_total_ships=30.0, my_total_prod=0.0, en_total_prod=0.0,
    )
    tctx_n, root_n = mm._build_state(ctx_n)
    own_n, end_n, _min_n, lost_n, _tend_n = _simulate_full_attack_state(
        tctx_n, root_n, defender=1, target_idx=tctx_n.id_to_idx[3], root_player=1
    )
    # Defender captures (-20 + 25 = +5), att_buf (-30) immediately snipes to -25, AND enemy earns 150 prod over settle!
    expected_settle_enemy_prod = (150.0 / float(PRODUCTION_DIVISOR)) * FULL_ATTACK_SETTLE_SEC
    assert not own_n and lost_n
    assert end_n < -25.0 - 0.5 * expected_settle_enemy_prod, (
        f"Enemy must capture neutral on att_buf flush and earn target_prod: end_n={end_n:.2f}"
    )

    # --- Case 4: Exact-wave planned capture lets closer friendly helper flip neutral earlier than cap_dist! ---
    planets_e = [
        Planet(1, 1, 30.0, 170.0, 200.0, 0.0, 16.0),    # Close friendly helper (50u away, arrives ~1s)
        Planet(2, 1, 20.0, 40.0, 200.0, 0.0, 16.0),     # Far friendly base
        Planet(3, 0, 15.0, 220.0, 200.0, 150.0, 20.0),  # Neutral target: cost=15, prod=150
        Planet(4, 2, 10.0, 440.0, 200.0, 0.0, 16.0),    # Far enemy
    ]
    sim_e = GalconSim(planets_e, [], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
    tc_e = TunnelCache(StaticMapGeometry(planets_e))
    ctx_e = HiveContext(
        sim=sim_e, player=1, opp=2, tunnels=tc_e.get([1, 2, 4]),
        timelines=build_planet_timelines(sim_e, 1), reservations=ShipReservations(),
        live_ships={1: 30.0, 2: 20.0}, my_tunnels=tc_e.get([1, 2]), en_tunnels=tc_e.get([4]),
        tunnel_cache=tc_e, my_total_ships=50.0, en_total_ships=10.0, my_total_prod=0.0, en_total_prod=0.0,
    )
    tctx_e, root_e = mm._build_state(ctx_e)
    st_e = root_e.clone_shallow()
    p3_i = tctx_e.id_to_idx[3]
    # Suppose P2 sent the 16-ship capture wave (cap_dist = 240u = 6s), while P1 (30 ships) arrives at ~1.5s!
    st_e.owner[p3_i] = 1
    st_e.ships[p3_i] = 1.0
    st_e.cap_dist[p3_i] = 240.0
    st_e.ships[tctx_e.id_to_idx[2]] = 4.0
    own_e, end_e, _min_e, lost_e, tend_e = _simulate_full_attack_state(tctx_e, st_e, defender=1, target_idx=p3_i, root_player=1)
    # Without early helper flip, P3 would only produce from t=6s to tend (~1.5s -> 4.5 ships).
    # With early helper flip at t~1.5s, P3 produces ~6s * 3 ships/s = ~18 ships! Total end_net = 30+4+16-15-10 + ~18 = ~43!
    assert own_e and not lost_e and end_e > 35.0, f"Expected early helper flip to earn extra target_prod: end_e={end_e:.2f}"

    # --- Case 5: Mid-interval production flip back-calculation (owned -> enemy, net_prod shifts by -2*target_prod) ---
    planets_m2 = [
        Planet(1, 1, 0.5, 200.0, 200.0, 50.0, 16.0),    # Target owned: +0.5 ships, +50 prod (1/s)
        Planet(2, 2, 0.0, 250.0, 200.0, 350.0, 22.0),   # Enemy: 0 ships, 350 prod (7/s) -> net_prod = -300 (-6/s)!
    ]
    sim_m2 = GalconSim(planets_m2, [], width=500.0, height=400.0, allow_redirect=False, use_cpp=True)
    tc_m2 = TunnelCache(StaticMapGeometry(planets_m2))
    ctx_m2 = HiveContext(
        sim=sim_m2, player=1, opp=2, tunnels=tc_m2.get([1, 2]),
        timelines=build_planet_timelines(sim_m2, 1), reservations=ShipReservations(),
        live_ships={1: 0.5}, my_tunnels=tc_m2.get([1]), en_tunnels=tc_m2.get([2]),
        tunnel_cache=tc_m2, my_total_ships=0.5, en_total_ships=0.0, my_total_prod=50.0, en_total_prod=350.0,
    )
    tctx_m2, root_m2 = mm._build_state(ctx_m2)
    p1_m2, p2_m2 = tctx_m2.id_to_idx[1], tctx_m2.id_to_idx[2]
    d_p2 = root_m2.t2.small_dist_with_relay_by_idx(p2_m2, p1_m2, tctx_m2.relay_dist) + tctx_m2.trickle_lag_dist[p2_m2]
    t_start_m2 = d_p2 / tctx_m2.speed
    s_at_start = 0.5 + (50.0 / float(PRODUCTION_DIVISOR)) * t_start_m2
    t_flip_exact = s_at_start / (300.0 / float(PRODUCTION_DIVISOR))
    settle_sec_m2 = tctx_m2.settle_dist / tctx_m2.speed
    assert 0.0 < t_flip_exact < settle_sec_m2
    expected_end = -(400.0 / float(PRODUCTION_DIVISOR)) * (settle_sec_m2 - t_flip_exact)
    own_m2, end_m2, _min_m2, lost_m2, _tend_m2 = _simulate_full_attack_state(
        tctx_m2, root_m2, defender=1, target_idx=p1_m2, root_player=1
    )
    assert not own_m2 and lost_m2
    assert abs(end_m2 - expected_end) < 1e-6, f"Mid-interval flip mismatch: got {end_m2:.6f} vs exact {expected_end:.6f}"
