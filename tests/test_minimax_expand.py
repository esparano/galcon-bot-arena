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
    assert sc22 > sc18 + 3.0, f"Expected close P22 ({sc22:.2f}) strictly ahead of 4.68s-away P18 ({sc18:.2f})"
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
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind, RushMind

    # 1. Seed 29523 Enemy Feint -> terrible P16 (39s/27p):
    #    - Under Redirect ON, Frame 1 must NOT trigger suicidal 100% Rush-Punish!
    #    - Under Redirect OFF, fleets are irrevocable, so Frame 1 DOES Rush-Punish!
    for allow_redir in (True, False):
        ps = generate_galcon_map(seed=29523, num_planets=26, width=618.0, height=412.0, symmetric=True)
        sim = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=allow_redir, max_ticks=240, use_cpp=True)
        mm = MinimaxExpandMind()
        rp = RushMind()
        bot = HiveMindBot(minds=[mm, rp, PassMind()])
        o1_f0 = bot.act(sim, 1)
        sim.step({1: o1_f0, 2: [SendOrder(src_id=2, dst_id=16, percent=45)]})
        o1_f1 = bot.act(sim, 1)
        if allow_redir:
            assert "rush_punish_target" not in rp.last_plan_stats, (
                f"Redirect ON must NOT be baited into Rush-Punish by unlanded P16 feint: {o1_f1}"
            )
            assert not any(isinstance(o, SendOrder) and o.percent >= 80 for o in o1_f1)
        else:
            assert rp.last_plan_stats.get("rush_punish_target") == 2, (
                f"Redirect OFF should punish irrevocable P16 blunder: {rp.last_plan_stats}"
            )

    # 2. Symmetric Redirect-ON Conditional Mirror Pre-Launch + Automatic Abort-Redirect on Pullback:
    #    P3 (34s/95p) is strictly UNSAFE against idle 100-ship P2, so we hold when P2 is idle.
    #    When P2 launches 40% toward mirror P4 on F0, our F1 pre-launch to P3 impacts strictly AFTER
    #    P2's fleet hits P4, so we pre-launch P1->P3 immediately. When P2 cancels its feint on F2
    #    (redirects back to P2), we IMMEDIATELY abort-redirect our P3 fleet back to P1 with 0 ships lost!
    def _make_mirror_sim() -> GalconSim:
        # 490px apart with P3/P4 slightly forward (closer to enemy so P3 is unsafe
        # against idle P2 under Redirect ON, yet passes World-1 when P2 commits to P4 + World-2 abort!).
        planets = [
            Planet(1, 1, 70.0, 60.0, 200.0, 100.0, 24.0),
            Planet(2, 2, 70.0, 550.0, 200.0, 100.0, 24.0),
            Planet(3, 0, 36.0, 165.0, 95.0, 140.0, 22.0),
            Planet(4, 0, 36.0, 445.0, 305.0, 140.0, 22.0),
        ]
        return GalconSim(planets, [], width=640.0, height=400.0, allow_redirect=True, max_ticks=240, use_cpp=True)

    # 2a. Against idle P2, P3 is strictly unsafe -> bot holds (PASS)
    sim_idle = _make_mirror_sim()
    mm_idle = MinimaxExpandMind()
    bot_idle = HiveMindBot(minds=[mm_idle, PassMind()])
    assert bot_idle.act(sim_idle, 1) == []

    # 2b. P2 sends 65% to P4 on F0 -> F1 we pre-launch P1->P3 conditionally -> F2 P2 pulls back -> F3 we ABORT!
    sim_feint = _make_mirror_sim()
    mm_f = MinimaxExpandMind()
    bot_f = HiveMindBot(minds=[mm_f, PassMind()])
    o1_0 = bot_f.act(sim_feint, 1)
    assert o1_0 == []
    sim_feint.step({1: o1_0, 2: [SendOrder(src_id=2, dst_id=4, percent=65)]})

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
    assert sim_feint.planets[3].owner == 0 and sim_feint.planets[3].ships == 36.0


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
    assert end_m2 < -1.0, f"Expected enemy to flip P1 and build net lead on discrete flow: got {end_m2:.3f}"


def test_minimax_action_on_executed_no_premature_state_mutation() -> None:
    """Bug #4: MinimaxExpandMind must NOT mutate state during suggest_actions; Action.on_executed
    and ctx.acted_minds only commit after HiveMindBot actually executes the winning action."""
    from galcon_bot_arena.bots.hivemind import HiveMindBot, PassMind
    from galcon_bot_arena.bots.hivemind.core import Action, Mind, SendLeg
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind

    class _OutbidSendMind(Mind):
        name = "OutbidSend"

        def __init__(self, *, src_id: int, target_id: int, ships: float = 2.0, prio: float = 500.0, max_fires: int = 1):
            self.src_id = src_id
            self.target_id = target_id
            self.ships = ships
            self.prio = prio
            self.max_fires = max_fires
            self.fires = 0

        def suggest_actions(self, ctx):
            if self.fires >= self.max_fires:
                return []
            self.fires += 1
            return [
                Action.make_send(
                    priority=self.prio,
                    mind=self.name,
                    description="outbid",
                    target_id=self.target_id,
                    legs=[SendLeg(src_id=self.src_id, desired_ships=self.ships)],
                )
            ]

    # --- Case 1: Rush-punish outbid on Round 0 must NOT lock RushMind out of Round 1 ---
    from galcon_bot_arena.bots.hivemind.minimax_expand import RushMind
    ps = generate_galcon_map(seed=29523, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim1 = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    mm1 = MinimaxExpandMind()
    rp1 = RushMind()
    bot1 = HiveMindBot(minds=[mm1, rp1, PassMind()])
    o0 = bot1.act(sim1, 1)
    sim1.step({1: o0, 2: [SendOrder(src_id=2, dst_id=16, percent=45)]})
    bot1_outbid = HiveMindBot(
        minds=[rp1, _OutbidSendMind(src_id=1, target_id=21, ships=2.0, prio=500.0, max_fires=1), PassMind()],
        one_move_per_tick=False,
    )
    o1 = bot1_outbid.act(sim1, 1)
    assert len(o1) == 2 and any(isinstance(o, SendOrder) and o.percent == 100 for o in o1), (
        f"Expected Rush-Punish to still execute in Round 1 after being outbid in Round 0: {o1}"
    )

    # --- Case 2: Conditional mirror outbid (max_rounds=1) must NOT pollute _conditional_mirror_pids ---
    planets_m = [
        Planet(1, 1, 70.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 70.0, 560.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 36.0, 165.0, 95.0, 130.0, 22.0),
        Planet(4, 0, 36.0, 455.0, 305.0, 130.0, 22.0),
    ]
    sim2 = GalconSim(planets_m, [], width=640.0, height=400.0, allow_redirect=True, max_ticks=240, use_cpp=True)
    mm2 = MinimaxExpandMind()
    sim2.step({1: [], 2: [SendOrder(src_id=2, dst_id=4, percent=65)]})
    bot2_outbid = HiveMindBot(
        minds=[mm2, _OutbidSendMind(src_id=1, target_id=2, ships=2.0, prio=500.0, max_fires=1), PassMind()],
        max_rounds=1,
    )
    o2 = bot2_outbid.act(sim2, 1)
    assert len(o2) == 1 and o2[0].dst_id == 2
    assert mm2._conditional_mirror_pids == set(), f"Outbid conditional mirror polluted state: {mm2._conditional_mirror_pids}"
    assert "conditional_mirror_target" not in mm2.last_plan_stats

    # --- Case 3: Abort-redirect outbid must keep mirror tracked (max_rounds=1) AND still abort in Round 1 ---
    sim3 = GalconSim(planets_m, [], width=640.0, height=400.0, allow_redirect=True, max_ticks=240, use_cpp=True)
    mm3 = MinimaxExpandMind()
    bot3 = HiveMindBot(minds=[mm3, PassMind()])
    sim3.step({1: [], 2: [SendOrder(src_id=2, dst_id=4, percent=65)]})
    o3_1 = bot3.act(sim3, 1)
    assert mm3._conditional_mirror_pids == {3}
    sim3.step({1: o3_1, 2: []})
    en_fls = [fl for fl in sim3.fleets.values() if fl.owner == 2 and fl.target == 4]
    sim3.step({1: bot3.act(sim3, 1), 2: [RedirOrder(fleet_id=fl.id, dst_id=2) for fl in en_fls]})

    # 3a. Outbid on max_rounds=1 -> abort does not execute, so P3 stays in _conditional_mirror_pids!
    bot3_out1 = HiveMindBot(
        minds=[mm3, _OutbidSendMind(src_id=1, target_id=2, ships=2.0, prio=500.0, max_fires=1), PassMind()],
        max_rounds=1,
    )
    o3_a = bot3_out1.act(sim3, 1)
    assert all(not isinstance(o, RedirOrder) for o in o3_a)
    assert mm3._conditional_mirror_pids == {3}, "Outbid abort must NOT discard P3 from _conditional_mirror_pids"

    # 3b. Outbid on Round 0 with multi-round bot -> Round 1 STILL aborts P3 and THEN clears tracking!
    bot3_out2 = HiveMindBot(
        minds=[mm3, _OutbidSendMind(src_id=1, target_id=2, ships=2.0, prio=500.0, max_fires=1), PassMind()],
        one_move_per_tick=False,
    )
    o3_b = bot3_out2.act(sim3, 1)
    assert any(isinstance(o, RedirOrder) and o.dst_id == 1 for o in o3_b), (
        f"Expected abort-redirect to execute in Round 1 after Round-0 outbid: {o3_b}"
    )
    assert mm3._conditional_mirror_pids == set()

    # --- Case 4: Losing-branch _active_relays must NOT leak, AND winning-branch relay MUST commit only on execution ---
    planets_r = [
        Planet(1, 1, 100.0, 60.0, 200.0, 100.0, 22.0),
        Planet(2, 2, 100.0, 560.0, 200.0, 100.0, 22.0),
        Planet(3, 0, 5.0, 140.0, 110.0, 30.0, 26.0),   # hub for lower-prod branch A (P3 -> P4)
        Planet(4, 0, 5.0, 210.0, 55.0, 35.0, 16.0),    # downstream of P3
        Planet(5, 0, 5.0, 140.0, 290.0, 120.0, 22.0),  # higher-prod direct branch B (wins!)
    ]
    sim4 = GalconSim(planets_r, [], width=620.0, height=400.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    mm4 = MinimaxExpandMind()
    o4 = HiveMindBot(minds=[mm4, PassMind()]).act(sim4, 1)
    assert len(o4) == 1 and o4[0].dst_id == 5
    assert mm4._active_relays == {}, f"Losing branch P3->P4 leaked into _active_relays: {mm4._active_relays}"

    # 4b. When the relay branch IS the winning branch: outbid -> empty; executed -> populated!
    planets_r2 = [
        Planet(1, 1, 100.0, 60.0, 200.0, 100.0, 22.0),
        Planet(2, 2, 100.0, 560.0, 200.0, 100.0, 22.0),
        Planet(3, 0, 5.0, 140.0, 110.0, 80.0, 26.0),
        Planet(4, 0, 5.0, 210.0, 55.0, 80.0, 16.0),
    ]
    sim4b = GalconSim(planets_r2, [], width=620.0, height=400.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    mm4b = MinimaxExpandMind()
    o4b_out = HiveMindBot(
        minds=[mm4b, _OutbidSendMind(src_id=1, target_id=2, ships=2.0, prio=500.0, max_fires=1), PassMind()],
        max_rounds=1,
    ).act(sim4b, 1)
    assert len(o4b_out) == 1 and o4b_out[0].dst_id == 2
    assert mm4b._active_relays == {}, f"Outbid winning relay leaked into _active_relays: {mm4b._active_relays}"

    o4b_win = HiveMindBot(minds=[mm4b, PassMind()]).act(sim4b, 1)
    assert len(o4b_win) == 1 and o4b_win[0].dst_id == 3
    assert 3 in mm4b._active_relays and mm4b._active_relays[3][0] == 4, (
        f"Expected executed relay branch to commit P3->P4 into _active_relays: {mm4b._active_relays}"
    )


def test_minimax_bug5a_decoy_plus_feint_crucial_fleet_tracking() -> None:
    """Bug #5a: A tiny close decoy + large far feint must NEVER bait an early non-abortable
    expansion, and an in-flight conditional mirror must abort if only the tiny decoy lands
    before it while the crucial far feint is still redirectable."""
    from galcon_bot_arena.bots.hivemind import HiveMindBot, PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind

    # 1. Pre-launch guard: Red sends 5% tiny decoy to P5 (0.5s) + 60% big far feint to P4 (4.2s).
    #    P5 alone is NOT enough to make P3 safe, and crucial P4 lands long after P3 (~0.85s) -> MUST HOLD!
    planets = [
        Planet(1, 1, 75.0, 60.0, 200.0, 100.0, 24.0),   # Blue home
        Planet(2, 2, 85.0, 580.0, 200.0, 100.0, 24.0),  # Red home
        Planet(3, 0, 36.0, 155.0, 125.0, 120.0, 24.0),  # Blue tempting neutral (~0.85s)
        Planet(4, 0, 34.0, 360.0, 335.0, 100.0, 22.0),  # Red FAR crucial feint (~4.2s)
        Planet(5, 0, 3.0, 495.0, 175.0, 20.0, 14.0),    # Red TINY close decoy (~0.5s)
    ]
    sim = GalconSim(planets, [], width=640.0, height=400.0, allow_redirect=True, max_ticks=240, use_cpp=True)
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    bot = HiveMindBot(minds=[mm, PassMind()])
    sim.step({1: [], 2: [SendOrder(src_id=2, dst_id=5, percent=5), SendOrder(src_id=2, dst_id=4, percent=60)]})
    for t in range(1, 6):
        o1 = bot.act(sim, 1)
        assert o1 == [], f"Tick {t}: Decoy P5 + far feint P4 must NOT bait early P3 launch: {o1}"
        sim.step({1: o1, 2: []})

    # 2. Positive case: once crucial P4 actually gets close enough (t_e_front < t_m_front - 0.8*dt),
    #    Blue DOES conditionally pre-launch P1->P3 right on cue!
    launched_p3 = False
    for t in range(6, 18):
        o1 = bot.act(sim, 1)
        if any(isinstance(o, SendOrder) and o.dst_id == 3 for o in o1):
            launched_p3 = True
            assert mm.last_plan_stats.get("conditional_mirror_target") == 3
            break
        sim.step({1: o1, 2: []})
    assert launched_p3, "Expected Blue to pre-launch P1->P3 once crucial P4 gets close enough"

    # 3. In-flight abort guard: suppose Blue already has a tracked conditional mirror fleet heading
    #    to P3 (~0.85s), while Red has tiny decoy P5 (0.2s) + crucial far feint P4 (4.0s).
    #    Because P5 alone does NOT cover P3 and P4 lands after P3, Blue MUST abort immediately!
    sim_ab = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [],
        width=640.0,
        height=400.0,
        allow_redirect=True,
        max_ticks=240,
        use_cpp=True,
    )
    mm_ab = MinimaxExpandMind(time_budget_ms=50.0)
    bot_ab = HiveMindBot(minds=[mm_ab, PassMind()])
    sim_ab.step({
        1: [SendOrder(src_id=1, dst_id=3, percent=50)],
        2: [SendOrder(src_id=2, dst_id=5, percent=5), SendOrder(src_id=2, dst_id=4, percent=60)],
    })
    mm_ab._conditional_mirror_pids.add(3)
    o_ab = bot_ab.act(sim_ab, 1)
    assert any(isinstance(o, RedirOrder) and o.dst_id == 1 for o in o_ab), (
        f"Expected immediate abort when only tiny decoy P5 lands before P3 while crucial P4 is far: {o_ab}"
    )


def test_minimax_bug5b_physical_front_eta_and_spawn_radius_touch() -> None:
    """Bug #5b: Physical leading-ship ETA + Vogel spawn-disc front advance eliminate 1.96*radius
    false aborts AND correctly predict 0.0s instant touch when spawning next to a very close planet."""
    from galcon_bot_arena.bots.hivemind import HiveMindBot, PassMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.feint import _estimate_launch_front_eta, _fleet_front_eta
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. Very close neutral where Vogel spawn disc touches target at t=0 -> MUST return 0.0s!
    planets_close = [
        Planet(1, 1, 100.0, 100.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 100.0, 500.0, 200.0, 100.0, 24.0),
        # Center distance = 70px, radii = 24+20+12 = 56px -> raw edge distance = 14px < spawn_disc_r (~34px for 40s)!
        Planet(3, 0, 39.0, 170.0, 200.0, 100.0, 20.0),
    ]
    sim_c = GalconSim(planets_close, [], width=600.0, height=400.0, allow_redirect=True, use_cpp=True)
    tc_c = TunnelCache(StaticMapGeometry(planets_close))
    ctx_c = HiveContext(
        sim=sim_c, player=1, opp=2, tunnels=tc_c.get([1, 2]),
        timelines=build_planet_timelines(sim_c, 1), reservations=ShipReservations(),
        live_ships={1: 100.0}, my_tunnels=tc_c.get([1]), en_tunnels=tc_c.get([2]),
        tunnel_cache=tc_c, my_total_ships=100.0, en_total_ships=100.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind()
    tctx_c, root_c = mm._build_state(ctx_c)
    t_touch = _estimate_launch_front_eta(tctx_c, root_c, 1, tctx_c.id_to_idx[3])
    assert t_touch == 0.0, f"Expected 0.0s instant spawn-touch for very close neutral, got {t_touch:.3f}s"

    # 2. Pre-launch spawn-front estimate matches 1-tick-later physical _fleet_front_eta within 0.08s!
    planets_mid = [
        Planet(1, 1, 100.0, 100.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 100.0, 550.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 39.0, 280.0, 200.0, 100.0, 20.0),
    ]
    sim_m = GalconSim(planets_mid, [], width=600.0, height=400.0, allow_redirect=True, use_cpp=True)
    tc_m = TunnelCache(StaticMapGeometry(planets_mid))
    ctx_m = HiveContext(
        sim=sim_m, player=1, opp=2, tunnels=tc_m.get([1, 2]),
        timelines=build_planet_timelines(sim_m, 1), reservations=ShipReservations(),
        live_ships={1: 100.0}, my_tunnels=tc_m.get([1]), en_tunnels=tc_m.get([2]),
        tunnel_cache=tc_m, my_total_ships=100.0, en_total_ships=100.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    tctx_m, root_m = mm._build_state(ctx_m)
    t_pre = _estimate_launch_front_eta(tctx_m, root_m, 1, tctx_m.id_to_idx[3])
    sim_m.step({1: [SendOrder(src_id=1, dst_id=3, percent=40)], 2: []})
    fl_m = next(iter(sim_m.fleets.values()))
    t_after_1t = _fleet_front_eta(fl_m, sim_m.planets[3], sim_m, include_obs=False)
    expected_after_1t = t_pre - sim_m.tick_dt
    assert abs(t_after_1t - expected_after_1t) < 0.08, (
        f"Pre-launch front ETA ({t_pre:.3f}s - 0.25s = {expected_after_1t:.3f}s) diverged from physical 1-tick ETA ({t_after_1t:.3f}s)"
    )

    # 3. Seed 29523 genuine P2->P18 (35%) commit at T0 -> ZERO false aborts across T0..T19!
    ps = generate_galcon_map(seed=29523, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim_s = GalconSim(ps, [], width=618.0, height=412.0, allow_redirect=True, max_ticks=240, use_cpp=True)
    mm_s = MinimaxExpandMind(time_budget_ms=50.0)
    bot_s = HiveMindBot(minds=[mm_s, PassMind()])
    redirs = []
    for t in range(20):
        o1 = bot_s.act(sim_s, 1)
        o2 = [SendOrder(src_id=2, dst_id=18, percent=35)] if t == 0 else []
        redirs.extend(o for o in o1 if isinstance(o, RedirOrder))
        sim_s.step({1: o1, 2: o2})
    assert redirs == [], f"Genuine P18 commit must produce 0 false aborts, got {redirs}"


def test_minimax_bug6_cache_keys_include_inflight_ships() -> None:
    """Bug #6: safety_cache and greedy_cache must include inflight_ships whenever owned
    landing tails exist, so states that differ only in inflight_ships never collide."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # P1 has 45 ships on planet + 30 incoming friendly ships (inflight_ships=30); P2 has 55 ships.
    # P3 (16s, 140p) is SAFE with inflight_ships=30, UNSAFE with inflight_ships=0!
    planets = [
        Planet(1, 1, 45.0, 80.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 55.0, 360.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 16.0, 150.0, 130.0, 140.0, 20.0),
    ]
    inc_fl = Fleet(id=701, owner=1, ships=30.0, x=40.0, y=200.0, source=1, target=1, radius=6.0, num_units=10)
    sim = GalconSim(planets, [inc_fl], width=480.0, height=400.0, allow_redirect=False, use_cpp=True)
    tc = TunnelCache(StaticMapGeometry(planets))
    ctx = HiveContext(
        sim=sim, player=1, opp=2, tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
        live_ships={1: 45.0}, my_tunnels=tc.get([1]), en_tunnels=tc.get([2]), tunnel_cache=tc,
        my_total_ships=75.0, en_total_ships=55.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind()
    tctx, state_rich = mm._build_state(ctx)
    state_poor = state_rich.clone_shallow()
    state_poor.inflight_ships[tctx.id_to_idx[1]] = 0.0

    shared_cache = {}
    res_rich = mm._step2_pick_next(tctx, state_rich, 1, 16.0, 4.0, safety_cache=shared_cache)
    res_poor_fresh = mm._step2_pick_next(tctx, state_poor, 1, 16.0, 4.0, safety_cache={})
    res_poor_shared = mm._step2_pick_next(tctx, state_poor, 1, 16.0, 4.0, safety_cache=shared_cache)

    # Rich state takes P3 safely; poor state (0 inflight) must match fresh evaluation bit-for-bit!
    assert res_rich[0] == tctx.id_to_idx[3]
    assert res_poor_fresh[0] is None
    assert res_poor_shared == res_poor_fresh, (
        f"safety_cache aliased on inflight_ships: shared={res_poor_shared} vs fresh={res_poor_fresh}"
    )
    assert abs(res_rich[3] - res_poor_shared[3]) > 20.0
    # Verify cache keys actually contain non-empty inflight tuples when init_owned_inc_ships > 0
    assert any(len(k) >= 7 and len(k[6]) == tctx.n for k in shared_cache.keys())


def test_minimax_bug7_conditional_mirror_no_bloat_and_safe_relay() -> None:
    """Bug #7:
    1) Conditional mirror launches must NOT bundle extra unchecked Nash-PV follow-up ships.
    2) Tunneling through a non-conditional neutral hub stages ONE clean relay wave (no duplicate
       re-send on the next tick, and does not mis-tag the committed hub as conditional).
    3) Tunneling skips any intermediate neutral hub that IS itself in conditional_mirror_pids."""
    import time
    from galcon_bot_arena.bots.hivemind import HiveMindBot, PassMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.execution import build_bundled_expand_action
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # --- Case 7a: Conditional mirror P3 must send <= 55%, NOT bloated with P5! ---
    planets_7a = [
        Planet(1, 1, 75.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 75.0, 540.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 38.0, 165.0, 115.0, 140.0, 28.0),
        Planet(5, 0, 20.0, 255.0, 50.0, 110.0, 22.0),
        Planet(4, 0, 38.0, 445.0, 285.0, 140.0, 22.0),
    ]
    sim_7a = GalconSim(planets_7a, [], width=640.0, height=400.0, allow_redirect=True, use_cpp=True)
    mm_7a = MinimaxExpandMind(time_budget_ms=50.0)
    bot_7a = HiveMindBot(minds=[mm_7a, PassMind()])
    sim_7a.step({1: [], 2: [SendOrder(src_id=2, dst_id=4, percent=65)]})
    o1_7a = bot_7a.act(sim_7a, 1)
    assert len(o1_7a) == 1 and isinstance(o1_7a[0], SendOrder)
    assert o1_7a[0].dst_id == 3 and o1_7a[0].percent <= 55, (
        f"Conditional mirror launch to P3 must NOT be bloated by Nash-PV P5 ships: {o1_7a}"
    )
    assert mm_7a._conditional_mirror_pids == {3}
    assert mm_7a._active_relays == {}

    # --- Case 7b (non-conditional neutral hub P3): ONE clean 40% relay wave, ZERO duplicate send on F02! ---
    planets_7b = [
        Planet(1, 1, 90.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 90.0, 560.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 12.0, 145.0, 130.0, 80.0, 28.0),
        Planet(5, 0, 28.0, 235.0, 65.0, 130.0, 24.0),
        Planet(4, 0, 38.0, 445.0, 290.0, 100.0, 22.0),
    ]
    sim_7b = GalconSim(planets_7b, [], width=620.0, height=400.0, allow_redirect=True, use_cpp=True)
    mm_7b = MinimaxExpandMind(time_budget_ms=50.0)
    bot_7b = HiveMindBot(minds=[mm_7b, PassMind()])
    sim_7b.step({1: [SendOrder(src_id=1, dst_id=3, percent=15)], 2: [SendOrder(src_id=2, dst_id=4, percent=55)]})
    o_f1 = bot_7b.act(sim_7b, 1)
    assert len(o_f1) == 1 and isinstance(o_f1[0], SendOrder) and o_f1[0].dst_id == 3 and o_f1[0].percent == 40
    # Non-conditional P3 must NOT be tagged as a conditional mirror capture!
    assert 3 not in mm_7b._conditional_mirror_pids
    sim_7b.step({1: o_f1, 2: []})
    o_f2 = bot_7b.act(sim_7b, 1)
    assert o_f2 == [], f"Expected NO duplicate relay send on F02 when 31 surplus ships are already flying to P3: {o_f2}"

    # --- Case 7b (conditional neutral hub P3): build_bundled_expand_action must skip tunneling through P3 ---
    sim_7c = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets_7b],
        [],
        width=620.0,
        height=400.0,
        allow_redirect=True,
        use_cpp=True,
    )
    sim_7c.step({1: [SendOrder(src_id=1, dst_id=3, percent=15)], 2: []})
    tc_c = TunnelCache(StaticMapGeometry(list(sim_7c.planets.values())))
    ctx_c = HiveContext(
        sim=sim_7c, player=1, opp=2, tunnels=tc_c.get([1, 2]),
        timelines=build_planet_timelines(sim_7c, 1), reservations=ShipReservations(),
        live_ships={1: sim_7c.planets[1].ships}, my_tunnels=tc_c.get([1]), en_tunnels=tc_c.get([2]),
        tunnel_cache=tc_c, my_total_ships=sim_7c.total_ships(1), en_total_ships=sim_7c.total_ships(2),
        my_total_prod=100.0, en_total_prod=100.0,
    )
    mm_c = MinimaxExpandMind()
    tctx_c, root_c = mm_c._build_state(ctx_c)
    p5_idx = tctx_c.id_to_idx[5]
    # When P3 is NOT conditional -> tunnels P5 through P3 (target_id == 3)
    acts_normal = build_bundled_expand_action(
        ctx_c, tctx_c, root_c, root_c, [(p5_idx, "step2", 10.0, 10.0)],
        mind_name="Expand", horizon_T=20.0, t_start=time.perf_counter(),
        enable_planned_tunneling=True, last_nash_pv_my_idxs=[], used_conditional_mirror=True,
        active_relays={}, conditional_mirror_pids=set(), last_plan_stats={},
    )
    assert len(acts_normal) == 1 and acts_normal[0].target_id == 3
    # When P3 IS a conditional neutral -> skips tunneling through P3, flies direct to P5 (target_id == 5)!
    acts_cond = build_bundled_expand_action(
        ctx_c, tctx_c, root_c, root_c, [(p5_idx, "step2", 10.0, 10.0)],
        mind_name="Expand", horizon_T=20.0, t_start=time.perf_counter(),
        enable_planned_tunneling=True, last_nash_pv_my_idxs=[], used_conditional_mirror=True,
        active_relays={}, conditional_mirror_pids={3}, last_plan_stats={},
    )
    assert len(acts_cond) == 1 and acts_cond[0].target_id == 5, (
        f"Must NOT tunnel through uncaptured conditional neutral P3, expected direct target_id=5, got {acts_cond}"
    )


def test_minimax_bug8_multimind_integration_b_c_d() -> None:
    """Bug #8b, #8c, #8d: Full HiveMindBot multi-mind integration tests:
    - 8b: build_bundled_expand_action sets neutral_cost/t_cap so DefendRushMind doesn't penalize
          relay ships as burned neutral cost, and OvercaptureMind exempts minimax_expand & rush_punish.
    - 8c: MinimaxExpandMind.grade_action protects in-flight relay, conditional-mirror, and essential
          uncontested neutral-capture fleets from non-defensive redirects (e.g., FloatMind) while
          still allowing DefendMind / expand_abort overrides.
    - 8d: bot.py _try_execute_action exempts rush_punish from the proj_ships > 8.0 attack block."""
    from galcon_bot_arena.bots.hivemind import (
        DefendRushMind,
        HiveMindBot,
        HiveMindParams,
        OvercaptureMind,
        PassMind,
    )
    from galcon_bot_arena.bots.hivemind.core import Action, HiveContext
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # --- 8b: Relay onto already-captured P3 has neutral_cost=0.0 -> 0 DefendRush / Overcapture penalty ---
    planets_8b = [
        Planet(1, 1, 95.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 100.0, 560.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 4.0, 145.0, 130.0, 55.0, 28.0),
        Planet(5, 0, 22.0, 250.0, 65.0, 110.0, 22.0),
        Planet(4, 0, 45.0, 465.0, 300.0, 80.0, 20.0),
    ]
    sim_8b = GalconSim(planets_8b, [], width=620.0, height=400.0, allow_redirect=True, use_cpp=True)
    sim_8b.step({1: [SendOrder(src_id=1, dst_id=3, percent=10)], 2: [SendOrder(src_id=2, dst_id=4, percent=75)]})
    mm_8b = MinimaxExpandMind(time_budget_ms=50.0)
    bot_8b = HiveMindBot(
        minds=[mm_8b, OvercaptureMind(), DefendRushMind(), PassMind()],
        params=HiveMindParams(),
        record_trace=True,
    )
    o_8b = bot_8b.act(sim_8b, 1)
    assert len(o_8b) == 1 and isinstance(o_8b[0], SendOrder) and o_8b[0].dst_id == 3
    exp_cands = [c for c in bot_8b.last_decision_trace.candidates if c.mind_name == "Expand"]
    assert exp_cands and exp_cands[0].meta["neutral_cost"] == 0.0
    assert all(op.mind not in ("DefendRush", "Overcapture") for op in exp_cands[0].opinions), (
        f"Expected 0 DefendRush/Overcapture penalty on 0-cost relay staging, got {exp_cands[0].opinions}"
    )

    # --- 8c: MinimaxExpandMind.grade_action blocks FloatMind hijack of relay/expand fleet, allows DefendMind ---
    planets_8c = [
        Planet(1, 1, 80.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 80.0, 560.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 12.0, 165.0, 115.0, 90.0, 22.0),
    ]
    fl_cap = Fleet(id=910, owner=1, ships=14.0, x=110.0, y=160.0, source=1, target=3, radius=6.0, num_units=8)
    sim_8c = GalconSim(planets_8c, [fl_cap], width=620.0, height=400.0, allow_redirect=True, use_cpp=True)
    tc_8c = TunnelCache(StaticMapGeometry(planets_8c))
    ctx_8c = HiveContext(
        sim=sim_8c, player=1, opp=2, tunnels=tc_8c.get([1, 2]),
        timelines=build_planet_timelines(sim_8c, 1), reservations=ShipReservations(),
        live_ships={1: 80.0}, params=HiveMindParams(),
    )
    mm_8c = MinimaxExpandMind()
    float_hijack = Action.make_redirect(
        priority=15.0, mind="Float", description="float-retreat", target_id=1, fleet_ids=[910], tags=("float_retreat",)
    )
    defend_override = Action.make_redirect(
        priority=80.0, mind="Defend", description="defend-home", target_id=1, fleet_ids=[910], tags=("defend",)
    )
    op_hijack = mm_8c.grade_action(float_hijack, ctx_8c)
    op_defend = mm_8c.grade_action(defend_override, ctx_8c)
    assert op_hijack is not None and op_hijack.delta <= -25.0, f"Expected strong hijack penalty, got {op_hijack}"
    assert op_defend is None, f"DefendMind emergency redirect must NOT be penalized: {op_defend}"

    # Real 26p Seed 2004 full HiveMindBot check: 0 FloatMind neutral-fleet hijacks across 20 ticks!
    ps_2004 = generate_galcon_map(seed=2004, num_planets=26, width=618.0, height=412.0, symmetric=True)
    sim_2004 = GalconSim(ps_2004, [], width=618.0, height=412.0, allow_redirect=True, max_ticks=240, use_cpp=True)
    base_bot = HiveMindBot(params=HiveMindParams())
    mm_2004 = MinimaxExpandMind(time_budget_ms=50.0)
    bot1_2004 = HiveMindBot(
        minds=[mm_2004 if m.name == "Expand" else m for m in base_bot.minds],
        params=HiveMindParams(),
        record_trace=True,
    )
    bot2_2004 = HiveMindBot(params=HiveMindParams())
    for t in range(20):
        o1 = bot1_2004.act(sim_2004, 1)
        o2 = bot2_2004.act(sim_2004, 2)
        for c in bot1_2004.last_decision_trace.chosen:
            if c.action_type == "redirect" and c.mind_name == "Float":
                for fid in c.fleet_ids:
                    fl = sim_2004.fleets.get(fid)
                    if fl is not None:
                        tp_f = sim_2004.planets[fl.target]
                        other_inc = sum(
                            f2.ships
                            for f2 in sim_2004.fleets.values()
                            if f2.owner == 1 and f2.target == tp_f.id and f2.id != fl.id
                        )
                        is_protected = (
                            tp_f.id in mm_2004._active_relays
                            or tp_f.id in mm_2004._conditional_mirror_pids
                            or (tp_f.owner == 0 and other_inc < tp_f.ships + 0.5)
                        )
                        assert not is_protected, (
                            f"Seed 2004 T{t}: FloatMind hijacked protected fleet {fl.id} targeting P{tp_f.id}: {c.description}"
                        )
        sim_2004.step({1: o1, 2: o2})

    # --- 8d: bot.py:378 must NOT block a winning neutral-tunnel rush_punish when neutral projects >8 friendly ships ---
    planets_8d = [
        Planet(1, 1, 95.0, 80.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 65.0, 440.0, 200.0, 160.0, 24.0),
        Planet(3, 0, 2.0, 260.0, 200.0, 80.0, 34.0),
    ]
    fl_my = Fleet(id=901, owner=1, ships=16.0, x=150.0, y=200.0, source=1, target=3, radius=5.0, num_units=8)
    fl_en = Fleet(id=902, owner=2, ships=2.0, x=390.0, y=200.0, source=2, target=3, radius=3.0, num_units=2)
    sim_8d = GalconSim(planets_8d, [fl_my, fl_en], width=520.0, height=400.0, allow_redirect=False, use_cpp=True)
    from galcon_bot_arena.bots.hivemind.minimax_expand import RushMind
    mm_8d = MinimaxExpandMind(time_budget_ms=50.0)
    bot_8d = HiveMindBot(minds=[mm_8d, RushMind(), OvercaptureMind(), PassMind()], params=HiveMindParams())
    o_8d = bot_8d.act(sim_8d, 1)
    assert len(o_8d) == 1 and isinstance(o_8d[0], SendOrder) and o_8d[0].src_id == 1 and o_8d[0].dst_id == 3 and o_8d[0].percent == 100, (
        f"Expected winning neutral-tunnel rush_punish P1->P3(100%) to execute immediately, got {o_8d}"
    )


def test_minimax_bug8a_round0_pending_sends_preserved_in_round1() -> None:
    """Bug #8a: Same-tick Round-0 sends (ctx.pending_sends) must NOT vanish in Round-1
    build_expand_state / Full-Attack, and calm owned feeds must use their real travel ETA."""
    from galcon_bot_arena.bots.hivemind import DefendMind, HiveMindBot, HiveMindParams, PassMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import _simulate_full_attack_state
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. Round-0 DefendMind defends front P6 -> Round-1 MinimaxExpandMind MUST see those defending
    #    ships in flight and ALSO expand to safe neutral P4 on the exact same tick!
    planets = [
        Planet(1, 1, 120.0, 60.0, 200.0, 100.0, 24.0),
        Planet(6, 1, 10.0, 220.0, 200.0, 110.0, 22.0),
        Planet(4, 0, 18.0, 115.0, 105.0, 95.0, 22.0),
        Planet(2, 2, 100.0, 460.0, 200.0, 100.0, 24.0),
        Planet(7, 2, 30.0, 520.0, 120.0, 80.0, 20.0),
    ]
    sim = GalconSim(planets, [], width=580.0, height=360.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    sim.step({1: [], 2: [SendOrder(src_id=2, dst_id=6, percent=40)]})
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    bot = HiveMindBot(
        minds=[DefendMind(), mm, PassMind()],
        params=HiveMindParams(),
        record_trace=True,
        one_move_per_tick=False,
    )
    orders = bot.act(sim, 1)
    chosen_names = [a.mind_name for a in bot.last_decision_trace.chosen]
    assert chosen_names == ["Defend", "Expand"], (
        f"Expected Defend (R0) + Expand (R1) on same tick, got chosen={chosen_names}, orders={orders}"
    )
    assert any(isinstance(o, SendOrder) and o.dst_id == 6 for o in orders)
    assert any(isinstance(o, SendOrder) and o.dst_id == 4 for o in orders)

    # 2. Direct conservation check: issuing a 30-ship pending_send from P1 -> P6 (calm owned hub ~3s away)
    #    must preserve all 30 ships in Full-Attack AND set inflight_dist[P6] to the real travel distance (> 1.5s)!
    planets_c = [
        Planet(1, 1, 80.0, 60.0, 200.0, 100.0, 24.0),
        Planet(6, 1, 20.0, 220.0, 200.0, 100.0, 22.0),
        Planet(2, 2, 80.0, 480.0, 200.0, 100.0, 24.0),
    ]
    sim_c = GalconSim(planets_c, [], width=560.0, height=360.0, allow_redirect=False, max_ticks=240, use_cpp=True)
    tc_c = TunnelCache(StaticMapGeometry(planets_c))
    ctx_before = HiveContext(
        sim=sim_c, player=1, opp=2, tunnels=tc_c.get([1, 6, 2]),
        timelines=build_planet_timelines(sim_c, 1), reservations=ShipReservations(),
        live_ships={1: 80.0, 6: 20.0}, my_tunnels=tc_c.get([1, 6]), en_tunnels=tc_c.get([2]),
        tunnel_cache=tc_c, my_total_ships=100.0, en_total_ships=80.0, my_total_prod=200.0, en_total_prod=100.0,
    )
    ctx_after = HiveContext(
        sim=sim_c, player=1, opp=2, tunnels=tc_c.get([1, 6, 2]),
        timelines=build_planet_timelines(sim_c, 1), reservations=ShipReservations(),
        live_ships={1: 80.0, 6: 20.0}, my_tunnels=tc_c.get([1, 6]), en_tunnels=tc_c.get([2]),
        tunnel_cache=tc_c, my_total_ships=100.0, en_total_ships=80.0, my_total_prod=200.0, en_total_prod=100.0,
    )
    sent = ctx_after.issue_send(1, 6, 30.0, use_tunnel=False)
    assert sent >= 28.0
    tctx_b, root_b = mm._build_state(ctx_before)
    tctx_a, root_a = mm._build_state(ctx_after)
    p6_i = tctx_a.id_to_idx[6]
    # Real travel time P1->P6 is ~2.8s (NOT tick_dt=0.25s!)
    assert root_a.inflight_ships[p6_i] == sent
    assert root_a.inflight_dist[p6_i] / tctx_a.speed > 1.5, (
        f"Expected real travel ETA > 1.5s for Round-0 pending_send, got {root_a.inflight_dist[p6_i]/tctx_a.speed:.2f}s"
    )
    # Full-Attack end net on P6 must NOT lose the 30 sent ships!
    _, end_b, _, _, _ = _simulate_full_attack_state(tctx_b, root_b, defender=1, target_idx=p6_i, root_player=1)
    _, end_a, _, _, _ = _simulate_full_attack_state(tctx_a, root_a, defender=1, target_idx=p6_i, root_player=1)
    assert abs(end_a - end_b) < 3.0, f"Pending send ships vanished or double-counted in Full-Attack: before={end_b:.1f}, after={end_a:.1f}"


def test_minimax_bug9_no_partial_neutral_fleet_double_count() -> None:
    """Bug #9a & #9b:
    - 9a (Redirect ON): An unabsorbed partial friendly fleet heading to a neutral must NOT also
      discount root.ships[neutral] while remaining redirectable in tctx.fleets.
    - 9a (Redirect OFF): An uncontested partial friendly fleet irrevocably reduces neutral cost.
    - 9b: A neutral in _conditional_mirror_pids with too few incoming ships (< p.ships + 0.5)
      must NOT be falsely marked as captured/owned."""
    from galcon_bot_arena.bots.hivemind import DefendMind, HiveMindBot, HiveMindParams, PassMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. Bug #9a (Redirect ON): partial 30s fleet toward 44s rear neutral P3 must NOT trick Blue
    #    into dumping another 30% into P3 when Red (76s) is ready to rush P1!
    planets = [
        Planet(1, 1, 86.0, 170.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 44.0, 75.0, 130.0, 120.0, 24.0),
        Planet(2, 2, 76.0, 520.0, 200.0, 100.0, 24.0),
    ]
    sim_r1 = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [],
        width=580.0,
        height=360.0,
        allow_redirect=True,
        max_ticks=240,
        use_cpp=True,
    )
    sim_r1.step({1: [SendOrder(src_id=1, dst_id=3, percent=35)], 2: []})
    mm_r1 = MinimaxExpandMind(time_budget_ms=50.0)
    tc_r1 = TunnelCache(StaticMapGeometry(list(sim_r1.planets.values())))
    ctx_r1 = HiveContext(
        sim=sim_r1, player=1, opp=2, tunnels=tc_r1.get([1, 2]),
        timelines=build_planet_timelines(sim_r1, 1), reservations=ShipReservations(),
        live_ships={1: sim_r1.planets[1].ships}, my_tunnels=tc_r1.get([1]), en_tunnels=tc_r1.get([2]),
        tunnel_cache=tc_r1, my_total_ships=sim_r1.total_ships(1), en_total_ships=sim_r1.total_ships(2),
        my_total_prod=100.0, en_total_prod=100.0,
    )
    tctx_r1, root_r1 = mm_r1._build_state(ctx_r1)
    p3_i = tctx_r1.id_to_idx[3]
    assert root_r1.owner[p3_i] == 0 and root_r1.ships[p3_i] == 44.0, (
        f"Redirect ON must NOT double-count partial fleet by shrinking neutral cost: {root_r1.ships[p3_i]}"
    )
    o_r1 = HiveMindBot(minds=[DefendMind(), mm_r1, PassMind()], params=HiveMindParams()).act(sim_r1, 1)
    assert o_r1 == [], f"Expected Blue to refuse suicidal P3 dump under Redirect ON, got {o_r1}"

    # 2. Bug #9a (Redirect OFF): uncontested partial fleet irrevocably lowers neutral garrison!
    sim_r0 = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [],
        width=580.0,
        height=360.0,
        allow_redirect=False,
        max_ticks=240,
        use_cpp=True,
    )
    sim_r0.step({1: [SendOrder(src_id=1, dst_id=3, percent=35)], 2: []})
    mm_r0 = MinimaxExpandMind(time_budget_ms=50.0)
    tc_r0 = TunnelCache(StaticMapGeometry(list(sim_r0.planets.values())))
    ctx_r0 = HiveContext(
        sim=sim_r0, player=1, opp=2, tunnels=tc_r0.get([1, 2]),
        timelines=build_planet_timelines(sim_r0, 1), reservations=ShipReservations(),
        live_ships={1: sim_r0.planets[1].ships}, my_tunnels=tc_r0.get([1]), en_tunnels=tc_r0.get([2]),
        tunnel_cache=tc_r0, my_total_ships=sim_r0.total_ships(1), en_total_ships=sim_r0.total_ships(2),
        my_total_prod=100.0, en_total_prod=100.0,
    )
    tctx_r0, root_r0 = mm_r0._build_state(ctx_r0)
    p3_i0 = tctx_r0.id_to_idx[3]
    assert root_r0.owner[p3_i0] == 0
    # Unified fleet-source check: the 30-ship in-flight fleet already targeting P3 is counted as a
    # direct fleet source, so P1 only needs < 20 additional ships to finish capturing P3 (no double-count!).
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand
    nxt_r0, legs_r0 = _apply_expand(tctx_r0, root_r0, 1, 1, p3_i0)
    planet_ships_r0 = sum(sh for si, sh, _h in legs_r0 if si >= 0)
    fleet_ships_r0 = sum(sh for si, sh, _h in legs_r0 if si < 0)
    assert fleet_ships_r0 >= 25.0 and planet_ships_r0 < 20.0, (
        f"Expected unified fleet source (~30s) + <20s planet send for P3 under Redirect OFF, got legs={legs_r0}"
    )

    # 3. Bug #9b: conditional_mirror_pids with only 5 incoming ships toward 44-ship neutral must NOT mark owned!
    sim_9b = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [Fleet(id=991, owner=1, ships=5.0, x=130.0, y=170.0, source=1, target=3, radius=4.0, num_units=3)],
        width=580.0,
        height=360.0,
        allow_redirect=True,
        max_ticks=240,
        use_cpp=True,
    )
    mm_9b = MinimaxExpandMind()
    mm_9b._conditional_mirror_pids.add(3)
    tc_9b = TunnelCache(StaticMapGeometry(list(sim_9b.planets.values())))
    ctx_9b = HiveContext(
        sim=sim_9b, player=1, opp=2, tunnels=tc_9b.get([1, 2]),
        timelines=build_planet_timelines(sim_9b, 1), reservations=ShipReservations(),
        live_ships={1: sim_9b.planets[1].ships}, my_tunnels=tc_9b.get([1]), en_tunnels=tc_9b.get([2]),
        tunnel_cache=tc_9b, my_total_ships=sim_9b.total_ships(1), en_total_ships=sim_9b.total_ships(2),
        my_total_prod=100.0, en_total_prod=100.0,
    )
    tctx_9b, root_9b = mm_9b._build_state(ctx_9b)
    p3_9b = tctx_9b.id_to_idx[3]
    assert root_9b.owner[p3_9b] == 0 and root_9b.ships[p3_9b] == 44.0, (
        f"5-ship fleet in conditional_mirror_pids must NOT falsely capture 44-ship P3: owner={root_9b.owner[p3_9b]}, ships={root_9b.ships[p3_9b]}"
    )


def test_minimax_bug10_feint_world2_advances_enemy_and_quantizes() -> None:
    """Bug #10: Turnaround safety check must advance enemy neutral fleets toward mid-map targets,
    quantize launch cost to 5% increments, and measure outward detour from the source planet surface."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.feint import _active_enemy_neutral_commitments, _check_abortable_world2_safety
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    planets = [
        Planet(5, 1, 56.0, 195.0, 200.0, 100.0, 24.0),   # Blue rear home
        Planet(1, 1, 18.0, 300.0, 200.0, 140.0, 22.0),   # Blue front planet
        Planet(3, 0, 38.0, 15.0, 200.0, 260.0, 24.0),    # Juicy rear neutral behind P5
        Planet(4, 0, 62.0, 345.0, 125.0, 60.0, 20.0),    # Mid-map neutral right next to Blue front P1
        Planet(2, 2, 102.0, 585.0, 200.0, 240.0, 26.0),  # Red home
    ]
    sim = GalconSim(planets, [], width=618.0, height=412.0, allow_redirect=True, max_ticks=64, use_cpp=True)
    sim.step({1: [], 2: [SendOrder(src_id=2, dst_id=4, percent=75)]})
    for _ in range(7):
        sim.step({1: [], 2: []})
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    tc = TunnelCache(StaticMapGeometry(list(sim.planets.values())))
    ctx = HiveContext(
        sim=sim, player=1, opp=2, tunnels=tc.get([5, 1, 2]),
        timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
        live_ships={5: sim.planets[5].ships, 1: sim.planets[1].ships},
        my_tunnels=tc.get([5, 1]), en_tunnels=tc.get([2]), tunnel_cache=tc,
        my_total_ships=sim.total_ships(1), en_total_ships=sim.total_ships(2),
        my_total_prod=240.0, en_total_prod=240.0,
    )
    en_c = _active_enemy_neutral_commitments(ctx)
    assert en_c and en_c[0][0] == 4 and en_c[0][1] > 1.0
    tctx, root = mm._build_state(ctx)
    p3_i = tctx.id_to_idx[3]
    # Comparing turnaround safety at t_e_front=0.0s (enemy frozen) vs t_e_front=en_c[0][1] (enemy advanced
    # toward mid-map P4 right next to P1): advancing the enemy fleet MUST significantly worsen w2_wmin!
    _s0, w0 = _check_abortable_world2_safety(tctx, root, 1, p3_i, 0.0, margin=7.5)
    s_adv, w_adv = _check_abortable_world2_safety(tctx, root, 1, p3_i, en_c[0][1], margin=7.5)
    assert w_adv < w0 - 5.0, f"Advancing mid-map enemy feint fleet must reduce turnaround safety: w0={w0:.2f}, w_adv={w_adv:.2f}"
    assert not s_adv, f"Turnaround check must reject suicidal P5->P3 pre-launch against mid-map feint: safe={s_adv}, wmin={w_adv:.2f}"


def test_minimax_bug11_multi_target_abort_sorts_soonest_first() -> None:
    """Bug #11: When multiple conditional-mirror fleets are flying simultaneously,
    try_abort_conditional_mirror must sort ascending by front-impact ETA so:
    1) the fleet closest to crashing into its neutral is aborted first, and
    2) the enemy-commit timing guard compares against the soonest-crashing fleet."""
    from galcon_bot_arena.bots.hivemind import HiveMindBot, HiveMindParams, PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind

    planets = [
        Planet(1, 1, 45.0, 200.0, 200.0, 100.0, 24.0),  # Blue home
        Planet(3, 0, 22.0,  90.0, 125.0,  80.0, 20.0),  # Neutral A (fleet 721 is ~0.25s from impact!)
        Planet(4, 0, 22.0,  35.0, 275.0,  80.0, 20.0),  # Neutral B (fleet 722 is ~1.5s from impact!)
        Planet(5, 0, 50.0, 380.0, 130.0,  60.0, 20.0),  # Enemy neutral (Red fleet ~0.9s away: AFTER 721, BEFORE 722!)
        Planet(2, 2, 105.0, 520.0, 200.0, 100.0, 24.0), # Red home
    ]
    fl_urgent = Fleet(id=721, owner=1, ships=26.0, x=115.0, y=145.0, source=1, target=3, radius=4.0, num_units=8)
    fl_later  = Fleet(id=722, owner=1, ships=26.0, x=145.0, y=230.0, source=1, target=4, radius=4.0, num_units=8)
    # Red fleet heading to P5 hits at ~0.9s (strictly AFTER fl_urgent's ~0.25s, strictly BEFORE fl_later's ~1.5s!).
    # Old -item[0] sort compared against fl_later (1.5s) -> falsely thought we were covered & let fl_urgent crash!
    fl_en     = Fleet(id=723, owner=2, ships=55.0, x=455.0, y=165.0, source=2, target=5, radius=6.0, num_units=14)
    sim = GalconSim(planets, [fl_urgent, fl_later, fl_en], width=580.0, height=360.0, allow_redirect=True, use_cpp=True)
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    mm._conditional_mirror_pids.update({3, 4})
    bot = HiveMindBot(minds=[mm, PassMind()], params=HiveMindParams())
    orders = bot.act(sim, 1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 721 and o.dst_id == 1 for o in orders), (
        f"Bug #11: expected urgent fleet 721 (closest to impact) to abort first, got {orders}"
    )


def test_minimax_bug13_no_double_reserve_deduction_in_full_attack() -> None:
    """Bug #13:
    - Under Redirects ON: Full-Attack must NOT subtract reserved_by_idx from helper planets
      (since enemy fleets can redirect straight to target_idx in full).
    - Under Redirects OFF: Helper planets with locked-on incoming enemy fleets keep their
      reserved garrison at home AND absorb those enemy fleets (in arrival order) so only
      surviving enemy ships tunnel onward to target_idx (zero double penalty, zero fake early spike).
    - Planets with no incoming enemy fleets (e.g., SnipeMind reserves) are not penalized in Full-Attack,
      while _apply_expand still protects reserved ships during expansion.
    """
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import _simulate_full_attack_state
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand
    from galcon_bot_arena.bots.hivemind.minds import DefendMind, PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    def _mk_ctx(planets_list, fleets_list, *, allow_redir: bool, res_map: dict):
        sim = GalconSim(planets_list, fleets_list, width=560.0, height=360.0, allow_redirect=allow_redir, use_cpp=True)
        tc = TunnelCache(StaticMapGeometry(planets_list))
        my_live = {p.id: float(p.ships) for p in planets_list if p.owner == 1}
        my_tot = sum(my_live.values()) + sum(f.ships for f in fleets_list if f.owner == 1)
        en_tot = sum(p.ships for p in planets_list if p.owner == 2) + sum(f.ships for f in fleets_list if f.owner == 2)
        my_pids = [p.id for p in planets_list if p.owner == 1]
        en_pids = [p.id for p in planets_list if p.owner == 2]
        return HiveContext(
            sim=sim, player=1, opp=2, tunnels=tc.get(my_pids + en_pids),
            timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(res_map),
            live_ships=my_live, my_tunnels=tc.get(my_pids), en_tunnels=tc.get(en_pids), tunnel_cache=tc,
            my_total_ships=my_tot, en_total_ships=en_tot, my_total_prod=100.0, en_total_prod=100.0,
        )

    mm = MinimaxExpandMind()

    # 1. Redirects ON: reservations must NOT be subtracted in Full-Attack
    planets_base = [
        Planet(1, 1, 60.0, 100.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 15.0, 220.0, 200.0, 100.0, 22.0),
        Planet(2, 2, 40.0, 480.0, 200.0, 100.0, 24.0),
    ]
    fl_28 = Fleet(id=801, owner=2, ships=28.0, x=300.0, y=200.0, source=2, target=1, radius=5.0, num_units=10)
    tctx0, root0 = mm._build_state(_mk_ctx(planets_base, [fl_28], allow_redir=True, res_map={}))
    tctx1, root1 = mm._build_state(_mk_ctx(planets_base, [fl_28], allow_redir=True, res_map={1: 30.0}))
    p3_i = tctx0.id_to_idx[3]
    st0, _ = _apply_expand(tctx0, root0, 1, 1, p3_i)
    st1, _ = _apply_expand(tctx1, root1, 1, 1, p3_i)
    r0 = _simulate_full_attack_state(tctx0, st0, defender=1, target_idx=p3_i, root_player=1)
    r1 = _simulate_full_attack_state(tctx1, st1, defender=1, target_idx=p3_i, root_player=1)
    assert abs(r0[1] - r1[1]) < 1e-6, f"Bug #13 (redir=ON): Full-Attack altered by reserve: {r0[1]:.2f} vs {r1[1]:.2f}"

    # 2. Redirects OFF, enemy fleet (28) <= reserved (30) on P1:
    #    P1 keeps 30 at home and destroys all 28 enemy ships -> identical to P1 having 30 ships & 0 enemy fleet!
    planets_owned = [
        Planet(1, 1, 60.0, 100.0, 200.0, 100.0, 24.0),  # Helper with 30 reserved
        Planet(3, 1, 20.0, 220.0, 200.0, 100.0, 22.0),  # Target owned planet
        Planet(2, 2, 40.0, 480.0, 200.0, 100.0, 24.0),
    ]
    planets_eq_30 = [
        Planet(1, 1, 30.0, 100.0, 200.0, 100.0, 24.0),
        Planet(3, 1, 20.0, 220.0, 200.0, 100.0, 22.0),
        Planet(2, 2, 40.0, 480.0, 200.0, 100.0, 24.0),
    ]
    tc_abs, rt_abs = mm._build_state(_mk_ctx(planets_owned, [fl_28], allow_redir=False, res_map={1: 30.0}))
    tc_ref, rt_ref = mm._build_state(_mk_ctx(planets_eq_30, [], allow_redir=False, res_map={}))
    ra = _simulate_full_attack_state(tc_abs, rt_abs, defender=1, target_idx=tc_abs.id_to_idx[3], root_player=1)
    rr = _simulate_full_attack_state(tc_ref, rt_ref, defender=1, target_idx=tc_ref.id_to_idx[3], root_player=1)
    assert abs(ra[1] - rr[1]) < 1e-6 and abs(ra[2] - rr[2]) < 1e-6, (
        f"Bug #13 (redir=OFF, fl<=res): expected exact absorption match, got {ra[1:3]} vs {rr[1:3]}"
    )

    # 3. Redirects OFF, enemy fleet (50) > reserved (30) on P1:
    #    30 enemy ships absorbed on P1, surviving 20 tunnel onward -> matches (P1=30, fl_en=20)!
    fl_50 = Fleet(id=802, owner=2, ships=50.0, x=300.0, y=200.0, source=2, target=1, radius=5.0, num_units=10)
    fl_20 = Fleet(id=803, owner=2, ships=20.0, x=300.0, y=200.0, source=2, target=1, radius=5.0, num_units=10)
    tc_ov, rt_ov = mm._build_state(_mk_ctx(planets_owned, [fl_50], allow_redir=False, res_map={1: 30.0}))
    tc_ov_ref, rt_ov_ref = mm._build_state(_mk_ctx(planets_eq_30, [fl_20], allow_redir=False, res_map={}))
    ro = _simulate_full_attack_state(tc_ov, rt_ov, defender=1, target_idx=tc_ov.id_to_idx[3], root_player=1)
    ror = _simulate_full_attack_state(tc_ov_ref, rt_ov_ref, defender=1, target_idx=tc_ov_ref.id_to_idx[3], root_player=1)
    assert abs(ro[1] - ror[1]) < 1e-4 and abs(ro[2] - ror[2]) < 1e-4, (
        f"Bug #13 (redir=OFF, fl>res): expected surviving 20 ships to tunnel, got {ro[1:3]} vs {ror[1:3]}"
    )

    # 4. Redirects OFF, reserve on P1 with NO incoming enemy fleet (e.g., SnipeMind) does NOT penalize Full-Attack,
    #    while _apply_expand STILL protects reserved ships during expansion.
    tc_nr0, rt_nr0 = mm._build_state(_mk_ctx(planets_owned, [], allow_redir=False, res_map={}))
    tc_nr1, rt_nr1 = mm._build_state(_mk_ctx(planets_owned, [], allow_redir=False, res_map={1: 30.0}))
    rn0 = _simulate_full_attack_state(tc_nr0, rt_nr0, defender=1, target_idx=tc_nr0.id_to_idx[3], root_player=1)
    rn1 = _simulate_full_attack_state(tc_nr1, rt_nr1, defender=1, target_idx=tc_nr1.id_to_idx[3], root_player=1)
    assert abs(rn0[1] - rn1[1]) < 1e-6, (
        f"Bug #13 (redir=OFF, no inc enemy): unrelated reserve penalized Full-Attack: {rn0[1]:.2f} vs {rn1[1]:.2f}"
    )
    tc_tight, rt_tight = mm._build_state(_mk_ctx(planets_base, [fl_28], allow_redir=False, res_map={1: 50.0}))
    assert _apply_expand(tc_tight, rt_tight, 1, 1, tc_tight.id_to_idx[3]) is None, (
        "Bug #13: _apply_expand must still protect reserved ships on P1"
    )


def test_minimax_bug14_outpost_does_not_mask_rush_tunnel() -> None:
    """Bug #14: A tiny 1-ship outpost near the target must NOT mask a neutral rush-tunnel
    that shortens the main base's path around obstacles — in BOTH Condition 1 safety
    and Phase 0 Condition 3 rush-punish."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import (
        _check_condition1_safety,
        _check_condition3_rush_punish,
        _simulate_full_attack_state,
    )
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand
    from galcon_bot_arena.bots.hivemind.minds import DefendMind, PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. Condition 1 safety: tiny 1-ship Red outpost P6 sits close to Blue P1, while Red's
    #    104-ship main base P2 is blocked by P5/P7 and can rush-tunnel through cheap P4.
    planets = [
        Planet(1, 1, 100.0, 130.0, 210.0, 125.0, 24.0),  # Blue home
        Planet(3, 0, 30.0, 55.0, 82.0, 115.0, 24.0),     # Tempting rear-north neutral (worsens P1 via P4 rush!)
        Planet(2, 2, 104.0, 485.0, 210.0, 85.0, 24.0),   # Red main base (blocked by P5 & P7)
        Planet(5, 0, 240.0, 275.0, 210.0, 25.0, 44.0),   # Blocker 1
        Planet(7, 0, 240.0, 365.0, 210.0, 25.0, 44.0),   # Blocker 2
        Planet(4, 0, 4.0, 365.0, 132.0, 95.0, 24.0),     # Cheap rush-tunnel hub (Red's side)
        Planet(6, 2, 1.0, 225.0, 305.0, 15.0, 15.0),     # Tiny 1-ship Red outpost near P1
    ]
    sim = GalconSim(planets, [], width=600.0, height=380.0, allow_redirect=True, use_cpp=True)
    tc = TunnelCache(StaticMapGeometry(planets))
    ctx = HiveContext(
        sim=sim, player=1, opp=2, tunnels=tc.get([1, 2, 6]),
        timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
        live_ships={1: 100.0}, my_tunnels=tc.get([1]), en_tunnels=tc.get([2, 6]), tunnel_cache=tc,
        my_total_ships=100.0, en_total_ships=105.0, my_total_prod=125.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    tctx, root = mm._build_state(ctx)
    i1, i3 = tctx.id_to_idx[1], tctx.id_to_idx[3]
    st_p3, _ = _apply_expand(tctx, root, 1, 1, i3)
    base_fa = _simulate_full_attack_state(tctx, st_p3, defender=1, target_idx=i1, root_player=1)
    assert base_fa[0] and base_fa[1] > 5.0, f"Precondition: base FA should pass, got {base_fa}"

    safe, worst, _widx = _check_condition1_safety(tctx, st_p3, 1, 2.0, gained_idx=i3, root_player=1)
    assert tctx.enemy_tunnel_exact_calls >= 1, (
        "Bug #14: 1-ship enemy outpost P6 masked rush-tunnel P4 (enemy_tunnel_exact_calls == 0)"
    )
    assert not safe and worst < 0.0, f"Bug #14: expected P3 expansion to be unsafe via P4 tunnel, got safe={safe}, worst={worst}"

    # Live bot must refuse P3 on tick 0
    bot = HiveMindBot(minds=[DefendMind(), MinimaxExpandMind(time_budget_ms=50.0), PassMind()], params=HiveMindParams())
    orders = bot.act(sim, 1)
    assert not any(isinstance(o, SendOrder) and o.dst_id == 3 for o in orders), (
        f"Bug #14: Blue over-expanded to P3 despite lethal Red P2->P4->P1 rush-tunnel: {orders}"
    )

    # 2. Symmetric Phase 0 Condition 3 rush-punish: our own 1-ship outpost near Red's home
    #    must NOT mask our main base's winning rush-punish tunnel via P4!
    planets_rush = [
        Planet(1, 1, 104.0, 115.0, 210.0, 85.0, 24.0),   # Blue main base (blocked by P5 & P7)
        Planet(2, 2, 62.0, 470.0, 210.0, 125.0, 24.0),   # Red home (vulnerable ONLY via P4 tunnel!)
        Planet(5, 0, 240.0, 235.0, 210.0, 25.0, 44.0),   # Blocker 1
        Planet(7, 0, 240.0, 325.0, 210.0, 25.0, 44.0),   # Blocker 2
        Planet(4, 0, 4.0, 235.0, 132.0, 95.0, 24.0),     # Cheap rush-tunnel hub (Blue's side)
        Planet(6, 1, 1.0, 375.0, 305.0, 15.0, 15.0),     # Tiny 1-ship Blue outpost near Red P2
    ]
    sim_r = GalconSim(planets_rush, [], width=600.0, height=380.0, allow_redirect=True, use_cpp=True)
    tc_r = TunnelCache(StaticMapGeometry(planets_rush))
    ctx_r = HiveContext(
        sim=sim_r, player=1, opp=2, tunnels=tc_r.get([1, 2, 6]),
        timelines=build_planet_timelines(sim_r, 1), reservations=ShipReservations(),
        live_ships={1: 104.0, 6: 1.0}, my_tunnels=tc_r.get([1, 6]), en_tunnels=tc_r.get([2]), tunnel_cache=tc_r,
        my_total_ships=105.0, en_total_ships=62.0, my_total_prod=100.0, en_total_prod=125.0,
    )
    tctx_r, root_r = mm._build_state(ctx_r)
    res_rush = _check_condition3_rush_punish(tctx_r, root_r, player=1, rush_win_margin=10.0)
    assert res_rush is not None and res_rush[2] == tctx_r.id_to_idx[4], (
        f"Bug #14 (Cond 3): 1-ship outpost P6 masked our winning rush-punish tunnel via P4, got {res_rush}"
    )


def test_minimax_bug15_bucket2_checks_enemy_front_shortening() -> None:
    """Bug #15: Bucket 2 enemy pruning must re-check baseline-safe enemy expansions E
    whenever our candidate move X advances our front closer to (or shortens a tunnel to)
    ANY enemy owned planet — not only E itself. Otherwise forward moves that deny E by
    threatening the enemy's homeworld are undervalued."""
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import _check_condition1_safety
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand, compute_horizon_T
    from galcon_bot_arena.bots.hivemind.minds import DefendMind, PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    planets = [
        Planet(1, 1, 115.0, 115.0, 235.0, 100.0, 24.0),  # Blue home
        Planet(2, 2, 100.0, 465.0, 255.0, 100.0, 24.0),  # Red home (lower-right)
        Planet(3, 0, 42.0, 35.0, 90.0, 248.0, 25.0),     # High-value rear neutral (lets Red take P5)
        Planet(4, 0, 10.0, 245.0, 338.0, 195.0, 24.0),   # Forward south neutral -> closer to P2, DENIES Red P5!
        Planet(5, 0, 36.8, 495.0, 165.0, 235.0, 26.0),   # Giant 235-prod neutral behind Red P2
    ]
    sim = GalconSim(planets, [], width=600.0, height=380.0, allow_redirect=True, use_cpp=True)
    tc = TunnelCache(StaticMapGeometry(planets))
    ctx = HiveContext(
        sim=sim, player=1, opp=2, tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
        live_ships={1: 115.0}, my_tunnels=tc.get([1]), en_tunnels=tc.get([2]), tunnel_cache=tc,
        my_total_ships=115.0, en_total_ships=100.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    tctx, root = mm._build_state(ctx)
    margin = mm.margin_r1
    i1, i2, i4, i5 = [tctx.id_to_idx[x] for x in (1, 2, 4, 5)]

    # Preconditions: Red P5 is base-safe, P4 denies Red P5, and cap_dist[P4]+d(P4->P5) >= d(P1->P5)
    st_en5, _ = _apply_expand(tctx, root, 2, 1, i5)
    s_base, _, _ = _check_condition1_safety(tctx, st_en5, 2, margin, gained_idx=i5, root_player=1)
    st_p4, _ = _apply_expand(tctx, root, 1, 1, i4)
    st_p4_en5, _ = _apply_expand(tctx, st_p4, 2, 1, i5)
    s_after_p4, _, _ = _check_condition1_safety(tctx, st_p4_en5, 2, margin, gained_idx=i5, root_player=1)
    assert s_base and not s_after_p4, f"Precondition: expected P4 to deny P5, got base={s_base}, after_p4={s_after_p4}"
    assert st_p4.cap_dist[i4] + st_p4.t1.tunnel_dist[i4][i5] >= root.t1.tunnel_dist[i1][i5], (
        "Precondition: P4 should not shorten cap_dist+dist directly to P5"
    )
    assert st_p4.t1.tunnel_dist[i4][i2] < root.t1.tunnel_dist[i1][i2] - 1.0, (
        "Precondition: P4 should advance front closer to Red home P2"
    )

    h_T = compute_horizon_T(sim, 1, 2)
    best_idx, _val, _pass_val, _wmin = mm._step2_pick_next(tctx, root, 1, h_T, margin)
    assert best_idx == i4, f"Bug #15: expected Step 2 to pick forward denial move P4, got P{tctx.planet_ids[best_idx] if best_idx is not None else None}"

    bot = HiveMindBot(minds=[DefendMind(), MinimaxExpandMind(time_budget_ms=50.0), PassMind()], params=HiveMindParams())
    orders = bot.act(sim, 1)
    assert any(isinstance(o, SendOrder) and o.dst_id == 4 for o in orders), (
        f"Bug #15: expected Blue to open on P4 (denying Red P5) instead of rear P3, got {orders}"
    )


def test_minimax_bugs18_to_21_budget_tunnels_cache_cleanups() -> None:
    """Bugs #18–#21:
    - #18: try_conditional_mirror_prelaunch skips cleanly when < 1.0ms tick budget remains.
    - #19: MapTunnels.front_planets() handles non-tunnelable friendly_planned via _neutral_best_hop.
    - #20: _PreFleet.redir_cache uniformly stores 3-tuples (d_mid, hf_d, ht_d) across all callers.
    - #21: Abort-redirect target selection caches fleet_calibrated_eta_and_spread per owned planet.
    """
    import time
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import _simulate_full_attack_state
    from galcon_bot_arena.bots.hivemind.expand.feint import try_conditional_mirror_prelaunch
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # #18: Expired budget (< 1.0ms remaining) must skip get_commit_world and plan_fn entirely!
    called = []
    out_entries, out_state, out_pv, used_cm = try_conditional_mirror_prelaunch(
        ctx=None,  # type: ignore[arg-type]
        tctx=None,  # type: ignore[arg-type]
        root=None,  # type: ignore[arg-type]
        plan_entries=[],
        final_state=None,  # type: ignore[arg-type]
        strict_nash_pv=[],
        horizon_T=10.0,
        margin=2.0,
        eff_w_ship=0.5,
        t_start=time.perf_counter() - 0.050,  # 50ms already elapsed
        time_budget_ms=50.0,                  # 0ms remaining (< 1.0ms)
        en_commitments=[(3, 1.0, 20.0, 15.0)],
        get_commit_world=lambda _s: (called.append("commit"), None, None),  # type: ignore[return-value]
        plan_fn=lambda *a, **kw: (called.append("plan"), None),  # type: ignore[return-value]
        get_last_nash_pv=lambda: [],
        redir_fork_scale=1.0,
        tunnel_bound_cushion=4.0,
    )
    assert not used_cm and not called, f"Bug #18: should skip conditional mirror when <1ms remains, called={called}"

    # #19: Tucked-behind friendly_planned P3 (not inserted into tunnels) must NOT be falsely marked as front!
    planets_19 = [
        Planet(3, 0, 10.0, 60.0, 200.0, 80.0, 20.0),    # Rear planned neutral directly behind P1
        Planet(1, 1, 60.0, 200.0, 200.0, 100.0, 24.0),  # Blue front home between P3 and P2
        Planet(2, 2, 60.0, 420.0, 200.0, 100.0, 24.0),  # Red home
    ]
    sim_19 = GalconSim(planets_19, [], width=520.0, height=360.0, allow_redirect=True, use_cpp=True)
    tc_19 = TunnelCache(StaticMapGeometry(planets_19))
    t_only_owned = tc_19.get([1, 2])  # P3 is NOT in tunnelable set!
    fronts_19 = {p.id for p in t_only_owned.front_planets(sim_19, player=1, friendly_planned={3})}
    assert fronts_19 == {1}, f"Bug #19: rear planned P3 behind P1 must not be marked front, got {fronts_19}"

    # #20: All _PreFleet.redir_cache entries must be uniform 4-tuples (d_mid, hf_d, ht_d, obs_d)
    fl_20 = Fleet(id=901, owner=2, ships=20.0, x=320.0, y=200.0, source=2, target=1, radius=5.0, num_units=8)
    sim_20 = GalconSim(planets_19, [fl_20], width=520.0, height=360.0, allow_redirect=True, use_cpp=True)
    ctx_20 = HiveContext(
        sim=sim_20, player=1, opp=2, tunnels=tc_19.get([1, 2]),
        timelines=build_planet_timelines(sim_20, 1), reservations=ShipReservations(),
        live_ships={1: 60.0}, my_tunnels=tc_19.get([1]), en_tunnels=tc_19.get([2]), tunnel_cache=tc_19,
        my_total_ships=60.0, en_total_ships=80.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind()
    tctx_20, root_20 = mm._build_state(ctx_20)
    _simulate_full_attack_state(tctx_20, root_20, defender=1, target_idx=tctx_20.id_to_idx[1], root_player=1)
    for pf in tctx_20.fleets:
        for k, tup in pf.redir_cache.items():
            assert len(tup) == 4, f"Bug #20: expected uniform 4-tuple in redir_cache[{k}], got len={len(tup)}: {tup}"


def test_minimax_no_dist_filter_no_root_gate_and_2x_recuperation() -> None:
    """Verify:
    1. Removing enemy-distance filter: P10 on seed=2002 is NOT dropped after expanding to far-right P6,
       and a 0-ship neutral next to a 1-ship enemy outpost is still considered.
    2. Removing root_safe hard gate: on seed=2002 Tick 0 (where standing still barely misses margin_r1),
       MinimaxExpandMind still expands to safe cheap neutrals immediately on Tick 0, 1, 2 (P6, P4, P10).
    3. 2x-cost recuperation rule: a cheap neutral that flips to the enemy at the end of Full-Attack
       still passes Condition 1 if summed defender production on that neutral >= 2*cost + 1.0 AND
       all remaining core planets hold (even with enemy tunneling through it), while expensive neutrals
       that fail to recuperate 2*cost are rejected.
    """
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import _check_condition1_safety, _simulate_full_attack_state
    from galcon_bot_arena.bots.hivemind.expand.search import _candidate_neutrals
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand
    from galcon_bot_arena.bots.hivemind.minds import PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1 & 2: seed=2002 (16p, Redir ON) — expands on Tick 0, and grabs P6, P4, P10 in T0..T2!
    planets_2002 = generate_galcon_map(seed=2002, num_planets=16)
    sim = GalconSim(planets_2002, [], allow_redirect=True, max_ticks=40, use_cpp=True)
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    bot = HiveMindBot(minds=[mm, PassMind()], params=HiveMindParams())
    bot.reset()
    first3_targets = []
    for tk in range(3):
        ords = bot.act(sim, 1)
        assert ords, f"Expected immediate expansion on seed=2002 tick {tk} (root_safe gate removed), got []"
        first3_targets.extend(o.dst_id for o in ords if isinstance(o, SendOrder))
        sim.step({1: ords, 2: []})
    assert 10 in first3_targets, (
        f"Expected P10 to be captured within T0..T2 (not pruned by far-right P6), got {first3_targets}"
    )

    # 1b: 0-ship neutral right next to a 1-ship enemy outpost is still in _candidate_neutrals
    planets_outpost = [
        Planet(1, 1, 80.0, 100.0, 200.0, 100.0, 24.0),  # Blue home
        Planet(3, 0, 0.0, 260.0, 200.0, 90.0, 22.0),    # Free 0-ship neutral
        Planet(4, 2, 1.0, 295.0, 200.0, 15.0, 14.0),    # Tiny 1-ship enemy outpost right next to P3
        Planet(2, 2, 80.0, 480.0, 200.0, 100.0, 24.0),  # Enemy home far away
    ]
    sim_o = GalconSim(planets_outpost, [], width=560.0, height=360.0, allow_redirect=True, use_cpp=True)
    tc_o = TunnelCache(StaticMapGeometry(planets_outpost))
    ctx_o = HiveContext(
        sim=sim_o, player=1, opp=2, tunnels=tc_o.get([1, 2, 4]),
        timelines=build_planet_timelines(sim_o, 1), reservations=ShipReservations(),
        live_ships={1: 80.0}, my_tunnels=tc_o.get([1]), en_tunnels=tc_o.get([2, 4]), tunnel_cache=tc_o,
        my_total_ships=80.0, en_total_ships=81.0, my_total_prod=100.0, en_total_prod=115.0,
    )
    tctx_o, root_o = mm._build_state(ctx_o)
    cand_pids = [tctx_o.planet_ids[i] for i, _ in _candidate_neutrals(tctx_o, root_o, 1, 1, 12.0, top_k=None, w_ship=0.5)]
    assert 3 in cand_pids, f"Expected 0-ship neutral P3 next to 1-ship outpost to remain a candidate, got {cand_pids}"

    # 3: 2x-cost recuperation rule:
    #    Blue P1 (90s) is close to neutral P3 (1.5s away, 120 prod) while Red has a bigger far army
    #    P2 (130s, 7.5s away) that eventually retakes P3 at the end of Full-Attack (owns=False),
    #    yet Blue holds P3 for ~6s (~14 ships produced) while P1 itself holds easily!
    #    - When P3 costs 1 ship (2*1 + 1 = 3.0 <= ~14): MUST PASS Condition 1!
    #    - When P3 costs 15 ships (2*15 + 1 = 31.0 > ~14): MUST FAIL Condition 1!
    for cost_p3, expect_safe in ((1.0, True), (15.0, False)):
        planets_rec = [
            Planet(1, 1, 145.0, 40.0, 120.0, 180.0, 24.0),   # Blue home (holds easily even if Red tunnels via P3)
            Planet(3, 0, cost_p3, 200.0, 320.0, 120.0, 23.0),  # Contested wing neutral near Blue
            Planet(2, 2, 200.0, 640.0, 120.0, 120.0, 24.0),  # Larger Red army farther away (retakes P3 late)
        ]
        sim_r = GalconSim(planets_rec, [], width=700.0, height=420.0, allow_redirect=True, use_cpp=True)
        tc_r = TunnelCache(StaticMapGeometry(planets_rec))
        ctx_r = HiveContext(
            sim=sim_r, player=1, opp=2, tunnels=tc_r.get([1, 2]),
            timelines=build_planet_timelines(sim_r, 1), reservations=ShipReservations(),
            live_ships={1: 145.0}, my_tunnels=tc_r.get([1]), en_tunnels=tc_r.get([2]), tunnel_cache=tc_r,
            my_total_ships=145.0, en_total_ships=200.0, my_total_prod=180.0, en_total_prod=120.0,
        )
        tctx_r, root_r = mm._build_state(ctx_r)
        i3 = tctx_r.id_to_idx[3]
        st3, _ = _apply_expand(tctx_r, root_r, 1, 1, i3)
        dp_box = [0.0]
        owns3, end3, _, _, _ = _simulate_full_attack_state(
            tctx_r, st3, defender=1, target_idx=i3, root_player=1, out_def_prod=dp_box
        )
        assert not owns3, f"Precondition: Red should eventually retake P3 (cost={cost_p3}), got owns={owns3}, end={end3:.2f}"
        safe_r, _, _ = _check_condition1_safety(
            tctx_r, st3, 1, margin=4.5, gained_idx=i3, gained_cost=cost_p3, root_player=1
        )
        assert safe_r == expect_safe, (
            f"2x recuperation (cost={cost_p3}, def_prod={dp_box[0]:.2f}): expected safe={expect_safe}, got {safe_r}"
        )


def test_minimax_dual_world_safety_blocks_commit_unsafe_expand_and_rush() -> None:
    """Under Redirects ON with active enemy neutral captures, MinimaxExpandMind must verify BOTH:
    1. Feint world (enemy redirects their in-flight fleets back to attack/defend), AND
    2. Commit world (enemy lets their fleets capture those neutrals and uses the extra prod/tunnels).

    Regression on seed=2002 (16p, Redir ON):
    - Tick 0: Blue sends 5% to P6, Red sends 10% to P9.
    - Tick 1: P4 (cost=7, prod=87) looks safe in the feint world (where Red's P9 isn't absorbed)
      but loses P1 (-6.2) in the commit world (where Red finishes capturing P9). Must veto P4
      and pick P10 instead!
    - Tick 2: After Blue sends to P10 and Red sends to P5, Blue must NOT trigger a fake
      rush-punish into P2 (which only looked winning because Red's P9+P5 hadn't landed yet).
    """
    from galcon_bot_arena.bots.hivemind.minds import PassMind
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams

    planets = generate_galcon_map(seed=2002, num_planets=16)
    sim = GalconSim(planets, [], allow_redirect=True, max_ticks=40, use_cpp=True)
    mm = MinimaxExpandMind(time_budget_ms=50.0)
    bot = HiveMindBot(minds=[mm, PassMind()], params=HiveMindParams(), record_trace=True)
    bot.reset()

    # Tick 0: Blue -> P6, Red -> P9
    sim.step({1: [SendOrder(1, 6, 5)], 2: [SendOrder(2, 9, 10)]})

    # Tick 1: Must reject commit-unsafe P4 and pick P10!
    ords_t1 = bot.act(sim, 1)
    t1_dsts = [o.dst_id for o in ords_t1 if isinstance(o, SendOrder)]
    assert 4 not in t1_dsts, f"Commit-unsafe P4 should be vetoed while Red is capturing P9, got {ords_t1}"
    assert 10 in t1_dsts, f"Expected Blue to pick P10 on Tick 1 once P4 is vetoed, got {ords_t1}"

    # Tick 1 step: Red mirrors with P5
    sim.step({1: ords_t1, 2: [SendOrder(2, 5, 10)]})

    # Tick 2: Must NOT hallucinate a rush-punish into P2 while Red's P9+P5 are in flight!
    ords_t2 = bot.act(sim, 1)
    t2_dsts = [o.dst_id for o in ords_t2 if isinstance(o, SendOrder)]
    assert 2 not in t2_dsts, f"Must not rush-punish P2 when Red's in-flight P9+P5 defeat the rush, got {ords_t2}"


def test_minimax_5pct_ship_commitment_conserves_ships_and_models_delay() -> None:
    """_apply_expand commits realistic 5%-step ships from owned planets without burning them:
    - Sending from a 100-ship home P1 to a 0-ship neutral P6 commits 5 ships (5%),
      leaving 95 on P1 and placing all 5 ships on P6 at cap_dist (total ships conserved = 100).
    - Sending from a 100-ship home P1 to a 7-ship neutral P4 commits 10 ships (10%),
      leaving 90 on P1 and placing 3 ships (10 - 7) on P4 at cap_dist (total = 93).
    - The extra 4 ships on P6 are relayable to an adjacent neutral P8 on the next ply!
    """
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    planets = generate_galcon_map(seed=2002, num_planets=16)
    sim = GalconSim(planets, [], allow_redirect=True, max_ticks=40, use_cpp=True)
    tc = TunnelCache(StaticMapGeometry(planets))
    ctx = HiveContext(
        sim=sim, player=1, opp=2, tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
        live_ships={1: 100.0}, my_tunnels=tc.get([1]), en_tunnels=tc.get([2]), tunnel_cache=tc,
        my_total_ships=100.0, en_total_ships=100.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    mm = MinimaxExpandMind()
    tctx, root = mm._build_state(ctx)
    i1, i6, i4, i8 = tctx.id_to_idx[1], tctx.id_to_idx[6], tctx.id_to_idx[4], tctx.id_to_idx[8]

    # 1. P6 (0 ships): 5% = 5 ships committed -> P1=95, P6=5 (conserved = 100!)
    st6, legs6 = _apply_expand(tctx, root, 1, 1, i6)
    assert abs(st6.ships[i1] - 95.0) < 1e-6, f"Expected P1=95 after 5% send to P6, got {st6.ships[i1]}"
    assert abs(st6.ships[i6] - 5.0) < 1e-6, f"Expected P6=5 conserved after 5% send, got {st6.ships[i6]}"
    assert abs(legs6[0][1] - 5.0) < 1e-6

    # 2. P4 (7 ships): 10% = 10 ships committed -> P1=90, P4=3 (10-7, conserved = 93!)
    st4, legs4 = _apply_expand(tctx, root, 1, 1, i4)
    assert abs(st4.ships[i1] - 90.0) < 1e-6, f"Expected P1=90 after 10% send to P4, got {st4.ships[i1]}"
    assert abs(st4.ships[i4] - 3.0) < 1e-6, f"Expected P4=3 conserved (10-7), got {st4.ships[i4]}"
    assert abs(legs4[0][1] - 10.0) < 1e-6

    # 3. Relay surplus: P6's 4 surplus ships (5 - 1) relay directly toward adjacent P8 (4 ships)!
    st68, legs68 = _apply_expand(tctx, st6, 1, 1, i8)
    src_idxs = {src for src, _amt, _hop in legs68}
    assert i6 in src_idxs, f"Expected P6's 4 surplus ships to relay into P8, got legs={legs68}"
    assert abs(st68.ships[i6] - 1.0) < 1e-6, f"Expected P6 to keep 1 ship after relaying 4 to P8, got {st68.ships[i6]}"


def test_action_consolidation_policies_tunnel_and_feedfront() -> None:
    """Verify universal move consolidation (core.consolidate_actions + HiveMindBot):
    1. Merge policies (sum/max/cap/none): most-restrictive wins; Defend(cap) + FeedFront(sum)
       stacks priorities without increasing ships past Defend's cap; none disallows merging.
    2. Same-mind tunnel bundling: Expand(P6) + Expand(P8 via P6, combine_only=True) naturally
       consolidates into one P1->P6 send with summed ships, summed priority, and both plans,
       while uncombined combine_only actions are dropped.
    3. Cross-mind Expand + FeedFront on seed=2002 Tick 0: MinimaxExpandMind emits BOTH P6 and P10
       (no top_prod-15 cutoff), FeedFrontMind augments front-advancing P10 (not back-corner P6),
       and consolidated Expand+FeedFront wins Tick 0 as ONE single SendOrder(1 -> 10, 90%)!
    """
    from galcon_bot_arena.bots.hivemind.core import (
        Action,
        HiveContext,
        Plan,
        SendLeg,
        consolidate_actions,
        merge_two_actions,
    )
    from galcon_bot_arena.bots.hivemind.minds import (
        CenterControlMind,
        ClusterControlMind,
        FeedFrontMind,
        PassMind,
    )
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    planets = generate_galcon_map(seed=2002, num_planets=16)
    sim = GalconSim(planets, [], allow_redirect=True, max_ticks=40, use_cpp=True)
    tc = TunnelCache(StaticMapGeometry(planets))
    ctx = HiveContext(
        sim=sim, player=1, opp=2, tunnels=tc.get([1, 2]),
        timelines=build_planet_timelines(sim, 1), reservations=ShipReservations(),
        live_ships={1: 100.0}, my_tunnels=tc.get([1]), en_tunnels=tc.get([2]), tunnel_cache=tc,
        my_total_ships=100.0, en_total_ships=100.0, my_total_prod=100.0, en_total_prod=100.0,
    )

    # 1. Policy checks: cap vs sum, max vs sum, none vs sum
    a_def_cap = Action.make_send(
        priority=20.0, mind="Defend", description="def cap", target_id=10,
        legs=[SendLeg(src_id=1, desired_ships=30.0, use_tunnel=False)],
        tags=("defend",), ship_merge="cap", prio_merge="sum",
    )
    a_feed = Action.make_send(
        priority=12.0, mind="FeedFront", description="feed", target_id=10,
        legs=[SendLeg(src_id=1, desired_ships=60.0, use_tunnel=False)],
        tags=("feed",), ship_merge="sum", prio_merge="sum",
    )
    m_cap = merge_two_actions(a_def_cap, a_feed, ctx)
    assert m_cap is not None
    assert abs(m_cap.send_legs[0].desired_ships - 30.0) < 1e-6, "cap must not exceed Defend's 30s"
    assert abs(m_cap.initial_priority - 32.0) < 1e-6, "prio_merge=sum should stack 20+12=32"
    assert set(m_cap.contributing_minds()) == {"Defend", "FeedFront"}

    a_def_max = Action.make_send(
        priority=20.0, mind="Defend", description="def max", target_id=10,
        legs=[SendLeg(src_id=1, desired_ships=30.0, use_tunnel=False)],
        tags=("defend",), ship_merge="max", prio_merge="max",
    )
    m_max = merge_two_actions(a_def_max, a_feed, ctx)
    assert m_max is not None
    assert abs(m_max.send_legs[0].desired_ships - 60.0) < 1e-6, "max(30, 60) == 60"
    assert abs(m_max.initial_priority - 20.0) < 1e-6, "prio_merge=max -> max(20, 12) == 20"

    a_none = Action.make_send(
        priority=15.0, mind="Attack", description="atk none", target_id=10,
        legs=[SendLeg(src_id=1, desired_ships=25.0, use_tunnel=False)],
        ship_merge="none", prio_merge="sum",
    )
    assert merge_two_actions(a_none, a_feed, ctx) is None

    # 2. Same-mind tunnel bundling + dropping orphan combine_only
    a_p6 = Action.make_send(
        priority=18.0, mind="Expand", description="P6", target_id=6,
        legs=[SendLeg(src_id=1, desired_ships=1.0, use_tunnel=False)],
        plans=[Plan(mind="Expand", kind="expand_capture", target_id=6)],
        tags=("expand",), ship_merge="sum", prio_merge="sum",
    )
    a_p8_via_p6 = Action.make_send(
        priority=7.0, mind="Expand", description="P8 via P6", target_id=6,
        legs=[SendLeg(src_id=1, desired_ships=4.0, use_tunnel=False)],
        plans=[Plan(mind="Expand", kind="expand_relay", target_id=8, data={"hop_id": 6})],
        tags=("expand",), ship_merge="sum", prio_merge="sum", combine_only=True,
    )
    a_orphan = Action.make_send(
        priority=99.0, mind="Expand", description="orphan relay", target_id=4,
        legs=[SendLeg(src_id=1, desired_ships=5.0, use_tunnel=False)],
        plans=[Plan(mind="Expand", kind="expand_relay", target_id=12, data={"hop_id": 4})],
        tags=("expand",), ship_merge="sum", prio_merge="sum", combine_only=True,
    )
    cons = consolidate_actions([a_p6, a_p8_via_p6, a_orphan], ctx)
    assert all(not a.combine_only for a in cons), "Orphan combine_only actions must be filtered out"
    assert all(a.target_id != 4 for a in cons), "Orphan relay on P4 must not survive"
    bundled = [a for a in cons if a.has_tag("consolidated") and a.target_id == 6]
    assert len(bundled) == 1
    assert abs(bundled[0].send_legs[0].desired_ships - 5.0) < 1e-6
    assert abs(bundled[0].initial_priority - 25.0) < 1e-6
    assert {(pl.kind, pl.target_id) for pl in bundled[0].plans} == {
        ("expand_capture", 6),
        ("expand_relay", 8),
    }

    # 3. Full HiveMindBot Tick 0 on seed=2002 with Expand + FeedFront + CenterControl + ClusterControl
    bot = HiveMindBot(
        minds=[MinimaxExpandMind(time_budget_ms=50.0), FeedFrontMind(), CenterControlMind(), ClusterControlMind(), PassMind()],
        params=HiveMindParams(),
        record_trace=True,
    )
    bot.reset()
    ords = bot.act(sim, 1)
    assert len(ords) == 1 and isinstance(ords[0], SendOrder), f"Expected 1 unified send on Tick 0, got {ords}"
    assert ords[0].src_id == 1 and ords[0].dst_id == 10 and ords[0].percent >= 80, (
        f"Expected consolidated Expand+FeedFront forward stack to P10, got {ords}"
    )
    tr = bot.last_decision_trace
    assert tr is not None
    cand_tids = {c.target_id for c in tr.candidates if c.action_type == "send"}
    assert {6, 10}.issubset(cand_tids), f"Both P6 and P10 must be emitted for voting (no top_prod-15 cutoff), got {cand_tids}"
    assert set(tr.chosen[0].contributing_minds()) == {"Expand", "FeedFront"}
    # Contributing minds must NOT double-grade their own consolidated action!
    grader_minds = {op.mind for op in tr.chosen[0].opinions}
    assert "Expand" not in grader_minds and "FeedFront" not in grader_minds


def test_minimax_2x_dcom_horizon_and_non_worsening_root_unsafe() -> None:
    """Verify:
    1. 2*d_CoM horizon keeps free backline neutrals (like P6 at 3.48s when d_CoM shrinks to 3.29s
       on seed=2002) strongly positive instead of clipping them to 0 and triggering wasteful fleet redirects.
    2. Relative non-worsening Full-Attack safety: when root is ALREADY losing a Full-Attack on P1,
       a free/cheap high-prod neutral that does NOT worsen P1 (and holds/recuperates itself) is
       ALLOWED, whereas an expensive neutral that makes P1's Full-Attack meaningfully worse is REJECTED.
    """
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.expand.combat import _check_condition1_safety
    from galcon_bot_arena.bots.hivemind.expand.state import _apply_expand
    from galcon_bot_arena.bots.hivemind.minds import (
        CenterControlMind,
        ClusterControlMind,
        FeedFrontMind,
        PassMind,
    )
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. seed=2002 (Expand+FeedFront+Center+Cluster vs Pass): P6 is captured cheaply via SendOrder,
    #    NOT by redirecting a 10-ship fleet across the map!
    sim = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=20, use_cpp=True)
    bot = HiveMindBot(
        minds=[MinimaxExpandMind(time_budget_ms=50.0), FeedFrontMind(), CenterControlMind(), ClusterControlMind(), PassMind()],
        params=HiveMindParams(),
    )
    bot.reset()
    saw_send_p6 = False
    saw_big_redir_p6 = False
    for _ in range(8):
        ords = bot.act(sim, 1)
        for o in ords:
            if isinstance(o, SendOrder) and o.dst_id == 6:
                saw_send_p6 = True
            if isinstance(o, RedirOrder) and o.dst_id == 6:
                fl = sim.fleets.get(o.fleet_id)
                if fl is not None and fl.ships >= 8.0:
                    saw_big_redir_p6 = True
        sim.step({1: ords, 2: []})
    assert saw_send_p6 and not saw_big_redir_p6, (
        f"Expected cheap SendOrder to P6 (no 10-ship cross-map redirect), got send={saw_send_p6}, big_redir={saw_big_redir_p6}"
    )

    # 2. Root already losing Full-Attack on P1: free rear P3 (0s, +120p) improves P1 -> ALLOWED,
    #    expensive rear P4 (45s, +60p) worsens P1 -> REJECTED!
    planets_nw = [
        Planet(1, 1, 70.0, 140.0, 200.0, 100.0, 24.0),   # Blue home (already losing FA vs Red 120s)
        Planet(3, 0, 0.0, 50.0, 140.0, 120.0, 24.0),     # Free rear high-prod neutral (improves P1!)
        Planet(4, 0, 45.0, 50.0, 260.0, 60.0, 22.0),     # Expensive rear neutral (worsens P1!)
        Planet(2, 2, 120.0, 440.0, 200.0, 100.0, 24.0),  # Stronger Red base
    ]
    sim_nw = GalconSim(planets_nw, [], width=520.0, height=360.0, allow_redirect=True, use_cpp=True)
    tc_nw = TunnelCache(StaticMapGeometry(planets_nw))
    ctx_nw = HiveContext(
        sim=sim_nw, player=1, opp=2, tunnels=tc_nw.get([1, 2]),
        timelines=build_planet_timelines(sim_nw, 1), reservations=ShipReservations(),
        live_ships={1: 70.0}, my_tunnels=tc_nw.get([1]), en_tunnels=tc_nw.get([2]), tunnel_cache=tc_nw,
        my_total_ships=70.0, en_total_ships=120.0, my_total_prod=100.0, en_total_prod=100.0,
    )
    mm_nw = MinimaxExpandMind(time_budget_ms=50.0)
    tx_nw, rt_nw = mm_nw._build_state(ctx_nw)
    base_eff = {}
    root_ok, _, _ = _check_condition1_safety(tx_nw, rt_nw, 1, 4.5, root_player=1, out_eff_by_idx=base_eff)
    assert not root_ok, f"Precondition: root should already be losing FA, got root_ok={root_ok}, base_eff={base_eff}"

    i3, i4 = tx_nw.id_to_idx[3], tx_nw.id_to_idx[4]
    st3, _ = _apply_expand(tx_nw, rt_nw, 1, 1, i3)
    ok3, _, _ = _check_condition1_safety(tx_nw, st3, 1, 4.5, gained_idx=i3, gained_cost=0.0, root_player=1, baseline_eff=base_eff)
    assert ok3, "Free high-prod P3 that improves already-losing P1 should be ALLOWED"

    st4, _ = _apply_expand(tx_nw, rt_nw, 1, 1, i4)
    ok4, _, _ = _check_condition1_safety(tx_nw, st4, 1, 4.5, gained_idx=i4, gained_cost=45.0, root_player=1, baseline_eff=base_eff)
    assert not ok4, "Expensive P4 that worsens already-losing P1 should be REJECTED"


def test_feedfront_deferred_expand_reserves_and_100pct_when_clear() -> None:
    """Verify FeedFront drops static feed_neutral_home_keep_min/frac and instead respects
    MinimaxExpandMind's multi-tick deferred_src_reserves with 5%-step-safe rounding:
    1. Standard seed=2002 (P10=1s + deferred P6=0s & P4=7s): Tick 0 sends 90% (keeps 10s),
       and Tick 1 immediately captures P6 directly from P1 (no starvation, no P10 sideways send).
    2. 5-cost near-home planet (only P10=1s + P4=5s affordable): Tick 0 sends 90% (keeps 10s,
       never rounds 94.5% up to 95%), and Tick 1 immediately captures 5-cost P4 directly from P1!
    3. Zero deferred near-home expansions (only P10=1s affordable): Tick 0 sends a clean 100%
       from P1->P10 with zero static 10-ship straggler wave!
    """
    from galcon_bot_arena.bots.hivemind.minds import (
        CenterControlMind,
        ClusterControlMind,
        FeedFrontMind,
        PassMind,
    )
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams

    def _mk_bot() -> HiveMindBot:
        return HiveMindBot(
            minds=[
                MinimaxExpandMind(time_budget_ms=100.0),
                FeedFrontMind(),
                CenterControlMind(),
                ClusterControlMind(),
                PassMind(),
            ],
            params=HiveMindParams(),
            record_trace=True,
        )

    # 1. Standard seed=2002: P10 (2s) + deferred P6 (1s) + P4 (8s) -> T0 sends 90% to P10,
    #    T1 grabs closer 0-cost P5 (from P10) & forwards 90% (9s) P1->P10 (keeping >=1s on P1 for P6),
    #    and T2 immediately captures P6 directly from P1 (never starving P1 or sending sideways from P10).
    sim1 = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=10, use_cpp=True)
    bot1 = _mk_bot()
    bot1.reset()
    o0 = bot1.act(sim1, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 10 and o.percent == 90 for o in o0), (
        f"Case 1 (seed=2002 T0): expected 90% P1->P10 preserving deferred P6+P4 reserve, got {o0}"
    )
    sim1.step({1: o0, 2: []})
    o1 = bot1.act(sim1, 1)
    p6_direct_t1 = any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 6 for o in o1)
    if not p6_direct_t1:
        # Under 1-move-per-tick, T1 claims 0-cost P5 from P10 (leaving P1 untouched with >=10s),
        # or forwards from P1 while preserving >=1s for P6; T2 then captures P6 directly from P1!
        assert not any(isinstance(o, SendOrder) and o.src_id == 1 and o.percent == 100 for o in o1), (
            f"Case 1 (seed=2002 T1): P1 must preserve >=1s for deferred P6, got {o1}"
        )
        sim1.step({1: o1, 2: []})
        o2 = bot1.act(sim1, 1)
        assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 6 for o in o2), (
            f"Case 1 (seed=2002 T2): expected direct P1->P6 capture (not sideways from P10), got {o2}"
        )

    # 2. Only P10 (1s) + close 5-cost P4 (needs 6s) affordable near P1 -> 5%-safe cap keeps 10s (90% send),
    #    never rounds 94.5% up to 95%, and Tick 1 captures P4 directly from P1 and forwards remaining ships!
    p_case2 = generate_galcon_map(seed=2002, num_planets=16)
    by2 = {p.id: p for p in p_case2}
    by2[4].ships = 5.0
    by2[4].x, by2[4].y = 135.0, 55.0
    by2[3].ships = 5.0
    by2[3].x, by2[3].y = 345.0, 265.0
    for pid in (5, 6, 7, 8, 11, 12, 13, 14, 15, 16):
        by2[pid].ships = 40.0
    sim2 = GalconSim(p_case2, [], allow_redirect=True, max_ticks=10, use_cpp=True)
    bot2 = _mk_bot()
    bot2.reset()
    o2_0 = bot2.act(sim2, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 10 and o.percent == 90 for o in o2_0), (
        f"Case 2 (5-cost P4 T0): expected 5%-safe 90% P1->P10 keeping >=6s for P4, got {o2_0}"
    )
    sim2.step({1: o2_0, 2: []})
    o2_1 = bot2.act(sim2, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 4 for o in o2_1), (
        f"Case 2 (5-cost P4 T1): expected immediate direct P1->P4 capture, got {o2_1}"
    )

    # 3. Zero deferred near-home expansions (only P10/P9 affordable) -> clean 100% send P1->P10!
    p_case3 = generate_galcon_map(seed=2002, num_planets=16)
    by3 = {p.id: p for p in p_case3}
    for pid in (3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16):
        by3[pid].ships = 40.0
    sim3 = GalconSim(p_case3, [], allow_redirect=True, max_ticks=10, use_cpp=True)
    bot3 = _mk_bot()
    bot3.reset()
    o3_0 = bot3.act(sim3, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 10 and o.percent == 100 for o in o3_0), (
        f"Case 3 (zero deferred expansions T0): expected clean 100% P1->P10 with no static straggler, got {o3_0}"
    )


def test_minimax_race_urgency_and_fair_root_scoring() -> None:
    """Verify two MinimaxExpandMind priority fixes on seed=2002:
    1. Race urgency against in-flight enemy captures: on Tick 2 (after P1->P10 90%, P2->P9 10%,
       P1->P6 100%, P2->P5 10%), Blue's P10->P9 (44.3u) beats Red's in-flight fleet to P9 (49.7u)
       ONLY if sent immediately — delaying 1 tick to take P4 first forfeits P9 to Red!
       Minimax must therefore rank P9 #1 SEL strictly ahead of P4 and P5 and send P10->P9.
    2. Fair apples-to-apples starting-board scoring: multi-step emitted candidates must not inflate
       Step 1 with the combined multi-step PV while leaving Step 2/3 with tiny leftover scores.
    """
    from galcon_bot_arena.bots.hivemind.minds import (
        CenterControlMind,
        ClusterControlMind,
        FeedFrontMind,
        PassMind,
    )
    from galcon_bot_arena.bots.hivemind.minimax_expand import MinimaxExpandMind
    from galcon_bot_arena.bots.hivemind.params import HiveMindParams

    planets = generate_galcon_map(seed=2002, num_planets=16)
    sim = GalconSim(planets, [], allow_redirect=True, max_ticks=20, use_cpp=True)
    sim.step({1: [SendOrder(1, 10, 90)], 2: [SendOrder(2, 9, 10)]})
    sim.step({1: [SendOrder(1, 6, 100)], 2: [SendOrder(2, 5, 10)]})

    bot = HiveMindBot(
        minds=[
            MinimaxExpandMind(time_budget_ms=100.0),
            FeedFrontMind(),
            CenterControlMind(),
            ClusterControlMind(),
            PassMind(),
        ],
        params=HiveMindParams(),
        record_trace=True,
    )
    bot.reset()
    ords = bot.act(sim, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 10 and o.dst_id == 9 for o in ords), (
        f"Expected immediate P10->P9 race capture on Tick 2, got {ords}"
    )
    tr = bot.last_decision_trace
    assert tr is not None and tr.rounds
    r0_cands = tr.rounds[0][0]
    p9_c = next((c for c in r0_cands if c.action_type == "send" and c.target_id == 9), None)
    p4_c = next((c for c in r0_cands if c.action_type == "send" and c.target_id == 4), None)
    assert p9_c is not None and p4_c is not None, f"Expected both P9 and P4 candidates, got {[c.description for c in r0_cands[:5]]}"
    assert p9_c.overall_priority() > p4_c.overall_priority() + 5.0, (
        f"Expected P9 ({p9_c.overall_priority():.2f}) cleanly above P4 ({p4_c.overall_priority():.2f})"
    )


def test_rush_punish_mind_standalone_and_coexists_with_minimax_expand() -> None:
    """Verify RushMind is cleanly extracted from MinimaxExpandMind:
    1. MinimaxExpandMind() alone proposes ONLY neutral expansions (no attack/rush_punish moves).
    2. When RushMind() and MinimaxExpandMind() run together, BOTH propose side-by-side
       on the same tick (RushPunish proposes the Full-Attack punish without hiding Expand's
       neutral candidates), and RushPunish wins when the punish is decisively winning.
    3. minimax_default_minds() includes both MinimaxExpandMind and RushMind.
    """
    from galcon_bot_arena.bots.hivemind import (
        HiveMindBot,
        HiveMindParams,
        MinimaxExpandMind,
        PassMind,
        RushMind,
        minimax_default_minds,
    )

    roster_names = [m.name for m in minimax_default_minds()]
    assert "Expand" in roster_names and "Rush" in roster_names

    # Scenario: Enemy P2 over-expanded (low garrison) while an affordable neutral P3 also exists.
    planets = [
        Planet(1, 1, 95.0, 80.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 45.0, 420.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 2.0, 160.0, 120.0, 90.0, 22.0),
    ]
    sim_only_exp = GalconSim(planets, [], width=520.0, height=360.0, allow_redirect=False, use_cpp=True)
    bot_exp = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=50.0), PassMind()], params=HiveMindParams(), record_trace=True)
    o_exp = bot_exp.act(sim_only_exp, 1)
    assert all(not (isinstance(o, SendOrder) and o.dst_id == 2) for o in o_exp), (
        f"MinimaxExpandMind alone must NOT issue attacking rush-punish sends to P2: {o_exp}"
    )
    assert any(isinstance(o, SendOrder) and o.dst_id == 3 for o in o_exp), (
        f"MinimaxExpandMind alone should expand to neutral P3: {o_exp}"
    )

    # Together: BOTH RushPunish (attack P2) and Expand (capture neutral P3) appear in Round 0 candidates!
    sim_both = GalconSim(
        [Planet(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius) for p in planets],
        [],
        width=520.0,
        height=360.0,
        allow_redirect=False,
        use_cpp=True,
    )
    rp = RushMind()
    bot_both = HiveMindBot(
        minds=[MinimaxExpandMind(time_budget_ms=50.0), rp, PassMind()],
        params=HiveMindParams(),
        record_trace=True,
    )
    o_both = bot_both.act(sim_both, 1)
    assert any(isinstance(o, SendOrder) and o.dst_id == 2 for o in o_both), (
        f"Expected RushMind to execute winning punish onto P2, got {o_both}"
    )
    assert rp.last_plan_stats.get("rush_punish_target") == 2
    tr = bot_both.last_decision_trace
    assert tr is not None and tr.rounds
    r0_cands = tr.rounds[0][0]
    has_rp = any(c.mind_name == "Rush" and c.has_tag("rush") for c in r0_cands)
    has_exp = any(c.mind_name == "Expand" and c.target_id == 3 for c in r0_cands)
    assert has_rp and has_exp, (
        f"Expected BOTH RushPunish and Expand candidates side-by-side in Round 0, got "
        f"{[(c.mind_name, c.target_id, c.description) for c in r0_cands]}"
    )

    # 4. No arbitrary 15-ship surplus cutoff or 50-prod target cutoff:
    #    - Small landed surplus (6s) backed by an in-flight wave still rushes P2 cleanly.
    #    - Enemy planet with prod=35 (< 50) alongside a bigger defended enemy planet is still rushed.
    planets_small = [
        Planet(1, 1, 6.0, 120.0, 200.0, 100.0, 24.0),    # Only 6s landed (< 15s!)
        Planet(2, 2, 55.0, 500.0, 120.0, 100.0, 24.0),   # Distant enemy home (prod=100)
        Planet(3, 2, 10.0, 210.0, 200.0, 35.0, 18.0),    # Vulnerable enemy outpost (prod=35 < 50!)
    ]
    fl_backup = Fleet(id=911, owner=1, ships=75.0, x=95.0, y=200.0, source=1, target=1, radius=6.0, num_units=10)
    sim_sm = GalconSim(planets_small, [fl_backup], width=560.0, height=360.0, allow_redirect=False, use_cpp=True)
    rp_sm = RushMind()
    bot_sm = HiveMindBot(minds=[rp_sm, PassMind()], params=HiveMindParams())
    o_sm = bot_sm.act(sim_sm, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 3 for o in o_sm), (
        f"Expected RushMind to rush prod=35 enemy P3 even with only 6s landed surplus, got {o_sm}"
    )
    assert rp_sm.last_plan_stats.get("rush_punish_target") == 3

    # 5. RushMind.grade_action() soft voting (no hard locks):
    #    - On seed=2002 T3 R1, RushMind's negative vote protects the 11s rush wave (fl#1002)
    #      from being peeled off P2 onto P9 by ExpandMind._suggest_redirect_expands.
    #    - Emergency defend actions and non-rushing ticks receive no penalty.
    from galcon_bot_arena.bots.hivemind.core import Action, HiveContext
    from galcon_bot_arena.bots.hivemind.minds import CenterControlMind, ClusterControlMind, FeedFrontMind

    sim_g = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=15, use_cpp=True)
    bot_g = HiveMindBot(
        minds=[
            MinimaxExpandMind(time_budget_ms=100.0),
            RushMind(),
            FeedFrontMind(),
            CenterControlMind(),
            ClusterControlMind(),
            PassMind(),
        ],
        params=HiveMindParams(),
        record_trace=True,
    )
    bot_g.reset()
    for t in range(4):
        o_t = bot_g.act(sim_g, 1)
        if t == 3:
            assert any(isinstance(o, SendOrder) and o.dst_id == 2 for o in o_t), f"Expected Rush on T3: {o_t}"
            assert not any(isinstance(o, RedirOrder) and o.dst_id == 9 for o in o_t), (
                f"Expected RushMind.grade_action to outvote peeling 11s rush wave onto P9 on T3 R1, got {o_t}"
            )
        sim_g.step({1: o_t, 2: []})

    # Direct grade_action checks: protects direct rush fleets, tunnel-ferry fleets, and off-path sends,
    # while exempting on-tunnel feeds, forward-tunnel shortcuts, defend actions, and non-rushing ticks!
    from galcon_bot_arena.bots.hivemind.tunnels import MapTunnels, StaticMapGeometry

    rp_g = RushMind()
    rp_g._active_rush_target = 2
    rp_g._active_rush_margin = 20.0
    p_g = [
        Planet(1, 1, 20.0, 80.0, 200.0, 100.0, 24.0),    # Rear home
        Planet(10, 1, 20.0, 240.0, 200.0, 60.0, 20.0),   # Mid-tunnel hub on P1 -> P10 -> P2
        Planet(2, 2, 50.0, 420.0, 200.0, 100.0, 24.0),   # Active rush target E
        Planet(3, 0, 1.0, 240.0, 90.0, 60.0, 18.0),      # Off-path side neutral
    ]
    fl_rush = Fleet(id=777, owner=1, ships=12.0, x=320.0, y=200.0, source=10, target=2, radius=5.0, num_units=12)
    fl_ferry = Fleet(id=778, owner=1, ships=35.0, x=160.0, y=200.0, source=1, target=10, radius=6.0, num_units=12)
    sim_u = GalconSim(p_g, [fl_rush, fl_ferry], width=520.0, height=360.0, allow_redirect=True, use_cpp=True)
    tuns_u = MapTunnels(StaticMapGeometry(p_g), [1, 10])
    assert tuns_u.alias_id(1, 2) == 10, f"Precondition: expected P1->P2 to tunnel via P10, got {tuns_u.alias_id(1, 2)}"
    ctx_u = HiveContext(
        sim=sim_u, player=1, opp=2, tunnels=tuns_u, timelines=build_planet_timelines(sim_u, 1),
        live_ships={1: 20.0, 10: 20.0}, my_total_prod=160.0, en_total_prod=100.0,
    )
    # 1. Redirecting direct rush fleet off P2 -> penalized
    op_peel = rp_g.grade_action(Action.make_redirect(priority=15.0, mind="Expand", description="peel", target_id=3, fleet_ids=[777]), ctx_u)
    assert op_peel is not None and op_peel.delta < -20.0, f"Expected strong negative vote for pulling 12s off P2, got {op_peel}"
    # 2. Redirecting tunnel-ferry fleet (P1->P10) off-path to neutral P3 -> strongly penalized (breaks rush!)
    op_ferry_peel = rp_g.grade_action(Action.make_redirect(priority=15.0, mind="Expand", description="peel-ferry", target_id=3, fleet_ids=[778]), ctx_u)
    assert op_ferry_peel is not None and op_ferry_peel.delta < -100.0, f"Expected massive penalty for diverting 35s ferry off tunnel path, got {op_ferry_peel}"
    # 3. Forwarding that ferry directly onto P2 -> 0 penalty!
    op_ferry_fwd = rp_g.grade_action(Action.make_redirect(priority=10.0, mind="FeedFront", description="fwd", target_id=2, fleet_ids=[778]), ctx_u)
    assert op_ferry_fwd is None, f"Forwarding tunnel ferry onto rush target P2 must not be penalized, got {op_ferry_fwd}"
    # 4. Sending P1 -> P10 (along tunnel hop toward P2) -> 0 penalty; sending P10 -> P3 (off-path) -> penalized!
    from galcon_bot_arena.bots.hivemind.core import SendLeg
    op_on_tun = rp_g.grade_action(Action.make_send(priority=5.0, mind="FeedFront", description="feed", target_id=10, legs=[SendLeg(1, 15.0)]), ctx_u)
    assert op_on_tun is None, f"On-tunnel send P1->P10 toward P2 must not be penalized, got {op_on_tun}"
    op_off_path = rp_g.grade_action(Action.make_send(priority=25.0, mind="Expand", description="side", target_id=3, legs=[SendLeg(10, 8.0)]), ctx_u)
    assert op_off_path is not None and op_off_path.delta < -15.0, f"Off-path send P10->P3 during rush should be penalized, got {op_off_path}"
    # 5. Defend actions and non-rushing ticks -> never penalized
    op_def = rp_g.grade_action(Action.make_redirect(priority=60.0, mind="Defend", description="save", target_id=1, fleet_ids=[777], tags=("defend",)), ctx_u)
    assert op_def is None, f"Defend actions must never be penalized by RushMind, got {op_def}"
    rp_g._active_rush_target = None
    op_idle = rp_g.grade_action(Action.make_redirect(priority=15.0, mind="Expand", description="peel", target_id=3, fleet_ids=[777]), ctx_u)
    assert op_idle is None, f"Non-rushing tick must not penalize redirects, got {op_idle}"


def test_no_ghost_active_relays_and_no_backwards_corner_feed() -> None:
    """Verify two clean fixes on seed=2002:
    1. FeedFrontMind.augment_candidates() must NOT forward-shuttle extra ships into a corner
       neutral like P6 that is farther from the enemy than P1 and not P1's forward hop toward Red:
       - Tick 0 combines P1->P10 (90%)
       - Tick 1 refuses to dump 100% backwards into corner P6; instead P1 forwards 90% (~9s)
         straight into center P10 (preserving >=1s on P1), while P10 claims 0-cost P5
       - Tick 2 captures P6 directly from P1 with minimal ~1s (<=2 ships), never dumping 10s!
    2. build_bundled_expand_action() must NEVER mutate _active_relays during suggest_actions()
       before execution: even on the forced-BEFORE branch (where Blue sent P1->P6 100% on Tick 1),
       no ghost relay leaks onto P6 across Ticks 0..15 and Expand casts zero bogus
       'drains expand staging save-up' votes on Rush on Tick 13/14!
    """
    from galcon_bot_arena.bots import make_bot
    from galcon_bot_arena.bots.hivemind import (
        CenterControlMind,
        ClusterControlMind,
        FeedFrontMind,
        HiveMindBot,
        HiveMindParams,
        MinimaxExpandMind,
        PassMind,
        RushMind,
    )

    # Part 1: Normal game on seed=2002 — no backwards corner dump into P6.
    sim = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=30, use_cpp=True)
    mm = MinimaxExpandMind(time_budget_ms=100.0)
    bot = HiveMindBot(
        minds=[mm, RushMind(), FeedFrontMind(), CenterControlMind(), ClusterControlMind(), PassMind()],
        params=HiveMindParams(),
        record_trace=True,
    )
    bot.reset()

    for t in range(4):
        ords = bot.act(sim, 1)
        if t == 0:
            assert any(isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 10 and o.percent == 90 for o in ords), (
                f"T0: expected 90% forward-combined send P1->P10, got {ords}"
            )
        elif t == 1:
            p6_sends = [o for o in ords if isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 6]
            assert not any(o.percent >= 50 for o in p6_sends), (
                f"T1: must NOT dump P1 backwards into corner P6, got {ords}"
            )
            assert not any(isinstance(o, SendOrder) and o.src_id == 1 and o.percent == 100 for o in ords), (
                f"T1: P1 must preserve >=1s for deferred P6, got {ords}"
            )
        elif t == 2:
            p1_ships = float(sim.planets[1].ships)
            p6_sends = [o for o in ords if isinstance(o, SendOrder) and o.src_id == 1 and o.dst_id == 6]
            assert p6_sends, f"T2: expected minimal direct P1->P6 capture, got {ords}"
            sent_to_p6 = p1_ships * (p6_sends[0].percent / 100.0)
            assert sent_to_p6 <= 2.5, (
                f"T2: P1->P6 must send minimal ~1s (NOT 10s backwards into corner!), sent={sent_to_p6:.1f} ({ords})"
            )
        assert 6 not in mm._active_relays, f"T{t}: unexpected ghost relay on P6: {mm._active_relays}"
        sim.step({1: ords, 2: []})

    # Part 2: Forced-BEFORE branch (T1 P1->P6 100% vs waffleopt) — verify zero ghost _active_relays
    #         leak during suggest_actions() when Expand proposes a P6 relay but Rush wins the tick!
    sim2 = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=30, use_cpp=True)
    mm2 = MinimaxExpandMind(time_budget_ms=100.0)
    bot2 = HiveMindBot(
        minds=[mm2, RushMind(), FeedFrontMind(), CenterControlMind(), ClusterControlMind(), PassMind()],
        params=HiveMindParams(),
        record_trace=True,
    )
    opp2 = make_bot("waffleopt")
    bot2.reset()
    opp2.reset()

    for t in range(16):
        o2 = opp2.act(sim2, 2)
        if t == 1:
            o1 = [SendOrder(src_id=1, dst_id=6, percent=100)]
        else:
            o1 = bot2.act(sim2, 1)
            assert 6 not in mm2._active_relays, (
                f"Forced-BEFORE T{t}: ghost relay leaked onto P6 without executing relay: {mm2._active_relays}"
            )
            if t in (13, 14) and bot2.last_decision_trace and bot2.last_decision_trace.rounds:
                for c in bot2.last_decision_trace.rounds[0][0]:
                    if c.mind_name == "Rush":
                        assert all("drains expand staging" not in op.reason for op in c.opinions), (
                            f"Forced-BEFORE T{t}: stale Expand staging-drain vote on Rush: {c.opinions}"
                        )
        sim2.step({1: o1, 2: o2})


def test_planned_capture_tunneling_and_tunnel_redirect_mind() -> None:
    """Verify planned-capture neutral tunneling and standalone TunnelRedirectMind:
    1. On seed=2002 (P6->P9->P2 saves ~0.97s over direct P6->P2), once P9 is captured in-flight
       (arriving before P6's sends), Rush sends from P6 automatically route through P9 on T17/19/22
       and RushMind.grade_action() casts zero penalty on P6->P9.
    2. Safety guard: a source that would arrive at a planned neutral BEFORE the capture fleet
       does NOT prematurely tunnel into the uncaptured neutral.
    3. TunnelRedirectMind redirects an already-in-flight P6->P2 fleet onto P9 (both when P9 is
       owned and when P9 is a planned capture flipping before arrival) with priority ~ ships * time_saved,
       and never redirects if the fleet would beat the capture fleet to neutral P9.
    """
    from galcon_bot_arena.bots.hivemind import (
        CenterControlMind,
        ClusterControlMind,
        FeedFrontMind,
        HiveMindBot,
        HiveMindParams,
        MinimaxExpandMind,
        OvercaptureMind,
        PassMind,
        PressureMind,
        RushMind,
        TunnelRedirectMind,
    )
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # 1. Live seed=2002 vs Pass: T17, T19, T22 P6 sends route through planned-capture P9!
    sim = GalconSim(generate_galcon_map(seed=2002, num_planets=16), [], allow_redirect=True, max_ticks=40, use_cpp=True)
    bot = HiveMindBot(
        minds=[
            MinimaxExpandMind(time_budget_ms=100.0),
            RushMind(),
            FeedFrontMind(),
            TunnelRedirectMind(),
            CenterControlMind(),
            ClusterControlMind(),
            PassMind(),
        ],
        params=HiveMindParams(),
        record_trace=True,
    )
    bot.reset()
    p6_routed_via_p9_while_neutral = 0
    for t in range(24):
        ords = bot.act(sim, 1)
        if sim.planets[9].owner == 0 and sim.planets[6].owner == 1:
            for o in ords:
                if isinstance(o, SendOrder) and o.src_id == 6:
                    assert o.dst_id == 9, (
                        f"T{t}: P6 send to P2 should tunnel through planned-capture P9, got {ords}"
                    )
                    p6_routed_via_p9_while_neutral += 1
            if bot.last_decision_trace and bot.last_decision_trace.rounds:
                for c in bot.last_decision_trace.rounds[0][0]:
                    if c.mind_name == "FeedFront" and c.action_type == "send" and c.target_id == 9:
                        if c.send_legs and all(lg.src_id == 6 for lg in c.send_legs):
                            assert all(op.mind != "Rush" for op in c.opinions), (
                                f"T{t}: Rush must not penalize on-path planned tunnel P6->P9: {c.opinions}"
                            )
        sim.step({1: ords, 2: []})
    assert p6_routed_via_p9_while_neutral >= 2, (
        f"Expected multiple P6->P9 sends while P9 was planned-capture neutral, got {p6_routed_via_p9_while_neutral}"
    )

    # 2 & 3. Direct TunnelRedirectMind + timing safety test on seed=2002 geometry
    base_planets = generate_galcon_map(seed=2002, num_planets=16)
    by_id = {p.id: p for p in base_planets}
    by_id[6].owner, by_id[6].ships = 1, 20.0
    by_id[10].owner, by_id[10].ships = 1, 30.0
    by_id[9].owner, by_id[9].ships = 0, 1.0
    # Fleet fl#501 just launched from P6 heading directly to P2 (~5.0s direct, ~2.8s to P9 + 1.3s to P2)
    fl_direct = Fleet(
        id=501,
        owner=1,
        ships=12.0,
        x=by_id[6].x - 10.0,
        y=by_id[6].y + 12.0,
        source=6,
        target=2,
        radius=5.0,
        num_units=6,
    )
    # Earlier capture fleet fl#502 right next to P9 (captures P9 in ~0.4s << 2.8s)
    fl_cap_fast = Fleet(
        id=502,
        owner=1,
        ships=3.0,
        x=by_id[9].x - 32.0,
        y=by_id[9].y,
        source=10,
        target=9,
        radius=2.0,
        num_units=3,
    )
    sim_fast = GalconSim(base_planets, [fl_direct, fl_cap_fast], allow_redirect=True, use_cpp=True)
    tc = TunnelCache(StaticMapGeometry(base_planets))
    ctx_fast = HiveContext(
        sim=sim_fast,
        player=1,
        opp=2,
        tunnels=tc.get([1, 6, 10]),
        timelines=build_planet_timelines(sim_fast, 1),
        reservations=ShipReservations(),
        live_ships={1: 100.0, 6: 20.0, 10: 30.0},
        params=HiveMindParams(),
        tunnel_cache=tc,
    )
    tr = TunnelRedirectMind()
    acts_fast = tr.suggest_actions(ctx_fast)
    a501 = [a for a in acts_fast if 501 in a.fleet_ids]
    assert a501 and a501[0].target_id == 9, f"Expected fl#501 redirected onto planned-capture P9, got {acts_fast}"
    assert a501[0].initial_priority > 2.0, f"Expected ships*time_saved priority > 2, got {a501[0].initial_priority}"
    assert ctx_fast.resolve_tunnel_hop(6, 2, 10.0) == 9, "P6->P2 send must tunnel via planned-capture P9"
    # Graders must not penalize valid tunnel_redirect shortcut
    assert OvercaptureMind().grade_action(a501[0], ctx_fast) is None
    assert PressureMind().grade_action(a501[0], ctx_fast) is None

    # Slow capture fleet fl#503 far from P9 (arrives AFTER fl#501 would reach P9 -> must NOT redirect or tunnel!)
    fl_cap_slow = Fleet(
        id=503,
        owner=1,
        ships=3.0,
        x=by_id[4].x,
        y=by_id[4].y,
        source=4,
        target=9,
        radius=2.0,
        num_units=3,
    )
    sim_slow = GalconSim(base_planets, [fl_direct, fl_cap_slow], allow_redirect=True, use_cpp=True)
    ctx_slow = HiveContext(
        sim=sim_slow,
        player=1,
        opp=2,
        tunnels=tc.get([1, 6, 10]),
        timelines=build_planet_timelines(sim_slow, 1),
        reservations=ShipReservations(),
        live_ships={1: 100.0, 6: 20.0, 10: 30.0},
        params=HiveMindParams(),
        tunnel_cache=tc,
    )
    acts_slow = tr.suggest_actions(ctx_slow)
    assert not any(501 in a.fleet_ids and a.target_id == 9 for a in acts_slow), (
        f"Must NOT redirect fl#501 onto P9 before P9 is captured! got {acts_slow}"
    )
    assert ctx_slow.resolve_tunnel_hop(6, 2, 10.0) == 2, (
        "Must NOT tunnel P6->P2 through P9 when P6 arrives before capture fleet!"
    )


def test_minimax_four_gallery_bugfixes_unified_sources_and_acceleration() -> None:
    """End-to-end regression suite for the 4 MinimaxExpandMind gallery fixes:
    1. Bug #1 (Enemy-hold cutoff & ambush-gift rejection): On seed=455005 vs PassBot, Blue
       refuses to gift 15-cost P26 right next to Red's home P2 across T0..T59, while still
       allowing normal expansion when an enemy fleet briefly floats over a friendly planet.
    2. Bug #2 (Unified direct fleet sources, future-prod coordination & Capture Acceleration):
       - On seed=2002 vs PassBot, P10 launches 3s to P7 without trickling 1s+1s, and P5
         cleanly finishes P7 with 2s once captured.
       - Capture Acceleration: a close owned planet immediately accelerates a slow cross-map
         capture when capturing earlier earns >= 1 ship of extra production safely.
    3. Bug #3 (Unified fleet-source expansion & chronological doorstep capture):
       - A finishing fleet 0.2s from flipping a neutral BEFORE a distant 50-ship enemy fleet
         arrives is absorbed as finishing the capture (never treated as idle/yanked off!).
       - A legitimate mid-space floating fleet right next to a safe 0-cost neutral IS
         redirected by MinimaxExpandMind through the unified source & safety pipeline.
       - On seed=455001 vs waffleopt, zero bogus cross-map redirects occur.
    4. Bug #4 (Beatable enemy-targeted neutrals stay open under Redirect OFF):
       - On seed=448019 vs sparky (Redirect OFF), P4 captures 1-cost 98-prod P22 immediately
         around T07 instead of ignoring it while Sparky's fleet flies 7.6s across the map.
    """
    from galcon_bot_arena.bots import PassBot, make_bot
    from galcon_bot_arena.bots.hivemind import HiveMindBot, HiveMindParams, MinimaxExpandMind, PassMind
    from galcon_bot_arena.bots.hivemind.core import HiveContext
    from galcon_bot_arena.bots.hivemind.future import ShipReservations, build_planet_timelines
    from galcon_bot_arena.bots.hivemind.tunnels import StaticMapGeometry, TunnelCache

    # --- 1. Bug #1: seed=455005 vs PassBot refuses 15-cost P26 next to Red P2 ---
    sim4 = GalconSim(
        generate_galcon_map(seed=455005, num_planets=26, width=618.0, height=412.0),
        [], width=618.0, height=412.0, allow_redirect=True, max_ticks=60, use_cpp=True,
    )
    bot4 = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=100.0), PassMind()], params=HiveMindParams())
    bot4.reset()
    sent_to_p26 = []
    for t in range(60):
        o1 = bot4.act(sim4, 1)
        for o in o1:
            if isinstance(o, SendOrder) and o.dst_id == 26:
                sent_to_p26.append((t, o))
        sim4.step({1: o1, 2: []})
    assert sent_to_p26 == [] and sim4.planets[26].owner == 0, (
        f"Bug #1: Blue must not gift 15-cost P26 right next to Red P2, got sends={sent_to_p26}"
    )

    # --- 2a. Bug #2: seed=2002 vs PassBot — no P10 trickle loop & P5 finishes P7 cleanly ---
    sim1 = GalconSim(
        generate_galcon_map(seed=2002, num_planets=16, width=480.0, height=320.0),
        [], width=480.0, height=320.0, allow_redirect=True, max_ticks=35, use_cpp=True,
    )
    bot1 = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=100.0), PassMind()], params=HiveMindParams())
    bot1.reset()
    p10_to_p7_sends = []
    p5_to_p7_sends = []
    for t in range(35):
        o1 = bot1.act(sim1, 1)
        for o in o1:
            if isinstance(o, SendOrder) and o.dst_id == 7:
                if o.src_id == 10:
                    p10_to_p7_sends.append((t, o))
                elif o.src_id == 5:
                    p5_to_p7_sends.append((t, o))
        sim1.step({1: o1, 2: []})
    assert len(p10_to_p7_sends) <= 1, f"Bug #2a: P10 must not trickle repeatedly into P7, got {p10_to_p7_sends}"
    assert len(p5_to_p7_sends) >= 1, f"Bug #2a: P5 should cleanly finish capturing P7 once owned, got {p5_to_p7_sends}"
    assert sim1.planets[7].owner == 1

    # --- 2b. Bug #2: Capture Acceleration on slow cross-map capture ---
    acc_planets = [
        Planet(1, 1, 90.0, 60.0, 200.0, 100.0, 24.0),   # Blue home (far left)
        Planet(2, 2, 70.0, 560.0, 200.0, 100.0, 24.0),  # Red home (far right)
        Planet(3, 0, 2.0, 320.0, 80.0, 100.0, 22.0),    # High-prod neutral
        Planet(4, 1, 15.0, 260.0, 80.0, 80.0, 20.0),    # Newly owned close neighbor (60px = ~1.0s away)
    ]
    # Slow 3-ship capture fleet launched long ago from far left (still ~6s away from P3!)
    fl_slow = Fleet(id=777, owner=1, ships=3.0, x=80.0, y=180.0, source=1, target=3, radius=4.0, num_units=3)
    sim_acc = GalconSim(acc_planets, [fl_slow], width=620.0, height=360.0, allow_redirect=True, use_cpp=True)
    bot_acc = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=50.0), PassMind()], params=HiveMindParams())
    o_acc = bot_acc.act(sim_acc, 1)
    assert any(isinstance(o, SendOrder) and o.src_id == 4 and o.dst_id == 3 for o in o_acc), (
        f"Bug #2b: Close planet P4 must accelerate slow cross-map capture of P3, got {o_acc}"
    )

    # --- 3a. Bug #3: Doorstep capture fleet NOT yanked off when distant enemy fleet approaches ---
    door_planets = [
        Planet(1, 1, 70.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 60.0, 560.0, 200.0, 100.0, 24.0),
        Planet(12, 0, 1.0, 180.0, 120.0, 78.0, 20.0),  # 1 neutral ship left!
        Planet(14, 0, 0.0, 420.0, 120.0, 38.0, 15.0),  # Far 0-cost neutral near Red
    ]
    fl_finish = Fleet(id=801, owner=1, ships=3.0, x=150.0, y=120.0, source=1, target=12, radius=3.0, num_units=3)
    fl_en_far = Fleet(id=802, owner=2, ships=40.0, x=480.0, y=200.0, source=2, target=12, radius=8.0, num_units=20)
    fl_en_p14 = Fleet(id=803, owner=2, ships=2.0, x=450.0, y=125.0, source=2, target=14, radius=3.0, num_units=2)
    sim_door = GalconSim(
        door_planets, [fl_finish, fl_en_far, fl_en_p14], width=620.0, height=360.0, allow_redirect=True, use_cpp=True
    )
    bot_door = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=50.0), PassMind()], params=HiveMindParams())
    o_door = bot_door.act(sim_door, 1)
    assert not any(isinstance(o, RedirOrder) and o.fleet_id == 801 for o in o_door), (
        f"Bug #3a: Finishing fleet fl#801 0.2s from P12 must NOT be yanked off P12, got {o_door}"
    )

    # --- 3b. Bug #3: Legitimate stray floating fleet right next to safe 0-cost neutral IS redirected ---
    stray_planets = [
        Planet(1, 1, 80.0, 60.0, 200.0, 100.0, 24.0),
        Planet(2, 2, 70.0, 560.0, 200.0, 100.0, 24.0),
        Planet(3, 0, 0.0, 220.0, 90.0, 90.0, 20.0),  # Safe 0-cost neutral right next to stray fleet
    ]
    fl_stray = Fleet(id=810, owner=1, ships=3.0, x=210.0, y=115.0, source=1, target=2, radius=3.0, num_units=3)
    sim_stray = GalconSim(stray_planets, [fl_stray], width=620.0, height=360.0, allow_redirect=True, use_cpp=True)
    bot_stray = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=50.0), PassMind()], params=HiveMindParams())
    o_stray = bot_stray.act(sim_stray, 1)
    assert any(isinstance(o, RedirOrder) and o.fleet_id == 810 and o.dst_id == 3 for o in o_stray), (
        f"Bug #3b: Stray floating fleet right next to safe 0-cost P3 should redirect via unified sources, got {o_stray}"
    )

    # --- 3c. Bug #3: Scenario 7 (seed=455001 vs waffleopt) has zero wild cross-map redirects ---
    sim7 = GalconSim(
        generate_galcon_map(seed=455001, num_planets=26, width=618.0, height=412.0),
        [], width=618.0, height=412.0, allow_redirect=True, max_ticks=35, use_cpp=True,
    )
    bot7 = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=100.0), PassMind()], params=HiveMindParams())
    opp7 = make_bot("waffleopt")
    bot7.reset(); opp7.reset()
    bad_redirs = []
    for t in range(30):
        o1 = bot7.act(sim7, 1)
        o2 = opp7.act(sim7, 2)
        for o in o1:
            if isinstance(o, RedirOrder) and o.dst_id in (11, 14):
                bad_redirs.append((t, o))
        sim7.step({1: o1, 2: o2})
    assert bad_redirs == [], f"Bug #3c: Scenario 7 must not fling fleets across map to P11/P14, got {bad_redirs}"

    # --- 4. Bug #4: Scenario 12 (seed=448019 vs sparky, Redirect OFF) P4 grabs 1-cost 98-prod P22 ---
    sim12 = GalconSim(
        generate_galcon_map(seed=448019, num_planets=26, width=618.0, height=412.0),
        [], width=618.0, height=412.0, allow_redirect=False, max_ticks=20, use_cpp=True,
    )
    bot12 = HiveMindBot(minds=[MinimaxExpandMind(time_budget_ms=100.0), PassMind()], params=HiveMindParams())
    opp12 = make_bot("sparky")
    bot12.reset(); opp12.reset()
    p4_to_p22 = []
    for t in range(15):
        o1 = bot12.act(sim12, 1)
        o2 = opp12.act(sim12, 2)
        for o in o1:
            if isinstance(o, SendOrder) and o.src_id == 4 and o.dst_id == 22:
                p4_to_p22.append((t, o))
        sim12.step({1: o1, 2: o2})
    assert p4_to_p22, "Bug #4: P4 must immediately capture 1-cost 98-prod P22 before Sparky arrives"









