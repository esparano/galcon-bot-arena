"""Unit tests for HiveMind v1 modules (tunnels, future timelines, FullAttackSimulation, Minds, bot)."""

from __future__ import annotations

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.bots.hivemind import HiveMindBot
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
