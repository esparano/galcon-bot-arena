"""End-to-end tests for the Galcon Playtest (g3) mod SQLite/TCP bot bridge and MiniZero VEX exporter."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict

from galcon_bot_arena.g3_bridge.server import (
    G3BotDispatcher,
    _open_db,
    run_sqlite_relay,
    run_tcp_worker,
)


def _sample_g3_state(num_planets: int = 6) -> Dict[str, Any]:
    """Build a valid g3 bridge JSON snapshot (symmetric 6p or 16p board with live fleets)."""
    w, h = (200.0, 200.0) if num_planets <= 6 else (480.0, 320.0)
    planets = [
        [10, 1, 100.0, -70.0, 0.0, 100.0, 24.0],
        [11, 2, 100.0, 70.0, 0.0, 100.0, 24.0],
        [12, 0, 8.0, -30.0, 45.0, 65.0, 19.0],
        [13, 0, 8.0, 30.0, -45.0, 65.0, 19.0],
        [14, 0, 5.0, -25.0, -50.0, 50.0, 17.0],
        [15, 0, 5.0, 25.0, 50.0, 50.0, 17.0],
    ]
    fleets = [
        [100, 1, 25.0, -45.0, 20.0, 10, 12, 8.0],
        [101, 2, 20.0, 45.0, -20.0, 11, 13, 8.0],
    ]
    return {
        "me": 2,
        "t": 2.5,
        "w": w,
        "h": h,
        "limit_s": 180.0,
        "redir": 1,
        "p": planets,
        "f": fleets,
    }


def _validate_orders(orders: Any, state: Dict[str, Any]) -> None:
    assert isinstance(orders, list)
    own_pids = {int(p[0]) for p in state["p"] if int(p[1]) == 1}
    all_pids = {int(p[0]) for p in state["p"]}
    own_fids = {int(f[0]) for f in state["f"] if int(f[1]) == 1}
    for o in orders:
        assert o["k"] in ("S", "R")
        if o["k"] == "S":
            assert o["s"] in own_pids
            assert o["d"] in all_pids and o["d"] != o["s"]
            assert 1 <= int(o["p"]) <= 100
        else:
            assert o["f"] in own_fids
            assert o["d"] in all_pids


def test_dispatcher_arena_and_neural_bots() -> None:
    disp = G3BotDispatcher(mz_sims=12, device="cpu")
    state = _sample_g3_state(6)

    # Always-available Python arena bots
    for key in ("arena:hivemind", "arena:wafflenn", "arena:random", "arena:pass"):
        orders = disp.decide(key, state)
        _validate_orders(orders, state)

    # C++ arena bots when compiled bots_bridge is available (WSL/Linux)
    from galcon_bot_arena.bots.cpp import HAS_CPP_BOTS

    if HAS_CPP_BOTS:
        for key in ("arena:waffleopt", "arena:counter", "arena:sparkyn", "arena:pressure"):
            orders = disp.decide(key, state)
            _validate_orders(orders, state)

    # MiniZero Entity Transformer (raw + MCTS) if checkpoint is present
    if Path(disp.mz_model).is_file():
        for key in ("mz_raw", "mz_mcts"):
            t0 = time.perf_counter()
            orders = disp.decide(key, state)
            ms = (time.perf_counter() - t0) * 1000.0
            _validate_orders(orders, state)
            assert len(orders) <= 1
            print(f"  {key}: {orders} ({ms:.1f} ms)")

    # AClaybrook Gen 6.5 (pure + search) if repo is present
    if (Path(disp.aclaybrook_root) / "checkpoints" / "galcon_gen6_pure.pt").is_file():
        for key in ("gen6_pure", "gen6_search"):
            t0 = time.perf_counter()
            orders = disp.decide(key, state)
            ms = (time.perf_counter() - t0) * 1000.0
            _validate_orders(orders, state)
            print(f"  {key}: {len(orders)} orders ({ms:.1f} ms)")


def test_sqlite_tcp_worker_relay_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "local.sqlite"
    disp = G3BotDispatcher(mz_sims=8, device="cpu")

    # Pick an ephemeral free port
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    worker_th = threading.Thread(
        target=run_tcp_worker,
        args=("127.0.0.1", port, disp),
        daemon=True,
    )
    worker_th.start()

    stop_ev = threading.Event()
    relay_th = threading.Thread(
        target=run_sqlite_relay,
        args=(db_path, "127.0.0.1", port),
        kwargs={"poll_s": 0.005, "stop_event": stop_ev},
        daemon=True,
    )
    relay_th.start()

    # Wait for relay to initialize tables and heartbeat
    deadline = time.time() + 10.0
    while time.time() < deadline and not db_path.exists():
        time.sleep(0.02)
    assert db_path.exists()

    conn = _open_db(db_path)
    try:
        state = _sample_g3_state(6)
        bots_to_test = ["arena:hivemind"]
        if Path(disp.mz_model).is_file():
            bots_to_test.append("mz_mcts")
        if (Path(disp.aclaybrook_root) / "checkpoints" / "galcon_gen6_pure.pt").is_file():
            bots_to_test.append("gen6_pure")

        for idx, bot_key in enumerate(bots_to_test, start=1):
            req_id = 1000 + idx
            conn.execute(
                "INSERT INTO bridge_req(id, bot, side, t, state_json, status, created_ms) VALUES(?, ?, 0, 2.5, ?, 'pending', 1000)",
                (req_id, bot_key, json.dumps(state)),
            )
            row = None
            t_wait = time.time() + 10.0
            while time.time() < t_wait:
                row = conn.execute(
                    "SELECT orders_json, err, ms FROM bridge_resp WHERE req_id=?",
                    (req_id,),
                ).fetchone()
                if row is not None:
                    break
                time.sleep(0.01)
            assert row is not None, f"Timed out waiting for bridge_resp on {bot_key}"
            orders_json, err_msg, ms = row
            assert err_msg == "", f"Bridge error on {bot_key}: {err_msg}"
            orders = json.loads(orders_json)
            _validate_orders(orders, state)
            print(f"  roundtrip {bot_key}: {len(orders)} orders in {ms:.1f} ms")
    finally:
        conn.close()
        stop_ev.set()
        relay_th.join(timeout=3.0)


def test_dispatcher_mirror_match_isolates_seats() -> None:
    """Two seats running the same stateful bot (e.g. wafflenn vs wafflenn) must not share mirror state."""
    disp = G3BotDispatcher(mz_sims=8, device="cpu")
    st_blue = _sample_g3_state(6)
    st_blue["me"] = 2  # Blue owns planet 10 at x=-70 (left -> mirror=False)
    st_blue["_side"] = 1

    # Same board from Red's perspective: swap ownRel 1 <-> 2
    st_red = _sample_g3_state(6)
    st_red["me"] = 3  # Red owns planet 11 at x=+70 (right -> mirror=True)
    st_red["_side"] = 0
    st_red["p"] = [
        [row[0], (2 if row[1] == 1 else (1 if row[1] == 2 else 0)), *row[2:]]
        for row in st_red["p"]
    ]
    st_red["f"] = [
        [row[0], (2 if row[1] == 1 else (1 if row[1] == 2 else 0)), *row[2:]]
        for row in st_red["f"]
    ]

    orders_b = disp.decide("arena:wafflenn", st_blue)
    orders_r = disp.decide("arena:wafflenn", st_red)
    _validate_orders(orders_b, st_blue)
    _validate_orders(orders_r, st_red)

    # Distinct bot instances per seat with opposite latched mirrors (and shared model weights)
    _, bot_b = disp._get_bot("arena:wafflenn", seat=1)
    _, bot_r = disp._get_bot("arena:wafflenn", seat=0)
    assert bot_b is not bot_r
    assert bot_b._model is bot_r._model
    assert list(bot_b._mirror_cache.values()) == [False]
    assert list(bot_r._mirror_cache.values()) == [True]
