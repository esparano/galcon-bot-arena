"""Unit tests for native Galcon 3 .replay.gz reader, writer, and HTML5/SQLite converters."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.replay import (
    G3_REPLAY_FPS,
    G3_REPLAY_VERSION,
    export_nnarcade_sqlite_to_g3_replay_gz,
    load_g3_replay_gz,
    record_sim_match_g3_replay_gz,
    render_g3_replay_gz_to_20hz,
    render_replay_html,
    write_g3_replay_gz,
)
from galcon_bot_arena.sim import G3_STANDARD, GalconSim, g3_calculate_bounds, generate_galcon_map


def test_record_load_and_render_g3_replay_gz(tmp_path: Path):
    mw, mh = g3_calculate_bounds(12)
    planets = generate_galcon_map(
        seed=4242,
        num_planets=12,
        width=mw,
        height=mh,
        rules_profile=G3_STANDARD,
    )
    sim = GalconSim(
        planets,
        width=mw,
        height=mh,
        max_ticks=240,
        rules_profile=G3_STANDARD,
        allow_redirect=True,
    )
    bot1 = make_bot("waffle")
    bot2 = make_bot("sparky")

    out_gz = tmp_path / "match.replay.gz"
    rec, winner = record_sim_match_g3_replay_gz(
        sim,
        bot1,
        bot2,
        out_path=out_gz,
        p1_name="Waffle",
        p2_name="Sparky",
        seed=4242,
        trace_fn=lambda s, p, ords: {"tk": s.tick, "p": p, "n": len(ords)} if s.tick == 0 else None,
    )

    assert out_gz.is_file()
    raw = out_gz.read_bytes()
    assert raw[:2] == b"\x1f\x8b", "expected gzip magic bytes"
    assert len(raw) < 30_000, f"expected compact event-only replay, got {len(raw)} bytes"

    loaded = load_g3_replay_gz(out_gz)
    assert loaded.version == G3_REPLAY_VERSION
    assert loaded.fps == G3_REPLAY_FPS
    assert loaded.player_names == {2: "Waffle", 3: "Sparky"}
    assert loaded.header["seed"] == 4242
    assert len(loaded.traces) == 2

    verbs = {ev[1] for ev in loaded.events}
    assert {"log", "replay", "create", "send", "land", "end"}.issubset(verbs)
    assert loaded.events[-1][1] == "end"

    # Also verify uncompressed plain JSONL round-trip
    out_plain = tmp_path / "match.replay"
    write_g3_replay_gz(rec.events, out_plain, compress=False)
    loaded_plain = load_g3_replay_gz(out_plain)
    assert len(loaded_plain.events) == len(loaded.events)

    # Render back to 20 Hz HTML5 viewer dict + HTML
    rep_20hz = render_g3_replay_gz_to_20hz(out_gz)
    assert rep_20hz["p1_name"] == "Waffle"
    assert rep_20hz["p2_name"] == "Sparky"
    assert len(rep_20hz["planets"]) == 12
    assert len(rep_20hz["frames"]) > 20
    assert len(rep_20hz["traces"]) == 2
    if winner in (1, 2):
        assert rep_20hz["winner"] == winner

    html = render_replay_html([rep_20hz])
    assert "<canvas" in html and "Waffle" in html and "Sparky" in html


def test_export_nnarcade_sqlite_to_g3_replay_gz(tmp_path: Path):
    db_path = tmp_path / "local.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE nn_recordings (id INTEGER PRIMARY KEY, data TEXT)")
    sample = {
        "v": 1,
        "w": 576.0,
        "h": 324.0,
        "blue_name": "Evan",
        "red_name": "gz 0.9 ponder",
        "seed": 7777,
        "g3r": True,
        "seconds": 12.0,
        "start": [
            [100.0, 162.0, 100.0, 100.0, 0],
            [476.0, 162.0, 100.0, 100.0, 1],
            [288.0, 162.0, 50.0, 10.0, -1],
        ],
        "events": [
            [0.5, 0, 0, 0, 2, 50.0],
            [0.5, 1, 0, 1, 2, 50.0],
        ],
    }
    conn.execute("INSERT INTO nn_recordings (id, data) VALUES (1, ?)", (json.dumps(sample),))
    conn.commit()
    conn.close()

    out_files = export_nnarcade_sqlite_to_g3_replay_gz(db_path, tmp_path / "exported")
    assert len(out_files) == 1
    loaded = load_g3_replay_gz(out_files[0])
    assert loaded.player_names == {2: "Evan", 3: "gz 0.9 ponder"}
    assert loaded.header["seed"] == 7777
    send_events = [ev for ev in loaded.events if ev[1] == "send"]
    assert len(send_events) == 2

    rep_20hz = render_g3_replay_gz_to_20hz(out_files[0])
    assert len(rep_20hz["planets"]) == 3
    assert len(rep_20hz["frames"]) > 10
