"""Tests for exporting Galcon Playtest (nnarcade) replays from local.sqlite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from galcon_bot_arena.g3_bridge.export_replays import (
    export_g3_replays_html,
    load_g3_recordings,
    reconstruct_20hz_replay,
)


def _sample_recording(*, surrendered: str = "", with_fid: bool = True, seed: int = 12345) -> dict:
    # 4-planet simple board: blue home (0), red home (1), two neutrals (2, 3)
    start = [
        [100.0, 180.0, 100.0, 100.0, 0.0],
        [442.0, 180.0, 100.0, 100.0, 1.0],
        [220.0, 120.0, 60.0, 20.0, -1.0],
        [322.0, 240.0, 60.0, 20.0, -1.0],
    ]
    ev_send_b = [0.25, 0.0, 0.0, 0.0, 2.0, 50.0]
    ev_redir_b = [0.60, 0.0, 1.0, -1.0, 3.0, 50.0]
    ev_send_r = [0.30, 1.0, 0.0, 1.0, 3.0, 50.0]
    if with_fid:
        ev_send_b.append(101.0)
        ev_redir_b.append(101.0)
        ev_send_r.append(102.0)

    return {
        "v": 2 if with_fid else 1,
        "maps": "sym",
        "nplanets": 4,
        "limit_min": 3,
        "show_ships": True,
        "w": 542.0,
        "h": 361.0,
        "start": start,
        "events": [ev_send_b, ev_send_r, ev_redir_b],
        "snaps": [],
        "result": "human",
        "timed_out": False,
        "seconds": 3.0,
        "prod": [160, 100],
        "opponent": "waffle",
        "blue": "you",
        "blue_name": "Evan",
        "red_name": "WAFFLE",
        "watch": False,
        "seed": seed,
        "g3r": True,
        "surrendered": surrendered,
    }


def _make_test_db(tmp_path: Path) -> Path:
    db = tmp_path / "local.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE saved_replays (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            saved_at_ms INTEGER,
            blue TEXT,
            red TEXT,
            result TEXT,
            surrendered TEXT,
            seconds REAL,
            seed INTEGER,
            maps TEXT,
            nplanets INTEGER,
            data TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE nn_recordings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            result TEXT,
            seconds REAL,
            maps TEXT,
            nplanets INTEGER,
            data TEXT
        )
        """
    )
    rec_saved = _sample_recording(surrendered="red", with_fid=True, seed=4242)
    conn.execute(
        """
        INSERT INTO saved_replays
            (saved_at_ms, blue, red, result, surrendered, seconds, seed, maps, nplanets, data)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (1700000000, "you", "waffle", "human", "red", 3.0, 4242, "sym", 4, json.dumps(rec_saved)),
    )
    rec_auto = _sample_recording(surrendered="", with_fid=False, seed=0)
    conn.execute(
        """
        INSERT INTO nn_recordings (result, seconds, maps, nplanets, data)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("human", 3.0, "sym", 4, json.dumps(rec_auto)),
    )
    conn.commit()
    conn.close()
    return db


def test_load_reconstruct_and_export_g3_replays(tmp_path: Path) -> None:
    db = _make_test_db(tmp_path)

    saved_rows = load_g3_recordings(db, source="saved")
    assert len(saved_rows) == 1
    assert saved_rows[0].seed == 4242
    assert saved_rows[0].surrendered == "red"

    all_rows = load_g3_recordings(db, source="all")
    assert len(all_rows) == 2

    replay = reconstruct_20hz_replay(saved_rows[0].data, row_id=saved_rows[0].row_id, source="saved")
    assert replay["winner"] == 1
    assert replay["p1_name"] == "Evan"
    assert replay["p2_name"] == "WAFFLE"
    assert "surrendered" in replay["subtitle"].lower()
    assert replay["sends"] == [1, 1]
    assert replay["redirects"][0] == 1
    assert len(replay["planets"]) == 4
    assert len(replay["frames"]) > 10
    # Final frame after red surrender should have no red-owned planets (owner == 2)
    final_owners = [p[0] for p in replay["frames"][-1]["p"]]
    assert 2 not in final_owners

    # Also verify V1 recording without fleet IDs reconstructs cleanly
    auto_rows = load_g3_recordings(db, source="auto")
    auto_replay = reconstruct_20hz_replay(auto_rows[0].data, row_id=auto_rows[0].row_id, source="auto")
    assert auto_replay["sends"] == [1, 1]
    assert auto_replay["redirects"][0] == 1

    out_html = tmp_path / "exported.html"
    path, count = export_g3_replays_html(db, out_html, source="all")
    assert path == out_html
    assert count == 2
    html = out_html.read_text(encoding="utf-8")
    assert "Evan" in html
    assert "WAFFLE" in html
    assert "/*__REPLAY_DATA__*/[]" not in html
