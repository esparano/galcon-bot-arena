"""Export Galcon Playtest (g3_mod/nnarcade) replays from local.sqlite to 20 Hz HTML5.

Reads replays saved via the in-game SAVE REPLAY button (``saved_replays``) or
auto-recorded human matches (``nn_recordings``) in ``g3_mod/nnarcade/local.sqlite``,
reconstructs smooth 20 Hz multi-ship gameplay via ``GalconSim``, and renders them
using the official ``galcon_bot_arena.replay.render_replay_html`` viewer.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from galcon_bot_arena.replay.replay_viewer import (
    _sim_compact_snapshot,
    collect_substep_hits,
    find_g2_data_dir,
    render_replay_html,
    snapshot_pre_substep_fleets,
)
from galcon_bot_arena.sim import (
    DEFAULT_FLEET_SPEED,
    GalconSim,
    HAS_FAST_SIM_CPP,
    Planet,
    RedirOrder,
    SendOrder,
    g3_planet_radius,
    planet_radius_from_production,
    step_physics_cpp,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "g3_mod" / "nnarcade" / "local.sqlite"
DEFAULT_OUT_HTML = REPO_ROOT / "replays" / "g3_saved_replays.html"

SUBSTEPS_PER_TICK = 5
TICK_DT = 0.25
SUB_DT = TICK_DT / SUBSTEPS_PER_TICK  # 0.05s = 20 Hz


@dataclass
class G3ReplayRow:
    row_id: int
    source: str  # "saved" or "auto"
    saved_at_ms: int
    blue: str
    red: str
    result: str
    surrendered: str
    seconds: float
    seed: int
    maps: str
    nplanets: int
    data: Dict[str, Any]


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    )
    return cur.fetchone() is not None


def _parse_row_data(raw_json: str) -> Dict[str, Any]:
    if not raw_json:
        return {}
    return json.loads(raw_json)


def load_g3_recordings(
    db_path: Path | str = DEFAULT_DB_PATH,
    source: str = "saved",
    ids: Optional[Sequence[int]] = None,
    latest: Optional[int] = None,
) -> List[G3ReplayRow]:
    """Load recorded matches from ``local.sqlite`` (``saved_replays`` and/or ``nn_recordings``)."""
    db = Path(db_path)
    if not db.exists():
        raise FileNotFoundError(f"SQLite database not found: {db}")

    id_set = {int(x) for x in ids} if ids else None
    rows: List[G3ReplayRow] = []

    conn = sqlite3.connect(str(db))
    try:
        if source in ("saved", "all") and _table_exists(conn, "saved_replays"):
            cur = conn.execute(
                """
                SELECT id, saved_at_ms, blue, red, result, surrendered, seconds, seed, maps, nplanets, data
                FROM saved_replays
                ORDER BY id DESC
                """
            )
            for r in cur.fetchall():
                rid = int(r[0])
                if id_set is not None and rid not in id_set:
                    continue
                data = _parse_row_data(r[10])
                rows.append(
                    G3ReplayRow(
                        row_id=rid,
                        source="saved",
                        saved_at_ms=int(r[1] or 0),
                        blue=str(r[2] or data.get("blue") or "you"),
                        red=str(r[3] or data.get("opponent") or "net"),
                        result=str(r[4] or data.get("result") or ""),
                        surrendered=str(r[5] or data.get("surrendered") or ""),
                        seconds=float(r[6] or data.get("seconds") or 0.0),
                        seed=int(r[7] if r[7] is not None else data.get("seed", 0)),
                        maps=str(r[8] or data.get("maps") or "sym"),
                        nplanets=int(r[9] or data.get("nplanets") or len(data.get("start", []))),
                        data=data,
                    )
                )

        if source in ("auto", "all") and _table_exists(conn, "nn_recordings"):
            cur = conn.execute(
                """
                SELECT id, result, seconds, maps, nplanets, data
                FROM nn_recordings
                ORDER BY id DESC
                """
            )
            for r in cur.fetchall():
                rid = int(r[0])
                if id_set is not None and rid not in id_set:
                    continue
                data = _parse_row_data(r[5])
                rows.append(
                    G3ReplayRow(
                        row_id=rid,
                        source="auto",
                        saved_at_ms=0,
                        blue=str(data.get("blue") or "you"),
                        red=str(data.get("opponent") or "net"),
                        result=str(r[1] or data.get("result") or ""),
                        surrendered=str(data.get("surrendered") or ""),
                        seconds=float(r[2] or data.get("seconds") or 0.0),
                        seed=int(data.get("seed") or 0),
                        maps=str(r[3] or data.get("maps") or "sym"),
                        nplanets=int(r[4] or data.get("nplanets") or len(data.get("start", []))),
                        data=data,
                    )
                )
    finally:
        conn.close()

    if latest is not None and latest > 0:
        rows = rows[: int(latest)]
    return rows


def _side_to_owner(side: float) -> int:
    s = int(round(float(side)))
    if s == 0:
        return 1
    if s == 1:
        return 2
    return 0


def _pick_fallback_fleet(
    sim: GalconSim,
    owner: int,
    target_idx: int,
    ships: float,
) -> Optional[int]:
    """Find the best matching alive fleet when an older V1 recording lacks fleet IDs."""
    best_fid: Optional[int] = None
    best_err = float("inf")
    for fid, fl in sim.fleets.items():
        if fl.owner != owner or fl.target == target_idx:
            continue
        err = abs(float(fl.ships) - float(ships))
        if err < best_err:
            best_err = err
            best_fid = int(fid)
    return best_fid


def reconstruct_20hz_replay(
    rec: Dict[str, Any],
    *,
    row_id: int = 0,
    source: str = "saved",
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """Reconstruct a 20 Hz multi-ship replay dict from a G3 ``nnarcade`` Recording JSON."""
    start = rec.get("start") or []
    if not start:
        raise ValueError("Recording has empty 'start' planet list")

    w = float(rec.get("w") or 542.0)
    h = float(rec.get("h") or 361.0)
    use_g3r = bool(rec.get("g3r", True))

    planets: List[Planet] = []
    for idx, p in enumerate(start):
        px, py, prod, ships, side = float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        rad = g3_planet_radius(prod) if use_g3r else planet_radius_from_production(prod)
        planets.append(
            Planet(
                id=idx,
                x=px,
                y=py,
                radius=float(rad),
                production=prod,
                ships=ships,
                owner=_side_to_owner(side),
            )
        )

    events = rec.get("events") or []
    rec_seconds = float(rec.get("seconds") or 0.0)
    max_ev_t = max((float(ev[0]) for ev in events), default=0.0)
    snaps = rec.get("snaps") or []
    max_snap_t = max((float(s.get("t", 0.0)) for s in snaps), default=0.0)
    total_seconds = max(rec_seconds, max_ev_t, max_snap_t, SUB_DT)
    total_substeps = max(1, int(math.ceil(total_seconds / SUB_DT)))

    # Group events by 20 Hz substep index
    events_by_sub: Dict[int, List[List[float]]] = {}
    for ev in events:
        if len(ev) < 6:
            continue
        t_ev = max(0.0, float(ev[0]))
        s_idx = min(total_substeps - 1, int(round(t_ev / SUB_DT)))
        events_by_sub.setdefault(s_idx, []).append(ev)

    sim = GalconSim(
        planets,
        [],
        width=w,
        height=h,
        fleet_speed=DEFAULT_FLEET_SPEED,
        tick_dt=TICK_DT,
        max_ticks=max(1, int(math.ceil(total_substeps / SUBSTEPS_PER_TICK)) + 4),
        allow_redirect=True,
        physics_substeps=SUBSTEPS_PER_TICK,
        use_cpp=True,
    )

    ox, oy = w * 0.5, h * 0.5
    planet_ids = sorted(sim.planets.keys())
    pid_to_idx = {pid: idx for idx, pid in enumerate(planet_ids)}
    planets_static = [
        [
            int(pid),
            round(float(sim.planets[pid].x - ox), 2),
            round(float(sim.planets[pid].y - oy), 2),
            int(round(float(sim.planets[pid].production))),
            round(float(sim.planets[pid].radius), 2),
        ]
        for pid in planet_ids
    ]

    sub_step_dist = float(DEFAULT_FLEET_SPEED) * SUB_DT
    frames: List[Dict[str, Any]] = [
        _sim_compact_snapshot(
            sim,
            planet_ids,
            pid_to_idx,
            ox,
            oy,
            step_idx=0,
            sub_idx=0,
            t_sec=0.0,
            act_rec=None,
            hits=None,
        )
    ]

    sends = {1: 0, 2: 0}
    redirects = {1: 0, 2: 0}
    max_units = 0
    g3_to_sim_fid: Dict[int, int] = {}

    for sub in range(total_substeps):
        evs = events_by_sub.get(sub)
        act_rec: Optional[List[int]] = None
        all_sends: List[List[int]] = []
        redir_recs: List[List[int]] = []

        if evs:
            for ev in evs:
                owner = _side_to_owner(ev[1])
                if owner not in (1, 2):
                    continue
                kind = int(round(float(ev[2])))
                src_idx = int(round(float(ev[3])))
                tgt_idx = int(round(float(ev[4])))
                ev_ships = float(ev[5])
                g3_fid = int(round(float(ev[6]))) if len(ev) >= 7 else -1

                if kind == 0:
                    src_p = sim.planets.get(src_idx)
                    dst_p = sim.planets.get(tgt_idx)
                    if src_p is None or dst_p is None or src_p.owner != owner or src_idx == tgt_idx:
                        continue
                    avail = max(float(src_p.ships), 1e-6)
                    pct = max(1, min(100, int(round(100.0 * ev_ships / avail))))
                    before_fids = set(sim.fleets.keys())
                    sim.apply_orders({owner: [SendOrder(src_id=src_idx, dst_id=tgt_idx, percent=pct)]})
                    new_fids = set(sim.fleets.keys()) - before_fids
                    if g3_fid >= 0 and new_fids:
                        g3_to_sim_fid[g3_fid] = max(new_fids)
                    sends[owner] += 1
                    if act_rec is None:
                        act_rec = [owner, src_idx, tgt_idx]
                    all_sends.append([owner, src_idx, tgt_idx, pct])
                elif kind == 1:
                    dst_p = sim.planets.get(tgt_idx)
                    if dst_p is None:
                        continue
                    sim_fid: Optional[int] = None
                    if g3_fid >= 0 and g3_fid in g3_to_sim_fid and g3_to_sim_fid[g3_fid] in sim.fleets:
                        sim_fid = g3_to_sim_fid[g3_fid]
                    if sim_fid is None:
                        sim_fid = _pick_fallback_fleet(sim, owner, tgt_idx, ev_ships)
                    if sim_fid is None:
                        continue
                    fl = sim.fleets.get(sim_fid)
                    if fl is None or fl.owner != owner or fl.target == tgt_idx:
                        continue
                    old_idx = int(pid_to_idx.get(fl.target, fl.target))
                    redir_recs.append([
                        owner,
                        int(fl.id),
                        int(round(float(fl.x - ox) * 10)),
                        int(round(float(fl.y - oy) * 10)),
                        old_idx,
                        tgt_idx,
                        int(round(float(fl.ships) * 10)),
                    ])
                    sim.apply_orders({owner: [RedirOrder(fleet_id=sim_fid, dst_id=tgt_idx)]})
                    redirects[owner] += 1

        before_owners = {pid: int(sim.planets[pid].owner) for pid in planet_ids}
        before_fleets = snapshot_pre_substep_fleets(list(sim.fleets.values()), sim.planets)

        sim.tick_dt = SUB_DT
        sim.physics_substeps = 1
        if sim.use_cpp and HAS_FAST_SIM_CPP:
            step_physics_cpp(sim)
        else:
            sim._step_physics_python()

        hits = collect_substep_hits(
            before_owners,
            before_fleets,
            sim.fleets,
            sim.planets,
            sub_step_dist,
            ox=ox,
            oy=oy,
        )

        step_idx = (sub // SUBSTEPS_PER_TICK) + 1
        sub_in_tick = (sub % SUBSTEPS_PER_TICK) + 1
        t_sec = (sub + 1) * SUB_DT
        snap = _sim_compact_snapshot(
            sim,
            planet_ids,
            pid_to_idx,
            ox,
            oy,
            step_idx=step_idx,
            sub_idx=sub_in_tick,
            t_sec=t_sec,
            act_rec=act_rec,
            hits=hits if hits else None,
            all_sends=all_sends if all_sends else None,
            redir_recs=redir_recs if redir_recs else None,
        )
        max_units = max(max_units, snap["u"])
        frames.append(snap)

    surrendered = str(rec.get("surrendered") or "").lower()
    if surrendered in ("blue", "red"):
        loser = 1 if surrendered == "blue" else 2
        winner_owner = 2 if loser == 1 else 1
        for p in sim.planets.values():
            if p.owner == loser:
                p.owner = winner_owner
        for fid in [fid for fid, fl in sim.fleets.items() if fl.owner == loser]:
            del sim.fleets[fid]
        final_step = (total_substeps // SUBSTEPS_PER_TICK) + 1
        snap = _sim_compact_snapshot(
            sim,
            planet_ids,
            pid_to_idx,
            ox,
            oy,
            step_idx=final_step,
            sub_idx=1,
            t_sec=total_substeps * SUB_DT + SUB_DT,
            act_rec=None,
            hits=None,
        )
        max_units = max(max_units, snap["u"])
        frames.append(snap)

    result_str = str(rec.get("result") or "").lower()
    if result_str == "human":
        winner_norm = 1
    elif result_str == "net":
        winner_norm = 2
    elif result_str == "draw":
        winner_norm = 0
    else:
        w_sim = sim.winner()
        winner_norm = int(w_sim) if w_sim in (1, 2) else -1

    p1_name = str(rec.get("blue_name") or rec.get("blue") or "You")
    p2_name = str(rec.get("red_name") or rec.get("opponent") or "Bot")
    seed = int(rec.get("seed") or 0)
    maps = str(rec.get("maps") or "sym")
    nplanets = int(rec.get("nplanets") or len(planets))

    tags: List[str] = [f"{nplanets}p {maps}"]
    if seed:
        tags.append(f"seed {seed}")
    tags.append(f"{total_seconds:.1f}s")
    if surrendered == "red":
        tags.append(f"{p2_name} surrendered")
    elif surrendered == "blue":
        tags.append(f"{p1_name} surrendered")
    elif rec.get("timed_out"):
        tags.append("time up")
    elif result_str == "in_progress":
        tags.append("mid-match save")

    id_tag = f"#{row_id} " if row_id > 0 else ""
    title = f"{id_tag}{p1_name} vs {p2_name}"
    if seed:
        title += f" (seed {seed})"

    return {
        "title": title,
        "subtitle": " · ".join(tags),
        "category": category or ("Saved G3 Replays" if source == "saved" else "Auto G3 Recordings"),
        "map_seed": seed,
        "p1_name": p1_name,
        "p2_name": p2_name,
        "p1": p1_name,
        "p2": p2_name,
        "seed": seed,
        "winner": winner_norm,
        "steps": int(math.ceil(total_substeps / SUBSTEPS_PER_TICK)),
        "grid_max_x": float(ox),
        "grid_max_y": float(oy),
        "grid_square_size": 1.0,
        "tick_seconds": float(TICK_DT),
        "sub_dt": float(SUB_DT),
        "substeps": int(SUBSTEPS_PER_TICK),
        "sends": [sends[1], sends[2]],
        "redirects": [redirects[1], redirects[2]],
        "max_units": int(max_units),
        "planets": planets_static,
        "frames": frames,
    }


def export_g3_replays_html(
    db_path: Path | str = DEFAULT_DB_PATH,
    out_html: Path | str = DEFAULT_OUT_HTML,
    *,
    source: str = "saved",
    ids: Optional[Sequence[int]] = None,
    latest: Optional[int] = None,
    title: Optional[str] = None,
) -> Tuple[Path, int]:
    """Export matching G3 recordings from ``local.sqlite`` into a standalone 20 Hz HTML5 viewer."""
    rows = load_g3_recordings(db_path=db_path, source=source, ids=ids, latest=latest)
    if not rows:
        return Path(out_html), 0

    replays = [
        reconstruct_20hz_replay(
            row.data,
            row_id=row.row_id,
            source=row.source,
        )
        for row in rows
    ]
    g2_dir = find_g2_data_dir()
    html = render_replay_html(
        replays,
        g2_data_dir=g2_dir,
    )
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path, len(replays)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export Galcon Playtest (nnarcade) replays from local.sqlite to 20 Hz HTML5."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to nnarcade local.sqlite (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--source",
        choices=("saved", "auto", "all"),
        default="saved",
        help="Which table to export: 'saved' (SAVE REPLAY button), 'auto' (nn_recordings), or 'all'.",
    )
    parser.add_argument(
        "--id",
        type=str,
        default="",
        help="Comma-separated replay IDs to export (e.g. 1,2,5).",
    )
    parser.add_argument(
        "--latest",
        type=int,
        default=None,
        help="Export only the newest N replays.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_HTML,
        help=f"Output HTML file path (default: {DEFAULT_OUT_HTML})",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List replays in the database without exporting.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the exported HTML file in the default browser.",
    )
    args = parser.parse_args(argv)

    ids = [int(x.strip()) for x in args.id.split(",") if x.strip()] if args.id else None

    if args.list:
        rows = load_g3_recordings(db_path=args.db, source=args.source, ids=ids, latest=args.latest)
        if not rows:
            print(f"No replays found in {args.db} (source={args.source}).")
            return 0
        for row in rows:
            surr = f" [surrendered={row.surrendered}]" if row.surrendered else ""
            print(
                f"[{row.source} #{row.row_id}] {row.blue} vs {row.red} | "
                f"result={row.result}{surr} | {row.seconds:.1f}s | "
                f"{row.nplanets}p {row.maps} | seed={row.seed}"
            )
        return 0

    out_path, count = export_g3_replays_html(
        db_path=args.db,
        out_html=args.out,
        source=args.source,
        ids=ids,
        latest=args.latest,
    )
    if count == 0:
        print(
            f"No replays found in {args.db} (source={args.source}). "
            "Click SAVE REPLAY in Galcon Playtest, or pass --source auto to export auto-recorded games."
        )
        return 1

    print(f"Exported {count} replay(s) to {out_path}")
    if args.open:
        webbrowser.open(out_path.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
