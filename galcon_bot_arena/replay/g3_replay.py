"""Galcon 3 native ``.replay.gz`` reader, writer, recorder, and HTML5/SQLite converters.

Follows the official Galcon 3 recording specification (``philhassey/galconai`` ``REPLAY.md``,
format ``v=1``, 60 fps gzipped JSON lines).  Recordings written by this module open directly
in Galcon Playtest (Settings -> Dev Mode -> Open replay) and ``galconai/sim/replay``, and
can also be rendered back into our shareable 20 Hz HTML5 viewer via
``render_g3_replay_gz_to_20hz``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from galcon_bot_arena.sim import (
    DEFAULT_FLEET_SPEED,
    DEFAULT_PHYSICS_SUBSTEPS,
    DEFAULT_TICK_DT,
    G3_STANDARD,
    HAS_FAST_SIM_CPP,
    Fleet,
    GalconSim,
    Order,
    Planet,
    RedirOrder,
    SendOrder,
    physical_ship_count_g3,
    step_physics_cpp,
)

from .replay_viewer import (
    _sim_compact_snapshot,
    collect_substep_hits,
    snapshot_pre_substep_fleets,
)

G3_REPLAY_VERSION = 1
G3_REPLAY_FPS = 60

# Standard Galcon 3 item types
_TYPE_TEAM = 1
_TYPE_USER = 2
_TYPE_PLANET = 4
_TYPE_FLEET = 8

# Default user colors (0xRRGGBB integers matching REPLAY.md)
_COLOR_NEUTRAL = 0x555555  # 5592405
_COLOR_BLUE = 0x3380FF     # 3375359
_COLOR_RED = 0xFF4D33      # 16731443


def _r3(val: float) -> float:
    """Round float to 3 decimal places as required by REPLAY.md."""
    v = round(float(val), 3)
    return 0.0 if v == 0.0 else v


def _make_guid(seed: int, p1_name: str, p2_name: str) -> str:
    h = hashlib.sha256(f"{seed}:{p1_name}:{p2_name}".encode("utf-8")).hexdigest()
    return h[:16]


@dataclass
class G3Replay:
    """Parsed Galcon 3 ``.replay.gz`` recording."""

    events: List[List[Any]]
    log: Optional[Dict[str, Any]] = None
    header: Dict[str, Any] = field(default_factory=lambda: {"v": G3_REPLAY_VERSION, "fps": G3_REPLAY_FPS})
    seats: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    traces: List[Tuple[int, Dict[str, Any]]] = field(default_factory=list)

    @property
    def fps(self) -> int:
        return int(self.header.get("fps", G3_REPLAY_FPS))

    @property
    def version(self) -> int:
        return int(self.header.get("v", G3_REPLAY_VERSION))

    @property
    def player_names(self) -> Dict[int, str]:
        out: Dict[int, str] = {}
        if isinstance(self.log, dict):
            for entry in self.log.get("Players", []) or []:
                if isinstance(entry, dict) and "ItemID" in entry and "Name" in entry:
                    out[int(entry["ItemID"])] = str(entry["Name"])
        return out

    @property
    def duration_seconds(self) -> float:
        if not self.events:
            return 0.0
        return float(self.events[-1][0]) / max(1, self.fps)


def write_g3_replay_gz(
    events: Sequence[Sequence[Any]],
    path: Union[str, Path],
    *,
    compress: bool = True,
) -> Path:
    """Write ``[frame, verb, ...]`` lines to a ``.replay.gz`` (or plain JSONL) file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(list(ev), separators=(",", ":")) for ev in events]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    if compress:
        with gzip.open(out_path, "wb", compresslevel=6) as fh:
            fh.write(payload)
    else:
        out_path.write_bytes(payload)
    return out_path


def load_g3_replay_gz(path: Union[str, Path]) -> G3Replay:
    """Load a Galcon 3 recording (gzipped ``.replay.gz`` or uncompressed JSONL)."""
    raw = Path(path).read_bytes()
    if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
        raw = gzip.decompress(raw)

    events: List[List[Any]] = []
    log_obj: Optional[Dict[str, Any]] = None
    header_obj: Dict[str, Any] = {"v": G3_REPLAY_VERSION, "fps": G3_REPLAY_FPS}
    seats: Dict[int, Dict[str, Any]] = {}
    traces: List[Tuple[int, Dict[str, Any]]] = []

    last_frame = -1
    for line_no, raw_line in enumerate(raw.splitlines(), start=1):
        text = raw_line.strip()
        if not text:
            continue
        arr = json.loads(text)
        if not isinstance(arr, list) or len(arr) < 2:
            raise ValueError(f"line {line_no}: expected [frame, verb, ...]")
        frame = int(arr[0])
        verb = str(arr[1])
        if frame < last_frame:
            raise ValueError(f"line {line_no}: frame {frame} went backwards (last {last_frame})")
        last_frame = frame

        if verb == "replay" and len(arr) >= 3 and isinstance(arr[2], dict):
            ver = int(arr[2].get("v", 1))
            if ver > G3_REPLAY_VERSION:
                raise ValueError(f"line {line_no}: unsupported replay version {ver} > {G3_REPLAY_VERSION}")
            header_obj = dict(arr[2])
        elif verb == "log" and len(arr) >= 3 and isinstance(arr[2], dict):
            if log_obj is None:
                log_obj = dict(arr[2])
        elif verb == "seats" and len(arr) >= 3 and isinstance(arr[2], dict):
            for k, v in arr[2].items():
                if isinstance(v, dict):
                    seats[int(k)] = dict(v)
        elif verb == "trace" and len(arr) >= 3 and isinstance(arr[2], dict):
            traces.append((frame, dict(arr[2])))

        events.append(arr)

    return G3Replay(
        events=events,
        log=log_obj,
        header=header_obj,
        seats=seats,
        traces=traces,
    )


def _step_one_substep(sim: GalconSim, sub_dt: float) -> None:
    """Advance ``GalconSim`` by a single physics substep without issuing new orders."""
    saved_dt = sim.tick_dt
    saved_sub = sim.physics_substeps
    sim.tick_dt = float(sub_dt)
    sim.physics_substeps = 1
    try:
        if getattr(sim, "use_cpp", True) and HAS_FAST_SIM_CPP:
            step_physics_cpp(sim)
        else:
            sim._step_physics_python()
    finally:
        sim.tick_dt = saved_dt
        sim.physics_substeps = saved_sub


def record_sim_match_g3_replay_gz(
    sim: GalconSim,
    bot1: Any,
    bot2: Any,
    out_path: Optional[Union[str, Path]] = None,
    *,
    p1_name: str = "Player 1",
    p2_name: str = "Player 2",
    seed: int = 0,
    room: str = "galcon-bot-arena",
    substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
    compress: bool = True,
    extra_header: Optional[Dict[str, Any]] = None,
    trace_fn: Optional[Callable[[GalconSim, int, List[Order]], Optional[Dict[str, Any]]]] = None,
) -> Tuple[G3Replay, int]:
    """Run a ``GalconSim`` match and record it as a native Galcon 3 ``.replay.gz`` event stream.

    Coordinates are shifted to Galcon 3's centered origin ``[-W/2, +W/2] x [-H/2, +H/2]``.
    Neutral user is item ``1``, Player 1 (Blue) is ``2``, Player 2 (Red) is ``3``,
    planets are ``4 .. 3+P``, and fleets start at ``4+P``.
    """
    sim = sim.clone()
    hw = 0.5 * float(sim.width)
    hh = 0.5 * float(sim.height)

    sorted_pids = sorted(sim.planets.keys())
    pid_to_g3: Dict[int, int] = {pid: 4 + i for i, pid in enumerate(sorted_pids)}
    next_g3_fid = 4 + len(sorted_pids)
    fid_to_g3: Dict[int, int] = {}

    def owner_to_g3(own: int) -> int:
        if own == 1:
            return 2
        if own == 2:
            return 3
        return 1

    events: List[List[Any]] = []
    started_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log_obj: Dict[str, Any] = {
        "Room": room,
        "Started": started_iso,
        "Players": [
            {"ItemID": 2, "Name": str(p1_name), "Team": 2},
            {"ItemID": 3, "Name": str(p2_name), "Team": 3},
        ],
    }
    header_obj: Dict[str, Any] = {
        "v": G3_REPLAY_VERSION,
        "fps": G3_REPLAY_FPS,
        "guid": _make_guid(seed, p1_name, p2_name),
        "seed": int(seed),
        "width": _r3(sim.width),
        "height": _r3(sim.height),
    }
    if extra_header:
        header_obj.update(extra_header)

    events.append([0, "log", log_obj])
    events.append([0, "replay", header_obj])

    # Create neutral user (1) and player users (2, 3)
    events.append([0, "create", "tpcv", 1, 1, _TYPE_USER, 1, _COLOR_NEUTRAL, 1])
    events.append([
        0, "create", "tpmcvh", 2,
        2, _TYPE_USER, 1, 2, _COLOR_BLUE, 1, "ship-12",
        3, _TYPE_USER, 1, 3, _COLOR_RED, 1, "ship-32",
    ])

    # Create all planets in ID order
    planet_vals: List[Any] = [0, "create", "txyrpso", len(sorted_pids)]
    prev_p_owner: Dict[int, int] = {}
    for pid in sorted_pids:
        p = sim.planets[pid]
        g3_pid = pid_to_g3[pid]
        g3_own = owner_to_g3(p.owner)
        prev_p_owner[pid] = g3_own
        planet_vals.extend([
            g3_pid, _TYPE_PLANET,
            _r3(p.x - hw), _r3(p.y - hh),
            _r3(p.radius), _r3(p.production), _r3(p.ships),
            g3_own,
        ])
    events.append(planet_vals)

    # Track active fleets for land detection
    active_fleets: Dict[int, Tuple[int, int]] = {}  # sim_fid -> (g3_fid, sim_tgt_pid)

    sub_dt = float(sim.tick_dt) / max(1, int(substeps))
    traces: List[Tuple[int, Dict[str, Any]]] = []

    if hasattr(bot1, "reset"):
        bot1.reset()
    if hasattr(bot2, "reset"):
        bot2.reset()

    sim_time = 0.0
    while not sim.done and sim.tick < sim.max_ticks:
        frame_start = int(round(sim_time * G3_REPLAY_FPS))
        o1 = bot1.act(sim, 1) or []
        o2 = bot2.act(sim, 2) or []

        if trace_fn is not None:
            for pid_turn, ords in ((1, o1), (2, o2)):
                tr = trace_fn(sim, pid_turn, ords)
                if tr is not None:
                    events.append([frame_start, "trace", tr])
                    traces.append((frame_start, tr))

        # Apply orders on the simulator's order phase and emit exact send/redirect events
        pre_fids = set(sim.fleets.keys())
        pre_targets = {fid: fl.target for fid, fl in sim.fleets.items()}
        sim.apply_orders({1: o1, 2: o2})

        # Detect newly launched fleets -> emit "send"
        for fid in sorted(set(sim.fleets.keys()) - pre_fids):
            fl = sim.fleets[fid]
            g3_fid = next_g3_fid
            next_g3_fid += 1
            fid_to_g3[fid] = g3_fid
            active_fleets[fid] = (g3_fid, fl.target)
            src_g3 = pid_to_g3.get(fl.source, 4)
            tgt_g3 = pid_to_g3.get(fl.target, 4)
            from_ships = sim.planets[fl.source].ships if fl.source in sim.planets else 0.0
            n_units = len(fl.units) if fl.units else max(1, int(fl.num_units or physical_ship_count_g3(fl.ships)))
            events.append([
                frame_start, "send",
                g3_fid, owner_to_g3(fl.owner), src_g3, tgt_g3,
                _r3(from_ships), _r3(fl.ships), int(n_units),
            ])

        # Detect redirected fleets -> emit "redirect"
        for fid in sorted(pre_fids & set(sim.fleets.keys())):
            fl = sim.fleets[fid]
            old_tgt = pre_targets[fid]
            if fl.target != old_tgt and fid in fid_to_g3:
                g3_fid = fid_to_g3[fid]
                old_tgt_ships = sim.planets[old_tgt].ships if old_tgt in sim.planets else 0.0
                new_tgt_g3 = pid_to_g3[fl.target]
                n_units = len(fl.units) if fl.units else max(1, int(fl.num_units or physical_ship_count_g3(fl.ships)))
                active_fleets[fid] = (g3_fid, fl.target)
                events.append([
                    frame_start, "redirect",
                    g3_fid, _r3(old_tgt_ships), new_tgt_g3,
                    _r3(fl.ships), int(n_units),
                ])

        # Step physics in 20 Hz substeps so chown/land timestamps have 3-frame precision
        for _ in range(max(1, int(substeps))):
            _step_one_substep(sim, sub_dt)
            sim_time += sub_dt
            frame_now = int(round(sim_time * G3_REPLAY_FPS))

            # Planet captures -> "chown"
            for pid in sorted_pids:
                p = sim.planets[pid]
                cur_own = owner_to_g3(p.owner)
                if cur_own != prev_p_owner[pid]:
                    prev_p_owner[pid] = cur_own
                    events.append([frame_now, "chown", pid_to_g3[pid], cur_own, _r3(p.ships)])

            # Fleet completions -> "land"
            gone = [fid for fid in list(active_fleets.keys()) if fid not in sim.fleets]
            for fid in sorted(gone):
                g3_fid, tgt_pid = active_fleets.pop(fid)
                tgt_ships = sim.planets[tgt_pid].ships if tgt_pid in sim.planets else 0.0
                events.append([frame_now, "land", g3_fid, _r3(tgt_ships)])

        sim.tick += 1
        sim._check_terminal()

    end_frame = int(round(sim_time * G3_REPLAY_FPS))
    events.append([end_frame, "end"])

    replay = G3Replay(events=events, log=log_obj, header=header_obj, traces=traces)
    if out_path is not None:
        write_g3_replay_gz(events, out_path, compress=compress)
    return replay, int(sim.winner())


def _apply_create_fields(letters: str, vals: Sequence[Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ch, v in zip(letters, vals):
        out[ch] = v
    return out


def render_g3_replay_gz_to_20hz(
    path: Union[str, Path],
    *,
    title: str = "",
    subtitle: str = "",
    category: str = "Galcon 3 Replay",
    tick_dt: float = DEFAULT_TICK_DT,
    substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
    round_index: int = 0,
) -> Dict[str, Any]:
    """Replay a Galcon 3 ``.replay.gz`` through ``GalconSim`` into a 20 Hz HTML5 replay dict.

    Works on both recordings exported by ``record_sim_match_g3_replay_gz`` AND real
    Galcon 3 recordings (such as ``galconai/sim/replay/testdata/elim.replay.gz``).
    """
    rec = load_g3_replay_gz(path)
    fps = rec.fps

    # Partition events by round ("reset") and pick requested round_index
    cur_round = 0
    round_events: List[List[Any]] = []
    for ev in rec.events:
        if ev[1] == "reset":
            cur_round += 1
            continue
        if cur_round == round_index:
            round_events.append(ev)

    # First pass: collect users and initial planets from frame-0 creates
    users: Dict[int, Dict[str, Any]] = {}
    raw_planets: Dict[int, Dict[str, Any]] = {}
    for ev in round_events:
        if ev[1] != "create" or len(ev) < 4:
            continue
        letters = str(ev[2])
        count = int(ev[3])
        stride = 1 + len(letters)
        idx = 4
        for _ in range(count):
            if idx + stride > len(ev):
                break
            item_id = int(ev[idx])
            fmap = _apply_create_fields(letters, ev[idx + 1 : idx + stride])
            idx += stride
            itype = int(fmap.get("t", 0))
            if itype == _TYPE_USER:
                users[item_id] = fmap
            elif itype == _TYPE_PLANET:
                raw_planets[item_id] = fmap

    if not raw_planets:
        raise ValueError(f"No planets found in round {round_index} of {path}")

    # Map non-neutral users to player 1 / player 2 (supporting 1v1; extra players map to 2)
    active_users = sorted(uid for uid, u in users.items() if int(u.get("m", 0)) != 0)
    if len(active_users) < 2:
        # Infer from planet owners if users lacked team field
        owners = sorted({int(p.get("o", 1)) for p in raw_planets.values()} - {1})
        active_users = owners
    user_to_side: Dict[int, int] = {}
    if len(active_users) >= 1:
        user_to_side[active_users[0]] = 1
    for u in active_users[1:]:
        user_to_side[u] = 2

    names = rec.player_names
    p1_name = names.get(active_users[0], f"Seat {active_users[0]}") if active_users else "Blue"
    p2_name = names.get(active_users[1], f"Seat {active_users[1]}") if len(active_users) > 1 else "Red"

    # Compute map bounds from header or planet extents
    xs = [float(p.get("x", 0.0)) for p in raw_planets.values()]
    ys = [float(p.get("y", 0.0)) for p in raw_planets.values()]
    rs = [float(p.get("r", 15.0)) for p in raw_planets.values()]
    min_x = min(x - r for x, r in zip(xs, rs))
    max_x = max(x + r for x, r in zip(xs, rs))
    min_y = min(y - r for y, r in zip(ys, rs))
    max_y = max(y + r for y, r in zip(ys, rs))
    width = float(rec.header.get("width", max(320.0, (max_x - min_x) + 80.0)))
    height = float(rec.header.get("height", max(200.0, (max_y - min_y) + 80.0)))
    ox = 0.5 * width
    oy = 0.5 * height

    planets: List[Planet] = []
    g3_to_sim_pid: Dict[int, int] = {}
    for g3_pid in sorted(raw_planets.keys()):
        p = raw_planets[g3_pid]
        g3_own = int(p.get("o", 1))
        side = user_to_side.get(g3_own, 0)
        sim_pid = g3_pid
        g3_to_sim_pid[g3_pid] = sim_pid
        planets.append(
            Planet(
                id=sim_pid,
                owner=side,
                ships=float(p.get("s", 0.0)),
                x=float(p.get("x", 0.0)) + ox,
                y=float(p.get("y", 0.0)) + oy,
                production=float(p.get("p", 50.0)),
                radius=float(p.get("r", 15.0)),
                flags=int(p.get("f", 0)),
                region=float(p.get("g", 0.0)),
            )
        )

    sim = GalconSim(
        planets,
        width=width,
        height=height,
        fleet_speed=DEFAULT_FLEET_SPEED,
        tick_dt=tick_dt,
        max_ticks=10000,
        rules_profile=G3_STANDARD,
        allow_redirect=True,
    )

    # Index replay events by frame
    by_frame: Dict[int, List[List[Any]]] = {}
    end_frame = 0
    for ev in round_events:
        fr = int(ev[0])
        if fr > end_frame:
            end_frame = fr
        by_frame.setdefault(fr, []).append(ev)

    sub_dt = float(tick_dt) / max(1, int(substeps))
    frames_per_substep = max(1, int(round(sub_dt * fps)))  # 3 frames at 20 Hz / 60 fps

    planet_ids = sorted(sim.planets.keys())
    pid_to_idx = {pid: idx for idx, pid in enumerate(planet_ids)}

    fleet_targets: Dict[int, int] = {}
    fleet_owners: Dict[int, int] = {}
    frames_out: List[Dict[str, Any]] = [
        _sim_compact_snapshot(sim, planet_ids, pid_to_idx, ox, oy, step_idx=0, sub_idx=0, t_sec=0.0, act_rec=None, hits=None)
    ]
    decision_traces: List[Dict[str, Any]] = []

    def apply_frame_events(fr_lo: int, fr_hi: int) -> None:
        for fr in range(fr_lo, fr_hi + 1):
            for ev in by_frame.get(fr, ()):
                verb = str(ev[1])
                if verb == "send" and len(ev) >= 9:
                    fid = int(ev[2])
                    g3_own = int(ev[3])
                    src_pid = int(ev[4])
                    tgt_pid = int(ev[5])
                    from_ships = float(ev[6])
                    ships = float(ev[7])
                    n_units = max(1, int(ev[8]))
                    side = user_to_side.get(g3_own, 1)
                    if src_pid in sim.planets:
                        sim.planets[src_pid].ships = max(0.0, from_ships)
                    if src_pid in sim.planets and tgt_pid in sim.planets and ships > 0:
                        src_p = sim.planets[src_pid]
                        tgt_p = sim.planets[tgt_pid]
                        sim.next_fleet_id = max(sim.next_fleet_id, fid + 1)
                        # Spawn fleet directly with exact ID and unit count
                        dx = tgt_p.x - src_p.x
                        dy = tgt_p.y - src_p.y
                        d = math.hypot(dx, dy) + 1e-9
                        ux, uy = dx / d, dy / d
                        spawn_x = src_p.x + ux * (src_p.radius + 5.0)
                        spawn_y = src_p.y + uy * (src_p.radius + 5.0)
                        golden = math.pi * (3.0 - math.sqrt(5.0))
                        units: List[List[float]] = []
                        headings: List[List[float]] = []
                        spread_r = 3.0 * math.sqrt(n_units)
                        for j in range(n_units):
                            rj = spread_r * math.sqrt((j + 0.5) / n_units)
                            ang = j * golden
                            units.append([spawn_x + rj * math.cos(ang), spawn_y + rj * math.sin(ang)])
                            headings.append([ux, uy])
                        sim.fleets[fid] = Fleet(
                            id=fid,
                            owner=side,
                            ships=ships,
                            x=spawn_x,
                            y=spawn_y,
                            source=src_pid,
                            target=tgt_pid,
                            radius=6.0 + spread_r * 0.5,
                            num_units=n_units,
                            units=units,
                            unit_headings=headings,
                        )
                        fleet_targets[fid] = tgt_pid
                        fleet_owners[fid] = side
                elif verb == "redirect" and len(ev) >= 7:
                    fid = int(ev[2])
                    old_tgt_ships = float(ev[3])
                    new_tgt = int(ev[4])
                    ships = float(ev[5])
                    old_tgt = fleet_targets.get(fid)
                    if old_tgt is not None and old_tgt in sim.planets:
                        sim.planets[old_tgt].ships = max(0.0, old_tgt_ships)
                    if fid in sim.fleets and new_tgt in sim.planets:
                        fl = sim.fleets[fid]
                        fl.target = new_tgt
                        fl.ships = ships
                        fleet_targets[fid] = new_tgt
                elif verb == "chown" and len(ev) >= 5:
                    pid = int(ev[2])
                    new_own = user_to_side.get(int(ev[3]), 0)
                    ships = float(ev[4])
                    if pid in sim.planets:
                        sim.planets[pid].owner = new_own
                        sim.planets[pid].ships = max(0.0, ships)
                elif verb == "turn" and len(ev) >= 4:
                    fid = int(ev[2])
                    new_own = user_to_side.get(int(ev[3]), 1)
                    fleet_owners[fid] = new_own
                    if fid in sim.fleets:
                        sim.fleets[fid].owner = new_own
                elif verb == "land" and len(ev) >= 4:
                    fid = int(ev[2])
                    tgt_ships = float(ev[3])
                    tgt_pid = fleet_targets.pop(fid, None)
                    sim.fleets.pop(fid, None)
                    if tgt_pid is not None and tgt_pid in sim.planets:
                        sim.planets[tgt_pid].ships = max(0.0, tgt_ships)
                elif verb == "trace" and len(ev) >= 3 and isinstance(ev[2], dict):
                    decision_traces.append(dict(ev[2]))

    cur_frame = 0
    sub_count = 0
    apply_frame_events(0, 0)
    while cur_frame < end_frame:
        next_frame = min(end_frame, cur_frame + frames_per_substep)
        before_owners = {pid: int(sim.planets[pid].owner) for pid in planet_ids}
        before_fleets = snapshot_pre_substep_fleets(list(sim.fleets.values()), sim.planets)
        dt_step = float(next_frame - cur_frame) / max(1, fps)
        _step_one_substep(sim, dt_step)
        apply_frame_events(cur_frame + 1, next_frame)
        hits = collect_substep_hits(
            before_owners,
            before_fleets,
            sim.fleets,
            sim.planets,
            sim.fleet_speed * dt_step,
            ox=ox,
            oy=oy,
        )
        cur_frame = next_frame
        sub_count += 1
        step_idx = (sub_count - 1) // max(1, int(substeps)) + 1
        sub_idx = (sub_count - 1) % max(1, int(substeps)) + 1
        frames_out.append(
            _sim_compact_snapshot(
                sim,
                planet_ids,
                pid_to_idx,
                ox,
                oy,
                step_idx=step_idx,
                sub_idx=sub_idx,
                t_sec=float(cur_frame) / max(1, fps),
                act_rec=None,
                hits=hits if hits else None,
            )
        )
        sim.tick = step_idx

    # Determine winner from final production / ships (1, 2, or -1 for draw)
    p1_prod = sum(p.production for p in sim.planets.values() if p.owner == 1)
    p2_prod = sum(p.production for p in sim.planets.values() if p.owner == 2)
    p1_sh = sum(p.ships for p in sim.planets.values() if p.owner == 1) + sum(f.ships for f in sim.fleets.values() if f.owner == 1)
    p2_sh = sum(p.ships for p in sim.planets.values() if p.owner == 2) + sum(f.ships for f in sim.fleets.values() if f.owner == 2)
    if (p1_prod > 0 or p1_sh > 0) and (p2_prod == 0 and p2_sh == 0):
        winner_norm = 1
    elif (p2_prod > 0 or p2_sh > 0) and (p1_prod == 0 and p1_sh == 0):
        winner_norm = 2
    elif p1_prod > p2_prod:
        winner_norm = 1
    elif p2_prod > p1_prod:
        winner_norm = 2
    elif p1_sh > p2_sh:
        winner_norm = 1
    elif p2_sh > p1_sh:
        winner_norm = 2
    else:
        winner_norm = -1

    seed = int(rec.header.get("seed", 0))
    return {
        "title": title or f"{p1_name} vs {p2_name}",
        "subtitle": subtitle or f"Galcon 3 .replay.gz ({rec.duration_seconds:.1f}s)",
        "category": category,
        "map_seed": seed,
        "p1_name": p1_name,
        "p2_name": p2_name,
        "p1": p1_name,
        "p2": p2_name,
        "seed": seed,
        "winner": winner_norm,
        "steps": int(sim.tick),
        "grid_max_x": float(ox),
        "grid_max_y": float(oy),
        "grid_square_size": 1.0,
        "tick_seconds": float(tick_dt),
        "substeps_per_tick": int(substeps),
        "frame_dt": float(sub_dt),
        "fps": float(1.0 / sub_dt),
        "planets": [
            {
                "id": pid_to_idx[p.id],
                "x": _r3(p.x - ox),
                "y": _r3(p.y - oy),
                "r": _r3(p.radius),
                "p": _r3(p.production),
            }
            for p in sorted(sim.planets.values(), key=lambda x: x.id)
        ],
        "frames": frames_out,
        "traces": decision_traces,
    }


def export_nnarcade_sqlite_to_g3_replay_gz(
    sqlite_path: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    limit: int = 0,
    compress: bool = True,
) -> List[Path]:
    """Export saved ``nnarcade`` matches from ``local.sqlite`` (``nn_recordings``) to ``.replay.gz``."""
    db_path = Path(sqlite_path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    try:
        sql = "SELECT id, data FROM nn_recordings ORDER BY id DESC"
        if limit > 0:
            sql += f" LIMIT {int(limit)}"
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    exported: List[Path] = []
    for row_id, raw_json in rows:
        rec = json.loads(raw_json)
        w = float(rec.get("w", 576.0))
        h = float(rec.get("h", 324.0))
        hw, hh = 0.5 * w, 0.5 * h
        blue_name = str(rec.get("blue_name") or rec.get("blue") or "Blue")
        red_name = str(rec.get("red_name") or rec.get("opponent") or "Red")
        seed = int(rec.get("seed", 0))
        g3r = bool(rec.get("g3r", True))

        events: List[List[Any]] = [
            [0, "log", {
                "Room": f"nnarcade:{row_id}",
                "Started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "Players": [
                    {"ItemID": 2, "Name": blue_name, "Team": 2},
                    {"ItemID": 3, "Name": red_name, "Team": 3},
                ],
            }],
            [0, "replay", {
                "v": G3_REPLAY_VERSION,
                "fps": G3_REPLAY_FPS,
                "guid": _make_guid(seed, blue_name, red_name),
                "seed": seed,
                "width": _r3(w),
                "height": _r3(h),
                "nnarcade_id": int(row_id),
            }],
            [0, "create", "tpcv", 1, 1, _TYPE_USER, 1, _COLOR_NEUTRAL, 1],
            [0, "create", "tpmcvh", 2,
             2, _TYPE_USER, 1, 2, _COLOR_BLUE, 1, "ship-12",
             3, _TYPE_USER, 1, 3, _COLOR_RED, 1, "ship-32"],
        ]

        start_planets = rec.get("start", [])
        planet_line: List[Any] = [0, "create", "txyrpso", len(start_planets)]
        p_ships: List[float] = []
        for idx, row in enumerate(start_planets):
            px, py, prod, sh, own = float(row[0]), float(row[1]), float(row[2]), float(row[3]), int(row[4])
            if g3r:
                rad = 25.0 * ((max(15.0, prod) / 100.0) ** (math.log(10.0 / 25.0) / math.log(15.0 / 100.0)))
            else:
                rad = (prod + 70.0) * 12.0 / 85.0
            g3_own = 2 if own == 0 else (3 if own == 1 else 1)
            planet_line.extend([4 + idx, _TYPE_PLANET, _r3(px - hw), _r3(py - hh), _r3(rad), _r3(prod), _r3(sh), g3_own])
            p_ships.append(sh)
        events.append(planet_line)

        next_fid = 4 + len(start_planets)
        last_frame = 0
        for ev in rec.get("events", []):
            t_sec, side, kind, src_i, tgt_i, sh = float(ev[0]), int(ev[1]), int(ev[2]), int(ev[3]), int(ev[4]), float(ev[5])
            fr = max(last_frame, int(round(t_sec * G3_REPLAY_FPS)))
            last_frame = fr
            g3_own = 2 if side == 0 else 3
            if kind == 0 and 0 <= src_i < len(start_planets) and 0 <= tgt_i < len(start_planets):
                p_ships[src_i] = max(0.0, p_ships[src_i] - sh)
                n_units = physical_ship_count_g3(sh)
                events.append([fr, "send", next_fid, g3_own, 4 + src_i, 4 + tgt_i, _r3(p_ships[src_i]), _r3(sh), int(n_units)])
                next_fid += 1

        end_fr = max(last_frame, int(round(float(rec.get("seconds", 0.0)) * G3_REPLAY_FPS)))
        events.append([end_fr, "end"])

        ext = ".replay.gz" if compress else ".replay"
        out_file = target_dir / f"nnarcade_{row_id}_{seed}{ext}"
        write_g3_replay_gz(events, out_file, compress=compress)
        exported.append(out_file)

    return exported
