"""Verify C++/Python GalconSim physics parity against real Galcon 2 probe traces.

Usage (from repo root, e.g. in WSL):
    # Extract latest probe run from Galcon 2's cuzcode.log and verify:
    python -m probes.verify_physics --from-log --save-trace probes/traces/g2_latest.json

    # Verify an already-saved JSON trace:
    python -m probes.verify_physics --trace probes/traces/g2_latest.json --verbose

    # Self-check pipeline by generating a reference trace from GalconSim itself:
    python -m probes.verify_physics --self-check
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from galcon_bot_arena.sim import (
    GalconSim,
    HAS_FAST_SIM_CPP,
    Planet,
    RedirOrder,
    RulesProfile,
    SendOrder,
    get_rules_profile,
    planet_radius_from_production,
)

OWNER_STR_TO_INT = {"N": 0, "P1": 1, "P2": 2}

# Mirror of SCENARIOS in probes/mod_physics_probe.lua (used by --self-check / --generate-sim-trace).
DEFAULT_SCENARIOS: List[Dict[str, Any]] = [
    {
        "name": "free_flight_1",
        "description": "Single ship free-space flight over 200u",
        "duration": 6.0,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 100, "y": 160, "prod": 100, "ships": 20},
            {"tag": "dst", "owner": "N", "x": 300, "y": 160, "prod": 100, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 5},
        ],
    },
    {
        "name": "free_flight_20",
        "description": "20-ship flock free-space flight & gradual landing over 200u",
        "duration": 6.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 100, "y": 160, "prod": 100, "ships": 20},
            {"tag": "dst", "owner": "N", "x": 300, "y": 160, "prod": 100, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "free_flight_100",
        "description": "100-ship large flock flight & gradual landing over 240u",
        "duration": 8.0,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 100, "ships": 100},
            {"tag": "dst", "owner": "N", "x": 320, "y": 160, "prod": 100, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "prod_and_rounding",
        "description": "Production rates (15/50/100), planet radii, fractional ships & send rounding",
        "duration": 4.0,
        "planets": [
            {"tag": "p15", "owner": "P1", "x": 80, "y": 80, "prod": 15, "ships": 13},
            {"tag": "p50", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 7},
            {"tag": "p100", "owner": "P1", "x": 80, "y": 240, "prod": 100, "ships": 1},
            {"tag": "sink", "owner": "N", "x": 380, "y": 160, "prod": 50, "ships": 500},
        ],
        "orders": [
            {"t": 0.25, "kind": "send", "from": "p15", "to": "sink", "percent": 25},
            {"t": 0.50, "kind": "send", "from": "p50", "to": "sink", "percent": 50},
            {"t": 0.75, "kind": "send", "from": "p100", "to": "sink", "percent": 5},
            {"t": 1.00, "kind": "send", "from": "p15", "to": "sink", "percent": 50},
        ],
    },
    {
        "name": "obstacle_center_20",
        "description": "20 ships flying dead-center into a large blocking planet",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 20},
            {"tag": "block", "owner": "N", "x": 220, "y": 160, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "obstacle_offset_60",
        "description": "60 ships grazing a 10u off-center large blocking planet",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 60},
            {"tag": "block", "owner": "N", "x": 220, "y": 170, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "bottleneck_gap_60",
        "description": "60 ships squeezing through a 24u surface-to-surface 2-planet bottleneck",
        "duration": 11.5,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 60},
            {"tag": "top", "owner": "N", "x": 220, "y": 124, "prod": 100, "ships": 500},
            {"tag": "bottom", "owner": "N", "x": 220, "y": 196, "prod": 100, "ships": 500},
            {"tag": "dst", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "multi_fleet_same_target",
        "description": "Two staggered friendly fleets converging on the same target",
        "duration": 9.0,
        "planets": [
            {"tag": "src1", "owner": "P1", "x": 80, "y": 100, "prod": 50, "ships": 30},
            {"tag": "src2", "owner": "P1", "x": 80, "y": 220, "prod": 50, "ships": 30},
            {"tag": "dst", "owner": "N", "x": 340, "y": 160, "prod": 100, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src1", "to": "dst", "percent": 100},
            {"t": 0.30, "kind": "send", "from": "src2", "to": "dst", "percent": 100},
        ],
    },
    {
        "name": "redirect_90_and_180",
        "description": "Mid-flight 90-degree turn and 180-degree U-turn redirects (30 ships each)",
        "duration": 9.5,
        "planets": [
            {"tag": "srcA", "owner": "P1", "x": 100, "y": 160, "prod": 50, "ships": 30},
            {"tag": "dstA", "owner": "N", "x": 360, "y": 160, "prod": 50, "ships": 1000},
            {"tag": "turn", "owner": "N", "x": 230, "y": 40, "prod": 50, "ships": 1000},
            {"tag": "srcB", "owner": "P1", "x": 100, "y": 260, "prod": 50, "ships": 30},
            {"tag": "dstB", "owner": "N", "x": 360, "y": 260, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "srcA", "to": "dstA", "percent": 100, "fleet_tag": "fA"},
            {"t": 0.05, "kind": "send", "from": "srcB", "to": "dstB", "percent": 100, "fleet_tag": "fB"},
            {"t": 1.55, "kind": "redir", "fleet_tag": "fA", "to": "turn"},
            {"t": 2.05, "kind": "redir", "fleet_tag": "fB", "to": "srcB"},
        ],
    },
    {
        "name": "contested_capture",
        "description": "Simultaneous equal 3-way combat + 1-tick staggered contested neutral capture",
        "duration": 6.0,
        "planets": [
            {"tag": "p1", "owner": "P1", "x": 100, "y": 160, "prod": 50, "ships": 60},
            {"tag": "p2", "owner": "P2", "x": 340, "y": 160, "prod": 50, "ships": 60},
            {"tag": "mid1", "owner": "N", "x": 220, "y": 160, "prod": 100, "ships": 15},
            {"tag": "mid2", "owner": "N", "x": 220, "y": 260, "prod": 100, "ships": 10},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "p1", "to": "mid1", "percent": 35},
            {"t": 0.05, "kind": "send", "from": "p2", "to": "mid1", "percent": 35},
            {"t": 0.25, "kind": "send", "from": "p1", "to": "mid2", "percent": 50},
            {"t": 0.50, "kind": "send", "from": "p2", "to": "mid2", "percent": 50},
        ],
    },
    {
        "name": "unit_count_below_17",
        "description": "Verify 1:1 physical units for <=17 ships (5, 12, 16, 17) vs sqrt(17*n) above (18, 25)",
        "duration": 8.0,
        "planets": [
            {"tag": "s5", "owner": "P1", "x": 80, "y": 40, "prod": 0, "ships": 5},
            {"tag": "s12", "owner": "P1", "x": 80, "y": 95, "prod": 0, "ships": 12},
            {"tag": "s16", "owner": "P1", "x": 80, "y": 150, "prod": 0, "ships": 16},
            {"tag": "s17", "owner": "P1", "x": 80, "y": 205, "prod": 0, "ships": 17},
            {"tag": "s18", "owner": "P1", "x": 80, "y": 260, "prod": 0, "ships": 18},
            {"tag": "s25", "owner": "P1", "x": 150, "y": 290, "prod": 0, "ships": 25},
            {"tag": "sink", "owner": "N", "x": 340, "y": 160, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "s5", "to": "sink", "percent": 100},
            {"t": 0.60, "kind": "send", "from": "s12", "to": "sink", "percent": 100},
            {"t": 1.20, "kind": "send", "from": "s16", "to": "sink", "percent": 100},
            {"t": 1.80, "kind": "send", "from": "s17", "to": "sink", "percent": 100},
            {"t": 2.40, "kind": "send", "from": "s18", "to": "sink", "percent": 100},
            {"t": 3.00, "kind": "send", "from": "s25", "to": "sink", "percent": 100},
        ],
    },
    {
        "name": "send_rounding_edges",
        "description": "Fractional ship send rounding edge cases (10.9@100%, 10.9@50%, 1.9@50%, 0.9@100%)",
        "duration": 2.5,
        "planets": [
            {"tag": "a", "owner": "P1", "x": 80, "y": 70, "prod": 100, "ships": 10},
            {"tag": "b", "owner": "P1", "x": 80, "y": 135, "prod": 100, "ships": 10},
            {"tag": "c", "owner": "P1", "x": 80, "y": 200, "prod": 100, "ships": 1},
            {"tag": "d", "owner": "P1", "x": 80, "y": 265, "prod": 100, "ships": 0},
            {"tag": "sink", "owner": "N", "x": 380, "y": 160, "prod": 50, "ships": 500},
        ],
        "orders": [
            {"t": 0.45, "kind": "send", "from": "a", "to": "sink", "percent": 100},
            {"t": 0.45, "kind": "send", "from": "b", "to": "sink", "percent": 50},
            {"t": 0.45, "kind": "send", "from": "c", "to": "sink", "percent": 50},
            {"t": 0.45, "kind": "send", "from": "d", "to": "sink", "percent": 100},
        ],
    },
    {
        "name": "opposing_fleets_crossing",
        "description": "40 P1 ships and 40 P2 ships crossing head-on along the same corridor",
        "duration": 8.5,
        "planets": [
            {"tag": "p1", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 40},
            {"tag": "p2", "owner": "P2", "x": 360, "y": 160, "prod": 50, "ships": 40},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "p1", "to": "p2", "percent": 100},
            {"t": 0.05, "kind": "send", "from": "p2", "to": "p1", "percent": 100},
        ],
    },
    {
        "name": "friendly_diff_target_crossing",
        "description": "Two friendly 40-ship fleets crossing at 90 degrees toward different targets",
        "duration": 9.0,
        "planets": [
            {"tag": "s1", "owner": "P1", "x": 80, "y": 70, "prod": 50, "ships": 40},
            {"tag": "s2", "owner": "P1", "x": 80, "y": 250, "prod": 50, "ships": 40},
            {"tag": "d1", "owner": "N", "x": 360, "y": 250, "prod": 50, "ships": 1000},
            {"tag": "d2", "owner": "N", "x": 360, "y": 70, "prod": 50, "ships": 1000},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "s1", "to": "d1", "percent": 100},
            {"t": 0.05, "kind": "send", "from": "s2", "to": "d2", "percent": 100},
        ],
    },
    {
        "name": "multi_redirect_chain",
        "description": "35-ship fleet chained through 3 mid-flight redirects + 8-ship redirect around obstacle",
        "duration": 11.0,
        "planets": [
            {"tag": "src", "owner": "P1", "x": 80, "y": 160, "prod": 50, "ships": 35},
            {"tag": "wp1", "owner": "N", "x": 380, "y": 160, "prod": 50, "ships": 1000},
            {"tag": "wp2", "owner": "N", "x": 320, "y": 50, "prod": 50, "ships": 1000},
            {"tag": "wp3", "owner": "N", "x": 160, "y": 270, "prod": 50, "ships": 1000},
            {"tag": "small", "owner": "P1", "x": 80, "y": 270, "prod": 30, "ships": 8},
            {"tag": "obs", "owner": "N", "x": 220, "y": 160, "prod": 100, "ships": 500},
        ],
        "orders": [
            {"t": 0.05, "kind": "send", "from": "src", "to": "wp1", "percent": 100, "fleet_tag": "chain"},
            {"t": 0.05, "kind": "send", "from": "small", "to": "wp1", "percent": 100, "fleet_tag": "sm"},
            {"t": 1.25, "kind": "redir", "fleet_tag": "chain", "to": "wp2"},
            {"t": 2.75, "kind": "redir", "fleet_tag": "chain", "to": "wp3"},
            {"t": 4.25, "kind": "redir", "fleet_tag": "chain", "to": "wp1"},
            {"t": 2.00, "kind": "redir", "fleet_tag": "sm", "to": "wp2"},
        ],
    },
    {
        "name": "mini_skirmish_12pl",
        "description": "15-second 12-planet symmetric 1v1 scripted skirmish (expansions, tunnels, redirects, combat)",
        "duration": 15.0,
        "planets": [
            {"tag": "h1", "owner": "P1", "x": 70, "y": 160, "prod": 100, "ships": 100},
            {"tag": "h2", "owner": "P2", "x": 410, "y": 160, "prod": 100, "ships": 100},
            {"tag": "a1", "owner": "N", "x": 140, "y": 80, "prod": 65, "ships": 18},
            {"tag": "a2", "owner": "N", "x": 340, "y": 240, "prod": 65, "ships": 18},
            {"tag": "b1", "owner": "N", "x": 140, "y": 240, "prod": 50, "ships": 12},
            {"tag": "b2", "owner": "N", "x": 340, "y": 80, "prod": 50, "ships": 12},
            {"tag": "c1", "owner": "N", "x": 205, "y": 115, "prod": 80, "ships": 25},
            {"tag": "c2", "owner": "N", "x": 275, "y": 205, "prod": 80, "ships": 25},
            {"tag": "d1", "owner": "N", "x": 205, "y": 220, "prod": 40, "ships": 10},
            {"tag": "d2", "owner": "N", "x": 275, "y": 100, "prod": 40, "ships": 10},
            {"tag": "m1", "owner": "N", "x": 240, "y": 55, "prod": 90, "ships": 30},
            {"tag": "m2", "owner": "N", "x": 240, "y": 265, "prod": 90, "ships": 30},
        ],
        "orders": [
            {"t": 0.25, "kind": "send", "from": "h1", "to": "a1", "percent": 25},
            {"t": 0.25, "kind": "send", "from": "h2", "to": "a2", "percent": 25},
            {"t": 0.50, "kind": "send", "from": "h1", "to": "b1", "percent": 25},
            {"t": 0.50, "kind": "send", "from": "h2", "to": "b2", "percent": 25},
            {"t": 0.75, "kind": "send", "from": "h1", "to": "c1", "percent": 60, "fleet_tag": "p1_c1"},
            {"t": 0.75, "kind": "send", "from": "h2", "to": "c2", "percent": 60, "fleet_tag": "p2_c2"},
            {"t": 3.00, "kind": "send", "from": "b1", "to": "d1", "percent": 100},
            {"t": 3.00, "kind": "send", "from": "b2", "to": "d2", "percent": 100},
            {"t": 3.50, "kind": "send", "from": "h1", "to": "c1", "percent": 70},
            {"t": 3.50, "kind": "send", "from": "h2", "to": "c2", "percent": 70},
            {"t": 5.50, "kind": "send", "from": "a1", "to": "m1", "percent": 80, "fleet_tag": "p1_m1"},
            {"t": 5.50, "kind": "send", "from": "a2", "to": "m2", "percent": 80},
            {"t": 6.00, "kind": "send", "from": "c1", "to": "m1", "percent": 50},
            {"t": 6.00, "kind": "send", "from": "c2", "to": "d1", "percent": 60, "fleet_tag": "p2_raid"},
            {"t": 7.00, "kind": "redir", "fleet_tag": "p2_raid", "to": "c1"},
            {"t": 8.50, "kind": "send", "from": "h1", "to": "c1", "percent": 80},
            {"t": 8.50, "kind": "send", "from": "h2", "to": "c2", "percent": 80},
            {"t": 9.50, "kind": "send", "from": "c1", "to": "d2", "percent": 60},
            {"t": 9.50, "kind": "send", "from": "c2", "to": "d1", "percent": 60},
            {"t": 11.00, "kind": "send", "from": "a1", "to": "c1", "percent": 75},
            {"t": 11.00, "kind": "send", "from": "a2", "to": "c2", "percent": 75},
        ],
    },
]


@dataclass
class ArrivalStats:
    tag: str
    g2_first_t: Optional[float]
    sim_first_t: Optional[float]
    g2_last_t: Optional[float]
    sim_last_t: Optional[float]
    delta_first_t: Optional[float]
    delta_last_t: Optional[float]
    g2_spread: Optional[float]
    sim_spread: Optional[float]


@dataclass
class ScenarioReport:
    name: str
    num_samples: int
    max_radius_err: float
    max_ship_err: float
    mean_ship_err: float
    final_ship_err: float
    worst_ship_step: int
    worst_ship_planet: str
    owner_mismatches: int
    first_owner_mismatch: Optional[Tuple[int, float, str, int, int]]
    fleet_centroid_rms: Optional[float]
    fleet_centroid_max: Optional[float]
    fleet_pairs_matched: int
    arrivals: List[ArrivalStats]


def find_default_g2_log() -> Optional[Path]:
    """Locate Galcon 2's cuzcode.log on Windows or WSL."""
    candidates: List[Path] = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(Path(appdata) / "Galcon 2" / "cuzcode.log")
    for p in glob.glob("/mnt/c/Users/*/AppData/Roaming/Galcon 2/cuzcode.log"):
        candidates.append(Path(p))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def extract_probe_json_from_log(log_path: Path) -> Dict[str, Any]:
    """Extract the latest G2_PROBE_BEGIN..G2_PROBE_END JSON payload from cuzcode.log."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    begin_re = re.compile(r"G2_PROBE_BEGIN:(\d+)")
    chunk_re = re.compile(r"G2_PROBE_CHUNK:(\d+):(.*)")
    end_re = re.compile(r"G2_PROBE_END:(\d+)")

    blocks: List[Tuple[int, Dict[int, str], Optional[int]]] = []
    cur_expected: Optional[int] = None
    cur_chunks: Dict[int, str] = {}

    for line in text.splitlines():
        m_begin = begin_re.search(line)
        if m_begin:
            if cur_expected is not None and cur_chunks:
                blocks.append((cur_expected, cur_chunks, None))
            cur_expected = int(m_begin.group(1))
            cur_chunks = {}
            continue
        if cur_expected is not None:
            m_chunk = chunk_re.search(line)
            if m_chunk:
                idx = int(m_chunk.group(1))
                cur_chunks[idx] = m_chunk.group(2)
                continue
            m_end = end_re.search(line)
            if m_end:
                blocks.append((cur_expected, cur_chunks, int(m_end.group(1))))
                cur_expected = None
                cur_chunks = {}

    if cur_expected is not None and cur_chunks:
        blocks.append((cur_expected, cur_chunks, None))

    if not blocks:
        raise ValueError(
            f"No G2_PROBE_BEGIN..G2_PROBE_END block found in {log_path}. "
            "Run mod_physics_probe.lua in Galcon 2 until 'Physics Probe Complete!' appears."
        )

    expected_chunks, chunks, expected_len = blocks[-1]
    if expected_len is not None:
        missing = [i for i in range(1, expected_chunks + 1) if i not in chunks]
        if missing:
            raise ValueError(f"Incomplete probe dump in {log_path}: missing chunks {missing[:10]}")
        raw_json = "".join(chunks[i] for i in range(1, expected_chunks + 1))
        if len(raw_json) != expected_len:
            print(
                f"[warn] Reassembled JSON length ({len(raw_json)}) != header length ({expected_len})",
                file=sys.stderr,
            )
        return json.loads(raw_json)

    # Fallback: G2 hasn't flushed its final ~4 KB stdio buffer yet (still open).
    # Recover all contiguous chunks up to the last complete sample object.
    max_contig = 0
    while (max_contig + 1) in chunks:
        max_contig += 1
    raw_partial = "".join(chunks[i] for i in range(1, max_contig + 1))
    print(
        f"[warn] G2 log still buffered ({max_contig}/{expected_chunks} chunks flushed; quit G2 for 100%). "
        "Recovering complete samples...",
        file=sys.stderr,
    )
    # Trim to the last complete sample entry ending with `"fleets":{}}` or `]}` inside `"samples":[...`.
    for marker in ('"fleets":{}}', ']}'):
        pos = raw_partial.rfind(marker)
        if pos != -1:
            candidate = raw_partial[: pos + len(marker)] + "]}]}"
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
    raise ValueError(
        f"Log file {log_path} is truncated at chunk {max_contig}/{expected_chunks} and could not be auto-closed. "
        "Quit Galcon 2 to flush cuzcode.log and re-run."
    )


def _snapshot_sim(
    sim: GalconSim,
    tag_order: Sequence[str],
    tag_to_pid: Dict[str, int],
    pid_to_tag: Dict[int, str],
    step_idx: int,
    t_now: float,
) -> Dict[str, Any]:
    planets = []
    for tag in tag_order:
        p = sim.planets[tag_to_pid[tag]]
        planets.append(
            {
                "tag": tag,
                "owner": int(p.owner),
                "ships": round(float(p.ships), 4),
                "x": round(float(p.x), 4),
                "y": round(float(p.y), 4),
                "r": round(float(p.radius), 4),
                "prod": round(float(p.production), 4),
            }
        )
    fleets = []
    for fid in sorted(sim.fleets):
        f = sim.fleets[fid]
        fleets.append(
            {
                "n": int(f.id),
                "owner": int(f.owner),
                "ships": round(float(f.ships), 4),
                "x": round(float(f.x), 4),
                "y": round(float(f.y), 4),
                "r": round(float(f.radius), 4),
                "target": pid_to_tag.get(f.target, str(f.target)),
            }
        )
    return {
        "step": step_idx,
        "t": round(float(t_now), 4),
        "planets": planets,
        "fleets": fleets,
    }


def replay_scenario_in_sim(
    scenario: Dict[str, Any],
    *,
    use_cpp: Optional[bool] = None,
    use_g2_radii: bool = False,
    rules_profile: Union[str, RulesProfile] = "g2_classic",
    substeps: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Replay a recorded G2/G3 scenario in GalconSim and return (sim_samples, max_radius_err)."""
    prof = get_rules_profile(rules_profile)
    sample_dt = float(scenario.get("sample_dt", 0.05))
    g2_samples: List[Dict[str, Any]] = scenario["samples"]
    if not g2_samples:
        raise ValueError(f"Scenario {scenario.get('name')} has no samples")

    sample0 = g2_samples[0]
    tag_order: List[str] = [p["tag"] for p in sample0["planets"]]
    tag_to_pid: Dict[str, int] = {tag: i + 1 for i, tag in enumerate(tag_order)}
    pid_to_tag: Dict[int, str] = {pid: tag for tag, pid in tag_to_pid.items()}

    planets: List[Planet] = []
    max_radius_err = 0.0
    for p in sample0["planets"]:
        sim_r = prof.planet_radius_fn(float(p["prod"]))
        g2_r = float(p.get("r", sim_r))
        max_radius_err = max(max_radius_err, abs(g2_r - sim_r))
        planets.append(
            Planet(
                id=tag_to_pid[p["tag"]],
                owner=int(p["owner"]),
                ships=float(p["ships"]),
                x=float(p["x"]),
                y=float(p["y"]),
                production=float(p["prod"]),
                radius=g2_r if use_g2_radii else sim_r,
            )
        )

    sim = GalconSim(
        planets,
        tick_dt=sample_dt,
        max_ticks=max(1000, len(g2_samples) + 10),
        physics_substeps=max(1, int(substeps)) if substeps is not None else 1,
        use_cpp=use_cpp,
        rules_profile=prof,
    )

    # Match each executed order to the exact sample index where G2 executed it (by closest t_actual).
    sample_times = [float(s["t"]) for s in g2_samples]
    orders_by_step: Dict[int, List[Dict[str, Any]]] = {}
    for ord_spec in scenario.get("orders", []):
        t_exec = float(ord_spec.get("t_actual", ord_spec.get("t_scheduled", ord_spec.get("t", 0.0))))
        best_idx = min(range(len(sample_times)), key=lambda i: abs(sample_times[i] - t_exec))
        orders_by_step.setdefault(best_idx, []).append(ord_spec)

    fleet_tag_to_sim_id: Dict[str, int] = {}
    sim_samples: List[Dict[str, Any]] = []

    for step_idx in range(len(g2_samples)):
        t_now = sample_times[step_idx]
        sim_samples.append(_snapshot_sim(sim, tag_order, tag_to_pid, pid_to_tag, step_idx, t_now))
        if step_idx == len(g2_samples) - 1:
            break

        # Advance by the exact elapsed delta between consecutive samples so variable frame dt adds zero jitter.
        dt_step = max(1e-6, sample_times[step_idx + 1] - t_now)
        sim.tick_dt = dt_step
        sim.physics_substeps = max(1, int(substeps)) if substeps is not None else max(1, int(round(dt_step / 0.05)))

        due = orders_by_step.get(step_idx, [])
        orders_by_player: Dict[int, List[Any]] = {1: [], 2: []}
        send_tags_ordered: List[Tuple[int, str, int, int]] = []

        for ord_spec in due:
            kind = ord_spec["kind"]
            if kind == "send":
                src_pid = tag_to_pid[ord_spec["from"]]
                dst_pid = tag_to_pid[ord_spec["to"]]
                owner = sim.planets[src_pid].owner
                if owner in (1, 2):
                    pct_raw = ord_spec["percent"]
                    pct_val: Union[int, float] = float(pct_raw) if prof.exact_float_sends else int(pct_raw)
                    orders_by_player[owner].append(
                        SendOrder(src_id=src_pid, dst_id=dst_pid, percent=pct_val)
                    )
                    if ord_spec.get("fleet_tag"):
                        send_tags_ordered.append((owner, ord_spec["fleet_tag"], src_pid, dst_pid))
            elif kind == "redir":
                ftag = ord_spec.get("fleet_tag")
                sim_fid = fleet_tag_to_sim_id.get(ftag) if ftag else None
                dst_pid = tag_to_pid[ord_spec["to"]]
                if sim_fid is not None and sim_fid in sim.fleets:
                    owner = sim.fleets[sim_fid].owner
                    orders_by_player[owner].append(RedirOrder(fleet_id=sim_fid, dst_id=dst_pid))

        prev_fids = set(sim.fleets.keys())
        # Single-player probe scenarios have no P2 planet; keep advancing physics regardless of winner check.
        sim.done = False
        sim._winner = 0
        sim.step(orders_by_player)

        if send_tags_ordered:
            new_fleets = [sim.fleets[fid] for fid in sorted(sim.fleets) if fid not in prev_fids]
            used = set()
            for owner, ftag, src_pid, dst_pid in send_tags_ordered:
                for f in new_fleets:
                    if f.id not in used and f.owner == owner and f.source == src_pid and f.target == dst_pid:
                        fleet_tag_to_sim_id[ftag] = f.id
                        used.add(f.id)
                        break

    return sim_samples, max_radius_err


def generate_sim_trace(
    scenarios: Sequence[Dict[str, Any]] = DEFAULT_SCENARIOS,
    *,
    sample_dt: float = 0.05,
    use_cpp: Optional[bool] = None,
    rules_profile: Union[str, RulesProfile] = "g2_classic",
    substeps: int = 1,
) -> Dict[str, Any]:
    """Generate a trace payload directly from GalconSim using the probe schema."""
    prof = get_rules_profile(rules_profile)
    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        n_steps = int(round(float(sc["duration"]) / sample_dt)) + 1
        tag_order = [p["tag"] for p in sc["planets"]]
        tag_to_pid = {tag: i + 1 for i, tag in enumerate(tag_order)}
        pid_to_tag = {pid: tag for tag, pid in tag_to_pid.items()}
        planets = [
            Planet(
                id=tag_to_pid[p["tag"]],
                owner=OWNER_STR_TO_INT[p["owner"]] if isinstance(p["owner"], str) else int(p["owner"]),
                ships=float(p["ships"]),
                x=float(p["x"]),
                y=float(p["y"]),
                production=float(p["prod"]),
                radius=prof.planet_radius_fn(float(p["prod"])),
            )
            for p in sc["planets"]
        ]
        sim = GalconSim(
            planets,
            tick_dt=sample_dt,
            max_ticks=n_steps + 10,
            physics_substeps=max(1, int(substeps)),
            use_cpp=use_cpp,
            rules_profile=prof,
        )
        orders_by_step: Dict[int, List[Dict[str, Any]]] = {}
        executed_orders: List[Dict[str, Any]] = []
        for ord_spec in sc["orders"]:
            step_idx = int(round(float(ord_spec["t"]) / sample_dt))
            orders_by_step.setdefault(step_idx, []).append(ord_spec)

        fleet_tag_to_sim_id: Dict[str, int] = {}
        samples: List[Dict[str, Any]] = []

        for step_idx in range(n_steps):
            t_now = step_idx * sample_dt
            samples.append(_snapshot_sim(sim, tag_order, tag_to_pid, pid_to_tag, step_idx, t_now))
            if step_idx == n_steps - 1:
                break
            due = orders_by_step.get(step_idx, [])
            orders_by_player: Dict[int, List[Any]] = {1: [], 2: []}
            send_tags_ordered: List[Tuple[int, str, int, int]] = []
            for ord_spec in due:
                if ord_spec["kind"] == "send":
                    src_pid = tag_to_pid[ord_spec["from"]]
                    dst_pid = tag_to_pid[ord_spec["to"]]
                    owner = sim.planets[src_pid].owner
                    pct_raw = ord_spec["percent"]
                    pct_val: Union[int, float] = float(pct_raw) if prof.exact_float_sends else int(pct_raw)
                    orders_by_player[owner].append(
                        SendOrder(src_id=src_pid, dst_id=dst_pid, percent=pct_val)
                    )
                    if ord_spec.get("fleet_tag"):
                        send_tags_ordered.append((owner, ord_spec["fleet_tag"], src_pid, dst_pid))
                    executed_orders.append(
                        {
                            "t_scheduled": ord_spec["t"],
                            "t_actual": round(t_now, 4),
                            "kind": "send",
                            "from": ord_spec["from"],
                            "to": ord_spec["to"],
                            "percent": ord_spec["percent"],
                            "fleet_tag": ord_spec.get("fleet_tag"),
                        }
                    )
                elif ord_spec["kind"] == "redir":
                    ftag = ord_spec["fleet_tag"]
                    sim_fid = fleet_tag_to_sim_id.get(ftag)
                    dst_pid = tag_to_pid[ord_spec["to"]]
                    if sim_fid is not None and sim_fid in sim.fleets:
                        owner = sim.fleets[sim_fid].owner
                        orders_by_player[owner].append(RedirOrder(fleet_id=sim_fid, dst_id=dst_pid))
                    executed_orders.append(
                        {
                            "t_scheduled": ord_spec["t"],
                            "t_actual": round(t_now, 4),
                            "kind": "redir",
                            "fleet_tag": ftag,
                            "to": ord_spec["to"],
                        }
                    )
            prev_fids = set(sim.fleets.keys())
            sim.done = False
            sim._winner = 0
            sim.step(orders_by_player)
            if send_tags_ordered:
                new_fleets = [sim.fleets[fid] for fid in sorted(sim.fleets) if fid not in prev_fids]
                used = set()
                for owner, ftag, src_pid, dst_pid in send_tags_ordered:
                    for f in new_fleets:
                        if f.id not in used and f.owner == owner and f.source == src_pid and f.target == dst_pid:
                            fleet_tag_to_sim_id[ftag] = f.id
                            used.add(f.id)
                            break

        results.append(
            {
                "name": sc["name"],
                "description": sc["description"],
                "duration": sc["duration"],
                "sample_dt": sample_dt,
                "initial_planets": sc["planets"],
                "orders": executed_orders,
                "samples": samples,
            }
        )

    return {
        "format_version": 1,
        "source": "galcon_sim_self_check",
        "sample_dt": sample_dt,
        "scenarios": results,
    }


def _neutral_arrival_window(samples: Sequence[Dict[str, Any]], tag: str) -> Tuple[Optional[float], Optional[float]]:
    """For an initially neutral planet, find first and last tick where ship count or owner changes."""
    first_t: Optional[float] = None
    last_t: Optional[float] = None
    prev_ships: Optional[float] = None
    prev_owner: Optional[int] = None
    for s in samples:
        p = next(pl for pl in s["planets"] if pl["tag"] == tag)
        ships = float(p["ships"])
        owner = int(p["owner"])
        if prev_ships is not None:
            if owner != prev_owner or (prev_owner == 0 and abs(ships - prev_ships) > 1e-3):
                if first_t is None:
                    first_t = float(s["t"])
                last_t = float(s["t"])
        prev_ships = ships
        prev_owner = owner
    return first_t, last_t


def compare_scenario(
    scenario: Dict[str, Any],
    *,
    use_cpp: Optional[bool] = None,
    use_g2_radii: bool = False,
    rules_profile: Union[str, RulesProfile] = "g2_classic",
    substeps: Optional[int] = None,
) -> ScenarioReport:
    """Replay a scenario in GalconSim and compute detailed divergence metrics against the trace."""
    g2_samples = scenario["samples"]
    sim_samples, max_radius_err = replay_scenario_in_sim(
        scenario,
        use_cpp=use_cpp,
        use_g2_radii=use_g2_radii,
        rules_profile=rules_profile,
        substeps=substeps,
    )

    max_ship_err = 0.0
    ship_err_sum = 0.0
    ship_err_count = 0
    worst_ship_step = 0
    worst_ship_planet = ""
    owner_mismatches = 0
    first_owner_mismatch: Optional[Tuple[int, float, str, int, int]] = None

    centroid_sq_sum = 0.0
    centroid_max = 0.0
    centroid_count = 0

    for step_idx, (gs, ss) in enumerate(zip(g2_samples, sim_samples)):
        g_map = {p["tag"]: p for p in gs["planets"]}
        s_map = {p["tag"]: p for p in ss["planets"]}
        for tag, gp in g_map.items():
            sp = s_map[tag]
            err = abs(float(gp["ships"]) - float(sp["ships"]))
            ship_err_sum += err
            ship_err_count += 1
            if err > max_ship_err:
                max_ship_err = err
                worst_ship_step = step_idx
                worst_ship_planet = tag
            if int(gp["owner"]) != int(sp["owner"]):
                owner_mismatches += 1
                if first_owner_mismatch is None:
                    first_owner_mismatch = (
                        step_idx,
                        float(gs["t"]),
                        tag,
                        int(gp["owner"]),
                        int(sp["owner"]),
                    )

        # Match fleets by (owner, target) using nearest-neighbor greedily when counts agree.
        raw_g_fleets = gs.get("fleets", [])
        g_fleets = raw_g_fleets if isinstance(raw_g_fleets, list) else []
        raw_s_fleets = ss.get("fleets", [])
        s_fleets = raw_s_fleets if isinstance(raw_s_fleets, list) else []
        used_s = set()
        for gf in g_fleets:
            best_j = None
            best_d = 1e18
            for j, sf in enumerate(s_fleets):
                if j in used_s:
                    continue
                if int(sf["owner"]) == int(gf["owner"]) and str(sf["target"]) == str(gf["target"]):
                    d = math.hypot(float(gf["x"]) - float(sf["x"]), float(gf["y"]) - float(sf["y"]))
                    if d < best_d:
                        best_d = d
                        best_j = j
            if best_j is not None:
                used_s.add(best_j)
                centroid_sq_sum += best_d * best_d
                centroid_max = max(centroid_max, best_d)
                centroid_count += 1

    # Final tick max ship error
    g_last = {p["tag"]: p for p in g2_samples[-1]["planets"]}
    s_last = {p["tag"]: p for p in sim_samples[-1]["planets"]}
    final_ship_err = max(abs(float(g_last[t]["ships"]) - float(s_last[t]["ships"])) for t in g_last)

    # Arrival timing stats on all initially-neutral target planets that received hits
    arrivals: List[ArrivalStats] = []
    for p0 in g2_samples[0]["planets"]:
        if int(p0["owner"]) == 0:
            tag = p0["tag"]
            g_first, g_last_t = _neutral_arrival_window(g2_samples, tag)
            s_first, s_last_t = _neutral_arrival_window(sim_samples, tag)
            if g_first is not None or s_first is not None:
                df = (s_first - g_first) if (s_first is not None and g_first is not None) else None
                dl = (s_last_t - g_last_t) if (s_last_t is not None and g_last_t is not None) else None
                g_sp = (g_last_t - g_first) if (g_first is not None and g_last_t is not None) else None
                s_sp = (s_last_t - s_first) if (s_first is not None and s_last_t is not None) else None
                arrivals.append(
                    ArrivalStats(
                        tag=tag,
                        g2_first_t=g_first,
                        sim_first_t=s_first,
                        g2_last_t=g_last_t,
                        sim_last_t=s_last_t,
                        delta_first_t=df,
                        delta_last_t=dl,
                        g2_spread=g_sp,
                        sim_spread=s_sp,
                    )
                )

    return ScenarioReport(
        name=scenario["name"],
        num_samples=len(g2_samples),
        max_radius_err=max_radius_err,
        max_ship_err=max_ship_err,
        mean_ship_err=ship_err_sum / max(1, ship_err_count),
        final_ship_err=final_ship_err,
        worst_ship_step=worst_ship_step,
        worst_ship_planet=worst_ship_planet,
        owner_mismatches=owner_mismatches,
        first_owner_mismatch=first_owner_mismatch,
        fleet_centroid_rms=math.sqrt(centroid_sq_sum / centroid_count) if centroid_count else None,
        fleet_centroid_max=centroid_max if centroid_count else None,
        fleet_pairs_matched=centroid_count,
        arrivals=arrivals,
    )


def print_report(
    reports: Sequence[ScenarioReport],
    *,
    verbose: bool = False,
    use_cpp: Optional[bool] = None,
    rules_profile: Optional[Union[str, RulesProfile]] = None,
) -> None:
    if use_cpp is False:
        backend = "Python"
    elif HAS_FAST_SIM_CPP:
        backend = "C++ (sim_core.cpp)"
    else:
        backend = "Python fallback"
    prof_tag = ""
    if rules_profile is not None:
        prof_tag = f" | {get_rules_profile(rules_profile).name}"
    print(f"=== Galcon 2 vs. GalconSim Physics Parity Report [{backend}{prof_tag}] ===")
    header = (
        f"{'Scenario':<25} {'dR_max':>6} {'ShipMax':>8} {'ShipEnd':>8} "
        f"{'OwnErr':>6} {'PosRMS':>7} {'dT_1st':>8} {'dT_end':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        pos_s = f"{r.fleet_centroid_rms:7.2f}" if r.fleet_centroid_rms is not None else "    n/a"
        dt1 = "     n/a"
        dt2 = "     n/a"
        if r.arrivals:
            a0 = r.arrivals[0]
            if a0.delta_first_t is not None:
                dt1 = f"{a0.delta_first_t:+7.2f}s"
            if a0.delta_last_t is not None:
                dt2 = f"{a0.delta_last_t:+7.2f}s"
        print(
            f"{r.name:<25} {r.max_radius_err:6.3f} {r.max_ship_err:8.3f} {r.final_ship_err:8.3f} "
            f"{r.owner_mismatches:6d} {pos_s} {dt1} {dt2}"
        )
        if verbose:
            print(
                f"   worst ship err: {r.max_ship_err:.3f} on '{r.worst_ship_planet}' @ step {r.worst_ship_step} "
                f"| fleet_pos_max={r.fleet_centroid_max if r.fleet_centroid_max is not None else 'n/a'}"
            )
            if r.first_owner_mismatch is not None:
                st, tm, tg, go, so = r.first_owner_mismatch
                print(f"   first owner mismatch: '{tg}' @ step {st} (t={tm:.2f}s) G2={go} vs Sim={so}")
            for a in r.arrivals:
                print(
                    f"   arrival '{a.tag}': G2=[{a.g2_first_t}..{a.g2_last_t}] (spread={a.g2_spread}) "
                    f"vs Sim=[{a.sim_first_t}..{a.sim_last_t}] (spread={a.sim_spread})"
                )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify GalconSim parity against Galcon 2 probe traces.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", type=Path, help="Path to a recorded probe JSON trace.")
    src.add_argument(
        "--from-log",
        nargs="?",
        const="AUTO",
        help="Extract latest probe block from Galcon 2 cuzcode.log (optional explicit path).",
    )
    src.add_argument(
        "--self-check",
        action="store_true",
        help="Generate a trace with GalconSim itself and verify 0.0 divergence end-to-end.",
    )
    parser.add_argument("--save-trace", type=Path, help="Save extracted/generated trace JSON to this path.")
    parser.add_argument("--json-out", type=Path, help="Write structured parity report JSON to this path.")
    parser.add_argument("--use-python", action="store_true", help="Force pure-Python sim fallback instead of C++.")
    parser.add_argument(
        "--use-g2-radii",
        action="store_true",
        help="Use G2's logged planet_r values directly to isolate flight/combat diffs from radius diffs.",
    )
    parser.add_argument(
        "--rules-profile",
        default="g2_classic",
        help="Physics rules profile to use: g2_classic (default) or g3_standard.",
    )
    parser.add_argument(
        "--sample-dt",
        type=float,
        default=0.05,
        help="Sample timestep for --self-check (default: 0.05s = 20 Hz).",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=None,
        help="Explicit physics substeps per sample step (default: auto from sample_dt/0.05).",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Print per-scenario arrival & mismatch details.")
    args = parser.parse_args(argv)

    use_cpp = False if args.use_python else None
    prof = get_rules_profile(args.rules_profile)

    if args.self_check:
        payload = generate_sim_trace(
            sample_dt=float(args.sample_dt),
            use_cpp=use_cpp,
            rules_profile=prof,
            substeps=max(1, int(args.substeps)) if args.substeps is not None else 1,
        )
    elif args.from_log is not None:
        log_path = find_default_g2_log() if args.from_log == "AUTO" else Path(args.from_log)
        if log_path is None or not log_path.is_file():
            print(
                "Could not auto-locate Galcon 2 cuzcode.log. Pass --from-log <path> explicitly.",
                file=sys.stderr,
            )
            return 2
        print(f"Reading probe trace from {log_path} ...")
        payload = extract_probe_json_from_log(log_path)
    else:
        payload = json.loads(args.trace.read_text(encoding="utf-8"))

    if args.save_trace is not None:
        args.save_trace.parent.mkdir(parents=True, exist_ok=True)
        args.save_trace.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved trace JSON to {args.save_trace}")

    reports = [
        compare_scenario(
            sc,
            use_cpp=use_cpp,
            use_g2_radii=args.use_g2_radii,
            rules_profile=prof,
            substeps=args.substeps,
        )
        for sc in payload["scenarios"]
    ]
    print_report(reports, verbose=args.verbose, use_cpp=use_cpp, rules_profile=prof)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in reports], indent=2),
            encoding="utf-8",
        )
        print(f"Saved parity report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
