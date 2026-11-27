"""Analyze Galcon 2 spawn cloud & 60 Hz settling data from probes/mod_spawn_probe.lua.

Usage:
    python -m probes.analyze_spawn --from-log --save-trace probes/traces/g2_spawn.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from probes.verify_physics import find_default_g2_log


def extract_spawn_json_from_log(log_path: Path) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    begin_re = re.compile(r"G2_SPAWN_PROBE_BEGIN:(\d+)")
    chunk_re = re.compile(r"G2_SPAWN_PROBE_CHUNK:(\d+):(.*)")
    end_re = re.compile(r"G2_SPAWN_PROBE_END:(\d+)")

    blocks: List[Tuple[int, Dict[int, str], int]] = []
    cur_expected: Optional[int] = None
    cur_chunks: Dict[int, str] = {}
    for line in text.splitlines():
        m = begin_re.search(line)
        if m:
            cur_expected = int(m.group(1))
            cur_chunks = {}
            continue
        if cur_expected is not None:
            mc = chunk_re.search(line)
            if mc:
                cur_chunks[int(mc.group(1))] = mc.group(2)
                continue
            me = end_re.search(line)
            if me:
                blocks.append((cur_expected, cur_chunks, int(me.group(1))))
                cur_expected = None
                cur_chunks = {}

    if not blocks:
        raise ValueError(f"No G2_SPAWN_PROBE_BEGIN..END block found in {log_path}")

    exp, chunks, exp_len = blocks[-1]
    raw = "".join(chunks[i] for i in range(1, exp + 1))
    if len(raw) != exp_len:
        print(f"[warn] len={len(raw)} != expected {exp_len}", file=sys.stderr)
    return json.loads(raw)


def _stats(vals: Sequence[float]) -> Tuple[float, float, float, float]:
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    return mean, math.sqrt(var), min(vals), max(vals)


def analyze(payload: Dict[str, Any]) -> None:
    print(f"g2.search('ship') probe: {payload.get('ship_search_info')}\n")

    print("=== PART A: SINGLE-SHIP SPAWN DISTRIBUTION (100 launches each) ===")
    for job in payload["jobs"]:
        if job["kind"] != "single":
            continue
        sx, sy, sr = job["src"]["x"], job["src"]["y"], job["src"]["r"]
        tx, ty = job["dst"]["x"], job["dst"]["y"]
        dir_ang = math.atan2(ty - sy, tx - sx)
        ux, uy = math.cos(dir_ang), math.sin(dir_ang)
        px, py = -uy, ux

        print(f"\n-- {job['name']} (src=({sx},{sy},r={sr}), target_ang={math.degrees(dir_ang):.1f} deg, N={len(job['trials'])}) --")
        for frame_idx in (0, 1, 2, 5, 10):
            radii, alongs, perps, rel_angs, ts = [], [], [], [], []
            for tr in job["trials"]:
                row = next((r for r in tr if r["f"] == frame_idx), None)
                if not row or row["x"] is None:
                    continue
                dx = row["x"] - sx
                dy = row["y"] - sy
                radii.append(math.hypot(dx, dy))
                alongs.append(dx * ux + dy * uy)
                perps.append(dx * px + dy * py)
                ang = math.atan2(dy, dx) - dir_ang
                while ang > math.pi:
                    ang -= 2 * math.pi
                while ang < -math.pi:
                    ang += 2 * math.pi
                rel_angs.append(math.degrees(ang))
                ts.append(row["t"])
            if not radii:
                continue
            rm, rs, rmin, rmax = _stats(radii)
            am, astd, amin, amax = _stats(alongs)
            pm, ps, pmin, pmax = _stats(perps)
            angm, angs, angmin, angmax = _stats(rel_angs)
            t_mean = sum(ts) / len(ts)
            print(
                f"  f={frame_idx:2d} (t={t_mean:5.3f}s) | "
                f"dist_from_src: {rm:6.2f}±{rs:4.2f} [{rmin:5.2f}..{rmax:5.2f}] (r-src_r={rm-sr:+5.2f}) | "
                f"along: {am:6.2f} [{amin:5.2f}..{amax:5.2f}] | "
                f"perp: {pm:+5.2f}±{ps:4.2f} [{pmin:+5.2f}..{pmax:+5.2f}] | "
                f"ang: [{angmin:+6.1f}..{angmax:+6.1f}] deg"
            )

    print("\n=== PART B: MULTI-SHIP SPAWN & 60 HZ SETTLING CURVES (15 launches each) ===")
    for job in payload["jobs"]:
        if job["kind"] != "multi":
            continue
        sx, sy, sr = job["src"]["x"], job["src"]["y"], job["src"]["r"]
        print(f"\n-- {job['name']} (ships={job['ships']}, src_r={sr}, N={len(job['trials'])}) --")
        for f_idx in (0, 1, 2, 3, 4, 5, 8, 12, 18, 24, 30):
            dxs, dys, rs, ts = [], [], [], []
            for tr in job["trials"]:
                row = next((r for r in tr if r["f"] == f_idx), None)
                if not row or row["x"] is None:
                    continue
                dxs.append(row["x"] - sx)
                dys.append(row["y"] - sy)
                rs.append(row["r"])
                ts.append(row["t"])
            if not dxs:
                continue
            dxm, dxs_std, dxmin, dxmax = _stats(dxs)
            dym, dys_std, _, _ = _stats(dys)
            rm, rs_std, rmin, rmax = _stats(rs)
            t_mean = sum(ts) / len(ts)
            # Expected free-flight progress at 40 u/s from frame 0
            print(
                f"  f={f_idx:2d} (t={t_mean:5.3f}s) | "
                f"dx_from_center={dxm:6.2f}±{dxs_std:4.2f} (dx_surf={dxm-sr:+6.2f}, [{dxmin-sr:+5.1f}..{dxmax-sr:+5.1f}]) | "
                f"dy={dym:+5.2f}±{dys_std:4.2f} | "
                f"fleet_r={rm:5.2f}±{rs_std:4.2f} [{rmin:5.2f}..{rmax:5.2f}]"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze G2 spawn probe data.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-log", nargs="?", const="AUTO")
    src.add_argument("--trace", type=Path)
    parser.add_argument("--save-trace", type=Path)
    args = parser.parse_args(argv)

    if args.from_log is not None:
        log_path = find_default_g2_log() if args.from_log == "AUTO" else Path(args.from_log)
        if log_path is None or not log_path.is_file():
            print("Could not locate cuzcode.log", file=sys.stderr)
            return 2
        payload = extract_spawn_json_from_log(log_path)
    else:
        payload = json.loads(args.trace.read_text(encoding="utf-8"))

    if args.save_trace is not None:
        args.save_trace.parent.mkdir(parents=True, exist_ok=True)
        args.save_trace.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved spawn trace to {args.save_trace}")

    analyze(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
