"""Promote a gated HiveMind candidate from a Pooled Multi-Map BT Gate JSON report.

Updates ``profiles/v{tag}.json``, ``profiles/latest_redir_{on,off}.json``,
``profiles/history.json``, ``bot.py`` version constants, and regenerates
``galcon_bot_arena/bots/hivemind/PROMOTED_RELEASES.md``.

Usage:
    python scripts/hivemind_opt/promote_from_pooled_report.py <report.json> <discovered_by> <notes> [--codebase <sha>]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from galcon_bot_arena.bots.hivemind import HiveMindParams

HIVEMIND_DIR = REPO_ROOT / "galcon_bot_arena" / "bots" / "hivemind"
PROFILES_DIR = HIVEMIND_DIR / "profiles"


def _detect_git_short_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote a passing Pooled Multi-Map Gate report.")
    parser.add_argument("report_path", type=Path, help="Path to gate report JSON.")
    parser.add_argument("discovered_by", help="Short optimizer/method label.")
    parser.add_argument("notes", help="Summary notes for history.json.")
    parser.add_argument("--codebase", default="", help="Git short SHA (auto-detected if omitted).")
    args = parser.parse_args()

    rep = json.loads(args.report_path.read_text(encoding="utf-8"))
    res = rep.get("gate_result") or rep.get("result") or rep
    assert res.get("passed") is True, f"Refusing to promote failed gate report: {args.report_path}"
    pc = res["pooled_combined"]
    assert float(pc["elo_diff"]) >= 15.0, f"Pool Elo {pc['elo_diff']} < 15.0"
    assert float(pc["ci95_half_width"]) < 15.0, f"CI hw {pc['ci95_half_width']} >= 15.0"

    allow_redirect = bool(rep.get("allow_redirect", res.get("allow_redirect")))
    cand = HiveMindParams.load_json(rep["candidate_path"])

    hist_path = PROFILES_DIR / "history.json"
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    if allow_redirect:
        cur_tag = str(hist.get("redir_on_version", "1.0.0"))
        maj, mn, pat = (int(x) for x in cur_tag.split("."))
        new_tag = f"{maj}.{mn}.{pat + 1}"
        mode = "redir_on"
        v_fname = f"v{new_tag}.json"
        latest_fname = "latest_redir_on.json"
        hist["redir_on_version"] = new_tag
        hist["current_version"] = new_tag
        bot_const = "HIVEMIND_VERSION_ON"
    else:
        cur_tag = str(hist.get("redir_off_version", "1.0.0-nr"))
        core = cur_tag[:-3] if cur_tag.endswith("-nr") else cur_tag
        maj, mn, pat = (int(x) for x in core.split("."))
        new_tag = f"{maj}.{mn}.{pat + 1}-nr"
        mode = "redir_off"
        v_fname = f"v{new_tag}.json"
        latest_fname = "latest_redir_off.json"
        hist["redir_off_version"] = new_tag
        bot_const = "HIVEMIND_VERSION_OFF"

    cand.save_json(PROFILES_DIR / v_fname)
    cand.save_json(PROFILES_DIR / latest_fname)

    entry = {
        "version": new_tag,
        "mode": mode,
        "codebase": args.codebase or _detect_git_short_sha(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": v_fname,
        "discovered_by": args.discovered_by,
        "gate_type": "pooled_multimap_bt_gate",
        "gate_pooled_multimap": {
            "seeds_used": res.get("seeds_used"),
            "pairs_per_opp": res.get("pairs_per_opp"),
            "incumbent_weight": res.get("incumbent_weight"),
            "cpp_pool": res.get("cpp_pool"),
            "combined": {
                k: pc[k]
                for k in (
                    "pairs_per_opp",
                    "cand_games_total",
                    "elo_diff",
                    "elo_low95",
                    "elo_high95",
                    "ci95_half_width",
                    "cand_pool_wr",
                    "inc_pool_wr",
                    "delta_pool_wr",
                )
            },
            "16p": {
                k: res["pooled_16p"][k]
                for k in ("elo_diff", "elo_low95", "elo_high95", "ci95_half_width", "delta_pool_wr")
            },
            "26p_botwar": {
                k: res["pooled_26p_botwar"][k]
                for k in ("elo_diff", "elo_low95", "elo_high95", "ci95_half_width", "delta_pool_wr")
            },
            "elapsed_sec": res.get("elapsed_sec"),
        },
        "gate_vs_incumbent": pc["mirror_vs_incumbent"],
        "anchors_pooled_top4": pc["cpp_top4_summary"],
        "notes": args.notes,
    }
    hist["releases"].append(entry)
    hist_path.write_text(json.dumps(hist, indent=2) + "\n", encoding="utf-8")

    bot_py = HIVEMIND_DIR / "bot.py"
    txt = bot_py.read_text(encoding="utf-8")
    old_line = f'{bot_const} = "{cur_tag}"'
    new_line = f'{bot_const} = "{new_tag}"'
    if old_line in txt:
        txt = txt.replace(old_line, new_line, 1)
    if allow_redirect:
        old_main = f'HIVEMIND_VERSION = "{cur_tag}"'
        new_main = f'HIVEMIND_VERSION = "{new_tag}"'
        if old_main in txt:
            txt = txt.replace(old_main, new_main, 1)
    bot_py.write_text(txt, encoding="utf-8")

    try:
        from render_promoted_releases import regenerate as regenerate_releases_md

        rel_md = regenerate_releases_md(hist_path)
        print(f"UPDATED RELEASE TABLE: {rel_md}")
    except Exception as exc:
        print(f"WARNING: failed to regenerate PROMOTED_RELEASES.md: {exc}")

    print(f"PROMOTED (POOLED GATE): v{new_tag}")


if __name__ == "__main__":
    main()
