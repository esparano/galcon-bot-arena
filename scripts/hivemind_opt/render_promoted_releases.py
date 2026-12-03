"""Auto-generate PROMOTED_RELEASES.md directly from profiles/history.json.

Computes an Estimated Overall Elo for every release via Balanced Joint Bradley-Terry MLE
(2/3 C++ anchors + 1/3 direct mirror within each codebase/map era) anchored directly to
the repo's calibrated EloLadder files in ``ladders/`` (where ``bot:random = 0.0``).

Worktree-portable: resolves all paths relative to this repository root.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
HIVEMIND_DIR = REPO_ROOT / "galcon_bot_arena" / "bots" / "hivemind"
DEFAULT_HISTORY_PATH = HIVEMIND_DIR / "profiles" / "history.json"
DEFAULT_OUT_PATH = HIVEMIND_DIR / "PROMOTED_RELEASES.md"
DEFAULT_LADDERS_DIR = REPO_ROOT / "ladders"

ELO_SCALE = 400.0 / math.log(10.0)
TOP4_OPPS = ("waffleopt", "waffle", "sparky", "sparkyn")

_FALLBACK_LADDER_ELOS: Dict[str, Dict[str, float]] = {
    "redir_on": {
        "waffleopt": 1244.7,
        "waffle": 1181.7,
        "sparkyn": 1104.6,
        "sparky": 1016.5,
    },
    "redir_off": {
        "sparkyn": 1221.7,
        "waffle": 1212.8,
        "waffleopt": 1181.5,
        "sparky": 1140.0,
    },
}

_BASELINE_TOP4_WRS: Dict[str, Dict[str, float]] = {
    "redir_on": {"waffleopt": 0.225, "waffle": 0.200, "sparky": 0.275, "sparkyn": 0.250},
    "redir_off": {"waffleopt": 0.300, "waffle": 0.400, "sparky": 0.4333, "sparkyn": 0.350},
}


def _load_anchor_elos(ladders_dir: Path, mode: str) -> Dict[str, float]:
    fname = (
        "g2_480x320_16p_sym_ns0-45_np15-100_t240_redir.json"
        if mode == "redir_on"
        else "g2_480x320_16p_sym_ns0-45_np15-100_t240_noredir.json"
    )
    p = ladders_dir / fname
    if p.is_file():
        try:
            est = json.loads(p.read_text(encoding="utf-8"))["ladder"]["estimates"]
            return {o: float(est[f"bot:{o}"]["elo"]) for o in TOP4_OPPS}
        except Exception:
            pass
    return dict(_FALLBACK_LADDER_ELOS[mode])


def _version_tuple(ver: str) -> Tuple[int, int, int]:
    core = ver[:-3] if ver.endswith("-nr") else ver
    parts = core.split(".")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _infer_codebase(rel: Dict[str, Any]) -> str:
    if rel.get("codebase"):
        return str(rel["codebase"])
    ver = str(rel["version"])
    vt = _version_tuple(ver)
    if ver.endswith("-nr"):
        return "8d27e71" if vt >= (1, 0, 6) else "36b61e6"
    return "8d27e71" if vt >= (1, 0, 8) else "36b61e6"


def _compute_overall_elos(
    rels: List[Dict[str, Any]],
    mode: str,
    anchor_elos: Dict[str, float],
) -> Dict[str, float]:
    """Balanced Joint Bradley-Terry MLE anchored on calibrated repo ladder Top-4 C++ Elos."""
    n = len(rels)
    if n == 0:
        return {}

    edges: List[Tuple[int, Any, bool, float, float]] = []
    for i, r in enumerate(rels):
        same_cb_as_prev = i > 0 and _infer_codebase(r) == _infer_codebase(rels[i - 1])
        if "anchors_pooled_top4" in r:
            g_opp = float(min(int(r["gate_pooled_multimap"]["pairs_per_opp"]) * 2, 960))
            by = r["anchors_pooled_top4"]["by_opp"]
            for o in TOP4_OPPS:
                edges.append((i, anchor_elos[o], True, float(by[o]["cand_wr"]) * g_opp, g_opp))
            if same_cb_as_prev:
                for o in TOP4_OPPS:
                    edges.append((i - 1, anchor_elos[o], True, float(by[o]["inc_wr"]) * g_opp, g_opp))
        elif "anchors" in r and all(o in r["anchors"] for o in TOP4_OPPS):
            anc = r["anchors"]
            for o in TOP4_OPPS:
                g_opp = float(anc[o]["games"])
                edges.append((i, anchor_elos[o], True, float(anc[o]["win_rate"]) * g_opp, g_opp))
        else:
            for o, wr in _BASELINE_TOP4_WRS[mode].items():
                edges.append((i, anchor_elos[o], True, wr * 40.0, 40.0))

        if "gate_vs_incumbent" in r and same_cb_as_prev:
            g = r["gate_vs_incumbent"]
            if "anchors_pooled_top4" in r:
                cpp_tot = 4.0 * float(min(int(r["gate_pooled_multimap"]["pairs_per_opp"]) * 2, 960))
            elif "anchors" in r and all(o in r["anchors"] for o in TOP4_OPPS):
                cpp_tot = float(sum(r["anchors"][o]["games"] for o in TOP4_OPPS))
            else:
                cpp_tot = 160.0
            w_mir = min(float(g["games"]), 0.5 * cpp_tot)
            edges.append((i, i - 1, False, float(g["win_rate"]) * w_mir, w_mir))

    R = [1200.0] * n
    for _ in range(150):
        grad = [0.0] * n
        hess = [0.0] * n
        for i, tgt, is_fix, w, g_cnt in edges:
            r_tgt = float(tgt) if is_fix else R[int(tgt)]
            diff = max(-40.0, min(40.0, (R[i] - r_tgt) / ELO_SCALE))
            p = 1.0 / (1.0 + math.exp(-diff))
            d_g = (w - g_cnt * p) / ELO_SCALE
            d_h = g_cnt * p * (1.0 - p) / (ELO_SCALE * ELO_SCALE)
            grad[i] += d_g
            hess[i] += d_h
            if not is_fix:
                j = int(tgt)
                grad[j] -= d_g
                hess[j] += d_h
        for i in range(n):
            R[i] += grad[i] / max(hess[i], 1e-9)

    return {str(rels[i]["version"]): R[i] for i in range(n)}


def _profile_link(profile_name: str) -> str:
    return f"[`{profile_name}`](profiles/{profile_name})"


def _esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_row(rel: Dict[str, Any], est_elo: float) -> str:
    ver = str(rel["version"])
    prof = str(rel.get("profile", f"v{ver}.json"))
    ver_cell = f"**`v{ver}`** ({_profile_link(prof)})"
    codebase = f"`{_infer_codebase(rel)}`"
    elo_cell = f"**~{est_elo:.0f}**"
    ts = str(rel.get("timestamp", ""))[:16].replace("T", " ") + "Z" if rel.get("timestamp") else "—"
    disc = _esc(str(rel.get("discovered_by", "Initial")))
    notes = _esc(str(rel.get("notes", "")))

    if "gate_vs_incumbent" not in rel and "gate_pooled_multimap" not in rel:
        return (
            f"| {ver_cell} | {codebase} | {elo_cell} | Baseline | — | — | — | — | {disc} | {ts} — {notes} |"
        )

    if rel.get("gate_type") == "pooled_multimap_bt_gate" or "gate_pooled_multimap" in rel:
        gp = rel["gate_pooled_multimap"]
        comb = gp["combined"]
        mir = rel["gate_vs_incumbent"]
        top4 = rel["anchors_pooled_top4"]
        by = top4["by_opp"]

        gate_cell = "Pooled 16p+26p"
        gate_elo = (
            f"**{comb['elo_diff']:+.2f} ± {comb['ci95_half_width']:.2f}** "
            f"`[{comb['elo_low95']:+.1f}, {comb['elo_high95']:+.1f}]`"
        )
        p_opp = gp["pairs_per_opp"]
        cand_g = comb["cand_games_total"]
        tot_g = p_opp * 18
        games_cell = f"{cand_g:,} cand ({tot_g:,} tot)"

        mir_cell = f"{mir['elo_diff']:+.1f} ({mir['win_rate']*100:.1f}%, {mir['games']}g)"
        t4_mean = top4["cand_mean_wr"] * 100.0
        t4_delta = top4["delta_mean_wr"] * 100.0
        t4_detail = "/".join(f"{by[o]['cand_wr']*100:.1f}" for o in TOP4_OPPS)
        top4_cell = f"**{t4_mean:.2f}%** ({t4_delta:+.2f}pp; `{t4_detail}`)"

        s16 = gp.get("16p", {})
        s26 = gp.get("26p_botwar", {})
        map_note = (
            f"`16p {s16['elo_diff']:+.1f}`, `26p {s26['elo_diff']:+.1f}` — "
            if ("elo_diff" in s16 and "elo_diff" in s26)
            else ""
        )
        return (
            f"| {ver_cell} | {codebase} | {elo_cell} | {gate_cell} | {gate_elo} | {games_cell} | "
            f"{mir_cell} | {top4_cell} | {disc} | {map_note}{notes} |"
        )

    g = rel["gate_vs_incumbent"]
    is_mm = ("16p" in notes and "26p" in notes) or _version_tuple(ver) >= (1, 0, 8)
    gate_cell = "Mirror 16p+26p" if is_mm else "Mirror (16p)"
    gate_elo = (
        f"**{g['elo_diff']:+.1f} ± {g['ci95_half_width']:.1f}** "
        f"`[{g['elo_low95']:+.1f}, {g['elo_high95']:+.1f}]`"
    )
    games_cell = f"{g['games']:,}"
    mir_cell = f"{g['elo_diff']:+.1f} ({g['win_rate']*100:.1f}%)"

    anc = rel.get("anchors", {})
    if all(o in anc for o in TOP4_OPPS):
        wrs = [anc[o]["win_rate"] * 100.0 for o in TOP4_OPPS]
        mean4 = sum(wrs) / 4.0
        detail = "/".join(f"{w:.1f}" for w in wrs)
        top4_cell = f"**{mean4:.2f}%** (`{detail}`)"
    else:
        top4_cell = "—"

    return (
        f"| {ver_cell} | {codebase} | {elo_cell} | {gate_cell} | {gate_elo} | {games_cell} | "
        f"{mir_cell} | {top4_cell} | {disc} | {notes} |"
    )


def render_markdown(history: Dict[str, Any], ladders_dir: Path | None = None) -> str:
    ldir = ladders_dir or DEFAULT_LADDERS_DIR
    a_on = _load_anchor_elos(ldir, "redir_on")
    a_off = _load_anchor_elos(ldir, "redir_off")

    releases: List[Dict[str, Any]] = history.get("releases", [])
    on_rels = sorted(
        [r for r in releases if r.get("mode") == "redir_on"],
        key=lambda r: _version_tuple(str(r["version"])),
    )
    off_rels = sorted(
        [r for r in releases if r.get("mode") == "redir_off"],
        key=lambda r: _version_tuple(str(r["version"])),
    )

    on_elos = _compute_overall_elos(on_rels, "redir_on", a_on)
    off_elos = _compute_overall_elos(off_rels, "redir_off", a_off)

    cur_on = str(history.get("redir_on_version"))
    cur_off = str(history.get("redir_off_version"))

    lines: List[str] = [
        "# HiveMind Promoted Release History",
        "",
        "> Auto-generated from [`profiles/history.json`](profiles/history.json) via [`scripts/hivemind_opt/render_promoted_releases.py`](../../../scripts/hivemind_opt/render_promoted_releases.py).",
        "> See [`OPTIMIZATION.md`](OPTIMIZATION.md) for the full Pooled Multi-Map Gate protocol, seed ledger, and optimization playbook.",
        "",
        f"- **Current Redirects-ON Champion:** **`v{cur_on}`** (`~{on_elos.get(cur_on, 0):.0f}` Est. Overall Elo vs `bot:waffleopt {a_on['waffleopt']:.0f}`)",
        f"- **Current Redirects-OFF Champion:** **`v{cur_off}`** (`~{off_elos.get(cur_off, 0):.0f}` Est. Overall Elo vs `bot:sparkyn {a_off['sparkyn']:.0f}`)",
        f"- **Total Promoted Releases:** `{len(on_rels)}` Redirects-ON + `{len(off_rels)}` Redirects-OFF (`{len(releases)}` total including baselines)",
        "",
        "> [!NOTE]",
        "> **Column Guide:**",
        "> - **Est. Overall Elo:** Balanced Joint Bradley-Terry MLE (`2/3` Top-4 C++ anchors + `1/3` mirror within each codebase era) anchored directly to the repo's calibrated `ladders/*.json` scale (`bot:random = 0`). Early `36b61e6` anchors were `16p`-only (`40k`), while `8d27e71+` releases (`v1.0.8+`, `v1.0.6-nr+`) are evaluated on the harder `50% 16p + 50% 26p_botwar` pool.",
        "> - **Gate ΔElo vs Mirror ΔElo:** Under legacy mirror-only gates (`v1.0.1–v1.0.10`, `v1.0.1-nr–v1.0.5-nr`), both columns equal the direct H2H mirror gain vs the previous version. Under the **Pooled 16p+26p Gate** (`v1.0.6-nr+`, `v1.0.11+`), **Gate ΔElo** is the full `1/3` Incumbent + `2/3` Top-4 C++ joint BT Elo gain (the official PASS/FAIL metric), while **Mirror ΔElo** isolates only the `1/3` direct H2H component.",
        "",
        f"## Redirects-ON Track (`v1.0.0 → v{cur_on}`)",
        "",
        "| Version | Codebase | Est. Overall Elo | Gate Type | Gate ΔElo ± CI95 | Gate Games | Mirror ΔElo | Top-4 C++ WR (`wopt/wfl/spky/spyn`) | Discovered By | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r in on_rels:
        lines.append(_format_row(r, on_elos[str(r["version"])]))

    lines.extend(
        [
            "",
            "> [!NOTE]",
            "> **Retroactive Pooled Gate Audit (`112k`, `4,800g`):** `v1.0.9` passed the old mirror-only gate (`+34.3 Elo`) but regressed vs Top-4 C++ (`-1.25` to `-5.0pp` vs `v1.0.8`); the Pooled Multi-Map Gate (`1/3` Incumbent + `2/3` Top-4) cleanly **rejected `v1.0.9`** (`+13.92 ± 17.06 Elo`, CI crosses 0) and **validated `v1.0.10`** (`+46.63 ± 17.58 Elo`, `[+29.14, +64.31]`, Top-4 `+1.67pp`). All subsequent promotions (`v1.0.6-nr+`, `v1.0.11+`) passed the Pooled Multi-Map Gate directly.",
            "",
            f"## Redirects-OFF Track (`v1.0.0-nr → v{cur_off}`)",
            "",
            "| Version | Codebase | Est. Overall Elo | Gate Type | Gate ΔElo ± CI95 | Gate Games | Mirror ΔElo | Top-4 C++ WR (`wopt/wfl/spky/spyn`) | Discovered By | Notes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    for r in off_rels:
        lines.append(_format_row(r, off_elos[str(r["version"])]))

    lines.append("")
    return "\n".join(lines)


def regenerate(history_path: Path | None = None, out_path: Path | None = None) -> Path:
    hp = Path(history_path) if history_path else DEFAULT_HISTORY_PATH
    op = Path(out_path) if out_path else DEFAULT_OUT_PATH
    hist = json.loads(hp.read_text(encoding="utf-8"))
    md = render_markdown(hist, ladders_dir=DEFAULT_LADDERS_DIR)
    op.write_text(md, encoding="utf-8")
    return op


if __name__ == "__main__":
    hp_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    op_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    out = regenerate(hp_arg, op_arg)
    print(f"Generated {out} ({out.stat().st_size} bytes)")
