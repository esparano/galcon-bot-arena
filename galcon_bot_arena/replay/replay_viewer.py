"""Shared 20 Hz HTML5 replay recorder & generator for Galcon (C++17 multi-ship simulator).

Provides the shared HTML template, bundled ship/spark sprites, optional local Galcon 2 sprite
loader, order-preserving landing matcher, ``render_replay_html``, and ``record_sim_match_20hz``
for recording simultaneous-tick ``GalconSim`` bot matches.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from galcon_bot_arena.sim import (
    DEFAULT_FLEET_SPEED,
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    DEFAULT_MAX_TICKS,
    DEFAULT_PHYSICS_SUBSTEPS,
    DEFAULT_TICK_DT,
    NEUTRAL_PROD_MAX,
    NEUTRAL_PROD_MIN,
    NEUTRAL_SHIPS_MAX,
    NEUTRAL_SHIPS_MIN,
    GalconSim,
    HAS_FAST_SIM_CPP,
    Order,
    RedirOrder,
    SendOrder,
    generate_galcon_map,
    resolve_map_dimensions,
    step_physics_cpp,
)

TEMPLATE_PATH = Path(__file__).with_name("replay_viewer_template.html")
BUNDLED_ASSETS_DIR = Path(__file__).with_name("assets")

BUNDLED_SHIP_SKINS: Tuple[Tuple[str, str, str], ...] = (
    ("classic", "Classic Hollow", "ship-classic.png"),
)

G2_SHIP_SKINS: Tuple[Tuple[str, str, str], ...] = (
    ("classic", "G2 Classic (ship-0)", "ship-0.png"),
)

DEFAULT_G2_DATA_DIRS: Tuple[Path, ...] = (
    Path("/mnt/c/Program Files (x86)/Steam/steamapps/common/Galcon 2/data"),
    Path("/mnt/c/Program Files/Steam/steamapps/common/Galcon 2/data"),
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\Galcon 2\data"),
    Path(r"C:\Program Files\Steam\steamapps\common\Galcon 2\data"),
)


def find_g2_data_dir(explicit_dir: Optional[str | os.PathLike] = None) -> Optional[Path]:
    """Return the first existing Galcon 2 ``data/`` directory containing ``ship-0.png``."""
    candidates: List[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get("GALCON2_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if explicit_dir is None and not env_dir:
        candidates.extend(DEFAULT_G2_DATA_DIRS)
    for path in candidates:
        try:
            if (path / "ship-0.png").is_file():
                return path
        except OSError:
            continue
    return None


def _tint_g2_sprite(png_path: Path, rgb: Tuple[int, int, int]) -> str:
    """Alpha-key a black-background grayscale G2 glow sprite into a neon-tinted PNG data URI."""
    from PIL import Image

    im = Image.open(png_path).convert("L")
    w, h = im.size
    out = Image.new("RGBA", (w, h))
    src = im.load()
    dst = out.load()
    r0, g0, b0 = rgb
    for y in range(h):
        for x in range(w):
            v = src[x, y] / 255.0
            if v <= 0.004:
                dst[x, y] = (0, 0, 0, 0)
            else:
                core = (v ** 3) * 0.42
                r = int(min(255, round(r0 + (255 - r0) * core)))
                g = int(min(255, round(g0 + (255 - g0) * core)))
                b = int(min(255, round(b0 + (255 - b0) * core)))
                a = int(min(255, round(v * 255)))
                dst[x, y] = (r, g, b, a)
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _alpha_key_g2_color_fx(png_path: Path) -> str:
    """Convert a black-background RGB G2 effect sprite into an RGBA data URI."""
    from PIL import Image

    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    out = Image.new("RGBA", (w, h))
    src = im.load()
    dst = out.load()
    for y in range(h):
        for x in range(w):
            r, g, b = src[x, y]
            m = max(r, g, b)
            if m <= 3:
                dst[x, y] = (0, 0, 0, 0)
            else:
                scale = 255.0 / m
                dst[x, y] = (
                    min(255, int(round(r * scale))),
                    min(255, int(round(g * scale))),
                    min(255, int(round(b * scale))),
                    m,
                )
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


G2_PLAYER_RGB: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("p1", (74, 158, 255)),
    ("p2", (255, 92, 92)),
    ("p3", (52, 211, 153)),
    ("p4", (251, 191, 36)),
    ("p_purple", (168, 85, 247)),
    ("p_orange", (251, 146, 60)),
)


def load_g2_sprites(
    g2_data_dir: Optional[str | os.PathLike] = None,
    use_bundled: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Load ship and spark sprites for the HTML replay viewer."""
    try:
        import PIL  # noqa: F401
    except ImportError:
        return {"ships": {}, "fx": {}}

    explicit_g2 = g2_data_dir is not None or bool(os.environ.get("GALCON2_DATA_DIR"))
    if explicit_g2:
        g2_root = find_g2_data_dir(g2_data_dir)
        if g2_root is not None:
            assets: Dict[str, Dict[str, Any]] = {"ships": {}, "fx": {}}
            for key, label, fname in G2_SHIP_SKINS:
                fpath = g2_root / fname
                if fpath.is_file():
                    ship_entry: Dict[str, Any] = {"label": label, "file": fname}
                    for pk, rgb in G2_PLAYER_RGB:
                        ship_entry[pk] = _tint_g2_sprite(fpath, rgb)
                    assets["ships"][key] = ship_entry
            spark_path = g2_root / "spark.png"
            spark_glow_path = g2_root / "spark-1.png"
            if spark_path.is_file():
                assets["fx"]["spark_hostile"] = _alpha_key_g2_color_fx(spark_path)
            if spark_glow_path.is_file():
                assets["fx"]["spark_glow"] = _alpha_key_g2_color_fx(spark_glow_path)
            return assets

    if use_bundled and (BUNDLED_ASSETS_DIR / "ship-classic.png").is_file():
        assets = {"ships": {}, "fx": {}}
        for key, label, fname in BUNDLED_SHIP_SKINS:
            fpath = BUNDLED_ASSETS_DIR / fname
            if fpath.is_file():
                ship_entry = {"label": label, "file": fname}
                for pk, rgb in G2_PLAYER_RGB:
                    ship_entry[pk] = _tint_g2_sprite(fpath, rgb)
                assets["ships"][key] = ship_entry
        spark_path = BUNDLED_ASSETS_DIR / "spark.png"
        spark_glow_path = BUNDLED_ASSETS_DIR / "spark-glow.png"
        if spark_path.is_file():
            assets["fx"]["spark_hostile"] = _alpha_key_g2_color_fx(spark_path)
        if spark_glow_path.is_file():
            assets["fx"]["spark_glow"] = _alpha_key_g2_color_fx(spark_glow_path)
        return assets

    return {"ships": {}, "fx": {}}


def _find_landed_units(
    before_units: Sequence[Sequence[float]],
    before_headings: Sequence[Sequence[float]],
    after_units: Sequence[Sequence[float]],
    step_dist: float,
) -> List[Tuple[float, float]]:
    """Order-preserving DP match over a single substep to identify landed unit coordinates."""
    n = len(before_units)
    m = len(after_units)
    if m >= n:
        return []
    if m == 0:
        return [(float(u[0]), float(u[1])) for u in before_units]

    inf = 1e18
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    take = [[False] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = 0.0
    for i in range(1, n + 1):
        u = before_units[i - 1]
        h = before_headings[i - 1]
        px = float(u[0]) + step_dist * float(h[0])
        py = float(u[1]) + step_dist * float(h[1])
        for j in range(1, min(i, m) + 1):
            best = dp[i - 1][j]
            chose = False
            b = after_units[j - 1]
            dx = px - float(b[0])
            dy = py - float(b[1])
            c = dp[i - 1][j - 1] + dx * dx + dy * dy
            if c < best:
                best = c
                chose = True
            dp[i][j] = best
            take[i][j] = chose

    matched = set()
    i, j = n, m
    while j > 0 and i > 0:
        if take[i][j]:
            matched.add(i - 1)
            i -= 1
            j -= 1
        else:
            i -= 1
    return [(float(before_units[k][0]), float(before_units[k][1])) for k in range(n) if k not in matched]


def render_replay_html(
    replays: Sequence[Dict[str, Any]],
    g2_data_dir: Optional[str | os.PathLike] = None,
    template_path: Path = TEMPLATE_PATH,
) -> str:
    """Embed recorded 20 Hz replays and bundled/G2 sprites into a self-contained HTML string."""
    html = Path(template_path).read_text(encoding="utf-8")
    replays_json = json.dumps(list(replays), separators=(",", ":"))
    sprites_json = json.dumps(load_g2_sprites(g2_data_dir), separators=(",", ":"))
    if "/*__REPLAY_DATA__*/[]" not in html:
        raise ValueError(f"Missing replay placeholder in {template_path}")
    if "/*__G2_SPRITES__*/{ ships: {}, fx: {} }" not in html:
        raise ValueError(f"Missing sprites placeholder in {template_path}")
    return (
        html.replace("/*__REPLAY_DATA__*/[]", replays_json, 1)
        .replace("/*__G2_SPRITES__*/{ ships: {}, fx: {} }", sprites_json, 1)
    )


def build_compact_snapshot(
    planets: Sequence[Any],
    fleets: Sequence[Any],
    *,
    planet_by_id: Dict[int, Any],
    pid_to_idx: Dict[int, int],
    step_idx: int,
    sub_idx: int,
    t_sec: float,
    totals: Sequence[float],
    ox: float = 0.0,
    oy: float = 0.0,
    act_rec: Optional[List[int]] = None,
    hits: Optional[List[List[int]]] = None,
    all_sends: Optional[List[List[int]]] = None,
    redir_recs: Optional[List[List[int]]] = None,
    est_values: Optional[Sequence[Optional[float]]] = None,
    planet_dyn_extra: bool = False,
    mode_frame: Optional[Dict[str, Any]] = None,
    player_totals: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Build one compact 20 Hz replay frame matching ``replay_viewer_template.html``."""
    if planet_dyn_extra:
        p_dyn = [
            [
                int(p.owner),
                int(round(float(p.ships) * 10)),
                int(round(float(p.production))),
                int(getattr(p, "flags", 0)),
            ]
            for p in planets
        ]
    else:
        p_dyn = [[int(p.owner), int(round(float(p.ships) * 10))] for p in planets]
    fleets_out: List[List[Any]] = []
    total_units = 0
    for f in fleets:
        flat: List[int] = []
        units = f.units or [[f.x, f.y]]
        headings = f.unit_headings if (f.unit_headings and len(f.unit_headings) == len(units)) else None
        tp = planet_by_id.get(f.target)
        for idx, (ux, uy) in enumerate(units):
            if headings is not None:
                ang = math.atan2(headings[idx][1], headings[idx][0])
            elif tp is not None:
                ang = math.atan2(tp.y - uy, tp.x - ux)
            else:
                ang = 0.0
            flat.append(int(round(float(ux - ox) * 10)))
            flat.append(int(round(float(uy - oy) * 10)))
            flat.append(int(round(ang * 100)))
        total_units += len(units)
        fleets_out.append([
            int(f.id),
            int(f.owner),
            int(round(float(f.ships) * 10)),
            int(pid_to_idx.get(f.target, f.target)),
            flat,
        ])
    rec: Dict[str, Any] = {
        "k": int(step_idx),
        "sb": int(sub_idx),
        "t": int(round(t_sec * 100)),
        "p": p_dyn,
        "f": fleets_out,
        "s": [int(round(float(v))) for v in totals],
        "u": total_units,
    }
    if player_totals is not None:
        rec["ps"] = [[int(round(float(sh))), int(round(float(pr)))] for sh, pr in player_totals]
    if mode_frame:
        rec["m"] = mode_frame
    if act_rec is not None:
        rec["a"] = act_rec
    if all_sends:
        rec["as"] = all_sends
    if redir_recs:
        rec["r"] = redir_recs
    if hits:
        rec["h"] = hits
    if est_values is not None and len(est_values) >= 2:
        v0, v1 = est_values[0], est_values[1]
        if v0 is not None or v1 is not None:
            rec["v"] = [
                int(round(max(-1.0, min(1.0, float(v0))) * 1000)) if v0 is not None else None,
                int(round(max(-1.0, min(1.0, float(v1))) * 1000)) if v1 is not None else None,
            ]
    return rec


def snapshot_pre_substep_fleets(
    fleets: Sequence[Any],
    planet_by_id: Dict[int, Any],
) -> Dict[int, Tuple[int, int, List[List[float]], List[List[float]]]]:
    """Capture per-fleet unit positions and headings immediately before a single physics substep."""
    before: Dict[int, Tuple[int, int, List[List[float]], List[List[float]]]] = {}
    for f in fleets:
        us = [list(u) for u in (f.units or [[f.x, f.y]])]
        if f.unit_headings and len(f.unit_headings) == len(us):
            hs = [list(h) for h in f.unit_headings]
        else:
            tp = planet_by_id.get(f.target)
            hs = []
            for ux, uy in us:
                if tp is not None:
                    dx, dy = tp.x - ux, tp.y - uy
                    d = math.hypot(dx, dy)
                    hs.append([dx / d, dy / d] if d > 1e-6 else [1.0, 0.0])
                else:
                    hs.append([1.0, 0.0])
        before[int(f.id)] = (int(f.owner), int(f.target), us, hs)
    return before


def collect_substep_hits(
    before_owners: Dict[int, int],
    before_fleets: Dict[int, Tuple[int, int, List[List[float]], List[List[float]]]],
    post_fleets: Dict[int, Any],
    planet_by_id: Dict[int, Any],
    sub_step_dist: float,
    *,
    ox: float = 0.0,
    oy: float = 0.0,
    team_of: Optional[Callable[[int], int]] = None,
) -> List[List[int]]:
    """Detect units that landed during one physics substep and project impacts onto planet rims."""
    hits: List[List[int]] = []
    for fid, (owner, tgt, b_units, b_headings) in before_fleets.items():
        after_f = post_fleets.get(fid)
        a_units = (after_f.units or [[after_f.x, after_f.y]]) if after_f is not None else []
        landed = _find_landed_units(b_units, b_headings, a_units, sub_step_dist)
        if not landed:
            continue
        tp = planet_by_id.get(tgt)
        if tp is None:
            continue
        b_own = before_owners.get(tgt, 0)
        if team_of is not None:
            hostile = 1 if team_of(b_own) != team_of(owner) else 0
        else:
            hostile = 1 if b_own != owner else 0
        for lx, ly in landed:
            dx = lx - tp.x
            dy = ly - tp.y
            d = math.hypot(dx, dy)
            if d > 1e-6:
                hx = tp.x + (dx / d) * tp.radius - ox
                hy = tp.y + (dy / d) * tp.radius - oy
            else:
                hx = tp.x - ox
                hy = tp.y - oy
            hits.append([
                int(round(hx * 10)),
                int(round(hy * 10)),
                int(owner),
                int(hostile),
            ])
    return hits


def _sim_compact_snapshot(
    sim: GalconSim,
    planet_ids: Sequence[int],
    pid_to_idx: Dict[int, int],
    ox: float,
    oy: float,
    step_idx: int,
    sub_idx: int,
    t_sec: float,
    act_rec: Optional[List[int]],
    hits: Optional[List[List[int]]],
    all_sends: Optional[List[List[int]]] = None,
    redir_recs: Optional[List[List[int]]] = None,
    est_values: Optional[Sequence[Optional[float]]] = None,
    *,
    planet_dyn_extra: bool = False,
    mode_frame: Optional[Dict[str, Any]] = None,
    player_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    if player_ids and len(player_ids) > 2:
        if sim.has_shared_teams():
            teams = sorted({sim.team_of(pid) for pid in player_ids if sim.team_of(pid) > 0})
            t1 = teams[0] if len(teams) > 0 else 1
            t2 = teams[1] if len(teams) > 1 else 2
            totals = (
                sim.total_ships_team(t1),
                sim.total_ships_team(t2),
                sim.total_production_team(t1),
                sim.total_production_team(t2),
            )
        else:
            totals = (
                sim.total_ships(player_ids[0]),
                sim.total_ships(player_ids[1]),
                sim.total_production(player_ids[0]),
                sim.total_production(player_ids[1]),
            )
        p_totals = [(sim.total_ships(pid), sim.total_production(pid)) for pid in player_ids]
    else:
        totals = (
            sim.total_ships(1),
            sim.total_ships(2),
            sim.total_production(1),
            sim.total_production(2),
        )
        p_totals = None
    return build_compact_snapshot(
        [sim.planets[pid] for pid in planet_ids],
        list(sim.fleets.values()),
        planet_by_id=sim.planets,
        pid_to_idx=pid_to_idx,
        step_idx=step_idx,
        sub_idx=sub_idx,
        t_sec=t_sec,
        totals=totals,
        ox=ox,
        oy=oy,
        act_rec=act_rec,
        hits=hits,
        all_sends=all_sends,
        redir_recs=redir_recs,
        est_values=est_values,
        planet_dyn_extra=planet_dyn_extra,
        mode_frame=mode_frame,
        player_totals=p_totals,
    )


def _serialize_decision_trace(
    trace: Any,
    sim: GalconSim,
    pid_to_idx: Dict[int, int],
    ox: float,
    oy: float,
    max_cands: int = 12,
) -> Optional[Dict[str, Any]]:
    """Serialize a HiveMind ``DecisionTrace`` into a compact JSON-ready dict for the replay viewer."""
    if trace is None:
        return None
    raw_rounds = getattr(trace, "rounds", None)
    if not raw_rounds:
        cands0 = list(getattr(trace, "candidates", ()) or ())
        chosen0 = list(getattr(trace, "chosen", ()) or ())
        if not cands0 and not chosen0:
            return None
        raw_rounds = [(cands0, chosen0[0] if chosen0 else None)]

    def _ser_action(act: Any, is_sel: bool) -> Dict[str, Any]:
        tid = getattr(act, "target_id", None)
        t_idx = int(pid_to_idx[tid]) if (tid is not None and tid in pid_to_idx) else None
        aty = str(getattr(act, "action_type", "pass"))
        legs_out: List[List[Any]] = []
        fls_out: List[List[Any]] = []
        tot_sh = 0.0
        if aty == "send":
            for lg in getattr(act, "send_legs", ()) or ():
                sid = int(lg.src_id)
                s_idx = int(pid_to_idx[sid]) if sid in pid_to_idx else -1
                sh = round(float(lg.desired_ships), 1)
                tot_sh += sh
                legs_out.append([s_idx, sid, sh])
        elif aty == "redirect":
            for fid in getattr(act, "fleet_ids", ()) or ():
                fl = sim.fleets.get(int(fid))
                if fl is None:
                    continue
                sh = round(float(fl.ships), 1)
                tot_sh += sh
                old_idx = int(pid_to_idx.get(fl.target, -1))
                fls_out.append([
                    int(fl.id),
                    round(float(fl.x - ox), 1),
                    round(float(fl.y - oy), 1),
                    old_idx,
                    sh,
                ])
        contrib_fn = getattr(act, "contributing_minds", None)
        minds = list(contrib_fn()) if callable(contrib_fn) else [str(getattr(act, "mind_name", ""))]
        ops_out = [
            [str(op.mind), round(float(op.delta), 2), str(op.reason)]
            for op in (getattr(act, "opinions", ()) or ())
            if abs(float(op.delta)) > 1e-4
        ]
        p0 = round(float(getattr(act, "initial_priority", 0.0)), 2)
        p_tot = round(float(act.overall_priority()), 2) if hasattr(act, "overall_priority") else p0
        rec: Dict[str, Any] = {
            "m": str(getattr(act, "mind_name", "")),
            "ms": minds,
            "ty": aty,
            "ti": t_idx,
            "tid": int(tid) if tid is not None else None,
            "sh": round(tot_sh, 1),
            "p0": p0,
            "p": p_tot,
            "sel": 1 if is_sel else 0,
            "d": str(getattr(act, "description", "")),
        }
        if legs_out:
            rec["lg"] = legs_out
        if fls_out:
            rec["fl"] = fls_out
        if ops_out:
            rec["op"] = ops_out
        tags = list(getattr(act, "tags", ()) or ())
        if tags:
            rec["tg"] = tags[:6]
        meta = getattr(act, "meta", None) or {}
        comb = meta.get("consolidation")
        if isinstance(comb, dict) and comb.get("parts"):
            parts_out = []
            for pt in comb["parts"]:
                parts_out.append({
                    "m": str(pt.get("mind", "")),
                    "tid": pt.get("target_id"),
                    "lg": [[int(s), round(float(sh), 1)] for s, sh in (pt.get("legs") or ())],
                    "sh": round(float(pt.get("ships", 0.0)), 1),
                    "p0": round(float(pt.get("p0", 0.0)), 2),
                    "sm": str(pt.get("ship_merge", "none")),
                    "pm": str(pt.get("prio_merge", "none")),
                    "co": 1 if pt.get("combine_only") else 0,
                    "d": str(pt.get("desc", "")),
                })
            rec["cb"] = {
                "sm": str(comb.get("ship_mode", "sum")),
                "pm": str(comb.get("prio_mode", "sum")),
                "pt": parts_out,
            }
        return rec

    rounds_out: List[Dict[str, Any]] = []
    for r_idx, (cands, winner) in enumerate(raw_rounds):
        if not cands:
            continue
        selected_list: List[Any] = list(cands[:max_cands])
        if winner is not None and winner not in selected_list:
            selected_list.append(winner)
        ser_cands = [_ser_action(a, a is winner) for a in selected_list]
        chosen_i = next((i for i, a in enumerate(selected_list) if a is winner), -1)
        rounds_out.append({"r": r_idx, "ci": chosen_i, "c": ser_cands})
    if not rounds_out:
        return None
    return {
        "tk": int(getattr(trace, "tick", sim.tick)),
        "p": int(getattr(trace, "player", 1)),
        "rs": rounds_out,
    }


def record_sim_match_20hz(
    bot1_fn: Callable[[GalconSim, int], Sequence[Order]],
    bot2_fn: Callable[[GalconSim, int], Sequence[Order]],
    *,
    p1_name: str = "P1",
    p2_name: str = "P2",
    seed: int = 42,
    num_planets: int = 16,                       # Reasonable range: 8..80 (1v1: 14..32; FFA/large: 36..65)
    width: Optional[float] = None,               # Reasonable range: 300..1400 u (default: 480 when not auto-sizing)
    height: Optional[float] = None,              # Reasonable range: 200..900 u (default: 320 when not auto-sizing)
    density: Optional[Union[str, float]] = None, # Preset ('dense','tight','standard','open','sparse') or u^2/planet (reasonable: 6,000..15,000)
    auto_size: Optional[Union[bool, str]] = None,# None/False, True, or preset ('g2_botwar','g2_1v1','g2_classic','g2_wide_1v1','g2_large')
    aspect_ratio: Optional[float] = None,        # Reasonable range: 1.0..2.0 (classic G2: 1.5 [3:2] or 4/3 [1.33])
    home_ships: float = 100.0,                   # Reasonable range: 50..200 (standard: 100)
    home_prod: float = 100.0,                    # Reasonable range: 50..150 (standard: 100)
    neutral_ships_min: int = NEUTRAL_SHIPS_MIN,  # Reasonable range: 0..20 (standard: 0)
    neutral_ships_max: int = NEUTRAL_SHIPS_MAX,  # Reasonable range: 20..100 (standard: 45..50)
    neutral_prod_min: int = NEUTRAL_PROD_MIN,    # Reasonable range: 5..50 (standard: 15..20)
    neutral_prod_max: int = NEUTRAL_PROD_MAX,    # Reasonable range: 50..150 (standard: 100)
    symmetric: bool = True,
    fleet_speed: float = DEFAULT_FLEET_SPEED,
    tick_dt: float = DEFAULT_TICK_DT,
    max_ticks: int = DEFAULT_MAX_TICKS,
    allow_redirect: bool = True,
    physics_substeps: int = DEFAULT_PHYSICS_SUBSTEPS,
    grid_square_size: float = 50.0,
    category: str = "Sim Match",
    title: str = "",
    subtitle: str = "",
    value_fn: Optional[Callable[[GalconSim], Sequence[Optional[float]]]] = None,
    resign_threshold: float = -0.95,
    value_label: Optional[str] = None,
    record_traces: bool = True,
    planets: Optional[Sequence[Any]] = None,
    fleets: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Record a simultaneous-tick ``GalconSim`` match at exact 20 Hz substep resolution."""
    resolved_w, resolved_h = resolve_map_dimensions(
        num_planets=len(planets) if planets is not None else num_planets,
        symmetric=symmetric,
        width=width,
        height=height,
        density=density,
        auto_size=auto_size,
        aspect_ratio=aspect_ratio,
    )
    if planets is None:
        planets = generate_galcon_map(
            seed=seed,
            num_planets=num_planets,
            width=resolved_w,
            height=resolved_h,
            home_ships=home_ships,
            home_prod=home_prod,
            neutral_ships_min=neutral_ships_min,
            neutral_ships_max=neutral_ships_max,
            neutral_prod_min=neutral_prod_min,
            neutral_prod_max=neutral_prod_max,
            symmetric=symmetric,
        )
    sim = GalconSim(
        list(planets),
        list(fleets) if fleets is not None else [],
        width=resolved_w,
        height=resolved_h,
        fleet_speed=fleet_speed,
        tick_dt=tick_dt,
        max_ticks=max_ticks,
        allow_redirect=allow_redirect,
        physics_substeps=physics_substeps,
        use_cpp=True,
    )
    ox, oy = resolved_w * 0.5, resolved_h * 0.5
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

    substeps = max(1, int(physics_substeps))
    sub_dt = float(tick_dt) / float(substeps)
    sub_step_dist = float(fleet_speed) * sub_dt

    def _read_tick_values() -> Optional[Tuple[Optional[float], Optional[float]]]:
        if value_fn is not None:
            vals = value_fn(sim)
            if vals is not None and len(vals) >= 2 and (vals[0] is not None or vals[1] is not None):
                return (
                    float(vals[0]) if vals[0] is not None else None,
                    float(vals[1]) if vals[1] is not None else None,
                )
        v1 = getattr(bot1_fn, "last_value", None)
        v2 = getattr(bot2_fn, "last_value", None)
        if v1 is None and hasattr(bot1_fn, "__self__"):
            v1 = getattr(bot1_fn.__self__, "last_value", None)
        if v2 is None and hasattr(bot2_fn, "__self__"):
            v2 = getattr(bot2_fn.__self__, "last_value", None)
        if v1 is not None or v2 is not None:
            return (
                float(v1) if v1 is not None else None,
                float(v2) if v2 is not None else None,
            )
        return None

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
            est_values=_read_tick_values(),
        )
    ]
    sends = {1: 0, 2: 0}
    redirects = {1: 0, 2: 0}
    max_units = 0
    traces: Dict[str, Dict[str, Any]] = {}

    b1_obj = getattr(bot1_fn, "__self__", None)
    b2_obj = getattr(bot2_fn, "__self__", None)
    prev_rt1 = getattr(b1_obj, "record_trace", None) if (record_traces and b1_obj is not None and hasattr(b1_obj, "record_trace")) else None
    prev_rt2 = getattr(b2_obj, "record_trace", None) if (record_traces and b2_obj is not None and hasattr(b2_obj, "record_trace")) else None
    if prev_rt1 is not None:
        b1_obj.record_trace = True
    if prev_rt2 is not None:
        b2_obj.record_trace = True

    try:
      while not sim.done and sim.tick < sim.max_ticks:
        o1 = list(bot1_fn(sim, 1) or ())
        o2 = list(bot2_fn(sim, 2) or ())
        tick_vals = _read_tick_values()

        if record_traces:
            step_key = str(sim.tick + 1)
            step_traces: Dict[str, Any] = {}
            if prev_rt1 is not None:
                tr1 = _serialize_decision_trace(getattr(b1_obj, "last_decision_trace", None), sim, pid_to_idx, ox, oy)
                if tr1 is not None:
                    step_traces["1"] = tr1
            if prev_rt2 is not None:
                tr2 = _serialize_decision_trace(getattr(b2_obj, "last_decision_trace", None), sim, pid_to_idx, ox, oy)
                if tr2 is not None:
                    step_traces["2"] = tr2
            if step_traces:
                traces[step_key] = step_traces

        act_rec: Optional[List[int]] = None
        all_sends: List[List[int]] = []
        redir_recs: List[List[int]] = []
        for pid, ords in ((1, o1), (2, o2)):
            for o in ords:
                if isinstance(o, SendOrder):
                    src_p = sim.planets.get(o.src_id)
                    dst_p = sim.planets.get(o.dst_id)
                    if src_p is None or dst_p is None or src_p.owner != pid or src_p.id == dst_p.id:
                        continue
                    sends[pid] += 1
                    s_idx = int(pid_to_idx.get(o.src_id, o.src_id))
                    d_idx = int(pid_to_idx.get(o.dst_id, o.dst_id))
                    if act_rec is None:
                        act_rec = [pid, s_idx, d_idx]
                    all_sends.append([pid, s_idx, d_idx, int(o.percent)])
                elif isinstance(o, RedirOrder) and sim.allow_redirect:
                    fl = sim.fleets.get(o.fleet_id)
                    dst_p = sim.planets.get(o.dst_id)
                    if fl is None or dst_p is None or fl.owner != pid or fl.target == dst_p.id:
                        continue
                    redirects[pid] += 1
                    old_idx = int(pid_to_idx.get(fl.target, fl.target))
                    new_idx = int(pid_to_idx.get(dst_p.id, dst_p.id))
                    redir_recs.append([
                        pid,
                        int(fl.id),
                        int(round(float(fl.x - ox) * 10)),
                        int(round(float(fl.y - oy) * 10)),
                        old_idx,
                        new_idx,
                        int(round(float(fl.ships) * 10)),
                    ])

        # Apply orders without advancing physics, then step substeps one by one for 20 Hz recording
        sim.apply_orders({1: o1, 2: o2})
        step_idx = sim.tick + 1
        saved_dt = sim.tick_dt
        saved_sub = sim.physics_substeps

        for sb in range(1, substeps + 1):
            before_owners = {pid: int(sim.planets[pid].owner) for pid in planet_ids}
            before_fleets = snapshot_pre_substep_fleets(list(sim.fleets.values()), sim.planets)

            sim.tick_dt = sub_dt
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

            t_sec = (step_idx - 1) * float(saved_dt) + sb * sub_dt
            snap = _sim_compact_snapshot(
                sim,
                planet_ids,
                pid_to_idx,
                ox,
                oy,
                step_idx=step_idx,
                sub_idx=sb,
                t_sec=t_sec,
                act_rec=act_rec if sb == 1 else None,
                hits=hits if hits else None,
                all_sends=all_sends if (sb == 1 and all_sends) else None,
                redir_recs=redir_recs if (sb == 1 and redir_recs) else None,
                est_values=tick_vals,
            )
            max_units = max(max_units, snap["u"])
            frames.append(snap)

        sim.tick_dt = saved_dt
        sim.physics_substeps = saved_sub
        sim.tick += 1
        sim._check_terminal()
    finally:
        if prev_rt1 is not None and b1_obj is not None:
            b1_obj.record_trace = prev_rt1
        if prev_rt2 is not None and b2_obj is not None:
            b2_obj.record_trace = prev_rt2

    w = sim.winner()
    winner_norm = int(w) if w in (1, 2) else -1
    return {
        "title": title or f"{p1_name} vs {p2_name} (seed {seed})",
        "subtitle": subtitle,
        "category": category,
        "map_seed": int(seed),
        "p1_name": str(p1_name),
        "p2_name": str(p2_name),
        "p1": str(p1_name),
        "p2": str(p2_name),
        "seed": int(seed),
        "winner": winner_norm,
        "steps": int(sim.tick),
        "grid_max_x": float(ox),
        "grid_max_y": float(oy),
        "grid_square_size": float(grid_square_size),
        "tick_seconds": float(tick_dt),
        "sub_dt": float(sub_dt),
        "substeps": int(substeps),
        "sends": [sends[1], sends[2]],
        "redirects": [redirects[1], redirects[2]],
        "max_units": int(max_units),
        "resign_threshold": float(resign_threshold),
        **({"value_label": str(value_label)} if value_label else {}),
        **({"traces": traces} if traces else {}),
        "planets": planets_static,
        "frames": frames,
    }


_FFA_PALETTE: Tuple[Tuple[str, str, str], ...] = (
    ("#4A9EFF", "p1", "Blue"),
    ("#FF5C5C", "p2", "Red"),
    ("#34D399", "p3", "Green"),
    ("#FBBF24", "p4", "Gold"),
)

_TEAM_PALETTE: Dict[int, Tuple[Tuple[str, str, str], ...]] = {
    1: (("#4A9EFF", "p1", "Blue"), ("#A855F7", "p_purple", "Purple")),
    2: (("#FF5C5C", "p2", "Red"), ("#FB923C", "p_orange", "Orange")),
}


def _extract_mode_frame(
    sim: GalconSim,
    pid_to_idx: Dict[int, int],
    *,
    zap_laser: Optional[List[int]] = None,
    zap_nuked_event: bool = False,
    king_nuked_event: bool = False,
    divide_shatter_event: bool = False,
    standoff_revolt_event: bool = False,
) -> Optional[Dict[str, Any]]:
    ms = getattr(sim, "mode_state", None)
    if ms is None:
        return None
    mf: Dict[str, Any] = {}
    if ms.zap_enabled:
        mf["ht"] = round(float(ms.zap_t), 2)
        mf["hc"] = round(float(ms._calc_zap_clock()), 2)
        mf["ho"] = int(ms.zap_owner)
    elif ms.king_enabled:
        mf["ht"] = round(float(ms.king_t), 2)
        mf["hc"] = round(float(ms._calc_king_clock()), 2)
        mf["ho"] = int(ms.king_owner)
    if ms.divide_enabled:
        mf["dv"] = round(float(ms.divide_clock), 2)
    if ms.empires_enabled:
        mf["ea"] = {str(int(k)): int(round(float(v))) for k, v in sorted(ms.empires_area_scores.items())}
    if zap_laser is not None:
        mf["zl"] = zap_laser
    if zap_nuked_event:
        mf["zn"] = 1
    if king_nuked_event:
        mf["kn"] = 1
    if divide_shatter_event:
        mf["ds"] = 1
    if standoff_revolt_event:
        mf["sr"] = 1
    return mf or None


def record_g3_match_20hz(
    bots: Union[
        Sequence[Callable[[GalconSim, int], Sequence[Order]]],
        Dict[int, Callable[[GalconSim, int], Sequence[Order]]],
    ],
    *,
    sim: Optional[GalconSim] = None,
    game_mode: str = "elim",
    map_generator: Optional[str] = None,
    rules_profile: Union[str, Any] = "g3_standard",
    seed: int = 42,
    num_players: Optional[int] = None,
    num_planets: Optional[int] = None,
    max_ticks: Optional[int] = None,
    mode_clock: float = 0.0,
    player_names: Optional[Dict[int, str]] = None,
    player_teams: Optional[Sequence[int]] = None,
    category: str = "",
    title: str = "",
    subtitle: str = "",
    grid_square_size: float = 50.0,
    resign_threshold: float = -0.95,
    record_traces: bool = False,
) -> Dict[str, Any]:
    """Record a 20 Hz replay for any G3 map generator or official mode (2–4 players/teams)."""
    from galcon_bot_arena.sim.g3_maps import MapStyle, PlayerSpec, PresetConfig, g3_generate_map
    from galcon_bot_arena.sim.g3_modes import (
        MODE_CLASSIC,
        MODE_DEFAULT_TIMERS,
        MODE_ID_TO_NAME,
        create_g3_match,
        parse_mode_name,
    )
    from galcon_bot_arena.sim.rules import get_rules_profile
    from galcon_bot_arena.sim.sim import Planet

    prof = get_rules_profile(rules_profile)
    gen_label = str(map_generator or "auto").strip().lower()
    saand_meta: Optional[Tuple[int, int]] = None

    if sim is None:
        mode_id = parse_mode_name(game_mode)
        if gen_label not in ("", "auto"):
            style_map = {
                "saand": MapStyle.SAAND,
                "philgen3_asym": MapStyle.ASYMMETRIC,
                "philgen3_sym": MapStyle.SYMMETRIC,
                "philgen3_fair_asym": MapStyle.FAIR_ASYMMETRIC,
                "classic_g3": MapStyle.CLASSIC,
            }
            if gen_label not in style_map:
                raise ValueError(f"Unknown G3 map_generator: {map_generator!r}")
            np_count = int(num_players) if (num_players is not None and num_players > 0) else 2
            n_pl = int(num_planets) if (num_planets is not None and num_planets > 0) else 24
            players_spec = []
            pteams: Dict[int, int] = {}
            for i in range(np_count):
                pid = i + 1
                tm = int(player_teams[i]) if (player_teams is not None and i < len(player_teams)) else pid
                players_spec.append(PlayerSpec(id=pid, team=tm))
                pteams[pid] = tm
            cfg = PresetConfig(
                players=np_count,
                teams=0,
                planets=n_pl,
                homes=1,
                philgen_category="elim" if np_count <= 2 else "ffa",
                mode="elim",
                map_style=style_map[gen_label],
                perimeter_homes=True,
                corner_homes=True,
                centered=False,
            )
            gmap = g3_generate_map(cfg, seed=int(seed), players=players_spec)
            if gmap.saand_core >= 0:
                saand_meta = (int(gmap.saand_core), int(gmap.saand_generator))
            dt = float(prof.tick_dt)
            sub = int(prof.physics_substeps)
            default_timer = MODE_DEFAULT_TIMERS.get(mode_id, 90.0)
            mt = int(max_ticks) if max_ticks is not None else int(round(default_timer / dt))
            sim_planets = [
                Planet(
                    id=p.id,
                    owner=p.owner,
                    ships=p.ships,
                    x=p.x,
                    y=p.y,
                    production=p.production,
                    radius=p.radius,
                )
                for p in gmap.planets
            ]
            sim = GalconSim(
                sim_planets,
                width=gmap.bounds.w,
                height=gmap.bounds.h,
                fleet_speed=prof.fleet_speed,
                tick_dt=dt,
                max_ticks=mt,
                physics_substeps=sub,
                use_cpp=True,
                rules_profile=prof,
                single_owner_end_seconds=3.0 if np_count <= 2 else 30.0,
                player_teams=pteams,
            )
            if mode_id != MODE_CLASSIC:
                sim.set_game_mode(
                    mode_id,
                    mode_clock=mode_clock,
                    mode_timer=float(mt) * dt,
                    rng_seed=int(seed) if int(seed) != 0 else 1,
                )
        else:
            sim = create_g3_match(
                mode_id,
                seed=int(seed),
                players=num_players,
                planets=num_planets,
                player_teams=player_teams,
                rules_profile=prof,
                max_ticks=max_ticks,
                mode_clock=mode_clock,
                use_cpp=True,
            )

    if isinstance(bots, dict):
        bot_map: Dict[int, Callable[[GalconSim, int], Sequence[Order]]] = {int(k): v for k, v in bots.items()}
    else:
        bot_map = {i + 1: b for i, b in enumerate(bots)}

    player_ids = sorted(bot_map.keys())
    for b in bot_map.values():
        b_obj = getattr(b, "__self__", b)
        if hasattr(b_obj, "reset"):
            b_obj.reset()

    min_px = min(p.x for p in sim.planets.values())
    min_py = min(p.y for p in sim.planets.values())
    if min_px < -1.0 or min_py < -1.0:
        ox, oy = 0.0, 0.0
    else:
        ox, oy = float(sim.width) * 0.5, float(sim.height) * 0.5

    grid_max_x = max(
        float(sim.width) * 0.5,
        max(abs(p.x - ox) + p.radius + 8.0 for p in sim.planets.values()),
    )
    grid_max_y = max(
        float(sim.height) * 0.5,
        max(abs(p.y - oy) + p.radius + 8.0 for p in sim.planets.values()),
    )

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

    ms0 = getattr(sim, "mode_state", None)
    mode_name = MODE_ID_TO_NAME.get(ms0.game_mode, str(game_mode)) if ms0 is not None else str(game_mode)
    planet_dyn_extra = bool(ms0 is not None and ms0.empires_enabled)

    substeps = max(1, int(sim.physics_substeps))
    sub_dt = float(sim.tick_dt) / float(substeps)
    sub_step_dist = float(sim.fleet_speed) * sub_dt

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
            planet_dyn_extra=planet_dyn_extra,
            mode_frame=_extract_mode_frame(sim, pid_to_idx),
            player_ids=player_ids,
        )
    ]

    sends = {pid: 0 for pid in player_ids}
    redirects = {pid: 0 for pid in player_ids}
    max_units = 0

    while not sim.done and sim.tick < sim.max_ticks:
        orders_by_player: Dict[int, List[Order]] = {}
        for pid in player_ids:
            bot_obj = bot_map[pid]
            if hasattr(bot_obj, "act"):
                orders_by_player[pid] = list(bot_obj.act(sim, pid) or ())
            else:
                orders_by_player[pid] = list(bot_obj(sim, pid) or ())

        act_rec: Optional[List[int]] = None
        all_sends: List[List[int]] = []
        redir_recs: List[List[int]] = []
        for pid in player_ids:
            for o in orders_by_player[pid]:
                if isinstance(o, SendOrder):
                    if not sim.can_send(pid, o.src_id, o.dst_id):
                        continue
                    sends[pid] += 1
                    s_idx = int(pid_to_idx[o.src_id])
                    d_idx = int(pid_to_idx[o.dst_id])
                    if act_rec is None:
                        act_rec = [pid, s_idx, d_idx]
                    all_sends.append([pid, s_idx, d_idx, int(round(float(o.percent)))])
                elif isinstance(o, RedirOrder):
                    if not sim.can_redirect(pid, o.fleet_id, o.dst_id):
                        continue
                    fl = sim.fleets.get(o.fleet_id)
                    if fl is None:
                        continue
                    redirects[pid] += 1
                    old_idx = int(pid_to_idx.get(fl.target, fl.target))
                    new_idx = int(pid_to_idx[o.dst_id])
                    redir_recs.append([
                        pid,
                        int(fl.id),
                        int(round(float(fl.x - ox) * 10)),
                        int(round(float(fl.y - oy) * 10)),
                        old_idx,
                        new_idx,
                        int(round(float(fl.ships) * 10)),
                    ])

        ms_cur = getattr(sim, "mode_state", None)
        prev_zap_line_t = ms_cur.zap_line_t if ms_cur else 0.0
        prev_zap_nuked = ms_cur.zap_nuked_fleets if ms_cur else False
        prev_king_nuked = ms_cur.king_nuked if ms_cur else False
        prev_divide_enabled = ms_cur.divide_enabled if ms_cur else False

        sim.apply_orders(orders_by_player)
        step_idx = sim.tick + 1
        saved_dt = sim.tick_dt
        saved_sub = sim.physics_substeps

        for sb in range(1, substeps + 1):
            before_owners = {pid: int(sim.planets[pid].owner) for pid in planet_ids}
            before_fleets = snapshot_pre_substep_fleets(list(sim.fleets.values()), sim.planets)

            sim.tick_dt = sub_dt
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
                team_of=sim.team_of,
            )

            mode_frame_cur: Optional[Dict[str, Any]] = None
            if sb == substeps:
                sim.tick_dt = saved_dt
                sim.physics_substeps = saved_sub
                sim.tick += 1
                mode_handled = False
                if ms_cur is not None:
                    mode_handled = ms_cur.step_mode(sim, saved_dt)
                if not mode_handled:
                    sim._check_terminal()

                zap_laser = None
                zap_nuked_ev = False
                king_nuked_ev = False
                divide_shatter_ev = False
                standoff_revolt_ev = False
                if ms_cur is not None:
                    if ms_cur.zap_enabled and ms_cur.zap_line_t > 0.0 and prev_zap_line_t <= 0.0 and ms_cur.zap_last_target_id in pid_to_idx:
                        zap_laser = [
                            int(pid_to_idx.get(ms_cur.zap_hill_id, -1)),
                            int(pid_to_idx[ms_cur.zap_last_target_id]),
                            int(ms_cur.zap_last_owner),
                        ]
                    if ms_cur.zap_nuked_fleets and not prev_zap_nuked:
                        zap_nuked_ev = True
                    if ms_cur.king_nuked and not prev_king_nuked:
                        king_nuked_ev = True
                    if prev_divide_enabled and not ms_cur.divide_enabled:
                        divide_shatter_ev = True
                    if ms_cur.standoff_revolt_fired:
                        standoff_revolt_ev = True

                mode_frame_cur = _extract_mode_frame(
                    sim,
                    pid_to_idx,
                    zap_laser=zap_laser,
                    zap_nuked_event=zap_nuked_ev,
                    king_nuked_event=king_nuked_ev,
                    divide_shatter_event=divide_shatter_ev,
                    standoff_revolt_event=standoff_revolt_ev,
                )

            t_sec = (step_idx - 1) * float(saved_dt) + sb * sub_dt
            snap = _sim_compact_snapshot(
                sim,
                planet_ids,
                pid_to_idx,
                ox,
                oy,
                step_idx=step_idx,
                sub_idx=sb,
                t_sec=t_sec,
                act_rec=act_rec if sb == 1 else None,
                hits=hits if hits else None,
                all_sends=all_sends if (sb == 1 and all_sends) else None,
                redir_recs=redir_recs if (sb == 1 and redir_recs) else None,
                planet_dyn_extra=planet_dyn_extra,
                mode_frame=mode_frame_cur,
                player_ids=player_ids,
            )
            max_units = max(max_units, snap["u"])
            frames.append(snap)

        sim.tick_dt = saved_dt
        sim.physics_substeps = saved_sub

    # Build player/team palette metadata
    shared_teams = sim.has_shared_teams()
    team_slot_counts: Dict[int, int] = {}
    players_meta: List[Dict[str, Any]] = []
    for i, pid in enumerate(player_ids):
        tm = sim.team_of(pid)
        if shared_teams and tm in _TEAM_PALETTE:
            slot = team_slot_counts.get(tm, 0)
            team_slot_counts[tm] = slot + 1
            pal = _TEAM_PALETTE[tm]
            col, sp_key, col_name = pal[min(slot, len(pal) - 1)]
        else:
            col, sp_key, col_name = _FFA_PALETTE[min(i, len(_FFA_PALETTE) - 1)]
        nm = (player_names or {}).get(pid, f"P{pid} ({col_name})")
        players_meta.append({
            "id": int(pid),
            "name": str(nm),
            "team": int(tm),
            "color": col,
            "sprite": sp_key,
        })

    w = int(sim.winner())
    if shared_teams:
        p1_hud_name = f"Team 1 ({players_meta[0]['name']})" if len(players_meta) >= 1 else "Team 1"
        t2_names = [pm["name"] for pm in players_meta if pm["team"] != players_meta[0]["team"]]
        p2_hud_name = f"Team 2 ({t2_names[0]})" if t2_names else "Team 2"
        if w > 0:
            winner_label = f"Team {w} Win"
            winner_norm = 1 if w == 1 else 2
        else:
            winner_label = "Draw"
            winner_norm = -1
    else:
        p1_hud_name = players_meta[0]["name"] if len(players_meta) >= 1 else "P1"
        p2_hud_name = players_meta[1]["name"] if len(players_meta) >= 2 else "P2"
        if w > 0:
            match_p = next((pm for pm in players_meta if pm["id"] == w), None)
            winner_label = f"{match_p['name']} Win" if match_p else f"P{w} Win"
            winner_norm = int(w)
        else:
            winner_label = "Draw"
            winner_norm = -1

    hill_idx = -1
    hill_kind = ""
    triangles_meta: List[List[int]] = []
    bases_meta: List[int] = []
    if ms0 is not None:
        if ms0.zap_enabled:
            hill_idx = int(pid_to_idx.get(ms0.zap_hill_id, -1))
            hill_kind = "zap"
        elif ms0.king_enabled:
            hill_idx = int(pid_to_idx.get(ms0.king_hill_id, -1))
            hill_kind = "king"
        if ms0.empires_enabled:
            triangles_meta = [
                [int(pid_to_idx[t.a_id]), int(pid_to_idx[t.b_id]), int(pid_to_idx[t.c_id]), int(round(t.area))]
                for t in ms0.empires_triangles
                if t.a_id in pid_to_idx and t.b_id in pid_to_idx and t.c_id in pid_to_idx
            ]
            bases_meta = [int(pid_to_idx[pid]) for pid, is_b in ms0.empires_bases.items() if is_b and pid in pid_to_idx]

    mode_info: Dict[str, Any] = {
        "mode": mode_name,
        "rules_profile": prof.name,
        "map_generator": gen_label,
        "hill_idx": hill_idx,
        "hill_kind": hill_kind,
        "divide_half_gap": 16.0 if (ms0 is not None and ms0.divide_enabled) else 0.0,
        "triangles": triangles_meta,
        "bases": bases_meta,
        "player_teams": {str(pid): int(sim.team_of(pid)) for pid in player_ids},
        "players": players_meta,
        "shared_teams": bool(shared_teams),
        "winner_label": winner_label,
    }
    if saand_meta is not None:
        mode_info["saand_core"] = saand_meta[0] + 1
        mode_info["saand_generator"] = saand_meta[1]

    return {
        "title": title or f"{mode_name.upper()} (seed {seed})",
        "subtitle": subtitle,
        "category": category or f"Galcon 3 • {mode_name.upper()}",
        "map_seed": int(seed),
        "p1_name": p1_hud_name,
        "p2_name": p2_hud_name,
        "p1": p1_hud_name,
        "p2": p2_hud_name,
        "seed": int(seed),
        "winner": winner_norm,
        "steps": int(sim.tick),
        "grid_max_x": float(grid_max_x),
        "grid_max_y": float(grid_max_y),
        "grid_square_size": float(grid_square_size),
        "tick_seconds": float(sim.tick_dt),
        "sub_dt": float(sub_dt),
        "substeps": int(substeps),
        "sends": [sends.get(player_ids[0], 0), sends.get(player_ids[1], 0)] if len(player_ids) >= 2 else [0, 0],
        "redirects": [redirects.get(player_ids[0], 0), redirects.get(player_ids[1], 0)] if len(player_ids) >= 2 else [0, 0],
        "max_units": int(max_units),
        "resign_threshold": float(resign_threshold),
        "mode_info": mode_info,
        "planets": planets_static,
        "frames": frames,
    }
