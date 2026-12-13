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
                    assets["ships"][key] = {
                        "label": label,
                        "file": fname,
                        "p1": _tint_g2_sprite(fpath, (74, 158, 255)),
                        "p2": _tint_g2_sprite(fpath, (255, 92, 92)),
                    }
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
                assets["ships"][key] = {
                    "label": label,
                    "file": fname,
                    "p1": _tint_g2_sprite(fpath, (74, 158, 255)),
                    "p2": _tint_g2_sprite(fpath, (255, 92, 92)),
                }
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
) -> Dict[str, Any]:
    """Build one compact 20 Hz replay frame matching ``replay_viewer_template.html``."""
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
        hostile = 1 if before_owners.get(tgt, 0) != owner else 0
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
) -> Dict[str, Any]:
    return build_compact_snapshot(
        [sim.planets[pid] for pid in planet_ids],
        list(sim.fleets.values()),
        planet_by_id=sim.planets,
        pid_to_idx=pid_to_idx,
        step_idx=step_idx,
        sub_idx=sub_idx,
        t_sec=t_sec,
        totals=(
            sim.total_ships(1),
            sim.total_ships(2),
            sim.total_production(1),
            sim.total_production(2),
        ),
        ox=ox,
        oy=oy,
        act_rec=act_rec,
        hits=hits,
        all_sends=all_sends,
        redir_recs=redir_recs,
        est_values=est_values,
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
