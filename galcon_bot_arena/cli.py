"""Command-line interface for ``galcon_bot_arena``.

Examples
--------
List registered bots:
    python -m galcon_bot_arena bots

Run a round-robin tournament and record top 20 Hz replays:
    python -m galcon_bot_arena tournament --bots waffleopt,sparkyn,waffle,mcts --seeds 100..104 --replays-out replays/top.html

Record specific 20 Hz matchups:
    python -m galcon_bot_arena replay --match waffleopt:sparkyn:100 --match waffleopt:waffle:102 --out replays/showcase.html
"""

from __future__ import annotations

import argparse
import functools
import http.server
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from galcon_bot_arena.arena import BotSpec, SimArena
from galcon_bot_arena.bots import CPP_BOT_KINDS, HAS_CPP_BOTS, get_bot_version, list_bots, make_bot, make_bot_spec
from galcon_bot_arena.elo import EloLadder, MatchRecord, PlayerEntry
from galcon_bot_arena.replay import record_sim_match_20hz, render_replay_html
from galcon_bot_arena.sim import (
    DEFAULT_FLEET_SPEED,
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    DEFAULT_MAX_TICKS,
    DEFAULT_TICK_DT,
    HAS_FAST_SIM_CPP,
    MAP_AUTO_SIZE_PRESETS,
    MAP_DENSITY_PRESETS,
    NEUTRAL_PROD_MAX,
    NEUTRAL_PROD_MIN,
    NEUTRAL_SHIPS_MAX,
    NEUTRAL_SHIPS_MIN,
    resolve_map_dimensions,
)


def parse_seeds(spec: str) -> List[int]:
    """Parse a seed range/list string such as ``'100..109'`` or ``'1,2,5..8'``."""
    seeds: List[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            lo_s, hi_s = tok.split("..", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending seed range: {tok!r}")
            seeds.extend(range(lo, hi + 1))
        elif "-" in tok and not tok.startswith("-"):
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending seed range: {tok!r}")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(tok))
    if not seeds:
        raise ValueError(f"Empty seed specification: {spec!r}")
    return seeds


def parse_match_spec(spec: str, default_seed: int = 100) -> Tuple[str, str, int]:
    """Parse ``'p1:p2[:seed]'`` or ``'p1 vs p2[:seed]'`` (supports ``mcts:16`` via ``vs`` or ``/``)."""
    raw = str(spec).strip()
    if " vs " in raw.lower():
        idx = raw.lower().index(" vs ")
        left = raw[:idx].strip()
        right_all = raw[idx + 4 :].strip()
        if "@" in right_all:
            right, seed_s = right_all.rsplit("@", 1)
            return left, right.strip(), int(seed_s.strip())
        return left, right_all, int(default_seed)
    if "/" in raw:
        parts = [p.strip() for p in raw.split("/")]
        if len(parts) == 2:
            return parts[0], parts[1], int(default_seed)
        if len(parts) == 3:
            return parts[0], parts[1], int(parts[2])
    parts = [p.strip() for p in raw.split(":")]
    if len(parts) == 2:
        return parts[0], parts[1], int(default_seed)
    if len(parts) == 3:
        return parts[0], parts[1], int(parts[2])
    raise ValueError(f"Invalid match spec {spec!r}. Expected 'p1:p2[:seed]' or 'p1/p2[/seed]' or 'p1 vs p2[@seed]'.")


def _bot_backend_label(name: str) -> str:
    key = name.strip().lower()
    if key in ("wafflenn", "wafflenn_main", "wafflenn-main", "wafflenn_im5", "wafflenn-im5", "im5_ctl", "wafflenn_im7", "wafflenn-im7", "im7_ctl", "wafflenn_av1_s5", "wafflenn-av1-s5", "av1_s5", "wafflenn_expand1", "wafflenn-expand1", "expand1", "wafflenn_ce1b", "wafflenn-ce1b", "ce1b", "wafflenn_cmb4", "wafflenn-cmb4", "cmb4", "wafflenn_cf1_a", "wafflenn-cf1-a", "cf1_a", "wafflenn_cf2_b", "wafflenn-cf2-b", "cf2_b", "wafflenn_nore1b", "wafflenn-nore1b", "nore1b", "wafflenn_tun2", "wafflenn_ns1", "waffle_nn", "waffle-nn") or key.startswith("wafflenn:"):
        return "Python + NumPy (NN)"
    if key.startswith("gen8") or key.startswith("aclaybrook_gen8") or key.startswith("aclaybrook-gen8") or key.startswith("hydra") or key.startswith("aclaybrook_hydra"):
        return "PyTorch + C++17 (static NN)"
    if key in CPP_BOT_KINDS:
        return "C++17"
    if key == "mcts" or key.startswith("mcts:"):
        return "Python + C++17 sim"
    return "Python"


def _format_h2h_matrix(ranked: Sequence[str], h2h: Dict[Tuple[str, str], Tuple[int, int, int]]) -> str:
    header = f"{'Bot':12s} " + " ".join(f"{b[:6]:>6s}" for b in ranked)
    lines = ["=== Head-to-Head Win % (Row vs Col) ===", header, "-" * len(header)]
    for a in ranked:
        cells = []
        for b in ranked:
            if a == b:
                cells.append("   -- ")
            else:
                w, d, l = h2h[(a, b)]
                pct = (w + 0.5 * d) / max(1, w + d + l) * 100.0
                cells.append(f"{pct:5.1f}%")
        lines.append(f"{a:12s} " + " ".join(cells))
    return "\n".join(lines)


def _cmd_bots(_args: argparse.Namespace) -> int:
    bots = list_bots()
    print(f"Registered bots ({len(bots)}) — C++ sim: {HAS_FAST_SIM_CPP}, C++ bots: {HAS_CPP_BOTS}")
    print(f"{'Bot':16s} | {'Backend':20s} | {'Version'}")
    print("-" * 72)
    for name in bots:
        print(f"{name:16s} | {_bot_backend_label(name):20s} | {get_bot_version(name)}")
    print("\nParameterized forms: mcts:<sims> (e.g. mcts:32, mcts:64)")
    return 0


def _serve_directory(directory: Path, port: int, filename: str) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", int(port)), handler)
    url = f"http://localhost:{port}/{filename}"
    print(f"Serving {directory} at {url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _parse_density_arg(raw: Optional[str]) -> Optional[Union[str, float]]:
    """Parse ``--density`` as either a named preset or a numeric area-per-planet (u^2/planet)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.lower() in MAP_DENSITY_PRESETS:
        return s.lower()
    try:
        return float(s)
    except ValueError:
        # Let resolve_map_dimensions raise a descriptive error listing valid presets.
        return s


def _build_sim_config(args: argparse.Namespace) -> Dict[str, Any]:
    num_planets = int(args.planets)
    symmetric = not bool(args.asymmetric)
    width, height = resolve_map_dimensions(
        num_planets=num_planets,
        symmetric=symmetric,
        width=args.width,
        height=args.height,
        density=_parse_density_arg(getattr(args, "density", None)),
        auto_size=getattr(args, "auto_size", None),
        aspect_ratio=getattr(args, "aspect_ratio", None),
    )
    return {
        "rules_profile": "g2_classic",
        "width": float(width),
        "height": float(height),
        "num_planets": num_planets,
        "symmetric": symmetric,
        "home_ships": float(args.home_ships),
        "home_prod": float(args.home_prod),
        "neutral_ships_min": int(args.neutral_ships_min),
        "neutral_ships_max": int(args.neutral_ships_max),
        "neutral_prod_min": int(args.neutral_prod_min),
        "neutral_prod_max": int(args.neutral_prod_max),
        "fleet_speed": float(DEFAULT_FLEET_SPEED),
        "tick_dt": float(DEFAULT_TICK_DT),
        "max_ticks": int(args.max_ticks),
        "allow_redirect": not bool(args.no_redirect),
    }


def _normalize_sim_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fill default map/rules keys so legacy partial ``sim_config`` dicts compare cleanly."""
    return {
        "rules_profile": str(cfg.get("rules_profile", "g2_classic")),
        "width": float(cfg.get("width", DEFAULT_MAP_WIDTH)),
        "height": float(cfg.get("height", DEFAULT_MAP_HEIGHT)),
        "num_planets": int(cfg.get("num_planets", 16)),
        "symmetric": bool(cfg.get("symmetric", True)),
        "home_ships": float(cfg.get("home_ships", 100.0)),
        "home_prod": float(cfg.get("home_prod", 100.0)),
        "neutral_ships_min": int(cfg.get("neutral_ships_min", NEUTRAL_SHIPS_MIN)),
        "neutral_ships_max": int(cfg.get("neutral_ships_max", NEUTRAL_SHIPS_MAX)),
        "neutral_prod_min": int(cfg.get("neutral_prod_min", NEUTRAL_PROD_MIN)),
        "neutral_prod_max": int(cfg.get("neutral_prod_max", NEUTRAL_PROD_MAX)),
        "fleet_speed": float(cfg.get("fleet_speed", DEFAULT_FLEET_SPEED)),
        "tick_dt": float(cfg.get("tick_dt", DEFAULT_TICK_DT)),
        "max_ticks": int(cfg.get("max_ticks", DEFAULT_MAX_TICKS)),
        "allow_redirect": bool(cfg.get("allow_redirect", True)),
    }


def _sim_config_to_arena_kwargs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    norm = _normalize_sim_config(cfg)
    return {
        "num_planets": norm["num_planets"],
        "width": norm["width"],
        "height": norm["height"],
        "home_ships": norm["home_ships"],
        "home_prod": norm["home_prod"],
        "neutral_ships_min": norm["neutral_ships_min"],
        "neutral_ships_max": norm["neutral_ships_max"],
        "neutral_prod_min": norm["neutral_prod_min"],
        "neutral_prod_max": norm["neutral_prod_max"],
        "symmetric": norm["symmetric"],
        "fleet_speed": norm["fleet_speed"],
        "tick_dt": norm["tick_dt"],
        "max_ticks": norm["max_ticks"],
        "allow_redirect": norm["allow_redirect"],
    }


def _format_sim_config(cfg: Dict[str, Any]) -> str:
    n = _normalize_sim_config(cfg)
    sym_str = "sym" if n["symmetric"] else "asym"
    redir_str = "ON" if n["allow_redirect"] else "OFF"
    return (
        f"{n['rules_profile']} | {n['width']:g}x{n['height']:g} | {n['num_planets']}p ({sym_str}) | "
        f"neutrals {n['neutral_ships_min']}-{n['neutral_ships_max']} ships, "
        f"{n['neutral_prod_min']}-{n['neutral_prod_max']} prod | "
        f"redirect={redir_str} | max_ticks={n['max_ticks']}"
    )


def _add_map_args(parser: argparse.ArgumentParser, *, no_redirect_help: str = "Disable mid-flight fleet redirects.") -> None:
    density_choices = ", ".join(f"{k}={v:g}" for k, v in MAP_DENSITY_PRESETS.items())
    auto_choices = ", ".join(MAP_AUTO_SIZE_PRESETS.keys())
    parser.add_argument(
        "--planets",
        type=int,
        default=16,
        help="Number of planets per map (default: 16; reasonable range: 8..80, 1v1: 14..32).",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help=f"Explicit map width in units (default: {DEFAULT_MAP_WIDTH:g} unless --density/--auto-size is set; reasonable range: 300..1400).",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=None,
        help=f"Explicit map height in units (default: {DEFAULT_MAP_HEIGHT:g} unless --density/--auto-size is set; reasonable range: 200..900).",
    )
    parser.add_argument(
        "--density",
        type=str,
        default=None,
        help=(
            f"Auto-size map by target area per planet: preset ({density_choices}) or numeric u^2/planet "
            f"(reasonable range: 6000..15000; hard floor: >= 4500)."
        ),
    )
    parser.add_argument(
        "--auto-size",
        nargs="?",
        const="g2_botwar",
        default=None,
        help=(
            f"Auto-size map dimensions from --planets using sqrt(N) scaling. Pass bare --auto-size "
            f"(defaults to g2_botwar) or a preset: {auto_choices}."
        ),
    )
    parser.add_argument(
        "--aspect-ratio",
        type=float,
        default=None,
        help="Map width/height aspect ratio for auto-sizing (default: 1.5 [3:2]; reasonable range: 1.0..2.0).",
    )
    parser.add_argument(
        "--neutral-ships-min",
        type=int,
        default=NEUTRAL_SHIPS_MIN,
        help=f"Min neutral ships (default: {NEUTRAL_SHIPS_MIN}; reasonable range: 0..20).",
    )
    parser.add_argument(
        "--neutral-ships-max",
        type=int,
        default=NEUTRAL_SHIPS_MAX,
        help=f"Max neutral ships (default: {NEUTRAL_SHIPS_MAX}; reasonable range: 20..100).",
    )
    parser.add_argument(
        "--neutral-prod-min",
        type=int,
        default=NEUTRAL_PROD_MIN,
        help=f"Min neutral production (default: {NEUTRAL_PROD_MIN}; reasonable range: 5..50).",
    )
    parser.add_argument(
        "--neutral-prod-max",
        type=int,
        default=NEUTRAL_PROD_MAX,
        help=f"Max neutral production (default: {NEUTRAL_PROD_MAX}; reasonable range: 50..150).",
    )
    parser.add_argument(
        "--home-ships",
        type=float,
        default=100.0,
        help="Starting ships on each home planet (default: 100; reasonable range: 50..200).",
    )
    parser.add_argument(
        "--home-prod",
        type=float,
        default=100.0,
        help="Production of each home planet (default: 100; reasonable range: 50..150).",
    )
    parser.add_argument("--asymmetric", action="store_true", help="Disable 180-degree rotational map symmetry.")
    parser.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS, help=f"Max ticks per game (default: {DEFAULT_MAX_TICKS}).")
    parser.add_argument("--no-redirect", action="store_true", help=no_redirect_help)


def _cmd_tournament(args: argparse.Namespace) -> int:
    if args.bots.strip().lower() == "all":
        bot_names = list_bots()
    else:
        bot_names = [b.strip() for b in args.bots.split(",") if b.strip()]
    if len(bot_names) < 2:
        raise ValueError("Tournament requires at least 2 bots.")

    seeds = parse_seeds(args.seeds)
    sim_cfg = _build_sim_config(args)
    sim_kw = _sim_config_to_arena_kwargs(sim_cfg)
    allow_redirect = sim_cfg["allow_redirect"]
    anchor_name = args.anchor if args.anchor else ("random" if "random" in bot_names else bot_names[0])

    specs = [make_bot_spec(name) for name in bot_names]
    n_pairs = len(specs) * (len(specs) - 1) // 2
    total_games = n_pairs * len(seeds) * 2
    print(
        f"Running round-robin: {len(specs)} bots, {len(seeds)} seeds "
        f"({len(seeds) * 2} games/pair, {total_games} total games) [{_format_sim_config(sim_cfg)}]..."
    )

    arena = SimArena(**sim_kw, max_workers=args.workers)
    res = arena.run_round_robin(
        specs,
        seeds=seeds,
        anchor_name=anchor_name,
        anchor_elo=float(args.anchor_elo),
    )

    print(f"\nCompleted in {res.elapsed_sec:.2f}s\n")
    print(res.format_leaderboard())

    ranked = [e.player_id for e in sorted(res.estimates.values(), key=lambda e: e.elo, reverse=True)]
    h2h: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    for o in res.outcomes:
        h2h[(o.player_a, o.player_b)] = (o.wins_a, o.draws, o.losses_a)
        h2h[(o.player_b, o.player_a)] = (o.losses_a, o.draws, o.wins_a)

    if not args.no_h2h:
        print("\n" + _format_h2h_matrix(ranked, h2h))

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "elapsed_sec": res.elapsed_sec,
            "seeds": seeds,
            "sim_config": sim_cfg,
            "leaderboard": [
                {
                    "bot": e.player_id,
                    "elo": round(e.elo, 2),
                    "elo_std": round(e.elo_std, 2),
                    "wins": e.wins,
                    "draws": e.draws,
                    "losses": e.losses,
                    "games": e.games,
                    "mean_ms": res.latency_ms[e.player_id][0],
                    "p95_ms": res.latency_ms[e.player_id][1],
                }
                for e in sorted(res.estimates.values(), key=lambda x: x.elo, reverse=True)
            ],
            "outcomes": [
                {
                    "player_a": o.player_a,
                    "player_b": o.player_b,
                    "wins_a": o.wins_a,
                    "draws": o.draws,
                    "losses_a": o.losses_a,
                    "avg_ticks": round(o.avg_ticks, 2),
                }
                for o in res.outcomes
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {json_path}")

    if args.replays_out:
        pair_candidates: List[Tuple[str, str, int, str]] = []
        seen = set()

        def _add(a: str, b: str, idx: int, note: str) -> None:
            if a == b or (a, b) in seen:
                return
            seen.add((a, b))
            pair_candidates.append((a, b, seeds[idx % len(seeds)], note))

        for i in range(min(4, len(ranked))):
            for j in range(i + 1, min(4, len(ranked))):
                _add(ranked[i], ranked[j], len(pair_candidates), f"#{i+1} {ranked[i]} vs #{j+1} {ranked[j]}")
        if "mcts" in ranked and ranked[0] != "mcts":
            _add(ranked[0], "mcts", len(pair_candidates), f"Top bot ({ranked[0]}) vs mcts")
        if "hivemind" in ranked and ranked[0] != "hivemind":
            _add(ranked[0], "hivemind", len(pair_candidates), f"Top bot ({ranked[0]}) vs hivemind")

        selected = pair_candidates[: max(1, int(args.num_replays))]
        replays = []
        cat = "Round Robin (Redirects ON)" if allow_redirect else "Round Robin (Redirects OFF)"
        print(f"\nRecording {len(selected)} 20 Hz replays...")
        for p1_name, p2_name, seed, note in selected:
            b1, b2 = make_bot(p1_name), make_bot(p2_name)
            if hasattr(b1, "reset"):
                b1.reset()
            if hasattr(b2, "reset"):
                b2.reset()
            e1, e2 = res.estimates[p1_name], res.estimates[p2_name]
            w, d, l = h2h[(p1_name, p2_name)]
            rec = record_sim_match_20hz(
                b1.act,
                b2.act,
                p1_name=p1_name,
                p2_name=p2_name,
                seed=seed,
                **sim_kw,
                category=cat,
                title=f"{p1_name} vs {p2_name} (seed {seed})",
                subtitle=f"{note} | Elo {e1.elo:+.0f} vs {e2.elo:+.0f} | H2H {w}-{d}-{l}",
            )
            replays.append(rec)
            print(
                f"  Recorded: {rec['title']} | ticks={rec['steps']} | "
                f"sends={rec['sends'][0]}/{rec['sends'][1]} | redirs={rec['redirects'][0]}/{rec['redirects'][1]}"
            )

        out_html = Path(args.replays_out)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_replay_html(replays), encoding="utf-8")
        print(f"Wrote {out_html} ({out_html.stat().st_size / (1024 * 1024):.2f} MB)")
        if args.serve:
            _serve_directory(out_html.parent, args.port, out_html.name)

    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    if not args.match:
        raise ValueError("Provide at least one --match P1:P2[:SEED] (e.g. --match waffleopt:sparkyn:100).")

    sim_cfg = _build_sim_config(args)
    sim_kw = _sim_config_to_arena_kwargs(sim_cfg)
    replays = []
    for idx, m_spec in enumerate(args.match):
        p1_name, p2_name, seed = parse_match_spec(m_spec, default_seed=int(args.seed) + idx)
        b1, b2 = make_bot(p1_name), make_bot(p2_name)
        if hasattr(b1, "reset"):
            b1.reset()
        if hasattr(b2, "reset"):
            b2.reset()
        rec = record_sim_match_20hz(
            b1.act,
            b2.act,
            p1_name=p1_name,
            p2_name=p2_name,
            seed=seed,
            **sim_kw,
            category=args.category,
            title=f"{p1_name} vs {p2_name} (seed {seed})",
            subtitle=_format_sim_config(sim_cfg),
        )
        replays.append(rec)
        w_label = p1_name if rec["winner"] == 1 else (p2_name if rec["winner"] == 2 else "Draw")
        print(
            f"Recorded: {rec['title']} -> winner={w_label}, ticks={rec['steps']}, "
            f"sends={rec['sends'][0]}/{rec['sends'][1]}, redirs={rec['redirects'][0]}/{rec['redirects'][1]}"
        )

    out_html = Path(args.out)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_replay_html(replays), encoding="utf-8")
    print(f"Wrote {out_html} ({out_html.stat().st_size / (1024 * 1024):.2f} MB)")
    if args.serve:
        _serve_directory(out_html.parent, args.port, out_html.name)
    return 0


DEFAULT_LADDERS_DIR = "ladders"


def ladder_filename_for_config(cfg: Dict[str, Any]) -> str:
    """Build a canonical, self-describing ladder JSON filename from ``sim_config``."""
    n = _normalize_sim_config(cfg)
    prof_map = {"g2_classic": "g2", "g3_standard": "g3"}
    prof = prof_map.get(n["rules_profile"], n["rules_profile"])
    sym_tag = "sym" if n["symmetric"] else "asym"
    redir_tag = "redir" if n["allow_redirect"] else "noredir"
    parts = [
        prof,
        f"{n['width']:g}x{n['height']:g}",
        f"{n['num_planets']}p",
        sym_tag,
        f"ns{n['neutral_ships_min']}-{n['neutral_ships_max']}",
        f"np{n['neutral_prod_min']}-{n['neutral_prod_max']}",
    ]
    if n["home_ships"] != 100.0 or n["home_prod"] != 100.0:
        parts.append(f"h{n['home_ships']:g}-{n['home_prod']:g}")
    if n["fleet_speed"] != float(DEFAULT_FLEET_SPEED):
        parts.append(f"v{n['fleet_speed']:g}")
    if n["tick_dt"] != float(DEFAULT_TICK_DT):
        parts.append(f"dt{n['tick_dt']:g}")
    parts.append(f"t{n['max_ticks']}")
    parts.append(redir_tag)
    return "_".join(parts) + ".json"


def ladder_path_for_config(cfg: Dict[str, Any], directory: str | Path = DEFAULT_LADDERS_DIR) -> Path:
    return Path(directory) / ladder_filename_for_config(cfg)


def _resolve_ladder_path(args: argparse.Namespace) -> Path:
    explicit = getattr(args, "file", "")
    if explicit:
        return Path(explicit)
    return ladder_path_for_config(_build_sim_config(args))


def _load_ladder_file(path: Path) -> Tuple[EloLadder, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "ladder" in data and isinstance(data["ladder"], dict):
        ladder = EloLadder.from_dict(data["ladder"])
        sim_cfg = dict(data.get("sim_config", {}))
    else:
        ladder = EloLadder.from_dict(data)
        sim_cfg = {}
    return ladder, sim_cfg


def _save_ladder_file(path: Path, ladder: EloLadder, sim_config: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_checkpoints: Optional[List[Dict[str, Any]]] = None
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("checkpoints"), list):
                existing_checkpoints = list(old["checkpoints"])
        except Exception:
            existing_checkpoints = None
    payload: Dict[str, Any] = {
        "schema": "galcon_bot_arena_ladder_v1",
        "sim_config": dict(sim_config),
        "ladder": ladder.to_dict(),
    }
    if existing_checkpoints:
        payload["checkpoints"] = existing_checkpoints
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_named_spec(player_id: str, bot_type: str) -> BotSpec:
    spec = make_bot_spec(bot_type)
    return BotSpec(name=player_id, factory=spec.factory, kwargs=spec.kwargs)


def _select_spaced_opponents(ladder: EloLadder, candidate_id: str, k: int) -> List[PlayerEntry]:
    """Select ``k`` evenly spaced active playable rungs spanning the ladder (for brand-new candidates)."""
    pool = [p for p in ladder.active_rungs() if p.player_id != candidate_id and p.bot_type]
    if len(pool) <= k:
        return pool
    if k == 1:
        return [pool[-1]]
    indices = sorted({int(round(i * (len(pool) - 1) / (k - 1))) for i in range(k)})
    chosen = [pool[i] for i in indices]
    # Ensure the top rung is always included.
    if pool[-1] not in chosen:
        chosen[-1] = pool[-1]
    return chosen


def _resolve_opponent_entries(ladder: EloLadder, opp_arg: str, candidate_id: str, k: int, estimate_elo: Optional[float]) -> List[PlayerEntry]:
    raw = str(opp_arg).strip()
    if raw.lower() == "all":
        return [p for p in ladder.active_rungs() if p.player_id != candidate_id and p.bot_type]
    if raw.lower() != "auto":
        entries: List[PlayerEntry] = []
        for tok in raw.split(","):
            t = tok.strip()
            if not t:
                continue
            entry = ladder.players.get(t) or ladder.players.get(f"bot:{t}")
            if entry is None:
                # Allow evaluating against an unregistered built-in bot by registering it on the fly.
                pid = t if t.startswith("bot:") else f"bot:{t}"
                entry = ladder.register_player(PlayerEntry(player_id=pid, kind="bot", bot_type=t, active=True))
            if entry.player_id == candidate_id:
                continue
            if not entry.bot_type:
                raise ValueError(f"Opponent {entry.player_id!r} has no instantiable bot_type.")
            entries.append(entry)
        return entries

    # Auto selection: use Elo-targeted neighbors if we have a rating estimate or existing games;
    # otherwise span the ladder evenly so brand-new candidates avoid 0% / 100% sweeps.
    existing_est = ladder.estimates.get(candidate_id)
    has_games = existing_est is not None and existing_est.games > 0
    if estimate_elo is not None:
        saved_last = ladder.last_candidate_elo
        ladder.last_candidate_elo = float(estimate_elo)
        try:
            chosen = ladder.select_opponents(candidate_id=candidate_id, max_opponents=k)
        finally:
            ladder.last_candidate_elo = saved_last
        return [p for p in chosen if p.bot_type]
    if has_games:
        saved_last = ladder.last_candidate_elo
        ladder.last_candidate_elo = float(existing_est.elo)
        try:
            chosen = ladder.select_opponents(candidate_id=candidate_id, max_opponents=k)
        finally:
            ladder.last_candidate_elo = saved_last
        return [p for p in chosen if p.bot_type]
    return _select_spaced_opponents(ladder, candidate_id, k)


def _cmd_ladder_calibrate(args: argparse.Namespace) -> int:
    ladder_path = _resolve_ladder_path(args)
    if args.bots.strip().lower() == "all":
        bot_names = list_bots()
    else:
        bot_names = [b.strip() for b in args.bots.split(",") if b.strip()]
    if len(bot_names) < 2:
        raise ValueError("Calibration requires at least 2 bots.")

    seeds = parse_seeds(args.seeds)
    anchor_bot = args.anchor.strip() if args.anchor else ("random" if "random" in bot_names else bot_names[0])
    if anchor_bot not in bot_names:
        bot_names = [anchor_bot, *bot_names]
    else:
        bot_names = [anchor_bot, *[b for b in bot_names if b != anchor_bot]]

    sim_config = _build_sim_config(args)
    sim_kw = _sim_config_to_arena_kwargs(sim_config)

    if ladder_path.is_file() and not args.reset:
        ladder, existing_cfg = _load_ladder_file(ladder_path)
        existing_norm = _normalize_sim_config(existing_cfg)
        if existing_cfg and existing_norm != sim_config:
            diffs = {
                k: (existing_norm[k], sim_config[k])
                for k in sim_config
                if existing_norm.get(k) != sim_config[k]
            }
            raise ValueError(
                f"Existing ladder {ladder_path} has incompatible sim_config diffs (existing -> requested): {diffs}. "
                f"Use a separate --file for a different map/rules distribution, or pass --reset to overwrite."
            )
        for b in bot_names:
            pid = f"bot:{b}"
            ver = get_bot_version(b) or None
            if pid not in ladder.players:
                ladder.register_player(PlayerEntry(player_id=pid, kind="bot", bot_type=b, version=ver, active=True))
            elif ver and not ladder.players[pid].version:
                ladder.players[pid].version = ver
        if getattr(args, "no_save_checkpoints", False):
            ladder.save_checkpoints = False
    else:
        ladder = EloLadder(
            anchor_bots=bot_names,
            anchor_elo=float(args.anchor_elo),
            opponents_per_eval=5,
            save_checkpoints=not bool(getattr(args, "no_save_checkpoints", False)),
        )
        for b in bot_names:
            ver = get_bot_version(b) or None
            if ver and f"bot:{b}" in ladder.players:
                ladder.players[f"bot:{b}"].version = ver

    specs = [_make_named_spec(f"bot:{b}", b) for b in bot_names]
    pairs = list(itertools.combinations(specs, 2))
    total_games = len(pairs) * len(seeds) * 2
    print(
        f"Calibrating ladder ({ladder_path}): {len(specs)} bots, {len(seeds)} seeds "
        f"({len(seeds) * 2} games/pair, {total_games} total games) [{_format_sim_config(sim_config)}]..."
    )

    t0 = time.perf_counter()
    arena = SimArena(**sim_kw, max_workers=args.workers)
    outcomes = arena.run_pairs(pairs, seeds=seeds)
    elapsed = time.perf_counter() - t0

    meta = {"seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "kind": "calibrate"}
    for o in outcomes:
        ladder.record_match(o.player_a, o.player_b, o.wins_a, o.draws, o.losses_a, metadata=meta)
    ladder.fit_ratings()
    _save_ladder_file(ladder_path, ladder, sim_config)

    print(f"\nCalibration finished in {elapsed:.2f}s (saved to {ladder_path})\n")
    print(ladder.format_leaderboard(active_only=False))
    return 0


def _cmd_ladder_eval(args: argparse.Namespace) -> int:
    ladder_path = _resolve_ladder_path(args)
    if not ladder_path.is_file():
        flag = " --no-redirect" if getattr(args, "no_redirect", False) else ""
        raise FileNotFoundError(
            f"Ladder file not found: {ladder_path}. Run `python -m galcon_bot_arena ladder calibrate{flag}` first."
        )

    ladder, raw_sim_cfg = _load_ladder_file(ladder_path)
    sim_cfg = _normalize_sim_config(raw_sim_cfg)
    sim_kw = _sim_config_to_arena_kwargs(sim_cfg)

    bot_spec_name = str(args.bot).strip()
    candidate_id = str(args.label).strip() if args.label else bot_spec_name
    seeds = parse_seeds(args.seeds)
    no_save_ckpt = bool(getattr(args, "no_save_checkpoint", False))
    transient = bool(args.dry_run or no_save_ckpt or not ladder.save_checkpoints)

    if not transient:
        if candidate_id not in ladder.players:
            ladder.register_player(
                PlayerEntry(
                    player_id=candidate_id,
                    kind="checkpoint",
                    bot_type=bot_spec_name,
                    version=get_bot_version(bot_spec_name) or None,
                    active=bool(args.activate),
                )
            )
        elif args.activate:
            ladder.players[candidate_id].active = True

    opp_entries = _resolve_opponent_entries(
        ladder,
        args.opponents,
        candidate_id=candidate_id,
        k=max(1, int(args.num_opponents)),
        estimate_elo=args.estimate_elo,
    )
    if not opp_entries:
        raise ValueError("No playable opponents found on the ladder.")

    cand_spec = _make_named_spec(candidate_id, bot_spec_name)
    pairs = [(cand_spec, _make_named_spec(op.player_id, str(op.bot_type))) for op in opp_entries]
    total_games = len(pairs) * len(seeds) * 2
    opp_names = ", ".join(op.player_id for op in opp_entries)
    print(
        f"Evaluating {candidate_id} ({bot_spec_name}) against {len(pairs)} opponents [{opp_names}], "
        f"{len(seeds)} seeds ({len(seeds) * 2} games/opp, {total_games} games total) "
        f"[{_format_sim_config(sim_cfg)}]..."
    )

    t0 = time.perf_counter()
    arena = SimArena(**sim_kw, max_workers=args.workers)
    outcomes = arena.run_pairs(pairs, seeds=seeds)
    elapsed = time.perf_counter() - t0

    meta = {"seeds": [seeds[0], seeds[-1]], "n_seeds": len(seeds), "kind": "eval", "bot_spec": bot_spec_name}
    pruned_entries: List[PlayerEntry] = []

    if transient:
        new_records = [
            MatchRecord(
                player_a=o.player_a,
                player_b=o.player_b,
                wins_a=o.wins_a,
                draws=o.draws,
                losses_a=o.losses_a,
                metadata=meta,
            )
            for o in outcomes
        ]
        view_estimates = ladder.fit_with_candidate(
            candidate_id,
            new_records,
            ignore_existing_matches=True,
        )
        cand_est = view_estimates[candidate_id]
        if not args.dry_run:
            if math.isfinite(cand_est.elo):
                ladder.last_candidate_elo = float(cand_est.elo)
            ladder.eval_history.append(
                {
                    "player_id": candidate_id,
                    "bot_spec": bot_spec_name,
                    "elo": round(cand_est.elo, 2) if math.isfinite(cand_est.elo) else None,
                    "elo_std": round(cand_est.elo_std, 2) if math.isfinite(cand_est.elo_std) else None,
                    "opponents": [op.player_id for op in opp_entries],
                    "games_added": total_games,
                    "saved_checkpoint": False,
                    "timestamp": time.time(),
                }
            )
    else:
        for o in outcomes:
            ladder.record_match(o.player_a, o.player_b, o.wins_a, o.draws, o.losses_a, metadata=meta)
        ladder.fit_ratings()
        prune_keep_latest = getattr(args, "prune_keep_latest", None)
        if prune_keep_latest is not None:
            pruned_entries = ladder.prune_bot_checkpoints(
                bot_type=bot_spec_name,
                keep_latest=int(prune_keep_latest),
                keep_best=int(getattr(args, "prune_keep_best", 1)),
                keep_active=not bool(getattr(args, "prune_include_active", False)),
                protected_ids={candidate_id},
                preserve_connectivity=True,
                prune_eval_history=False,
            )
        view_estimates = ladder.estimates
        cand_est = ladder.estimates[candidate_id]
        if math.isfinite(cand_est.elo):
            ladder.last_candidate_elo = float(cand_est.elo)
        ladder.eval_history.append(
            {
                "player_id": candidate_id,
                "bot_spec": bot_spec_name,
                "elo": round(cand_est.elo, 2) if math.isfinite(cand_est.elo) else None,
                "elo_std": round(cand_est.elo_std, 2) if math.isfinite(cand_est.elo_std) else None,
                "opponents": [op.player_id for op in opp_entries],
                "games_added": total_games,
                "saved_checkpoint": True,
                "timestamp": time.time(),
            }
        )

    def _view_elo(pid: str) -> float:
        est = view_estimates.get(pid)
        return float(est.elo) if est is not None else ladder.get_elo(pid)

    print(f"\nEvaluation finished in {elapsed:.2f}s:")
    print(f"  {candidate_id}: {cand_est.elo:+.1f} +/- {cand_est.elo_std:.1f} Elo ({cand_est.wins}-{cand_est.draws}-{cand_est.losses})\n")
    print(f"  {'Opponent':22s} | {'Opp Elo':>8s} | {'W-D-L':11s} | {'Score %':>7s}")
    print("  " + "-" * 58)
    for o in sorted(outcomes, key=lambda x: _view_elo(x.player_b), reverse=True):
        opp_elo = _view_elo(o.player_b)
        tot = max(1, o.wins_a + o.draws + o.losses_a)
        sc = (o.wins_a + 0.5 * o.draws) / tot * 100.0
        print(f"  {o.player_b:22s} | {opp_elo:+8.1f} | {o.wins_a:3d}-{o.draws:2d}-{o.losses_a:3d} | {sc:6.1f}%")

    if pruned_entries:
        pruned_ids = ", ".join(p.player_id for p in pruned_entries)
        print(f"\nPruned {len(pruned_entries)} old checkpoint(s) of {bot_spec_name}: {pruned_ids}")

    if args.dry_run:
        print("\nDry run (--dry-run/--no-save): ladder file was NOT modified.")
    elif transient:
        _save_ladder_file(ladder_path, ladder, sim_cfg)
        reason = "--no-save-checkpoint" if no_save_ckpt else "ladder save_checkpoints=False"
        print(
            f"\nCheckpoint not persisted ({reason}): updated eval_history & last_candidate_elo in {ladder_path}"
        )
    else:
        _save_ladder_file(ladder_path, ladder, sim_cfg)
        print(f"\nUpdated ladder saved to {ladder_path}")

    print("\n" + ladder.format_leaderboard(active_only=False, estimates=view_estimates if transient else None))

    if args.replays_out:
        replays = []
        for idx, o in enumerate(outcomes[: max(1, int(args.num_replays))]):
            opp_entry = ladder.players[o.player_b]
            b1 = make_bot(bot_spec_name)
            b2 = make_bot(str(opp_entry.bot_type))
            if hasattr(b1, "reset"):
                b1.reset()
            if hasattr(b2, "reset"):
                b2.reset()
            seed = seeds[idx % len(seeds)]
            rec = record_sim_match_20hz(
                b1.act,
                b2.act,
                p1_name=candidate_id,
                p2_name=o.player_b,
                seed=seed,
                **sim_kw,
                category="Ladder Eval",
                title=f"{candidate_id} vs {o.player_b} (seed {seed})",
                subtitle=f"Elo {cand_est.elo:+.0f} vs {_view_elo(o.player_b):+.0f} | Eval {o.wins_a}-{o.draws}-{o.losses_a}",
            )
            replays.append(rec)
        out_html = Path(args.replays_out)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_replay_html(replays), encoding="utf-8")
        print(f"\nWrote {len(replays)} eval replays to {out_html}")

    return 0


def _cmd_ladder_prune(args: argparse.Namespace) -> int:
    ladder_path = _resolve_ladder_path(args)
    if not ladder_path.is_file():
        raise FileNotFoundError(f"Ladder file not found: {ladder_path}")

    explicit_players = [p.strip() for p in str(args.players).split(",") if p.strip()]
    bot_filter = str(args.bot).strip() or None
    prefix_filter = str(args.prefix).strip() or None
    if explicit_players and (bot_filter is not None or prefix_filter is not None):
        raise ValueError("Cannot combine --players with --bot or --prefix.")

    ladder, sim_cfg = _load_ladder_file(ladder_path)
    matches_before = len(ladder.matches)
    if explicit_players:
        removed = ladder.remove_players(
            explicit_players,
            preserve_connectivity=not bool(args.allow_disconnect),
            prune_eval_history=bool(args.prune_history),
            refit=True,
        )
    else:
        removed = ladder.prune_bot_checkpoints(
            bot_type=bot_filter,
            prefix=prefix_filter,
            keep_latest=int(args.keep_latest),
            keep_best=int(args.keep_best),
            keep_active=not bool(args.include_active),
            preserve_connectivity=not bool(args.allow_disconnect),
            prune_eval_history=bool(args.prune_history),
        )

    matches_dropped = matches_before - len(ladder.matches)
    if not removed:
        print(f"No checkpoints pruned from {ladder_path}.")
        return 0

    removed_ids = ", ".join(p.player_id for p in removed)
    print(
        f"Pruned {len(removed)} checkpoint(s) ({matches_dropped} match record(s) dropped): {removed_ids}"
    )
    if args.dry_run:
        print("Dry run (--dry-run/--no-save): ladder file was NOT modified.")
    else:
        _save_ladder_file(ladder_path, ladder, sim_cfg)
        print(f"Updated ladder saved to {ladder_path}")

    print("\n" + ladder.format_leaderboard(active_only=False))
    return 0


def _cmd_ladder_show(args: argparse.Namespace) -> int:
    ladder_path = _resolve_ladder_path(args)
    if not ladder_path.is_file():
        raise FileNotFoundError(f"Ladder file not found: {ladder_path}")
    ladder, sim_cfg = _load_ladder_file(ladder_path)
    raw_data = json.loads(ladder_path.read_text(encoding="utf-8"))
    ext_ckpts = raw_data.get("checkpoints", []) if isinstance(raw_data, dict) else []
    total_games = sum(m.total_games for m in ladder.matches)
    ckpt_tag = f" | external_checkpoints={len(ext_ckpts)}" if ext_ckpts else ""
    print(f"Ladder: {ladder_path} | players={len(ladder.players)} | match_records={len(ladder.matches)} | total_games={total_games}{ckpt_tag}")
    print(f"Map/Rules: {_format_sim_config(sim_cfg)}\n")
    print(ladder.format_leaderboard(active_only=bool(args.active_only)))
    if ext_ckpts:
        from galcon_bot_arena.ladders import load_canonical_ladder

        canon = load_canonical_ladder(ladder_path)
        print("\nUnified Canonical Ladder (Arena Bots + Anchored Neural Checkpoints):")
        print(canon.format_unified_leaderboard(active_only=bool(args.active_only)))
    if ladder.eval_history and not args.no_history:
        print("\nRecent evaluations:")
        for item in ladder.eval_history[-10:]:
            elo_s = f"{item['elo']:+7.1f}" if item.get("elo") is not None else "    n/a"
            std_s = f"{item['elo_std']:4.1f}" if item.get("elo_std") is not None else " inf"
            tag = " [unsaved]" if item.get("saved_checkpoint") is False else ""
            print(
                f"  {item['player_id']:20s} ({item['bot_spec']}) -> "
                f"{elo_s} +/- {std_s} Elo (+{item['games_added']} games){tag}"
            )
    return 0


def _cmd_ladder_list(args: argparse.Namespace) -> int:
    ladders_dir = Path(args.dir)
    if not ladders_dir.is_dir():
        print(f"No ladders directory found at {ladders_dir}")
        return 0
    files = sorted(ladders_dir.glob("*.json"))
    if not files:
        print(f"No ladder JSON files found in {ladders_dir}")
        return 0
    print(f"Saved ladders in {ladders_dir} ({len(files)}):")
    for fpath in files:
        try:
            ladder, sim_cfg = _load_ladder_file(fpath)
            total_games = sum(m.total_games for m in ladder.matches)
            rows = ladder.leaderboard(active_only=False)
            top_str = f"#1 {rows[0].player_id} ({rows[0].elo:+.1f} +/- {rows[0].elo_std:.1f})" if rows else "empty"
            print(f"  {fpath.name}")
            print(f"    {_format_sim_config(sim_cfg)} | {len(ladder.players)} bots | {total_games} games | {top_str}")
        except Exception as exc:
            print(f"  {fpath.name} (unreadable: {exc})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m galcon_bot_arena",
        description="Galcon Bot Arena CLI: inspect bots, run Elo tournaments, and record 20 Hz HTML5 replays.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bots = sub.add_parser("bots", help="List all registered bots and their implementation backend.")
    p_bots.set_defaults(func=_cmd_bots)

    p_rr = sub.add_parser(
        "tournament",
        aliases=["rr"],
        help="Run a parallel duplicate-bridge round-robin tournament with Bradley-Terry Elo.",
    )
    p_rr.add_argument("--bots", default="all", help="Comma-separated bot names or 'all' (default: all).")
    p_rr.add_argument("--seeds", default="100..109", help="Seed list/range, e.g. '100..109' or '1,2,3'.")
    _add_map_args(p_rr)
    p_rr.add_argument("--anchor", default="", help="Elo anchor bot name (default: 'random' if present).")
    p_rr.add_argument("--anchor-elo", type=float, default=0.0, help="Anchor Elo value (default: 0.0).")
    p_rr.add_argument("--workers", type=int, default=None, help="Max parallel worker processes.")
    p_rr.add_argument("--no-h2h", action="store_true", help="Omit head-to-head win-rate matrix.")
    p_rr.add_argument("--json-out", default="", help="Optional path to save JSON tournament results.")
    p_rr.add_argument("--replays-out", default="", help="Optional path to write top-match 20 Hz HTML replays.")
    p_rr.add_argument("--num-replays", type=int, default=6, help="Number of replays to record with --replays-out.")
    p_rr.add_argument("--serve", action="store_true", help="Serve the generated replay file over HTTP.")
    p_rr.add_argument("--port", type=int, default=8765, help="HTTP server port when --serve is set.")
    p_rr.set_defaults(func=_cmd_tournament)

    p_rep = sub.add_parser("replay", help="Record one or more 20 Hz HTML5 replays.")
    p_rep.add_argument(
        "--match",
        action="append",
        default=[],
        help="Match spec 'p1:p2[:seed]', 'p1/p2[/seed]', or 'p1 vs p2[@seed]' (repeatable).",
    )
    p_rep.add_argument("--seed", type=int, default=100, help="Default base seed when omitted in --match.")
    _add_map_args(p_rep)
    p_rep.add_argument("--category", default="Sim Match", help="Replay category label in viewer.")
    p_rep.add_argument("--out", default="replays/replays.html", help="Output HTML path.")
    p_rep.add_argument("--serve", action="store_true", help="Serve the generated replay file over HTTP.")
    p_rep.add_argument("--port", type=int, default=8765, help="HTTP server port when --serve is set.")
    p_rep.set_defaults(func=_cmd_replay)

    p_lad = sub.add_parser(
        "ladder",
        help="Persistent Bradley-Terry Elo ladder: calibrate built-ins once and evaluate candidates cleanly.",
    )
    lad_sub = p_lad.add_subparsers(dest="ladder_cmd", required=True)

    p_cal = lad_sub.add_parser("calibrate", help="Run/append a round-robin calibration on benchmark bots.")
    p_cal.add_argument(
        "--file",
        default="",
        help="Explicit ladder JSON path (default: auto-derived in ladders/ from map/rules flags).",
    )
    p_cal.add_argument("--bots", default="all", help="Comma-separated bot names or 'all' (default: all).")
    p_cal.add_argument("--seeds", default="1000..1049", help="Seed list/range (default: 1000..1049 = 100 games/pair).")
    p_cal.add_argument("--anchor", default="random", help="Anchor bot name pinned to --anchor-elo (default: random).")
    p_cal.add_argument("--anchor-elo", type=float, default=0.0, help="Anchor Elo value (default: 0.0).")
    _add_map_args(p_cal, no_redirect_help="Calibrate a no-redirect ladder (allow_redirect=False).")
    p_cal.add_argument("--workers", type=int, default=None, help="Max parallel worker processes.")
    p_cal.add_argument(
        "--no-save-checkpoints",
        action="store_true",
        help="Configure ladder to omit checkpoint players/matches when saving to JSON (anchor bots only).",
    )
    p_cal.add_argument("--reset", action="store_true", help="Overwrite existing ladder file instead of appending.")
    p_cal.set_defaults(func=_cmd_ladder_calibrate)

    p_eval = lad_sub.add_parser("eval", help="Evaluate a candidate bot against the calibrated ladder.")
    p_eval.add_argument("bot", help="Bot spec to instantiate (e.g. 'hivemind', 'mcts:32').")
    p_eval.add_argument("--as", dest="label", default="", help="Versioned player ID on ladder (e.g. 'hivemind_v1').")
    p_eval.add_argument(
        "--file",
        default="",
        help="Explicit ladder JSON path (default: auto-derived in ladders/ from map/rules flags).",
    )
    _add_map_args(p_eval, no_redirect_help="Select the no-redirect ladder when --file is omitted.")
    p_eval.add_argument("--opponents", default="auto", help="'auto', 'all', or comma-separated opponent names.")
    p_eval.add_argument("--num-opponents", type=int, default=5, help="Opponents to pick when --opponents auto (default: 5).")
    p_eval.add_argument("--estimate-elo", type=float, default=None, help="Optional Elo hint for targeted auto opponent selection.")
    p_eval.add_argument("--seeds", default="2000..2024", help="Seed list/range (default: 2000..2024 = 50 games/opp).")
    p_eval.add_argument("--workers", type=int, default=None, help="Max parallel worker processes.")
    p_eval.add_argument(
        "--dry-run",
        "--no-save",
        dest="dry_run",
        action="store_true",
        help="Score candidate in memory without modifying the ladder JSON.",
    )
    p_eval.add_argument(
        "--no-save-checkpoint",
        action="store_true",
        help="Score candidate transiently without saving the checkpoint player or its matches to JSON (updates eval_history and last_candidate_elo).",
    )
    p_eval.add_argument("--activate", action="store_true", help="Mark candidate as an active playable rung on the ladder.")
    p_eval.add_argument(
        "--prune-keep-latest",
        type=int,
        default=None,
        help="After saving, hard-prune older checkpoints of the same bot, keeping the N most recent (plus --prune-keep-best).",
    )
    p_eval.add_argument(
        "--prune-keep-best",
        type=int,
        default=1,
        help="When --prune-keep-latest is set, also keep the top M highest-Elo checkpoints of the same bot (default: 1).",
    )
    p_eval.add_argument(
        "--prune-include-active",
        action="store_true",
        help="When --prune-keep-latest is set, also allow pruning older active checkpoints of the same bot.",
    )
    p_eval.add_argument("--replays-out", default="", help="Optional HTML file to record sample 20 Hz eval replays.")
    p_eval.add_argument("--num-replays", type=int, default=4, help="Max eval replays to record with --replays-out.")
    p_eval.set_defaults(func=_cmd_ladder_eval)

    p_prune = lad_sub.add_parser(
        "prune",
        help="Hard-prune old checkpoints of a bot (or explicit player IDs) and their matches from a ladder JSON.",
    )
    p_prune.add_argument(
        "--file",
        default="",
        help="Explicit ladder JSON path (default: auto-derived in ladders/ from map/rules flags).",
    )
    _add_map_args(p_prune, no_redirect_help="Select the no-redirect ladder when --file is omitted.")
    p_prune.add_argument("--bot", default="", help="Bot type to prune checkpoints for (e.g. 'hivemind'); omit to prune per bot type.")
    p_prune.add_argument("--prefix", default="", help="Optional player_id prefix filter (e.g. 'ppo_run1_').")
    p_prune.add_argument("--players", default="", help="Comma-separated explicit player IDs to remove directly.")
    p_prune.add_argument("--keep-latest", type=int, default=1, help="Most recent checkpoints to keep per bot (default: 1).")
    p_prune.add_argument("--keep-best", type=int, default=1, help="Highest-Elo checkpoints to keep per bot (default: 1).")
    p_prune.add_argument("--include-active", action="store_true", help="Also allow pruning active checkpoint rungs.")
    p_prune.add_argument(
        "--allow-disconnect",
        action="store_true",
        help="Allow deleting bridge checkpoints even if it disconnects other retained players from the anchor.",
    )
    p_prune.add_argument("--prune-history", action="store_true", help="Also remove pruned player IDs from eval_history.")
    p_prune.add_argument(
        "--dry-run",
        "--no-save",
        dest="dry_run",
        action="store_true",
        help="Show which checkpoints would be pruned without modifying the ladder JSON.",
    )
    p_prune.set_defaults(func=_cmd_ladder_prune)

    p_show = lad_sub.add_parser("show", help="Display the saved Elo ladder leaderboard and history.")
    p_show.add_argument(
        "--file",
        default="",
        help="Explicit ladder JSON path (default: auto-derived in ladders/ from map/rules flags).",
    )
    _add_map_args(p_show, no_redirect_help="Select the no-redirect ladder when --file is omitted.")
    p_show.add_argument("--active-only", action="store_true", help="Hide archived candidate snapshots.")
    p_show.add_argument("--no-history", action="store_true", help="Omit recent evaluation log.")
    p_show.set_defaults(func=_cmd_ladder_show)

    p_list = lad_sub.add_parser("list", help="List all saved calibrated ladder files and their map/rules configs.")
    p_list.add_argument("--dir", default=DEFAULT_LADDERS_DIR, help=f"Directory to scan (default: {DEFAULT_LADDERS_DIR}).")
    p_list.set_defaults(func=_cmd_ladder_list)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
