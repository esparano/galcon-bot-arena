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
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from galcon_bot_arena.arena import SimArena
from galcon_bot_arena.bots import CPP_BOT_KINDS, HAS_CPP_BOTS, list_bots, make_bot, make_bot_spec
from galcon_bot_arena.replay import record_sim_match_20hz, render_replay_html
from galcon_bot_arena.sim import DEFAULT_MAX_TICKS, HAS_FAST_SIM_CPP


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
    print(f"{'Bot':16s} | {'Backend'}")
    print("-" * 38)
    for name in bots:
        print(f"{name:16s} | {_bot_backend_label(name)}")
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


def _cmd_tournament(args: argparse.Namespace) -> int:
    if args.bots.strip().lower() == "all":
        bot_names = list_bots()
    else:
        bot_names = [b.strip() for b in args.bots.split(",") if b.strip()]
    if len(bot_names) < 2:
        raise ValueError("Tournament requires at least 2 bots.")

    seeds = parse_seeds(args.seeds)
    allow_redirect = not bool(args.no_redirect)
    anchor_name = args.anchor if args.anchor else ("random" if "random" in bot_names else bot_names[0])

    specs = [make_bot_spec(name) for name in bot_names]
    n_pairs = len(specs) * (len(specs) - 1) // 2
    total_games = n_pairs * len(seeds) * 2
    print(
        f"Running round-robin: {len(specs)} bots, {len(seeds)} seeds "
        f"({len(seeds) * 2} games/pair, {total_games} total games, "
        f"planets={args.planets}, allow_redirect={allow_redirect})..."
    )

    arena = SimArena(
        num_planets=int(args.planets),
        max_ticks=int(args.max_ticks),
        allow_redirect=allow_redirect,
        max_workers=args.workers,
    )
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
            "num_planets": int(args.planets),
            "max_ticks": int(args.max_ticks),
            "allow_redirect": allow_redirect,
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
                num_planets=int(args.planets),
                max_ticks=int(args.max_ticks),
                allow_redirect=allow_redirect,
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

    allow_redirect = not bool(args.no_redirect)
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
            num_planets=int(args.planets),
            max_ticks=int(args.max_ticks),
            allow_redirect=allow_redirect,
            category=args.category,
            title=f"{p1_name} vs {p2_name} (seed {seed})",
            subtitle=(
                f"{'Redirects ON' if allow_redirect else 'Redirects OFF'} | "
                f"{args.planets} planets"
            ),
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
    p_rr.add_argument("--planets", type=int, default=16, help="Number of planets per map (default: 16).")
    p_rr.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS, help="Max ticks per game.")
    p_rr.add_argument("--no-redirect", action="store_true", help="Disable mid-flight fleet redirects.")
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
    p_rep.add_argument("--planets", type=int, default=16, help="Number of planets per map (default: 16).")
    p_rep.add_argument("--max-ticks", type=int, default=DEFAULT_MAX_TICKS, help="Max ticks per game.")
    p_rep.add_argument("--no-redirect", action="store_true", help="Disable mid-flight fleet redirects.")
    p_rep.add_argument("--category", default="Sim Match", help="Replay category label in viewer.")
    p_rep.add_argument("--out", default="replays/replays.html", help="Output HTML path.")
    p_rep.add_argument("--serve", action="store_true", help="Serve the generated replay file over HTTP.")
    p_rep.add_argument("--port", type=int, default=8765, help="HTTP server port when --serve is set.")
    p_rep.set_defaults(func=_cmd_replay)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
