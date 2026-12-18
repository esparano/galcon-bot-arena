"""Multiprocessing simultaneous-tick GalconSim tournament arena with Bradley-Terry Elo.

Runs duplicate-bridge paired matches (identical mirrored maps played from both Player 1 and
Player 2 seats) across parallel CPU workers, computes Bradley-Terry MLE Elo ratings + standard
errors via ``galcon_bot_arena.elo``, tracks per-bot move latency (mean / P95 ms), and can optionally
record sample 20 Hz HTML5 replays via ``galcon_bot_arena.replay``.
"""

from __future__ import annotations

import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from galcon_bot_arena.elo import EloEstimate, MatchRecord, fit_bradley_terry_elo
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
    Order,
    RulesProfile,
    g3_calculate_bounds,
    generate_galcon_map,
    get_rules_profile,
    resolve_map_dimensions,
)


@dataclass
class BotSpec:
    """Picklable specification for constructing a bot inside worker processes."""

    name: str
    factory: Callable[..., Any]
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def create(self) -> Any:
        return self.factory(**self.kwargs)


@dataclass
class MatchOutcome:
    player_a: str
    player_b: str
    wins_a: int
    draws: int
    losses_a: int
    avg_ticks: float
    times_a_ms: List[float] = field(default_factory=list)
    times_b_ms: List[float] = field(default_factory=list)


@dataclass
class ArenaResult:
    estimates: Dict[str, EloEstimate]
    outcomes: List[MatchOutcome]
    latency_ms: Dict[str, Tuple[float, float]]  # player -> (mean_ms, p95_ms)
    elapsed_sec: float

    def format_leaderboard(self) -> str:
        rows = sorted(self.estimates.values(), key=lambda e: e.elo, reverse=True)
        lines = [
            f"{'Bot':18s} | {'BT Elo':14s} | {'W-D-L':13s} | {'Win %':6s} | {'Mean / P95 ms'}",
            "-" * 74,
        ]
        for e in rows:
            tot = max(1, e.games)
            wr = (e.wins + 0.5 * e.draws) / tot * 100.0
            mean_ms, p95_ms = self.latency_ms.get(e.player_id, (0.0, 0.0))
            lines.append(
                f"{e.player_id:18s} | {e.elo:+6.1f} +/- {e.elo_std:4.1f} "
                f"| {e.wins:3d}-{e.draws:2d}-{e.losses:3d}   | {wr:5.1f}% | {mean_ms:5.2f} / {p95_ms:5.2f} ms"
            )
        return "\n".join(lines)


def _invoke_bot(bot: Any, sim: GalconSim, player: int) -> Sequence[Order]:
    if hasattr(bot, "act"):
        return bot.act(sim, player) or ()
    return bot(sim, player) or ()


def _reset_bot(bot: Any) -> None:
    if hasattr(bot, "reset"):
        bot.reset()


def play_sim_match(
    spec_a: BotSpec,
    spec_b: BotSpec,
    *,
    seeds: Sequence[int],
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
    rules_profile: Union[str, RulesProfile] = "g2_classic",
    game_mode: Optional[str] = None,
    map_generator: Optional[str] = None,
) -> MatchOutcome:
    """Play duplicate-bridge paired games (2 games per seed, swapping seats) between two bots."""
    prof = get_rules_profile(rules_profile)
    use_g3_defaults = prof.rules_mode != 0
    eff_n_ships_min = prof.neutral_ships_min if (use_g3_defaults and neutral_ships_min == NEUTRAL_SHIPS_MIN) else neutral_ships_min
    eff_n_ships_max = prof.neutral_ships_max if (use_g3_defaults and neutral_ships_max == NEUTRAL_SHIPS_MAX) else neutral_ships_max
    eff_n_prod_min = prof.neutral_prod_min if (use_g3_defaults and neutral_prod_min == NEUTRAL_PROD_MIN) else neutral_prod_min
    eff_n_prod_max = prof.neutral_prod_max if (use_g3_defaults and neutral_prod_max == NEUTRAL_PROD_MAX) else neutral_prod_max
    if use_g3_defaults and width is None and height is None and density is None and auto_size is None:
        resolved_w, resolved_h = g3_calculate_bounds(num_planets)
    else:
        resolved_w, resolved_h = resolve_map_dimensions(
            num_planets=num_planets,
            symmetric=symmetric,
            width=width,
            height=height,
            density=density,
            auto_size=auto_size,
            aspect_ratio=aspect_ratio,
        )
    bot_a = spec_a.create()
    bot_b = spec_b.create()
    wins_a = draws = losses_a = 0
    times_a: List[float] = []
    times_b: List[float] = []
    ticks_list: List[int] = []

    use_custom_gen_or_mode = (game_mode is not None and str(game_mode).strip().lower() != "classic") or (
        map_generator is not None and str(map_generator).strip().lower() in ("saand", "philgen3", "g3_classic")
    )

    for seed in seeds:
        if use_custom_gen_or_mode:
            base_sim = GalconSim.create(
                seed=int(seed),
                num_planets=num_planets,
                num_players=2,
                width=resolved_w,
                height=resolved_h,
                fleet_speed=fleet_speed,
                tick_dt=tick_dt,
                max_ticks=max_ticks,
                symmetric=symmetric,
                allow_redirect=allow_redirect,
                physics_substeps=physics_substeps,
                use_cpp=True,
                rules_profile=prof,
                game_mode=game_mode,
                map_generator=map_generator,
            )
            planets_base = None
        else:
            base_sim = None
            planets_base = generate_galcon_map(
                seed=int(seed),
                num_planets=num_planets,
                width=resolved_w,
                height=resolved_h,
                home_ships=home_ships,
                home_prod=home_prod,
                neutral_ships_min=eff_n_ships_min,
                neutral_ships_max=eff_n_ships_max,
                neutral_prod_min=eff_n_prod_min,
                neutral_prod_max=eff_n_prod_max,
                symmetric=symmetric,
                rules_profile=prof,
            )
        for swap in (False, True):
            _reset_bot(bot_a)
            _reset_bot(bot_b)
            if base_sim is not None:
                sim = base_sim.clone(use_cpp=True)
            else:
                sim = GalconSim(
                    [type(p)(p.id, p.owner, p.ships, p.x, p.y, p.production, p.radius, p.flags, p.region) for p in planets_base],
                    [],
                    width=resolved_w,
                    height=resolved_h,
                    fleet_speed=fleet_speed,
                    tick_dt=tick_dt,
                    max_ticks=max_ticks,
                    allow_redirect=allow_redirect,
                    physics_substeps=physics_substeps,
                    use_cpp=True,
                    rules_profile=prof,
                )
            p1_bot, p2_bot = (bot_b, bot_a) if swap else (bot_a, bot_b)
            while not sim.done and sim.tick < sim.max_ticks:
                t0 = time.perf_counter()
                o1 = list(_invoke_bot(p1_bot, sim, 1))
                dt1 = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                o2 = list(_invoke_bot(p2_bot, sim, 2))
                dt2 = (time.perf_counter() - t1) * 1000.0
                if swap:
                    times_b.append(dt1)
                    times_a.append(dt2)
                else:
                    times_a.append(dt1)
                    times_b.append(dt2)
                sim.step({1: o1, 2: o2})

            w = sim.winner()
            a_seat = 2 if swap else 1
            b_seat = 1 if swap else 2
            if w == a_seat:
                wins_a += 1
            elif w == b_seat:
                losses_a += 1
            else:
                draws += 1
            ticks_list.append(sim.tick)

    return MatchOutcome(
        player_a=spec_a.name,
        player_b=spec_b.name,
        wins_a=wins_a,
        draws=draws,
        losses_a=losses_a,
        avg_ticks=float(np.mean(ticks_list)) if ticks_list else 0.0,
        times_a_ms=times_a,
        times_b_ms=times_b,
    )


def _worker_play(args: Tuple[BotSpec, BotSpec, Dict[str, Any]]) -> MatchOutcome:
    spec_a, spec_b, kw = args
    return play_sim_match(spec_a, spec_b, **kw)


class SimArena:
    """Runs parallel round-robin tournaments over ``GalconSim`` bots with Bradley-Terry Elo."""

    def __init__(
        self,
        *,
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
        rules_profile: Union[str, RulesProfile] = "g2_classic",
        game_mode: Optional[str] = None,
        map_generator: Optional[str] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        prof = get_rules_profile(rules_profile)
        use_g3_defaults = prof.rules_mode != 0
        if use_g3_defaults and width is None and height is None and density is None and auto_size is None:
            resolved_w, resolved_h = g3_calculate_bounds(num_planets)
        else:
            resolved_w, resolved_h = resolve_map_dimensions(
                num_planets=num_planets,
                symmetric=symmetric,
                width=width,
                height=height,
                density=density,
                auto_size=auto_size,
                aspect_ratio=aspect_ratio,
            )
        self.sim_kwargs: Dict[str, Any] = dict(
            num_planets=num_planets,
            width=resolved_w,
            height=resolved_h,
            home_ships=home_ships,
            home_prod=home_prod,
            neutral_ships_min=prof.neutral_ships_min if (use_g3_defaults and neutral_ships_min == NEUTRAL_SHIPS_MIN) else neutral_ships_min,
            neutral_ships_max=prof.neutral_ships_max if (use_g3_defaults and neutral_ships_max == NEUTRAL_SHIPS_MAX) else neutral_ships_max,
            neutral_prod_min=prof.neutral_prod_min if (use_g3_defaults and neutral_prod_min == NEUTRAL_PROD_MIN) else neutral_prod_min,
            neutral_prod_max=prof.neutral_prod_max if (use_g3_defaults and neutral_prod_max == NEUTRAL_PROD_MAX) else neutral_prod_max,
            symmetric=symmetric,
            fleet_speed=fleet_speed,
            tick_dt=tick_dt,
            max_ticks=max_ticks,
            allow_redirect=allow_redirect,
            physics_substeps=physics_substeps,
            rules_profile=prof.name,
            game_mode=game_mode,
            map_generator=map_generator,
        )
        self.max_workers = max_workers

    def run_pairs(
        self,
        pairs: Sequence[Tuple[BotSpec, BotSpec]],
        *,
        seeds: Sequence[int],
    ) -> List[MatchOutcome]:
        """Play duplicate-bridge paired matches for an arbitrary list of ``(spec_a, spec_b)`` pairs."""
        if not pairs:
            return []
        seed_list = [int(s) for s in seeds]
        if not seed_list:
            return []

        max_avail = self.max_workers if self.max_workers is not None else (os.cpu_count() or 1)
        max_avail = max(1, int(max_avail))

        # Shard seeds across workers when there are fewer pairs than CPU cores so all cores stay busy.
        if max_avail > 1 and len(pairs) < max_avail and len(seed_list) > 1:
            chunks_per_pair = min(len(seed_list), max(1, max_avail // len(pairs)))
        else:
            chunks_per_pair = 1

        jobs: List[Tuple[int, BotSpec, BotSpec, Dict[str, Any]]] = []
        for pair_idx, (a, b) in enumerate(pairs):
            if chunks_per_pair <= 1:
                jobs.append((pair_idx, a, b, dict(self.sim_kwargs, seeds=seed_list)))
            else:
                step = (len(seed_list) + chunks_per_pair - 1) // chunks_per_pair
                for start in range(0, len(seed_list), step):
                    sub_seeds = seed_list[start : start + step]
                    if sub_seeds:
                        jobs.append((pair_idx, a, b, dict(self.sim_kwargs, seeds=sub_seeds)))

        workers = min(len(jobs), max_avail)
        raw_results: List[Tuple[int, MatchOutcome]] = []
        if workers <= 1 or len(jobs) == 1:
            for pair_idx, a, b, kw in jobs:
                raw_results.append((pair_idx, _worker_play((a, b, kw))))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                fut_to_idx = {pool.submit(_worker_play, (a, b, kw)): pair_idx for pair_idx, a, b, kw in jobs}
                for fut in as_completed(fut_to_idx):
                    raw_results.append((fut_to_idx[fut], fut.result()))

        if chunks_per_pair <= 1:
            raw_results.sort(key=lambda kv: kv[0])
            return [o for _, o in raw_results]

        # Aggregate sharded chunks back into one MatchOutcome per pair in original pair order.
        grouped: Dict[int, List[MatchOutcome]] = {i: [] for i in range(len(pairs))}
        for pair_idx, out in raw_results:
            grouped[pair_idx].append(out)

        merged: List[MatchOutcome] = []
        for i in range(len(pairs)):
            parts = grouped[i]
            wa = sum(p.wins_a for p in parts)
            dr = sum(p.draws for p in parts)
            la = sum(p.losses_a for p in parts)
            tot_games = max(1, wa + dr + la)
            avg_ticks = sum(p.avg_ticks * (p.wins_a + p.draws + p.losses_a) for p in parts) / tot_games
            ta: List[float] = []
            tb: List[float] = []
            for p in parts:
                ta.extend(p.times_a_ms)
                tb.extend(p.times_b_ms)
            merged.append(
                MatchOutcome(
                    player_a=pairs[i][0].name,
                    player_b=pairs[i][1].name,
                    wins_a=wa,
                    draws=dr,
                    losses_a=la,
                    avg_ticks=float(avg_ticks),
                    times_a_ms=ta,
                    times_b_ms=tb,
                )
            )
        return merged

    def run_round_robin(
        self,
        bots: Sequence[BotSpec],
        *,
        seeds: Sequence[int],
        anchor_name: Optional[str] = None,
        anchor_elo: float = 0.0,
        prior_draws: float = 0.1,
    ) -> ArenaResult:
        if len(bots) < 2:
            raise ValueError("SimArena requires at least 2 bots.")
        t0 = time.perf_counter()
        pairs = list(itertools.combinations(bots, 2))
        outcomes = self.run_pairs(pairs, seeds=seeds)

        names = [b.name for b in bots]
        anchor = anchor_name if anchor_name in names else names[0]
        records = [
            MatchRecord(player_a=o.player_a, player_b=o.player_b, wins_a=o.wins_a, draws=o.draws, losses_a=o.losses_a)
            for o in outcomes
        ]
        estimates = fit_bradley_terry_elo(
            names, records, anchor_id=anchor, anchor_elo=anchor_elo, prior_draws=prior_draws
        )

        lats: Dict[str, List[float]] = {n: [] for n in names}
        for o in outcomes:
            lats[o.player_a].extend(o.times_a_ms)
            lats[o.player_b].extend(o.times_b_ms)
        latency_ms = {
            n: (round(float(np.mean(v)), 2), round(float(np.percentile(v, 95)), 2)) if v else (0.0, 0.0)
            for n, v in lats.items()
        }
        return ArenaResult(
            estimates=estimates,
            outcomes=outcomes,
            latency_ms=latency_ms,
            elapsed_sec=round(time.perf_counter() - t0, 2),
        )
