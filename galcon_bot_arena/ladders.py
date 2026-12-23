"""Canonical Elo ladder & external checkpoint registry for ``galcon_bot_arena``.

This module is the single source of truth for calibrated Galcon bot ratings and
frozen neural checkpoints across ``galcon-bot-arena``, ``LightZero``, and
``MiniZero``. Downstream training/evaluation engines MUST inherit rungs and Elo
calibrations read-only from these ladders and never override or drift them.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from galcon_bot_arena.sim import (
    DEFAULT_FLEET_SPEED,
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    DEFAULT_MAX_TICKS,
    DEFAULT_TICK_DT,
    NEUTRAL_PROD_MAX,
    NEUTRAL_PROD_MIN,
    NEUTRAL_SHIPS_MAX,
    NEUTRAL_SHIPS_MIN,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LADDERS_DIR = REPO_ROOT / "ladders"


def get_ladders_dir(ladders_dir: Optional[os.PathLike | str] = None) -> Path:
    """Resolve the canonical ``ladders/`` directory."""
    if ladders_dir is not None:
        return Path(ladders_dir).resolve()
    env_override = os.environ.get("GALCON_ARENA_LADDERS_DIR", "").strip()
    if env_override:
        return Path(env_override).resolve()
    return DEFAULT_LADDERS_DIR


def normalize_sim_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize a ``sim_config`` dict so comparisons and filenames are canonical."""
    raw_prof = str(cfg.get("rules_profile", "g2_classic")).strip().lower()
    prof_alias = {"g2": "g2_classic", "g3": "g3_standard"}
    rules_profile = prof_alias.get(raw_prof, raw_prof)
    game_mode = str(cfg.get("game_mode") or "classic").strip().lower()
    map_generator = str(cfg.get("map_generator") or "default").strip().lower()
    return {
        "rules_profile": rules_profile,
        "game_mode": game_mode,
        "map_generator": map_generator,
        "width": float(cfg.get("width", DEFAULT_MAP_WIDTH)),
        "height": float(cfg.get("height", DEFAULT_MAP_HEIGHT)),
        "num_planets": int(cfg.get("num_planets", 16)),
        "symmetric": bool(cfg.get("symmetric", True)),
        "home_ships": float(cfg.get("home_ships", 100.0)),
        "home_prod": float(cfg.get("home_prod", 100.0)),
        "neutral_ships_min": int(round(float(cfg.get("neutral_ships_min", NEUTRAL_SHIPS_MIN)))),
        "neutral_ships_max": int(round(float(cfg.get("neutral_ships_max", NEUTRAL_SHIPS_MAX)))),
        "neutral_prod_min": int(round(float(cfg.get("neutral_prod_min", NEUTRAL_PROD_MIN)))),
        "neutral_prod_max": int(round(float(cfg.get("neutral_prod_max", NEUTRAL_PROD_MAX)))),
        "fleet_speed": float(cfg.get("fleet_speed", DEFAULT_FLEET_SPEED)),
        "tick_dt": float(cfg.get("tick_dt", DEFAULT_TICK_DT)),
        "max_ticks": int(cfg.get("max_ticks", DEFAULT_MAX_TICKS)),
        "allow_redirect": bool(cfg.get("allow_redirect", True)),
    }


def sim_config_from_lightzero_env_cfg(env_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a LightZero ``GalconEnv`` config dict into a canonical arena ``sim_config``."""
    max_x = float(env_cfg.get("grid_max_x", 200.0))
    max_y = float(env_cfg.get("grid_max_y", 125.0))
    return normalize_sim_config(
        {
            "rules_profile": "g2_classic",
            "width": 2.0 * max_x,
            "height": 2.0 * max_y,
            "num_planets": int(env_cfg.get("num_planets", 8)),
            "symmetric": True,
            "home_ships": float(env_cfg.get("home_ships", 100.0)),
            "home_prod": float(env_cfg.get("home_prod", 100.0)),
            "neutral_ships_min": int(round(float(env_cfg.get("neutral_min_cost", 0.0)))),
            "neutral_ships_max": int(round(float(env_cfg.get("neutral_max_cost", 50.0)))),
            "neutral_prod_min": int(round(float(env_cfg.get("neutral_min_production", 15.0)))),
            "neutral_prod_max": int(round(float(env_cfg.get("neutral_max_production", 100.0)))),
            "fleet_speed": float(env_cfg.get("fleet_speed", DEFAULT_FLEET_SPEED)),
            "tick_dt": float(env_cfg.get("tick_seconds", DEFAULT_TICK_DT)),
            "max_ticks": int(env_cfg.get("max_episode_steps", 200)),
            "allow_redirect": bool(env_cfg.get("enable_fleet_redirection", False)),
        }
    )


def sim_config_from_minizero_cfg(cfg_path_or_kv: os.PathLike | str | Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a MiniZero ``.cfg`` file (or parsed key-value mapping) into a canonical arena ``sim_config``."""
    if isinstance(cfg_path_or_kv, Mapping):
        kv = {str(k).strip(): str(v).strip() for k, v in cfg_path_or_kv.items()}
    else:
        kv = {}
        for raw in Path(cfg_path_or_kv).read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    def _f(key: str, default: float) -> float:
        return float(kv[key]) if key in kv else float(default)

    def _i(key: str, default: int) -> int:
        return int(round(float(kv[key]))) if key in kv else int(default)

    def _b(key: str, default: bool) -> bool:
        if key not in kv:
            return default
        return kv[key].lower() in ("1", "true", "yes", "on")

    def _s(key: str, default: str) -> str:
        return str(kv[key]).strip() if key in kv and str(kv[key]).strip() else default

    max_x = _f("env_galcon_grid_max_x", 100.0)
    max_y = _f("env_galcon_grid_max_y", 100.0)
    return normalize_sim_config(
        {
            "rules_profile": _s("env_galcon_rules_profile", "g2_classic"),
            "game_mode": _s("env_galcon_game_mode", "classic"),
            "map_generator": _s("env_galcon_map_generator", "default"),
            "width": 2.0 * max_x,
            "height": 2.0 * max_y,
            "num_planets": _i("env_galcon_num_planets", 6),
            "symmetric": True,
            "home_ships": 100.0,
            "home_prod": 100.0,
            "neutral_ships_min": _i("env_galcon_neutral_min_cost", 0),
            "neutral_ships_max": _i("env_galcon_neutral_max_cost", 10),
            "neutral_prod_min": _i("env_galcon_neutral_min_production", 15),
            "neutral_prod_max": _i("env_galcon_neutral_max_production", 100),
            "fleet_speed": _f("env_galcon_fleet_speed", DEFAULT_FLEET_SPEED),
            "tick_dt": _f("env_galcon_tick_seconds", DEFAULT_TICK_DT),
            "max_ticks": _i("env_galcon_max_episode_steps", 100),
            "allow_redirect": _b("env_galcon_enable_fleet_redirection", False),
        }
    )


def ladder_filename_for_config(cfg: Mapping[str, Any]) -> str:
    """Build the canonical self-describing ladder JSON filename from ``sim_config``."""
    n = normalize_sim_config(cfg)
    prof_map = {"g2_classic": "g2", "g3_standard": "g3"}
    prof = prof_map.get(n["rules_profile"], n["rules_profile"])
    sym_tag = "sym" if n["symmetric"] else "asym"
    redir_tag = "redir" if n["allow_redirect"] else "noredir"
    parts = [
        prof,
    ]
    if n["game_mode"] != "classic":
        parts.append(n["game_mode"])
    if n["map_generator"] not in ("", "default", "g2_classic"):
        parts.append(n["map_generator"])
    parts.extend(
        [
            f"{n['width']:g}x{n['height']:g}",
            f"{n['num_planets']}p",
            sym_tag,
            f"ns{n['neutral_ships_min']}-{n['neutral_ships_max']}",
            f"np{n['neutral_prod_min']}-{n['neutral_prod_max']}",
        ]
    )
    if n["home_ships"] != 100.0 or n["home_prod"] != 100.0:
        parts.append(f"h{n['home_ships']:g}-{n['home_prod']:g}")
    if n["fleet_speed"] != float(DEFAULT_FLEET_SPEED):
        parts.append(f"v{n['fleet_speed']:g}")
    if n["tick_dt"] != float(DEFAULT_TICK_DT):
        parts.append(f"dt{n['tick_dt']:g}")
    parts.append(f"t{n['max_ticks']}")
    parts.append(redir_tag)
    return "_".join(parts) + ".json"


def calibrate_cli_hint(cfg: Mapping[str, Any]) -> str:
    """Return the exact ``galcon_bot_arena`` CLI command to calibrate a ladder for ``cfg``."""
    n = normalize_sim_config(cfg)
    cmd = [
        "python -m galcon_bot_arena ladder calibrate",
        f"--width {n['width']:g}",
        f"--height {n['height']:g}",
        f"--planets {n['num_planets']}",
        f"--neutral-ships-min {n['neutral_ships_min']}",
        f"--neutral-ships-max {n['neutral_ships_max']}",
        f"--neutral-prod-min {n['neutral_prod_min']}",
        f"--neutral-prod-max {n['neutral_prod_max']}",
        f"--max-ticks {n['max_ticks']}",
    ]
    if not n["symmetric"]:
        cmd.append("--asymmetric")
    if not n["allow_redirect"]:
        cmd.append("--no-redirect")
    return " ".join(cmd)


@dataclass(frozen=True)
class CanonicalRung:
    """Immutable calibrated rung inherited from a ``galcon-bot-arena`` ladder."""

    player_id: str
    kind: str  # "bot", "minizero", or "lightzero"
    elo: float
    elo_std: float
    bot_type: Optional[str] = None
    model_path: Optional[str] = None
    config_path: Optional[str] = None
    simulations: int = 50
    version: str = ""
    notes: str = ""
    active: bool = True
    is_anchor: bool = False
    games: int = 0

    def resolved_model_path(self, base_dir: Path) -> Optional[Path]:
        if not self.model_path:
            return None
        p = Path(self.model_path)
        return p if p.is_absolute() else (base_dir / p).resolve()

    def resolved_config_path(self, base_dir: Path) -> Optional[Path]:
        if not self.config_path:
            return None
        p = Path(self.config_path)
        return p if p.is_absolute() else (base_dir / p).resolve()

    def to_checkpoint_dict(self) -> Dict[str, Any]:
        return {
            "player_id": self.player_id,
            "kind": self.kind,
            "elo": round(float(self.elo), 2),
            "elo_std": round(float(self.elo_std), 2),
            "bot_type": self.bot_type,
            "model_path": self.model_path,
            "config_path": self.config_path,
            "simulations": int(self.simulations),
            "version": self.version,
            "notes": self.notes,
            "active": bool(self.active),
            "is_anchor": bool(self.is_anchor),
            "games": int(self.games),
        }

    @classmethod
    def from_checkpoint_dict(cls, data: Mapping[str, Any]) -> "CanonicalRung":
        return cls(
            player_id=str(data["player_id"]),
            kind=str(data.get("kind", "minizero")),
            elo=float(data["elo"]),
            elo_std=float(data.get("elo_std", 0.0)),
            bot_type=str(data["bot_type"]) if data.get("bot_type") else None,
            model_path=str(data["model_path"]) if data.get("model_path") else None,
            config_path=str(data["config_path"]) if data.get("config_path") else None,
            simulations=int(data.get("simulations", 50)),
            version=str(data.get("version", "") or ""),
            notes=str(data.get("notes", "") or ""),
            active=bool(data.get("active", True)),
            is_anchor=bool(data.get("is_anchor", False)),
            games=int(data.get("games", 0)),
        )


@dataclass(frozen=True)
class CanonicalLadder:
    """Read-only view of a canonical ``galcon-bot-arena`` ladder + migrated checkpoints."""

    path: Path
    ladders_dir: Path
    sim_config: Dict[str, Any]
    anchor_id: str
    anchor_elo: float
    rungs: Tuple[CanonicalRung, ...]

    @property
    def bot_rungs(self) -> List[CanonicalRung]:
        return [r for r in self.rungs if r.kind == "bot" and r.active]

    @property
    def checkpoint_rungs(self) -> List[CanonicalRung]:
        return [r for r in self.rungs if r.kind != "bot" and r.active]

    def rungs_for_kinds(self, kinds: Sequence[str], *, active_only: bool = True) -> List[CanonicalRung]:
        allowed = set(kinds)
        return [
            r
            for r in self.rungs
            if r.kind in allowed and (not active_only or r.active)
        ]

    def playable_bot_names(
        self,
        *,
        include_pass: bool = False,
        include_mcts: bool = True,
        curate: bool = True,
    ) -> List[str]:
        """Return calibrated playable bot names from this ladder, with anchor ('random') first.

        When ``curate=True`` (default), delegates to :meth:`curate_benchmark_rungs` so
        downstream consumers (MiniZero, LightZero) automatically inherit the deduplicated,
        personality-preserving bot roster across every canonical ladder. Pass
        ``curate=False`` to retrieve every calibrated bot on the ladder.
        """
        source_rungs = (
            self.curate_benchmark_rungs(kinds=("bot",))
            if curate
            else self.bot_rungs
        )
        ordered: List[str] = []
        seen = set()
        for r in source_rungs:
            bt = (r.bot_type or r.player_id.removeprefix("bot:")).strip().lower()
            if not bt or bt in seen:
                continue
            if not include_pass and bt == "pass":
                continue
            if not include_mcts and (bt == "mcts" or bt.startswith("mcts:")):
                continue
            ordered.append(bt)
            seen.add(bt)
        anchor_bot = self.anchor_id.removeprefix("bot:").strip().lower()
        if anchor_bot in seen:
            ordered = [anchor_bot, *[b for b in ordered if b != anchor_bot]]
        elif "random" in seen:
            ordered = ["random", *[b for b in ordered if b != "random"]]
        return ordered

    def fixed_elos(
        self,
        *,
        kinds: Optional[Sequence[str]] = None,
        active_only: bool = True,
    ) -> Dict[str, float]:
        """Return immutable ``player_id -> elo`` ratings strictly from this ladder."""
        allowed = set(kinds) if kinds is not None else None
        out: Dict[str, float] = {}
        for r in self.rungs:
            if active_only and not r.active:
                continue
            if allowed is not None and r.kind not in allowed:
                continue
            if math.isfinite(r.elo):
                out[r.player_id] = float(r.elo)
        return out

    def curate_benchmark_rungs(
        self,
        *,
        bot_min_gap: float = 350.0,
        ckpt_min_gap: float = 115.0,
        top_bots: int = 2,
        top_checkpoints: int = 2,
        prefer_bots: Sequence[str] = (
            "sparky",
            "waffleopt",
            "wafflenn",
            "wafflenn_im5",
            "wafflenn_im7",
            "wafflenn_av1_s5",
            "wafflenn_ce1b",
            "wafflenn_cmb4",
            "gz_0.7.4_mcts50",
            "gz_0.8.0_waffle_mcts50",
            "gz_1.0.0_mcts50",
            "hivemind",
        ),
        exclude_bots: Sequence[str] = (
            "pass",
            "wafflenn_main",
            "wafflenn_im5",
            "wafflenn_im7",
            "wafflenn_ce1b",
            "wafflenn_cf1_a",
            "wafflenn_cf2_b",
            "wafflenn_nore1b",
            "wafflenn_tun2",
            "wafflenn_ns1",
            "waffle",
            "sparkyn",
            "gen8_pure",
            "gen8_search",
            "gen8_5_pure",
            "gen8_5_search",
            "gen8_6_pure",
            "gen8_6_search",
            "gen8_6_mcts",
            "gen8_6_soup4_pure",
            "gen8_6_soup4_search",
            "gen8_6_soup4_mcts",
            "gen8_7d_soup3_pure",
            "gen8_7d_soup3_search",
            "gen8_7d_soup3_mcts",
            "gen8_7d_soup3_beam",
            "gz_0.7.3c_pure",
            "gz_0.7.3c_50ms",
            "gz_0.7.3c_mcts50",
            "gz_0.7.4_pure",
            "gz_0.7.4_50ms",
            "gz_0.7.4h_pure",
            "gz_0.7.4h_50ms",
            "gz_0.7.4h_mcts50",
            "gz_0.8.0_waffle_pure",
            "gz_0.8.0_waffle_50ms",
            "gz_0.8.0_waffle_mcts50",
            "gz_1.0.0_pure",
            "gz_1.0.0_50ms",
        ),
        kinds: Optional[Sequence[str]] = None,
    ) -> List[CanonicalRung]:
        """Return a deduplicated, well-spaced subset of rungs for fast Elo evaluation & tournaments.

        Applies automatically across any ruleset ladder (6p, 16p, 26p, redirect ON/OFF) without
        altering or discarding any calibrated ratings in the canonical JSON:
          - Always keeps the anchor bot (``bot:random``), distinct personality anchors
            (``sparky``, ``waffleopt``, ``wafflenn``, ``hivemind`` — deduplicating near-clone
            variants ``wafflenn_main``, ``waffle``, ``sparkyn`` when their preferred sibling is present),
            and the ``top_bots`` strongest eligible bots, filling wide gaps (>= ``bot_min_gap``)
            with at most one intermediate bot per band.
          - Always keeps the ``top_checkpoints`` strongest neural checkpoints, plus at most
            one checkpoint per ``ckpt_min_gap`` Elo band below them.
        """
        allowed_kinds = set(kinds) if kinds is not None else None
        excluded = {b.strip().lower() for b in exclude_bots}
        preferred = {b.strip().lower() for b in prefer_bots}

        selected: Dict[str, CanonicalRung] = {}

        # --- 1. Curate bot rungs ---
        raw_bots = [r for r in self.bot_rungs if allowed_kinds is None or r.kind in allowed_kinds]
        ckpt_player_ids = {r.player_id for r in self.checkpoint_rungs}
        if raw_bots:
            # Only drop duplicate family variants if their preferred sibling exists on this ladder
            avail_types = {(r.bot_type or r.player_id.removeprefix("bot:")).lower() for r in raw_bots}
            effective_excluded = set(excluded)
            for dup, pref in (
                ("wafflenn_main", "wafflenn"),
                ("wafflenn_im5", "wafflenn_im7"),
                ("wafflenn_im7", "wafflenn_ce1b"),
                ("wafflenn_ce1b", "wafflenn_cmb4"),
                ("waffle", "waffleopt"),
                ("sparkyn", "sparky"),
                ("gen8_search", "gen8_pure"),
                ("gen8_5_search", "gen8_5_pure"),
                ("gen8_6_search", "gen8_6_pure"),
                ("gen8_6_mcts", "gen8_6_pure"),
                ("gen8_6_soup4_pure", "gen8_6_pure"),
                ("gen8_6_soup4_search", "gen8_6_pure"),
                ("gen8_6_soup4_mcts", "gen8_6_pure"),
                ("gen8_7d_soup3_search", "gen8_7d_soup3_pure"),
                ("gen8_7d_soup3_mcts", "gen8_7d_soup3_pure"),
                ("gen8_7d_soup3_beam", "gen8_7d_soup3_pure"),
                ("gz_0.7.3c_pure", "gz_0.7.3c_mcts50"),
                ("gz_0.7.3c_50ms", "gz_0.7.3c_mcts50"),
                ("gz_0.7.3c_mcts50", "gz_0.7.4_mcts50"),
                ("gz_0.7.4_pure", "gz_0.7.4_mcts50"),
                ("gz_0.7.4_50ms", "gz_0.7.4_mcts50"),
                ("gz_0.7.4h_pure", "gz_0.7.4h_mcts50"),
                ("gz_0.7.4h_50ms", "gz_0.7.4h_mcts50"),
                ("gz_0.7.4h_mcts50", "gz_0.7.4_mcts50"),
                ("gz_0.8.0_waffle_pure", "gz_0.8.0_waffle_mcts50"),
                ("gz_0.8.0_waffle_50ms", "gz_0.8.0_waffle_mcts50"),
                ("gz_0.8.0_waffle_mcts50", "gz_1.0.0_mcts50"),
                ("gz_1.0.0_pure", "gz_1.0.0_mcts50"),
                ("gz_1.0.0_50ms", "gz_1.0.0_mcts50"),
            ):
                if pref not in avail_types:
                    effective_excluded.discard(dup)

            # Avoid duplicating a bot:<id> entry in curated rosters when the exact same model is
            # already anchored as a native external checkpoint rung (e.g. MiniZero C++ console).
            cand_bots = [
                r
                for r in raw_bots
                if (
                    (r.bot_type or r.player_id.removeprefix("bot:")).lower() not in effective_excluded
                    and r.player_id.removeprefix("bot:") not in ckpt_player_ids
                )
                or r.player_id == self.anchor_id
            ]
            cand_bots.sort(key=lambda r: (r.elo, r.player_id))

            kept_bots: Dict[str, CanonicalRung] = {}
            for r in cand_bots:
                bt = (r.bot_type or r.player_id.removeprefix("bot:")).lower()
                if r.player_id == self.anchor_id or r.is_anchor or bt in preferred:
                    kept_bots[r.player_id] = r
            # Always keep top_bots strongest eligible bots
            for r in cand_bots[-max(0, int(top_bots)):]:
                kept_bots[r.player_id] = r

            # Fill any wide Elo gap (>= effective_bot_gap) between consecutive kept bots with the best midpoint bot.
            # On very wide ladders (e.g. 48p spanning 2800+ Elo), scale the gap floor proportionally so the
            # curated benchmark roster stays lean (<= 10 bots) instead of over-filling low-tier bands.
            if bot_min_gap > 0 and len(kept_bots) >= 2:
                elo_span = max(0.0, cand_bots[-1].elo - cand_bots[0].elo)
                effective_bot_gap = max(float(bot_min_gap), elo_span / 5.5)
                changed = True
                while changed:
                    changed = False
                    ordered = sorted(kept_bots.values(), key=lambda r: (r.elo, r.player_id))
                    for lo, hi in zip(ordered, ordered[1:]):
                        if (hi.elo - lo.elo) < effective_bot_gap:
                            continue
                        mid = 0.5 * (lo.elo + hi.elo)
                        margin = 0.35 * effective_bot_gap
                        between = [
                            r
                            for r in cand_bots
                            if r.player_id not in kept_bots
                            and (lo.elo + margin) <= r.elo <= (hi.elo - margin)
                        ]
                        if between:
                            best_mid = min(between, key=lambda r: (abs(r.elo - mid), r.player_id))
                            kept_bots[best_mid.player_id] = best_mid
                            changed = True
                            break

            selected.update(kept_bots)

        # --- 2. Curate neural checkpoint rungs ---
        raw_ckpts = [r for r in self.checkpoint_rungs if allowed_kinds is None or r.kind in allowed_kinds]
        if raw_ckpts:
            raw_ckpts.sort(key=lambda r: (r.elo, r.player_id))
            kept_ckpts: List[CanonicalRung] = list(raw_ckpts[-max(0, int(top_checkpoints)):])
            kept_ids = {r.player_id for r in kept_ckpts}
            top_bot_elo = max((r.elo for r in selected.values() if r.kind == "bot"), default=float("-inf"))
            # Greedily keep 1 checkpoint per ckpt_min_gap band walking upward from top_bot_elo
            floor_elo = top_bot_elo
            ceiling_elo = min((r.elo for r in kept_ckpts), default=float("inf"))
            for r in raw_ckpts:
                if r.player_id in kept_ids:
                    continue
                if r.elo < floor_elo + (0.5 * ckpt_min_gap if math.isfinite(floor_elo) else 0.0):
                    continue
                if (ceiling_elo - r.elo) < 0.75 * ckpt_min_gap:
                    continue
                kept_ckpts.append(r)
                kept_ids.add(r.player_id)
                floor_elo = r.elo + 0.5 * ckpt_min_gap
            for r in kept_ckpts:
                selected[r.player_id] = r

        return sorted(selected.values(), key=lambda r: (r.elo, r.player_id))

    def format_unified_leaderboard(self, *, active_only: bool = True) -> str:
        """Render bots and migrated neural checkpoints together sorted by Elo descending."""
        rows = [r for r in self.rungs if not active_only or r.active]
        rows.sort(key=lambda r: (-r.elo, r.player_id))
        lines = [
            f"{'Rank':>4}  {'Player':<28}  {'Kind':<10}  {'Elo':>8}  {'±Std':>6}  {'Version / Notes'}",
            "-" * 96,
        ]
        for idx, r in enumerate(rows, start=1):
            std_s = f"{r.elo_std:6.1f}" if math.isfinite(r.elo_std) else "   inf"
            detail = r.version or r.notes
            lines.append(
                f"{idx:>4}  {r.player_id:<28}  {r.kind:<10}  {r.elo:>8.1f}  {std_s}  {detail}"
            )
        return "\n".join(lines)


def find_ladder_for_config(
    sim_config: Mapping[str, Any],
    *,
    ladders_dir: Optional[os.PathLike | str] = None,
) -> Optional[Path]:
    """Locate the exact ruleset-matched canonical ladder JSON in ``ladders/``, or None."""
    root = get_ladders_dir(ladders_dir)
    if not root.is_dir():
        return None
    target = normalize_sim_config(sim_config)
    expected_path = root / ladder_filename_for_config(target)
    if expected_path.is_file():
        return expected_path.resolve()

    for fpath in sorted(root.glob("*.json")):
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_cfg = data.get("sim_config") if isinstance(data, dict) else None
        if isinstance(raw_cfg, dict) and normalize_sim_config(raw_cfg) == target:
            return fpath.resolve()
    return None


def load_canonical_ladder(
    path_or_config: os.PathLike | str | Mapping[str, Any],
    *,
    ladders_dir: Optional[os.PathLike | str] = None,
) -> CanonicalLadder:
    """Load a canonical ``galcon-bot-arena`` ladder by file path or ``sim_config`` dict.

    Raises ``FileNotFoundError`` with an actionable calibration command when no
    ruleset-matched ladder exists in ``galcon-bot-arena/ladders/``.
    """
    if isinstance(path_or_config, Mapping):
        root = get_ladders_dir(ladders_dir)
        matched = find_ladder_for_config(path_or_config, ladders_dir=root)
        if matched is None:
            expected = root / ladder_filename_for_config(path_or_config)
            raise FileNotFoundError(
                f"No canonical galcon-bot-arena ladder found for ruleset at {expected}. "
                f"Calibrate one first with:\n  {calibrate_cli_hint(path_or_config)}"
            )
        ladder_path = matched
    else:
        ladder_path = Path(path_or_config).resolve()
        if not ladder_path.is_file():
            raise FileNotFoundError(f"Canonical galcon-bot-arena ladder not found: {ladder_path}")
        root = ladder_path.parent

    data = json.loads(ladder_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ladder JSON in {ladder_path}")

    raw_sim_cfg = data.get("sim_config", {})
    sim_cfg = normalize_sim_config(raw_sim_cfg) if isinstance(raw_sim_cfg, dict) and raw_sim_cfg else {}
    lad = data.get("ladder", data)
    anchor_id = str(lad.get("anchor_id", "bot:random"))
    anchor_elo = float(lad.get("anchor_elo", 0.0))
    players = lad.get("players", {}) if isinstance(lad.get("players"), dict) else {}
    estimates = lad.get("estimates", {}) if isinstance(lad.get("estimates"), dict) else {}

    rungs_by_id: Dict[str, CanonicalRung] = {}

    # 1. Playable arena bots from the calibrated ladder (includes active bot:* entries)
    for pid, pinfo in players.items():
        if not isinstance(pinfo, dict):
            continue
        if not bool(pinfo.get("active", True)):
            continue
        if not str(pid).startswith("bot:"):
            continue
        bot_type = str(pinfo.get("bot_type") or str(pid).removeprefix("bot:")).strip().lower()
        est = estimates.get(pid)
        if not isinstance(est, dict) or est.get("elo") is None:
            continue
        elo_val = float(est["elo"])
        if not math.isfinite(elo_val):
            continue
        raw_std = est.get("elo_std")
        std_val = float(raw_std) if raw_std is not None and math.isfinite(float(raw_std)) else float("inf")
        rungs_by_id[str(pid)] = CanonicalRung(
            player_id=str(pid),
            kind="bot",
            elo=elo_val,
            elo_std=std_val,
            bot_type=bot_type,
            version=str(pinfo.get("version") or ""),
            notes=f"galcon-bot-arena {bot_type}",
            active=True,
            is_anchor=bool(pinfo.get("is_anchor", str(pid) == anchor_id)),
            games=int(est.get("games", 0)),
        )

    # 2. Frozen external neural checkpoints (MiniZero / LightZero) anchored to this ladder
    raw_ckpts = data.get("checkpoints", [])
    if isinstance(raw_ckpts, list):
        for item in raw_ckpts:
            if not isinstance(item, dict):
                continue
            rung = CanonicalRung.from_checkpoint_dict(item)
            if rung.player_id in rungs_by_id:
                # Arena bot ratings are never overridden by checkpoint entries.
                continue
            rungs_by_id[rung.player_id] = rung

    sorted_rungs = tuple(sorted(rungs_by_id.values(), key=lambda r: (r.elo, r.player_id)))
    return CanonicalLadder(
        path=ladder_path,
        ladders_dir=root,
        sim_config=sim_cfg,
        anchor_id=anchor_id,
        anchor_elo=anchor_elo,
        rungs=sorted_rungs,
    )


def register_external_checkpoint(
    ladder_path: os.PathLike | str,
    *,
    player_id: str,
    kind: str,
    elo: float,
    elo_std: float,
    model_path: os.PathLike | str,
    config_path: Optional[os.PathLike | str] = None,
    simulations: int = 50,
    version: str = "",
    notes: str = "",
    copy_artifacts: bool = True,
    overwrite: bool = False,
) -> CanonicalRung:
    """Register a frozen external neural checkpoint into a canonical ``galcon-bot-arena`` ladder.

    Never modifies or refits the native arena bot Elo ratings stored in ``ladder``.
    """
    lpath = Path(ladder_path).resolve()
    if not lpath.is_file():
        raise FileNotFoundError(f"Canonical ladder JSON not found: {lpath}")
    if kind not in ("minizero", "lightzero"):
        raise ValueError(f"External checkpoint kind must be 'minizero' or 'lightzero', got {kind!r}")
    if str(player_id).startswith("bot:"):
        raise ValueError(f"External checkpoint ID cannot start with 'bot:': {player_id!r}")

    data = json.loads(lpath.read_text(encoding="utf-8"))
    checkpoints = list(data.get("checkpoints", [])) if isinstance(data.get("checkpoints"), list) else []
    existing_idx = next((i for i, c in enumerate(checkpoints) if c.get("player_id") == player_id), None)
    if existing_idx is not None and not overwrite:
        raise ValueError(f"Checkpoint {player_id!r} already exists in {lpath} (pass overwrite=True to replace)")

    src_model = Path(model_path).resolve()
    if not src_model.is_file():
        raise FileNotFoundError(f"Checkpoint model artifact not found: {src_model}")
    src_cfg = Path(config_path).resolve() if config_path is not None else None
    if src_cfg is not None and not src_cfg.is_file():
        raise FileNotFoundError(f"Checkpoint config artifact not found: {src_cfg}")

    if copy_artifacts:
        ckpt_dir = lpath.parent / "checkpoints" / lpath.stem
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        safe = player_id.replace(":", "_").replace("/", "_")
        model_suffix = src_model.suffix or ".pt"
        dst_model = ckpt_dir / f"{safe}{model_suffix}"
        shutil.copy2(src_model, dst_model)
        rel_model = dst_model.relative_to(lpath.parent).as_posix()

        rel_cfg: Optional[str] = None
        if src_cfg is not None:
            cfg_suffix = src_cfg.suffix or ".cfg"
            dst_cfg = ckpt_dir / f"{safe}{cfg_suffix}"
            shutil.copy2(src_cfg, dst_cfg)
            rel_cfg = dst_cfg.relative_to(lpath.parent).as_posix()
    else:
        rel_model = src_model.as_posix()
        rel_cfg = src_cfg.as_posix() if src_cfg is not None else None

    rung = CanonicalRung(
        player_id=str(player_id),
        kind=str(kind),
        elo=round(float(elo), 2),
        elo_std=round(float(elo_std), 2),
        model_path=rel_model,
        config_path=rel_cfg,
        simulations=int(simulations),
        version=str(version or f"{kind}:{simulations}sims"),
        notes=str(notes),
        active=True,
        is_anchor=False,
    )
    if existing_idx is not None:
        checkpoints[existing_idx] = rung.to_checkpoint_dict()
    else:
        checkpoints.append(rung.to_checkpoint_dict())
    checkpoints.sort(key=lambda c: (float(c["elo"]), str(c["player_id"])))
    data["checkpoints"] = checkpoints
    lpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return rung
