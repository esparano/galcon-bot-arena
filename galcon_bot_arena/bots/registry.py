"""Unified bot factory and ``SimArena`` ``BotSpec`` builder for ``galcon_bots``."""

from __future__ import annotations

from typing import Any, List

from galcon_bot_arena.arena import BotSpec

from galcon_bot_arena.bots.base import PassBot, RandomSimBot
from galcon_bot_arena.bots.cpp import CPP_BOT_KINDS, CPP_BOT_TYPES, GalconSimCppBot
from galcon_bot_arena.bots.hivemind import HiveMindBot
from galcon_bot_arena.bots.mcts import GalconSimMCTSBot


def list_bots() -> List[str]:
    """Return all registered bot names (excluding parameterized ``mcts:<sims>`` forms)."""
    return ["pass", "random", "mcts", "hivemind", *CPP_BOT_TYPES]


def make_bot(name: str, **kwargs: Any) -> Any:
    """Instantiate a ``GalconSim`` bot by name (e.g. ``'waffle'``, ``'mcts:16'``, ``'hivemind'``)."""
    key = str(name).strip().lower()
    if key == "pass":
        return PassBot(**kwargs)
    if key == "random":
        return RandomSimBot(**kwargs)
    if key == "hivemind":
        return HiveMindBot(**kwargs)
    if key == "mcts":
        return GalconSimMCTSBot(**kwargs)
    if key.startswith("mcts:") or (key.startswith("mcts") and key[4:].isdigit()):
        sims_str = key.split(":", 1)[1] if ":" in key else key[4:]
        if not sims_str.isdigit() or int(sims_str) < 1:
            raise ValueError(f"Invalid MCTS bot spec: {name!r}")
        return GalconSimMCTSBot(num_simulations=int(sims_str), **kwargs)
    if key in CPP_BOT_KINDS:
        return GalconSimCppBot(bot_type=key, **kwargs)
    raise ValueError(f"Unknown Galcon bot: {name!r} (available: {list_bots()})")


def make_bot_spec(name: str, **kwargs: Any) -> BotSpec:
    """Build a picklable ``galcon_bot_arena.arena.BotSpec`` for multiprocessing tournaments."""
    return BotSpec(name=name, factory=make_bot, kwargs={"name": name, **kwargs})
