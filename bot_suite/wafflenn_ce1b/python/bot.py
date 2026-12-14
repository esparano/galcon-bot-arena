"""Python entrypoint for wafflenn_ce1b (ce1b (mod v0.0.54, expert iteration))."""

from __future__ import annotations

from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.bots.wafflenn import WaffleNNBot

BOT_ID = "wafflenn_ce1b"
BOT_VERSION = "ce1b (mod v0.0.54, expert iteration)"


def create_bot(**kwargs) -> WaffleNNBot:
    return make_bot("wafflenn_ce1b", **kwargs)
