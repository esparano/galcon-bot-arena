"""Python entrypoint for wafflenn_av1_s5 (av1_s5 (mod v0.0.53-126, 5-copy model soup))."""

from __future__ import annotations

from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.bots.wafflenn import WaffleNNBot

BOT_ID = "wafflenn_av1_s5"
BOT_VERSION = "av1_s5 (mod v0.0.53-126, 5-copy model soup)"


def create_bot(**kwargs) -> WaffleNNBot:
    return make_bot("wafflenn_av1_s5", **kwargs)
