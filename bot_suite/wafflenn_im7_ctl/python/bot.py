"""Python entrypoint for wafflenn_im7_ctl (im7_ctl (mod v0.0.53-126))."""

from __future__ import annotations

from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.bots.wafflenn import WaffleNNBot

BOT_ID = "wafflenn_im7_ctl"
BOT_VERSION = "im7_ctl (mod v0.0.53-126)"


def create_bot(**kwargs) -> WaffleNNBot:
    return make_bot("wafflenn_im7_ctl", **kwargs)
