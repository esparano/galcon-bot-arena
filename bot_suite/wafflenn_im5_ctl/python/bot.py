"""Python entrypoint for wafflenn_im5_ctl (im5_ctl (mod v0.0.53))."""

from __future__ import annotations

from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.bots.wafflenn import WaffleNNBot

BOT_ID = "wafflenn_im5_ctl"
BOT_VERSION = "im5_ctl (mod v0.0.53)"


def create_bot(**kwargs) -> WaffleNNBot:
    return make_bot("wafflenn_im5_ctl", **kwargs)
