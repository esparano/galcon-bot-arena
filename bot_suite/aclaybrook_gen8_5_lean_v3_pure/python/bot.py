"""Python entrypoint for aclaybrook_gen8_5_lean_v3_pure (aclaybrook_gen8.5_lean_v3_pure (099e192, 409K))."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot

BOT_ID = "aclaybrook_gen8_5_lean_v3_pure"
BOT_VERSION = "aclaybrook_gen8.5_lean_v3_pure (099e192, 409K)"


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(mode="pure", device=device, **kwargs)
