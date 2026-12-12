"""Python entrypoint for aclaybrook_gen8_5_lean_v3_pure (static frozen 099e192, 409K)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_5_PURE_VERSION

BOT_ID = "aclaybrook_gen8_5_lean_v3_pure"
BOT_VERSION = GEN8_5_PURE_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.5", mode="pure", device=device, **kwargs)
