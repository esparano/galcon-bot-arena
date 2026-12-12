"""Python entrypoint for aclaybrook_gen8_6_search_v3 (static frozen a93bb71, 4L/128d 1.08M + Search v3)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_6_SEARCH_VERSION

BOT_ID = "aclaybrook_gen8_6_search_v3"
BOT_VERSION = GEN8_6_SEARCH_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.6", mode="search", device=device, **kwargs)
