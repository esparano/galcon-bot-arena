"""Python entrypoint for aclaybrook_gen8_6_soup4_search_v3 (static frozen 92bbc26, 4-ckpt soup + Search v3)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_6_SOUP4_SEARCH_VERSION

BOT_ID = "aclaybrook_gen8_6_soup4_search_v3"
BOT_VERSION = GEN8_6_SOUP4_SEARCH_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.6_soup4", mode="search", device=device, **kwargs)
