"""Python entrypoint for aclaybrook_gen8_7d_soup3_search_v3 (Hydra Search, static frozen 7ceeeb0, b5+b6+b7)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_7D_SOUP3_SEARCH_VERSION

BOT_ID = "aclaybrook_gen8_7d_soup3_search_v3"
BOT_VERSION = GEN8_7D_SOUP3_SEARCH_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.7d_soup3", mode="search", device=device, **kwargs)
