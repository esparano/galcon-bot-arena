"""Python entrypoint for aclaybrook_gen8_7d_soup3_pure (Hydra, static frozen 7ceeeb0, 3-ckpt soup b5+b6+b7)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_7D_SOUP3_PURE_VERSION

BOT_ID = "aclaybrook_gen8_7d_soup3_pure"
BOT_VERSION = GEN8_7D_SOUP3_PURE_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.7d_soup3", mode="pure", device=device, **kwargs)
