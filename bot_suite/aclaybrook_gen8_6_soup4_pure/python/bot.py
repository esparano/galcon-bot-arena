"""Python entrypoint for aclaybrook_gen8_6_soup4_pure (static frozen 92bbc26, 4-ckpt soup b47+50+52+54)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_6_SOUP4_PURE_VERSION

BOT_ID = "aclaybrook_gen8_6_soup4_pure"
BOT_VERSION = GEN8_6_SOUP4_PURE_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.6_soup4", mode="pure", device=device, **kwargs)
