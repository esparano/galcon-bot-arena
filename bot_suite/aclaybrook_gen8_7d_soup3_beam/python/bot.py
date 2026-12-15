"""Python entrypoint for aclaybrook_gen8_7d_soup3_beam (Hydra Beam Search, static frozen 7ceeeb0+f76fa7f)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_7D_SOUP3_BEAM_VERSION

BOT_ID = "aclaybrook_gen8_7d_soup3_beam"
BOT_VERSION = GEN8_7D_SOUP3_BEAM_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.7d_soup3", mode="beam", device=device, **kwargs)
