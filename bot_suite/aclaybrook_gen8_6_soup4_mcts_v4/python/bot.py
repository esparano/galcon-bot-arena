"""Python entrypoint for aclaybrook_gen8_6_soup4_mcts_v4 (static frozen b08bff6/92bbc26, 4-ckpt soup + Search v4 MCTS)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_6_SOUP4_MCTS_VERSION

BOT_ID = "aclaybrook_gen8_6_soup4_mcts_v4"
BOT_VERSION = GEN8_6_SOUP4_MCTS_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.6_soup4", mode="mcts", device=device, **kwargs)
