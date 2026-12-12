"""Python entrypoint for aclaybrook_gen8_6_mcts_v4 (static frozen b08bff6/a93bb71, 4L/128d 1.08M + Search v4 MCTS)."""

from __future__ import annotations

from galcon_bot_arena.bots.aclaybrook import AClaybrookGen8Bot, GEN8_6_MCTS_VERSION

BOT_ID = "aclaybrook_gen8_6_mcts_v4"
BOT_VERSION = GEN8_6_MCTS_VERSION


def create_bot(*, device: str = "cpu", **kwargs) -> AClaybrookGen8Bot:
    return AClaybrookGen8Bot(generation="8.6", mode="mcts", device=device, **kwargs)
