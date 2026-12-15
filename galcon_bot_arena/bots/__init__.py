"""Collection of Galcon bots (HiveMind, pure C++ MCTS, and native C++ benchmark bots)."""

from galcon_bot_arena.bots.aclaybrook import (
    AClaybrookGen8Bot,
    GEN8_5_PURE_VERSION,
    GEN8_5_SEARCH_VERSION,
    GEN8_6_MCTS_VERSION,
    GEN8_6_PURE_VERSION,
    GEN8_6_SEARCH_VERSION,
    GEN8_6_SOUP4_MCTS_VERSION,
    GEN8_6_SOUP4_PURE_VERSION,
    GEN8_6_SOUP4_SEARCH_VERSION,
    GEN8_7D_SOUP3_BEAM_VERSION,
    GEN8_7D_SOUP3_MCTS_VERSION,
    GEN8_7D_SOUP3_PURE_VERSION,
    GEN8_7D_SOUP3_SEARCH_VERSION,
    GEN8_MAX_PLANETS,
    GEN8_MCTS_VERSION,
    GEN8_PURE_VERSION,
    GEN8_SEARCH_VERSION,
)
from galcon_bot_arena.bots.base import GalconBot, PassBot, RandomSimBot
from galcon_bot_arena.bots.cpp import (
    CPP_BOT_KINDS,
    CPP_BOT_TYPES,
    GalconCppBot,
    GalconSimCppBot,
    HAS_CPP_BOTS,
)
from galcon_bot_arena.bots.galconzero import (
    GZ_0_7_4_50MS_VERSION,
    GZ_0_7_4_MCTS50_VERSION,
    GZ_0_7_4_PURE_VERSION,
    GalconZeroBot,
)
from galcon_bot_arena.bots.hivemind import HiveMindBot
from galcon_bot_arena.bots.mcts import GalconMCTSSearch, GalconSimMCTSBot
from galcon_bot_arena.bots.registry import BOT_VERSIONS, get_bot_version, list_bots, make_bot, make_bot_spec
from galcon_bot_arena.bots.wafflenn import WaffleNNBot, WaffleNNModel

__all__ = [
    "AClaybrookGen8Bot",
    "BOT_VERSIONS",
    "CPP_BOT_KINDS",
    "CPP_BOT_TYPES",
    "GEN8_5_PURE_VERSION",
    "GEN8_5_SEARCH_VERSION",
    "GEN8_6_MCTS_VERSION",
    "GEN8_6_PURE_VERSION",
    "GEN8_6_SEARCH_VERSION",
    "GEN8_6_SOUP4_MCTS_VERSION",
    "GEN8_6_SOUP4_PURE_VERSION",
    "GEN8_6_SOUP4_SEARCH_VERSION",
    "GEN8_7D_SOUP3_BEAM_VERSION",
    "GEN8_7D_SOUP3_MCTS_VERSION",
    "GEN8_7D_SOUP3_PURE_VERSION",
    "GEN8_7D_SOUP3_SEARCH_VERSION",
    "GEN8_MAX_PLANETS",
    "GEN8_MCTS_VERSION",
    "GEN8_PURE_VERSION",
    "GEN8_SEARCH_VERSION",
    "GZ_0_7_4_50MS_VERSION",
    "GZ_0_7_4_MCTS50_VERSION",
    "GZ_0_7_4_PURE_VERSION",
    "GalconBot",
    "GalconCppBot",
    "GalconMCTSSearch",
    "GalconSimCppBot",
    "GalconSimMCTSBot",
    "GalconZeroBot",
    "HAS_CPP_BOTS",
    "HiveMindBot",
    "PassBot",
    "RandomSimBot",
    "WaffleNNBot",
    "WaffleNNModel",
    "get_bot_version",
    "list_bots",
    "make_bot",
    "make_bot_spec",
]
