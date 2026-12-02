"""Collection of Galcon bots (HiveMind, pure C++ MCTS, and native C++ benchmark bots)."""

from galcon_bot_arena.bots.base import GalconBot, PassBot, RandomSimBot
from galcon_bot_arena.bots.cpp import (
    CPP_BOT_KINDS,
    CPP_BOT_TYPES,
    GalconCppBot,
    GalconSimCppBot,
    HAS_CPP_BOTS,
)
from galcon_bot_arena.bots.hivemind import HiveMindBot
from galcon_bot_arena.bots.mcts import GalconMCTSSearch, GalconSimMCTSBot
from galcon_bot_arena.bots.registry import BOT_VERSIONS, get_bot_version, list_bots, make_bot, make_bot_spec
from galcon_bot_arena.bots.wafflenn import WaffleNNBot, WaffleNNModel

__all__ = [
    "BOT_VERSIONS",
    "CPP_BOT_KINDS",
    "CPP_BOT_TYPES",
    "GalconBot",
    "GalconCppBot",
    "GalconMCTSSearch",
    "GalconSimCppBot",
    "GalconSimMCTSBot",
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
