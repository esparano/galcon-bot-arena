"""Collection of Galcon bots (HiveMind, pure C++ MCTS, and native C++ benchmark bots)."""

from galcon_bots.base import GalconBot, PassBot, RandomSimBot
from galcon_bots.cpp import (
    CPP_BOT_KINDS,
    CPP_BOT_TYPES,
    GalconCppBot,
    GalconSimCppBot,
    HAS_CPP_BOTS,
)
from galcon_bots.hivemind import HiveMindBot
from galcon_bots.mcts import GalconMCTSSearch, GalconSimMCTSBot
from galcon_bots.registry import list_bots, make_bot, make_bot_spec

__all__ = [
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
    "list_bots",
    "make_bot",
    "make_bot_spec",
]
