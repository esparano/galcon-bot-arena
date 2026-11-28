"""Native C++17 Galcon benchmark bots (Waffle, WaffleOpt, Sparky, Greedy, etc.)."""

from .cpp_bots import (
    CPP_BOT_KINDS,
    CPP_BOT_TYPES,
    GalconCppBot,
    GalconSimCppBot,
    HAS_CPP_BOTS,
)

__all__ = [
    "CPP_BOT_KINDS",
    "CPP_BOT_TYPES",
    "GalconCppBot",
    "GalconSimCppBot",
    "HAS_CPP_BOTS",
]
