"""Waffle's Galcon neural network bot (``reach6`` + opening net ``opl1``)."""

from .bot import WaffleNNBot
from .model import (
    DEFAULT_WEIGHTS_PATH,
    WAFFLENN_MAIN_ONLY_VERSION,
    WAFFLENN_MAIN_VERSION,
    WAFFLENN_MOD_BUILD,
    WAFFLENN_OPENING_VERSION,
    WAFFLENN_VERSION,
    ForwardResult,
    WaffleNNModel,
    load_waffle_nn_model,
)

__all__ = [
    "DEFAULT_WEIGHTS_PATH",
    "ForwardResult",
    "WAFFLENN_MAIN_ONLY_VERSION",
    "WAFFLENN_MAIN_VERSION",
    "WAFFLENN_MOD_BUILD",
    "WAFFLENN_OPENING_VERSION",
    "WAFFLENN_VERSION",
    "WaffleNNBot",
    "WaffleNNModel",
    "load_waffle_nn_model",
]
