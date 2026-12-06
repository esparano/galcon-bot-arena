"""Waffle's Galcon neural network bots (``reach6+opl1`` and ``im5_ctl``)."""

from .bot import WaffleNNBot
from .model import (
    DEFAULT_WEIGHTS_PATH,
    IM5_CTL_WEIGHTS_PATH,
    WAFFLENN_IM5_MOD_BUILD,
    WAFFLENN_IM5_MODEL_VERSION,
    WAFFLENN_IM5_VERSION,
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
    "IM5_CTL_WEIGHTS_PATH",
    "ForwardResult",
    "WAFFLENN_IM5_MOD_BUILD",
    "WAFFLENN_IM5_MODEL_VERSION",
    "WAFFLENN_IM5_VERSION",
    "WAFFLENN_MAIN_ONLY_VERSION",
    "WAFFLENN_MAIN_VERSION",
    "WAFFLENN_MOD_BUILD",
    "WAFFLENN_OPENING_VERSION",
    "WAFFLENN_VERSION",
    "WaffleNNBot",
    "WaffleNNModel",
    "load_waffle_nn_model",
]
