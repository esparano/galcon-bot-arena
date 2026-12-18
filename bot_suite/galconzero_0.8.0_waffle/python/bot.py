"""Python entrypoint for GalconZero v0.8.0-waffle (WaffleNN-bootstrapped + MCTS200 distillation)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from galcon_bot_arena.bots.galconzero import GZ_0_8_0_WAFFLE_WEIGHTS_PATH, GalconZeroBot

BOT_ID = "galconzero_0.8.0_waffle"
DEFAULT_CHECKPOINT = Path(os.environ.get("GZ_0_8_0_WAFFLE_MODEL_PT", str(GZ_0_8_0_WAFFLE_WEIGHTS_PATH)))


def create_bot(
    *,
    mode: str = "50ms",
    model_path: Optional[str | Path] = None,
    simulations: Optional[int] = None,
    sample_k: Optional[int] = None,
    c_scale: Optional[float] = None,
    device: str = "cpu",
) -> GalconZeroBot:
    """Create a GalconZero v0.8.0-waffle bot (modes: 'pure', '50ms', 'mcts50', 'mcts200')."""
    pt = Path(model_path) if model_path is not None else DEFAULT_CHECKPOINT
    return GalconZeroBot(
        version="0.8.0-waffle",
        mode=mode,
        model_path=pt,
        simulations=simulations,
        sample_k=sample_k,
        c_scale=c_scale,
        device=device,
    )
