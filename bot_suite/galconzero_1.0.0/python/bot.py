"""Python entrypoint for GalconZero v1.0.0 (pure self-play + MCTS200 distillation)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from galcon_bot_arena.bots.galconzero import GZ_1_0_0_WEIGHTS_PATH, GalconZeroBot
from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer

BOT_ID = "galconzero_1.0.0"
DEFAULT_CHECKPOINT = Path(os.environ.get("GZ_1_0_0_MODEL_PT", str(GZ_1_0_0_WEIGHTS_PATH)))


def create_bot(
    *,
    mode: str = "50ms",
    model_path: Optional[str | Path] = None,
    simulations: Optional[int] = None,
    sample_k: Optional[int] = None,
    c_scale: Optional[float] = None,
    device: str = "cpu",
) -> GalconZeroBot:
    """Create a GalconZero v1.0.0 bot (modes: 'pure', '50ms', 'mcts50', 'mcts200')."""
    pt = Path(model_path) if model_path is not None else DEFAULT_CHECKPOINT
    return GalconZeroBot(
        version="1.0.0",
        mode=mode,
        model_path=pt,
        simulations=simulations,
        sample_k=sample_k,
        c_scale=c_scale,
        device=device,
    )
