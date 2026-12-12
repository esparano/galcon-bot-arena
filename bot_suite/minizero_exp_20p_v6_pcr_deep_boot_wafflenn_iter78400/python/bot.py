"""Python entrypoint for minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400 (GalconZero v0.7.4)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from galcon_bot_arena.bots.galconzero import GZ_0_7_4_WEIGHTS_PATH
from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer

BOT_ID = "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400"
DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "MZ_BEST_MODEL_PT",
        str(GZ_0_7_4_WEIGHTS_PATH),
    )
)


def create_bot(
    *,
    model_path: Optional[str | Path] = None,
    simulations: int = 14,
    sample_k: int = 4,
    c_scale: float = 0.5,
    device: str = "cpu",
) -> MiniZeroEntityMCTSPlayer:
    """Create the Python TorchScript wrapper (defaults to <=50ms tuned S=14, K=4, c_scale=0.5 MCTS; pass simulations=0 for raw policy)."""
    pt = Path(model_path) if model_path is not None else DEFAULT_CHECKPOINT
    return MiniZeroEntityMCTSPlayer(
        pt,
        simulations=simulations,
        sample_k=sample_k,
        c_scale=c_scale,
        device=device,
    )
