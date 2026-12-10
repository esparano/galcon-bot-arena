"""Python entrypoint for minizero_exp_20p_ms_explore_v2_pct_iter346500."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer

BOT_ID = "minizero_exp_20p_ms_explore_v2_pct_iter346500"
DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "MZ_BEST_MODEL_PT",
        "/home/evan/minizero_runs/exp_20p_ms_explore_v2_pct/model/weight_iter_346500.pt",
    )
)


def create_bot(
    *,
    model_path: Optional[str | Path] = None,
    simulations: int = 0,
    device: str = "cpu",
) -> MiniZeroEntityMCTSPlayer:
    """Create the Python TorchScript wrapper (simulations=0 raw policy, or simulations=50 MCTS)."""
    pt = Path(model_path) if model_path is not None else DEFAULT_CHECKPOINT
    return MiniZeroEntityMCTSPlayer(pt, simulations=simulations, device=device)
