"""Static, self-contained wrappers for AClaybrook Gen 8.5 & Gen 8.6 bots.

All weights are frozen inside ``galcon_bot_arena/bots/aclaybrook/weights/`` and run on the
self-contained PyTorch engine in ``galcon_bot_arena.bots.aclaybrook.model`` (zero runtime
dependency on external ``AClaybrook/galcon`` checkouts, so benchmarks never drift).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch

from galcon_bot_arena.bots.aclaybrook.extract import GEN8_MAX_PLANETS
from galcon_bot_arena.bots.aclaybrook.model import (
    GalconGen8Transformer,
    Gen8MCTSV4Agent,
    Gen8PureAgent,
    Gen8SearchV3Agent,
    load_gen8_bundle,
)
from galcon_bot_arena.sim import GalconSim, Order

_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

GEN8_5_WEIGHTS_PATH = _WEIGHTS_DIR / "gen8_5_lean_v3_099e192.pt"
GEN8_6_WEIGHTS_PATH = _WEIGHTS_DIR / "gen8_6_a93bb71.pt"

GEN8_5_PURE_VERSION = "aclaybrook_gen8.5_lean_v3_pure (099e192, 409K)"
GEN8_5_SEARCH_VERSION = "aclaybrook_gen8.5_lean_v3_search_v3_clean (099e192, 409K)"
GEN8_6_PURE_VERSION = "aclaybrook_gen8.6_pure (a93bb71, 1.08M, 363K)"
GEN8_6_SEARCH_VERSION = "aclaybrook_gen8.6_search_v3 (a93bb71, 1.08M, 363K)"
GEN8_6_MCTS_VERSION = "aclaybrook_gen8.6_mcts_v4 (b08bff6/a93bb71, 1.08M, 363K)"

# Backwards-compat aliases strictly pinned to frozen Gen 8.5 (never a moving target)
GEN8_PURE_VERSION = GEN8_5_PURE_VERSION
GEN8_SEARCH_VERSION = GEN8_5_SEARCH_VERSION
GEN8_MCTS_VERSION = GEN8_6_MCTS_VERSION


@functools.lru_cache(maxsize=8)
def _load_static_bundle_cached(
    ckpt_str: str, device_str: str
) -> Tuple[GalconGen8Transformer, Optional[GalconGen8Transformer], float]:
    if device_str == "cpu":
        try:
            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
        except Exception:
            pass
    main_model, opening_model, swap_t, _meta = load_gen8_bundle(ckpt_str, device=device_str)
    return main_model, opening_model, float(swap_t)


class AClaybrookGen8Bot:
    """Static, self-contained GalconBot wrapper for AClaybrook Gen 8.5 and Gen 8.6 models."""

    def __init__(
        self,
        *,
        generation: str = "8.5",
        mode: str = "pure",
        checkpoint_path: Optional[str | os.PathLike] = None,
        device: str = "cpu",
        **agent_kwargs: Any,
    ) -> None:
        gen_norm = str(generation).strip().lower().removeprefix("gen").replace("_", ".")
        if gen_norm not in ("8.5", "8.6"):
            raise ValueError(f"Unsupported AClaybrook generation {generation!r}; expected '8.5' or '8.6'.")
        mode_norm = str(mode).strip().lower()
        if mode_norm not in ("pure", "search", "mcts"):
            raise ValueError(f"Unsupported AClaybrook mode {mode!r}; expected 'pure', 'search', or 'mcts'.")
        if gen_norm == "8.5" and mode_norm == "mcts":
            raise ValueError("Search v4 ('mcts') is only defined for Gen 8.6 (use generation='8.6').")

        self.generation = gen_norm
        self.mode = mode_norm
        self.device = str(device)
        if checkpoint_path is not None:
            self.checkpoint_path = Path(checkpoint_path)
        else:
            self.checkpoint_path = GEN8_6_WEIGHTS_PATH if gen_norm == "8.6" else GEN8_5_WEIGHTS_PATH
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Frozen AClaybrook Gen {gen_norm} checkpoint not found: {self.checkpoint_path}")

        main_model, opening_model, swap_t = _load_static_bundle_cached(str(self.checkpoint_path), self.device)
        if mode_norm == "mcts":
            self._agent: Gen8PureAgent = Gen8MCTSV4Agent(
                model=main_model,
                opening_model=opening_model,
                opening_swap_t=swap_t,
                device=self.device,
                **agent_kwargs,
            )
            self.version = GEN8_6_MCTS_VERSION
        elif mode_norm == "search":
            self._agent = Gen8SearchV3Agent(
                model=main_model,
                opening_model=opening_model,
                opening_swap_t=swap_t,
                device=self.device,
                **agent_kwargs,
            )
            self.version = GEN8_6_SEARCH_VERSION if gen_norm == "8.6" else GEN8_5_SEARCH_VERSION
        else:
            self._agent = Gen8PureAgent(
                model=main_model,
                opening_model=opening_model,
                opening_swap_t=swap_t,
                device=self.device,
                **agent_kwargs,
            )
            self.version = GEN8_6_PURE_VERSION if gen_norm == "8.6" else GEN8_5_PURE_VERSION

    def reset(self) -> None:
        self._agent.reset()

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if len(sim.planets) > GEN8_MAX_PLANETS:
            raise ValueError(
                f"AClaybrook Gen {self.generation} supports at most {GEN8_MAX_PLANETS} planets (got {len(sim.planets)})."
            )
        if int(sim.tick) == 0:
            self._agent.reset()
        return self._agent.act(sim, int(player))
