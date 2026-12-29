"""Static, self-contained GalconZero (MiniZero Entity Transformer) bot wrapper for ``galcon_bot_arena``."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer
from galcon_bot_arena.sim.sim import GalconSim, Order

_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
GZ_0_7_3C_WEIGHTS_PATH = _WEIGHTS_DIR / "gz_0.7.3c_iter136400.pt"
GZ_0_7_4_WEIGHTS_PATH = _WEIGHTS_DIR / "gz_0.7.4_iter78400.pt"
GZ_0_7_4H_WEIGHTS_PATH = _WEIGHTS_DIR / "gz_0.7.4h_iter99500.pt"
GZ_0_8_0_WAFFLE_WEIGHTS_PATH = _WEIGHTS_DIR / "gz_0.8.0_waffle_iter257300_distill.pt"
GZ_0_9_0_WEIGHTS_PATH = _WEIGHTS_DIR / "gz_0.9.0_iter388800_distill.pt"
GZ_0_10_1_WEIGHTS_PATH = _WEIGHTS_DIR / "gz_0.10.1_iter300120_distill.pt"

GZ_0_7_3C_PURE_VERSION = "GalconZero v0.7.3c pure (v6 76ch ETF, KataGo RR + expand RB, iter 136400, 0-sim)"
GZ_0_7_3C_50MS_VERSION = "GalconZero v0.7.3c 50ms (v6 76ch ETF, KataGo RR + expand RB, iter 136400, S=14 K=4 m=4 c=0.5)"
GZ_0_7_3C_MCTS50_VERSION = "GalconZero v0.7.3c mcts50 (v6 76ch ETF, KataGo RR + expand RB, iter 136400, S=50 K=8 m=8)"

GZ_0_7_4_PURE_VERSION = "GalconZero v0.7.4 pure (v6 76ch ETF, iter 78400, 0-sim)"
GZ_0_7_4_50MS_VERSION = "GalconZero v0.7.4 50ms (v6 76ch ETF, iter 78400, S=14 K=4 m=4 c=0.5)"
GZ_0_7_4_MCTS50_VERSION = "GalconZero v0.7.4 mcts50 (v6 76ch ETF, iter 78400, S=50 K=8 m=8)"

GZ_0_7_4H_PURE_VERSION = "GalconZero v0.7.4h pure (v6 76ch ETF, WaffleNN boot + KataGo RR + expand RB, iter 99500, 0-sim)"
GZ_0_7_4H_50MS_VERSION = "GalconZero v0.7.4h 50ms (v6 76ch ETF, WaffleNN boot + KataGo RR + expand RB, iter 99500, S=14 K=4 m=4 c=0.5)"
GZ_0_7_4H_MCTS50_VERSION = "GalconZero v0.7.4h mcts50 (v6 76ch ETF, WaffleNN boot + KataGo RR + expand RB, iter 99500, S=50 K=8 m=8)"

GZ_0_8_0_WAFFLE_PURE_VERSION = "GalconZero v0.8.0-waffle pure (v6 76ch ETF, WaffleNN boot + LR cooldown + MCTS200 distill, iter 257300, 0-sim)"
GZ_0_8_0_WAFFLE_50MS_VERSION = "GalconZero v0.8.0-waffle 50ms (v6 76ch ETF, WaffleNN boot + LR cooldown + MCTS200 distill, iter 257300, S=14 K=4 m=4 c=0.5)"
GZ_0_8_0_WAFFLE_MCTS50_VERSION = "GalconZero v0.8.0-waffle mcts50 (v6 76ch ETF, WaffleNN boot + LR cooldown + MCTS200 distill, iter 257300, S=50 K=8 m=8)"

GZ_0_9_0_PURE_VERSION = "GalconZero v0.9.0 pure (v6 76ch ETF, pure self-play + LR cooldown + MCTS200 distill, iter 388800, 0-sim)"
GZ_0_9_0_50MS_VERSION = "GalconZero v0.9.0 50ms (v6 76ch ETF, pure self-play + LR cooldown + MCTS200 distill, iter 388800, S=14 K=4 m=4 c=0.5)"
GZ_0_9_0_MCTS50_VERSION = "GalconZero v0.9.0 mcts50 (v6 76ch ETF, pure self-play + LR cooldown + MCTS200 distill, iter 388800, S=50 K=8 m=8)"

GZ_0_10_1_PURE_VERSION = "GalconZero v0.10.1 pure (6L x 96d v6 76ch ETF, cat21+m005, pure self-play + LR cooldown + MCTS200 distill, iter 300120, 0-sim)"
GZ_0_10_1_50MS_VERSION = "GalconZero v0.10.1 50ms (6L x 96d v6 76ch ETF, cat21+m005, pure self-play + LR cooldown + MCTS200 distill, iter 300120, S=14 K=4 m=4 c=0.5)"
GZ_0_10_1_MCTS50_VERSION = "GalconZero v0.10.1 mcts50 (6L x 96d v6 76ch ETF, cat21+m005, pure self-play + LR cooldown + MCTS200 distill, iter 300120, S=50 K=8 m=8)"

_MODE_PRESETS: Dict[str, Tuple[int, int, int, float]] = {
    # mode -> (simulations, sample_k, gumbel_m, c_scale)
    "pure": (0, 1, 1, 1.0),
    "50ms": (14, 4, 4, 0.5),
    "mcts50": (50, 8, 8, 1.0),
    "mcts200": (200, 16, 32, 1.0),
}

_VERSION_WEIGHTS: Dict[str, Path] = {
    "0.7.3c": GZ_0_7_3C_WEIGHTS_PATH,
    "0.7.4": GZ_0_7_4_WEIGHTS_PATH,
    "0.7.4h": GZ_0_7_4H_WEIGHTS_PATH,
    "0.8.0-waffle": GZ_0_8_0_WAFFLE_WEIGHTS_PATH,
    "0.8.0_waffle": GZ_0_8_0_WAFFLE_WEIGHTS_PATH,
    "0.9.0": GZ_0_9_0_WEIGHTS_PATH,
    "0.9": GZ_0_9_0_WEIGHTS_PATH,
    "0.10.1": GZ_0_10_1_WEIGHTS_PATH,
    "0.10": GZ_0_10_1_WEIGHTS_PATH,
}


class GalconZeroBot:
    """Self-contained GalconZero bot implementing the ``GalconBot`` protocol on ``GalconSim``."""

    def __init__(
        self,
        *,
        version: str = "0.10.1",
        mode: str = "50ms",
        model_path: Optional[str | Path] = None,
        simulations: Optional[int] = None,
        sample_k: Optional[int] = None,
        gumbel_m: Optional[int] = None,
        c_scale: Optional[float] = None,
        prop_draw_mode: Optional[str] = None,
        feature_version: Optional[int] = None,
        device: str = "cpu",
    ) -> None:
        ver = str(version).strip().lstrip("v")
        if model_path is None:
            if ver not in _VERSION_WEIGHTS:
                raise ValueError(f"Unsupported GalconZero version: {version!r} (available: {sorted(_VERSION_WEIGHTS)})")
            pt_path = _VERSION_WEIGHTS[ver]
        else:
            pt_path = Path(model_path)

        mkey = str(mode).strip().lower()
        if mkey not in _MODE_PRESETS:
            raise ValueError(f"Unsupported GalconZero mode: {mode!r} (expected one of {sorted(_MODE_PRESETS)})")
        def_sims, def_k, def_m, def_c = _MODE_PRESETS[mkey]

        self.version = ver
        self.mode = mkey
        self.model_path = Path(pt_path)
        self.simulations = def_sims if simulations is None else int(simulations)
        self.sample_k = def_k if sample_k is None else int(sample_k)
        self.gumbel_m = def_m if gumbel_m is None else int(gumbel_m)
        self.c_scale = def_c if c_scale is None else float(c_scale)
        self.device = str(device)
        self._player = MiniZeroEntityMCTSPlayer(
            self.model_path,
            simulations=self.simulations,
            sample_k=self.sample_k,
            gumbel_m=self.gumbel_m,
            c_scale=self.c_scale,
            prop_draw_mode=prop_draw_mode,
            feature_version=feature_version,
            device=self.device,
        )

    @property
    def last_value(self) -> Optional[float]:
        return self._player.last_value

    @property
    def last_action_value(self) -> Optional[float]:
        return self._player.last_action_value

    def eval_value(self, sim: GalconSim, player: int) -> float:
        return self._player.eval_value(sim, int(player))

    def reset(self) -> None:
        # Stateless per-tick inference/search on the live GalconSim snapshot.
        self._player.last_value = None
        self._player.last_action_value = None

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        return self._player.act(sim, player)
