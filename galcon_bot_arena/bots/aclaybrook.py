"""Adapter wrapping AClaybrook's Gen 8.5 Lean bots (``gen8_pure``, ``gen8_search``) for ``GalconSim``.

Loads ``GalconGen8Agent`` / ``GalconGen8SearchAgent`` lazily from a local checkout of
``https://github.com/AClaybrook/galcon`` (resolved via ``ACLAYBROOK_GALCON_ROOT`` or
standard WSL/Linux/Windows default locations) and shares loaded PyTorch weights across
instances while isolating per-seat mirror caches.
"""

from __future__ import annotations

import functools
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from galcon_bot_arena.sim import GalconSim, Order, RedirOrder, SendOrder

GEN8_PURE_VERSION = "aclaybrook_gen8.5_lean_v3_pure (099e192, 409K)"
GEN8_SEARCH_VERSION = "aclaybrook_gen8.5_lean_v3_search_v3_clean (099e192, 409K)"
GEN8_MAX_PLANETS = 32


def resolve_aclaybrook_root(explicit_root: Optional[str | os.PathLike] = None) -> Path:
    """Locate the local ``AClaybrook/galcon`` repository root."""
    candidates: List[Path] = []
    if explicit_root is not None and str(explicit_root).strip():
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("ACLAYBROOK_GALCON_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    repo_parent = Path(__file__).resolve().parent.parent.parent.parent
    candidates.extend(
        [
            Path("/home/evan/AClaybrook-galcon"),
            Path(r"\\wsl.localhost\Ubuntu\home\evan\AClaybrook-galcon"),
            Path.home() / "AClaybrook-galcon",
            repo_parent / "AClaybrook-galcon",
            repo_parent / "galcon",
        ]
    )
    for cand in candidates:
        if (cand / "galcon" / "gen8_model.py").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"AClaybrook/galcon repo not found (set ACLAYBROOK_GALCON_ROOT or pass repo_root). Checked: {searched}"
    )


def _ensure_aclaybrook_on_path(repo_root: Path) -> None:
    root_s = str(repo_root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)


@functools.lru_cache(maxsize=8)
def _load_gen8_bundle_cached(repo_root_str: str, ckpt_str: str, device_str: str) -> Tuple[Any, Any, float]:
    import torch

    if device_str == "cpu":
        try:
            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
        except Exception:
            pass
    _ensure_aclaybrook_on_path(Path(repo_root_str))
    from galcon.gen8_model import load_gen8_full_bundle

    main_model, opening_model, swap_t, _meta = load_gen8_full_bundle(ckpt_str, device=device_str)
    return main_model, opening_model, float(swap_t)


def _arena_sim_to_aclaybrook(asim: GalconSim) -> Any:
    import galcon.sim as our_sim

    planets = [
        our_sim.Planet(
            p.id,
            p.owner,
            float(p.ships),
            float(p.x),
            float(p.y),
            float(p.production),
            float(p.radius),
        )
        for p in asim.planets.values()
    ]
    fleets = [
        our_sim.Fleet(
            id=f.id,
            owner=f.owner,
            ships=float(f.ships),
            x=float(f.x),
            y=float(f.y),
            source=f.source,
            target=f.target,
            radius=float(f.radius),
            num_units=int(f.num_units),
            units=[list(u) for u in f.units] if f.units is not None else None,
            unit_headings=[list(h) for h in f.unit_headings] if f.unit_headings is not None else None,
        )
        for f in asim.fleets.values()
    ]
    s = our_sim.GalconSim(
        planets,
        fleets,
        width=float(asim.width),
        height=float(asim.height),
        fleet_speed=float(asim.fleet_speed),
        tick_dt=float(asim.tick_dt),
        max_ticks=int(asim.max_ticks),
        tick=int(asim.tick),
        next_fleet_id=int(asim.next_fleet_id),
        allow_redirect=bool(asim.allow_redirect),
        physics_substeps=int(asim.physics_substeps),
        use_cpp=True,
    )
    s.done = bool(asim.done)
    s._winner = int(asim.winner())
    return s


def _aclaybrook_orders_to_arena(orders: Sequence[Any]) -> List[Order]:
    import galcon.sim as our_sim

    out: List[Order] = []
    for o in orders:
        if isinstance(o, our_sim.SendOrder):
            out.append(SendOrder(src_id=int(o.src_id), dst_id=int(o.dst_id), percent=int(o.percent)))
        elif isinstance(o, our_sim.RedirOrder):
            out.append(RedirOrder(fleet_id=int(o.fleet_id), dst_id=int(o.dst_id)))
    return out


class AClaybrookGen8Bot:
    """GalconBot wrapper for AClaybrook's Gen 8.5 Lean Pure and Search v3_clean agents."""

    def __init__(
        self,
        *,
        mode: str = "pure",
        checkpoint_path: Optional[str | os.PathLike] = None,
        repo_root: Optional[str | os.PathLike] = None,
        device: str = "cpu",
        **agent_kwargs: Any,
    ) -> None:
        mode_norm = str(mode).strip().lower()
        if mode_norm not in ("pure", "search"):
            raise ValueError(f"Unsupported AClaybrook Gen 8 mode {mode!r}; expected 'pure' or 'search'.")
        self.mode = mode_norm
        self.device = str(device)
        self.repo_root = resolve_aclaybrook_root(repo_root)
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else (self.repo_root / "checkpoints" / "galcon_gen8_pure.pt")
        )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"AClaybrook Gen 8 checkpoint not found: {self.checkpoint_path}")

        _ensure_aclaybrook_on_path(self.repo_root)
        main_model, opening_model, swap_t = _load_gen8_bundle_cached(
            str(self.repo_root), str(self.checkpoint_path), self.device
        )
        from galcon.gen8_model import GalconGen8Agent, GalconGen8SearchAgent

        cls = GalconGen8SearchAgent if self.mode == "search" else GalconGen8Agent
        self._agent = cls(
            model=main_model,
            opening_model=opening_model,
            opening_swap_t=swap_t,
            device=self.device,
            **agent_kwargs,
        )
        self.version = GEN8_SEARCH_VERSION if self.mode == "search" else GEN8_PURE_VERSION

    def reset(self) -> None:
        self._agent.reset()

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if len(sim.planets) > GEN8_MAX_PLANETS:
            raise ValueError(
                f"AClaybrook Gen 8 supports at most {GEN8_MAX_PLANETS} planets (got {len(sim.planets)})."
            )
        if int(sim.tick) == 0:
            self._agent.reset()
        ac_sim = _arena_sim_to_aclaybrook(sim)
        return _aclaybrook_orders_to_arena(self._agent.act(ac_sim, int(player)))


__all__ = [
    "AClaybrookGen8Bot",
    "GEN8_MAX_PLANETS",
    "GEN8_PURE_VERSION",
    "GEN8_SEARCH_VERSION",
    "resolve_aclaybrook_root",
]
