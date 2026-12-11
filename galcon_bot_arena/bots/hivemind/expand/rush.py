"""Standalone RushMind: all-out Full-Attack rush against a vulnerable enemy planet.

Extracted from ``MinimaxExpandMind`` (Phase 0 Condition 3) so neutral expansion
(``MinimaxExpandMind``) and offensive Full-Attack rushes (``RushMind``) are clean,
independent Minds that propose side-by-side and are weighed directly by graders
and ``MindWeightPolicy``.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

from ..core import Action, HiveContext, Mind
from ..tunnels import TunnelCache
from .execution import try_rush_punish_action
from .feint import _active_enemy_neutral_commitments
from .state import _ExpandState, _TickExpandCtx, build_expand_state, compute_horizon_T

_UNSET = object()


class RushMind(Mind):
    """Proposer Mind that rushes a vulnerable/over-expanded enemy planet via Full-Attack.

    Checks whether an all-out Full-Attack (direct or through a neutral tunnel hop) wins
    any enemy planet by at least ``rush_win_margin`` ships. Under Redirects ON with active
    enemy neutral captures, verifies the rush wins in BOTH worlds (enemy redirects back to
    defend AND enemy completes capturing their neutrals) so it is never baited by an
    unlanded feint.
    """

    name = "Rush"

    def __init__(
        self,
        *,
        rush_win_margin: float = _UNSET,  # type: ignore[assignment]
        redir_fork_scale: float = _UNSET,  # type: ignore[assignment]
        full_attack_horizon_mult: float = _UNSET,  # type: ignore[assignment]
        t_min: float = _UNSET,  # type: ignore[assignment]
        horizon_k: float = _UNSET,  # type: ignore[assignment]
        margin_r1: float = _UNSET,  # type: ignore[assignment]
        en_float_margin_slope: float = _UNSET,  # type: ignore[assignment]
    ) -> None:
        self._explicit_params: Set[str] = set()
        for _k, _v in (
            ("rush_win_margin", rush_win_margin),
            ("redir_fork_scale", redir_fork_scale),
            ("full_attack_horizon_mult", full_attack_horizon_mult),
            ("t_min", t_min),
            ("horizon_k", horizon_k),
            ("margin_r1", margin_r1),
            ("en_float_margin_slope", en_float_margin_slope),
        ):
            if _v is not _UNSET:
                self._explicit_params.add(_k)

        self.rush_win_margin = 14.0 if rush_win_margin is _UNSET else float(rush_win_margin)
        self.redir_fork_scale = 1.0 if redir_fork_scale is _UNSET else float(redir_fork_scale)
        self.full_attack_horizon_mult = (
            0.25 if full_attack_horizon_mult is _UNSET else max(0.0, float(full_attack_horizon_mult))
        )
        self.t_min = 8.0 if t_min is _UNSET else float(t_min)
        self.horizon_k = 2.5 if horizon_k is _UNSET else float(horizon_k)
        self.margin_r1 = 4.5 if margin_r1 is _UNSET else float(margin_r1)
        self.en_float_margin_slope = 0.04 if en_float_margin_slope is _UNSET else float(en_float_margin_slope)
        self._fallback_tcache: Optional[TunnelCache] = None
        self._fallback_geom_id: int = 0
        self.last_plan_stats: Dict[str, object] = {}

    def reset(self) -> None:
        if self._fallback_tcache is not None:
            self._fallback_tcache.clear()
        self._fallback_tcache = None
        self._fallback_geom_id = 0
        self.last_plan_stats = {}

    def _sync_from_params(self, ctx: HiveContext) -> None:
        par = ctx.params
        exp = self._explicit_params
        if "rush_win_margin" not in exp:
            self.rush_win_margin = float(par.mm_rush_win_margin)
        if "redir_fork_scale" not in exp:
            self.redir_fork_scale = float(par.mm_redir_fork_scale)
        if "full_attack_horizon_mult" not in exp:
            self.full_attack_horizon_mult = max(0.0, float(par.mm_fa_horizon_mult))
        if "t_min" not in exp:
            self.t_min = float(par.mm_t_min)
        if "horizon_k" not in exp:
            self.horizon_k = float(par.mm_horizon_k)
        if "margin_r1" not in exp:
            self.margin_r1 = float(par.mm_margin_r1)
        if "en_float_margin_slope" not in exp:
            self.en_float_margin_slope = float(par.mm_en_float_margin_slope)

    def _get_tunnel_cache(self, ctx: HiveContext) -> TunnelCache:
        if ctx.tunnel_cache is not None:
            return ctx.tunnel_cache
        geom = ctx.tunnels.geom
        gid = id(geom)
        if self._fallback_tcache is None or self._fallback_geom_id != gid:
            self._fallback_tcache = TunnelCache(geom)
            self._fallback_geom_id = gid
        self._fallback_tcache.begin_frame()
        return self._fallback_tcache

    def _get_or_build_state(
        self,
        ctx: HiveContext,
        *,
        horizon_T: float,
        absorb_enemy_neutrals: Optional[bool] = None,
        absorb_enemy_pids: Optional[Set[int]] = None,
    ) -> Tuple[_TickExpandCtx, _ExpandState]:
        ckey = (
            round(float(horizon_T), 4),
            round(float(self.full_attack_horizon_mult), 4),
            absorb_enemy_neutrals,
            frozenset(absorb_enemy_pids) if absorb_enemy_pids else frozenset(),
            frozenset(),
        )
        cached = ctx.expand_state_cache.get(ckey)
        if cached is not None:
            return cached
        res = build_expand_state(
            ctx,
            self._get_tunnel_cache(ctx),
            horizon_T=horizon_T,
            full_attack_horizon_mult=self.full_attack_horizon_mult,
            conditional_mirror_pids=(),
            absorb_enemy_neutrals=absorb_enemy_neutrals,
            absorb_enemy_pids=absorb_enemy_pids,
        )
        ctx.expand_state_cache[ckey] = res
        return res

    def prepare(self, ctx: HiveContext) -> None:
        self.last_plan_stats = {}

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active or self.name in ctx.acted_minds:
            return []
        sim = ctx.sim
        if not any(p.owner == ctx.player for p in sim.planets.values()):
            return []
        if not any(p.owner == ctx.opp for p in sim.planets.values()):
            return []

        t_start = time.perf_counter()
        self._sync_from_params(ctx)
        horizon_T = compute_horizon_T(
            sim,
            ctx.player,
            ctx.opp,
            my_total_prod=ctx.my_total_prod,
            en_total_prod=ctx.en_total_prod,
            my_total_ships=ctx.my_total_ships,
            en_total_ships=ctx.en_total_ships,
            t_min=self.t_min,
            horizon_k=self.horizon_k,
        )
        tctx, root = self._get_or_build_state(ctx, horizon_T=horizon_T)

        strict_commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None
        if sim.allow_redirect:
            en_commitments = _active_enemy_neutral_commitments(ctx)
            if en_commitments:
                en_float = sum(float(fl.ships) for fl in sim.fleets.values() if fl.owner == ctx.opp)
                pids = {c[0] for c in en_commitments}
                tc_c, rt_c = self._get_or_build_state(
                    ctx,
                    horizon_T=horizon_T,
                    absorb_enemy_neutrals=True,
                    absorb_enemy_pids=pids,
                )
                comm_fl = sum(c[2] for c in en_commitments)
                en_fl_rem = max(0.0, en_float - comm_fl)
                m_c = self.margin_r1 + self.en_float_margin_slope * min(100.0, en_fl_rem)
                strict_commit_world = (tc_c, rt_c, m_c)

        rush_res = try_rush_punish_action(
            ctx,
            tctx,
            root,
            mind_name=self.name,
            horizon_T=horizon_T,
            t_start=t_start,
            rush_win_margin=self.rush_win_margin,
            redir_fork_scale=self.redir_fork_scale,
            commit_world=strict_commit_world,
        )
        if rush_res is None:
            return []
        action, stats = rush_res
        self.last_plan_stats = stats
        return [action]
