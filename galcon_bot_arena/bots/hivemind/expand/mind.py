"""MinimaxExpandMind orchestrator delegating to focused state, combat, search, feint, and execution modules."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from ..core import Action, HiveContext, Mind
from ..tunnels import TunnelCache
from .execution import build_bundled_expand_action, try_rush_punish_action
from .feint import (
    _active_enemy_neutral_commitments,
    try_abort_conditional_mirror,
    try_conditional_mirror_prelaunch,
)
from .search import plan_expansion_sequence as _plan_expansion_sequence
from .search import step2_pick_next as _step2_pick_next_fn
from .state import _ExpandState, _TickExpandCtx, build_expand_state, compute_horizon_T


class MinimaxExpandMind(Mind):
    """Step 1 + Step 2 Planned-Tunnel Expansion Minimax & Rush-Punish Mind."""

    name = "Expand"

    def __init__(
        self,
        *,
        depth: int = 2,
        tail_plies: int = 8,
        w_ship: float = 0.5,
        t_min: float = 8.0,
        horizon_k: float = 2.5,
        base_tau: float = 20.0,
        margin_r0: float = 4.0,
        margin_r1: float = 4.5,
        top_k: int = 6,
        inner_top_k: int = 2,
        pass_delay_sec: Optional[float] = None,
        enable_rush_punish: bool = True,
        rush_win_margin: float = 14.0,
        enable_planned_tunneling: bool = True,
        redir_fork_scale: float = 1.0,
        tunnel_bound_cushion: float = 4.0,
        flip_zone_buffer: float = 12.0,
        max_cond1_calls: int = 120,
        time_budget_ms: float = 10.0,
        budget_grace_frac: float = 0.25,
        budget_grace_max_ms: float = 2.5,
        budget_grace_max_calls: int = 40,
        full_attack_horizon_mult: float = 0.25,
    ) -> None:
        self.depth = max(2, int(depth))
        self.tail_plies = max(0, int(tail_plies))
        self.w_ship = float(w_ship)
        self.t_min = float(t_min)
        self.horizon_k = float(horizon_k)
        self.base_tau = float(base_tau)
        self.margin_r0 = float(margin_r0)
        self.margin_r1 = float(margin_r1)
        self.top_k = max(2, int(top_k))
        self.inner_top_k = max(1, int(inner_top_k))
        self.pass_delay_sec = None if pass_delay_sec is None else float(pass_delay_sec)
        self.enable_rush_punish = bool(enable_rush_punish)
        self.rush_win_margin = float(rush_win_margin)
        self.enable_planned_tunneling = bool(enable_planned_tunneling)
        self.redir_fork_scale = float(redir_fork_scale)
        self.tunnel_bound_cushion = float(tunnel_bound_cushion)
        self.flip_zone_buffer = float(flip_zone_buffer)
        self.max_cond1_calls = max(16, int(max_cond1_calls))
        self.time_budget_ms = max(2.0, float(time_budget_ms))
        self.budget_grace_frac = max(0.0, float(budget_grace_frac))
        self.budget_grace_max_ms = max(0.0, float(budget_grace_max_ms))
        self.budget_grace_max_calls = max(0, int(budget_grace_max_calls))
        self.full_attack_horizon_mult = max(0.0, float(full_attack_horizon_mult))
        # Active planned-tunnel relays: hub_pid -> (downstream_target_pid, ships_needed, expire_tick)
        self._active_relays: Dict[int, Tuple[int, float, int]] = {}
        # Standalone fallback TunnelCache when ctx.tunnel_cache is not provided (e.g. unit tests)
        self._fallback_tcache: Optional[TunnelCache] = None
        self._fallback_geom_id: int = 0
        # Per-frame diagnostics (d_com, w_ship, runtime, cond1 calls, tunnel rebuild counts/ms)
        self.last_plan_stats: Dict[str, object] = {}
        # Downstream friendly targets along the winning Nash PV line (for same-tunnel hub bundling)
        self._last_nash_pv_my_idxs: List[int] = []
        # Redirect-ON feint-proof tracking: neutral IDs pre-launched conditionally on an enemy
        # neutral commitment, plus per-tick guard so at most 1 abort-redirect fires per tick.
        self._conditional_mirror_pids: set = set()
        self._last_abort_tick: int = -1

    def reset(self) -> None:
        self._active_relays.clear()
        if self._fallback_tcache is not None:
            self._fallback_tcache.clear()
        self._fallback_tcache = None
        self._fallback_geom_id = 0
        self.last_plan_stats = {}
        self._last_nash_pv_my_idxs = []
        self._conditional_mirror_pids.clear()
        self._last_abort_tick = -1

    def prepare(self, ctx: HiveContext) -> None:
        ctx.expand_staging_reserved.clear()
        ctx.expand_staging_value.clear()
        if not self._active_relays:
            return
        sim = ctx.sim
        tick = sim.tick
        for hub_pid in list(self._active_relays.keys()):
            dst_pid, need_ships, exp_tick = self._active_relays[hub_pid]
            dst_p = sim.planets.get(dst_pid)
            hub_p = sim.planets.get(hub_pid)
            if (
                tick > exp_tick
                or dst_p is None
                or dst_p.owner != 0
                or hub_p is None
                or (hub_p.owner != 0 and hub_p.owner != ctx.player)
                or ctx.timelines[dst_pid].inc_friendly >= float(dst_p.ships) + 0.5
            ):
                self._active_relays.pop(hub_pid, None)
                continue
            if hub_p.owner == ctx.player and hub_pid in ctx.live_ships:
                hold = min(ctx.live_ships[hub_pid], need_ships)
                if hold > 1e-4:
                    ctx.expand_staging_reserved[hub_pid] = max(
                        ctx.expand_staging_reserved.get(hub_pid, 0.0), hold
                    )
                    ctx.expand_staging_value[hub_pid] = max(
                        ctx.expand_staging_value.get(hub_pid, 0.0), 15.0
                    )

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

    def _effective_w_ship(self, ctx: HiveContext) -> float:
        """Tunable ship weight (default 0.5), rising gently when ahead on both ships & prod to close out wins."""
        prod_adv = max(0.0, (ctx.my_total_prod - ctx.en_total_prod) / max(50.0, ctx.en_total_prod))
        ship_adv = max(0.0, (ctx.my_total_ships - ctx.en_total_ships) / max(30.0, ctx.en_total_ships))
        return self.w_ship * (1.0 + 0.5 * min(2.0, prod_adv) * min(1.5, ship_adv))

    def _effective_horizon(self, ctx: HiveContext) -> float:
        """Dynamic symmetric evaluation horizon T (seconds) from both players' Centers of Production."""
        return compute_horizon_T(
            ctx.sim,
            ctx.player,
            ctx.opp,
            my_total_prod=ctx.my_total_prod,
            en_total_prod=ctx.en_total_prod,
            my_total_ships=ctx.my_total_ships,
            en_total_ships=ctx.en_total_ships,
            t_min=self.t_min,
            horizon_k=self.horizon_k,
        )

    @staticmethod
    def _effective_tau(ctx: HiveContext, base_tau: float = 20.0) -> float:
        """Backwards-compatible static helper returning the symmetric production-center horizon T."""
        return compute_horizon_T(
            ctx.sim,
            ctx.player,
            ctx.opp,
            my_total_prod=ctx.my_total_prod,
            en_total_prod=ctx.en_total_prod,
            my_total_ships=ctx.my_total_ships,
            en_total_ships=ctx.en_total_ships,
        )

    def _build_state(
        self,
        ctx: HiveContext,
        *,
        absorb_enemy_neutrals: Optional[bool] = None,
        horizon_T: Optional[float] = None,
    ) -> Tuple[_TickExpandCtx, _ExpandState]:
        eff_h = self._effective_horizon(ctx) if horizon_T is None else float(horizon_T)
        return build_expand_state(
            ctx,
            self._get_tunnel_cache(ctx),
            horizon_T=eff_h,
            full_attack_horizon_mult=self.full_attack_horizon_mult,
            conditional_mirror_pids=self._conditional_mirror_pids,
            absorb_enemy_neutrals=absorb_enemy_neutrals,
        )

    def _step2_pick_next(
        self,
        tctx: _TickExpandCtx,
        state: _ExpandState,
        max_player: int,
        horizon_T: float,
        margin: float,
        *,
        w_ship: Optional[float] = None,
        depth_override: Optional[int] = None,
        safety_cache: Optional[
            Dict[Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], Tuple[bool, float, int]]
        ] = None,
        budget_state: Optional[List[float]] = None,
    ) -> Tuple[Optional[int], float, float, float]:
        best_idx, best_val, pass_val, best_wmin, nash_my = _step2_pick_next_fn(
            tctx,
            state,
            max_player,
            horizon_T,
            margin,
            depth=self.depth if depth_override is None else int(depth_override),
            tail_plies=self.tail_plies,
            w_ship=self.w_ship if w_ship is None else float(w_ship),
            top_k=self.top_k,
            inner_top_k=self.inner_top_k,
            pass_delay_sec=self.pass_delay_sec,
            redir_fork_scale=self.redir_fork_scale,
            tunnel_bound_cushion=self.tunnel_bound_cushion,
            flip_zone_buffer=self.flip_zone_buffer,
            max_cond1_calls=self.max_cond1_calls,
            time_budget_ms=self.time_budget_ms,
            budget_grace_frac=self.budget_grace_frac,
            budget_grace_max_ms=self.budget_grace_max_ms,
            budget_grace_max_calls=self.budget_grace_max_calls,
            safety_cache=safety_cache,
            budget_state=budget_state,
        )
        self._last_nash_pv_my_idxs = nash_my
        return best_idx, best_val, pass_val, best_wmin

    def plan_expansion_sequence(
        self,
        ctx: HiveContext,
        tctx: _TickExpandCtx,
        root: _ExpandState,
        horizon_T: float,
        margin: float,
        *,
        budget_ms_override: Optional[float] = None,
        max_steps: int = 4,
    ) -> Tuple[List[Tuple[int, str, float, float]], _ExpandState]:
        plan_entries, cur, saved_nash_pv, stats = _plan_expansion_sequence(
            ctx,
            tctx,
            root,
            horizon_T,
            margin,
            eff_w_ship=self._effective_w_ship(ctx),
            depth=self.depth,
            tail_plies=self.tail_plies,
            top_k=self.top_k,
            inner_top_k=self.inner_top_k,
            pass_delay_sec=self.pass_delay_sec,
            redir_fork_scale=self.redir_fork_scale,
            tunnel_bound_cushion=self.tunnel_bound_cushion,
            flip_zone_buffer=self.flip_zone_buffer,
            max_cond1_calls=self.max_cond1_calls,
            time_budget_ms=self.time_budget_ms,
            budget_grace_frac=self.budget_grace_frac,
            budget_grace_max_ms=self.budget_grace_max_ms,
            budget_grace_max_calls=self.budget_grace_max_calls,
            budget_ms_override=budget_ms_override,
            max_steps=max_steps,
        )
        self._last_nash_pv_my_idxs = saved_nash_pv
        self.last_plan_stats = stats
        return plan_entries, cur

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        # Single-send-per-tick rule (Smith's Rule): once an expansion send has already been
        # executed on this tick, stop proposing additional branches until the next tick!
        if ctx.planned_captures or ctx.expand_relayed_targets or self._last_abort_tick == ctx.sim.tick:
            return []
        t_start = time.perf_counter()
        sim = ctx.sim
        horizon_T = self._effective_horizon(ctx)
        if sim.allow_redirect:
            en_float = sum(float(fl.ships) for fl in sim.fleets.values() if fl.owner == ctx.opp)
            margin = self.margin_r1 + 0.04 * min(100.0, en_float)
        else:
            en_float = 0.0
            margin = self.margin_r0

        tctx, root = self._build_state(ctx, horizon_T=horizon_T)
        en_commitments = _active_enemy_neutral_commitments(ctx) if sim.allow_redirect else []
        t_e_front_min = en_commitments[0][1] if en_commitments else float("inf")
        commit_cache: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None

        def _get_commit_world() -> Tuple[_TickExpandCtx, _ExpandState, float]:
            nonlocal commit_cache
            if commit_cache is None:
                tc_c, rt_c = self._build_state(ctx, absorb_enemy_neutrals=True, horizon_T=horizon_T)
                comm_fl = sum(c[2] for c in en_commitments)
                en_fl_rem = max(0.0, en_float - comm_fl)
                m_c = self.margin_r1 + 0.04 * min(100.0, en_fl_rem)
                commit_cache = (tc_c, rt_c, m_c)
            return commit_cache

        # Piece 3 (Redirect ON — Automatic Abort-Redirect / Hold on Conditional Mirrors)
        if sim.allow_redirect:
            abort_res = try_abort_conditional_mirror(
                ctx,
                tctx,
                root,
                mind_name=self.name,
                horizon_T=horizon_T,
                margin=margin,
                t_start=t_start,
                en_commitments=en_commitments,
                t_e_front_min=t_e_front_min,
                get_commit_world=_get_commit_world,
                conditional_mirror_pids=self._conditional_mirror_pids,
                redir_fork_scale=self.redir_fork_scale,
                tunnel_bound_cushion=self.tunnel_bound_cushion,
            )
            if abort_res is not None:
                actions, stats, did_abort = abort_res
                if did_abort:
                    self._last_abort_tick = sim.tick
                self.last_plan_stats = stats
                return actions

        # Phase 0 (Condition 3 — Rush Punish)
        if self.enable_rush_punish:
            rush_res = try_rush_punish_action(
                ctx,
                tctx,
                root,
                mind_name=self.name,
                horizon_T=horizon_T,
                t_start=t_start,
                rush_win_margin=self.rush_win_margin,
                redir_fork_scale=self.redir_fork_scale,
            )
            if rush_res is not None:
                action, stats = rush_res
                self._last_abort_tick = sim.tick
                self.last_plan_stats = stats
                return [action]

        if not any(p.owner == 0 for p in sim.planets.values()):
            self.last_plan_stats = {
                "horizon_T": float(horizon_T),
                "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
                "cond1_calls": 0,
                "enemy_tunnel_bound_skips": 0,
                "enemy_tunnel_exact_calls": 0,
                "tunnel_stats": tctx.tunnel_cache.frame_stats(),
            }
            return []

        # Phase 1 + Phase 3: Step 1 + Step 2 expansion plan
        strict_budget_ms = (0.65 * self.time_budget_ms) if (sim.allow_redirect and en_commitments) else self.time_budget_ms
        plan_entries, final_state = self.plan_expansion_sequence(
            ctx, tctx, root, horizon_T, margin, budget_ms_override=strict_budget_ms
        )
        strict_nash_pv = list(self._last_nash_pv_my_idxs)

        # Piece 2 (Redirect ON — Feint-Proof Conditional Mirror Pre-Launch)
        used_conditional_mirror = False
        if sim.allow_redirect and en_commitments:
            plan_entries, final_state, new_nash_pv, used_conditional_mirror = try_conditional_mirror_prelaunch(
                ctx,
                tctx,
                root,
                plan_entries=plan_entries,
                final_state=final_state,
                strict_nash_pv=strict_nash_pv,
                horizon_T=horizon_T,
                margin=margin,
                eff_w_ship=self._effective_w_ship(ctx),
                t_start=t_start,
                time_budget_ms=self.time_budget_ms,
                t_e_front_min=t_e_front_min,
                get_commit_world=_get_commit_world,
                plan_fn=self.plan_expansion_sequence,
                get_last_nash_pv=lambda: self._last_nash_pv_my_idxs,
                redir_fork_scale=self.redir_fork_scale,
                tunnel_bound_cushion=self.tunnel_bound_cushion,
            )
            self._last_nash_pv_my_idxs = new_nash_pv

        if not plan_entries:
            self.last_plan_stats["elapsed_ms"] = (time.perf_counter() - t_start) * 1000.0
            self.last_plan_stats["tunnel_stats"] = tctx.tunnel_cache.frame_stats()
            return []

        # Phase 4: Tunnel-routed single-send execution + Nash-PV pre-staging
        return build_bundled_expand_action(
            ctx,
            tctx,
            root,
            final_state,
            plan_entries,
            mind_name=self.name,
            horizon_T=horizon_T,
            t_start=t_start,
            enable_planned_tunneling=self.enable_planned_tunneling,
            last_nash_pv_my_idxs=self._last_nash_pv_my_idxs,
            used_conditional_mirror=used_conditional_mirror,
            active_relays=self._active_relays,
            conditional_mirror_pids=self._conditional_mirror_pids,
            last_plan_stats=self.last_plan_stats,
        )
