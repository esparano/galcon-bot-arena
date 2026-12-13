"""MinimaxExpandMind orchestrator delegating to focused state, combat, search, feint, and execution modules."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

from ..core import Action, HiveContext, Mind, Opinion
from ..minds import discounted_future_prod
from ..tunnels import TunnelCache, fleet_calibrated_eta, fleet_direct_distance
from .execution import build_bundled_expand_action, try_rush_punish_action
from .feint import (
    _active_enemy_neutral_commitments,
    try_abort_conditional_mirror,
    try_conditional_mirror_prelaunch,
)
from .search import plan_expansion_sequence as _plan_expansion_sequence
from .search import step2_pick_next as _step2_pick_next_fn
from .state import _ExpandState, _TickExpandCtx, build_expand_state, compute_horizon_T


_UNSET = object()


class MinimaxExpandMind(Mind):
    """Step 1 + Step 2 Planned-Tunnel Expansion Minimax & Rush-Punish Mind."""

    name = "Expand"

    def __init__(
        self,
        *,
        depth: int = 2,
        tail_plies: int = 8,
        w_ship: object = _UNSET,
        t_min: object = _UNSET,
        horizon_k: object = _UNSET,
        base_tau: float = 20.0,
        margin_r0: object = _UNSET,
        margin_r1: object = _UNSET,
        en_float_margin_slope: object = _UNSET,
        top_k: int = 6,
        inner_top_k: int = 2,
        pass_delay_sec: Optional[float] = None,
        enable_rush_punish: bool = False,
        rush_win_margin: object = _UNSET,
        enable_planned_tunneling: bool = True,
        redir_fork_scale: object = _UNSET,
        tunnel_bound_cushion: float = 4.0,
        flip_zone_buffer: float = 12.0,
        max_cond1_calls: int = 120,
        time_budget_ms: float = 50.0,
        budget_grace_frac: float = 0.25,
        budget_grace_max_ms: float = 10.0,
        budget_grace_max_calls: int = 40,
        full_attack_horizon_mult: object = _UNSET,
    ) -> None:
        self._explicit_params: Set[str] = set()
        if w_ship is not _UNSET:
            self._explicit_params.add("w_ship")
        if t_min is not _UNSET:
            self._explicit_params.add("t_min")
        if horizon_k is not _UNSET:
            self._explicit_params.add("horizon_k")
        if margin_r0 is not _UNSET:
            self._explicit_params.add("margin_r0")
        if margin_r1 is not _UNSET:
            self._explicit_params.add("margin_r1")
        if en_float_margin_slope is not _UNSET:
            self._explicit_params.add("en_float_margin_slope")
        if rush_win_margin is not _UNSET:
            self._explicit_params.add("rush_win_margin")
        if redir_fork_scale is not _UNSET:
            self._explicit_params.add("redir_fork_scale")
        if full_attack_horizon_mult is not _UNSET:
            self._explicit_params.add("full_attack_horizon_mult")

        self.depth = max(2, int(depth))
        self.tail_plies = max(0, int(tail_plies))
        self.w_ship = 0.5 if w_ship is _UNSET else float(w_ship)
        self.t_min = 8.0 if t_min is _UNSET else float(t_min)
        self.horizon_k = 2.5 if horizon_k is _UNSET else float(horizon_k)
        self.base_tau = float(base_tau)
        self.margin_r0 = 4.0 if margin_r0 is _UNSET else float(margin_r0)
        self.margin_r1 = 4.5 if margin_r1 is _UNSET else float(margin_r1)
        self.en_float_margin_slope = 0.04 if en_float_margin_slope is _UNSET else float(en_float_margin_slope)
        self.top_k = max(2, int(top_k))
        self.inner_top_k = max(1, int(inner_top_k))
        self.pass_delay_sec = None if pass_delay_sec is None else float(pass_delay_sec)
        self.enable_rush_punish = bool(enable_rush_punish)
        self.rush_win_margin = 14.0 if rush_win_margin is _UNSET else float(rush_win_margin)
        self.enable_planned_tunneling = bool(enable_planned_tunneling)
        self.redir_fork_scale = 1.0 if redir_fork_scale is _UNSET else float(redir_fork_scale)
        self.tunnel_bound_cushion = float(tunnel_bound_cushion)
        self.flip_zone_buffer = float(flip_zone_buffer)
        self.max_cond1_calls = max(16, int(max_cond1_calls))
        self.time_budget_ms = max(2.0, float(time_budget_ms))
        self.budget_grace_frac = max(0.0, float(budget_grace_frac))
        self.budget_grace_max_ms = max(0.0, float(budget_grace_max_ms))
        self.budget_grace_max_calls = max(0, int(budget_grace_max_calls))
        self.full_attack_horizon_mult = (
            0.25 if full_attack_horizon_mult is _UNSET else max(0.0, float(full_attack_horizon_mult))
        )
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
        # neutral commitment (only populated via Action.on_executed after the send wins grading).
        self._conditional_mirror_pids: set = set()

    def reset(self) -> None:
        self._active_relays.clear()
        if self._fallback_tcache is not None:
            self._fallback_tcache.clear()
        self._fallback_tcache = None
        self._fallback_geom_id = 0
        self.last_plan_stats = {}
        self._last_nash_pv_my_idxs = []
        self._conditional_mirror_pids.clear()

    def _sync_from_params(self, ctx: HiveContext) -> None:
        par = ctx.params
        exp = self._explicit_params
        if "w_ship" not in exp:
            self.w_ship = float(par.mm_w_ship)
        if "t_min" not in exp:
            self.t_min = float(par.mm_t_min)
        if "horizon_k" not in exp:
            self.horizon_k = float(par.mm_horizon_k)
        if "margin_r0" not in exp:
            self.margin_r0 = float(par.mm_margin_r0)
        if "margin_r1" not in exp:
            self.margin_r1 = float(par.mm_margin_r1)
        if "en_float_margin_slope" not in exp:
            self.en_float_margin_slope = float(par.mm_en_float_margin_slope)
        if "rush_win_margin" not in exp:
            self.rush_win_margin = float(par.mm_rush_win_margin)
        if "redir_fork_scale" not in exp:
            self.redir_fork_scale = float(par.mm_redir_fork_scale)
        if "full_attack_horizon_mult" not in exp:
            self.full_attack_horizon_mult = max(0.0, float(par.mm_fa_horizon_mult))

    def prepare(self, ctx: HiveContext) -> None:
        self._sync_from_params(ctx)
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
        absorb_enemy_pids: Optional[Set[int]] = None,
        horizon_T: Optional[float] = None,
    ) -> Tuple[_TickExpandCtx, _ExpandState]:
        eff_h = self._effective_horizon(ctx) if horizon_T is None else float(horizon_T)
        ckey = (
            round(float(eff_h), 4),
            round(float(self.full_attack_horizon_mult), 4),
            absorb_enemy_neutrals,
            frozenset(absorb_enemy_pids) if absorb_enemy_pids else frozenset(),
            frozenset(self._conditional_mirror_pids),
        )
        cached = ctx.expand_state_cache.get(ckey)
        if cached is not None:
            return cached
        res = build_expand_state(
            ctx,
            self._get_tunnel_cache(ctx),
            horizon_T=eff_h,
            full_attack_horizon_mult=self.full_attack_horizon_mult,
            conditional_mirror_pids=self._conditional_mirror_pids,
            absorb_enemy_neutrals=absorb_enemy_neutrals,
            absorb_enemy_pids=absorb_enemy_pids,
        )
        ctx.expand_state_cache[ckey] = res
        return res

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
            Dict[
                Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
                Tuple[bool, float, int],
            ]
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
        commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None,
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
            commit_world=commit_world,
        )
        self._last_nash_pv_my_idxs = saved_nash_pv
        self.last_plan_stats = stats
        return plan_entries, cur

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        # Single-action-per-tick rule (Smith's Rule): once an expansion, rush-punish, or
        # abort-redirect has actually executed on this tick, stop proposing until the next tick!
        if ctx.planned_captures or ctx.expand_relayed_targets or self.name in ctx.acted_minds:
            return []
        t_start = time.perf_counter()
        self._sync_from_params(ctx)
        sim = ctx.sim
        horizon_T = self._effective_horizon(ctx)
        if sim.allow_redirect:
            en_float = sum(float(fl.ships) for fl in sim.fleets.values() if fl.owner == ctx.opp)
            margin = self.margin_r1 + self.en_float_margin_slope * min(100.0, en_float)
        else:
            en_float = 0.0
            margin = self.margin_r0

        tctx, root = self._build_state(ctx, horizon_T=horizon_T)
        en_commitments = _active_enemy_neutral_commitments(ctx) if sim.allow_redirect else []
        commit_cache: Dict[frozenset, Tuple[_TickExpandCtx, _ExpandState, float]] = {}

        def _get_commit_world(
            absorb_pids: Optional[Set[int]] = None,
        ) -> Tuple[_TickExpandCtx, _ExpandState, float]:
            if absorb_pids is None:
                sel = en_commitments
                key = frozenset(c[0] for c in sel)
            else:
                key = frozenset(absorb_pids)
                sel = [c for c in en_commitments if c[0] in key]
            cached = commit_cache.get(key)
            if cached is not None:
                return cached
            tc_c, rt_c = self._build_state(
                ctx,
                absorb_enemy_neutrals=bool(key),
                absorb_enemy_pids=set(key),
                horizon_T=horizon_T,
            )
            comm_fl = sum(c[2] for c in sel)
            en_fl_rem = max(0.0, en_float - comm_fl)
            m_c = self.margin_r1 + self.en_float_margin_slope * min(100.0, en_fl_rem)
            res = (tc_c, rt_c, m_c)
            commit_cache[key] = res
            return res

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
                get_commit_world=_get_commit_world,
                conditional_mirror_pids=self._conditional_mirror_pids,
                redir_fork_scale=self.redir_fork_scale,
                tunnel_bound_cushion=self.tunnel_bound_cushion,
            )
            if abort_res is not None:
                actions, stats = abort_res
                self.last_plan_stats = stats
                return actions

        # Phase 0 (Condition 3 — Rush Punish)
        # Under Redirects ON with active enemy neutral captures, verify a rush wins in BOTH worlds
        # (enemy redirects home AND enemy finishes capturing their neutrals).
        strict_commit_world = _get_commit_world() if (sim.allow_redirect and en_commitments) else None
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
                commit_world=strict_commit_world,
            )
            if rush_res is not None:
                action, stats = rush_res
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
        # Under Redirects ON with active enemy neutral captures, verify safety against BOTH the
        # feint world (enemy redirects back) AND the commit world (enemy completes their captures).
        strict_budget_ms = (0.65 * self.time_budget_ms) if (sim.allow_redirect and en_commitments) else self.time_budget_ms
        plan_entries, final_state = self.plan_expansion_sequence(
            ctx,
            tctx,
            root,
            horizon_T,
            margin,
            budget_ms_override=strict_budget_ms,
            commit_world=strict_commit_world,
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
                en_commitments=en_commitments,
                get_commit_world=_get_commit_world,
                plan_fn=self.plan_expansion_sequence,
                get_last_nash_pv=lambda: self._last_nash_pv_my_idxs,
                redir_fork_scale=self.redir_fork_scale,
                tunnel_bound_cushion=self.tunnel_bound_cushion,
            )
            self._last_nash_pv_my_idxs = new_nash_pv

        actions: List[Action] = []
        if not plan_entries:
            self.last_plan_stats["elapsed_ms"] = (time.perf_counter() - t_start) * 1000.0
            self.last_plan_stats["tunnel_stats"] = tctx.tunnel_cache.frame_stats()
        else:
            # Phase 4: Tunnel-routed multi-branch candidate emission + Nash-PV pre-staging
            actions = build_bundled_expand_action(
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

        # Phase 5 (Redirects ON): Fleet-redirect neutral capture for nearby idle floating fleets!
        if sim.allow_redirect:
            redir_acts = self._suggest_redirect_expands(ctx, actions)
            if redir_acts:
                actions.extend(redir_acts)

        return actions

    def _suggest_redirect_expands(self, ctx: HiveContext, existing_actions: List[Action]) -> List[Action]:
        """Single-type fleet-redirect neutral capture (Redirects ON) for nearby idle floating fleets."""
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        tau_pv = max(0.5, float(par.expand_prod_discount_tau_sec))
        idle_fleets = []
        for fl in sim.fleets.values():
            if fl.owner != ctx.player or fl.ships < 1.0 or fl.id in ctx.redirected_fleets:
                continue
            if fl.target in self._conditional_mirror_pids or fl.target in self._active_relays:
                continue
            cur_tp = sim.planets.get(fl.target)
            cur_tl = ctx.timelines.get(fl.target)
            if cur_tp is not None and cur_tl is not None:
                if cur_tp.owner == ctx.player and cur_tl.inc_enemy > 0.0:
                    continue
                if cur_tl.final_owner == ctx.player and cur_tp.owner != ctx.player:
                    continue
            idle_fleets.append(fl)
        if not idle_fleets:
            return []

        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        planned_tids = {a.target_id for a in existing_actions if a.target_id is not None}
        planned_reqs_by_target: Dict[int, Dict[int, float]] = {}
        for act in existing_actions:
            prbt = act.meta.get("planned_reqs_by_target")
            if isinstance(prbt, dict) and prbt:
                planned_reqs_by_target = prbt
                break
        out: List[Action] = []
        for target in sim.planets.values():
            if target.owner != 0 or target.production <= 0.0:
                continue
            if target.id in ctx.planned_captures or target.id in planned_tids:
                continue
            tl_t = ctx.timelines[target.id]
            if tl_t.final_owner == ctx.player:
                continue
            rem_fl_need = float(target.ships) + 1.0 - tl_t.inc_friendly - ctx.extra_inc_my.get(target.id, 0.0)
            if rem_fl_need <= 0.0:
                continue
            d_t_en = min((ctx.tunnels.raw_dist(target.id, ep.id) for ep in en_planets), default=0.0)
            best_fl_act = None
            for fl in idle_fleets:
                if fl.target == target.id or fl.ships < rem_fl_need:
                    continue
                eta_fl = fleet_calibrated_eta(fl, target, sim, include_turn=True)
                pv_fl = par.expand_pv_scale * discounted_future_prod(ctx, target.production, tau_pv, delay_sec=eta_fl)
                d_fl_en = min((fleet_direct_distance(fl, ep) for ep in en_planets), default=0.0)
                retreat_sec = max(0.0, (d_t_en - d_fl_en) / speed)
                prio_fl = (
                    par.expand_fleet_redir_bias
                    + pv_fl
                    - par.expand_cost_weight * rem_fl_need
                    - par.expand_fleet_retreat_weight * float(fl.ships) * retreat_sec
                )
                if best_fl_act is None or prio_fl > best_fl_act[0]:
                    best_fl_act = (prio_fl, eta_fl, fl)
            if best_fl_act is not None:
                prio_fl, eta_fl, fl = best_fl_act
                on_redir_exec = None
                if planned_reqs_by_target:
                    def _make_redir_cb(_tpid=target.id, _prbt=planned_reqs_by_target):
                        def _on_redir_executed(_exec_ctx: HiveContext) -> None:
                            done = set(_exec_ctx.planned_captures.keys()) | set(_exec_ctx.expand_relayed_targets)
                            done.add(_tpid)
                            for req_tpid, req_srcs in _prbt.items():
                                if req_tpid in done:
                                    continue
                                for spid, damt in req_srcs.items():
                                    if spid in _exec_ctx.live_ships and damt > 1e-4:
                                        _exec_ctx.expand_staging_reserved[spid] = min(
                                            _exec_ctx.live_ships[spid],
                                            _exec_ctx.expand_staging_reserved.get(spid, 0.0) + damt,
                                        )
                                        _exec_ctx.expand_staging_value[spid] = max(
                                            _exec_ctx.expand_staging_value.get(spid, 0.0), 25.0
                                        )
                        return _on_redir_executed
                    on_redir_exec = _make_redir_cb()
                out.append(
                    Action.make_redirect(
                        priority=prio_fl,
                        mind=self.name,
                        description=f"redir-expand fl#{fl.id} ({fl.ships:.0f}s) -> P{target.id} (eta={eta_fl:.1f}s)",
                        target_id=target.id,
                        fleet_ids=[fl.id],
                        tags=("expand", "redirect_expand"),
                        meta={"neutral_cost": rem_fl_need, "t_cap": eta_fl},
                        on_executed=on_redir_exec,
                    )
                )
        return out

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        """Protect planned captures and active planned-tunnel hub relay reserves from being drained."""
        if action.action_type == "pass":
            return None
        sim = ctx.sim
        par = ctx.params
        tau_pv = max(0.5, float(par.expand_prod_discount_tau_sec))
        delta = 0.0
        reasons: List[str] = []

        # 1. PV-scaled penalty for non-expand actions colliding with an already-planned capture
        if (
            action.target_id is not None
            and action.target_id in ctx.planned_captures
            and not action.has_tag("expand")
            and not action.has_tag("tunnel_redirect")
        ):
            tp = sim.planets.get(action.target_id)
            if tp is not None:
                tp_pv = max(5.0, discounted_future_prod(ctx, tp.production, tau_pv, delay_sec=0.0))
                delta -= par.expand_grade_planned_scale * tp_pv
                reasons.append("target already planned for capture")

        # 2. Soft staging reserve grading: penalize draining relay ships staged on an active hub
        if (
            action.action_type == "send"
            and ctx.expand_staging_reserved
            and not action.has_tag("expand")
            and not action.has_tag("defend")
            and not action.has_tag("evacuate")
        ):
            drain_pen = 0.0
            for leg in action.send_legs:
                st_res = ctx.expand_staging_reserved.get(leg.src_id, 0.0)
                if st_res <= 1e-4:
                    continue
                live_now = ctx.live_ships.get(leg.src_id, 0.0)
                free_s = max(0.0, live_now - st_res)
                excess = max(0.0, leg.desired_ships - free_s)
                if excess > 1e-4:
                    st_val = ctx.expand_staging_value.get(leg.src_id, 0.0)
                    drain_frac = min(1.0, excess / max(1.0, st_res))
                    drain_pen += par.expand_grade_staging_drain_scale * st_val * drain_frac
            if drain_pen > 1e-4:
                delta -= drain_pen
                reasons.append("drains expand staging save-up")

        # 3. Protect in-flight expansion, conditional-mirror, and active tunnel-relay fleets
        #    from being hijacked by non-defensive redirects (e.g., FloatMind float-retreat).
        if (
            action.action_type == "redirect"
            and action.fleet_ids
            and not action.has_tag("defend")
            and not action.has_tag("redir_defend")
            and not action.has_tag("expand_abort")
            and not action.has_tag("anti_snipe")
            and not action.has_tag("evacuate")
            and not action.has_tag("tunnel_redirect")
        ):
            hijack_pen = 0.0
            for fid in action.fleet_ids:
                fl = sim.fleets.get(fid)
                if fl is None or fl.owner != ctx.player:
                    continue
                tp_f = sim.planets.get(fl.target)
                if tp_f is None:
                    continue
                tl_f = ctx.timelines.get(tp_f.id)
                is_active_relay = tp_f.id in self._active_relays
                is_cond_mirror = tp_f.id in self._conditional_mirror_pids and tp_f.owner == 0
                is_uncaptured_expand = (
                    tp_f.owner == 0
                    and tl_f is not None
                    and tl_f.inc_enemy <= 1e-6
                    and tl_f.final_owner == ctx.player
                    and (tl_f.inc_friendly - float(fl.ships)) < float(tp_f.ships) + 0.5
                )
                if is_active_relay or is_cond_mirror or is_uncaptured_expand:
                    tp_pv = max(15.0, discounted_future_prod(ctx, tp_f.production, tau_pv, delay_sec=0.0))
                    hijack_pen += max(25.0, 1.2 * tp_pv)
            if hijack_pen > 1e-4:
                delta -= hijack_pen
                reasons.append("hijacks expand/relay fleet")

        if abs(delta) > 1e-4:
            return Opinion(delta=delta, mind=self.name, reason=", ".join(reasons))
        return None
