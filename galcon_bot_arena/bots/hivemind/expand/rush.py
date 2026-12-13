"""Standalone RushMind: all-out Full-Attack rush against a vulnerable enemy planet.

Extracted from ``MinimaxExpandMind`` (Phase 0 Condition 3) so neutral expansion
(``MinimaxExpandMind``) and offensive Full-Attack rushes (``RushMind``) are clean,
independent Minds that propose side-by-side and are weighed directly by graders
and ``MindWeightPolicy``.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set, Tuple

from ..core import Action, HiveContext, Mind, Opinion
from ..tunnels import TunnelCache, fleet_calibrated_eta
from .combat import _check_condition3_rush_punish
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
        # Active winning rush state for soft grading (no hard locks)
        self._active_rush_target: Optional[int] = None
        self._active_rush_via: Optional[int] = None
        self._active_rush_margin: float = 0.0

    def reset(self) -> None:
        if self._fallback_tcache is not None:
            self._fallback_tcache.clear()
        self._fallback_tcache = None
        self._fallback_geom_id = 0
        self.last_plan_stats = {}
        self._active_rush_target = None
        self._active_rush_via = None
        self._active_rush_margin = 0.0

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
        self._active_rush_target = None
        self._active_rush_via = None
        self._active_rush_margin = 0.0

    def _detect_active_rush(
        self,
        ctx: HiveContext,
        tctx: _TickExpandCtx,
        root: _ExpandState,
        strict_commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]],
    ) -> Optional[Tuple[int, float, Optional[int]]]:
        rush = _check_condition3_rush_punish(
            tctx,
            root,
            ctx.player,
            rush_win_margin=self.rush_win_margin,
            redir_fork_scale=self.redir_fork_scale,
        )
        if rush is None:
            return None
        en_idx, win_m, via_n_idx = rush
        if strict_commit_world is not None:
            tc_c, rt_c, _m_c = strict_commit_world
            rush_c = _check_condition3_rush_punish(
                tc_c,
                rt_c,
                ctx.player,
                rush_win_margin=self.rush_win_margin,
                redir_fork_scale=self.redir_fork_scale,
            )
            if rush_c is None:
                return None
            win_m = min(win_m, rush_c[1])
        en_pid = tctx.planet_ids[en_idx]
        via_pid = tctx.planet_ids[via_n_idx] if via_n_idx is not None else None
        return en_pid, win_m, via_pid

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
        if rush_res is not None:
            action, stats = rush_res
            self.last_plan_stats = stats
            self._active_rush_target = int(action.meta["rush_target_id"])
            via_raw = action.meta.get("rush_via_neutral_id")
            self._active_rush_via = int(via_raw) if via_raw is not None else None
            self._active_rush_margin = float(action.meta.get("rush_win_margin", 0.0))
            return [action]

        # Even if all owned planets currently have < 1 landed ship (empty between waves), still
        # record an active in-flight winning rush so grade_action() can vote against peeling
        # mid-flight rush waves off the target!
        active = self._detect_active_rush(ctx, tctx, root, strict_commit_world)
        if active is not None:
            self._active_rush_target, self._active_rush_margin, self._active_rush_via = active
        return []

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        """Softly vote against diverting ships off the entire tunnel path toward an active rush target.

        Pure physics-based ship-equivalent cost (no hard locks):
        - Covers BOTH redirects of fleets currently feeding the rush tunnel network (fleets heading
          to ``en_target``, its neutral tunnel hop, or any owned planet feeding into the tunnel)
          AND off-path planet sends not moving along the tunnel hop toward ``en_target``.
        - Forward-tunnel shortcuts that reach ``en_target`` faster (or sends along the tunnel hop
          toward ``en_target``) receive zero penalty.
        - Pulling ``S`` ships off the rush path costs ``S`` direct ships plus the 2x production
          swing on ``en_target`` while our economy replaces them:
          ``S * (1 + 2 * prod(E_T) / max(my_prod, prod(E_T)))``, plus the lost rush margin and
          ``0.5 * prod(E_T)`` if ``S`` exceeds our rush win margin and breaks the winning rush.
        - Emergency ``defend`` actions and non-rushing ticks (``_active_rush_target is None``)
          are never penalized.
        """
        if self._active_rush_target is None or action.action_type == "pass":
            return None
        if action.has_tag("defend"):
            return None
        sim = ctx.sim
        en_pid = self._active_rush_target
        en_p = sim.planets.get(en_pid)
        if en_p is None or en_p.owner != ctx.opp:
            return None

        rush_hop_dst = self._active_rush_via if self._active_rush_via is not None else en_pid
        rush_dsts = {en_pid, rush_hop_dst}
        if action.target_id in rush_dsts:
            return None

        en_prod = max(0.0, float(en_p.production))
        my_prod = max(en_prod, float(ctx.my_total_prod), 1.0)
        swing_mult = 1.0 + (2.0 * en_prod) / my_prod
        speed = max(1e-6, float(sim.fleet_speed))
        tick_dt = max(0.0, float(sim.tick_dt))
        cap_etas = ctx.planned_tunnel_cap_etas()
        t_plan = ctx.get_planned_tunnels() if ctx.tunnels is not None else None

        def _eta_to_rush_from_planet(pid: int, ships: float) -> float:
            if pid == en_pid:
                return 0.0
            if t_plan is None:
                p_cur = sim.planets.get(pid)
                if p_cur is None:
                    return 0.0
                dx = p_cur.x - en_p.x
                dy = p_cur.y - en_p.y
                return (dx * dx + dy * dy) ** 0.5 / speed
            if pid == rush_hop_dst:
                return t_plan.direct_dist_for_ships(pid, en_pid, max(1.0, ships)) / speed
            return t_plan.dist_for_ships(pid, en_pid, max(1.0, ships)) / speed

        pulled = 0.0
        if action.action_type == "redirect":
            if action.has_tag("tunnel_redirect") and action.meta.get("orig_target_id") in rush_dsts:
                return None
            new_tp = sim.planets.get(action.target_id) if action.target_id is not None else None
            for fid in action.fleet_ids:
                fl = sim.fleets.get(fid)
                if fl is None or fl.owner != ctx.player or fl.ships <= 1e-6:
                    continue
                cur_tp = sim.planets.get(fl.target)
                if cur_tp is None:
                    continue
                # Any fleet heading to the rush target/hop OR landing on an owned/planned-tunnel
                # planet feeds the Full-Attack tunnel network toward E.
                if cur_tp.id not in rush_dsts and cur_tp.owner != ctx.player and cur_tp.id not in cap_etas:
                    continue
                # Never penalize a forward-tunnel redirect to an owned or soon-captured planet that
                # reaches E faster!
                if new_tp is not None:
                    eta_to_new = fleet_calibrated_eta(fl, new_tp, sim, include_turn=True)
                    new_is_tunnel_ok = new_tp.owner == ctx.player or (
                        new_tp.owner == 0
                        and new_tp.id in cap_etas
                        and eta_to_new > cap_etas[new_tp.id] + tick_dt
                    )
                    if new_is_tunnel_ok:
                        t_before = fleet_calibrated_eta(fl, cur_tp, sim, include_turn=False) + _eta_to_rush_from_planet(
                            cur_tp.id, float(fl.ships)
                        )
                        t_after = eta_to_new + _eta_to_rush_from_planet(
                            new_tp.id, float(fl.ships)
                        )
                        if t_after <= t_before + 0.05:
                            continue
                pulled += float(fl.ships)
        elif action.action_type == "send" and action.target_id is not None:
            for lg in action.send_legs:
                hop = (
                    ctx.resolve_tunnel_hop(lg.src_id, rush_hop_dst, lg.desired_ships)
                    if ctx.tunnels is not None
                    else rush_hop_dst
                )
                if action.target_id == hop:
                    continue
                live_av = float(ctx.live_ships.get(lg.src_id, lg.desired_ships))
                pulled += min(float(lg.desired_ships), max(0.0, live_av))

        if pulled <= 1e-6:
            return None
        pen = pulled * swing_mult
        if pulled >= self._active_rush_margin:
            pen += max(0.0, self._active_rush_margin) + 0.5 * en_prod
        return Opinion(
            delta=-pen,
            mind=self.name,
            reason=f"diverts {pulled:.0f}s off rush path to P{en_pid}",
        )
