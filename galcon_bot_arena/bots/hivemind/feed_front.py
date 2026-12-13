"""Tunnel-network, pinned-front, Full-Attack-guided FeedFrontMind for HiveMind.

Architecture:
1. **Tunnel-feed network partitioning (both sides):**
   - Identifies friendly fronts ``F`` (owned + planned-capture neutrals) and enemy fronts ``E``
     via cached ``MapTunnels`` snapshots.
   - Assigns each friendly back planet ``S`` to the default feed network of the friendly front
     ``F`` lying on ``S``'s tunnel chain toward ``S``'s nearest enemy front (by tunnel distance).
     Does the exact symmetric partition for enemy back planets -> enemy fronts.
   - Off-angle corner fronts (e.g. P6) naturally have empty default feed networks and are never
     fed unless a real tactical need arises.
2. **Many-to-many front-to-front pairing & 1 Full-Attack per front:**
   - Pairs fronts via nearest-neighbor bipartite adjacency (with 1.15x equilateral tie margin)
     across arbitrary topologies (1:1, 2:1, 1:2, 2:2, 1:3, 2:3, M:N).
   - Runs 1 theater-scoped Full-Attack on each friendly front ``F`` and enemy front ``E``
     (identical to global Full-Attack on 1:1 / 2:1 / 1:2 / 1:3, while preventing distant pinned
     enemy flanks from cloning across separate theaters on 2:2 / 2:3).
   - Evaluates each Full-Attack timeline using a smooth, time-discounted ship+production integral
     that rewards BOTH flipping ownership AND buying extra hold time (zero hard cutoffs).
3. **One candidate per ``(back planet S, candidate front F)`` pair:**
   - **Baseline shuttle:** proportional to ``spare_ships(S) * (eta_tunnel(S, enemy_CoP) / ref) ** alpha``
     (tunable ``alpha``, default ``1.0``), so deep rear ships launch eagerly while near-center back
     planets preserve optionality — with zero penalty on short multi-hop tunnel steps.
   - **Additive tactical urgency (balance weaknesses first, then push advantage):**
     symmetric counterfactual ``ΔV_def(S -> F)`` and ``ΔV_off(S -> F)`` routed physically through
     ``F`` at exact flight time, plus a smooth weakest-front & zero-leakage relative-detour
     tiebreaker when margins are steady.
   - Multi-round live refresh: recomputes front state whenever Round 0 queues a send/redirect so
     multiple back planets (or multi-weak-front rescue splits) immediately balance across fronts
     within the same tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import PRODUCTION_DIVISOR, Planet

from .core import Action, HiveContext, Mind, Opinion, SendLeg, exact_send_percent, ships_for_send_percent
from .future import FullAttackResult, ShipReservations, simulate_full_attack
from .tunnels import MapTunnels, fleet_calibrated_eta


def _score_fa_timeline(fa: FullAttackResult, prod: float, tau_sec: float) -> float:
    """Smooth time-discounted ship+production value of a Full-Attack timeline on target ``T``.

    Positive values favor ``player``; captures:
    1. Ownership flips & hold-time production swings (every 0.5s we hold ``T`` instead of the
       opponent swings ``+2 * prod_rate * 0.5`` ships, discounted by ``exp(-t / tau_sec)``).
    2. Concave minimum-margin safety buffer (``12 * tanh(min_m / 25)``): genuinely rewards lifting
       a thin ``+10s`` margin up to ``+35s`` while tapering smoothly to ~0 on already-fortress
       (``+60s``) or hopelessly-doomed (``-80s``) fronts.
    3. Discounted terminal ship margin.
    """
    prod_rate = max(0.0, float(prod)) / float(PRODUCTION_DIVISOR)
    tau = max(0.5, float(tau_sec))
    min_m = min(float(fa.net_ships), float(fa.min_net_ships))
    if not fa.owns_at_end and min_m > 0.0:
        min_m = -abs(float(fa.net_ships))
    margin_term = 12.0 * math.tanh(min_m / 25.0)
    tl = fa.timeline_05s
    if not tl:
        sgn = 1.0 if fa.owns_at_end else -1.0
        return sgn * prod_rate * tau + margin_term + 20.0 * math.tanh(float(fa.net_ships) / 20.0)
    dt = 0.5
    val = 0.0
    for idx, signed_sh in enumerate(tl):
        t_k = idx * dt
        w = math.exp(-t_k / tau)
        sgn = math.tanh(float(signed_sh) / 2.5)
        val += w * sgn * (prod_rate * dt)
    t_end = (len(tl) - 1) * dt
    end_term = math.exp(-t_end / tau) * (20.0 * math.tanh(float(fa.net_ships) / 20.0))
    return val + margin_term + end_term


@dataclass
class _FrontNetworkState:
    """Cached per-round front-network topology, default feed basins, and theater Full-Attacks."""

    cache_key: Tuple[int, int, int, int]
    t_view: MapTunnels
    t_en: MapTunnels
    friendly_planned: Set[int]
    planned_cap_dists: Dict[int, float]
    front_planets: List[Planet]
    front_ids: Set[int]
    enemy_fronts: List[Planet]
    enemy_front_ids: Set[int]
    my_default_front: Dict[int, int] = field(default_factory=dict)
    my_feed_network: Dict[int, List[int]] = field(default_factory=dict)
    en_default_front: Dict[int, int] = field(default_factory=dict)
    en_feed_network: Dict[int, List[int]] = field(default_factory=dict)
    paired_enemies: Dict[int, Set[int]] = field(default_factory=dict)
    paired_friendlies: Dict[int, Set[int]] = field(default_factory=dict)
    theater_excl_def: Dict[int, Set[int]] = field(default_factory=dict)
    theater_excl_off: Dict[int, Set[int]] = field(default_factory=dict)
    theater_en_scale_def: Dict[int, Dict[int, float]] = field(default_factory=dict)
    fa_def: Dict[int, FullAttackResult] = field(default_factory=dict)
    fa_off: Dict[int, FullAttackResult] = field(default_factory=dict)
    def_val: Dict[int, float] = field(default_factory=dict)
    off_val: Dict[int, float] = field(default_factory=dict)
    def_margin: Dict[int, float] = field(default_factory=dict)
    unpinned_surplus: Dict[int, float] = field(default_factory=dict)
    is_one_vs_one: bool = False


def _trace_default_front(
    src_id: int,
    target_enemy_id: int,
    tunnels: MapTunnels,
    front_ids: Set[int],
    owner_ok: Set[int],
    front_planets: Sequence[Planet],
) -> Optional[int]:
    """Walk ``src_id``'s tunnel chain toward ``target_enemy_id`` to find its default front."""
    cur = src_id
    visited: Set[int] = {cur}
    for _ in range(len(owner_ok) + 4):
        if cur in front_ids:
            return cur
        nxt = tunnels.alias_id(cur, target_enemy_id)
        if nxt == cur or nxt in visited or nxt == target_enemy_id:
            break
        if nxt not in front_ids and nxt not in owner_ok:
            break
        visited.add(nxt)
        cur = nxt
    if cur in front_ids:
        return cur
    # Fallback: front minimizing tunnel path src -> f -> target_enemy
    best_f: Optional[int] = None
    best_d = float("inf")
    for fp in front_planets:
        d = tunnels.dist(src_id, fp.id) + tunnels.dist(fp.id, target_enemy_id)
        if d < best_d:
            best_d = d
            best_f = fp.id
    return best_f


class FeedFrontMind(Mind):
    """Hybrid Mind: tunnel-network, pinned-front, Full-Attack-guided forward ship shuttling.

    - ``prepare`` / ``refresh_fronts`` builds the tunnel-feed network partition, front-to-front
      pairing, theater Full-Attacks, ``ctx.front_ids``, ``ctx.enemy_front_ids``, ``ctx.front_weights``,
      and ``ctx.forward_targets``.
    - ``suggest_actions`` emits one Action per ``(rear planet S, candidate front F)`` pair
      (prioritized by ``spare_ships * eta_tunnel(S, enemy_CoP)^alpha + tactical_FA_gain``),
      plus unpinned-front rescue rebalancing, threat-cluster distribution, and rear-skipping
      forward redirects.
    - ``augment_candidates`` proposes combine-only forward-shuttling companions onto truly
      forward neutral captures while respecting multi-tick deferred expansion reserves.
    - ``grade_action`` softly rewards reinforcing active fronts and extending our main front.
    """

    name = "FeedFront"

    def __init__(self) -> None:
        self._front_net_ships: Dict[int, float] = {}
        self._rear_dest_front: Dict[int, int] = {}
        self._net_state: Optional[_FrontNetworkState] = None

    def _state_cache_key(self, ctx: HiveContext) -> Tuple[int, int, int, int]:
        return (
            int(ctx.sim.tick),
            len(ctx.pending_sends),
            len(ctx.planned_captures),
            len(ctx.redirected_fleets),
        )

    def _get_enemy_tunnels(self, ctx: HiveContext, t_view: MapTunnels) -> MapTunnels:
        if ctx.en_tunnels is not None:
            return ctx.en_tunnels
        en_ids = [p.id for p in ctx.sim.planets.values() if p.owner == ctx.opp]
        if ctx.tunnel_cache is not None:
            return ctx.tunnel_cache.get(en_ids)
        return MapTunnels(t_view.geom, en_ids)

    def _run_theater_fa(
        self,
        ctx: HiveContext,
        net: _FrontNetworkState,
        target_id: int,
        *,
        exclude_ids: Optional[Set[int]] = None,
        ships_override: Optional[Dict[int, float]] = None,
        pending_sends: Optional[Sequence[Tuple[int, int, float]]] = None,
        route_pending_via_dst: bool = False,
        en_force_scale: Optional[Dict[int, float]] = None,
    ) -> FullAttackResult:
        sim = ctx.sim
        if (
            not exclude_ids
            and ships_override is None
            and pending_sends is None
            and not route_pending_via_dst
            and not net.planned_cap_dists
            and not en_force_scale
        ):
            return ctx.get_full_attack(target_id)
        merged_plans = dict(ctx.planned_captures)
        for pid, d_cap in net.planned_cap_dists.items():
            if pid not in merged_plans or d_cap < merged_plans[pid]:
                merged_plans[pid] = d_cap
        sh_ov = dict(ships_override) if ships_override is not None else dict(ctx.live_ships)
        if en_force_scale:
            for epid, frac in en_force_scale.items():
                ep = sim.planets.get(epid)
                if ep is not None and ep.owner == ctx.opp:
                    base_sh = float(sh_ov.get(epid, ep.ships))
                    sh_ov[epid] = base_sh * float(frac)
        return simulate_full_attack(
            sim,
            ctx.tunnels,
            ctx.player,
            target_id,
            reservations=ctx.reservations,
            planned_captures=merged_plans,
            allow_enemy_redirect=sim.allow_redirect,
            planet_ships_override=sh_ov,
            pending_sends=pending_sends if pending_sends is not None else ctx.pending_sends,
            my_tunnels=net.t_view,
            en_tunnels=net.t_en,
            exclude_planet_ids=exclude_ids if exclude_ids else None,
            route_pending_via_dst=route_pending_via_dst,
            planet_prod_scale=en_force_scale if en_force_scale else None,
        )

    def _build_front_network(self, ctx: HiveContext) -> _FrontNetworkState:
        sim = ctx.sim
        par = ctx.params
        key = self._state_cache_key(ctx)
        t_view = ctx.get_planned_tunnels()
        t_en = self._get_enemy_tunnels(ctx, t_view)
        cap_etas = ctx.planned_tunnel_cap_etas()
        speed = max(1e-6, float(sim.fleet_speed))
        friendly_planned = {pid for pid, p in sim.planets.items() if p.owner == 0 and pid in cap_etas}
        planned_cap_dists = {pid: cap_etas[pid] * speed for pid in friendly_planned}

        front_planets = list(t_view.front_planets(sim, ctx.player, friendly_planned))
        front_id_set = {p.id for p in front_planets}

        # Any owned planet actively threatened by enemy fleets is a live defensive front.
        en_fleets_all = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in front_id_set:
                continue
            tl = ctx.timelines.get(p.id)
            inc_e = tl.inc_enemy if tl is not None else 0.0
            rd_def = ctx.redir_def_deficit.get(p.id, 0.0)
            rd_tgt = ctx.redir_def_target.get(p.id, 0.0)
            near_en_fl = (
                rd_tgt >= 1.0
                and en_fleets_all
                and any(
                    fleet_calibrated_eta(fl, p, sim, include_turn=(fl.target != p.id)) <= 3.0
                    for fl in en_fleets_all
                )
            )
            if inc_e > 1e-3 or rd_def >= 1.0 or near_en_fl:
                front_planets.append(p)
                front_id_set.add(p.id)

        enemy_fronts = list(t_en.front_planets(sim, ctx.opp))
        enemy_front_ids = {p.id for p in enemy_fronts}

        net = _FrontNetworkState(
            cache_key=key,
            t_view=t_view,
            t_en=t_en,
            friendly_planned=friendly_planned,
            planned_cap_dists=planned_cap_dists,
            front_planets=front_planets,
            front_ids=front_id_set,
            enemy_fronts=enemy_fronts,
            enemy_front_ids=enemy_front_ids,
            is_one_vs_one=(len(front_planets) == 1 and len(enemy_fronts) == 1),
        )
        if not front_planets or not enemy_fronts:
            return net

        # 1. Default feed network partition (both friendly and enemy sides)
        for fp in front_planets:
            net.my_feed_network[fp.id] = []
        for ep in enemy_fronts:
            net.en_feed_network[ep.id] = []

        my_owned_ids = {p.id for p in sim.planets.values() if p.owner == ctx.player} | friendly_planned
        en_owned_ids = {p.id for p in sim.planets.values() if p.owner == ctx.opp}

        for p in sim.planets.values():
            if p.owner == ctx.player and p.id not in front_id_set:
                e_near = min(enemy_fronts, key=lambda ep: t_view.dist(p.id, ep.id))
                df = _trace_default_front(p.id, e_near.id, t_view, front_id_set, my_owned_ids, front_planets)
                if df is not None:
                    net.my_default_front[p.id] = df
                    net.my_feed_network[df].append(p.id)
            elif p.owner == ctx.opp and p.id not in enemy_front_ids:
                f_near = min(front_planets, key=lambda fp: t_en.dist(p.id, fp.id))
                de = _trace_default_front(p.id, f_near.id, t_en, enemy_front_ids, en_owned_ids, enemy_fronts)
                if de is not None:
                    net.en_default_front[p.id] = de
                    net.en_feed_network[de].append(p.id)

        # 2. Many-to-many front-to-front pairing (nearest-neighbor bipartite + 1.15x equilateral tie)
        for fp in front_planets:
            net.paired_enemies[fp.id] = set()
        for ep in enemy_fronts:
            net.paired_friendlies[ep.id] = set()

        for fp in front_planets:
            dists = [(t_view.dist(fp.id, ep.id), ep.id) for ep in enemy_fronts]
            d_min = min(d for d, _ in dists)
            for d, eid in dists:
                if d <= d_min * 1.15 + 1e-3:
                    net.paired_enemies[fp.id].add(eid)
                    net.paired_friendlies[eid].add(fp.id)

        for ep in enemy_fronts:
            dists = [(t_en.dist(ep.id, fp.id), fp.id) for fp in front_planets]
            d_min = min(d for d, _ in dists)
            for d, fid in dists:
                if d <= d_min * 1.15 + 1e-3:
                    net.paired_enemies[fid].add(ep.id)
                    net.paired_friendlies[ep.id].add(fid)

        # 3. Bipartite connected-component theaters & 1 Full-Attack per front
        #    Fronts sharing paired enemies belong to the SAME theater (e.g. 2:1 {F1,F2}<->{E1}:
        #    F2 properly reinforces F1 at true flight time), while separate flanks (e.g. 2:2 North
        #    vs South) stay isolated so distant pinned enemies never clone across unrelated theaters!
        all_my_active = {p.id for p in sim.planets.values() if p.owner == ctx.player} | friendly_planned
        all_en_active = {p.id for p in sim.planets.values() if p.owner == ctx.opp}
        tau_h = max(1.0, float(par.feed_hold_discount_tau_sec))

        comp_my_by_f: Dict[int, Set[int]] = {}
        comp_en_by_f: Dict[int, Set[int]] = {}
        comp_my_by_e: Dict[int, Set[int]] = {}
        comp_en_by_e: Dict[int, Set[int]] = {}
        visited_f: Set[int] = set()
        for fp in front_planets:
            if fp.id in visited_f:
                continue
            cf: Set[int] = set()
            ce: Set[int] = set()
            qf = [fp.id]
            visited_f.add(fp.id)
            while qf:
                cur_f = qf.pop()
                cf.add(cur_f)
                for eid in net.paired_enemies.get(cur_f, ()):
                    if eid not in ce:
                        ce.add(eid)
                        for nxt_f in net.paired_friendlies.get(eid, ()):
                            if nxt_f not in visited_f:
                                visited_f.add(nxt_f)
                                qf.append(nxt_f)
            my_comp: Set[int] = set(cf)
            for fid_c in cf:
                my_comp.update(net.my_feed_network.get(fid_c, ()))
            en_comp: Set[int] = set(ce)
            for eid_c in ce:
                en_comp.update(net.en_feed_network.get(eid_c, ()))
            for fid_c in cf:
                comp_my_by_f[fid_c] = my_comp
                comp_en_by_f[fid_c] = en_comp
            for eid_c in ce:
                comp_my_by_e[eid_c] = my_comp
                comp_en_by_e[eid_c] = en_comp

        # Precompute inverse-distance allocation shares for enemy fronts shared across 2+ friendly fronts
        # (enemy ships can only be in one place at once, so a shared middle enemy front splits its
        # threat across its paired friendly fronts inversely proportional to tunnel distance).
        en_alloc_to_f: Dict[Tuple[int, int], float] = {}
        for eid, pf_set in net.paired_friendlies.items():
            if len(pf_set) <= 1:
                for fid_p in pf_set:
                    en_alloc_to_f[(eid, fid_p)] = 1.0
            else:
                inv_d = {fid_p: 1.0 / max(1.0, float(t_en.dist(eid, fid_p))) for fid_p in pf_set}
                inv_sum = sum(inv_d.values())
                for fid_p, w_val in inv_d.items():
                    en_alloc_to_f[(eid, fid_p)] = (w_val / inv_sum) if inv_sum > 1e-9 else (1.0 / len(pf_set))

        for fp in front_planets:
            fid = fp.id
            en_scale: Dict[int, float] = {}
            if net.is_one_vs_one:
                excl_def: Set[int] = set()
            else:
                # Each front's local defense FA counts `fid` + its theater's rear planets + in-flight
                # fleets heading to `fid`, EXCLUDING sibling friendly fronts (pinned guarding their
                # own front, along with in-flight fleets committed to them) and EXCLUDING enemy
                # fronts not paired with `fid`. Shared enemy fronts (and their feed networks) are
                # allocated inversely by distance so enemy ships are never cloned across sibling fronts.
                my_in_theater = comp_my_by_f.get(fid, all_my_active) - (net.front_ids - {fid})
                paired_e = net.paired_enemies.get(fid)
                if paired_e:
                    en_in_theater: Set[int] = set(paired_e)
                    for eid_p in paired_e:
                        share = en_alloc_to_f.get((eid_p, fid), 1.0)
                        if share < 0.9999:
                            en_scale[eid_p] = share
                        for er_id in net.en_feed_network.get(eid_p, ()):
                            en_in_theater.add(er_id)
                            if share < 0.9999:
                                en_scale[er_id] = share
                else:
                    en_in_theater = comp_en_by_f.get(fid, all_en_active)
                excl_def = (all_my_active - my_in_theater) | (all_en_active - en_in_theater)
            net.theater_excl_def[fid] = excl_def
            net.theater_en_scale_def[fid] = en_scale
            fa_d = self._run_theater_fa(
                ctx,
                net,
                fid,
                exclude_ids=excl_def,
                route_pending_via_dst=bool(ctx.pending_sends),
                en_force_scale=en_scale,
            )
            net.fa_def[fid] = fa_d
            net.def_val[fid] = _score_fa_timeline(fa_d, fp.production, tau_h)
            margin_d = min(float(fa_d.net_ships), float(fa_d.min_net_ships))
            if not fa_d.owns_at_end and margin_d > 0.0:
                margin_d = -abs(float(fa_d.net_ships))
            net.def_margin[fid] = margin_d
            if fp.owner == ctx.player and margin_d > 0.0:
                net.unpinned_surplus[fid] = max(0.0, min(ctx.surplus_ships(fid), margin_d))
            else:
                net.unpinned_surplus[fid] = 0.0

        if not net.is_one_vs_one:
            for ep in enemy_fronts:
                eid = ep.id
                my_in_off = comp_my_by_e.get(eid, all_my_active)
                en_in_off = comp_en_by_e.get(eid, all_en_active)
                excl_off = (all_my_active - my_in_off) | (all_en_active - en_in_off)
                net.theater_excl_off[eid] = excl_off
                fa_o = self._run_theater_fa(
                    ctx, net, eid, exclude_ids=excl_off, route_pending_via_dst=bool(ctx.pending_sends)
                )
                net.fa_off[eid] = fa_o
                net.off_val[eid] = _score_fa_timeline(fa_o, ep.production, tau_h)

        return net

    def _ensure_network(self, ctx: HiveContext) -> _FrontNetworkState:
        key = self._state_cache_key(ctx)
        if self._net_state is None or self._net_state.cache_key != key:
            self._net_state = self._build_front_network(ctx)
            self._sync_ctx_from_network(ctx, self._net_state)
        return self._net_state

    def _sync_ctx_from_network(self, ctx: HiveContext, net: _FrontNetworkState) -> None:
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        ctx.front_ids = set(net.front_ids)
        ctx.enemy_front_ids = set(net.enemy_front_ids)
        ctx.front_weights.clear()
        ctx.forward_targets.clear()
        self._front_net_ships.clear()
        self._rear_dest_front.clear()

        if not net.front_planets:
            return

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        enemy_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        tau_e = max(0.25, float(par.feed_fw_enemy_eta_tau_sec))
        t_view = net.t_view

        raw_weights: Dict[int, float] = {}
        for fp in net.front_planets:
            fa_d = net.fa_def.get(fp.id)
            net_sh = float(fa_d.net_ships) if fa_d is not None else float(ctx.get_full_attack(fp.id).net_ships)
            self._front_net_ships[fp.id] = net_sh
            tl_fp = ctx.timelines.get(fp.id)
            local_gar = (
                ctx.live_ships.get(fp.id, 0.0)
                + (tl_fp.inc_friendly if tl_fp is not None else 0.0)
                + ctx.extra_inc_my.get(fp.id, 0.0)
            )
            local_def = max(
                tl_fp.max_deficit if tl_fp is not None else 0.0,
                ctx.redir_def_deficit.get(fp.id, 0.0),
            )
            def_m = net.def_margin.get(fp.id, net_sh)
            w = (
                par.feed_fw_prod_weight * (float(fp.production) * prod_rate)
                + par.feed_fw_deficit_weight * (max(0.0, -def_m) + local_def)
                - par.feed_fw_surplus_weight * (max(0.0, def_m) + local_gar)
            )
            for ep in enemy_planets:
                eta_ep = t_view.dist(ep.id, fp.id) / speed
                w += (
                    par.feed_fw_enemy_ship_weight * float(ep.ships)
                    + par.feed_fw_enemy_prod_weight * (float(ep.production) * prod_rate)
                ) * math.exp(-eta_ep / tau_e)
            for fl in enemy_fleets:
                eta_fl = fleet_calibrated_eta(fl, fp, sim, include_turn=True)
                w += par.feed_fw_enemy_fleet_weight * float(fl.ships) * math.exp(-eta_fl / tau_e)
            raw_weights[fp.id] = w

        min_w = min(raw_weights.values(), default=0.0)
        shift = (1.0 - min_w) if min_w < 1.0 else 0.0
        for pid, w in raw_weights.items():
            ctx.front_weights[pid] = w + shift

        # Default forward_targets from tunnel-feed network (refined in suggest_actions if tactical need shifts)
        for sid, df_id in net.my_default_front.items():
            alias = t_view.alias_id(sid, df_id)
            alias_p = sim.planets.get(alias)
            if alias == sid or alias_p is None or (alias_p.owner != ctx.player and alias != df_id and alias not in net.friendly_planned):
                alias = df_id
            ctx.forward_targets[sid] = alias
            self._rear_dest_front[sid] = df_id

    def prepare(self, ctx: HiveContext) -> None:
        self._net_state = None
        self.refresh_fronts(ctx)

    def refresh_fronts(self, ctx: HiveContext) -> None:
        self._net_state = self._build_front_network(ctx)
        self._sync_ctx_from_network(ctx, self._net_state)

    def _enemy_cop_tunnel_eta(self, src_id: int, t_view: MapTunnels, enemy_planets: Sequence[Planet], speed: float) -> float:
        """Production-weighted average tunnel ETA (s) from ``src_id`` to all enemy planets."""
        w_sum = 0.0
        d_sum = 0.0
        for ep in enemy_planets:
            w = max(1.0, float(ep.production))
            w_sum += w
            d_sum += w * (t_view.dist(src_id, ep.id) / speed)
        return (d_sum / w_sum) if w_sum > 1e-6 else 0.0

    def _marginal_tactical_value(
        self,
        ctx: HiveContext,
        net: _FrontNetworkState,
        src_id: int,
        front_id: int,
        send_amt: float,
        base_def_no_src_cache: Dict[Tuple[int, int], Tuple[float, float]],
        base_off_no_src_cache: Dict[Tuple[int, int], float],
    ) -> Tuple[float, float, float]:
        """Compute symmetric counterfactual ``(dv_def, dv_off, def_margin_without_src)`` of sending
        ``send_amt`` from ``src_id`` to ``front_id``.

        Compares:
        - Baseline WITHOUT ``src_id``'s ``send_amt`` ships (withheld from ``src_id``)
        - Counterfactual WITH ``pending_send (src_id -> front_id, send_amt)`` physically routed
          via ``front_id`` at exact calibrated flight time!
        """
        sim = ctx.sim
        par = ctx.params
        tau_h = max(1.0, float(par.feed_hold_discount_tau_sec))
        fp = sim.planets[front_id]

        # Build ships override with `src_id`'s spare ships withheld
        ov_wo = dict(ctx.live_ships)
        ov_wo[src_id] = max(0.0, float(ctx.live_ships.get(src_id, 0.0)) - send_amt)
        pending_with = list(ctx.pending_sends) + [(src_id, front_id, send_amt)]

        # 1. Defense Full-Attack on `front_id`
        excl_def = net.theater_excl_def.get(front_id, set())
        en_scale_def = net.theater_en_scale_def.get(front_id)
        k_def = (src_id, front_id)
        if k_def in base_def_no_src_cache:
            v_def_wo, def_m_wo = base_def_no_src_cache[k_def]
        else:
            if src_id in excl_def:
                v_def_wo = net.def_val[front_id]
                def_m_wo = net.def_margin[front_id]
            else:
                fa_wo = self._run_theater_fa(
                    ctx,
                    net,
                    front_id,
                    exclude_ids=excl_def,
                    ships_override=ov_wo,
                    route_pending_via_dst=bool(ctx.pending_sends),
                    en_force_scale=en_scale_def,
                )
                v_def_wo = _score_fa_timeline(fa_wo, fp.production, tau_h)
                def_m_wo = min(float(fa_wo.net_ships), float(fa_wo.min_net_ships))
                if not fa_wo.owns_at_end and def_m_wo > 0.0:
                    def_m_wo = -abs(float(fa_wo.net_ships))
            base_def_no_src_cache[k_def] = (v_def_wo, def_m_wo)

        # For proactive staging onto a currently-owned front (no imminent incoming enemy fleet),
        # evaluate defense with `send_amt` stationed ON `front_id` so thin front margins (e.g. +12s
        # vs +40s) get full credit for being fortified ahead of a future enemy attack; for
        # planned-capture neutrals or active enemy waves, route at exact flight time via pending_with.
        tl_fp = ctx.timelines.get(front_id)
        has_inc_enemy = tl_fp is not None and tl_fp.inc_enemy > 1e-3
        if fp.owner == ctx.player and not has_inc_enemy:
            ov_staged = dict(ov_wo)
            ov_staged[front_id] = float(ov_wo.get(front_id, fp.ships)) + send_amt
            fa_def_w = self._run_theater_fa(
                ctx,
                net,
                front_id,
                exclude_ids=excl_def,
                ships_override=ov_staged,
                route_pending_via_dst=bool(ctx.pending_sends),
                en_force_scale=en_scale_def,
            )
        else:
            fa_def_w = self._run_theater_fa(
                ctx,
                net,
                front_id,
                exclude_ids=excl_def,
                ships_override=ov_wo,
                pending_sends=pending_with,
                route_pending_via_dst=True,
                en_force_scale=en_scale_def,
            )
        v_def_w = _score_fa_timeline(fa_def_w, fp.production, tau_h)
        dv_def = max(0.0, v_def_w - v_def_wo)

        # 2. Offense Full-Attack on paired enemy front(s) `E` of `front_id`
        best_dv_off = 0.0
        for eid in net.paired_enemies.get(front_id, ()):
            ep = sim.planets.get(eid)
            if ep is None or ep.owner != ctx.opp:
                continue
            excl_off = net.theater_excl_off.get(eid, set())
            k_off = (src_id, eid)
            if k_off in base_off_no_src_cache:
                v_off_wo = base_off_no_src_cache[k_off]
            else:
                if src_id in excl_off:
                    v_off_wo = net.off_val.get(eid, 0.0)
                else:
                    fa_o_wo = self._run_theater_fa(
                        ctx,
                        net,
                        eid,
                        exclude_ids=excl_off,
                        ships_override=ov_wo,
                        route_pending_via_dst=bool(ctx.pending_sends),
                    )
                    v_off_wo = _score_fa_timeline(fa_o_wo, ep.production, tau_h)
                base_off_no_src_cache[k_off] = v_off_wo

            fa_o_w = self._run_theater_fa(
                ctx,
                net,
                eid,
                exclude_ids=excl_off,
                ships_override=ov_wo,
                pending_sends=pending_with,
                route_pending_via_dst=True,
            )
            v_off_w = _score_fa_timeline(fa_o_w, ep.production, tau_h)
            dv_o = max(0.0, v_off_w - v_off_wo)
            if dv_o > best_dv_off:
                best_dv_off = dv_o

        return dv_def, best_dv_off, def_m_wo

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        net = self._ensure_network(ctx)
        if not net.front_planets or not net.enemy_fronts:
            return []

        speed = max(1e-6, float(sim.fleet_speed))
        t_view = net.t_view
        max_fw = max(ctx.front_weights.values(), default=1.0)
        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not enemy_planets:
            return []

        cop_exp = float(par.feed_cop_dist_exp)
        cop_ref = max(0.5, float(par.feed_cop_ref_sec))
        w_shuttle = float(par.feed_shuttle_ship_weight)
        w_def = float(par.feed_tactical_def_weight)
        w_off = float(par.feed_tactical_off_weight)
        w_weak_tb = float(par.feed_weak_tiebreak_weight)
        w_detour = float(par.feed_detour_penalty)

        weak_front_ids = [fp.id for fp in net.front_planets if net.def_margin.get(fp.id, 0.0) < -0.5]
        actions: List[Action] = []

        # Per-round caches for "without S" baseline evaluations
        base_def_no_src: Dict[Tuple[int, int], Tuple[float, float]] = {}
        base_off_no_src: Dict[Tuple[int, int], float] = {}

        # ------------------------------------------------------------------
        # 1. Rear-to-front tunnel feeds: ONE candidate per (source S, front F)
        # ------------------------------------------------------------------
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in net.front_ids:
                continue
            avail = ctx.surplus_ships(p.id)
            if avail < 1.0:
                continue

            live_s = float(ctx.live_ships.get(p.id, 0.0))
            keep = float(ctx.soft_reserved(p.id))
            if keep > 1e-6:
                _pct, safe_sent = exact_send_percent(live_s, avail, keep)
                if safe_sent < 1.0 - 1e-6:
                    continue
                full_spare = max(1.0, safe_sent - 1e-4) if safe_sent < live_s - 1e-6 else safe_sent
            else:
                full_spare = avail

            # Tunnel ETA from S to enemy CoP: deeper backline planets get higher baseline urgency!
            eta_cop = self._enemy_cop_tunnel_eta(p.id, t_view, enemy_planets, speed)
            dist_factor = (max(0.25, eta_cop) / cop_ref) ** cop_exp

            def _is_doomed_before_arrival(src_id: int, fp_obj: Planet, sh_amt: float) -> bool:
                if fp_obj.owner != ctx.player or fp_obj.id not in ctx.defended_need_remaining:
                    return False
                tl_f = ctx.timelines.get(fp_obj.id)
                if tl_f is None or not tl_f.will_flip_to_enemy or not math.isfinite(tl_f.first_loss_eta):
                    return False
                eta_f = t_view.dist_for_ships(src_id, fp_obj.id, sh_amt) / speed
                return eta_f > tl_f.first_loss_eta

            # Fast path for 1-vs-1: no multi-front choice needed, just shuttle spare ships forward!
            if net.is_one_vs_one:
                fp = net.front_planets[0]
                if _is_doomed_before_arrival(p.id, fp, full_spare):
                    continue
                hop_id = self._resolve_hop(ctx, t_view, net, p.id, fp.id, full_spare)
                def_m = net.def_margin.get(fp.id, 0.0)
                tact_boost = w_weak_tb * max(0.0, -math.tanh(def_m / 25.0))
                prio = par.feed_base_bias + w_shuttle * full_spare * dist_factor + tact_boost
                ctx.forward_targets[p.id] = hop_id
                self._rear_dest_front[p.id] = fp.id
                actions.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=f"feed P{p.id}->P{hop_id} (for P{fp.id}, {full_spare:.0f}s | base={prio-tact_boost:.1f} weak={tact_boost:+.1f} cop={eta_cop:.1f}s)",
                        target_id=hop_id,
                        legs=[SendLeg(src_id=p.id, desired_ships=full_spare, use_tunnel=False)],
                        tags=("feed",),
                        ship_merge="sum",
                        prio_merge="sum",
                    )
                )
                continue

            # Multi-front: identify valid candidate fronts F for source S
            def_front_id = net.my_default_front.get(p.id)
            cand_fronts: List[Planet] = []
            for fp in net.front_planets:
                if _is_doomed_before_arrival(p.id, fp, full_spare):
                    continue
                fid = fp.id
                is_default = fid == def_front_id
                is_weak = net.def_margin.get(fid, 0.0) < -0.5
                is_closer_to_enemy = any(
                    t_view.dist(fid, ep.id) < t_view.dist(p.id, ep.id) - 1e-3 for ep in net.enemy_fronts
                )
                if is_default or is_closer_to_enemy or is_weak:
                    cand_fronts.append(fp)
            if not cand_fronts:
                cand_fronts = [fp for fp in net.front_planets if not _is_doomed_before_arrival(p.id, fp, full_spare)]
            if not cand_fronts:
                continue

            # Relative detour anchor: S's closest candidate front gets detour=0 (no penalty on deep rear!)
            etas_to_f = {fp.id: t_view.dist(p.id, fp.id) / speed for fp in cand_fronts}
            min_eta_s = min(etas_to_f.values(), default=0.0)

            # First evaluate full-spare marginal tactical value on every candidate front F
            # using symmetric `def_m_wo` (margin WITHOUT S's spare ships!)
            raw_evals: List[Tuple[Planet, float, float, float]] = []  # (fp, def_m_wo, dv_def, dv_off)
            for fp in cand_fronts:
                fid = fp.id
                dv_def, dv_off, def_m_wo = self._marginal_tactical_value(
                    ctx, net, p.id, fid, full_spare, base_def_no_src, base_off_no_src
                )
                raw_evals.append((fp, def_m_wo, dv_def, dv_off))

            # Only split a rescue send across R0 & R1 when 2+ fronts with DISTINCT first hops
            # from S are BOTH weak without S AND meaningfully saveable (dv_def >= max(1.0, 0.25*best)),
            # sizing each send proportionally to its marginal defense value `dv_def` (so a doomed
            # planet with huge raw deficit never starves a winnable front, and a shared intermediate
            # hub like P2->P1 always receives 100% in one clean send!).
            max_weak_dv = max((dvd for _fp, dm, dvd, _dvo in raw_evals if dm < -0.5), default=0.0)
            dv_floor = max(1.0, 0.25 * max_weak_dv)
            saveable_weak_hops: Dict[int, Tuple[int, float]] = {}  # fid -> (hop_id, dv_def)
            for fp, dm, dvd, _dvo in raw_evals:
                if dm < -0.5 and dvd >= dv_floor:
                    h_id = self._resolve_hop(ctx, t_view, net, p.id, fp.id, full_spare)
                    saveable_weak_hops[fp.id] = (h_id, dvd)
            distinct_weak_hops = {h_id for h_id, _ in saveable_weak_hops.values()}
            tot_saveable_dv = sum(dvd for _, dvd in saveable_weak_hops.values())

            # Deduplicate identical first-hop sends (S -> hop_M) by keeping highest-priority front F
            best_by_hop: Dict[int, Tuple[float, int, float, str, bool]] = {}
            best_overall: Optional[Tuple[float, int, int]] = None
            cur_live_p = float(ctx.live_ships.get(p.id, 0.0))

            for fp, def_m, dv_def, dv_off in raw_evals:
                fid = fp.id
                send_amt = full_spare
                is_split_send = False
                if len(distinct_weak_hops) >= 2 and fid in saveable_weak_hops and tot_saveable_dv > 1e-6:
                    prop_share = full_spare * (saveable_weak_hops[fid][1] / tot_saveable_dv)
                    if prop_share >= 1.0 and prop_share < full_spare - 1.0:
                        # Snap proportional split to nearest 5% Galcon send increment so an exact
                        # 50/50 split (e.g. 35.001 / 70) lands cleanly on 50% (35s) instead of
                        # ceiling-jumping to 55% (39s).
                        if cur_live_p >= 2.0:
                            near_pct = max(5, min(95, int(round((prop_share / cur_live_p) * 20.0)) * 5))
                            snapped_amt = ships_for_send_percent(cur_live_p, near_pct)
                            if 1.0 - 1e-6 <= snapped_amt < full_spare - 1.0 + 1e-6:
                                send_amt = snapped_amt
                            else:
                                send_amt = prop_share
                        else:
                            send_amt = prop_share
                        is_split_send = True
                        dv_def, dv_off, _ = self._marginal_tactical_value(
                            ctx, net, p.id, fid, send_amt, base_def_no_src, base_off_no_src
                        )

                base_shuttle = par.feed_base_bias + w_shuttle * send_amt * dist_factor
                def_term = w_def * dv_def
                off_term = w_off * dv_off
                # Minor smooth tiebreaker: favor weaker front and avoid unnecessary detour relative to S's nearest front
                weak_tb = w_weak_tb * (-math.tanh(def_m / 25.0))
                detour_sec = max(0.0, etas_to_f[fid] - min_eta_s)
                detour_pen = w_detour * detour_sec
                prio = base_shuttle + def_term + off_term + weak_tb - detour_pen

                hop_id = self._resolve_hop(ctx, t_view, net, p.id, fid, send_amt)
                det_str = f" det={-detour_pen:+.1f}" if detour_pen > 0.05 else ""
                desc = (
                    f"feed P{p.id}->P{hop_id} (for P{fid}, {send_amt:.0f}s | "
                    f"base={base_shuttle:.1f} def={def_term:+.1f} off={off_term:+.1f} weak={weak_tb:+.1f}{det_str})"
                )
                prev = best_by_hop.get(hop_id)
                if prev is None or prio > prev[0]:
                    best_by_hop[hop_id] = (prio, fid, send_amt, desc, is_split_send)
                if best_overall is None or prio > best_overall[0]:
                    best_overall = (prio, hop_id, fid)

            if best_overall is not None:
                ctx.forward_targets[p.id] = best_overall[1]
                self._rear_dest_front[p.id] = best_overall[2]

            for hop_id, (prio, fid, send_amt, desc, is_split_send) in best_by_hop.items():
                actions.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=desc,
                        target_id=hop_id,
                        legs=[SendLeg(src_id=p.id, desired_ships=send_amt, use_tunnel=False)],
                        tags=("feed",),
                        meta={"dest_front_id": fid, "split_rescue": is_split_send},
                        ship_merge="cap" if is_split_send else "sum",
                        prio_merge="sum",
                    )
                )

        # (Front planets never feed other front planets in FeedFrontMind — by definition
        #  a front planet launches attacks or holds its own front rather than shuttling sideways.)

        # ------------------------------------------------------------------
        # 2b. Defensive cluster distribution under active enemy fleet threat
        # ------------------------------------------------------------------
        en_fleets_in_flight = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        if en_fleets_in_flight and sum(float(fl.ships) for fl in en_fleets_in_flight) >= 10.0:
            my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
            if len(my_planets) >= 2:
                gar_map: Dict[int, float] = {}
                min_eta_map: Dict[int, float] = {}
                threat_sh_map: Dict[int, float] = {}
                inc_e_map: Dict[int, float] = {}
                threat_cluster: List[Planet] = []
                for q in my_planets:
                    tl_q = ctx.timelines.get(q.id)
                    inc_f = tl_q.inc_friendly if tl_q is not None else 0.0
                    inc_e = tl_q.inc_enemy if tl_q is not None else 0.0
                    gar_map[q.id] = ctx.live_ships.get(q.id, 0.0) + inc_f + ctx.extra_inc_my.get(q.id, 0.0)
                    inc_e_map[q.id] = inc_e
                    min_eta = 999.0
                    t_sh = 0.0
                    for fl in en_fleets_in_flight:
                        eta_fl = fleet_calibrated_eta(fl, q, sim, include_turn=(fl.target != q.id))
                        if eta_fl < min_eta:
                            min_eta = eta_fl
                        if eta_fl <= 3.0:
                            t_sh += float(fl.ships)
                    min_eta_map[q.id] = min_eta
                    threat_sh_map[q.id] = t_sh
                    if min_eta <= 2.5 and t_sh >= 10.0:
                        threat_cluster.append(q)
                if len(threat_cluster) >= 2:
                    tot_gar = sum(gar_map[q.id] for q in threat_cluster)
                    w_map = {
                        q.id: (0.25 + float(q.production) / 100.0)
                        * (1.0 + 0.5 / max(0.35, min_eta_map[q.id]))
                        for q in threat_cluster
                    }
                    w_tot = sum(w_map.values())
                    if w_tot > 1e-6 and tot_gar >= 20.0:
                        target_share = {q.id: tot_gar * w_map[q.id] / w_tot for q in threat_cluster}
                        for p in threat_cluster:
                            if inc_e_map[p.id] > 1e-3:
                                continue
                            keep_floor = max(target_share[p.id], 0.55 * threat_sh_map[p.id])
                            excess = gar_map[p.id] - keep_floor
                            avail_p = ctx.available_ships_for_defense(p.id)
                            max_send = min(avail_p, excess)
                            if max_send < 5.0:
                                continue
                            best_dist: Optional[Tuple[float, int, Planet, float]] = None
                            for wk in threat_cluster:
                                if wk.id == p.id:
                                    continue
                                shortfall_wk = target_share[wk.id] - gar_map[wk.id]
                                if shortfall_wk < 5.0:
                                    continue
                                send_amt = min(max_send, shortfall_wk)
                                if send_amt < 5.0:
                                    continue
                                alias = t_view.alias_id(p.id, wk.id)
                                alias_p = sim.planets.get(alias)
                                if alias == p.id or alias_p is None or alias_p.owner != ctx.player:
                                    alias = wk.id
                                if alias != wk.id and gar_map.get(alias, 0.0) >= gar_map[p.id]:
                                    continue
                                hop_eta = t_view.direct_dist_for_ships(p.id, alias, send_amt) / speed
                                short_frac = min(1.0, shortfall_wk / max(8.0, target_share[wk.id]))
                                prio_d = (
                                    par.feed_base_bias
                                    + par.feed_ship_weight
                                    * (send_amt ** par.feed_ship_exp)
                                    * (0.5 + short_frac)
                                    - par.feed_eta_penalty * hop_eta
                                )
                                if best_dist is None or prio_d > best_dist[0]:
                                    best_dist = (prio_d, alias, wk, send_amt)
                            if best_dist is not None:
                                prio_d, alias, wk, send_amt = best_dist
                                actions.append(
                                    Action.make_send(
                                        priority=prio_d,
                                        mind=self.name,
                                        description=f"dist-def P{p.id}->P{alias} (for P{wk.id}, {send_amt:.0f}s)",
                                        target_id=alias,
                                        legs=[SendLeg(src_id=p.id, desired_ships=send_amt, use_tunnel=False)],
                                        tags=("feed", "feed_rebalance"),
                                    )
                                )

        # ------------------------------------------------------------------
        # 3. Rear-skipping forward-tunnel redirects (smooth ship-seconds saved)
        # ------------------------------------------------------------------
        if sim.allow_redirect and ctx.forward_targets:
            for fl in sim.fleets.values():
                if fl.owner != ctx.player or fl.ships < 1.0 or fl.id in ctx.redirected_fleets:
                    continue
                tp = sim.planets.get(fl.target)
                if tp is None or tp.owner != ctx.player or tp.id in ctx.front_ids:
                    continue
                tl = ctx.timelines[tp.id]
                if tl.inc_enemy > 0.0:
                    continue
                rd_goal = ctx.redir_def_target.get(tp.id, 0.0)
                if rd_goal > 1e-4:
                    rem_cover = ctx.live_ships.get(tp.id, 0.0) + max(0.0, tl.inc_friendly - float(fl.ships))
                    if rem_cover < rd_goal:
                        continue
                fw_id = ctx.forward_targets.get(tp.id)
                if fw_id is None or fw_id == tp.id:
                    continue
                fw_p = sim.planets.get(fw_id)
                if fw_p is None:
                    continue
                cur_eta = fleet_calibrated_eta(fl, tp, sim, include_turn=False)
                hop_eta = t_view.direct_dist_for_ships(tp.id, fw_id, float(fl.ships)) / speed
                direct_eta = fleet_calibrated_eta(fl, fw_p, sim, include_turn=True)
                time_saved = (cur_eta + hop_eta) - direct_eta
                if time_saved > 1e-3:
                    dest_fp = self._rear_dest_front.get(tp.id, fw_id)
                    rel_need = ctx.front_weights.get(dest_fp, max_fw) / max(1e-6, max_fw)
                    prio = (
                        par.feed_fwd_redir_bias
                        + par.feed_fwd_redir_ship_sec_weight
                        * float(fl.ships)
                        * time_saved
                        * (1.0 + par.feed_front_need_weight * rel_need)
                    )
                    actions.append(
                        Action.make_redirect(
                            priority=prio,
                            mind=self.name,
                            description=f"fwd-redir fl#{fl.id} ({fl.ships:.0f}s, -{time_saved:.2f}s) -> P{fw_id}",
                            target_id=fw_id,
                            fleet_ids=[fl.id],
                            tags=("feed", "redirect_forward"),
                        )
                    )

        return actions

    def _resolve_hop(
        self,
        ctx: HiveContext,
        t_view: MapTunnels,
        net: _FrontNetworkState,
        src_id: int,
        dst_front_id: int,
        ships: float = 5.0,
    ) -> int:
        return ctx.resolve_tunnel_hop(src_id, dst_front_id, ships)

    def augment_candidates(self, candidates: List[Action], ctx: HiveContext) -> List[Action]:
        """Propose combine-only forward-shuttling companions for truly forward neutral expansions.

        When an ExpandMind candidate captures a neutral ``T`` that becomes a new front and turns
        its source planet ``S`` into a rear planet (e.g. P1 -> P10 on seed=2002), FeedFrontMind
        proposes a ``combine_only=True`` companion send from ``S`` to ``T`` while respecting
        multi-tick deferred expansion reserves with 5%-step-safe rounding.
        """
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))

        expand_by_tid: Dict[int, Dict[int, float]] = {}
        deferred_by_tid: Dict[int, Dict[int, float]] = {}
        for act in candidates:
            if (
                act.action_type != "send"
                or act.target_id is None
                or act.combine_only
                or act.ship_merge == "none"
                or act.prio_merge == "none"
                or not act.has_tag("expand")
            ):
                continue
            tp = sim.planets.get(act.target_id)
            if tp is None or tp.owner != 0:
                continue
            smap = expand_by_tid.setdefault(act.target_id, {})
            for lg in act.send_legs:
                prev = smap.get(lg.src_id)
                if prev is None or lg.desired_ships < prev:
                    smap[lg.src_id] = lg.desired_ships
            def_res = act.meta.get("deferred_src_reserves")
            if isinstance(def_res, dict) and def_res:
                dmap = deferred_by_tid.setdefault(act.target_id, {})
                for d_sid, d_amt in def_res.items():
                    d_val = float(d_amt)
                    if d_val > dmap.get(int(d_sid), 0.0):
                        dmap[int(d_sid)] = d_val

        if not expand_by_tid:
            return []

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not enemy_planets:
            return []

        base_planned = set(ctx.planned_captures.keys())
        for p in sim.planets.values():
            if p.owner == 0 and p.id not in base_planned:
                tl = ctx.timelines[p.id]
                if tl.final_owner == ctx.player and tl.inc_enemy == 0.0:
                    base_planned.add(p.id)

        cop_exp = float(par.feed_cop_dist_exp)
        cop_ref = max(0.5, float(par.feed_cop_ref_sec))
        out: List[Action] = []
        for tid, src_map in expand_by_tid.items():
            planned_with_t = base_planned | {tid}
            if ctx.tunnel_cache is not None:
                t_view = ctx.tunnels
                for pid in sorted(planned_with_t):
                    if not t_view.is_tunnelable(pid):
                        t_view = ctx.tunnel_cache.with_planet(t_view, pid)
            else:
                t_view = ctx.tunnels.copy()
                for pid in planned_with_t:
                    t_view.set_tunnelable(pid)
            new_front_ids = {fp.id for fp in t_view.front_planets(sim, ctx.player, planned_with_t)}
            if tid not in new_front_ids:
                continue

            for sid, exp_amt in src_map.items():
                if sid in new_front_ids:
                    continue
                is_true_forward_hop = any(
                    t_view.alias_id(sid, ep.id) == tid
                    and t_view.raw_dist(tid, ep.id) < t_view.raw_dist(sid, ep.id) - 1e-3
                    for ep in enemy_planets
                )
                if not is_true_forward_hop:
                    continue
                sp = sim.planets.get(sid)
                if sp is None or sp.owner != ctx.player:
                    continue
                tl_s = ctx.timelines.get(sid)
                if tl_s is not None and tl_s.inc_enemy > 1e-3:
                    continue
                if ctx.redir_def_deficit.get(sid, 0.0) >= 1.0:
                    continue
                live_s = float(ctx.live_ships.get(sid, 0.0))
                def_keep = float(deferred_by_tid.get(tid, {}).get(sid, 0.0))
                next_tick_prod = (float(sp.production) / float(PRODUCTION_DIVISOR)) * float(sim.tick_dt)
                def_keep_net = max(0.0, def_keep - next_tick_prod) if def_keep > 1e-6 else 0.0
                keep_total = max(float(ctx.soft_reserved(sid)), def_keep_net)
                if keep_total > 1e-6:
                    _pct_cap, safe_total = exact_send_percent(live_s, max(0.0, live_s - keep_total), keep_total)
                    if safe_total < live_s - 1e-6 and safe_total > 1.0:
                        safe_total = max(0.0, safe_total - 1e-4)
                else:
                    safe_total = live_s
                extra_send = max(0.0, safe_total - exp_amt)
                if extra_send < 1.0:
                    continue
                eta_cop = self._enemy_cop_tunnel_eta(sid, t_view, enemy_planets, speed)
                dist_factor = (max(0.25, eta_cop) / cop_ref) ** cop_exp
                prio = par.feed_base_bias + float(par.feed_shuttle_ship_weight) * extra_send * dist_factor
                out.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=f"feed-front P{sid}->P{tid} (+{extra_send:.0f}s)",
                        target_id=tid,
                        legs=[SendLeg(src_id=sid, desired_ships=extra_send, use_tunnel=False)],
                        tags=("feed", "feed_expand_companion"),
                        meta={"max_src_send": {sid: safe_total}} if keep_total > 1e-6 else None,
                        ship_merge="sum",
                        prio_merge="sum",
                        combine_only=True,
                    )
                )
        return out

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None or not ctx.front_weights:
            return None
        if action.has_tag("defend"):
            return None
        par = ctx.params
        speed = max(1e-6, float(ctx.sim.fleet_speed))
        max_w = max(ctx.front_weights.values(), default=1.0)
        if action.target_id in ctx.front_weights:
            rel = ctx.front_weights[action.target_id] / max(1e-6, max_w)
            bonus = par.feed_grade_front_scale * rel
            if bonus > 1e-4:
                return Opinion(delta=bonus, mind=self.name, reason="strengthens active front")
        tp = ctx.sim.planets.get(action.target_id)
        if tp is not None and tp.owner == 0 and ctx.front_ids:
            best_f = max(ctx.front_weights.items(), key=lambda kv: kv[1])[0]
            eta_f = ctx.tunnels.raw_dist(tp.id, best_f) / speed
            bonus = par.feed_grade_extend_scale * math.exp(-eta_f / max(0.25, par.feed_grade_extend_tau_sec))
            if bonus > 1e-4:
                return Opinion(delta=bonus, mind=self.name, reason="extends main front")
        return None
