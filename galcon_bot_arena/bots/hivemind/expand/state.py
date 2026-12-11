"""State representations, horizon calculation, and expansion-step transitions for MinimaxExpandMind."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from galcon_bot_arena.sim import Fleet, GalconSim, PRODUCTION_DIVISOR, SHIP_RADIUS

from ..core import HiveContext, exact_send_percent
from ..future import FULL_ATTACK_TRICKLE_LAG_MULT
from ..tunnels import MapTunnels, TunnelCache, effective_physical_units, fleet_calibrated_eta_and_spread


@dataclass(slots=True)
class _PreFleet:
    owner: int
    ships: float
    orig_tp_idx: int
    orig_tp_owner: int
    orig_tp_ships: float
    fleet_obj: Fleet
    redir_cache: Dict[int, Tuple[float, float, float, float]]
    orig_eta: Tuple[float, float, float]


@dataclass(slots=True)
class _TickExpandCtx:
    sim: GalconSim
    geom: object  # StaticMapGeometry
    tunnel_cache: TunnelCache
    n: int
    planet_ids: Tuple[int, ...]
    id_to_idx: Dict[int, int]
    xs: Tuple[float, ...]
    ys: Tuple[float, ...]
    prod: Tuple[float, ...]
    trickle_lag_dist: Tuple[float, ...]
    speed: float
    tick_dt: float
    relay_sec: float
    relay_dist: float
    reaction_dist: float
    settle_dist: float
    allow_redirect: bool
    fleets: List[_PreFleet]
    # Hard/soft defense reservations for `player` (cannot be spent on expansion!)
    reserved_by_idx: Tuple[float, ...]
    # Initial uncontested incoming friendly fleet totals on already-owned planets (idx -> (eta_dist, ships))
    init_owned_inc_ships: Tuple[float, ...]
    init_owned_inc_dist: Tuple[float, ...]
    # Live owner & neutral garrison cost at tick start (0.0 for non-neutrals), plus remaining cost paid by planned wave
    init_owner: Tuple[int, ...]
    init_neutral_cost: Tuple[float, ...]
    planned_wave_cost: Tuple[float, ...]
    # Neutral indices already covered by incoming friendly ships (contested with enemy) -> skip in expand search
    blocked_expand_idxs: frozenset = frozenset()
    # Per-tick telemetry counters
    enemy_tunnel_bound_skips: int = 0
    enemy_tunnel_exact_calls: int = 0


@dataclass(slots=True)
class _ExpandState:
    owner: List[int]             # 0 = neutral, 1 = P1, 2 = P2
    ships: List[float]           # garrison (or remaining capture cost if owner == 0)
    cap_dist: List[float]        # 0.0 if already owned/neutral; > 0.0 if planned/in-flight capture
    inflight_ships: List[float]  # uncontested incoming friendly relay tail on already-owned hubs
    inflight_dist: List[float]   # arrival distance of that relay tail
    t1: MapTunnels
    t2: MapTunnels

    def clone_shallow(self) -> "_ExpandState":
        """Clone numeric arrays while sharing immutable cached ``MapTunnels`` references."""
        return _ExpandState(
            owner=self.owner[:],
            ships=self.ships[:],
            cap_dist=self.cap_dist[:],
            inflight_ships=self.inflight_ships[:],
            inflight_dist=self.inflight_dist[:],
            t1=self.t1,
            t2=self.t2,
        )


def compute_horizon_T(
    sim: GalconSim,
    player: int,
    opp: int,
    *,
    my_total_prod: Optional[float] = None,
    en_total_prod: Optional[float] = None,
    my_total_ships: Optional[float] = None,
    en_total_ships: Optional[float] = None,
    t_min: float = 8.0,
    horizon_k: float = 2.5,
) -> float:
    """Symmetric horizon T (seconds) from both players' Centers of Production, with ahead-shrinkage."""
    speed = max(1e-6, float(sim.fleet_speed))
    my_wx = 0.0
    my_wy = 0.0
    my_w = 0.0
    en_wx = 0.0
    en_wy = 0.0
    en_w = 0.0
    for p in sim.planets.values():
        w = max(1.0, float(p.production))
        if p.owner == player:
            my_wx += float(p.x) * w
            my_wy += float(p.y) * w
            my_w += w
        elif p.owner == opp:
            en_wx += float(p.x) * w
            en_wy += float(p.y) * w
            en_w += w

    if my_w > 0.0 and en_w > 0.0:
        d_prod = math.hypot(my_wx / my_w - en_wx / en_w, my_wy / my_w - en_wy / en_w) / speed
    else:
        d_prod = t_min / max(1e-6, horizon_k)

    t_base = max(t_min, horizon_k * d_prod)
    mp = float(sim.total_production(player)) if my_total_prod is None else float(my_total_prod)
    ep = float(sim.total_production(opp)) if en_total_prod is None else float(en_total_prod)
    ms = float(sim.total_ships(player)) if my_total_ships is None else float(my_total_ships)
    es = float(sim.total_ships(opp)) if en_total_ships is None else float(en_total_ships)

    prod_adv = max(0.0, (mp - ep) / max(50.0, ep))
    ship_adv = max(0.0, (ms - es) / max(30.0, es))
    return max(t_min, t_base / (1.0 + 1.5 * min(2.0, prod_adv) * min(1.5, ship_adv)))


def _pooled_cap_dist(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    root_player: int,
    target_idx: int,
    *,
    fast_nom: bool = False,
) -> Optional[float]:
    """Exact (or O(1) nominal ``fast_nom``) capture arrival distance pooling closest available sources."""
    if state.owner[target_idx] != 0:
        return None
    need = state.ships[target_idx] + 1.0
    t_own = state.t1 if player == 1 else state.t2
    td_own = t_own.tunnel_dist
    res_arr = tctx.reserved_by_idx
    relay_dist = tctx.relay_dist

    sources: List[Tuple[float, float]] = []
    total_avail = 0.0
    for i in range(tctx.n):
        if state.owner[i] != player:
            continue
        cd = state.cap_dist[i]
        if cd <= 1e-6:
            av_on = state.ships[i] - (res_arr[i] if player == root_player else 0.0)
            if av_on >= 1.0 - 1e-6:
                d_est = (
                    td_own[i][target_idx]
                    if fast_nom
                    else t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, av_on), relay_dist)
                )
                sources.append((d_est, av_on))
                total_avail += av_on
            av_in = state.inflight_ships[i]
            if av_in >= 1.0 - 1e-6:
                d_est = state.inflight_dist[i] + (
                    td_own[i][target_idx]
                    if fast_nom
                    else t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, av_in), relay_dist)
                )
                sources.append((d_est, av_in))
                total_avail += av_in
        else:
            av_sur = state.ships[i] - 1.0
            if av_sur >= 1.0 - 1e-6:
                d_est = cd + (
                    td_own[i][target_idx]
                    if fast_nom
                    else t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, av_sur), relay_dist)
                )
                sources.append((d_est, av_sur))
                total_avail += av_sur

    if total_avail < need - 1e-4:
        return None
    if len(sources) == 1:
        return sources[0][0]
    sources.sort(key=lambda x: x[0])
    rem = need
    max_d = 0.0
    for d_est, av in sources:
        if rem <= 1e-6:
            break
        take = min(rem, av)
        if take >= 1.0 - 1e-6:
            rem -= take
            if d_est > max_d:
                max_d = d_est
    return max_d if rem <= 1e-2 else None


def _apply_expand(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    root_player: int,
    target_idx: int,
    extra_delay_dist: float = 0.0,
    update_tunnels: bool = True,
) -> Optional[Tuple[_ExpandState, List[Tuple[int, float, int]]]]:
    """Apply capturing ``target_idx`` by ``player``, routing through ``state``'s planned tunnels!

    Draws from owned planets (`cap_dist == 0`), uncontested landing tails on already-owned hubs
    (`inflight_ships`), and surplus (> 1.0) on planned/in-flight captures (`cap_dist > 0`).
    Uses ``tctx.tunnel_cache`` so tunnel graph updates are O(1) on cache hits.
    Returns ``(next_state, [(src_idx, ships_taken, first_hop_idx), ...])``.
    """
    if state.owner[target_idx] != 0:
        return None
    neutral_cost = state.ships[target_idx]
    need = neutral_cost + 1.0
    t_own = state.t1 if player == 1 else state.t2
    res_arr = tctx.reserved_by_idx
    relay_dist = tctx.relay_dist

    # (arr_d, src_idx, avail, is_inflight_tail)
    sources: List[Tuple[float, int, float, bool]] = []
    total_avail = 0.0
    for i in range(tctx.n):
        if state.owner[i] != player:
            continue
        cd = state.cap_dist[i]
        if cd <= 1e-6:
            avail_i = state.ships[i] - (res_arr[i] if player == root_player else 0.0)
            if avail_i >= 1.0 - 1e-6:
                d_est = t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, avail_i), relay_dist)
                sources.append((d_est, i, avail_i, False))
                total_avail += avail_i
            avail_in = state.inflight_ships[i]
            if avail_in >= 1.0 - 1e-6:
                d_est = state.inflight_dist[i] + t_own.dist_for_ships_with_relay_by_idx(
                    i, target_idx, min(need, avail_in), relay_dist
                )
                sources.append((d_est, i, avail_in, True))
                total_avail += avail_in
        else:
            # Keep 1 ship on the in-flight capture; any extra incoming ships are relayable!
            avail_i = state.ships[i] - 1.0
            if avail_i >= 1.0 - 1e-6:
                d_est = cd + t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, avail_i), relay_dist)
                sources.append((d_est, i, avail_i, False))
                total_avail += avail_i

    if total_avail < need - 1e-4:
        return None
    sources.sort(key=lambda x: x[0])

    nxt = state.clone_shallow()
    rem = need
    total_sent = 0.0
    max_d = 0.0
    legs_used: List[Tuple[int, float, int]] = []
    al = t_own.alias_idx

    for _d_est, si, avail_i, is_tail in sources:
        if rem <= 1e-6:
            break
        want = min(rem, avail_i)
        if want < 1.0 - 1e-6:
            continue
        if is_tail:
            sent = want
            nxt.inflight_ships[si] = max(0.0, nxt.inflight_ships[si] - sent)
            base_cd = state.inflight_dist[si]
        elif state.cap_dist[si] > 1e-6:
            sent = want
            nxt.ships[si] = max(0.0, nxt.ships[si] - sent)
            base_cd = state.cap_dist[si]
        else:
            # Model realistic Galcon 5%-increment send commitment: extra ships beyond neutral_cost+1
            # are conserved on the captured neutral at `cap_dist` (committed to the round-trip for
            # Full-Attack defense and available as relay surplus on subsequent plies).
            res_i = res_arr[si] if player == root_player else 0.0
            _pct, sent = exact_send_percent(nxt.ships[si], want, res_i)
            if sent < 1.0 - 1e-6:
                continue
            nxt.ships[si] = max(0.0, nxt.ships[si] - sent)
            base_cd = 0.0

        total_sent += sent
        rem = max(0.0, rem - sent)
        d_dir = tctx.geom.fleet_direct_dist_by_idx(si, target_idx, sent)
        d_tun = t_own.dist_for_ships_with_relay_by_idx(si, target_idx, sent, relay_dist)
        hop_idx = al[si][target_idx] if (d_tun < d_dir - 1e-3 and nxt.owner[al[si][target_idx]] == player) else target_idx
        arr_d = base_cd + d_tun
        if arr_d > max_d:
            max_d = arr_d
        legs_used.append((si, sent, hop_idx))
    if rem > 1e-2:
        return None

    nxt.owner[target_idx] = player
    nxt.ships[target_idx] = max(1.0, total_sent - neutral_cost)
    nxt.cap_dist[target_idx] = max_d + extra_delay_dist
    if update_tunnels:
        if player == 1:
            nxt.t1 = tctx.tunnel_cache.with_planet_idx(state.t1, target_idx)
        else:
            nxt.t2 = tctx.tunnel_cache.with_planet_idx(state.t2, target_idx)
    return nxt, legs_used


def build_expand_state(
    ctx: HiveContext,
    tcache: TunnelCache,
    *,
    horizon_T: float,
    full_attack_horizon_mult: float,
    conditional_mirror_pids: Set[int],
    absorb_enemy_neutrals: Optional[bool] = None,
    absorb_enemy_pids: Optional[Set[int]] = None,
) -> Tuple[_TickExpandCtx, _ExpandState]:
    """Build per-tick ``_TickExpandCtx`` and root ``_ExpandState`` from live ``HiveContext``."""
    sim = ctx.sim
    # Under Redirect ON, enemy fleets heading to a neutral can be redirected away at any
    # tick before impact (feint!). Do NOT assume their ships are burned on the neutral
    # unless explicitly requested (World-1 conditional-mirror evaluation).
    absorb_en = (not sim.allow_redirect) if absorb_enemy_neutrals is None else bool(absorb_enemy_neutrals)
    geom = ctx.tunnels.geom
    n = geom.n
    pids = geom.planet_ids
    id_to_idx = geom.id_to_idx
    speed = max(1e-6, float(sim.fleet_speed))
    tick_dt = max(1e-3, float(sim.tick_dt))
    relay_sec = max(0.10, 1.2 * tick_dt)
    relay_dist = relay_sec * speed
    reaction_dist = tick_dt * speed
    settle_dist = (0.5 * float(horizon_T) * full_attack_horizon_mult) * speed

    xs = tuple(float(sim.planets[pid].x) for pid in pids)
    ys = tuple(float(sim.planets[pid].y) for pid in pids)
    prod = tuple(float(sim.planets[pid].production) for pid in pids)
    trickle_lag_dist = tuple(
        (FULL_ATTACK_TRICKLE_LAG_MULT * float(PRODUCTION_DIVISOR) / max(10.0, pr) + 0.5 * tick_dt) * speed
        for pr in prod
    )
    reserved_by_idx = tuple(
        max(
            ctx.reservations.get(pid),
            ctx.defend_desired_reserved.get(pid, 0.0),
            ctx.redir_def_reserved.get(pid, 0.0),
        )
        for pid in pids
    )

    owner = [0] * n
    ships = [0.0] * n
    cap_dist = [0.0] * n
    inflight_ships = [0.0] * n
    inflight_dist = [0.0] * n
    absorbed_neutral_ids = set()
    blocked_expand: Set[int] = set()
    p1_extra: List[int] = []
    p2_extra: List[int] = []

    for idx, pid in enumerate(pids):
        p = sim.planets[pid]
        if p.owner == 0:
            if pid in ctx.planned_captures or pid in ctx.expand_relayed_targets:
                owner[idx] = ctx.player
                ships[idx] = 1.0
                cap_dist[idx] = float(ctx.planned_captures.get(pid, 0.5 * speed))
                (p1_extra if ctx.player == 1 else p2_extra).append(pid)
            else:
                tl = ctx.timelines[pid]
                already_inc = tl.inc_friendly + ctx.extra_inc_my.get(pid, 0.0)
                if tl.final_owner == ctx.player and tl.inc_enemy <= 1e-6:
                    owner[idx] = ctx.player
                    ships[idx] = max(1.0, float(tl.final_ships) + ctx.extra_inc_my.get(pid, 0.0))
                    cap_eta = tl.arrivals[-1].eta if tl.arrivals else 0.5
                    cap_dist[idx] = cap_eta * speed
                    absorbed_neutral_ids.add(pid)
                    (p1_extra if ctx.player == 1 else p2_extra).append(pid)
                elif already_inc >= float(p.ships) + 0.5 and tl.inc_enemy <= 1e-6:
                    owner[idx] = ctx.player
                    ships[idx] = max(1.0, already_inc - float(p.ships))
                    cap_eta = tl.arrivals[-1].eta if tl.arrivals else 0.5
                    cap_dist[idx] = cap_eta * speed
                    absorbed_neutral_ids.add(pid)
                    (p1_extra if ctx.player == 1 else p2_extra).append(pid)
                elif (
                    (absorb_en if absorb_enemy_pids is None else (pid in absorb_enemy_pids))
                    and tl.final_owner == ctx.opp
                    and tl.inc_friendly <= 1e-6
                ):
                    owner[idx] = ctx.opp
                    ships[idx] = max(1.0, float(tl.final_ships))
                    cap_eta = tl.arrivals[-1].eta if tl.arrivals else 0.5
                    cap_dist[idx] = cap_eta * speed
                    absorbed_neutral_ids.add(pid)
                    (p1_extra if ctx.opp == 1 else p2_extra).append(pid)
                else:
                    owner[idx] = 0
                    if already_inc >= float(p.ships) + 0.5:
                        blocked_expand.add(idx)
                    # Under Redirect ON (or when contested), unabsorbed friendly fleets remain live
                    # and redirectable in tctx.fleets — NEVER also discount neutral ships[idx] by
                    # already_inc (which would double-count those ships!). Under Redirect OFF with
                    # no enemy incoming, partial fleets irrevocably reduce the neutral garrison.
                    if not sim.allow_redirect and tl.inc_enemy <= 1e-6:
                        ships[idx] = max(0.0, float(p.ships) - max(0.0, already_inc))
                    else:
                        ships[idx] = float(p.ships)
        else:
            owner[idx] = int(p.owner)
            if p.owner == ctx.player:
                ships[idx] = float(ctx.live_ships.get(pid, p.ships))
                # Section 7: Credit uncontested incoming friendly landing tails on already-owned hubs!
                tl = ctx.timelines[pid]
                inc_f = float(tl.inc_friendly) + float(ctx.extra_inc_my.get(pid, 0.0))
                if inc_f >= 1.0 - 1e-6 and tl.inc_enemy <= 1e-6:
                    f_etas = [a.eta for a in tl.arrivals if a.owner == ctx.player]
                    for w_eta, _w_sh in ctx.extra_defend_waves.get(pid, ()):
                        f_etas.append(float(w_eta))
                    eta_tail = max(f_etas) if f_etas else tick_dt
                    inflight_ships[idx] = inc_f
                    inflight_dist[idx] = max(0.0, eta_tail * speed)
            else:
                ships[idx] = float(p.ships)
                tl = ctx.timelines[pid]
                if tl.inc_enemy >= 1.0 - 1e-6 and tl.inc_friendly <= 1e-6:
                    e_etas = [a.eta for a in tl.arrivals if a.owner == ctx.opp]
                    eta_tail = max(e_etas) if e_etas else tick_dt
                    inflight_ships[idx] = float(tl.inc_enemy)
                    inflight_dist[idx] = max(0.0, eta_tail * speed)

    if ctx.player == 1:
        t1_base = ctx.my_tunnels
        t2_base = ctx.en_tunnels
    else:
        t1_base = ctx.en_tunnels
        t2_base = ctx.my_tunnels

    if t1_base is None:
        t1 = tcache.get([pids[i] for i in range(n) if owner[i] == 1])
    elif p1_extra:
        t1 = tcache.with_planets_idx(t1_base, [id_to_idx[pid] for pid in p1_extra if pid in id_to_idx])
    else:
        t1 = t1_base

    if t2_base is None:
        t2 = tcache.get([pids[i] for i in range(n) if owner[i] == 2])
    elif p2_extra:
        t2 = tcache.with_planets_idx(t2_base, [id_to_idx[pid] for pid in p2_extra if pid in id_to_idx])
    else:
        t2 = t2_base

    fleets: List[_PreFleet] = []
    for fl in sim.fleets.values():
        if fl.ships <= 0.0:
            continue
        tp = sim.planets.get(fl.target)
        if tp is None or tp.id in absorbed_neutral_ids:
            continue
        tp_idx = id_to_idx[tp.id]
        t_tp, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(fl, tp, sim, include_turn=False)
        orig_eta = (t_tp * speed, h_f * speed, h_t * speed)
        fleets.append(
            _PreFleet(
                owner=int(fl.owner),
                ships=float(fl.ships),
                orig_tp_idx=tp_idx,
                orig_tp_owner=int(tp.owner),
                orig_tp_ships=float(tp.ships),
                fleet_obj=fl,
                redir_cache={tp_idx: (t_tp * speed, h_f * speed, h_t * speed, obs_dt * speed)},
                orig_eta=orig_eta,
            )
        )

    # Same-tick Round-0 sends (e.g., DefendMind / FeedFrontMind / AttackMind) are already
    # deducted from ctx.live_ships[src_id] but not yet in sim.fleets — represent any unabsorbed
    # pending sends as virtual _PreFleets so those ships never vanish in Round-1 Full-Attack!
    for ps_i, (src_id, dst_id, sent_ships) in enumerate(ctx.pending_sends):
        if sent_ships <= 1e-6 or dst_id in absorbed_neutral_ids:
            continue
        src_p = sim.planets.get(src_id)
        tp = sim.planets.get(dst_id)
        if src_p is None or tp is None or dst_id not in id_to_idx:
            continue
        tp_idx = id_to_idx[dst_id]
        dx = float(tp.x) - float(src_p.x)
        dy = float(tp.y) - float(src_p.y)
        seg = math.hypot(dx, dy)
        spawn_r = float(src_p.radius) + float(SHIP_RADIUS)
        if seg > 1e-6:
            fx = float(src_p.x) + (dx / seg) * spawn_r
            fy = float(src_p.y) + (dy / seg) * spawn_r
        else:
            fx, fy = float(src_p.x), float(src_p.y)
        u_cnt = max(1, int(effective_physical_units(sent_ships)))
        vfl = Fleet(
            id=-(200000 + ps_i),
            owner=int(ctx.player),
            ships=float(sent_ships),
            x=fx,
            y=fy,
            source=int(src_id),
            target=int(dst_id),
            radius=max(3.0, min(14.0, 2.5 + 1.1 * math.sqrt(float(u_cnt)))),
            num_units=u_cnt,
        )
        t_tp, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(vfl, tp, sim, include_turn=False)
        orig_eta = (t_tp * speed, h_f * speed, h_t * speed)
        fleets.append(
            _PreFleet(
                owner=int(ctx.player),
                ships=float(sent_ships),
                orig_tp_idx=tp_idx,
                orig_tp_owner=int(tp.owner),
                orig_tp_ships=float(tp.ships),
                fleet_obj=vfl,
                redir_cache={tp_idx: (t_tp * speed, h_f * speed, h_t * speed, obs_dt * speed)},
                orig_eta=orig_eta,
            )
        )

    init_owner = tuple(int(sim.planets[pid].owner) for pid in pids)
    init_neutral_cost = tuple(
        float(sim.planets[pid].ships) if sim.planets[pid].owner == 0 else 0.0 for pid in pids
    )
    planned_wave_cost = tuple(
        float(ships[i]) if owner[i] == 0 else init_neutral_cost[i] for i in range(n)
    )

    tctx = _TickExpandCtx(
        sim=sim,
        geom=geom,
        tunnel_cache=tcache,
        n=n,
        planet_ids=pids,
        id_to_idx=id_to_idx,
        xs=xs,
        ys=ys,
        prod=prod,
        trickle_lag_dist=trickle_lag_dist,
        speed=speed,
        tick_dt=tick_dt,
        relay_sec=relay_sec,
        relay_dist=relay_dist,
        reaction_dist=reaction_dist,
        settle_dist=settle_dist,
        allow_redirect=bool(sim.allow_redirect),
        fleets=fleets,
        reserved_by_idx=reserved_by_idx,
        init_owned_inc_ships=tuple(inflight_ships),
        init_owned_inc_dist=tuple(inflight_dist),
        init_owner=init_owner,
        init_neutral_cost=init_neutral_cost,
        planned_wave_cost=planned_wave_cost,
        blocked_expand_idxs=frozenset(blocked_expand),
    )
    root = _ExpandState(
        owner=owner,
        ships=ships,
        cap_dist=cap_dist,
        inflight_ships=inflight_ships,
        inflight_dist=inflight_dist,
        t1=t1,
        t2=t2,
    )
    return tctx, root
