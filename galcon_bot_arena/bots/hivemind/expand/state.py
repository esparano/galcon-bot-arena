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
    # Home-to-home flight time (s) and max consecutive enemy hold cutoff (s) in expansion FullAttack
    home_dist_sec: float = 8.0
    max_enemy_hold_sec: float = 0.0
    # Bitmask of fleet indices in `fleets` that may NOT be redirected off their current target
    # onto a DIFFERENT neutral (e.g. defending a threatened planet, relay/mirror fleet, already redirected)
    protected_fleet_mask: int = 0
    # Live neutrals absorbed as player-captured by slow incoming friendly fleets:
    # [(idx, slow_cap_dist, total_friendly_inc, [(eta_sec, ships), ...]), ...]
    my_inflight_neutral_caps: Tuple[Tuple[int, float, float, Tuple[Tuple[float, float], ...]], ...] = ()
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
    used_fleets: int = 0         # bitmask of tctx.fleets consumed by expansion moves
    prod_debt: Optional[Dict[int, float]] = None  # promised future production owed by closer planets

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
            used_fleets=self.used_fleets,
            prod_debt=dict(self.prod_debt) if self.prod_debt else None,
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


# Unified ship source kinds for expansion pooling & execution
SRC_OWNED = 0
SRC_TAIL = 1
SRC_SURPLUS = 2
SRC_FLEET_DIRECT = 3
SRC_FLEET_REDIR = 4
SRC_FUTURE_PROD = 5


def _fleet_redir_dist(
    tctx: _TickExpandCtx,
    pf: _PreFleet,
    target_idx: int,
    *,
    fast_nom: bool = False,
) -> float:
    """Calibrated (or O(1) geometric when ``fast_nom``) redirect distance from ``pf`` to ``target_idx``."""
    cached = pf.redir_cache.get(target_idx)
    if cached is not None:
        return cached[0]
    if fast_nom:
        fl = pf.fleet_obj
        d_raw = math.hypot(tctx.xs[target_idx] - float(fl.x), tctx.ys[target_idx] - float(fl.y))
        return max(0.0, d_raw - float(tctx.geom.radii[target_idx]) + 0.35 * tctx.speed)
    target_p = tctx.sim.planets[tctx.planet_ids[target_idx]]
    t_m, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(
        pf.fleet_obj, target_p, tctx.sim, include_turn=(pf.orig_tp_idx != target_idx)
    )
    spd = tctx.speed
    tup = (t_m * spd, h_f * spd, h_t * spd, obs_dt * spd)
    pf.redir_cache[target_idx] = tup
    return tup[0]


def _collect_expand_sources(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    root_player: int,
    target_idx: int,
    need: float,
    *,
    fast_nom: bool = False,
) -> Tuple[List[Tuple[float, float, int, int, float]], float]:
    """Collect unified ship sources (owned planets, tails, capture surpluses, and live fleets).

    Returns ``(sources, total_avail)`` where each item is
    ``(sort_d, arr_d, src_kind, idx_or_fi, avail_ships)``.
    """
    t_own = state.t1 if player == 1 else state.t2
    td_own = t_own.tunnel_dist
    res_arr = tctx.reserved_by_idx
    relay_dist = tctx.relay_dist
    speed = tctx.speed

    sources: List[Tuple[float, float, int, int, float]] = []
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
                sources.append((d_est, d_est, SRC_OWNED, i, av_on))
                total_avail += av_on
            av_in = state.inflight_ships[i]
            if av_in >= 1.0 - 1e-6:
                d_est = state.inflight_dist[i] + (
                    td_own[i][target_idx]
                    if fast_nom
                    else t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, av_in), relay_dist)
                )
                sources.append((d_est, d_est, SRC_TAIL, i, av_in))
                total_avail += av_in
        else:
            av_sur = state.ships[i] - 1.0
            if av_sur >= 1.0 - 1e-6:
                d_est = cd + (
                    td_own[i][target_idx]
                    if fast_nom
                    else t_own.dist_for_ships_with_relay_by_idx(i, target_idx, min(need, av_sur), relay_dist)
                )
                sources.append((d_est, d_est, SRC_SURPLUS, i, av_sur))
                total_avail += av_sur

    # Unified live fleet sources:
    # 1. Fleets ALREADY flying directly at target_idx (both Redirect ON and OFF, contested or not)
    # 2. Eligible redirectable friendly fleets (Redirect ON, root_player)
    if tctx.fleets:
        used_mask = state.used_fleets
        prot_mask = tctx.protected_fleet_mask
        allow_redir = tctx.allow_redirect and (player == root_player)
        for fi, pf in enumerate(tctx.fleets):
            if pf.owner != player or pf.ships < 1.0 - 1e-6 or ((used_mask >> fi) & 1):
                continue
            if pf.orig_tp_idx == target_idx:
                d_fl = pf.orig_eta[0]
                # Count ships already en route to target_idx FIRST (zero extra orders needed)
                sources.append((d_fl - 2.0 * speed, d_fl, SRC_FLEET_DIRECT, fi, pf.ships))
                total_avail += pf.ships
            elif allow_redir and not ((prot_mask >> fi) & 1):
                d_redir = _fleet_redir_dist(tctx, pf, target_idx, fast_nom=fast_nom)
                # If heading to an owned friendly hub H, only redirect directly to target_idx when
                # turning directly is meaningfully faster than landing on H and tunneling!
                if pf.orig_tp_owner == player and state.owner[pf.orig_tp_idx] == player:
                    d_via_hub = pf.orig_eta[0] + relay_dist + td_own[pf.orig_tp_idx][target_idx]
                    if d_redir >= d_via_hub - 0.5 * speed:
                        continue
                # Gentle excess-ship tiebreak so a huge combat fleet doesn't divert for a tiny
                # neutral when planets can arrive at a similar time (no hard ship-size cutoff).
                excess = max(0.0, pf.ships - need)
                sort_d = d_redir + 0.05 * speed * excess
                sources.append((sort_d, d_redir, SRC_FLEET_REDIR, fi, pf.ships))
                total_avail += pf.ships

    return sources, total_avail


def _append_future_prod_sources(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    target_idx: int,
    need: float,
    sources: List[Tuple[float, float, int, int, float]],
    total_avail: float,
) -> Tuple[List[Tuple[float, float, int, int, float]], float]:
    """Allow closer owned/planned-capture planets to contribute future production arriving by ``d_ref``.

    Never delays a capture past what immediate sources already achieve, and caps contribution so
    a single-ship capture isn't stalled unless a closer planned capture finishes strictly faster.
    """
    if not sources:
        return sources, total_avail
    sources.sort(key=lambda x: x[0])
    if need < 2.0 - 1e-6:
        return sources, total_avail
    # Determine preliminary arrival distance `d_ref` and immediate source set
    rem_chk = need
    d_ref = 0.0
    imm_planet_srcs: Set[int] = set()
    for _sd, arr_d, sk, sid, av in sources:
        if rem_chk <= 1e-6:
            break
        take = min(rem_chk, av)
        if take >= 1.0 - 1e-6:
            rem_chk -= take
            if arr_d > d_ref:
                d_ref = arr_d
            if sk == SRC_OWNED:
                imm_planet_srcs.add(sid)
    if d_ref <= 1e-6:
        return sources, total_avail

    t_own = state.t1 if player == 1 else state.t2
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    debt_map = state.prod_debt
    added = False

    for k in range(tctx.n):
        if state.owner[k] != player or k == target_idx or k in imm_planet_srcs:
            continue
        pr_k = tctx.prod[k]
        if pr_k <= 1e-6:
            continue
        # Only pull future production from planned captures (cap_dist > 0, e.g. P5) or empty/low-ship
        # closer owned planets — never let a full-garrison launcher discount its own launch!
        d_k = state.cap_dist[k] + t_own.dist_for_ships_with_relay_by_idx(k, target_idx, 1.0, relay_dist)
        if d_k >= d_ref - 0.5 * speed:
            continue
        dt_wait = (d_ref - d_k) / speed
        existing_debt = debt_map.get(k, 0.0) if debt_map else 0.0
        fp_k = math.floor(pr_k * prod_rate * dt_wait - existing_debt)
        if fp_k < 1.0:
            continue
        # Only allow full future-prod takeover (deferring all immediate sends) if planet `k`
        # alone reaches `need` strictly earlier than `d_ref - 0.5s`; otherwise leave >= 1 ship
        # for the farther immediate launch to start the synchronized multi-tick capture!
        t_all_k = d_k + ((need + existing_debt) / max(1e-6, pr_k * prod_rate)) * speed
        if t_all_k >= d_ref - 0.5 * speed:
            fp_k = min(fp_k, max(0.0, need - 1.0))
        if fp_k >= 1.0 - 1e-6:
            # Prefer future prod from closer planet `k` ahead of farther immediate legs (`d_ref`),
            # so farther planets send minimal ships while `k` finishes on a future tick!
            sources.append((d_k - 0.1 * speed, d_ref, SRC_FUTURE_PROD, k, float(fp_k)))
            total_avail += float(fp_k)
            added = True

    if added:
        sources.sort(key=lambda x: x[0])
    return sources, total_avail


def _pooled_cap_dist(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    root_player: int,
    target_idx: int,
    *,
    fast_nom: bool = False,
) -> Optional[float]:
    """Exact (or O(1) nominal ``fast_nom``) capture arrival distance pooling unified ship sources."""
    if state.owner[target_idx] != 0:
        return None
    need = state.ships[target_idx] + 1.0
    sources, total_avail = _collect_expand_sources(
        tctx, state, player, root_player, target_idx, need, fast_nom=fast_nom
    )
    if not sources:
        return None
    sources, total_avail = _append_future_prod_sources(
        tctx, state, player, target_idx, need, sources, total_avail
    )
    if total_avail < need - 1e-4:
        return None
    if len(sources) == 1:
        return sources[0][1]
    rem = need
    max_d = 0.0
    for _sd, arr_d, _sk, _id, av in sources:
        if rem <= 1e-6:
            break
        take = min(rem, av)
        if take >= 1.0 - 1e-6:
            rem -= take
            if arr_d > max_d:
                max_d = arr_d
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

    Unifies owned planets, landing tails, planned-capture surpluses, live friendly fleets
    (already targeting ``target_idx`` OR redirectable under Redirect ON), and closer planets'
    future production arriving by the wave ETA.
    Returns ``(next_state, [(src_idx_or_neg_fi, ships_taken, first_hop_idx), ...])`` where
    non-negative ``src_idx`` is a planet send and negative ``-(fi + 1)`` is fleet index ``fi``.
    """
    if state.owner[target_idx] != 0:
        return None
    neutral_cost = state.ships[target_idx]
    need = neutral_cost + 1.0
    t_own = state.t1 if player == 1 else state.t2
    res_arr = tctx.reserved_by_idx
    relay_dist = tctx.relay_dist

    sources, total_avail = _collect_expand_sources(
        tctx, state, player, root_player, target_idx, need, fast_nom=False
    )
    if not sources:
        return None
    sources, total_avail = _append_future_prod_sources(
        tctx, state, player, target_idx, need, sources, total_avail
    )
    if total_avail < need - 1e-4:
        return None

    nxt = state.clone_shallow()
    rem = need
    total_sent = 0.0
    max_d = 0.0
    legs_used: List[Tuple[int, float, int]] = []
    al = t_own.alias_idx

    for _sd, arr_d_est, src_kind, sid, avail_i in sources:
        if rem <= 1e-6:
            break
        if src_kind == SRC_FLEET_DIRECT:
            if (nxt.used_fleets >> sid) & 1:
                continue
            pf = tctx.fleets[sid]
            sent = pf.ships
            nxt.used_fleets |= 1 << sid
            total_sent += sent
            rem = max(0.0, rem - sent)
            if arr_d_est > max_d:
                max_d = arr_d_est
            legs_used.append((-(sid + 1), sent, target_idx))
            continue
        if src_kind == SRC_FLEET_REDIR:
            if (nxt.used_fleets >> sid) & 1:
                continue
            pf = tctx.fleets[sid]
            # Galcon redirects the entire fleet
            sent = pf.ships
            nxt.used_fleets |= 1 << sid
            # If this fleet was also counted in an owned hub's landing tail, deduct it cleanly
            if pf.orig_tp_owner == player and nxt.owner[pf.orig_tp_idx] == player:
                nxt.inflight_ships[pf.orig_tp_idx] = max(0.0, nxt.inflight_ships[pf.orig_tp_idx] - sent)
            total_sent += sent
            rem = max(0.0, rem - sent)
            if arr_d_est > max_d:
                max_d = arr_d_est
            legs_used.append((-(sid + 1), sent, target_idx))
            continue
        if src_kind == SRC_FUTURE_PROD:
            want = min(rem, avail_i)
            if want < 1.0 - 1e-6:
                continue
            if nxt.prod_debt is None:
                nxt.prod_debt = {}
            nxt.prod_debt[sid] = nxt.prod_debt.get(sid, 0.0) + want
            total_sent += want
            rem = max(0.0, rem - want)
            if arr_d_est > max_d:
                max_d = arr_d_est
            continue

        want = min(rem, avail_i)
        if want < 1.0 - 1e-6:
            continue
        if src_kind == SRC_TAIL:
            sent = min(want, nxt.inflight_ships[sid])
            if sent < 1.0 - 1e-6:
                continue
            nxt.inflight_ships[sid] = max(0.0, nxt.inflight_ships[sid] - sent)
            base_cd = state.inflight_dist[sid]
        elif src_kind == SRC_SURPLUS:
            sent = min(want, max(0.0, nxt.ships[sid] - 1.0))
            if sent < 1.0 - 1e-6:
                continue
            nxt.ships[sid] = max(0.0, nxt.ships[sid] - sent)
            base_cd = state.cap_dist[sid]
        else:
            # SRC_OWNED: model realistic Galcon 5%-increment send commitment
            res_i = res_arr[sid] if player == root_player else 0.0
            _pct, sent = exact_send_percent(nxt.ships[sid], want, res_i)
            if sent < 1.0 - 1e-6:
                continue
            nxt.ships[sid] = max(0.0, nxt.ships[sid] - sent)
            base_cd = 0.0

        total_sent += sent
        rem = max(0.0, rem - sent)
        d_dir = tctx.geom.fleet_direct_dist_by_idx(sid, target_idx, sent)
        d_tun = t_own.dist_for_ships_with_relay_by_idx(sid, target_idx, sent, relay_dist)
        hop_idx = al[sid][target_idx] if (d_tun < d_dir - 1e-3 and nxt.owner[al[sid][target_idx]] == player) else target_idx
        arr_d = base_cd + d_tun
        if arr_d > max_d:
            max_d = arr_d
        legs_used.append((sid, sent, hop_idx))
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


def _chronological_neutral_flip(
    neutral_ships: float,
    tl: object,
    extra_my_inc: float,
    my_player: int,
    opp_player: int,
) -> Tuple[int, float, float, Tuple[Tuple[float, float], ...]]:
    """Determine which player FIRST flips a neutral planet chronologically from ``tl.arrivals``.

    Returns ``(first_owner, flip_eta_sec, flip_surviving_ships, my_arrivals_tuple)``.
    Preserves ALL arrival buckets (5-point Gaussian spread) belonging to the capturing side's
    uncontested pre-impact wave so zero fleet ships are ever dropped!
    """
    arrivals = list(getattr(tl, "arrivals", ()))
    my_arrs: List[Tuple[float, float]] = []
    en_arrs: List[Tuple[float, float]] = []
    for a in arrivals:
        eta = float(a.eta)
        sh = float(a.ships)
        ow = int(a.owner)
        if sh <= 1e-9:
            continue
        if ow == my_player:
            my_arrs.append((eta, sh))
        elif ow == opp_player:
            en_arrs.append((eta, sh))
    if extra_my_inc > 1e-6:
        my_arrs.append((0.5, float(extra_my_inc)))
    my_arrs.sort(key=lambda x: x[0])
    en_arrs.sort(key=lambda x: x[0])

    # Uncontested friendly capture: keep exact tl.final_ships + full wave arrival ETA
    if not en_arrs:
        tot_my = sum(sh for _, sh in my_arrs)
        if getattr(tl, "final_owner", 0) == my_player:
            fin_sh = max(1.0, float(getattr(tl, "final_ships", 1.0)) + float(extra_my_inc))
            cap_eta = my_arrs[-1][0] if my_arrs else 0.5
            return my_player, cap_eta, fin_sh, tuple(my_arrs)
        if tot_my >= float(neutral_ships) + 0.5:
            cap_eta = my_arrs[-1][0] if my_arrs else 0.5
            return my_player, cap_eta, max(1.0, tot_my - float(neutral_ships)), tuple(my_arrs)
        return 0, 0.0, 0.0, tuple(my_arrs)

    # Uncontested enemy capture: keep exact tl.final_ships + full enemy wave arrival ETA
    if not my_arrs:
        if getattr(tl, "final_owner", 0) == opp_player:
            fin_sh = max(1.0, float(getattr(tl, "final_ships", 1.0)))
            cap_eta = en_arrs[-1][0] if en_arrs else 0.5
            return opp_player, cap_eta, fin_sh, ()
        tot_en = sum(sh for _, sh in en_arrs)
        if tot_en >= float(neutral_ships) + 0.5:
            cap_eta = en_arrs[-1][0] if en_arrs else 0.5
            return opp_player, cap_eta, max(1.0, tot_en - float(neutral_ships)), ()
        return 0, 0.0, 0.0, ()

    # Contested neutral (both players have incoming fleets):
    # Check if our friendly arrivals strictly before the enemy's first arrival flip the neutral!
    first_en_eta = en_arrs[0][0]
    my_before_en = [(eta, sh) for eta, sh in my_arrs if eta < first_en_eta - 1e-6]
    tot_my_before = sum(sh for _, sh in my_before_en)
    if tot_my_before > float(neutral_ships) + 1e-6:
        # Include ALL friendly buckets arriving before enemy arrives so no ships vanish!
        cap_eta = my_before_en[-1][0]
        return my_player, cap_eta, max(1.0, tot_my_before - float(neutral_ships)), tuple(my_arrs)

    # Check if enemy arrivals strictly before our first arrival flip the neutral!
    first_my_eta = my_arrs[0][0]
    en_before_my = [(eta, sh) for eta, sh in en_arrs if eta < first_my_eta - 1e-6]
    tot_en_before = sum(sh for _, sh in en_before_my)
    if tot_en_before > float(neutral_ships) + 1e-6:
        cap_eta = en_before_my[-1][0]
        return opp_player, cap_eta, max(1.0, tot_en_before - float(neutral_ships)), tuple(my_arrs)

    return 0, 0.0, 0.0, tuple(my_arrs)


def build_expand_state(
    ctx: HiveContext,
    tcache: TunnelCache,
    *,
    horizon_T: float,
    full_attack_horizon_mult: float,
    conditional_mirror_pids: Set[int],
    absorb_enemy_neutrals: Optional[bool] = None,
    absorb_enemy_pids: Optional[Set[int]] = None,
    max_enemy_hold_alpha: float = 0.0,
    active_relay_hubs: Optional[Set[int]] = None,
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

    # Home-to-home flight time (s) between each player's highest-prod owned planet
    p1_home_idx = -1
    p1_home_prod = -1.0
    p2_home_idx = -1
    p2_home_prod = -1.0
    for idx, pid in enumerate(pids):
        p = sim.planets[pid]
        if p.owner == 1 and prod[idx] > p1_home_prod:
            p1_home_prod = prod[idx]
            p1_home_idx = idx
        elif p.owner == 2 and prod[idx] > p2_home_prod:
            p2_home_prod = prod[idx]
            p2_home_idx = idx
    if p1_home_idx >= 0 and p2_home_idx >= 0:
        home_dist_sec = max(2.0, math.hypot(xs[p1_home_idx] - xs[p2_home_idx], ys[p1_home_idx] - ys[p2_home_idx]) / speed)
    else:
        home_dist_sec = 8.0
    # Consecutive enemy hold cutoff: max(4.0s, alpha * home_dist) when enabled (>0), so brief
    # contested center fights or enemy float-over recaptures still hold cleanly while long enemy
    # holds on freshly captured neutrals trigger production cutoff & ambush-gift penalty.
    max_enemy_hold_sec = (
        max(4.0, float(max_enemy_hold_alpha) * home_dist_sec) if float(max_enemy_hold_alpha) > 0.0 else 0.0
    )

    # Pre-collect currently owned friendly planets with spare ships for O(k) beat-enemy checks
    my_live_owned: List[Tuple[int, float]] = []
    for idx, pid in enumerate(pids):
        p = sim.planets[pid]
        if p.owner == ctx.player:
            av = float(ctx.live_ships.get(pid, p.ships)) - reserved_by_idx[idx]
            if av >= 1.0 - 1e-6:
                my_live_owned.append((idx, av))
    my_td_base = ctx.my_tunnels.tunnel_dist if ctx.my_tunnels is not None else geom.direct_dist

    def _can_beat_enemy_capture(target_idx: int, neutral_ships: float, en_flip_eta: float) -> bool:
        need = neutral_ships + 1.0
        cands = sorted(((my_td_base[si][target_idx], av) for si, av in my_live_owned), key=lambda x: x[0])
        rem = need
        max_d = 0.0
        for d_s, av in cands:
            if rem <= 1e-6:
                break
            take = min(rem, av)
            if take >= 1.0 - 1e-6:
                rem -= take
                if d_s > max_d:
                    max_d = d_s
        if rem > 1e-2:
            return False
        return (max_d / speed) < (en_flip_eta - tick_dt)

    owner = [0] * n
    ships = [0.0] * n
    cap_dist = [0.0] * n
    inflight_ships = [0.0] * n
    inflight_dist = [0.0] * n
    absorbed_my_neutral_ids: Set[int] = set()
    absorbed_en_neutral_ids: Set[int] = set()
    my_inflight_neutral_caps: List[Tuple[int, float, float, Tuple[Tuple[float, float], ...]]] = []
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
                absorbed_my_neutral_ids.add(pid)
                (p1_extra if ctx.player == 1 else p2_extra).append(pid)
            else:
                tl = ctx.timelines[pid]
                extra_my = float(ctx.extra_inc_my.get(pid, 0.0))
                already_inc = tl.inc_friendly + extra_my
                flip_own, flip_eta, flip_sh, my_arrs = _chronological_neutral_flip(
                    float(p.ships), tl, extra_my, ctx.player, ctx.opp
                )
                if flip_own == ctx.player:
                    # Our incoming fleets flip this neutral BEFORE any enemy fleet arrives!
                    # Absorb ONLY our friendly fleets into the capture; any distant incoming enemy
                    # fleets remain live in `tctx.fleets` so Full-Attack sees the real fight.
                    owner[idx] = ctx.player
                    ships[idx] = max(1.0, float(flip_sh))
                    cap_dist[idx] = flip_eta * speed
                    absorbed_my_neutral_ids.add(pid)
                    (p1_extra if ctx.player == 1 else p2_extra).append(pid)
                    if prod[idx] > 1e-6 and my_arrs:
                        # Compute the EARLIEST flip ETA (when cumulative friendly arrivals first
                        # cross neutral_ships + 1) so follow-up relay tails never trigger false acceleration!
                        cum_sh = 0.0
                        first_flip_eta = flip_eta
                        for a_eta, a_sh in my_arrs:
                            cum_sh += a_sh
                            if cum_sh >= float(p.ships) + 0.5:
                                first_flip_eta = a_eta
                                break
                        if first_flip_eta > 0.75:
                            my_inflight_neutral_caps.append((idx, first_flip_eta * speed, already_inc, my_arrs))
                elif (
                    flip_own == ctx.opp
                    and (absorb_en if absorb_enemy_pids is None else (pid in absorb_enemy_pids))
                    and tl.inc_friendly <= 1e-6
                    and not _can_beat_enemy_capture(idx, float(p.ships), flip_eta)
                ):
                    # Enemy genuinely captures this neutral before we can reach it.
                    owner[idx] = ctx.opp
                    ships[idx] = max(1.0, float(flip_sh))
                    cap_dist[idx] = flip_eta * speed
                    absorbed_en_neutral_ids.add(pid)
                    (p1_extra if ctx.opp == 1 else p2_extra).append(pid)
                else:
                    # Capturable neutral (including enemy-targeted neutrals we can beat the enemy to,
                    # and partially-covered neutrals whose friendly fleets act as unified fleet sources!).
                    owner[idx] = 0
                    if already_inc >= float(p.ships) + 0.5 and flip_own != ctx.player:
                        blocked_expand.add(idx)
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

    relay_hubs = active_relay_hubs or set()
    fleets: List[_PreFleet] = []
    protected_fleet_mask = 0
    for fl in sim.fleets.values():
        if fl.ships <= 0.0:
            continue
        tp = sim.planets.get(fl.target)
        if tp is None:
            continue
        if fl.owner == ctx.player and tp.id in absorbed_my_neutral_ids:
            continue
        if fl.owner == ctx.opp and tp.id in absorbed_en_neutral_ids:
            continue
        tp_idx = id_to_idx[tp.id]
        t_tp, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(fl, tp, sim, include_turn=False)
        orig_eta = (t_tp * speed, h_f * speed, h_t * speed)
        fi = len(fleets)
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
        # Protect fleets that must not be redirected onto a DIFFERENT neutral:
        # - already redirected this tick
        # - conditional mirror or active relay hub fleets
        # - defending a friendly planet under enemy attack
        # - partial capture fleets already flying to a neutral (unless enemy beats them there)
        if fl.owner == ctx.player:
            tl_tp = ctx.timelines.get(tp.id)
            if (
                fl.id in ctx.redirected_fleets
                or tp.id in conditional_mirror_pids
                or tp.id in relay_hubs
                or (tp.owner == ctx.player and tl_tp is not None and tl_tp.inc_enemy > 1e-6)
                or (tp.owner == 0 and (tl_tp is None or tl_tp.final_owner != ctx.opp))
            ):
                protected_fleet_mask |= 1 << fi

    # Same-tick Round-0 sends (e.g., DefendMind / FeedFrontMind / AttackMind) are already
    # deducted from ctx.live_ships[src_id] but not yet in sim.fleets — represent any unabsorbed
    # pending sends as virtual _PreFleets so those ships never vanish in Round-1 Full-Attack!
    for ps_i, (src_id, dst_id, sent_ships) in enumerate(ctx.pending_sends):
        if sent_ships <= 1e-6 or dst_id in absorbed_my_neutral_ids:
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
        fi = len(fleets)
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
        protected_fleet_mask |= 1 << fi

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
        home_dist_sec=home_dist_sec,
        max_enemy_hold_sec=max_enemy_hold_sec,
        protected_fleet_mask=protected_fleet_mask,
        my_inflight_neutral_caps=tuple(my_inflight_neutral_caps),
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
