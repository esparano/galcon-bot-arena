"""Expansion evaluation, Step 1 guaranteed captures, and Step 2 2-pass minimax search."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from galcon_bot_arena.sim import PRODUCTION_DIVISOR

from ..core import HiveContext
from ..tunnels import fleet_calibrated_eta_and_spread
from .combat import _check_condition1_safety
from .state import _ExpandState, _TickExpandCtx, _apply_expand, _pooled_cap_dist


def _state_d_com(tctx: _TickExpandCtx, state: _ExpandState, player: int) -> float:
    """Flight time (seconds) between both players' production-weighted Centers of Production in ``state``."""
    opp = 2 if player == 1 else 1
    xs = tctx.xs
    ys = tctx.ys
    prod = tctx.prod
    owners = state.owner
    my_wx = my_wy = my_w = 0.0
    en_wx = en_wy = en_w = 0.0
    for i in range(tctx.n):
        ow = owners[i]
        if ow == 0:
            continue
        w = prod[i] if prod[i] > 1.0 else 1.0
        if ow == player:
            my_wx += xs[i] * w
            my_wy += ys[i] * w
            my_w += w
        elif ow == opp:
            en_wx += xs[i] * w
            en_wy += ys[i] * w
            en_w += w
    if my_w <= 0.0 or en_w <= 0.0:
        return 8.0
    return max(1.0, math.hypot(my_wx / my_w - en_wx / en_w, my_wy / my_w - en_wy / en_w) / tctx.speed)


def _eval_leaf_score(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    max_player: int,
    w_ship: float = 0.5,
    eval_horizon: Optional[float] = None,
) -> float:
    """Leaf evaluation in exact ship units over ``T = 2 * d_CoM`` (the dynamic resolution horizon):

        sum_my (prod/50) * max(0, T - t_cap) - sum_en (prod/50) * max(0, T - t_cap)
        + (2 * w_ship) * (my_ships - en_ships)

    At default ``w_ship = 0.5``, ``2 * w_ship = 1.0``, giving exact projected net ships at
    ``T = 2 * d_CoM``. Passing ``eval_horizon`` fixed from root prevents players from artificially
    gaming the leaf score by retreating their Center of Production away from the enemy.
    """
    opp = 2 if max_player == 1 else 1
    h_sec = (2.0 * _state_d_com(tctx, state, max_player)) if eval_horizon is None else float(eval_horizon)
    ship_w = 2.0 * float(w_ship)
    speed = tctx.speed
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    prod = tctx.prod
    owners = state.owner
    ships_arr = state.ships
    inc_arr = state.inflight_ships
    cap_d_arr = state.cap_dist
    score = 0.0
    for i in range(tctx.n):
        ow = owners[i]
        if ow == 0:
            continue
        t_cap = cap_d_arr[i] / speed
        regen = (prod[i] * prod_rate) * max(0.0, h_sec - t_cap)
        sh = ships_arr[i] + inc_arr[i]
        val = regen + ship_w * sh
        if ow == max_player:
            score += val
        elif ow == opp:
            score -= val
    # Exact ship conservation for unconsumed live fleets not already counted in inflight_ships
    if tctx.fleets:
        used_mask = state.used_fleets
        init_inc = tctx.init_owned_inc_ships
        for fi, pf in enumerate(tctx.fleets):
            if (used_mask >> fi) & 1:
                continue
            if pf.orig_tp_owner == pf.owner and init_inc[pf.orig_tp_idx] > 1e-6:
                continue
            if pf.owner == max_player:
                score += ship_w * pf.ships
            elif pf.owner == opp:
                score -= ship_w * pf.ships
    # Exact ship conservation for promised future production debt
    if state.prod_debt:
        for k_idx, debt in state.prod_debt.items():
            if debt <= 1e-6:
                continue
            if owners[k_idx] == max_player:
                score -= ship_w * debt
            elif owners[k_idx] == opp:
                score += ship_w * debt
    return score


def _candidate_neutrals(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    root_player: int,
    horizon_T: float = 20.0,
    top_k: Optional[int] = None,
    *,
    w_ship: float = 0.5,
) -> List[Tuple[int, float]]:
    """Return affordable reachable neutrals as ``[(idx, solo_gain), ...]`` sorted descending (highest = best).

    No enemy-distance cutoff is applied here — cheap/free neutrals near an enemy planet or
    outpost stay in the candidate pool and are vetted by the exact Full-Attack + recuperation
    check in ``step2_pick_next``.
    Ordering uses the exact same ship-unit formula as the leaf evaluation (single-move gain
    with ``d_CoM_new`` including ``p`` and all currently pondered planets):
        solo_gain(p) = (prod_p / 50) * max(0, d_CoM_new(p) - t_cap(p)) - w_ship * ships_p
    Candidates with ``solo_gain <= 0`` are skipped automatically before Full-Attack.
    """
    opp = 2 if player == 1 else 1
    res_arr = tctx.reserved_by_idx
    prod = tctx.prod
    xs = tctx.xs
    ys = tctx.ys

    my_idxs: List[int] = []
    my_prod_sum = 0.0
    my_wx = my_wy = 0.0
    avail = 0.0
    en_idxs: List[int] = []
    en_prod_sum = 0.0
    en_wx = en_wy = 0.0
    for i in range(tctx.n):
        ow = state.owner[i]
        if ow == player:
            my_idxs.append(i)
            w = max(1.0, prod[i])
            my_prod_sum += w
            my_wx += xs[i] * w
            my_wy += ys[i] * w
            cd = state.cap_dist[i]
            if cd <= 1e-6:
                av = max(0.0, state.ships[i] - (res_arr[i] if player == root_player else 0.0)) + state.inflight_ships[i]
            else:
                av = max(0.0, state.ships[i] - 1.0)
            avail += av
        elif ow == opp:
            en_idxs.append(i)
            w = max(1.0, prod[i])
            en_prod_sum += w
            en_wx += xs[i] * w
            en_wy += ys[i] * w
    # Count eligible live fleet ships (already targeting a neutral or redirectable) in avail!
    fleet_avail_global = 0.0
    fleet_avail_by_target: Dict[int, float] = {}
    if tctx.fleets:
        used_mask = state.used_fleets
        prot_mask = tctx.protected_fleet_mask
        allow_redir = tctx.allow_redirect and (player == root_player)
        for fi, pf in enumerate(tctx.fleets):
            if pf.owner != player or pf.ships < 1.0 - 1e-6 or ((used_mask >> fi) & 1):
                continue
            if pf.orig_tp_owner == 0 and state.owner[pf.orig_tp_idx] == 0:
                fleet_avail_by_target[pf.orig_tp_idx] = fleet_avail_by_target.get(pf.orig_tp_idx, 0.0) + pf.ships
            if allow_redir and not ((prot_mask >> fi) & 1):
                if not (pf.orig_tp_owner == player and tctx.init_owned_inc_ships[pf.orig_tp_idx] > 1e-6):
                    fleet_avail_global += pf.ships
    if not my_idxs and fleet_avail_global < 1.0 and not fleet_avail_by_target:
        return []
    if avail + fleet_avail_global < 1.0 and not fleet_avail_by_target:
        return []

    speed = tctx.speed
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    inv_en_p = 1.0 / max(1.0, en_prod_sum) if en_idxs else 0.0
    ex = en_wx * inv_en_p if en_idxs else 0.0
    ey = en_wy * inv_en_p if en_idxs else 0.0

    # Generous upper bound on future production from owned/planned planets over ~4s so
    # `_pooled_cap_dist` can accurately evaluate coordinated future-prod captures!
    future_prod_ub = my_prod_sum * prod_rate * 4.0

    scored: List[Tuple[float, int]] = []
    blocked = tctx.blocked_expand_idxs if player == root_player else ()
    for i in range(tctx.n):
        if state.owner[i] != 0 or prod[i] <= 1e-6 or (blocked and i in blocked):
            continue
        cost_ships = state.ships[i]
        avail_i = avail + fleet_avail_global + fleet_avail_by_target.get(i, 0.0) + future_prod_ub
        if cost_ships + 1.0 > avail_i + 1e-4:
            continue

        d_cap = _pooled_cap_dist(tctx, state, player, root_player, i, fast_nom=True)
        if d_cap is None:
            continue
        t_cap = d_cap / speed

        if en_idxs:
            wi = max(1.0, prod[i])
            nw = my_prod_sum + wi
            nx = (my_wx + xs[i] * wi) / nw
            ny = (my_wy + ys[i] * wi) / nw
            d_com_new = max(1.0, math.hypot(nx - ex, ny - ey) / speed)
        else:
            d_com_new = 8.0

        solo_gain = (prod[i] * prod_rate) * max(0.0, 2.0 * d_com_new - t_cap) - (2.0 * w_ship) * cost_ships
        if solo_gain <= 0.0:
            continue
        scored.append((solo_gain, i))

    if not scored:
        return []
    scored.sort(key=lambda x: -x[0])
    out = [(idx, sg) for sg, idx in scored]
    return out[:top_k] if top_k is not None else out


def _eval_horizon_lead(tctx: _TickExpandCtx, state: _ExpandState, max_player: int, horizon_T: float) -> float:
    """Exact projected ship lead at horizon T (retained for diagnostics/tests)."""
    opp = 2 if max_player == 1 else 1
    speed = tctx.speed
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    score = 0.0
    for i in range(tctx.n):
        ow = state.owner[i]
        if ow == 0:
            continue
        t_cap = state.cap_dist[i] / speed
        val = state.ships[i] + state.inflight_ships[i] + (tctx.prod[i] * prod_rate) * max(0.0, horizon_T - t_cap)
        if ow == max_player:
            score += val
        elif ow == opp:
            score -= val
    return score


def _eval_economy(tctx: _TickExpandCtx, state: _ExpandState, max_player: int, tau: float) -> float:
    """Backwards-compatible alias evaluating projected ship lead at horizon ``tau``."""
    return _eval_horizon_lead(tctx, state, max_player, tau)


def _find_step1_guaranteed_neutral(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    player: int,
    root_player: int,
    margin: float,
) -> Optional[int]:
    """Step 1: Find the best affordable neutral that produces MORE than its true cost before enemy arrives.

    Uses exact pooled closest-sources ``t_cap`` and zero Full-Attack calls.
    """
    opp = 2 if player == 1 else 1
    t_own = state.t1 if player == 1 else state.t2
    t_opp = state.t2 if player == 1 else state.t1
    speed = tctx.speed
    relay_dist = tctx.relay_dist
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    res_arr = tctx.reserved_by_idx

    my_idxs = [i for i in range(tctx.n) if state.owner[i] == player]
    en_idxs = [i for i in range(tctx.n) if state.owner[i] == opp]
    if not my_idxs or not en_idxs:
        return None

    avail = 0.0
    for i in my_idxs:
        cd = state.cap_dist[i]
        if cd <= 1e-6:
            avail += max(0.0, state.ships[i] - (res_arr[i] if player == root_player else 0.0)) + state.inflight_ships[i]
        else:
            avail += max(0.0, state.ships[i] - 1.0)
    fleet_avail_global = 0.0
    fleet_avail_by_target: Dict[int, float] = {}
    if tctx.fleets:
        used_mask = state.used_fleets
        prot_mask = tctx.protected_fleet_mask
        allow_redir = tctx.allow_redirect and (player == root_player)
        for fi, pf in enumerate(tctx.fleets):
            if pf.owner != player or pf.ships < 1.0 - 1e-6 or ((used_mask >> fi) & 1):
                continue
            if pf.orig_tp_owner == 0 and state.owner[pf.orig_tp_idx] == 0:
                fleet_avail_by_target[pf.orig_tp_idx] = fleet_avail_by_target.get(pf.orig_tp_idx, 0.0) + pf.ships
            if allow_redir and not ((prot_mask >> fi) & 1):
                if not (pf.orig_tp_owner == player and tctx.init_owned_inc_ships[pf.orig_tp_idx] > 1e-6):
                    fleet_avail_global += pf.ships
    if avail + fleet_avail_global < 1.0 and not fleet_avail_by_target:
        return None

    home_idx = max(my_idxs, key=lambda idx: tctx.prod[idx])

    def earliest_enemy_eta(target_idx: int) -> float:
        best_t = float("inf")
        for ei in en_idxs:
            sh = max(10.0, state.ships[ei])
            t_e = (state.cap_dist[ei] + t_opp.dist_for_ships_with_relay_by_idx(ei, target_idx, sh, relay_dist)) / speed
            if t_e < best_t:
                best_t = t_e
        if tctx.fleets:
            target_p = tctx.sim.planets[tctx.planet_ids[target_idx]]
            for pf in tctx.fleets:
                if pf.owner != opp or pf.ships < 3.0:
                    continue
                if pf.orig_tp_idx == target_idx or tctx.allow_redirect:
                    eta_tup = pf.redir_cache.get(target_idx)
                    if eta_tup is None:
                        t_m, h_f, h_t, obs_dt = fleet_calibrated_eta_and_spread(
                            pf.fleet_obj, target_p, tctx.sim, include_turn=(pf.orig_tp_idx != target_idx)
                        )
                        eta_tup = (t_m * speed, h_f * speed, h_t * speed, obs_dt * speed)
                        pf.redir_cache[target_idx] = eta_tup
                    t_fl = eta_tup[0] / speed
                    if t_fl < best_t:
                        best_t = t_fl
        return best_t

    t_en_home = earliest_enemy_eta(home_idx)
    best_idx: Optional[int] = None
    best_profit = 0.5  # strictly produces more than its true ship cost before enemy arrives

    blocked = tctx.blocked_expand_idxs if player == root_player else ()
    for i in range(tctx.n):
        if state.owner[i] != 0 or (blocked and i in blocked):
            continue
        cost_ships = state.ships[i]
        if cost_ships + 1.0 > avail + fleet_avail_global + fleet_avail_by_target.get(i, 0.0) + 1e-4:
            continue
        rate = tctx.prod[i] * prod_rate
        if rate <= 1e-6:
            continue
        d_cap = _pooled_cap_dist(tctx, state, player, root_player, i)
        if d_cap is None:
            continue
        t_cap = d_cap / speed
        t_en_n = earliest_enemy_eta(i)
        if t_en_n <= t_cap + 0.5:
            continue
        t_back = t_own.small_dist_with_relay_by_idx(i, home_idx, relay_dist) / speed
        prod_at_n = rate * max(0.0, t_en_n - t_cap)
        prod_at_home = rate * max(0.0, t_en_home - (t_cap + t_back))
        guaranteed_profit = min(prod_at_n, prod_at_home) - cost_ships
        if guaranteed_profit > best_profit:
            best_profit = guaranteed_profit
            best_idx = i

    return best_idx


def step2_pick_next(
    tctx: _TickExpandCtx,
    state: _ExpandState,
    max_player: int,
    horizon_T: float,
    margin: float,
    *,
    depth: int,
    tail_plies: int,
    w_ship: float,
    top_k: int,
    inner_top_k: int,
    pass_delay_sec: Optional[float],
    redir_fork_scale: float,
    tunnel_bound_cushion: float,
    flip_zone_buffer: float,
    max_cond1_calls: int,
    time_budget_ms: float,
    budget_grace_frac: float,
    budget_grace_max_ms: float,
    budget_grace_max_calls: int,
    safety_cache: Optional[
        Dict[
            Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
            Tuple[bool, float, int],
        ]
    ] = None,
    budget_state: Optional[List[float]] = None,
    commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None,
    commit_safety_cache: Optional[
        Dict[
            Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
            Tuple[bool, float, int],
        ]
    ] = None,
    root_scores_out: Optional[Dict[int, float]] = None,
) -> Tuple[Optional[int], float, float, float, List[int]]:
    """Phase 3 Step 2 selector: solo-gain ordering + 2-consecutive-passes minimax in ship units.

    Returns ``(best_idx, best_val, pass_val, best_wmin, nash_pv_my_idxs)``.
    When ``root_scores_out`` is provided, populates ``{cand_idx: max(0.0, val - pass_val)}``
    using apples-to-apples root evaluations so multi-step emitted actions share a consistent
    starting-board priority scale.
    """
    search_depth = max(2, int(depth))
    eff_w_ship = float(w_ship)
    opp = 2 if max_player == 1 else 1
    speed = tctx.speed
    root_eval_h = 2.0 * _state_d_com(tctx, state, max_player)
    eff_pass_delay_sec = tctx.tick_dt if pass_delay_sec is None else pass_delay_sec
    pass_delay_dist = eff_pass_delay_sec * speed
    ply_step_dist = tctx.tick_dt * speed
    # Track neutrals where enemy already has an in-flight fleet capturing them in commit_world.
    # Delaying capture on deeper plies past enemy's arrival distance forfeits the race to enemy!
    enemy_inflight_caps: Dict[int, float] = {}
    if commit_world is not None:
        _tc_cw, _rt_cw, _m_cw = commit_world
        for _j in range(tctx.n):
            if state.owner[_j] == 0 and _rt_cw.owner[_j] == opp:
                enemy_inflight_caps[_j] = _rt_cw.cap_dist[_j]
    if safety_cache is None:
        safety_cache = {}
    if commit_safety_cache is None:
        commit_safety_cache = {}
    has_inflight = any(s > 1e-6 for s in tctx.init_owned_inc_ships)
    # budget_state = [cond1_calls_used, soft_deadline, hard_deadline]
    grace_sec = min(budget_grace_max_ms, time_budget_ms * budget_grace_frac) * 0.001
    if budget_state is None:
        soft_dl = time.perf_counter() + time_budget_ms * 0.001
        budget_state = [0.0, soft_dl, soft_dl + grace_sec]
    elif len(budget_state) < 3:
        budget_state.append(budget_state[1] + grace_sec)
    soft_max_calls = float(max_cond1_calls)
    hard_max_calls = [
        soft_max_calls + min(float(budget_grace_max_calls), float(int(soft_max_calls * budget_grace_frac)))
    ]
    hard_aborted = [False]

    def soft_budget_exhausted() -> bool:
        return budget_state[0] >= soft_max_calls or time.perf_counter() >= budget_state[1]

    def hard_budget_exhausted() -> bool:
        return budget_state[0] >= hard_max_calls[0] or time.perf_counter() >= budget_state[2]

    def cached_cond1(
        st: _ExpandState, pl: int, gained_idx: int = -1, gained_cost: float = 0.0
    ) -> Tuple[bool, float, int]:
        key = (
            pl,
            gained_idx,
            st.used_fleets,
            tuple(st.owner),
            tuple(int(round(s)) for s in st.ships),
            tuple(int(round(c)) for c in st.cap_dist),
            tuple(int(round(s)) for s in st.inflight_ships) if has_inflight else (),
            tuple(sorted((k, int(round(v))) for k, v in st.prod_debt.items())) if st.prod_debt else (),
        )
        res = safety_cache.get(key)
        if res is not None:
            return res
        budget_state[0] += 1.0
        res = _check_condition1_safety(
            tctx,
            st,
            pl,
            margin=margin,
            gained_idx=gained_idx,
            gained_cost=gained_cost,
            root_player=max_player,
            redir_fork_scale=redir_fork_scale,
            tunnel_bound_cushion=tunnel_bound_cushion,
        )
        safety_cache[key] = res
        return res

    greedy_cache: Dict[tuple, Optional[Tuple[int, _ExpandState]]] = {}

    def greedy_best_safe(
        st: _ExpandState, pl: int, delay_dist: float, *, max_raw: int = 6
    ) -> Optional[Tuple[int, _ExpandState]]:
        """K = 1 greedy ply (memoized per-tick): highest single-move ship-unit gain safe candidate."""
        gkey = (
            pl,
            int(round(delay_dist)),
            st.used_fleets,
            tuple(st.owner),
            tuple(int(round(s)) for s in st.ships),
            tuple(int(round(c)) for c in st.cap_dist),
            tuple(int(round(s)) for s in st.inflight_ships) if has_inflight else (),
            tuple(sorted((k, int(round(v))) for k, v in st.prod_debt.items())) if st.prod_debt else (),
        )
        if gkey in greedy_cache:
            return greedy_cache[gkey]
        raw_cands = _candidate_neutrals(tctx, st, pl, max_player, horizon_T, top_k=max_raw, w_ship=eff_w_ship)
        hit: Optional[Tuple[int, _ExpandState]] = None
        for ci, _sg in raw_cands:
            if hard_budget_exhausted():
                hard_aborted[0] = True
                return None
            applied = _apply_expand(tctx, st, pl, max_player, ci, delay_dist)
            if applied is None:
                continue
            nxt, _ = applied
            # Race urgency: if enemy already has an in-flight fleet heading to `ci` and waiting
            # until this ply makes us arrive slower than enemy's fleet, enemy wins `ci` first!
            if pl == max_player and ci in enemy_inflight_caps:
                if nxt.cap_dist[ci] >= enemy_inflight_caps[ci] - 1e-3:
                    continue
            safe, _wmin, _ = cached_cond1(nxt, pl, gained_idx=ci, gained_cost=st.ships[ci])
            if safe:
                hit = (ci, nxt)
                break
        greedy_cache[gkey] = hit
        return hit

    def tail_rollout(
        st: _ExpandState,
        turn: int,
        prev_passed: bool,
        delay_1: float,
        delay_2: float,
        max_tail: int,
        *,
        record_my_moves: Optional[List[int]] = None,
    ) -> float:
        """Branching-factor-1 Nash tail rollout after Ply 4 until 2 consecutive passes."""
        cur_st = st
        cur_turn = turn
        consec_pass = 1 if prev_passed else 0
        d1 = delay_1
        d2 = delay_2
        for _ in range(max_tail):
            if hard_budget_exhausted():
                hard_aborted[0] = True
                break
            my_delay = d1 if cur_turn == 1 else d2
            best_m = greedy_best_safe(cur_st, cur_turn, my_delay)
            if best_m is None:
                consec_pass += 1
                if consec_pass >= 2:
                    break
                if cur_turn == 1:
                    d1 += pass_delay_dist
                else:
                    d2 += pass_delay_dist
            else:
                consec_pass = 0
                ci, nxt = best_m
                if record_my_moves is not None and cur_turn == max_player:
                    record_my_moves.append(ci)
                cur_st = nxt
                if cur_turn == 1:
                    d1 += ply_step_dist
                else:
                    d2 += ply_step_dist
            cur_turn = 2 if cur_turn == 1 else 1
        return _eval_leaf_score(tctx, cur_st, max_player, eff_w_ship, eval_horizon=root_eval_h)

    def ab_inner(
        st: _ExpandState,
        plies_left: int,
        turn: int,
        alpha: float,
        beta: float,
        prev_passed: bool,
        delay_1: float,
        delay_2: float,
    ) -> float:
        """Inner 2-consecutive-passes alpha-beta (best_move before PASS) -> branching-factor-1 Nash tail."""
        if hard_budget_exhausted():
            hard_aborted[0] = True
            return _eval_leaf_score(tctx, st, max_player, eff_w_ship, eval_horizon=root_eval_h)
        if plies_left <= 0:
            if tail_plies > 0:
                return tail_rollout(st, turn, prev_passed, delay_1, delay_2, tail_plies)
            return _eval_leaf_score(tctx, st, max_player, eff_w_ship, eval_horizon=root_eval_h)

        is_max = turn == max_player
        other = opp if is_max else max_player
        my_delay = delay_1 if turn == 1 else delay_2

        # Branch 1 (searched FIRST for tighter alpha-beta cutoffs): Best safe move (`K = 1`)
        best = -1e9 if is_max else 1e9
        best_m = greedy_best_safe(st, turn, my_delay)
        if best_m is not None:
            _ci, nxt = best_m
            n_d1 = delay_1 + (ply_step_dist if turn == 1 else 0.0)
            n_d2 = delay_2 + (ply_step_dist if turn == 2 else 0.0)
            best = ab_inner(nxt, plies_left - 1, other, alpha, beta, False, n_d1, n_d2)
            if is_max:
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    return best
            else:
                if best < beta:
                    beta = best
                if alpha >= beta:
                    return best

        # Branch 2: PASS (if opponent just passed -> 2 consecutive passes = instant O(1) terminal leaf!)
        if prev_passed:
            pass_v = _eval_leaf_score(tctx, st, max_player, eff_w_ship, eval_horizon=root_eval_h)
        elif hard_budget_exhausted():
            hard_aborted[0] = True
            pass_v = _eval_leaf_score(tctx, st, max_player, eff_w_ship, eval_horizon=root_eval_h)
        else:
            p_d1 = delay_1 + pass_delay_dist if turn == 1 else delay_1
            p_d2 = delay_2 + pass_delay_dist if turn == 2 else delay_2
            pass_v = ab_inner(st, plies_left - 1, other, alpha, beta, True, p_d1, p_d2)

        if is_max:
            return pass_v if pass_v > best else best
        return pass_v if pass_v < best else best

    root_safe, root_wmin, _ = cached_cond1(state, max_player)
    # Collect up to `top_k` (default 6) safe root candidates in solo-gain order (unsafe never consume slots!).
    # Even when standing still (root) already loses a Full-Attack, a cheap high-prod neutral can
    # still be taken if it does not flip/worsen any already-losing planet (relative non-worsening check)
    # while holding/recuperating itself — skipping neutrals that can't even pay back 1x cost in O(1).
    raw_root = _candidate_neutrals(tctx, state, max_player, max_player, horizon_T, top_k=None, w_ship=eff_w_ship)
    t_payback_win = 0.0
    root_baseline_eff: Optional[Dict[int, float]] = None
    if not root_safe and raw_root:
        d_com_root = _state_d_com(tctx, state, max_player)
        t_payback_win = max(2.0 * d_com_root, d_com_root + (tctx.settle_dist / tctx.speed))
        root_baseline_eff = {}
        budget_state[0] += 1.0
        _check_condition1_safety(
            tctx,
            state,
            max_player,
            margin,
            root_player=max_player,
            redir_fork_scale=redir_fork_scale,
            tunnel_bound_cushion=tunnel_bound_cushion,
            out_eff_by_idx=root_baseline_eff,
        )
    commit_baseline_eff: Optional[Dict[int, float]] = None
    commit_root_checked = False
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    root_safe_moves: List[Tuple[int, _ExpandState, float, float]] = []
    for ci, sg in raw_root:
        if len(root_safe_moves) >= top_k:
            break
        if root_safe_moves and soft_budget_exhausted():
            break
        if not root_safe:
            d_cap_ci = _pooled_cap_dist(tctx, state, max_player, max_player, ci, fast_nom=True)
            if d_cap_ci is None:
                continue
            t_cap_ci = d_cap_ci / tctx.speed
            if (tctx.prod[ci] * prod_rate) * max(0.0, t_payback_win - t_cap_ci) < state.ships[ci] - 1e-4:
                continue
        applied = _apply_expand(tctx, state, max_player, max_player, ci, 0.0)
        if applied is None:
            continue
        nxt, _ = applied
        if root_baseline_eff is None:
            safe, wmin, _ = cached_cond1(nxt, max_player, gained_idx=ci, gained_cost=state.ships[ci])
        else:
            budget_state[0] += 1.0
            safe, wmin, _ = _check_condition1_safety(
                tctx,
                nxt,
                max_player,
                margin,
                root_player=max_player,
                gained_idx=ci,
                gained_cost=state.ships[ci],
                redir_fork_scale=redir_fork_scale,
                tunnel_bound_cushion=tunnel_bound_cushion,
                baseline_eff=root_baseline_eff,
            )
        if not safe:
            continue
        # Dual-world safety check (Redirects ON): when enemy has in-flight neutral captures,
        # require unconditional expansions to survive BOTH the feint world (enemy redirects back)
        # AND the commit world (enemy completes their captures and attacks with the extra prod/tunnels).
        if commit_world is not None:
            tc_c, rt_c, m_c = commit_world
            if rt_c.owner[ci] == 0:
                if not commit_root_checked:
                    commit_root_checked = True
                    c_eff_map: Dict[int, float] = {}
                    budget_state[0] += 1.0
                    c_root_ok, _, _ = _check_condition1_safety(
                        tc_c,
                        rt_c,
                        max_player,
                        m_c,
                        root_player=max_player,
                        redir_fork_scale=redir_fork_scale,
                        tunnel_bound_cushion=tunnel_bound_cushion,
                        out_eff_by_idx=c_eff_map,
                    )
                    if not c_root_ok:
                        commit_baseline_eff = c_eff_map
                app_c = _apply_expand(tc_c, rt_c, max_player, max_player, ci, 0.0)
                if app_c is None:
                    continue
                nxt_c, _ = app_c
                if commit_baseline_eff is None:
                    ck_c = (
                        max_player,
                        ci,
                        nxt_c.used_fleets,
                        tuple(nxt_c.owner),
                        tuple(int(d * 2.0) for d in nxt_c.cap_dist),
                        tuple(int(s * 2.0) for s in nxt_c.ships),
                        tuple(int(s * 2.0) for s in nxt_c.inflight_ships) if any(s > 1e-6 for s in tc_c.init_owned_inc_ships) else (),
                        tuple(sorted((k, int(round(v))) for k, v in nxt_c.prod_debt.items())) if nxt_c.prod_debt else (),
                    )
                    cached_c = commit_safety_cache.get(ck_c)
                    if cached_c is None:
                        budget_state[0] += 1.0
                        cached_c = _check_condition1_safety(
                            tc_c,
                            nxt_c,
                            max_player,
                            m_c,
                            root_player=max_player,
                            gained_idx=ci,
                            gained_cost=rt_c.ships[ci],
                            redir_fork_scale=redir_fork_scale,
                            tunnel_bound_cushion=tunnel_bound_cushion,
                        )
                        commit_safety_cache[ck_c] = cached_c
                    safe_c, wmin_c, _ = cached_c
                else:
                    budget_state[0] += 1.0
                    safe_c, wmin_c, _ = _check_condition1_safety(
                        tc_c,
                        nxt_c,
                        max_player,
                        m_c,
                        root_player=max_player,
                        gained_idx=ci,
                        gained_cost=rt_c.ships[ci],
                        redir_fork_scale=redir_fork_scale,
                        tunnel_bound_cushion=tunnel_bound_cushion,
                        baseline_eff=commit_baseline_eff,
                    )
                if not safe_c:
                    continue
                if wmin_c < wmin:
                    wmin = wmin_c
            elif rt_c.owner[ci] == opp and nxt.cap_dist[ci] >= rt_c.cap_dist[ci] - 1e-3:
                # Enemy already has a faster uncontested fleet capturing `ci` in the commit world.
                continue
        root_safe_moves.append((ci, nxt, sg, wmin))

    if not root_safe_moves:
        return None, 0.0, 0.0, root_wmin, []

    # Enemy baseline margins computed ONCE per step on enemy's top ~10 neutrals
    en_raw = _candidate_neutrals(tctx, state, opp, max_player, horizon_T, top_k=10, w_ship=eff_w_ship)
    base_en_safe: Dict[int, bool] = {}
    base_en_margin: Dict[int, float] = {}
    base_en_state: Dict[int, _ExpandState] = {}
    base_safe_en_order: List[int] = []

    for ei, _ratio in en_raw:
        if soft_budget_exhausted():
            break
        app_e = _apply_expand(tctx, state, opp, max_player, ei, 0.0)
        if app_e is None:
            continue
        st_e, _ = app_e
        s_e, m_e, _ = cached_cond1(st_e, opp, gained_idx=ei, gained_cost=state.ships[ei])
        base_en_safe[ei] = s_e
        base_en_margin[ei] = m_e
        if s_e:
            base_en_state[ei] = st_e
            base_safe_en_order.append(ei)

    # Root PASS evaluation (Us passes on Ply 1 -> Enemy chooses min(Enemy PASS [2 passes = leaf!], top-2 base-safe))
    p_d1 = pass_delay_dist if max_player == 1 else 0.0
    p_d2 = pass_delay_dist if max_player == 2 else 0.0
    pass_val = _eval_leaf_score(tctx, state, max_player, eff_w_ship, eval_horizon=root_eval_h)
    for ei_p in base_safe_en_order[:inner_top_k]:
        if soft_budget_exhausted():
            break
        en_d1 = p_d1 + (ply_step_dist if opp == 1 else 0.0)
        en_d2 = p_d2 + (ply_step_dist if opp == 2 else 0.0)
        en_v = ab_inner(
            base_en_state[ei_p],
            search_depth - 2,
            max_player,
            -1e9,
            pass_val,
            False,
            en_d1,
            en_d2,
        )
        if en_v < pass_val:
            pass_val = en_v

    # Precompute our base shortest distance to each enemy candidate AND enemy owned planet
    # (for Bucket 2 vs 3 path-shortening check, Bug #15).
    my_base_idxs = [i for i in range(tctx.n) if state.owner[i] == max_player]
    en_base_idxs = [i for i in range(tctx.n) if state.owner[i] == opp]
    t_my_base = state.t1 if max_player == 1 else state.t2
    td_my_base = t_my_base.tunnel_dist
    my_min_d_base: Dict[int, float] = {}
    for ei, _ratio in en_raw:
        my_min_d_base[ei] = min(td_my_base[mi][ei] for mi in my_base_idxs)
    my_min_d_en_base: Dict[int, float] = {}
    for ep in en_base_idxs:
        my_min_d_en_base[ep] = min(td_my_base[mi][ep] for mi in my_base_idxs)

    best_idx: Optional[int] = None
    best_val = pass_val
    best_wmin = root_wmin
    best_win_p2: Optional[Tuple[_ExpandState, bool, float, float]] = None
    flip_buf = flip_zone_buffer
    r_d1 = ply_step_dist if max_player == 1 else 0.0
    r_d2 = ply_step_dist if max_player == 2 else 0.0

    for ci, nxt, _ratio_x, wmin in root_safe_moves:
        if soft_budget_exhausted():
            break

        c_x = state.ships[ci]
        t_my_nxt = nxt.t1 if max_player == 1 else nxt.t2
        td_my_nxt = t_my_nxt.tunnel_dist

        # Bug #15: Check once per candidate X whether capturing X advances our front closer
        # to ANY existing enemy planet (either via X itself or by opening a shorter tunnel
        # from an existing friendly planet) — which can deny enemy's baseline-safe expansions!
        shortened_en_front = False
        for ep in en_base_idxs:
            if td_my_nxt[ci][ep] < my_min_d_en_base[ep] - 1.0:
                shortened_en_front = True
                break
            for mi in my_base_idxs:
                if td_my_nxt[mi][ep] < td_my_base[mi][ep] - 1.0:
                    shortened_en_front = True
                    break
            if shortened_en_front:
                break

        # 3-bucket enemy pruning after we take X:
        #   Branch A = highest solo_gain safe enemy neutral after X
        #   Branch B = highest solo_gain NEWLY UNLOCKED enemy neutral (else 2nd-best safe fallback)
        branch_a: Optional[Tuple[int, Optional[_ExpandState]]] = None
        branch_b_unlocked: Optional[Tuple[int, _ExpandState]] = None
        branch_b_fallback: Optional[Tuple[int, Optional[_ExpandState]]] = None
        hard_aborted[0] = False
        ply2_incomplete = False

        for ei, _ratio_e in en_raw:
            if ei == ci or ei not in base_en_margin:
                continue
            if branch_a is not None and branch_b_unlocked is not None:
                break
            b_safe = base_en_safe[ei]
            b_marg = base_en_margin[ei]

            if not b_safe:
                if b_marg + c_x + flip_buf < margin:
                    continue
                if hard_budget_exhausted():
                    ply2_incomplete = True
                    break
                app_xe = _apply_expand(tctx, nxt, opp, max_player, ei, 0.0)
                if app_xe is None:
                    continue
                st_xe, _ = app_xe
                s_xe, _m_xe, _ = cached_cond1(st_xe, opp, gained_idx=ei, gained_cost=nxt.ships[ei])
                if s_xe:
                    if branch_a is None:
                        branch_a = (ei, st_xe)
                    elif branch_b_unlocked is None and ei != branch_a[0]:
                        branch_b_unlocked = (ei, st_xe)
            else:
                if branch_a is not None and branch_b_fallback is not None:
                    continue
                shortened = shortened_en_front
                if not shortened:
                    if td_my_nxt[ci][ei] < my_min_d_base[ei] - 1.0:
                        shortened = True
                    else:
                        for mi in my_base_idxs:
                            if td_my_nxt[mi][ei] < td_my_base[mi][ei] - 1.0:
                                shortened = True
                                break
                if not shortened:
                    if branch_a is None:
                        branch_a = (ei, None)
                    elif branch_b_fallback is None and ei != branch_a[0]:
                        branch_b_fallback = (ei, None)
                else:
                    if hard_budget_exhausted():
                        ply2_incomplete = True
                        break
                    app_xe = _apply_expand(tctx, nxt, opp, max_player, ei, 0.0)
                    if app_xe is None:
                        continue
                    st_xe, _ = app_xe
                    s_xe, _m_xe, _ = cached_cond1(st_xe, opp, gained_idx=ei, gained_cost=nxt.ships[ei])
                    if s_xe:
                        if branch_a is None:
                            branch_a = (ei, st_xe)
                        elif branch_b_fallback is None and ei != branch_a[0]:
                            branch_b_fallback = (ei, st_xe)

        if ply2_incomplete:
            break

        # Enemy Ply 2 minimizes over {Branch A, Branch B, Enemy PASS}
        branches_to_eval: List[_ExpandState] = []
        if branch_a is not None:
            ei_a, st_a = branch_a
            if st_a is None:
                app_a = _apply_expand(tctx, nxt, opp, max_player, ei_a, 0.0)
                if app_a is not None:
                    st_a = app_a[0]
            if st_a is not None:
                branches_to_eval.append(st_a)
        branch_b_pick = branch_b_unlocked if branch_b_unlocked is not None else branch_b_fallback
        if branch_b_pick is not None and inner_top_k >= 2:
            ei_b, st_b = branch_b_pick
            if st_b is None:
                app_b = _apply_expand(tctx, nxt, opp, max_player, ei_b, 0.0)
                if app_b is not None:
                    st_b = app_b[0]
            if st_b is not None:
                branches_to_eval.append(st_b)

        alpha_cut = best_val if best_idx is not None else (pass_val - 1e-6)
        val = float("inf")
        cand_win_p2: Optional[Tuple[_ExpandState, bool, float, float]] = None
        e_d1 = r_d1 + (ply_step_dist if opp == 1 else 0.0)
        e_d2 = r_d2 + (ply_step_dist if opp == 2 else 0.0)

        for st_p2 in branches_to_eval:
            if hard_budget_exhausted():
                ply2_incomplete = True
                break
            b_val = ab_inner(st_p2, search_depth - 2, max_player, alpha_cut, val, False, e_d1, e_d2)
            if hard_aborted[0]:
                ply2_incomplete = True
                break
            if b_val < val:
                val = b_val
                cand_win_p2 = (st_p2, False, e_d1, e_d2)
            if val < alpha_cut:
                break

        # Enemy can also choose PASS on Ply 2!
        if not ply2_incomplete and val >= alpha_cut:
            if hard_budget_exhausted():
                ply2_incomplete = True
            else:
                ep_d1 = r_d1 + (pass_delay_dist if opp == 1 else 0.0)
                ep_d2 = r_d2 + (pass_delay_dist if opp == 2 else 0.0)
                ep_val = ab_inner(nxt, search_depth - 2, max_player, alpha_cut, val, True, ep_d1, ep_d2)
                if hard_aborted[0]:
                    ply2_incomplete = True
                elif ep_val < val:
                    val = ep_val
                    cand_win_p2 = (nxt, True, ep_d1, ep_d2)

        if ply2_incomplete or val == float("inf"):
            break

        if root_scores_out is not None:
            root_scores_out[ci] = max(0.0, val - pass_val)

        if best_idx is None:
            if val >= pass_val - 1e-6:
                best_val = val
                best_idx = ci
                best_wmin = wmin
                best_win_p2 = cand_win_p2
        elif val > best_val + 1e-6:
            best_val = val
            best_idx = ci
            best_wmin = wmin
            best_win_p2 = cand_win_p2

    # Trace downstream friendly moves along the winning Nash PV line (from warm greedy_cache)
    nash_my: List[int] = []
    if best_idx is not None and best_win_p2 is not None:
        wp_st, wp_prev_pass, wp_d1, wp_d2 = best_win_p2
        # Give +1.5ms / +8-call grace for tracing the already-cached winning PV line so Nash bundling never drops!
        old_hard_dl = budget_state[2]
        old_hard_calls = hard_max_calls[0]
        budget_state[2] = max(old_hard_dl, time.perf_counter() + 0.0015)
        hard_max_calls[0] = max(old_hard_calls, budget_state[0] + 8.0)
        tail_rollout(
            wp_st,
            max_player,
            wp_prev_pass,
            wp_d1,
            wp_d2,
            max(2, search_depth - 2 + tail_plies),
            record_my_moves=nash_my,
        )
        budget_state[2] = old_hard_dl
        hard_max_calls[0] = old_hard_calls

    return best_idx, best_val, pass_val, best_wmin, nash_my


def plan_expansion_sequence(
    ctx: HiveContext,
    tctx: _TickExpandCtx,
    root: _ExpandState,
    horizon_T: float,
    margin: float,
    *,
    eff_w_ship: float,
    depth: int,
    tail_plies: int,
    top_k: int,
    inner_top_k: int,
    pass_delay_sec: Optional[float],
    redir_fork_scale: float,
    tunnel_bound_cushion: float,
    flip_zone_buffer: float,
    max_cond1_calls: int,
    time_budget_ms: float,
    budget_grace_frac: float,
    budget_grace_max_ms: float,
    budget_grace_max_calls: int,
    budget_ms_override: Optional[float] = None,
    max_steps: int = 4,
    commit_world: Optional[Tuple[_TickExpandCtx, _ExpandState, float]] = None,
) -> Tuple[List[Tuple[int, str, float, float]], _ExpandState, List[int], Dict[str, object]]:
    """Build the full ordered expansion plan: Step 1 (guaranteed) then Step 2 (2-pass minimax)."""
    cur = root
    tc_commit: Optional[_TickExpandCtx] = commit_world[0] if commit_world is not None else None
    cur_commit: Optional[_ExpandState] = commit_world[1] if commit_world is not None else None
    m_commit: float = commit_world[2] if commit_world is not None else margin
    plan_entries: List[Tuple[int, str, float, float]] = []

    # Phase 1 (Step 1): Take all neutrals that produce more than their true cost before enemy arrives!
    for _ in range(8):
        s1_idx = _find_step1_guaranteed_neutral(tctx, cur, ctx.player, ctx.player, margin)
        if s1_idx is None:
            break
        applied = _apply_expand(tctx, cur, ctx.player, ctx.player, s1_idx)
        if applied is None:
            break
        nxt, _ = applied
        if tc_commit is not None and cur_commit is not None:
            if cur_commit.owner[s1_idx] != 0:
                break
            app_c = _apply_expand(tc_commit, cur_commit, ctx.player, ctx.player, s1_idx)
            if app_c is None:
                break
            nxt_c, _ = app_c
            ok_c, _, _ = _check_condition1_safety(
                tc_commit,
                nxt_c,
                ctx.player,
                m_commit,
                root_player=ctx.player,
                gained_idx=s1_idx,
                gained_cost=cur_commit.ships[s1_idx],
                redir_fork_scale=redir_fork_scale,
                tunnel_bound_cushion=tunnel_bound_cushion,
            )
            if not ok_c:
                break
            cur_commit = nxt_c
        plan_entries.append((s1_idx, "step1", 15.0, 99.0))
        cur = nxt

    # Phase 3 (Step 2): Continue adding best-to-worst until Conditions 1 or 2 stop us,
    # sharing Full-Attack safety cache and 10 ms time budget across iterations!
    shared_cache: Dict[
        Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
        Tuple[bool, float, int],
    ] = {}
    commit_shared_cache: Dict[
        Tuple[int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
        Tuple[bool, float, int],
    ] = {}
    eff_budget_ms = time_budget_ms if budget_ms_override is None else max(1.0, float(budget_ms_override))
    t0 = time.perf_counter()
    total_deadline = t0 + eff_budget_ms * 0.001
    grace_sec = min(budget_grace_max_ms, eff_budget_ms * budget_grace_frac) * 0.001
    total_hard_deadline = total_deadline + grace_sec
    total_cond1_calls = 0.0
    saved_nash_pv: List[int] = []
    root_cand_adv: Dict[int, float] = {}
    for step_i in range(max(1, int(max_steps))):
        if time.perf_counter() >= total_deadline:
            break
        if step_i == 0:
            step_depth = depth
            step_soft_deadline = min(total_deadline, t0 + eff_budget_ms * 0.00075)
            step_hard_deadline = min(total_hard_deadline, step_soft_deadline + grace_sec)
        else:
            step_depth = min(depth, 4)
            step_soft_deadline = total_deadline
            step_hard_deadline = total_hard_deadline
        step_budget = [total_cond1_calls, step_soft_deadline, step_hard_deadline]
        step_commit_world = (tc_commit, cur_commit, m_commit) if (tc_commit is not None and cur_commit is not None) else None
        best_idx, best_val, pass_val, best_wmin, nash_my = step2_pick_next(
            tctx,
            cur,
            ctx.player,
            horizon_T,
            margin,
            depth=step_depth,
            tail_plies=tail_plies,
            w_ship=eff_w_ship,
            top_k=top_k,
            inner_top_k=inner_top_k,
            pass_delay_sec=pass_delay_sec,
            redir_fork_scale=redir_fork_scale,
            tunnel_bound_cushion=tunnel_bound_cushion,
            flip_zone_buffer=flip_zone_buffer,
            max_cond1_calls=max_cond1_calls,
            time_budget_ms=time_budget_ms,
            budget_grace_frac=budget_grace_frac,
            budget_grace_max_ms=budget_grace_max_ms,
            budget_grace_max_calls=budget_grace_max_calls,
            safety_cache=shared_cache,
            budget_state=step_budget,
            commit_world=step_commit_world,
            commit_safety_cache=commit_shared_cache,
            root_scores_out=(root_cand_adv if step_i == 0 else None),
        )
        total_cond1_calls = step_budget[0]
        if best_idx is None:
            break
        if step_i == 0:
            if best_val < pass_val - 1e-6:
                break
            saved_nash_pv = list(nash_my)
        else:
            if best_val <= pass_val + 1e-6:
                break
        applied = _apply_expand(tctx, cur, ctx.player, ctx.player, best_idx)
        if applied is None:
            break
        nxt, _ = applied
        if tc_commit is not None and cur_commit is not None and cur_commit.owner[best_idx] == 0:
            app_c = _apply_expand(tc_commit, cur_commit, ctx.player, ctx.player, best_idx)
            if app_c is not None:
                cur_commit = app_c[0]
        step_adv = (
            root_cand_adv[best_idx]
            if best_idx in root_cand_adv
            else max(0.0, best_val - pass_val)
        )
        plan_entries.append((best_idx, "step2", step_adv, best_wmin))
        cur = nxt

    stats: Dict[str, object] = {
        "d_com": float(_state_d_com(tctx, root, ctx.player)),
        "w_ship": float(eff_w_ship),
        "horizon_T": float(horizon_T),
        "cond1_calls": int(total_cond1_calls),
        "enemy_tunnel_bound_skips": int(tctx.enemy_tunnel_bound_skips),
        "enemy_tunnel_exact_calls": int(tctx.enemy_tunnel_exact_calls),
        "tunnel_stats": tctx.tunnel_cache.frame_stats(),
    }
    return plan_entries, cur, saved_nash_pv, stats
