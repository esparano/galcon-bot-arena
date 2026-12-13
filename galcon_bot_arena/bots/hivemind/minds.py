"""HiveMind v0.3.6 Minds: Parameterized Proposers, Hybrid Minds, and Grader-Only Minds.

Priority calibration framework:
- ``1.0`` priority unit corresponds approximately to ``1.0`` expected ship value
  (analogous to pawns in chess).
- Every Mind reads its tunable knobs from ``ctx.params`` (``HiveMindParams``), and
  its proposals and opinions are scaled per tick by ``MindWeightPolicy``
  (``LinearWeightPolicy`` by default, or a future neural network).

Mind roster:
- **Hybrid Minds** (both suggest Actions and grade others', plus optional ``prepare``):
  - ``SurrenderMind``: detects hopeless positions, vetoes all planet orders (passing),
    disables ``EvacuateMind``/``FloatMind``, and crashes remaining fleets into the nearest
    absorbing non-friendly planet (neutral or enemy) without flipping it so lost games end cleanly.
  - ``DefendMind``: explicit incoming-threat reserves, Joint Planet + Fleet defense,
    immediate recaptures, and exposure grading.
  - ``FloatDefenseMind``: physics-based soft cluster reservations & proactive cover against
    nearby redirectable / floating enemy fleets, plus cover-drain / cover-reinforce grading.
  - ``SnipeMind``: split-second neutral sniping (planet launches, JIT ambush reserves,
    and fleet-redirect snipes right after enemy pays neutral cost), last-second
    leading-edge anti-snipe redirects, and anti-self-snipe grading.
  - ``ExpandMind``: Full-Attack-Safe neutral expansion.
  - ``AttackMind``: coordinated captures & front pressure, plus contested-finish grading.
  - ``ExploitEmptyMind``: fast strikes/redirects onto emptied high-prod enemy planets.
  - ``FeedFrontMind``: front-weight computation, rear-to-front tunnel feeds & forward redirects.
- **Proposer-Only Minds**:
  - ``EvacuateMind``: fires a 100% fleet out of doomed planets about to be overwhelmed with
    no possibility of backup, converting doomed garrisons into high-value harassers or rallies.
  - ``FloatMind``: unified offensive fleet steering & floating (anti-overkill, imminent-splat
    bouncing/feinting away from enemy mass, opportunistic dives onto emptied planets, retreats
    home, coordinated multi-fleet focus-fire, and 0-planet floating-army re-entry).
  - ``PassMind``: baseline threshold action (``0.0`` + tunable bias).
- **Grader-Only Minds** (never propose actions; purely contribute ``Opinion`` deltas):
  - ``RedirectStabilityMind``: soft, exponentially decaying penalty on rapid re-redirects
    and backtracks (replaces hard lockouts so urgent counter-redirects always break through).
  - ``CenterControlMind``: grades based on map-center control.
  - ``ClusterControlMind``: grades based on production cluster density & friendly synergy.
  - ``OvercaptureMind``: penalizes overkill sends/redirects to already-won targets.
  - ``DefendRushMind``: detects enemy rushes / floating deathballs and grades risk.
  - ``PressureMind``: front-pressure grading + symmetric enemy tie-down / harass-vs-land grading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Dict, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import DEFAULT_FLEET_SPEED, Fleet, GalconSim, PRODUCTION_DIVISOR, Planet

from .core import Action, HiveContext, Mind, Opinion, Plan, SendLeg, exact_send_percent
from .future import PlanetTimeline, simulate_full_attack
from .tunnels import (
    MapTunnels,
    fleet_calibrated_eta,
    fleet_calibrated_eta_and_spread,
    fleet_direct_distance,
    fleet_front_distance,
    fleet_redirect_turn_time,
    planet_launch_front_eta,
)

__all__ = [
    "exact_send_percent",
    "HiveContext",
    "ClusterCoverResult",
    "compute_cluster_tie_down",
    "SurrenderMind",
    "DefendMind",
    "FloatDefenseMind",
    "EvacuateMind",
    "SnipeMind",
    "ExpandMind",
    "AttackMind",
    "ExploitEmptyMind",
    "FeedFrontMind",
    "FloatMind",
    "PassMind",
    "CenterControlMind",
    "ClusterControlMind",
    "OvercaptureMind",
    "DefendRushMind",
    "PressureMind",
    "RedirectStabilityMind",
]


@dataclass(frozen=True)
class ClusterCoverResult:
    """Symmetric physics-based cluster reservation / enemy tie-down calculation."""

    reserved_by_planet: Dict[int, float]        # defender planet_id -> soft ships reserved/tied down
    deficit_by_planet: Dict[int, float]         # defender planet_id -> uncovered shortfall needing reposition
    tied_down_by_fleet: Dict[int, float]        # attacker fleet_id -> defender ships tied down
    total_tied_down: float
    target_garrison_by_planet: Dict[int, float]  # defender planet_id -> full budgeted local garrison target
    threat_eta_by_planet: Dict[int, float]       # defender planet_id -> earliest peak threat ETA (s)


def _discounted_prod_raw(sim: GalconSim, production: float, tau_sec: float, delay_sec: float = 0.0) -> float:
    """Exact continuous discounted future ship production from ``delay_sec`` until round end.

    Evaluates ``integral_{t0}^{T} (prod / 50) * exp(-t / tau) dt = rate * tau * (exp(-t0/tau) - exp(-T/tau))``
    in pure ship units, strictly discounting delayed captures at ``t0 = delay_sec > 0``.
    """
    rem_ticks = max(0, int(sim.max_ticks) - int(sim.tick))
    total_rem = rem_ticks * float(sim.tick_dt)
    t0 = max(0.0, float(delay_sec))
    if t0 >= total_rem - 1e-6 or production <= 0.0:
        return 0.0
    rate = float(production) / float(PRODUCTION_DIVISOR)
    tau = max(0.5, float(tau_sec))
    return rate * tau * (math.exp(-t0 / tau) - math.exp(-total_rem / tau))


def compute_cluster_tie_down(
    sim: GalconSim,
    *,
    defender_owner: int,
    attacker_fleets: Sequence[Fleet],
    budget_mult: float = 1.15,
    threat_tau_sec: float = 3.5,
    reaction_sec: float = 0.40,
    edge_frac: float = 0.25,
    edge_buffer_ships: float = 2.0,
    prod_credit: float = 0.85,
    neighbor_credit: float = 0.75,
    idle_fleet_credit: float = 0.75,
    busy_fleet_credit: float = 0.25,
    direct_target_mult: float = 1.50,
    urgency_tau_sec: float = 2.20,
    prod_discount_tau_sec: float = 12.0,
    tunnels: Optional[MapTunnels] = None,
    planet_ships_map: Optional[Dict[int, float]] = None,
    defender_fleets: Optional[Sequence[Fleet]] = None,
    busy_defender_fleet_ids: Optional[Set[int]] = None,
) -> ClusterCoverResult:
    """Physics-based, threshold-free cluster cover & symmetric enemy tie-down solver.

    Evaluates ALL attacking fleets jointly (no minimum-fleet-ship filter and no hard distance cutoff):
    1. Models each attacking fleet with obstacle- and turn-radius-calibrated leading-edge + main-body
       arrivals ``(eta_edge, eta_center)`` attenuated smoothly by ``exp(-eta / threat_tau_sec)``.
    2. Credits each defender planet's own production, already-incoming friendly fleets, closer neighbor
       planets' reactive backup & pre-launch production (after ``reaction_sec``), and nearby redirectable
       friendly fleets (discounted separately for idle vs. busy winning-capture fleets).
    3. Solves both strictly local un-reinforceable needs (e.g. surrounded planets & leading-edge guard)
       and shared cluster-pool survival requirements (eliminating mutual-backup deadlock).
    4. Caps total reserves per connected threat component at ``budget_mult * sum(component_enemy_ships)``
       via PV- and urgency-weighted water-filling so a single fleet cannot over-tie-down a whole cluster.
    """
    active_attackers = [fl for fl in attacker_fleets if fl.ships > 0.0]
    if budget_mult <= 1e-6 or not active_attackers:
        return ClusterCoverResult({}, {}, {}, 0.0, {}, {})

    def_planets = [p for p in sim.planets.values() if p.owner == defender_owner]
    if not def_planets:
        return ClusterCoverResult({}, {}, {}, 0.0, {}, {})

    speed = max(1e-6, float(sim.fleet_speed))
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    tau_threat = max(0.25, float(threat_tau_sec))
    tau_u = max(0.25, float(urgency_tau_sec))
    react_span = max(0.05, float(reaction_sec))
    ef_frac = max(0.0, min(0.9, float(edge_frac)))
    edge_buf_max = max(0.0, float(edge_buffer_ships))
    nbr_cred = max(0.0, float(neighbor_credit))
    p_cred = max(0.0, float(prod_credit))
    idle_cred = max(0.0, min(1.0, float(idle_fleet_credit)))
    busy_cred = max(0.0, min(1.0, float(busy_fleet_credit)))
    dt_mult = max(0.1, float(direct_target_mult))

    ships_of: Dict[int, float] = {
        p.id: (
            float(planet_ships_map[p.id])
            if (planet_ships_map is not None and p.id in planet_ships_map)
            else float(p.ships)
        )
        for p in def_planets
    }

    # Pairwise defender planet travel ETAs
    pair_eta: Dict[int, Dict[int, float]] = {}
    for q in def_planets:
        row: Dict[int, float] = {}
        for p in def_planets:
            if q.id == p.id:
                row[p.id] = 0.0
            elif tunnels is not None and q.id in tunnels.geom.id_to_idx and p.id in tunnels.geom.id_to_idx:
                d_dir = tunnels.direct_dist(q.id, p.id) / speed
                d_tun = tunnels.dist(q.id, p.id) / speed
                # Each intermediate relay hop incurs real 4 Hz landing + re-launch latency
                n_relays = 0
                cur = q.id
                steps = 0
                while cur != p.id and steps < 8:
                    nxt = tunnels.alias_id(cur, p.id)
                    if nxt == cur or nxt == p.id:
                        break
                    n_relays += 1
                    cur = nxt
                    steps += 1
                row[p.id] = min(d_dir, d_tun + 0.35 * n_relays)
            else:
                d_qp = max(0.0, math.hypot(q.x - p.x, q.y - p.y) - q.radius - p.radius)
                row[p.id] = d_qp / speed
        pair_eta[q.id] = row

    # Defender incoming fleets & redirectable defending fleets
    if defender_fleets is None:
        all_def_fleets = [fl for fl in sim.fleets.values() if fl.owner == defender_owner and fl.ships > 0.0]
    else:
        all_def_fleets = [fl for fl in defender_fleets if fl.ships > 0.0]

    busy_ids = busy_defender_fleet_ids or set()
    inc_def_events: Dict[int, List[Tuple[float, float]]] = {p.id: [] for p in def_planets}
    redir_def_fleets: List[Tuple[Fleet, float]] = []
    for df in all_def_fleets:
        if df.target in ships_of:
            eta_inc = fleet_calibrated_eta(df, sim.planets[df.target], sim, include_turn=False)
            inc_def_events[df.target].append((eta_inc, float(df.ships)))
        if sim.allow_redirect:
            cred = busy_cred if df.id in busy_ids else idle_cred
            if cred > 1e-6:
                redir_def_fleets.append((df, cred))

    df_eta_to_p: Dict[int, Dict[int, float]] = {}
    for df, _cred in redir_def_fleets:
        row_df: Dict[int, float] = {}
        for p in def_planets:
            if df.target != p.id:
                row_df[p.id] = fleet_calibrated_eta(df, p, sim, include_turn=True)
        df_eta_to_p[df.id] = row_df

    att_direct_targets = {fl.target for fl in active_attackers}
    fl_by_id: Dict[int, Fleet] = {fl.id: fl for fl in active_attackers}

    # 1. Per-planet joint multi-fleet arrival timelines -> local un-reinforceable need + cluster-pool need
    local_need: Dict[int, float] = {p.id: 0.0 for p in def_planets}
    local_peak_eta: Dict[int, float] = {p.id: 999.0 for p in def_planets}
    local_peak_fids: Dict[int, Set[int]] = {p.id: set() for p in def_planets}

    peak_cluster_req: Dict[int, float] = {p.id: 0.0 for p in def_planets}
    peak_cluster_eta: Dict[int, float] = {p.id: 999.0 for p in def_planets}
    peak_cluster_reach: Dict[int, Dict[int, float]] = {p.id: {} for p in def_planets}
    peak_cluster_fids: Dict[int, Set[int]] = {p.id: set() for p in def_planets}

    for p in def_planets:
        events: List[Tuple[float, float, int]] = []
        for fl in active_attackers:
            t_mid, h_front, _h_tail, _obs = fleet_calibrated_eta_and_spread(fl, p, sim, include_turn=True)
            t_edge = max(0.0, t_mid - h_front)
            if ef_frac > 1e-6:
                edge_sh = float(fl.ships) * ef_frac * math.exp(-t_edge / tau_threat)
                if edge_sh > 1e-4:
                    events.append((t_edge, edge_sh, fl.id))
            body_sh = float(fl.ships) * (1.0 - ef_frac) * math.exp(-t_mid / tau_threat)
            if body_sh > 1e-4:
                events.append((t_mid, body_sh, fl.id))

        if not events:
            continue
        events.sort(key=lambda item: item[0])

        cum_e = 0.0
        seen_fids: Set[int] = set()
        n_ev = len(events)
        idx = 0
        while idx < n_ev:
            t = events[idx][0]
            while idx < n_ev and events[idx][0] <= t + 1e-4:
                cum_e += events[idx][1]
                seen_fids.add(events[idx][2])
                idx += 1

            p_prod = p_cred * float(p.production) * prod_rate * t
            p_inc = sum(sh for et, sh in inc_def_events[p.id] if et <= t + 1e-4)

            fleet_bak = 0.0
            for df, cred in redir_def_fleets:
                if df.target == p.id:
                    continue
                r_df = max(0.0, min(1.0, (t - df_eta_to_p[df.id][p.id]) / react_span))
                if r_df > 0.0:
                    fleet_bak += float(df.ships) * cred * r_df

            nbr_pre_prod = 0.0
            max_nbr_ships = 0.0
            reach_map: Dict[int, float] = {}
            for q in def_planets:
                if q.id == p.id:
                    continue
                d_qp = pair_eta[q.id][p.id]
                r_q = max(0.0, min(1.0, (t - d_qp) / react_span))
                if r_q > 0.0:
                    reach_map[q.id] = r_q
                    max_nbr_ships += nbr_cred * r_q * ships_of[q.id]
                    t_launch = max(0.0, t - d_qp - react_span)
                    if t_launch > 0.0:
                        nbr_pre_prod += p_cred * float(q.production) * prod_rate * t_launch

            buf = (edge_buf_max * cum_e / (cum_e + edge_buf_max)) if edge_buf_max > 1e-6 else 0.0
            cl_req = max(0.0, cum_e + buf - p_prod - p_inc - fleet_bak - nbr_pre_prod)
            loc_req = max(0.0, cl_req - max_nbr_ships)

            if loc_req > local_need[p.id] + 1e-6:
                local_need[p.id] = loc_req
                local_peak_eta[p.id] = t
                local_peak_fids[p.id] = set(seen_fids)

            if cl_req > peak_cluster_req[p.id] + 1e-6:
                peak_cluster_req[p.id] = cl_req
                peak_cluster_eta[p.id] = t
                peak_cluster_reach[p.id] = reach_map
                peak_cluster_fids[p.id] = set(seen_fids)

    # Earliest peak threat ETA per planet
    threat_eta: Dict[int, float] = {}
    for p in def_planets:
        etas = []
        if local_need[p.id] > 1e-4:
            etas.append(local_peak_eta[p.id])
        if peak_cluster_req[p.id] > 1e-4:
            etas.append(peak_cluster_eta[p.id])
        threat_eta[p.id] = min(etas) if etas else 999.0

    # 2. Satisfy local un-reinforceable needs first, then enforce shared cluster-pool constraints
    raw_garrison: Dict[int, float] = {p.id: local_need[p.id] for p in def_planets}
    for p in sorted(def_planets, key=lambda pl: -peak_cluster_req[pl.id]):
        req = peak_cluster_req[p.id]
        if req <= 1e-4:
            continue
        reach_map = peak_cluster_reach[p.id]
        covered = raw_garrison[p.id] + sum(
            r_q * nbr_cred * raw_garrison[q_id] for q_id, r_q in reach_map.items()
        )
        shortfall = req - covered
        if shortfall <= 1e-4:
            continue

        # Distribute shortfall across {p} U reachable neighbors (solving sum(eff_q * dx_q) = shortfall).
        # Weight by production value and bounded inertia (preventing a large idle stack on a low-prod
        # outer tip from monopolizing the whole cluster's defensive target!).
        pool: List[Tuple[int, float, float]] = []  # (pid, eff, weight)
        prod_p = 0.5 + float(p.production) / 100.0
        inertia_p = 1.0 + 0.35 * min(1.0, ships_of[p.id] / 25.0)
        w_p = math.exp(-threat_eta[p.id] / tau_u) * prod_p * inertia_p
        pool.append((p.id, 1.0, max(1e-6, w_p)))
        for q_id, r_q in reach_map.items():
            eff_q = r_q * nbr_cred
            if eff_q > 1e-4:
                q_pl = sim.planets[q_id]
                prod_q = 0.5 + float(q_pl.production) / 100.0
                inertia_q = 1.0 + 0.35 * min(1.0, ships_of[q_id] / 25.0)
                w_q = (
                    eff_q
                    * math.exp(-min(threat_eta[q_id], peak_cluster_eta[p.id] + 1.0) / tau_u)
                    * prod_q
                    * inertia_q
                )
                pool.append((q_id, eff_q, max(1e-6, w_q)))
        denom = sum(eff_q * w_q for _qid, eff_q, w_q in pool)
        if denom > 1e-9:
            alpha = shortfall / denom
            for q_id, _eff_q, w_q in pool:
                raw_garrison[q_id] += alpha * w_q
                # Record contributing fleets if a neighbor picked up cluster cover for p
                if not local_peak_fids[q_id] and not peak_cluster_fids[q_id]:
                    peak_cluster_fids[q_id] = set(peak_cluster_fids[p.id])
                    threat_eta[q_id] = min(threat_eta[q_id], peak_cluster_eta[p.id])

    # 3. Connected-component budget cap: sum(target_garrison in comp) <= budget_mult * sum(enemy_ships in comp)
    active_pids = [p.id for p in def_planets if raw_garrison[p.id] > 1e-4]
    if not active_pids:
        return ClusterCoverResult({}, {}, {}, 0.0, {}, {})

    p_to_fids: Dict[int, Set[int]] = {}
    fid_to_pids: Dict[int, List[int]] = {}
    for pid in active_pids:
        fset = local_peak_fids[pid] | peak_cluster_fids[pid]
        if not fset:
            fset = {fl.id for fl in active_attackers}
        p_to_fids[pid] = fset
        for fid in fset:
            fid_to_pids.setdefault(fid, []).append(pid)

    visited_p: Set[int] = set()
    reserved_by_planet: Dict[int, float] = {}
    deficit_by_planet: Dict[int, float] = {}
    target_garrison_by_planet: Dict[int, float] = {}
    threat_eta_by_planet: Dict[int, float] = {}
    tied_down_by_fleet: Dict[int, float] = {}
    total_tied = 0.0

    for start_pid in active_pids:
        if start_pid in visited_p:
            continue
        comp_pids: List[int] = []
        comp_fids: Set[int] = set()
        queue = [start_pid]
        visited_p.add(start_pid)
        while queue:
            cur_pid = queue.pop()
            comp_pids.append(cur_pid)
            for fid in p_to_fids[cur_pid]:
                if fid not in comp_fids:
                    comp_fids.add(fid)
                    for nb_pid in fid_to_pids.get(fid, ()):
                        if nb_pid not in visited_p:
                            visited_p.add(nb_pid)
                            queue.append(nb_pid)

        comp_enemy_ships = sum(fl_by_id[fid].ships for fid in comp_fids if fid in fl_by_id)
        budget = float(budget_mult) * comp_enemy_ships
        total_raw = sum(raw_garrison[pid] for pid in comp_pids)

        if total_raw <= budget + 1e-6:
            alloc = {pid: raw_garrison[pid] for pid in comp_pids}
        else:
            alloc_w: Dict[int, float] = {}
            for pid in comp_pids:
                pl = sim.planets[pid]
                eta_p = threat_eta[pid]
                pv_p = max(1.0, _discounted_prod_raw(sim, pl.production, prod_discount_tau_sec, eta_p))
                u_p = math.exp(-eta_p / tau_u)
                d_boost = dt_mult if pid in att_direct_targets else 1.0
                alloc_w[pid] = max(1e-6, pv_p * u_p * d_boost)

            alloc = {pid: 0.0 for pid in comp_pids}
            rem_budget = budget
            open_pids = list(comp_pids)
            while rem_budget > 1e-6 and open_pids:
                w_sum = sum(alloc_w[pid] for pid in open_pids)
                if w_sum <= 1e-9:
                    break
                next_open: List[int] = []
                spent = 0.0
                for pid in open_pids:
                    want = rem_budget * (alloc_w[pid] / w_sum)
                    room = raw_garrison[pid] - alloc[pid]
                    if want >= room - 1e-6:
                        alloc[pid] += room
                        spent += room
                    else:
                        alloc[pid] += want
                        spent += want
                        next_open.append(pid)
                rem_budget -= spent
                if len(next_open) == len(open_pids):
                    break
                open_pids = next_open

        comp_tied = 0.0
        for pid in comp_pids:
            tg = alloc[pid]
            if tg <= 1e-4:
                continue
            target_garrison_by_planet[pid] = tg
            threat_eta_by_planet[pid] = threat_eta[pid]
            res_p = min(ships_of[pid], tg)
            def_p = max(0.0, tg - ships_of[pid])
            if res_p > 1e-4:
                reserved_by_planet[pid] = res_p
                comp_tied += res_p
            if def_p > 1e-4:
                deficit_by_planet[pid] = def_p

        if comp_tied > 1e-4 and comp_enemy_ships > 1e-6:
            for fid in comp_fids:
                if fid in fl_by_id:
                    share = comp_tied * (float(fl_by_id[fid].ships) / comp_enemy_ships)
                    tied_down_by_fleet[fid] = tied_down_by_fleet.get(fid, 0.0) + share
            total_tied += comp_tied

    return ClusterCoverResult(
        reserved_by_planet=reserved_by_planet,
        deficit_by_planet=deficit_by_planet,
        tied_down_by_fleet=tied_down_by_fleet,
        total_tied_down=total_tied,
        target_garrison_by_planet=target_garrison_by_planet,
        threat_eta_by_planet=threat_eta_by_planet,
    )


def _effective_target_state(ctx: HiveContext, pid: int) -> Tuple[int, float]:
    """Return ``(projected_owner, projected_ships)`` including already-queued orders this tick."""
    tl = ctx.timelines[pid]
    extra = ctx.extra_inc_my.get(pid, 0.0)
    if tl.final_owner == ctx.player:
        s = tl.final_ships + extra
        if s >= 0.0:
            return ctx.player, s
        return ctx.opp, -s
    if tl.final_owner == ctx.opp:
        s = tl.final_ships - extra
        if s >= 0.0:
            return ctx.opp, s
        return ctx.player, -s
    s = tl.final_ships - extra
    if s >= 0.0:
        return 0, s
    return ctx.player, -s


def _project_planet_excluding_fleets(
    ctx: HiveContext,
    planet: Planet,
    eval_eta: float,
    exclude_fids: Set[int],
) -> Tuple[int, float]:
    """Exact projected ``(owner, ships)`` on ``planet`` at ``eval_eta``, ignoring ``exclude_fids``.

    Skips fleets already redirected away earlier this tick (``ctx.redirected_fleets``) and
    merges same-tick queued sends / redirected-in fleets (``ctx.extra_defend_waves``) at their
    calibrated arrival ETAs — zero phantom ships and zero double-counted production.
    """
    tl = ctx.timelines[planet.id]
    owner = int(planet.owner)
    ships = float(planet.ships)
    prod_rate = float(planet.production) / float(PRODUCTION_DIVISOR)

    events: List[Tuple[float, int, float]] = [
        (ev.eta, ev.owner, ev.ships)
        for ev in tl.arrivals
        if ev.fleet_id not in exclude_fids
        and ev.fleet_id not in ctx.redirected_fleets
        and ev.eta <= eval_eta + 1e-6
    ]
    extra_waves = ctx.extra_defend_waves.get(planet.id)
    if extra_waves:
        for w_eta, w_sh in extra_waves:
            if w_eta <= eval_eta + 1e-6 and w_sh > 1e-6:
                events.append((w_eta, ctx.player, w_sh))
        events.sort(key=lambda item: item[0])

    t_cur = 0.0
    for ev_eta, ev_owner, ev_ships in events:
        dt = max(0.0, ev_eta - t_cur)
        if owner != 0:
            ships += prod_rate * dt
        t_cur = ev_eta
        if ev_owner == owner:
            ships += ev_ships
        else:
            ships -= ev_ships
            if ships < 0.0:
                owner = ev_owner
                ships = -ships

    if eval_eta > t_cur + 1e-6 and owner != 0:
        ships += prod_rate * (eval_eta - t_cur)

    return owner, ships


def _project_planet_end_excluding_fleets(
    ctx: HiveContext,
    planet: Planet,
    exclude_fids: Set[int],
) -> Tuple[int, float]:
    """Exact projected ``(owner, ships)`` after all remaining arrivals excluding ``exclude_fids``."""
    tl = ctx.timelines[planet.id]
    last_eta = 0.0
    for ev in tl.arrivals:
        if ev.fleet_id not in exclude_fids and ev.fleet_id not in ctx.redirected_fleets and ev.eta > last_eta:
            last_eta = ev.eta
    for w_eta, _w_sh in ctx.extra_defend_waves.get(planet.id, ()):
        if w_eta > last_eta:
            last_eta = w_eta
    return _project_planet_excluding_fleets(ctx, planet, last_eta, exclude_fids)


def _score_offensive_target(ctx: HiveContext, fleet: Fleet, p: Planet) -> float:
    """Calibrated PV ship-value score for redirecting ``fleet`` onto enemy planet ``p``."""
    sim = ctx.sim
    par = ctx.params
    eta = fleet_calibrated_eta(fleet, p, sim, include_turn=(fleet.target != p.id))
    proj_owner, proj_ships = _project_planet_excluding_fleets(ctx, p, eta, {fleet.id})
    end_owner, _end_ships = _project_planet_end_excluding_fleets(ctx, p, {fleet.id})
    tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
    pv = par.defend_prod_swing_mult * _discounted_prod_raw(sim, p.production, tau_pv, delay_sec=eta)

    if proj_owner == ctx.player or end_owner == ctx.player:
        # Already captured without this fleet: small finite transit-discounted residual (never -1e9!)
        return -par.float_transit_cost_per_ship_sec * float(fleet.ships) * eta - 1.0

    def_ships = max(0.0, proj_ships)
    post_gar = float(fleet.ships) - def_ships
    if post_gar > 0.0:
        margin_f = post_gar / (post_gar + max(0.25, par.float_safety_margin_ships * 0.5))
        return (
            margin_f * pv
            - par.float_capture_cost_weight * def_ships
            - par.float_transit_cost_per_ship_sec * float(fleet.ships) * eta
        )
    # Defended target: prefer vulnerable high-PV targets closer to fleet
    vuln = math.exp(-max(0.0, def_ships - float(fleet.ships)) / max(5.0, float(fleet.ships)))
    return 0.25 * pv * vuln - 0.35 * max(0.0, def_ships - float(fleet.ships)) - par.float_transit_cost_per_ship_sec * float(fleet.ships) * eta


def _best_offensive_target_scored(
    ctx: HiveContext,
    fleet: Fleet,
    *,
    exclude_id: int,
    max_dist: float = 300.0,
) -> Tuple[Optional[int], float]:
    best_id: Optional[int] = None
    best_score = -1e18
    for p in ctx.sim.planets.values():
        if p.id == exclude_id or p.owner != ctx.opp:
            continue
        d = fleet_direct_distance(fleet, p)
        if d > max_dist:
            continue
        score = _score_offensive_target(ctx, fleet, p)
        if score > best_score:
            best_score = score
            best_id = p.id
    return best_id, best_score


# ---------------------------------------------------------------------------
# Hybrid Minds (Propose + Grade, plus optional prepare)
# ---------------------------------------------------------------------------


class SurrenderMind(Mind):
    """Hybrid Mind: detects hopeless games, makes all planets pass, and wastes fleets cleanly.

    When triggered (``ctx.surrender_active = True``):
    - Disables ``EvacuateMind`` and ``FloatMind`` so lost games are never stalled out.
    - Vetoes all actions from other minds via ``grade_action`` so every planet passes.
    - Redirects remaining friendly fleets (when Redirects ON) into the nearest non-friendly
      planet (neutral or enemy) that absorbs them *without flipping it* (falling back to the
      nearest non-friendly planet if none can absorb), with per-fleet redirect capping and
      anti-backtrack hysteresis to guarantee finite termination with no oscillation loops.
      *(Ready to emit a dedicated Surrender order if the simulator/arena adds one.)*
    """

    name = "Surrender"
    _MAX_CRASH_REDIRECTS_PER_FLEET = 2

    def __init__(self) -> None:
        self._last_sim_key: Optional[Tuple[int, int]] = None
        self._last_tick: int = -1
        self._was_surrendering: bool = False
        self._crash_redir_counts: Dict[int, int] = {}

    def reset(self) -> None:
        self._last_sim_key = None
        self._last_tick = -1
        self._was_surrendering = False
        self._crash_redir_counts.clear()

    def prepare(self, ctx: HiveContext) -> None:
        ctx.surrender_active = False
        sim = ctx.sim
        par = ctx.params

        # Maintain per-match surrender state and count actually executed crash redirects.
        sim_key = (id(sim), ctx.player)
        if sim_key != self._last_sim_key or sim.tick < self._last_tick:
            self._crash_redir_counts.clear()
            self._was_surrendering = False
        else:
            if self._was_surrendering and self._last_tick >= 0:
                for fid, (rtick, _prev_tid) in ctx.fleet_redir_history.items():
                    if rtick == self._last_tick:
                        self._crash_redir_counts[fid] = self._crash_redir_counts.get(fid, 0) + 1
            if self._crash_redir_counts:
                alive_fids = set(sim.fleets.keys())
                for fid in list(self._crash_redir_counts.keys()):
                    if fid not in alive_fids:
                        self._crash_redir_counts.pop(fid, None)
        prev_surrendering = self._was_surrendering
        self._last_sim_key = sim_key
        self._last_tick = sim.tick

        if par.surrender_enabled <= 0.5:
            self._was_surrendering = False
            return

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not en_planets:
            self._was_surrendering = False
            return

        # Case 1: Zero planets left — surrender if no realistic capture/comeback exists
        if not my_planets:
            if not sim.allow_redirect:
                ctx.surrender_active = True
                self._was_surrendering = True
                return
            my_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.player and fl.ships >= 1.0]
            max_fl = max((fl.ships for fl in my_fleets), default=0.0)
            min_cap_cost = min((p.ships for p in sim.planets.values()), default=1e9)
            cannot_capture_any = max_fl <= min_cap_cost + 1.0
            hopeless_ships = (
                ctx.en_total_ships >= 20.0
                and ctx.my_total_ships <= ctx.en_total_ships * par.surrender_ship_ratio
            )
            sticky_hopeless = (
                prev_surrendering
                and ctx.my_total_ships <= ctx.en_total_ships * max(par.surrender_ship_ratio, 0.25)
            )
            if cannot_capture_any or hopeless_ships or sticky_hopeless:
                ctx.surrender_active = True
            self._was_surrendering = ctx.surrender_active
            return

        # Case 2: Crushing ship AND production deficit after early game
        if float(sim.tick) * float(sim.tick_dt) < float(par.surrender_min_sec):
            self._was_surrendering = False
            return
        if (
            ctx.en_total_ships >= par.surrender_min_enemy_ships
            and ctx.my_total_ships <= ctx.en_total_ships * par.surrender_ship_ratio
            and ctx.my_total_prod <= ctx.en_total_prod * par.surrender_prod_ratio
        ):
            ctx.surrender_active = True
        elif (
            prev_surrendering
            and ctx.my_total_ships <= ctx.en_total_ships * max(par.surrender_ship_ratio, 0.25)
            and ctx.my_total_prod <= ctx.en_total_prod * max(par.surrender_prod_ratio, 0.35)
        ):
            # Stay committed if our own crash into an enemy planet nudged enemy ships slightly under 50
            ctx.surrender_active = True

        self._was_surrendering = ctx.surrender_active

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if not ctx.surrender_active:
            return []
        sim = ctx.sim
        if not sim.allow_redirect:
            return []

        my_fleets = [
            fl
            for fl in sim.fleets.values()
            if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
        ]
        if not my_fleets:
            return []

        non_friendly = [p for p in sim.planets.values() if p.owner != ctx.player]
        if not non_friendly:
            return []

        # Track friendly ships already committed toward every non-friendly planet (neutral OR enemy)
        # so crashing multiple fleets into the same planet never accidentally flips it.
        committed: Dict[int, float] = {}
        for p in non_friendly:
            tl = ctx.timelines[p.id]
            committed[p.id] = max(0.0, tl.inc_friendly + ctx.extra_inc_my.get(p.id, 0.0))
        extra_assigned_pass: Dict[int, float] = {}

        def _absorb_tier(p: Planet, fl: Fleet, eta: float, cur_tp: Optional[Planet]) -> int:
            """Return 2 (strictly absorbing), 1 (projected absorbing), or 0 (may flip)."""
            already = committed.get(p.id, 0.0)
            if cur_tp is not None and cur_tp.id == p.id:
                already = max(0.0, already - fl.ships)
            extra_here = extra_assigned_pass.get(p.id, 0.0)

            proj_owner, proj_ships = _project_planet_excluding_fleets(ctx, p, eta, {fl.id})
            if proj_owner == ctx.player:
                return 0
            end_owner, end_ships = _project_planet_end_excluding_fleets(ctx, p, {fl.id})
            if end_owner == ctx.player:
                return 0

            min_proj = min(float(proj_ships), float(end_ships))
            if min_proj <= extra_here + fl.ships + 1.0:
                return 0
            if float(p.ships) > already + fl.ships + 1.0:
                return 2
            # Projected absorbing (e.g. enemy planet regenerating/reinforced by arrival)
            return 1 if p.owner == ctx.opp else 0

        actions: List[Action] = []
        for fl in my_fleets:
            cur_tp = sim.planets.get(fl.target)
            cur_is_non_friendly = cur_tp is not None and cur_tp.owner != ctx.player

            cur_count = self._crash_redir_counts.get(fl.id, 0)
            # Hard cap on surrender redirects per fleet once heading at any non-friendly planet:
            # guarantees finite termination even if enemy owns all planets and drains targets.
            if cur_is_non_friendly and cur_count >= self._MAX_CRASH_REDIRECTS_PER_FLEET:
                continue

            hist = ctx.fleet_redir_history.get(fl.id)
            recent_prev_tid: Optional[int] = None
            if hist is not None and (sim.tick - hist[0]) <= 8:
                recent_prev_tid = hist[1]

            cur_eta = (
                fleet_calibrated_eta(fl, cur_tp, sim, include_turn=False)
                if cur_is_non_friendly and cur_tp is not None
                else float("inf")
            )
            cur_tier = (
                _absorb_tier(cur_tp, fl, cur_eta, cur_tp)
                if cur_is_non_friendly and cur_tp is not None
                else 0
            )
            # Once already crash-redirected onto a still-absorbing non-friendly planet, stay on course!
            if cur_is_non_friendly and cur_count >= 1 and cur_tier >= 1:
                continue

            # Find nearest absorbing non-friendly planet (neutral or enemy) by calibrated arrival ETA.
            best_strict: Optional[Tuple[float, float, Planet]] = None     # (eta, -ships, planet)
            best_projected: Optional[Tuple[float, float, Planet]] = None  # (eta, -ships, planet)
            best_fallback: Optional[Tuple[float, float, Planet]] = None   # (eta, -ships, planet)

            for p in non_friendly:
                is_cur = cur_tp is not None and p.id == cur_tp.id
                # Prevent immediate ping-pong back to the planet we just redirected away from.
                if not is_cur and cur_is_non_friendly and recent_prev_tid is not None and p.id == recent_prev_tid:
                    continue
                eta = cur_eta if is_cur else fleet_calibrated_eta(fl, p, sim, include_turn=True)
                tier = cur_tier if is_cur else _absorb_tier(p, fl, eta, cur_tp)
                key = (eta, -min(float(p.ships), 200.0), p)
                if tier == 2:
                    if best_strict is None or key[:2] < best_strict[:2]:
                        best_strict = key
                elif tier == 1:
                    if best_projected is None or key[:2] < best_projected[:2]:
                        best_projected = key
                if best_fallback is None or key[:2] < best_fallback[:2]:
                    best_fallback = key

            chosen_tier = 2 if best_strict is not None else (1 if best_projected is not None else 0)
            chosen_entry = best_strict or best_projected or best_fallback
            if chosen_entry is None:
                continue
            best_eta, _neg_sh, target_p = chosen_entry

            if cur_is_non_friendly and cur_tp is not None:
                # If already heading at an equally good tier (or fallback), stay on course unless
                # switching cuts arrival ETA by at least 0.50s (prevents oscillation/jitter).
                if cur_tier >= chosen_tier and best_eta >= cur_eta - 0.50:
                    continue
                if target_p.id == cur_tp.id:
                    continue

            if cur_is_non_friendly and cur_tp is not None:
                committed[cur_tp.id] = max(0.0, committed.get(cur_tp.id, 0.0) - fl.ships)
            committed[target_p.id] = committed.get(target_p.id, 0.0) + fl.ships
            extra_assigned_pass[target_p.id] = extra_assigned_pass.get(target_p.id, 0.0) + fl.ships

            mode = "crash-neutral" if target_p.owner == 0 else "crash-enemy"
            actions.append(
                Action.make_redirect(
                    priority=500.0 - min(50.0, best_eta),
                    mind=self.name,
                    description=f"surrender {mode} fl#{fl.id} ({fl.ships:.0f}s) -> P{target_p.id}",
                    target_id=target_p.id,
                    fleet_ids=[fl.id],
                    tags=("surrender", "surrender_crash"),
                )
            )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if not ctx.surrender_active:
            return None
        if action.action_type == "pass" or action.has_tag("surrender"):
            return None
        return Opinion(delta=-10000.0, mind=self.name, reason="surrendering: pass all planets")


def discounted_future_prod(
    ctx: HiveContext,
    prod: float,
    tau_sec: float,
    delay_sec: float = 0.0,
) -> float:
    """Exact discounted future ship production from ``delay_sec`` until round end."""
    return _discounted_prod_raw(ctx.sim, prod, tau_sec, delay_sec)


def _compute_deficit_waves(
    tl: PlanetTimeline,
    surv_buf: float,
    target_floor: float,
    extra_waves: Sequence[Tuple[float, float]] = (),
) -> List[Tuple[float, float]]:
    """Return monotonically increasing ``(wave_eta, cum_ships_needed)`` defense deadlines.

    - If the planet actually drops below ``0`` (lethal attack), hard arrival deadlines occur
      only at arrivals where ``hold_ships < 0`` (never creating false early deadlines on a
      non-lethal leading edge of a gradual bell-flux cloud!), while sizing each wave to lift
      ``hold_ships`` back up to ``target_floor``.
    - If the planet barely survives without flipping (``0 <= min_hold < surv_buf``), returns a
      single deadline at the trough ``eta`` requiring ``target_floor - min_hold`` ships.
    """
    if tl.inc_enemy <= 0.0 or not tl.hold_trace:
        return []
    lethal_waves: List[Tuple[float, float]] = []
    peak_req = 0.0
    min_hold = float("inf")
    min_eta = float("inf")
    for eta, hold_ships in tl.hold_trace:
        added = 0.0
        if extra_waves:
            for w_eta, w_sh in extra_waves:
                if w_eta <= eta + 1e-6:
                    added += w_sh
        eff_hold = hold_ships + added
        if eff_hold < min_hold:
            min_hold = eff_hold
            min_eta = eta
        if eff_hold < 0.0:
            req = float(target_floor) - eff_hold
            if req > peak_req + 1e-4:
                peak_req = req
                lethal_waves.append((eta, peak_req))
    if lethal_waves:
        return lethal_waves
    if min_hold < float(surv_buf) - 1e-4 and math.isfinite(min_eta):
        req = float(target_floor) - min_hold
        if req > 1e-4:
            return [(min_eta, req)]
    return []


def _planet_defense_value(
    ctx: HiveContext,
    planet: Planet,
    *,
    delay_sec: float,
    saved_garrison: float,
) -> float:
    """Economic ship-value of holding ``planet`` (discounted future production swing + saved garrison)."""
    par = ctx.params
    pv_prod = discounted_future_prod(ctx, planet.production, par.defend_prod_discount_tau_sec, delay_sec=delay_sec)
    return par.defend_prod_swing_mult * pv_prod + par.defend_garrison_save_weight * max(0.0, saved_garrison)


class DefendMind(Mind):
    """Multi-wave, soft-reservation, PV-priced defense Mind (single-type send & redirect proposals + grading)."""

    name = "Defend"

    def __init__(self) -> None:
        self._threatened: List[Tuple[float, Planet, float]] = []  # (first_wave_eta, planet, def_val)

    def _collect_helpers_and_plan_waves(
        self,
        ctx: HiveContext,
        target: Planet,
        waves: Sequence[Tuple[float, float]],
        avail_def_fleets: Sequence[Fleet],
        used_def_fids: set[int],
    ) -> Tuple[
        bool,
        List[SendLeg],
        List[Tuple[int, float]],
        List[int],
        float,
        float,
    ]:
        """Solve multi-wave defense for ``target`` using planet helpers (tapping soft cover) + fleet helpers.

        Returns ``(savable, immediate_send_legs, jit_reserves, chosen_fleet_ids, fleet_ships_used, total_need)``.
        """
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        max_need = waves[-1][1]
        last_wave_eta = waves[-1][0]
        p_margin = par.defend_planet_eta_margin_sec
        f_margin = par.defend_fleet_eta_margin_sec

        # Planet helpers: tap FloatDefenseMind's speculative soft cover only AFTER safe unthreatened
        # surplus from helpers that can also arrive before the wave deadline!
        # Entries: (best_eta, use_tun, planet, avail_for_def, safe_avail, soft_avail)
        planet_helpers: List[Tuple[float, bool, Planet, float, float, float]] = []
        for s in sim.planets.values():
            if s.owner != ctx.player or s.id == target.id:
                continue
            avail = ctx.available_ships_for_defense(s.id)
            if avail < 1.0:
                continue
            rd_tgt_s = ctx.redir_def_target.get(s.id, 0.0)
            safe_floor = max(ctx.reservations.get(s.id), rd_tgt_s)
            safe_avail = min(avail, max(0.0, ctx.live_ships.get(s.id, 0.0) - safe_floor))
            soft_avail = max(0.0, avail - safe_avail)
            want_est = min(max_need, avail)
            d_tun = ctx.tunnels.dist_for_ships(s.id, target.id, want_est)
            d_dir = ctx.tunnels.direct_dist_for_ships(s.id, target.id, want_est)
            eta_tun = d_tun / speed
            eta_dir = d_dir / speed
            use_tun = d_tun < d_dir - 1e-3 and eta_tun <= last_wave_eta - p_margin
            best_eta = eta_tun if use_tun else eta_dir
            if best_eta <= last_wave_eta - p_margin:
                planet_helpers.append((best_eta, use_tun, s, avail, safe_avail, soft_avail))
        planet_helpers.sort(key=lambda h: h[0])

        # Fleet helpers (Redirects ON): calibrated obstacle- + turn-aware ETAs matching PlanetTimeline!
        # Entries: (tier, eta, fleet)
        fleet_helpers: List[Tuple[int, float, Fleet]] = []
        if sim.allow_redirect and avail_def_fleets:
            front_blend = 1.0 if target.id in ctx.front_ids else max(0.0, min(1.0, float(target.production) / 100.0))
            max_lead = (
                par.defend_fleet_lead_rear_sec
                + front_blend * (par.defend_fleet_lead_front_sec - par.defend_fleet_lead_rear_sec)
            )
            for fl in avail_def_fleets:
                if fl.id in used_def_fids or fl.target == target.id:
                    continue
                cur_tl = ctx.timelines.get(fl.target)
                if cur_tl is not None and cur_tl.start_owner == ctx.player and cur_tl.inc_enemy > 0.0:
                    continue
                cur_tp = sim.planets.get(fl.target)
                is_winning_cap = (
                    cur_tp is not None
                    and cur_tl is not None
                    and cur_tl.final_owner == ctx.player
                    and (cur_tp.owner == ctx.opp or (cur_tp.owner == 0 and cur_tl.inc_enemy == 0.0))
                )
                if (
                    is_winning_cap
                    and cur_tp is not None
                    and cur_tp.owner == ctx.opp
                    and cur_tp.production > target.production + par.defend_fleet_skip_prod_margin
                ):
                    continue
                eta = fleet_calibrated_eta(fl, target, sim, include_turn=True)
                if eta <= last_wave_eta - f_margin and (last_wave_eta - eta) <= max_lead:
                    tier = 1 if is_winning_cap else 0
                    fleet_helpers.append((tier, eta, fl))
            fleet_helpers.sort(key=lambda item: (item[0], item[1]))

        # Multi-wave feasibility check: EVERY wave deadline must be covered by helpers arriving in time!
        for w_eta, cum_need in waves:
            p_reach = sum(h[3] for h in planet_helpers if h[0] <= w_eta - p_margin)
            if p_reach < cum_need - 1e-4:
                f_reach = sum(fl.ships for _tier, f_eta, fl in fleet_helpers if f_eta <= w_eta - f_margin)
                if p_reach + f_reach < cum_need - 1e-4:
                    return False, [], [], [], 0.0, max_need

        # Wave-by-wave minimum-ship allocation:
        # 1. Fill from planet helpers' SAFE surplus (above FloatDefense cover) first so we don't
        #    strip a planet 0.0s from a redirectable enemy cloud when safe surplus can arrive in time.
        # 2. Only if a wave still has remaining shortfall, tap helpers' FloatDefense soft cover
        #    (least-urgently threatened neighbors first).
        # 3. For any remaining wave shortfall planets cannot reach in time, pick minimum-overshoot
        #    fleet helper(s) from the lowest available tier (smallest fleet >= need_w first).
        p_rem_safe = [h[4] for h in planet_helpers]
        p_rem_soft = [h[5] for h in planet_helpers]
        p_used_soft = [False] * len(planet_helpers)
        soft_order = sorted(
            range(len(planet_helpers)),
            key=lambda idx: (-ctx.redir_def_eta.get(planet_helpers[idx][2].id, 999.0), planet_helpers[idx][0]),
        )
        f_used = [False] * len(fleet_helpers)
        chosen_fids: List[int] = []
        fleet_ships_used = 0.0
        p_imm = [0.0] * len(planet_helpers)
        p_jit = [0.0] * len(planet_helpers)
        committed_so_far = 0.0

        for w_eta, cum_need in waves:
            need_w = cum_need - committed_so_far
            if need_w <= 0.5:
                continue

            # Pass 1: safe surplus (does not expose neighbor to redirect feint)
            for pi_idx, (h_eta, _use_tun, _s, _avail, _safe, _soft) in enumerate(planet_helpers):
                if need_w <= 0.5:
                    break
                if h_eta > w_eta - p_margin or p_rem_safe[pi_idx] < 1.0:
                    continue
                want = min(need_w, p_rem_safe[pi_idx])
                if want < 1.0:
                    continue
                p_rem_safe[pi_idx] -= want
                committed_so_far += want
                need_w -= want
                if sim.allow_redirect and (w_eta - h_eta) > par.defend_jit_window_sec:
                    p_jit[pi_idx] += want
                else:
                    p_imm[pi_idx] += want

            # Pass 2: tap FloatDefense soft cover if safe surplus cannot fully cover this wave
            if need_w > 0.5:
                for pi_idx in soft_order:
                    if need_w <= 0.5:
                        break
                    h_eta = planet_helpers[pi_idx][0]
                    if h_eta > w_eta - p_margin or p_rem_soft[pi_idx] < 1.0:
                        continue
                    want = min(need_w, p_rem_soft[pi_idx])
                    if want < 1.0:
                        continue
                    p_rem_soft[pi_idx] -= want
                    p_used_soft[pi_idx] = True
                    committed_so_far += want
                    need_w -= want
                    if sim.allow_redirect and (w_eta - h_eta) > par.defend_jit_window_sec:
                        p_jit[pi_idx] += want
                    else:
                        p_imm[pi_idx] += want

            while need_w > 0.5 and fleet_helpers:
                picked_idx = -1
                for tier_want in (0, 1):
                    cands = [
                        (fi_idx, f_eta, fl)
                        for fi_idx, (t_i, f_eta, fl) in enumerate(fleet_helpers)
                        if not f_used[fi_idx] and t_i == tier_want and f_eta <= w_eta - f_margin
                    ]
                    if not cands:
                        continue
                    covering = [c for c in cands if c[2].ships >= need_w - 1e-4]
                    if covering:
                        # Smallest fleet that covers need_w (minimum overshoot!), tie-broken by earliest ETA
                        covering.sort(key=lambda c: (c[2].ships, c[1]))
                        picked_idx = covering[0][0]
                    else:
                        # No single fleet covers need_w -> take largest fleet in this tier to minimize count
                        cands.sort(key=lambda c: (-c[2].ships, c[1]))
                        picked_idx = cands[0][0]
                    break
                if picked_idx < 0:
                    break
                f_used[picked_idx] = True
                fl = fleet_helpers[picked_idx][2]
                chosen_fids.append(fl.id)
                fleet_ships_used += fl.ships
                committed_so_far += fl.ships
                need_w -= fl.ships

        legs: List[SendLeg] = []
        jit_reserves: List[Tuple[int, float]] = []
        for pi_idx, (_h_eta, use_tun, s, _avail, _safe, _soft) in enumerate(planet_helpers):
            if p_imm[pi_idx] >= 1.0:
                legs.append(
                    SendLeg(
                        src_id=s.id,
                        desired_ships=p_imm[pi_idx],
                        use_tunnel=use_tun,
                        tap_soft_reserves=p_used_soft[pi_idx],
                    )
                )
            if p_jit[pi_idx] >= 1.0:
                jit_reserves.append((s.id, p_jit[pi_idx]))

        return True, legs, jit_reserves, chosen_fids, fleet_ships_used, max_need

    def prepare(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        par = ctx.params
        self._threatened = []
        ctx.threatened_ids.clear()
        ctx.defended_need_remaining.clear()
        ctx.jit_defended_ids.clear()
        ctx.defend_desired_reserved.clear()

        soft_frac = max(0.0, min(1.0, float(par.defend_reserve_soft_frac)))
        hard_frac = 1.0 - soft_frac
        surv_buf = max(0.0, float(par.defend_survival_buffer_ships))
        target_floor = surv_buf + max(0.0, float(par.defend_safety_margin_ships))

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        nbr_prod_cred = max(0.0, float(par.defend_neighbor_future_prod_credit))

        for p in my_planets:
            tl = ctx.timelines[p.id]
            if tl.inc_enemy <= 0.0:
                continue
            # Trigger on BOTH outright loss (min_hold < 0) AND barely-surviving threats
            # (0 <= min_hold < survival_buffer) so bare-minimum captures are never ignored!
            trigger_waves = _compute_deficit_waves(tl, surv_buf, target_floor)
            if trigger_waves:
                first_eta = trigger_waves[0][0]
                peak_req = trigger_waves[-1][1]
                # Credit closer neighbors' future pre-launch production so far-away enemy fleets
                # don't prematurely lock up our planets when future production already covers them!
                nbr_future_prod = 0.0
                if nbr_prod_cred > 1e-6 and first_eta > par.defend_planet_eta_margin_sec:
                    for q in my_planets:
                        if q.id == p.id:
                            continue
                        eta_qp = ctx.tunnels.dist(q.id, p.id) / speed
                        pre_launch = first_eta - eta_qp - par.defend_planet_eta_margin_sec
                        if pre_launch > 0.0:
                            nbr_future_prod += float(q.production) * prod_rate * pre_launch
                prod_surplus_over_need = max(0.0, nbr_prod_cred * nbr_future_prod - peak_req)
                ideal_keep = max(0.0, ctx.live_ships[p.id] - prod_surplus_over_need)
                if ideal_keep > 1e-4:
                    ctx.defend_desired_reserved[p.id] = max(ctx.defend_desired_reserved.get(p.id, 0.0), ideal_keep)
                    if hard_frac > 1e-6:
                        ctx.reservations.reserve(p.id, ideal_keep * hard_frac, max_ships=ctx.live_ships[p.id])
                ctx.threatened_ids.add(p.id)
                def_val = _planet_defense_value(ctx, p, delay_sec=first_eta, saved_garrison=ctx.live_ships[p.id])
                self._threatened.append((first_eta, p, def_val))
            else:
                keep = max(0.0, ctx.live_ships[p.id] - max(0.0, tl.min_friendly_ships - surv_buf))
                if sim.allow_redirect and tl.first_enemy_eta > par.defend_feint_taper_eta_sec and keep > 0.0:
                    span = max(0.25, par.defend_feint_taper_eta_sec)
                    urgency = max(
                        par.defend_feint_taper_min,
                        min(1.0, (2.0 * par.defend_feint_taper_eta_sec - tl.first_enemy_eta) / span),
                    )
                    keep *= urgency
                if keep > 0.0:
                    ctx.defend_desired_reserved[p.id] = max(ctx.defend_desired_reserved.get(p.id, 0.0), keep)
                    if hard_frac > 1e-6:
                        ctx.reservations.reserve(p.id, keep * hard_frac, max_ships=ctx.live_ships[p.id])
                    if tl.min_friendly_ships < par.defend_danger_margin_ships:
                        ctx.threatened_ids.add(p.id)

        # Sort by earliest threatened wave, breaking ties by highest economic planet defense value
        self._threatened.sort(key=lambda item: (item[0], -item[2]))

        # Pure-proposal JIT pre-reservation in prepare() (keeps suggest_actions() side-effect free
        # and makes ctx.jit_defended_ids visible to EvacuateMind & FloatDefenseMind from round 0).
        if sim.allow_redirect and self._threatened:
            avail_fleets = [
                fl for fl in sim.fleets.values() if fl.owner == ctx.player and fl.ships >= 1.0
            ]
            used_fids: set[int] = set()
            for first_eta, target, _def_val in self._threatened:
                tl = ctx.timelines[target.id]
                waves = _compute_deficit_waves(tl, surv_buf, target_floor)
                if not waves:
                    continue
                savable, legs, jit_res, fids, _fsh, _need = self._collect_helpers_and_plan_waves(
                    ctx, target, waves, avail_fleets, used_fids
                )
                if savable and jit_res:
                    pure_jit = (not legs) and (not fids)
                    for sid, amt in jit_res:
                        # Only reserve the deficit above what sid will produce before its JIT launch!
                        sp = sim.planets[sid]
                        eta_st = ctx.tunnels.dist(sid, target.id) / speed
                        pre_jit_sec = max(0.0, first_eta - eta_st - par.defend_jit_window_sec)
                        pre_jit_prod = nbr_prod_cred * float(sp.production) * prod_rate * pre_jit_sec
                        net_jit_res = max(0.0, amt - pre_jit_prod)
                        if net_jit_res > 1e-4:
                            ctx.defend_desired_reserved[sid] = min(
                                ctx.live_ships[sid],
                                ctx.defend_desired_reserved.get(sid, 0.0) + net_jit_res,
                            )
                            # Only hard-reserve when pure_jit so DefendMind never blocks its own
                            # immediate Wave-1 legs on the same tick; advisory defend_desired_reserved
                            # still stops FeedFront/Expand/Attack from leaking Wave-2+ ships!
                            if pure_jit and hard_frac > 1e-6:
                                ctx.reservations.reserve(sid, net_jit_res * hard_frac, max_ships=ctx.live_ships[sid])
                    if pure_jit:
                        ctx.jit_defended_ids.add(target.id)

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        surv_buf = max(0.0, float(par.defend_survival_buffer_ships))
        target_floor = surv_buf + max(0.0, float(par.defend_safety_margin_ships))
        actions: List[Action] = []

        ctx.defended_need_remaining.clear()

        avail_def_fleets: List[Fleet] = (
            [
                fl
                for fl in sim.fleets.values()
                if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
            ]
            if sim.allow_redirect
            else []
        )
        used_def_fids: set[int] = set()

        for _first_eta, target, _prep_val in self._threatened:
            if target.id in ctx.jit_defended_ids:
                continue
            tl = ctx.timelines[target.id]
            extra_w = ctx.extra_defend_waves.get(target.id, ())
            waves = _compute_deficit_waves(tl, surv_buf, target_floor, extra_w)
            if not waves:
                continue

            first_wave_eta = waves[0][0]
            saved_garrison = ctx.live_ships.get(target.id, 0.0) + tl.inc_friendly
            def_val = _planet_defense_value(ctx, target, delay_sec=first_wave_eta, saved_garrison=saved_garrison)

            savable, legs, jit_res, chosen_fids, fleet_ships_used, total_need = (
                self._collect_helpers_and_plan_waves(ctx, target, waves, avail_def_fleets, used_def_fids)
            )

            if savable:
                for fid in chosen_fids:
                    used_def_fids.add(fid)

                # Single-type actions only (no mixed send+redirect actions):
                # when joint help is needed, the highest-priority single action fires first,
                # updating ctx.extra_defend_waves so the next deliberation round commits the rest.
                if chosen_fids:
                    prio = (
                        par.defend_redir_base_bias
                        + par.defend_value_scale * def_val
                        - par.defend_redir_cost_weight * fleet_ships_used
                    )
                    actions.append(
                        Action.make_redirect(
                            priority=prio,
                            mind=self.name,
                            description=f"redir-defend P{target.id} ({fleet_ships_used:.0f}s, waves={len(waves)})",
                            target_id=target.id,
                            fleet_ids=chosen_fids,
                            tags=("defend", "redirect_defend"),
                            meta={"need": total_need, "def_val": def_val},
                        )
                    )

                if legs:
                    leg_ships = sum(lg.desired_ships for lg in legs)
                    prio = (
                        par.defend_base_bias
                        + par.defend_value_scale * def_val
                        - par.defend_cost_weight * leg_ships
                    )
                    actions.append(
                        Action.make_send(
                            priority=prio,
                            mind=self.name,
                            description=f"defend P{target.id} (need={total_need:.1f}, eta={first_wave_eta:.1f}s)",
                            target_id=target.id,
                            legs=legs,
                            tags=("defend",),
                            meta={"need": total_need, "loss_eta": first_wave_eta, "def_val": def_val},
                        )
                    )
                if jit_res and not legs and not chosen_fids:
                    ctx.jit_defended_ids.add(target.id)
            else:
                ctx.defended_need_remaining[target.id] = total_need
                loss_eta = tl.first_loss_eta if math.isfinite(tl.first_loss_eta) else first_wave_eta
                if (
                    tl.will_flip_to_enemy
                    and target.production >= par.defend_recap_min_prod
                    and loss_eta < par.defend_recap_max_loss_eta_sec
                    and ctx.extra_inc_my.get(target.id, 0.0) < 1.0
                ):
                    recap_helpers: List[Tuple[float, bool, Planet, float, bool]] = []
                    for s in sim.planets.values():
                        if s.owner != ctx.player or s.id == target.id:
                            continue
                        avail = ctx.available_ships_for_defense(s.id)
                        if avail < 2.0:
                            continue
                        taps_soft = avail > ctx.available_ships(s.id) + 1e-4
                        d_tun = ctx.tunnels.dist_for_ships(s.id, target.id, min(avail, tl.final_ships + 5.0))
                        d_dir = ctx.tunnels.direct_dist_for_ships(s.id, target.id, min(avail, tl.final_ships + 5.0))
                        use_tun = d_tun < d_dir - 1e-3
                        eta = (d_tun if use_tun else d_dir) / speed
                        if loss_eta < eta <= loss_eta + par.defend_recap_window_sec:
                            recap_helpers.append((eta, use_tun, s, avail, taps_soft))
                    recap_helpers.sort(key=lambda h: h[0])
                    if recap_helpers:
                        worst_eta = recap_helpers[-1][0]
                        evac_missing = max(0.0, -ctx.extra_inc_my.get(target.id, 0.0))
                        enemy_after = (
                            tl.final_ships
                            + evac_missing
                            + target.production * prod_rate * max(0.0, worst_eta - loss_eta)
                            + target_floor
                        )
                        if sum(h[3] for h in recap_helpers) >= enemy_after:
                            recap_legs: List[SendLeg] = []
                            rem = enemy_after
                            for _eta, use_tun, s, avail, taps_soft in recap_helpers:
                                if rem <= 0.5:
                                    break
                                want = min(rem, avail)
                                if want >= 1.0:
                                    recap_legs.append(
                                        SendLeg(
                                            src_id=s.id,
                                            desired_ships=want,
                                            use_tunnel=use_tun,
                                            tap_soft_reserves=taps_soft,
                                        )
                                    )
                                    rem -= want
                            if recap_legs:
                                recap_pv = par.defend_prod_swing_mult * discounted_future_prod(
                                    ctx, target.production, par.defend_prod_discount_tau_sec, delay_sec=worst_eta
                                )
                                prio = (
                                    par.defend_recap_base_bias
                                    + par.defend_recap_value_scale * recap_pv
                                    - par.defend_recap_cost_weight * enemy_after
                                )
                                actions.append(
                                    Action.make_send(
                                        priority=prio,
                                        mind=self.name,
                                        description=f"recapture P{target.id} (need={enemy_after:.1f})",
                                        target_id=target.id,
                                        legs=recap_legs,
                                        tags=("defend", "recapture"),
                                        meta={"need": enemy_after, "recap_pv": recap_pv},
                                    )
                                )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass":
            return None
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        # 1. Economic reinforce bonus proportional to discounted future production of the threatened planet!
        if action.target_id is not None and action.target_id in ctx.threatened_ids and not action.has_tag("defend"):
            tp = sim.planets.get(action.target_id)
            if tp is not None and tp.owner == ctx.player:
                tl = ctx.timelines[tp.id]
                delay = tl.first_loss_eta if math.isfinite(tl.first_loss_eta) else (
                    tl.first_enemy_eta if math.isfinite(tl.first_enemy_eta) else 0.0
                )
                def_val = _planet_defense_value(ctx, tp, delay_sec=delay, saved_garrison=ctx.live_ships.get(tp.id, 0.0))
                if action.action_type == "send":
                    contrib = sum(leg.desired_ships for leg in action.send_legs)
                elif action.action_type == "redirect":
                    contrib = sum(
                        float(sim.fleets[fid].ships) for fid in action.fleet_ids if fid in sim.fleets
                    )
                else:
                    contrib = 0.0
                need_est = max(
                    par.defend_survival_buffer_ships,
                    ctx.defended_need_remaining.get(tp.id, tl.max_deficit + par.defend_survival_buffer_ships),
                )
                cov_frac = min(1.0, contrib / max(1.0, need_est))
                bonus = par.defend_grade_reinforce_scale * def_val * cov_frac
                if bonus > 0.25:
                    return Opinion(delta=bonus, mind=self.name, reason="reinforces threatened planet (PV)")

        # 2. Soft-reservation drain grading: penalize eating into explicit defense reserves proportionally
        #    to the threatened planet's discounted PV, crediting profitable pre-arrival neutral payback!
        if action.action_type == "send" and not action.has_tag("defend") and not action.has_tag("evacuate"):
            penalty = 0.0
            tp_dst = sim.planets.get(action.target_id) if action.target_id is not None else None
            for leg in action.send_legs:
                src_p = sim.planets.get(leg.src_id)
                if src_p is None:
                    continue
                desired_res = ctx.defend_desired_reserved.get(leg.src_id, 0.0)
                live_now = ctx.live_ships.get(leg.src_id, 0.0)
                free_ideal = max(0.0, live_now - desired_res)
                excess_drain = max(0.0, leg.desired_ships - free_ideal)

                if desired_res > 1e-4 and excess_drain > 1e-4:
                    tl_src = ctx.timelines[leg.src_id]
                    # If src_p itself has NO incoming enemy fleets (its reserve is purely a JIT helper
                    # reserve for another threatened planet) and this friendly-to-friendly move shifts
                    # ships strictly closer to a threatened planet, do not penalize it as draining defense!
                    if (
                        tl_src.inc_enemy <= 1e-3
                        and tp_dst is not None
                        and tp_dst.owner == ctx.player
                        and ctx.threatened_ids
                        and any(
                            ctx.tunnels.dist(tp_dst.id, th_id) < ctx.tunnels.dist(leg.src_id, th_id) - 1e-3
                            for th_id in ctx.threatened_ids
                        )
                    ):
                        continue
                    threat_eta = tl_src.first_loss_eta if math.isfinite(tl_src.first_loss_eta) else (
                        tl_src.first_enemy_eta if math.isfinite(tl_src.first_enemy_eta) else 0.0
                    )
                    # Payback exception: if expanding to a nearby neutral that returns net-positive ships
                    # BEFORE the enemy reaches src_p, credit that payback against the drain!
                    payback_credit = 0.0
                    if tp_dst is not None and tp_dst.owner == 0 and threat_eta > 0.0:
                        d_out = ctx.tunnels.dist_for_ships(leg.src_id, tp_dst.id, leg.desired_ships)
                        d_back = ctx.tunnels.dist_for_ships(tp_dst.id, leg.src_id, max(1.0, leg.desired_ships))
                        prod_window = threat_eta - (d_out + d_back) / speed
                        if prod_window > 0.0:
                            payback_credit = max(
                                0.0,
                                tp_dst.production * prod_rate * prod_window - float(tp_dst.ships),
                            )
                    eff_drain = max(0.0, excess_drain - payback_credit)
                    if eff_drain > 1e-4:
                        src_val = _planet_defense_value(
                            ctx, src_p, delay_sec=threat_eta, saved_garrison=live_now
                        )
                        drain_frac = min(1.0, eff_drain / max(1.0, desired_res))
                        penalty -= par.defend_grade_drain_scale * src_val * drain_frac
                elif (
                    leg.src_id in ctx.front_ids
                    and sim.allow_redirect
                    and ctx.rush_threat_level > 1e-4
                    and par.defend_grade_front_min_ships > 1e-4
                ):
                    rem_after = live_now - leg.desired_ships
                    if rem_after < par.defend_grade_front_min_ships:
                        short_frac = min(1.0, (par.defend_grade_front_min_ships - rem_after) / par.defend_grade_front_min_ships)
                        penalty -= par.defend_grade_front_empty_penalty * ctx.rush_threat_level * short_frac
            if penalty < -1e-4:
                return Opinion(delta=penalty, mind=self.name, reason="drains threatened reserve (PV)")
        return None


class FloatDefenseMind(Mind):
    """Physics-based Float-Defense Mind: soft cluster cover, repositioning proposals & PV grading.

    Defends against nearby floating / redirectable enemy fleets when ``allow_redirect=True``:
    jointly evaluates ALL enemy fleets (no minimum-ship cutoff and no hard distance wall) with
    obstacle- and turn-radius-calibrated leading-edge + main-body ETAs, neighbor reactive backup,
    friendly redirectable fleet credits, and connected-component budget caps
    (``redir_def_cluster_budget_mult``).
    - ``prepare()``: records soft cluster reserves/deficits/ETAs (never hard-blocking when ``soft_frac=1.0``).
    - ``suggest_actions()``: proactively proposes single-type cluster-repositioning sends or idle
      fleet redirects to fortify exposed/surrounded planets with deficit.
    - ``grade_action()``: unbounded discounted-PV grading with pre-arrival neutral payback credit
      and non-overlapping partition against ``DefendMind`` explicit reserves.
    """

    name = "FloatDefense"

    @staticmethod
    def _busy_friendly_fleet_ids(ctx: HiveContext) -> Set[int]:
        """Identify friendly fleets committed to winning neutral/enemy captures."""
        sim = ctx.sim
        busy: Set[int] = set()
        for fl in sim.fleets.values():
            if fl.owner != ctx.player or fl.ships <= 0.0:
                continue
            tp = sim.planets.get(fl.target)
            tl = ctx.timelines.get(fl.target)
            if tp is None or tl is None:
                continue
            if tl.final_owner == ctx.player and (
                tp.owner == ctx.opp or (tp.owner == 0 and tl.inc_enemy <= 0.0)
            ):
                busy.add(fl.id)
        return busy

    def prepare(self, ctx: HiveContext) -> None:
        ctx.redir_def_reserved.clear()
        ctx.redir_def_deficit.clear()
        ctx.redir_def_target.clear()
        ctx.redir_def_eta.clear()
        sim = ctx.sim
        par = ctx.params
        if not sim.allow_redirect or par.redir_def_cluster_budget_mult <= 1e-6:
            return

        en_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        if not en_fleets:
            return

        my_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.player and fl.ships > 0.0]
        busy_ids = self._busy_friendly_fleet_ids(ctx)

        cover = compute_cluster_tie_down(
            sim,
            defender_owner=ctx.player,
            attacker_fleets=en_fleets,
            budget_mult=par.redir_def_cluster_budget_mult,
            threat_tau_sec=par.redir_def_threat_tau_sec,
            reaction_sec=par.redir_def_reaction_sec,
            edge_frac=par.redir_def_edge_frac,
            edge_buffer_ships=par.redir_def_edge_buffer_ships,
            prod_credit=par.redir_def_prod_credit,
            neighbor_credit=par.redir_def_neighbor_credit,
            idle_fleet_credit=par.redir_def_idle_fleet_credit,
            busy_fleet_credit=par.redir_def_busy_fleet_credit,
            direct_target_mult=par.redir_def_direct_target_mult,
            urgency_tau_sec=par.redir_def_urgency_tau_sec,
            prod_discount_tau_sec=par.defend_prod_discount_tau_sec,
            tunnels=ctx.tunnels,
            planet_ships_map=ctx.live_ships,
            defender_fleets=my_fleets,
            busy_defender_fleet_ids=busy_ids,
        )

        soft_frac = max(0.0, min(1.0, float(par.redir_def_soft_frac)))
        hard_frac = 1.0 - soft_frac
        for pid, amt in cover.reserved_by_planet.items():
            if amt > 1e-4 and pid in ctx.live_ships:
                ctx.redir_def_reserved[pid] = min(ctx.live_ships[pid], amt)
                if hard_frac > 1e-6:
                    ctx.reservations.reserve(pid, amt * hard_frac, max_ships=ctx.live_ships[pid])
        ctx.redir_def_deficit.update(cover.deficit_by_planet)
        ctx.redir_def_target.update(cover.target_garrison_by_planet)
        ctx.redir_def_eta.update(cover.threat_eta_by_planet)

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        par = ctx.params
        if ctx.surrender_active or not sim.allow_redirect or not ctx.redir_def_deficit:
            return []

        speed = max(1e-6, float(sim.fleet_speed))
        tau_u = max(0.25, float(par.redir_def_urgency_tau_sec))
        tau_eta = max(0.25, float(par.redir_def_propose_eta_tau_sec))
        busy_ids = self._busy_friendly_fleet_ids(ctx)
        idle_fleets = [
            fl
            for fl in sim.fleets.values()
            if fl.owner == ctx.player
            and fl.ships >= 1.0
            and fl.id not in ctx.redirected_fleets
            and fl.id not in busy_ids
        ]

        actions: List[Action] = []
        # Process highest-deficit / most urgent exposed planets first
        ordered_deficits = sorted(
            ctx.redir_def_deficit.items(),
            key=lambda kv: (-kv[1], ctx.redir_def_eta.get(kv[0], 999.0)),
        )
        for target_id, raw_def in ordered_deficits:
            if target_id in ctx.defend_queued_ids or target_id in ctx.defended_need_remaining:
                continue
            target = sim.planets.get(target_id)
            if target is None or target.owner != ctx.player:
                continue
            need = raw_def - ctx.extra_inc_my.get(target_id, 0.0)
            if need < 1.0:
                continue

            threat_eta = ctx.redir_def_eta.get(target_id, 0.0)
            target_goal = max(need, ctx.redir_def_target.get(target_id, need))
            live_now = ctx.live_ships.get(target_id, 0.0)
            pv = _planet_defense_value(ctx, target, delay_sec=threat_eta, saved_garrison=live_now)
            urgency = math.exp(-threat_eta / tau_u)

            # 1. Single-type planet-to-planet cluster repositioning from surplus neighbors
            helpers: List[Tuple[float, bool, Planet, float]] = []
            for s in sim.planets.values():
                if s.owner != ctx.player or s.id == target_id:
                    continue
                surplus = ctx.surplus_ships(s.id)
                if surplus < 1.0:
                    continue
                want_est = min(need, surplus)
                d_tun = ctx.tunnels.dist_for_ships(s.id, target_id, want_est)
                d_dir = ctx.tunnels.direct_dist_for_ships(s.id, target_id, want_est)
                use_tun = d_tun < d_dir - 1e-3
                eta = (d_tun if use_tun else d_dir) / speed
                helpers.append((eta, use_tun, s, surplus))
            helpers.sort(key=lambda h: h[0])

            if helpers:
                legs: List[SendLeg] = []
                rem = need
                weighted_eta = 0.0
                sent_total = 0.0
                for h_eta, use_tun, s, surplus in helpers:
                    if rem < 1.0:
                        break
                    want = min(rem, surplus)
                    if want < 1.0:
                        continue
                    legs.append(SendLeg(src_id=s.id, desired_ships=want, use_tunnel=use_tun))
                    weighted_eta += want * h_eta
                    sent_total += want
                    rem -= want
                if legs and sent_total >= 1.0:
                    avg_eta = weighted_eta / sent_total
                    cov_frac = min(1.0, sent_total / max(1.0, target_goal))
                    transit_disc = math.exp(-avg_eta / tau_eta)
                    prio = (
                        par.redir_def_propose_bias
                        + par.redir_def_propose_pv_scale * pv * cov_frac * urgency * transit_disc
                        - par.redir_def_propose_cost_weight * sent_total
                    )
                    actions.append(
                        Action.make_send(
                            priority=prio,
                            mind=self.name,
                            description=f"cluster-cover P{target_id} (+{sent_total:.0f}s, eta={avg_eta:.1f}s)",
                            target_id=target_id,
                            legs=legs,
                            tags=("redir_defend",),
                            meta={"deficit": need, "threat_eta": threat_eta, "pv": pv},
                        )
                    )

            # 2. Separate single-type idle-fleet repositioning (minimum-overshoot nearby fleet)
            if idle_fleets:
                f_cands: List[Tuple[float, Fleet]] = []
                for fl in idle_fleets:
                    if fl.target == target_id:
                        continue
                    cur_tl = ctx.timelines.get(fl.target)
                    if cur_tl is not None and cur_tl.start_owner == ctx.player and cur_tl.inc_enemy > 0.0:
                        continue
                    f_eta = fleet_calibrated_eta(fl, target, sim, include_turn=True)
                    f_cands.append((f_eta, fl))
                if f_cands:
                    # Prefer smallest fleet covering need (min overshoot), else nearest fast fleet
                    covering = [(fl.ships, f_eta, fl) for f_eta, fl in f_cands if fl.ships >= need - 1e-4]
                    if covering:
                        covering.sort(key=lambda item: (item[0] * (1.0 + item[1] / tau_eta), item[1]))
                        f_eta, pick_fl = covering[0][1], covering[0][2]
                    else:
                        f_cands.sort(key=lambda item: (item[0] / max(1.0, item[1].ships ** 0.35), item[0]))
                        f_eta, pick_fl = f_cands[0]
                    cov_frac = min(1.0, float(pick_fl.ships) / max(1.0, target_goal))
                    transit_disc = math.exp(-f_eta / tau_eta)
                    prio_r = (
                        par.redir_def_redir_bias
                        + par.redir_def_propose_pv_scale * pv * cov_frac * urgency * transit_disc
                        - par.redir_def_redir_cost_weight * float(pick_fl.ships)
                    )
                    actions.append(
                        Action.make_redirect(
                            priority=prio_r,
                            mind=self.name,
                            description=f"redir-cover P{target_id} (fl#{pick_fl.id} {pick_fl.ships:.0f}s)",
                            target_id=target_id,
                            fleet_ids=[pick_fl.id],
                            tags=("redir_defend", "redirect_defend"),
                            meta={"deficit": need, "threat_eta": threat_eta, "pv": pv},
                        )
                    )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or not ctx.sim.allow_redirect:
            return None
        par = ctx.params
        sim = ctx.sim
        if not ctx.redir_def_reserved and not ctx.redir_def_deficit:
            return None

        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        tau_u = max(0.25, float(par.redir_def_urgency_tau_sec))
        delta = 0.0
        reasons: List[str] = []

        # 1. Unbounded PV-scaled reward for reinforcing an under-covered cluster planet
        if (
            action.target_id is not None
            and action.target_id in ctx.redir_def_deficit
            and not action.has_tag("redir_defend")
        ):
            tp = sim.planets.get(action.target_id)
            if tp is not None and tp.owner == ctx.player:
                deficit = ctx.redir_def_deficit[tp.id]
                target_goal = max(deficit, ctx.redir_def_target.get(tp.id, deficit))
                threat_eta = ctx.redir_def_eta.get(tp.id, 0.0)
                ships = action.planned_ships(sim)
                pv = _planet_defense_value(ctx, tp, delay_sec=threat_eta, saved_garrison=ctx.live_ships.get(tp.id, 0.0))
                cov_frac = min(1.0, min(deficit, ships) / max(1.0, target_goal))
                urgency = math.exp(-threat_eta / tau_u)
                boost = par.redir_def_grade_reinforce_scale * pv * cov_frac * urgency
                if boost > 1e-4:
                    delta += boost
                    reasons.append(f"covers P{tp.id} (PV)")

        # 2. Unbounded PV-scaled penalty for draining soft cluster cover (non-overlapping with DefendMind
        #    explicit reserves, and crediting pre-arrival neutral payback!)
        if (
            action.action_type == "send"
            and not action.has_tag("defend")
            and not action.has_tag("evacuate")
            and not action.has_tag("redir_defend")
        ):
            drain_pen = 0.0
            tp_dst = sim.planets.get(action.target_id) if action.target_id is not None else None
            for leg in action.send_legs:
                src_p = sim.planets.get(leg.src_id)
                if src_p is None:
                    continue
                target_goal = ctx.redir_def_target.get(leg.src_id, 0.0)
                if target_goal <= 1e-4:
                    continue
                live_now = ctx.live_ships.get(leg.src_id, 0.0)
                # Partition cleanly against DefendMind explicit reserve so no ship is double-penalized
                free_rd = max(0.0, live_now - target_goal)
                excess_rd = max(0.0, leg.desired_ships - free_rd)
                def_explicit = ctx.defend_desired_reserved.get(leg.src_id, 0.0)
                excess_def = max(0.0, leg.desired_ships - max(0.0, live_now - def_explicit))
                rd_drain = max(0.0, excess_rd - excess_def)
                if rd_drain <= 1e-4:
                    continue

                threat_eta = ctx.redir_def_eta.get(leg.src_id, 0.0)
                payback_credit = 0.0
                if tp_dst is not None and tp_dst.owner == 0 and threat_eta > 0.0:
                    d_out = ctx.tunnels.dist_for_ships(leg.src_id, tp_dst.id, leg.desired_ships)
                    d_back = ctx.tunnels.dist_for_ships(tp_dst.id, leg.src_id, max(1.0, leg.desired_ships))
                    prod_window = threat_eta - (d_out + d_back) / speed
                    if prod_window > 0.0:
                        payback_credit = max(
                            0.0,
                            tp_dst.production * prod_rate * prod_window - float(tp_dst.ships),
                        )
                eff_drain = max(0.0, rd_drain - payback_credit)
                if eff_drain <= 1e-4:
                    continue

                src_pv = _planet_defense_value(ctx, src_p, delay_sec=threat_eta, saved_garrison=live_now)
                drain_frac = min(1.0, eff_drain / max(1.0, target_goal))
                urgency = math.exp(-threat_eta / tau_u)
                def_rd = ctx.redir_def_deficit.get(leg.src_id, 0.0)
                deficit_boost = 1.0 + par.redir_def_deficit_drain_mult * (def_rd / max(1.0, target_goal))
                drain_pen += par.redir_def_grade_drain_scale * src_pv * drain_frac * urgency * deficit_boost
            if drain_pen > 1e-4:
                delta -= drain_pen
                reasons.append("drains cluster cover (PV)")

        if abs(delta) > 1e-4:
            return Opinion(delta=delta, mind=self.name, reason=", ".join(reasons))
        return None


def _lethal_wave_edge_eta(tl: PlanetTimeline, opp: int) -> float:
    """Return the leading-edge arrival ETA (seconds) of the enemy wave that flips ``tl``.

    Under 5-slice bell-flux timelines, ``tl.first_loss_eta`` is the slice that pushes ships < 0,
    often 0.2..0.5s *after* the cloud's leading edge starts killing the garrison. Extracting the
    earliest slice among enemy fleets participating in the lethal flip lets ``EvacuateMind``
    launch right before the leading edge touches the planet, conserving 100% of the garrison
    without panicking early over an unrelated distant skirmish.
    """
    if not math.isfinite(tl.first_loss_eta):
        return tl.first_enemy_eta
    loss_t = tl.first_loss_eta
    lethal_fids: Set[int] = set()
    for ev in tl.arrivals:
        if ev.owner == opp and (loss_t - 0.75) <= ev.eta <= (loss_t + 1e-4):
            lethal_fids.add(ev.fleet_id)
    if not lethal_fids:
        return min(tl.first_enemy_eta, loss_t)
    edge_etas = [ev.eta for ev in tl.arrivals if ev.owner == opp and ev.fleet_id in lethal_fids]
    return min(edge_etas) if edge_etas else loss_t


class EvacuateMind(Mind):
    """Fires a 100% fleet out of a doomed planet right before the enemy's leading edge lands.

    Conserves the full garrison as a mobile harasser, counter-capture, replacement neutral, or
    friendly rally/rescue when no physical backup can prevent capture. Every term is priced in
    ship units (with discounted future-ship PV for destinations and tunable multipliers) and
    never evacuates our last planet alive or when ``SurrenderMind`` is active.
    """

    name = "Evacuate"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        neutral_planets = [p for p in sim.planets.values() if p.owner == 0]
        # Never evacuate our very last planet alive (don't stall out lost games).
        if len(my_planets) <= 1 or not enemy_planets:
            return []

        avail_fleets: List[Fleet] = (
            [
                fl
                for fl in sim.fleets.values()
                if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
            ]
            if sim.allow_redirect
            else []
        )

        actions: List[Action] = []
        tau_td = max(0.25, float(par.redir_def_threat_tau_sec))
        tau_pv = max(0.5, float(par.defend_prod_discount_tau_sec))

        for p in my_planets:
            ships_now = ctx.live_ships.get(p.id, 0.0)
            if ships_now < 1.0:
                continue

            tl = ctx.timelines[p.id]
            if tl.inc_enemy <= 0.0 or tl.max_deficit <= 0.0 or tl.final_owner == ctx.player:
                continue
            # Never evacuate a planet DefendMind is holding JIT reserves for or already defending/recapturing!
            if p.id in ctx.jit_defended_ids or p.id in ctx.defend_queued_ids:
                continue

            loss_eta = tl.first_loss_eta
            edge_eta = _lethal_wave_edge_eta(tl, ctx.opp)
            # Trigger right before the lethal cloud's leading edge touches p so 100% of garrison survives!
            if edge_eta > par.evac_trigger_eta_sec:
                continue

            # Confirm NO physical backup (other friendly planets or redirectable fleets) can save p.
            need = tl.max_deficit + 0.5
            if need <= 0.5:
                continue

            backup_reach = 0.0
            for s in my_planets:
                if s.id == p.id:
                    continue
                avail = ctx.available_ships_for_defense(s.id)
                if avail < 1.0:
                    continue
                eta_s = (
                    min(
                        ctx.tunnels.dist_for_ships(s.id, p.id, min(need, avail)),
                        ctx.tunnels.direct_dist_for_ships(s.id, p.id, min(need, avail)),
                    )
                    / speed
                )
                if eta_s <= loss_eta - par.defend_planet_eta_margin_sec:
                    backup_reach += avail
                    if backup_reach >= need:
                        break
            if backup_reach >= need:
                continue

            if sim.allow_redirect:
                for fl in avail_fleets:
                    if fl.target == p.id:
                        continue
                    cur_tl = ctx.timelines.get(fl.target)
                    if cur_tl is not None and cur_tl.start_owner == ctx.player and cur_tl.inc_enemy > 0.0:
                        continue
                    if fleet_calibrated_eta(fl, p, sim, include_turn=True) <= loss_eta - par.defend_fleet_eta_margin_sec:
                        backup_reach += fl.ships
                        if backup_reach >= need:
                            break
                if backup_reach >= need:
                    continue

            # Continuous positional ship-value adjustment (no hard enemy_depth cutoff!):
            # Abandoning a garrison inside our own cluster gifts the enemy +ships_now inside our core,
            # whereas evacuating a deep enemy outpost converts a doomed garrison into a mobile threat.
            d_near_en = min(ctx.tunnels.direct_dist(p.id, ep.id) for ep in enemy_planets)
            d_near_my = min(ctx.tunnels.direct_dist(p.id, fp.id) for fp in my_planets if fp.id != p.id)
            enemy_depth = (d_near_my - d_near_en) / max(40.0, d_near_my + d_near_en)

            cent_adv = max(0.0, ctx.tunnels.geom.static_closeness_adv.get(p.id, 0.0))
            pos_adjust = (
                par.evac_enemy_depth_bonus * ships_now * max(0.0, enemy_depth)
                - par.evac_core_cluster_penalty * ships_now * max(0.0, -enemy_depth)
                - par.evac_mid_centrality_penalty * cent_adv * (float(p.production) / 100.0)
            )

            # Actual ships of production forfeited before the leading edge lands (in ship units!)
            lost_prod_ships = float(p.production) * prod_rate * max(0.0, edge_eta)
            per_ship = par.evac_harass_value_per_ship if sim.allow_redirect else par.evac_noredir_value_per_ship
            base_prio = (
                par.evac_base_bonus
                + per_ship * ships_now
                + pos_adjust
                - par.evac_lost_prod_weight * lost_prod_ships
            )
            evac_leg = SendLeg(src_id=p.id, desired_ships=ships_now, use_tunnel=False, respect_reservations=False)

            # Candidate A: Enemy harasser vector (Redirects ON) or clean counter-capture (ON / OFF)
            best_en: Optional[Tuple[float, Planet, bool]] = None  # (prio, ep, can_cap)
            for ep in enemy_planets:
                proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
                if proj_owner == ctx.player and proj_ships > 4.0 and len(enemy_planets) > 1:
                    continue
                d_ep = ctx.tunnels.direct_dist_for_ships(p.id, ep.id, ships_now)
                eta_ep = d_ep / speed
                ep_def = (proj_ships if proj_owner == ctx.opp else 0.0) + float(ep.production) * prod_rate * eta_ep
                can_cap = ships_now > ep_def + 1.0

                if not sim.allow_redirect and not can_cap:
                    continue

                # Smooth enemy cluster tie-down estimate (zero hard range cutoff!)
                en_cluster = 0.0
                for oep in enemy_planets:
                    eta_oe = ctx.tunnels.raw_dist(ep.id, oep.id) / speed
                    w = math.exp(-eta_oe / tau_td)
                    en_cluster += (float(oep.ships) + discounted_future_prod(ctx, oep.production, tau_pv, eta_oe) * 0.25) * w
                tiedown_est = min(ships_now * par.pressure_tiedown_coverage, en_cluster)

                ep_pv = par.defend_prod_swing_mult * discounted_future_prod(ctx, ep.production, tau_pv, delay_sec=eta_ep)
                if sim.allow_redirect:
                    if can_cap:
                        prio = (
                            base_prio
                            + par.evac_enemy_harass_bonus
                            + par.evac_cap_pv_scale * ep_pv
                            + par.evac_tiedown_weight * tiedown_est
                        )
                    else:
                        splat_pen = par.evac_splat_penalty_per_sec * max(0.0, par.evac_harass_min_eta_sec - eta_ep)
                        prio = (
                            base_prio
                            + par.evac_enemy_harass_bonus
                            + par.evac_tiedown_weight * tiedown_est
                            - splat_pen
                        )
                else:
                    prio = base_prio + par.evac_cap_pv_scale * ep_pv - par.evac_rally_eta_penalty * eta_ep

                if best_en is None or prio > best_en[0]:
                    best_en = (prio, ep, can_cap)

            if best_en is not None:
                prio, ep, can_cap = best_en
                mode = "counter-cap" if can_cap else "harass"
                actions.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=f"evacuate 100% P{p.id} ({ships_now:.0f}s, edge={edge_eta:.2f}s) -> {mode} P{ep.id}",
                        target_id=ep.id,
                        legs=[evac_leg],
                        tags=("evacuate", "evacuate_harass"),
                        meta={"evac_src": p.id, "edge_eta": edge_eta, "loss_eta": loss_eta, "ships": ships_now},
                    )
                )

            # Candidate B: Capturable neutral replacement planet (priced in discounted future ships)
            best_neu: Optional[Tuple[float, Planet]] = None
            for np_p in neutral_planets:
                if np_p.id in ctx.planned_captures:
                    continue
                ntl = ctx.timelines[np_p.id]
                if ntl.final_owner == ctx.player:
                    continue
                if ships_now <= float(np_p.ships) + 1.5:
                    continue
                if ntl.inc_enemy > ships_now - float(np_p.ships) - 1.0:
                    continue
                eta_np = ctx.tunnels.direct_dist_for_ships(p.id, np_p.id, ships_now) / speed
                np_pv = discounted_future_prod(ctx, np_p.production, tau_pv, delay_sec=eta_np)
                prio = (
                    base_prio
                    + par.evac_neutral_pv_scale * np_pv
                    - par.evac_neutral_cost_weight * float(np_p.ships)
                    - par.evac_rally_eta_penalty * eta_np
                )
                if best_neu is None or prio > best_neu[0]:
                    best_neu = (prio, np_p)

            if best_neu is not None:
                prio, np_p = best_neu
                actions.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=f"evacuate 100% P{p.id} ({ships_now:.0f}s, edge={edge_eta:.2f}s) -> neutral P{np_p.id}",
                        target_id=np_p.id,
                        legs=[evac_leg],
                        tags=("evacuate", "evacuate_neutral"),
                        meta={"evac_src": p.id, "edge_eta": edge_eta, "loss_eta": loss_eta, "ships": ships_now},
                    )
                )

            # Candidate C: Friendly rally / rescue (reinforce saveable ally or consolidate onto front)
            best_fr: Optional[Tuple[float, Planet, bool]] = None
            for fp in my_planets:
                if fp.id == p.id:
                    continue
                ftl = ctx.timelines[fp.id]
                # Don't evacuate from one doomed planet straight into another unsaveably doomed planet
                if fp.id in ctx.defended_need_remaining and ftl.final_owner != ctx.player:
                    eta_chk = ctx.tunnels.direct_dist_for_ships(p.id, fp.id, ships_now) / speed
                    can_save_fp = (
                        eta_chk <= ftl.first_loss_eta - par.defend_planet_eta_margin_sec
                        and ships_now >= ctx.defended_need_remaining[fp.id]
                    )
                    if not can_save_fp:
                        continue
                eta_fp = ctx.tunnels.dist_for_ships(p.id, fp.id, ships_now) / speed
                helps_save = (
                    fp.id in ctx.threatened_ids
                    and ftl.max_deficit > 0.0
                    and eta_fp <= ftl.first_loss_eta - par.defend_planet_eta_margin_sec
                )
                if helps_save:
                    rescue_pv = _planet_defense_value(
                        ctx, fp, delay_sec=ftl.first_loss_eta, saved_garrison=ctx.live_ships.get(fp.id, 0.0)
                    )
                    prio = base_prio + par.evac_friendly_rally_bonus + par.evac_rescue_pv_scale * rescue_pv
                else:
                    prio = base_prio + par.evac_friendly_rally_bonus - par.evac_rally_eta_penalty * eta_fp
                if best_fr is None or prio > best_fr[0]:
                    best_fr = (prio, fp, helps_save)

            if best_fr is not None:
                prio, fp, helps_save = best_fr
                rally_leg = SendLeg(src_id=p.id, desired_ships=ships_now, use_tunnel=True, respect_reservations=False)
                actions.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=f"evacuate 100% P{p.id} ({ships_now:.0f}s, edge={edge_eta:.2f}s) -> {'rescue' if helps_save else 'rally'} P{fp.id}",
                        target_id=fp.id,
                        legs=[rally_leg],
                        tags=("evacuate", "evacuate_rally"),
                        meta={"evac_src": p.id, "edge_eta": edge_eta, "loss_eta": loss_eta, "ships": ships_now},
                    )
                )

        return actions


def _enemy_neutral_capture_point(
    tl: PlanetTimeline,
    opp: int,
) -> Optional[Tuple[float, float]]:
    """Return ``(first_flip_eta, leftover_at_flip)`` for a neutral projected to flip to ``opp``.

    Replays ``tl.arrivals`` (5-slice calibrated bell-flux clouds) against ``tl.start_ships`` so
    ``first_flip_eta`` accounts for BOTH the neutral's garrison size AND the shape/size of the
    incoming enemy fleet blob. Timing our sniping fleet's *leading edge* right after
    ``first_flip_eta`` ensures we never arrive early to help the enemy capture while giving them
    near-zero extra production (trailing enemy slices arriving after ``first_flip_eta`` are
    summed directly into the snipe's required ship count).
    """
    if tl.start_owner != 0 or tl.inc_enemy <= 0.0 or tl.final_owner != opp:
        return None

    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
    owner = 0
    ships = float(tl.start_ships)
    cur_t = 0.0

    for ev in tl.arrivals:
        dt = max(0.0, ev.eta - cur_t)
        if owner != 0 and dt > 0.0:
            ships += float(tl.production) * prod_rate * dt
        cur_t = ev.eta
        if ev.owner == owner:
            ships += ev.ships
        else:
            ships -= ev.ships
            if ships < 0.0:
                owner = ev.owner
                ships = -ships
                if owner == opp:
                    return ev.eta, ships

    return None


class SnipeMind(Mind):
    """Hybrid Mind: soft-reserve short/mid-range neutral sniping & lookahead anti-sniping.

    1. **Soft JIT Ambush Preparation (``prepare``):** identifies neutrals the enemy is about to
       capture and records soft ambush reserves (``ctx.snipe_reserved`` + expected PV) on closer
       friendly planets when a short/mid-range snipe is positive-EV.
    2. **Split-Second Sniping (``suggest_actions``):** proposes greedy N-planet launches and
       minimum-overshoot calibrated fleet-redirect snipes priced in discounted future-ship PV,
       weighted by smooth flight-time exposure, enemy commit timing, local presence, and enemy
       reinforcement risk (zero hard caps or artificial floors).
    3. **Lookahead Last-Second Anti-Sniping (``suggest_actions``):** monitors our fleets approaching
       neutrals using exact leading-edge ETA; automatically pads the peel-off trigger earlier when
       competing urgent deadlines (defense/other traps) fall in the same window so a higher-priority
       action never overrides the escape on the final tick!
    4. **Unbounded Ship-Value Grading (``grade_action``):** penalizes premature full-cost expands
       onto snipeable neutrals and grades draining soft JIT ambush reserves against ambush PV.
    """

    name = "Snipe"

    @staticmethod
    def _snipe_success_factor(
        ctx: HiveContext,
        n: Planet,
        *,
        eta_snipe: float,
        cap_eta: float,
        my_planets: Sequence[Planet],
        enemy_planets: Sequence[Planet],
        include_commit: bool = True,
    ) -> float:
        """Smooth physical snipe-success weight in ``(0, 1.3]`` favoring short/mid-range & local presence."""
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))

        # 1. Short/medium flight time (avoid cross-map snipes where enemy can reinforce or redirect)
        f_flight = math.exp(-max(0.0, eta_snipe) / max(0.25, par.snipe_flight_tau_sec))

        # 2. Enemy commit factor on Redirects ON (best when enemy is just about to land / already landing)
        if include_commit and sim.allow_redirect:
            f_commit = math.exp(-max(0.0, cap_eta) / max(0.25, par.snipe_commit_tau_sec))
        else:
            f_commit = 1.0

        # 3. Local presence (favor side planets on our half and mid planets where we have presence)
        if my_planets and enemy_planets:
            d_my = min(ctx.tunnels.direct_dist(p.id, n.id) for p in my_planets)
            d_en = min(ctx.tunnels.direct_dist(p.id, n.id) for p in enemy_planets)
            presence = (d_en - d_my) / max(40.0, d_en + d_my)
            # Mildly boost our-side / mid presence; strongly attenuate deep enemy-cluster snipes
            f_presence = math.exp(par.snipe_presence_slope * min(0.0, presence)) * (
                1.0 + 0.25 * par.snipe_presence_slope * max(0.0, presence)
            )
        else:
            f_presence = 1.0

        # 4. Enemy local reinforcement risk before our snipe lands
        en_reinf = 0.0
        react = max(0.05, float(par.redir_def_reaction_sec))
        for ep in enemy_planets:
            eta_ep = ctx.tunnels.direct_dist(ep.id, n.id) / speed
            if eta_ep + react <= eta_snipe:
                en_reinf += float(ep.ships)
        f_reinf = math.exp(-en_reinf / max(5.0, par.snipe_reinf_scale_ships))

        return f_flight * f_commit * f_presence * f_reinf

    @classmethod
    def _snipe_priority(
        cls,
        ctx: HiveContext,
        n: Planet,
        *,
        need: float,
        eta_snipe: float,
        cap_eta: float,
        lag: float,
        my_planets: Sequence[Planet],
        enemy_planets: Sequence[Planet],
        is_redirect: bool = False,
        fleet_ships: float = 0.0,
    ) -> Tuple[float, float]:
        """Compute unbounded ship-value snipe priority and smooth success factor."""
        par = ctx.params
        tau_pv = max(0.5, float(par.defend_prod_discount_tau_sec))
        p_succ = cls._snipe_success_factor(
            ctx,
            n,
            eta_snipe=eta_snipe,
            cap_eta=cap_eta,
            my_planets=my_planets,
            enemy_planets=enemy_planets,
            include_commit=True,
        )
        n_pv = par.defend_prod_swing_mult * discounted_future_prod(ctx, n.production, tau_pv, delay_sec=eta_snipe)
        saved_ships = float(n.ships) - need
        base = par.snipe_redir_base_bias if is_redirect else par.snipe_base_bias
        overshoot_cost = (
            par.snipe_fleet_overshoot_weight * max(0.0, fleet_ships - need) if is_redirect else 0.0
        )
        prio = (
            base
            + p_succ * (par.snipe_pv_scale * n_pv + par.snipe_savings_weight * saved_ships)
            - par.snipe_cost_weight * need
            - overshoot_cost
            - par.snipe_lag_penalty * max(0.0, lag)
        )
        return prio, p_succ

    def prepare(self, ctx: HiveContext) -> None:
        ctx.snipe_targets.clear()
        ctx.snipe_reserved.clear()
        ctx.snipe_reserve_value.clear()
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not my_planets:
            return

        soft_frac = max(0.0, min(1.0, float(par.snipe_reserve_soft_frac)))
        hard_frac = 1.0 - soft_frac

        for n in sim.planets.values():
            if n.owner != 0 or n.ships <= 0.0:
                continue
            tl = ctx.timelines[n.id]
            if tl.inc_friendly > 0.0:
                continue
            cap_info = _enemy_neutral_capture_point(tl, ctx.opp)
            if cap_info is None:
                continue
            cap_eta, leftover = cap_info
            ctx.snipe_targets[n.id] = (cap_eta, leftover)

            # Soft JIT ambush reserve when a closer planet's *leading edge* would arrive too early
            # (before the enemy finishes flipping the neutral): hold only if positive-EV at launch!
            if par.snipe_wait_horizon_sec <= 0.05:
                continue
            trail_en = sum(
                ev.ships for ev in tl.arrivals if ev.owner == ctx.opp and cap_eta < ev.eta <= cap_eta + 1.5
            )
            need_min = (
                leftover
                + trail_en
                + float(n.production) * prod_rate * (par.snipe_min_lag_sec + 0.25)
                + par.snipe_safety_margin_ships
            )
            best_wait: Optional[Tuple[float, float, Planet]] = None  # (wait_dt, exp_val, planet)
            for s in my_planets:
                if s.id in ctx.threatened_ids:
                    continue
                avail = ctx.surplus_ships(s.id)
                if avail < need_min:
                    avail = ctx.available_ships(s.id)
                if avail < need_min:
                    continue
                eta_mid, eta_front = planet_launch_front_eta(ctx.tunnels, s.id, n.id, max(2.0, need_min), speed)
                wait_dt = (cap_eta + par.snipe_min_lag_sec) - eta_front
                if 0.0 < wait_dt <= par.snipe_wait_horizon_sec:
                    cap_eta_at_launch = max(0.0, eta_front - par.snipe_min_lag_sec)
                    exp_val, _ps = self._snipe_priority(
                        ctx,
                        n,
                        need=need_min,
                        eta_snipe=eta_mid,
                        cap_eta=cap_eta_at_launch,
                        lag=par.snipe_min_lag_sec,
                        my_planets=my_planets,
                        enemy_planets=enemy_planets,
                    )
                    if exp_val > 0.0 and (best_wait is None or wait_dt < best_wait[0]):
                        best_wait = (wait_dt, exp_val, s)

            if best_wait is not None:
                _wdt, exp_val, src = best_wait
                amt = min(ctx.live_ships.get(src.id, 0.0), need_min)
                if amt > 1e-4:
                    ctx.snipe_reserved[src.id] = min(
                        ctx.live_ships[src.id], ctx.snipe_reserved.get(src.id, 0.0) + amt
                    )
                    ctx.snipe_reserve_value[src.id] = max(ctx.snipe_reserve_value.get(src.id, 0.0), exp_val)
                    if hard_frac > 1e-6:
                        ctx.reservations.reserve(src.id, amt * hard_frac, max_ships=ctx.live_ships[src.id])

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        my_fleets = (
            [
                fl
                for fl in sim.fleets.values()
                if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
            ]
            if sim.allow_redirect
            else []
        )
        actions: List[Action] = []

        # ------------------------------------------------------------------
        # 1. Split-second neutral snipes (short/mid-range PV ship-value pricing)
        # ------------------------------------------------------------------
        for nid, (cap_eta, leftover) in ctx.snipe_targets.items():
            if nid in ctx.planned_captures:
                continue
            n = sim.planets.get(nid)
            if n is None or n.owner != 0:
                continue
            tl = ctx.timelines[nid]
            if tl.inc_friendly + ctx.extra_inc_my.get(nid, 0.0) > 0.0:
                continue

            min_eta = cap_eta + par.snipe_min_lag_sec
            max_eta = cap_eta + par.snipe_max_lag_sec

            # 1a. Timed planet launch(es): leading edge arrives right after enemy flips the neutral!
            trail_est = sum(
                ev.ships for ev in tl.arrivals if ev.owner == ctx.opp and cap_eta < ev.eta <= cap_eta + 1.5
            )
            est_snipe = max(2.0, leftover + trail_est + par.snipe_safety_margin_ships)
            in_window: List[Tuple[float, float, float, Planet, float]] = []  # (front_lag, eta_mid, need, planet, avail)
            for s in my_planets:
                avail = ctx.available_ships(s.id)
                if avail < 1.0:
                    continue
                eta_mid, eta_front = planet_launch_front_eta(ctx.tunnels, s.id, nid, est_snipe, speed)
                if min_eta <= eta_front <= max_eta:
                    front_lag = eta_front - cap_eta
                    mid_lag = max(front_lag, eta_mid - cap_eta)
                    extra_en = sum(
                        ev.ships for ev in tl.arrivals if ev.owner == ctx.opp and cap_eta < ev.eta <= eta_mid + 0.50
                    )
                    need = leftover + extra_en + float(n.production) * prod_rate * mid_lag + par.snipe_safety_margin_ships
                    # Re-check front edge with the refined snipe size so large snipe clouds never arrive early
                    eta_mid2, eta_front2 = planet_launch_front_eta(ctx.tunnels, s.id, nid, max(1.0, need), speed)
                    if eta_front2 >= min_eta:
                        in_window.append((eta_front2 - cap_eta, eta_mid2, need, s, avail))
            in_window.sort(key=lambda item: (item[0], item[2]))

            snipe_legs: Optional[List[SendLeg]] = None
            snipe_need = 0.0
            snipe_lag = 0.0
            snipe_eta = 0.0
            snipe_cap_dist = 0.0

            # Prefer tightest single-planet snipe (favoring surplus ships first when possible)
            for lag, eta_s, need, src, avail in in_window:
                if avail >= need:
                    snipe_legs = [SendLeg(src_id=src.id, desired_ships=need, use_tunnel=False)]
                    snipe_need = need
                    snipe_lag = lag
                    snipe_eta = eta_s
                    snipe_cap_dist = ctx.tunnels.raw_dist(src.id, nid)
                    break

            # Fall back to greedy N-planet coordinated snipe inside the timing window
            if snipe_legs is None and len(in_window) >= 2:
                chosen_ws: List[Tuple[float, float, float, Planet, float]] = []
                cum_avail = 0.0
                for item in in_window:
                    lag_i, eta_i, need_i, s_i, avail_i = item
                    chosen_ws.append(item)
                    cum_avail += avail_i
                    if cum_avail >= need_i:
                        rem = need_i
                        legs_try: List[SendLeg] = []
                        for _l, _e, _n, sp, av in chosen_ws:
                            if rem <= 0.5:
                                break
                            take = min(av, rem)
                            if take >= 1.0:
                                legs_try.append(SendLeg(src_id=sp.id, desired_ships=take, use_tunnel=False))
                                rem -= take
                        if rem <= 0.5 and legs_try:
                            snipe_legs = legs_try
                            snipe_need = need_i
                            snipe_lag = lag_i
                            snipe_eta = eta_i
                            snipe_cap_dist = ctx.tunnels.raw_dist(s_i.id, nid)
                        break

            if snipe_legs is not None:
                prio, _ps = self._snipe_priority(
                    ctx,
                    n,
                    need=snipe_need,
                    eta_snipe=snipe_eta,
                    cap_eta=cap_eta,
                    lag=snipe_lag,
                    my_planets=my_planets,
                    enemy_planets=enemy_planets,
                    is_redirect=False,
                )
                actions.append(
                    Action.make_send(
                        priority=prio,
                        mind=self.name,
                        description=f"snipe P{nid} (+{snipe_lag:.2f}s, cost={snipe_need:.1f}, neu={n.ships:.0f})",
                        target_id=nid,
                        legs=snipe_legs,
                        plans=[
                            Plan(
                                mind=self.name,
                                kind="expand_capture",
                                target_id=nid,
                                data={"cap_dist": snipe_cap_dist},
                            )
                        ],
                        tags=("snipe", "expand"),
                        meta={"neutral_cost": n.ships, "need": snipe_need, "lag": snipe_lag},
                    )
                )

            # 1b. Redirects-ON: minimum-overshoot calibrated fleet-redirect snipe!
            if sim.allow_redirect and my_fleets:
                best_fl_snipe: Optional[Tuple[float, float, float, float, Fleet]] = None  # (prio, lag, need, eta_fl, fl)
                for fl in my_fleets:
                    if fl.target == nid:
                        continue
                    cur_tp = sim.planets.get(fl.target)
                    if cur_tp is None:
                        continue
                    cur_tl = ctx.timelines[cur_tp.id]
                    if cur_tp.owner == ctx.player and cur_tl.inc_enemy > 0.0:
                        continue
                    if (
                        cur_tp.owner == ctx.opp
                        and cur_tl.final_owner == ctx.player
                        and cur_tp.production >= n.production
                    ):
                        continue
                    if cur_tp.owner == 0 and cur_tl.final_owner == ctx.player and cur_tl.inc_enemy == 0.0:
                        continue
                    t_mid_fl, h_front_fl, _h_tail_fl, _obs_fl = fleet_calibrated_eta_and_spread(
                        fl, n, sim, include_turn=True
                    )
                    turn_dt_fl = fleet_redirect_turn_time(fl, n, sim)
                    eta_front_fl = min(
                        fleet_front_distance(fl, n) / speed + turn_dt_fl,
                        max(0.0, t_mid_fl - h_front_fl),
                    )
                    if min_eta <= eta_front_fl <= max_eta:
                        front_lag = eta_front_fl - cap_eta
                        mid_lag = max(front_lag, t_mid_fl - cap_eta)
                        extra_en = sum(
                            ev.ships for ev in tl.arrivals if ev.owner == ctx.opp and cap_eta < ev.eta <= t_mid_fl + 0.50
                        )
                        need = leftover + extra_en + float(n.production) * prod_rate * mid_lag + par.snipe_safety_margin_ships
                        if fl.ships >= need:
                            prio_fl, _ps = self._snipe_priority(
                                ctx,
                                n,
                                need=need,
                                eta_snipe=t_mid_fl,
                                cap_eta=cap_eta,
                                lag=front_lag,
                                my_planets=my_planets,
                                enemy_planets=enemy_planets,
                                is_redirect=True,
                                fleet_ships=float(fl.ships),
                            )
                            if best_fl_snipe is None or prio_fl > best_fl_snipe[0]:
                                best_fl_snipe = (prio_fl, front_lag, need, t_mid_fl, fl)

                if best_fl_snipe is not None:
                    prio_fl, lag, need, _eta_fl, fl = best_fl_snipe
                    actions.append(
                        Action.make_redirect(
                            priority=prio_fl,
                            mind=self.name,
                            description=f"redir-snipe fl#{fl.id} ({fl.ships:.0f}s) -> P{nid} (+{lag:.2f}s)",
                            target_id=nid,
                            fleet_ids=[fl.id],
                            tags=("snipe", "redirect_snipe"),
                            meta={"neutral_cost": n.ships, "need": need, "lag": lag},
                        )
                    )

        # ------------------------------------------------------------------
        # 2. Lookahead last-second anti-snipe redirects (Redirects ON, leading-edge ETA!)
        # ------------------------------------------------------------------
        if sim.allow_redirect and my_fleets:
            tau_pv = max(0.5, float(par.defend_prod_discount_tau_sec))
            tick_dt = max(0.05, float(sim.tick_dt))

            # Precompute imminent competing deadlines (threatened planets + other trapped fleets)
            # so anti-snipe peels off early rather than colliding with a higher-priority crisis!
            planet_deadlines: List[float] = [
                ctx.timelines[p.id].first_loss_eta
                for p in my_planets
                if p.id in ctx.threatened_ids and math.isfinite(ctx.timelines[p.id].first_loss_eta)
            ]
            trapped_fleets: List[Tuple[Fleet, Planet, PlanetTimeline, float, float, bool]] = []
            for fl in my_fleets:
                tp = sim.planets.get(fl.target)
                if tp is None or tp.owner != 0:
                    continue
                tl = ctx.timelines[tp.id]
                t_mid, h_front, _h_tail, _obs = fleet_calibrated_eta_and_spread(fl, tp, sim, include_turn=False)
                phys_front = fleet_front_distance(fl, tp) / speed
                front_eta = min(phys_front, max(0.0, t_mid - h_front))
                is_snipe_trap = tl.inc_enemy > 0.0 and tl.final_owner == ctx.opp
                is_underkill = (
                    not is_snipe_trap
                    and tl.final_owner == 0
                    and tp.ships > 0.0
                    and (tl.inc_friendly + ctx.extra_inc_my.get(tp.id, 0.0) < tp.ships + 0.5)
                )
                if is_snipe_trap or is_underkill:
                    trapped_fleets.append((fl, tp, tl, t_mid, front_eta, is_snipe_trap))

            for fl, tp, tl, centroid_eta, front_eta, is_snipe_trap in trapped_fleets:
                cur_d = fleet_direct_distance(fl, tp)
                # Count competing urgent deadlines inside [0, front_eta + tick_dt]
                n_competing = sum(1 for d_eta in planet_deadlines if d_eta <= front_eta + tick_dt)
                n_competing += sum(
                    1
                    for ofl, _otp, _otl, _oc, o_feta, _ost in trapped_fleets
                    if ofl.id != fl.id and o_feta <= front_eta + tick_dt
                )
                deadline_pad = n_competing * par.anti_snipe_deadline_pad_sec
                imminence = math.exp(-max(0.0, front_eta) / tick_dt)

                if is_snipe_trap:
                    is_classic_trap = centroid_eta <= tl.first_enemy_eta + 0.35
                    trig = (
                        par.anti_snipe_trigger_eta_sec
                        if is_classic_trap
                        else par.anti_snipe_trigger_eta_sec + 0.45
                    ) + deadline_pad
                    if front_eta <= trig:
                        candidates_dst: List[Tuple[int, str, float]] = []
                        seen_dst: Set[int] = set()

                        snipe_srcs = [
                            efl.source
                            for efl in sim.fleets.values()
                            if efl.owner == ctx.opp and efl.target == tp.id and efl.source in sim.planets
                        ]
                        for sid in snipe_srcs:
                            sp = sim.planets[sid]
                            if sp.owner == ctx.opp and sid not in seen_dst:
                                eta_sp = fleet_calibrated_eta(fl, sp, sim, include_turn=True)
                                est_def = sp.ships + float(sp.production) * prod_rate * eta_sp
                                if fl.ships > est_def + 1.0:
                                    sp_pv = discounted_future_prod(ctx, sp.production, tau_pv, delay_sec=eta_sp)
                                    candidates_dst.append((sid, "counter-snipe-src", par.anti_snipe_counter_pv_scale * sp_pv))
                                    seen_dst.add(sid)

                        best_alt, _sc = _best_offensive_target_scored(
                            ctx, fl, exclude_id=tp.id, max_dist=cur_d + 190.0
                        )
                        if best_alt is not None and best_alt not in seen_dst:
                            candidates_dst.append((best_alt, "escape-trap", 0.0))
                            seen_dst.add(best_alt)

                        if not candidates_dst and my_planets:
                            safe_fr = min(my_planets, key=lambda p: fleet_calibrated_eta(fl, p, sim, include_turn=True))
                            candidates_dst.append((safe_fr.id, "retreat-trap", 0.0))

                        neu_pv = discounted_future_prod(ctx, tp.production, tau_pv, delay_sec=front_eta)
                        base_prio = (
                            par.anti_snipe_base_bias
                            + par.anti_snipe_ship_scale * float(fl.ships)
                            + par.anti_snipe_neutral_scale * min(float(fl.ships), float(tp.ships))
                            + par.anti_snipe_pv_scale * neu_pv
                            + par.anti_snipe_imminence_bonus * imminence
                        )
                        for dst_id, mode, bonus in candidates_dst[:2]:
                            actions.append(
                                Action.make_redirect(
                                    priority=base_prio + bonus,
                                    mind=self.name,
                                    description=f"anti-snipe {mode} P{tp.id} (f_eta={front_eta:.2f}s) -> P{dst_id}",
                                    target_id=dst_id,
                                    fleet_ids=[fl.id],
                                    tags=("anti_snipe", "redirect_trick"),
                                    meta={"abandoned_neutral": tp.id, "front_eta": front_eta, "competing": n_competing},
                                )
                            )
                else:
                    # Case B: Underkill neutral abort (our fleet would splat without flipping the neutral)
                    trig = par.anti_snipe_trigger_eta_sec + deadline_pad
                    if front_eta <= trig:
                        best_alt, _sc = _best_offensive_target_scored(
                            ctx, fl, exclude_id=tp.id, max_dist=cur_d + 170.0
                        )
                        if best_alt is None and my_planets:
                            best_alt = min(my_planets, key=lambda p: fleet_calibrated_eta(fl, p, sim, include_turn=True)).id
                        if best_alt is not None:
                            prio = (
                                par.anti_snipe_base_bias
                                + par.anti_snipe_ship_scale * float(fl.ships)
                                + par.anti_snipe_imminence_bonus * imminence
                            )
                            actions.append(
                                Action.make_redirect(
                                    priority=prio,
                                    mind=self.name,
                                    description=f"abort-underkill P{tp.id} (f_eta={front_eta:.2f}s) -> P{best_alt}",
                                    target_id=best_alt,
                                    fleet_ids=[fl.id],
                                    tags=("anti_snipe", "redirect_trick"),
                                    meta={"abandoned_neutral": tp.id, "front_eta": front_eta, "competing": n_competing},
                                )
                            )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass":
            return None
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        delta = 0.0
        reasons: List[str] = []

        # 1. Unbounded ship-value penalty on premature full-cost expansion onto a snipeable neutral
        if (
            action.target_id is not None
            and action.has_tag("expand")
            and not action.has_tag("snipe")
            and action.target_id in ctx.snipe_targets
        ):
            tp = sim.planets.get(action.target_id)
            if tp is not None and tp.owner == 0 and tp.ships > 0.0:
                cap_eta, leftover = ctx.snipe_targets[tp.id]
                my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
                enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
                if my_planets:
                    best_eta = min(ctx.tunnels.direct_dist(p.id, tp.id) for p in my_planets) / speed
                    est_need = (
                        leftover
                        + float(tp.production) * prod_rate * (par.snipe_min_lag_sec + 0.25)
                        + par.snipe_safety_margin_ships
                    )
                    saved = max(0.0, float(tp.ships) - est_need)
                    p_geom = self._snipe_success_factor(
                        ctx,
                        tp,
                        eta_snipe=best_eta,
                        cap_eta=cap_eta,
                        my_planets=my_planets,
                        enemy_planets=enemy_planets,
                        include_commit=False,
                    )
                    pen = par.snipe_block_expand_scale * saved * p_geom
                    if pen > 1e-4:
                        delta -= pen
                        reasons.append(f"let enemy pay P{tp.id} ({tp.ships:.0f}s) then snipe")

        # 2. Soft JIT ambush reserve grading: penalize draining waiting snipe ships by ambush PV
        if (
            action.action_type == "send"
            and ctx.snipe_reserved
            and not action.has_tag("snipe")
            and not action.has_tag("defend")
            and not action.has_tag("evacuate")
            and not action.has_tag("rush_punish")
        ):
            drain_pen = 0.0
            for leg in action.send_legs:
                s_res = ctx.snipe_reserved.get(leg.src_id, 0.0)
                if s_res <= 1e-4:
                    continue
                live_now = ctx.live_ships.get(leg.src_id, 0.0)
                free_s = max(0.0, live_now - s_res)
                excess = max(0.0, leg.desired_ships - free_s)
                if excess > 1e-4:
                    ambush_val = ctx.snipe_reserve_value.get(leg.src_id, 0.0)
                    drain_frac = min(1.0, excess / max(1.0, s_res))
                    drain_pen += par.snipe_grade_drain_scale * ambush_val * drain_frac
            if drain_pen > 1e-4:
                delta -= drain_pen
                reasons.append("drains soft snipe ambush")

        if abs(delta) > 1e-4:
            return Opinion(delta=delta, mind=self.name, reason=", ".join(reasons))
        return None


@dataclass(frozen=True)
class VacuumCapturePlan:
    """Result of the contracting time-circle earliest-capture-time solver for a neutral planet."""

    target_id: int
    t_cap: float                           # Earliest capture arrival time (seconds from now)
    rem_cost: float                        # Remaining neutral ships still needing friendly delivery
    sunk_in_flight: float                  # Friendly ships already in flight directly or via tunnels
    immediate_legs: Tuple[SendLeg, ...]    # Outer-edge planets launching right now along their tunnel hop
    inner_reserves: Dict[int, float]       # Inner-circle planets holding ships/prod until circle reaches them
    busy_until: Dict[int, float]           # Exact per-planet freeze deadline: max(busy_p, t_cap - tau_p)
    max_wait_sec: float                    # Longest inner-circle wait (0.0 when captured in one wave now)


def solve_vacuum_capture(
    ctx: HiveContext,
    target: Planet,
    ships_map: Dict[int, float],
    *,
    busy_until_map: Optional[Dict[int, float]] = None,
    sync_window_sec: float = 0.30,
) -> Optional[VacuumCapturePlan]:
    """Contracting time-circle solver (adapted from ``bot_vacuum_v0.4`` with exact ``T_cap - tau_p``).

    Finds the earliest capture time ``T_cap`` such that all owned planets inside the time-circle
    (``tau_p = tunnel_eta(p -> target) <= T_cap``), together with their stored ships, future
    production over ``[busy_p, T_cap - tau_p]``, direct incoming friendly fleets to ``target``,
    and incoming friendly fleets already heading along tunnel paths to intermediate planets ``p``,
    deliver ``target.ships + 1`` ships at ``T_cap``.

    - Planets on the **outer edge** of the contracting circle (``T_cap - tau_p <= sync_window_sec``)
      launch their exact minimum ``edge_need`` ships right now along ``alias(p -> target)``.
    - Planets strictly **inside** the circle (``T_cap - tau_p > sync_window_sec``) do NOT launch
      early (preventing premature neutral pre-splat!); they hold soft staging reserves until the
      contracting circle reaches them at ``t = T_cap - tau_p``, after which they immediately unfreeze.
    """
    sim = ctx.sim
    speed = max(1e-6, float(sim.fleet_speed))
    prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

    raw_need = float(target.ships) + 1.0 - ctx.extra_inc_my.get(target.id, 0.0)
    if raw_need <= 1e-4:
        return None

    my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
    if not my_planets:
        return None

    busy_in = busy_until_map or {}
    tau_of: Dict[int, float] = {}
    busy_of: Dict[int, float] = {}
    avail_of: Dict[int, float] = {}
    for p in my_planets:
        av = max(0.0, float(ships_map.get(p.id, 0.0)))
        avail_of[p.id] = av
        busy_of[p.id] = max(0.0, float(busy_in.get(p.id, 0.0)))
        want_est = max(1.0, min(av if av >= 1.0 else raw_need, raw_need))
        tau_of[p.id] = ctx.tunnels.dist_for_ships(p.id, target.id, want_est) / speed

    # Gather direct incoming friendly fleets to target and tunnel-staged fleets arriving at owned planets
    direct_fleets: List[Tuple[float, float]] = []  # (eta_to_target, ships)
    tunnel_fleets: Dict[int, List[Tuple[float, float]]] = {p.id: [] for p in my_planets}
    for fl in sim.fleets.values():
        if fl.owner != ctx.player or fl.ships <= 0.0:
            continue
        if fl.target == target.id:
            eta_d = fleet_calibrated_eta(fl, target, sim, include_turn=False)
            direct_fleets.append((eta_d, float(fl.ships)))
        elif fl.target in tau_of:
            dst_p = sim.planets[fl.target]
            eta_p = fleet_calibrated_eta(fl, dst_p, sim, include_turn=False)
            tunnel_fleets[fl.target].append((eta_p, float(fl.ships)))

    # Build sorted arrival-time breakpoints at `target` for exact piecewise-linear T_cap solve
    # Entries: (t_arrival_at_target, instant_ships, added_prod_rate)
    events: List[Tuple[float, float, float]] = []
    for eta_d, sh in direct_fleets:
        events.append((eta_d, sh, 0.0))
    for p in my_planets:
        t_act = busy_of[p.id] + tau_of[p.id]
        events.append((t_act, avail_of[p.id], float(p.production) * prod_rate))
        for eta_p, sh in tunnel_fleets[p.id]:
            t_arr = max(busy_of[p.id], eta_p) + tau_of[p.id]
            events.append((t_arr, sh, 0.0))

    events.sort(key=lambda item: item[0])

    # Sweep expanding time-circle until cumulative delivered ships >= raw_need
    amount_left = raw_need
    cur_t = 0.0
    prod_sum = 0.0
    t_cap: Optional[float] = None
    n_ev = len(events)
    idx = 0
    while idx < n_ev:
        t_ev = events[idx][0]
        dt = max(0.0, t_ev - cur_t)
        if prod_sum > 1e-9 and amount_left <= prod_sum * dt + 1e-6:
            t_cap = cur_t + amount_left / prod_sum
            amount_left = 0.0
            break
        amount_left -= prod_sum * dt
        cur_t = t_ev

        # Group simultaneous breakpoints at t_ev cleanly
        inst_sh = 0.0
        add_pr = 0.0
        while idx < n_ev and events[idx][0] <= t_ev + 1e-6:
            inst_sh += events[idx][1]
            add_pr += events[idx][2]
            idx += 1

        if inst_sh >= amount_left - 1e-6:
            t_cap = cur_t
            amount_left = 0.0
            break
        amount_left -= inst_sh
        prod_sum += add_pr

    if t_cap is None:
        if prod_sum <= 1e-9:
            return None
        t_cap = cur_t + amount_left / prod_sum

    # Partition circle participants into outer-edge immediate launchers vs inner-circle soft stagers
    sync_w = max(0.05, float(sync_window_sec))
    direct_in = sum(sh for eta_d, sh in direct_fleets if eta_d <= t_cap + 1e-4)
    tunnel_in = 0.0
    inner_reserves: Dict[int, float] = {}
    busy_updates: Dict[int, float] = {}
    edge_planets: List[Tuple[float, Planet]] = []
    inner_total = direct_in
    max_wait = 0.0

    for p in my_planets:
        tau_p = tau_of[p.id]
        busy_p = busy_of[p.id]
        if busy_p + tau_p > t_cap + 1e-4:
            continue
        t_launch = max(0.0, t_cap - tau_p)
        # Exact freeze deadline: planet unfreezes at t_cap - tau_p (NOT t_cap!)
        if t_launch > 1e-4:
            busy_updates[p.id] = max(busy_p, t_launch)

        fl_on_p = sum(sh for eta_p, sh in tunnel_fleets[p.id] if max(busy_p, eta_p) <= t_launch + 1e-4)
        tunnel_in += fl_on_p
        prod_on_p = float(p.production) * prod_rate * max(0.0, t_launch - busy_p)

        if busy_p <= 1e-4 and t_launch <= sync_w:
            # Contracting circle is touching p right now!
            edge_planets.append((tau_p, p))
            # Any incoming tunnel fleets arriving within the sync window and tiny prod still count
            inner_total += fl_on_p + prod_on_p
        else:
            # Strictly inside the circle: hold ships & produce until t_launch (do NOT pre-splat neutral!)
            if avail_of[p.id] > 1e-4:
                inner_reserves[p.id] = avail_of[p.id]
            inner_total += avail_of[p.id] + fl_on_p + prod_on_p
            if t_launch > max_wait:
                max_wait = t_launch

    # Allocate exact minimum ships needed across outer-edge launching planets (closest-first tiebreak)
    edge_need = max(0.0, raw_need - inner_total)
    immediate_legs: List[SendLeg] = []
    edge_planets.sort(key=lambda item: item[0])
    rem_edge = edge_need
    for _tau_p, p in edge_planets:
        if rem_edge < 1.0 - 1e-6:
            break
        av = avail_of[p.id]
        if av < 1.0:
            continue
        take = min(av, rem_edge)
        if take >= 1.0:
            immediate_legs.append(SendLeg(src_id=p.id, desired_ships=take, use_tunnel=True))
            rem_edge -= take

    # If exact integer/1-ship rounding left a tiny edge shortfall while a single edge planet can cover it
    if not immediate_legs and edge_planets and edge_need > 0.0:
        for _tau_p, p in edge_planets:
            if avail_of[p.id] >= 1.0:
                immediate_legs.append(
                    SendLeg(src_id=p.id, desired_ships=min(avail_of[p.id], max(1.0, edge_need)), use_tunnel=True)
                )
                break

    rem_cost = max(0.0, raw_need - direct_in)
    return VacuumCapturePlan(
        target_id=target.id,
        t_cap=t_cap,
        rem_cost=rem_cost,
        sunk_in_flight=direct_in + tunnel_in,
        immediate_legs=tuple(immediate_legs),
        inner_reserves=inner_reserves,
        busy_until=busy_updates,
        max_wait_sec=max_wait,
    )


class ExpandMind(Mind):
    """Contracting Time-Circle neutral expansion with soft all-out-rush safety & minimax response.

    - Uses ``solve_vacuum_capture`` (adapted from ``bot_vacuum_v0.4`` with exact ``T_cap - tau_p``
      unfreeze deadlines, incoming tunnel-fleet accounting, and synchronized edge launching so
      close planets never pre-splat neutrals early).
    - Prices every candidate neutral in exact time-discounted future-ship PV (``e^{-T_cap/tau}``),
      replacing ad-hoc ROI heuristics, artificial priority floors, and hard boolean safety cutoffs.
    - Pulls surplus ships first (respecting soft defense/snipe reserves) and optionally also
      evaluates a soft-reserve borrow candidate when faster, letting ``DefendMind`` /
      ``FloatDefenseMind`` weigh payback credit vs. drain risk.
    - Soft tunable ``FullAttack`` front-territory safety + tunable enemy-neutral-response minimax
      check + single-type fleet-redirect neutral capture proposals (with retreat-time cost).
    """

    name = "Expand"

    def __init__(self) -> None:
        self._en_minimax_pool: List[Tuple[int, float, bool]] = []  # (nid, en_net_pv, base_en_safe)
        self._committed_inner_reserves: Dict[int, float] = {}
        self._tunnel_cache: Dict[int, MapTunnels] = {}
        self._my_tunnel_cache: Dict[Tuple[int, int], MapTunnels] = {}
        self._safety_cache: Dict[Tuple[int, Tuple[Tuple[int, int], ...], int], Tuple[float, float, float, float]] = {}

    @staticmethod
    def _other_soft_reserved(ctx: HiveContext, pid: int) -> float:
        """Soft+hard reserves from all non-Expand Minds (so Expand never self-blocks its own pre-staging)."""
        return max(
            ctx.reservations.get(pid),
            ctx.defend_desired_reserved.get(pid, 0.0),
            ctx.redir_def_reserved.get(pid, 0.0),
            ctx.snipe_reserved.get(pid, 0.0),
        )

    def _expand_surplus_map(self, ctx: HiveContext) -> Dict[int, float]:
        """Per-planet surplus ships available for expansion (respecting other Minds + executed captures)."""
        out: Dict[int, float] = {}
        for pid, live in ctx.live_ships.items():
            other_res = self._other_soft_reserved(ctx, pid)
            committed_res = self._committed_inner_reserves.get(pid, 0.0)
            out[pid] = max(0.0, live - max(other_res, committed_res))
        return out

    def _candidate_neutrals(self, ctx: HiveContext) -> List[Tuple[float, float, Planet]]:
        """Return all uncaptured neutrals within ``expand_max_en_dist_ratio * d_en + margin``."""
        sim = ctx.sim
        par = ctx.params
        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not my_planets:
            return []

        out: List[Tuple[float, float, Planet]] = []
        for n in sim.planets.values():
            if n.owner != 0 or n.id in ctx.planned_captures:
                continue
            tl = ctx.timelines[n.id]
            already_inc = tl.inc_friendly + ctx.extra_inc_my.get(n.id, 0.0)
            if tl.final_owner == ctx.player or already_inc >= float(n.ships) + 0.5:
                continue
            d_my = min(ctx.tunnels.dist(p.id, n.id) for p in my_planets)
            d_en = min((ctx.tunnels.dist(p.id, n.id) for p in en_planets), default=1e6)
            if d_my <= d_en * par.expand_max_en_dist_ratio + par.expand_dist_margin:
                out.append((d_my, d_en, n))
        return out

    def prepare(self, ctx: HiveContext) -> None:
        ctx.expand_staging_reserved.clear()
        ctx.expand_staging_value.clear()
        ctx.expand_busy_until.clear()
        self._en_minimax_pool.clear()
        self._committed_inner_reserves.clear()
        self._tunnel_cache.clear()
        self._my_tunnel_cache.clear()
        self._safety_cache.clear()

        sim = ctx.sim
        par = ctx.params
        if ctx.surrender_active:
            return

        speed = max(1e-6, float(sim.fleet_speed))
        tau_pv = max(0.5, float(par.expand_prod_discount_tau_sec))
        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not my_planets:
            return

        # 1. Precompute enemy baseline FullAttack capture status for top enemy-accessible neutrals
        #    (union of top-K by raw net PV and top-K by efficiency so high-prod side counter-picks
        #     like 22-ship/99-prod planets are checked alongside cheap stealable neutrals!)
        top_k = int(round(max(0.0, par.expand_minimax_top_k)))
        if par.expand_enemy_response_weight > 1e-6 and top_k > 0 and en_planets:
            en_cands: List[Tuple[float, float, Planet]] = []
            for n in sim.planets.values():
                if n.owner != 0:
                    continue
                tl = ctx.timelines[n.id]
                if tl.final_owner != 0:
                    continue
                d_en = min(ctx.tunnels.dist(ep.id, n.id) for ep in en_planets)
                d_my = min(ctx.tunnels.dist(mp.id, n.id) for mp in my_planets)
                if d_en <= d_my * 1.50 + 40.0:
                    en_pv = discounted_future_prod(ctx, n.production, tau_pv, delay_sec=d_en / speed)
                    en_net = en_pv - float(n.ships)
                    if en_net > 0.0:
                        eff = en_net / max(1.0, float(n.ships) + 2.0)
                        en_cands.append((en_net, eff, n))
            by_val = sorted(en_cands, key=lambda item: -item[0])[:top_k]
            by_eff = sorted(en_cands, key=lambda item: -item[1])[:top_k]
            selected_en: List[Tuple[float, Planet]] = []
            seen_en_ids: Set[int] = set()
            for en_net, _eff, n in (*by_val, *by_eff):
                if n.id not in seen_en_ids:
                    seen_en_ids.add(n.id)
                    selected_en.append((en_net, n))
            for en_net, n in selected_en:
                en_fa = simulate_full_attack(
                    sim,
                    ctx.tunnels,
                    ctx.opp,
                    n.id,
                    reservations=None,
                    planned_captures=None,
                    allow_enemy_redirect=sim.allow_redirect,
                    planet_ships_override=ctx.live_ships,
                    pending_sends=ctx.pending_sends,
                    pending_sends_owner=ctx.player,
                    my_tunnels=ctx.en_tunnels,
                    en_tunnels=ctx.my_tunnels,
                )
                base_safe = bool(en_fa.owns_at_end and en_fa.enemy_prod_from_target <= 0.5)
                self._en_minimax_pool.append((n.id, en_net, base_safe))

        # 2. Pre-populate soft staging reserves for the best upcoming neutral that needs inner-circle
        #    production waiting so FeedFrontMind doesn't drain planets currently saving up for it!
        surplus_map = self._expand_surplus_map(ctx)
        best_stage: Optional[Tuple[float, VacuumCapturePlan]] = None
        for d_my, d_en, n in self._candidate_neutrals(ctx):
            plan = solve_vacuum_capture(
                ctx, n, surplus_map, busy_until_map=None, sync_window_sec=par.expand_sync_window_sec
            )
            if plan is None or not plan.inner_reserves or plan.max_wait_sec > par.expand_staging_horizon_sec:
                continue
            pv = par.expand_pv_scale * discounted_future_prod(ctx, n.production, tau_pv, delay_sec=plan.t_cap)
            eff_cost = self._effective_expand_cost(ctx, n, plan.rem_cost, plan.t_cap, d_en)
            net_val = pv - eff_cost
            if net_val > 0.0 and (best_stage is None or net_val > best_stage[0]):
                best_stage = (net_val, plan)
        if best_stage is not None:
            net_val, plan = best_stage
            for pid, amt in plan.inner_reserves.items():
                if amt > 1e-4 and pid in ctx.live_ships:
                    ctx.expand_staging_reserved[pid] = min(ctx.live_ships[pid], amt)
                    ctx.expand_staging_value[pid] = net_val

    @staticmethod
    def _unrecovered_expand_cost(
        ctx: HiveContext,
        target: Planet,
        rem_cost: float,
        t_cap: float,
        d_en: float,
    ) -> float:
        """Return the unrecovered neutral ship exposure still unpaid when nearest enemy can arrive."""
        sim = ctx.sim
        speed = max(1e-6, float(sim.fleet_speed))
        t_en_threat = d_en / speed
        if sim.allow_redirect:
            for fl in sim.fleets.values():
                if fl.owner == ctx.opp and fl.ships >= 5.0:
                    fl_eta = fleet_calibrated_eta(fl, target, sim, include_turn=True)
                    if fl_eta < t_en_threat:
                        t_en_threat = fl_eta
        pre_contact_prod = (float(target.production) / float(PRODUCTION_DIVISOR)) * max(
            0.0, t_en_threat - t_cap
        )
        return max(0.0, rem_cost - pre_contact_prod)

    @classmethod
    def _effective_expand_cost(
        cls,
        ctx: HiveContext,
        target: Planet,
        rem_cost: float,
        t_cap: float,
        d_en: float,
    ) -> float:
        """Compute ship-value capture cost crediting pre-contact production recovery.

        The raw neutral ship cost (``1.0 * rem_cost``) is always paid in full. Any extra
        tempo/vulnerability premium above 1.0 (``expand_cost_weight - 1.0``) applies only to
        the *unrecovered* ship exposure still outstanding when the nearest enemy planet or
        floating fleet can physically reach ``target``.
        """
        par = ctx.params
        if par.expand_cost_weight <= 1.0:
            return par.expand_cost_weight * rem_cost
        exposed_cost = cls._unrecovered_expand_cost(ctx, target, rem_cost, t_cap, d_en)
        return rem_cost + (par.expand_cost_weight - 1.0) * exposed_cost

    def _eval_safety_and_minimax(
        self,
        ctx: HiveContext,
        target: Planet,
        plan: VacuumCapturePlan,
        our_net_pv: float,
        raw_net_pv: float,
    ) -> Tuple[float, float, float, float]:
        """Return ``(fa_net, front_risk_pv, target_risk_pv, enemy_resp_pv)`` in ship units."""
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        tau_pv = max(0.5, float(par.expand_prod_discount_tau_sec))

        fa_t = ctx.get_full_attack(target.id)
        target_risk_pv = 0.0
        if not fa_t.owns_at_end:
            target_risk_pv += (
                discounted_future_prod(ctx, target.production, tau_pv, delay_sec=plan.t_cap)
                + par.expand_target_flip_cost_mult * float(target.ships)
            )
        target_risk_pv += 2.0 * max(0.0, fa_t.enemy_prod_from_target)

        # Lossless fast-path pruning: if priority is ALREADY deeply negative even before front/minimax risk,
        # skip the expensive hypothetical tunnel + multi-front FullAttack sweep!
        upper_est = (
            par.expand_base_bias
            + our_net_pv
            + par.expand_continuity_weight * plan.sunk_in_flight
            + par.expand_fa_net_weight * float(fa_t.net_ships)
            - par.expand_target_loss_weight * target_risk_pv
        )
        if upper_est < -15.0:
            return float(fa_t.net_ships), 0.0, target_risk_pv, 0.0

        # Cache per-tick safety evaluations across deliberation rounds when spend & plans are unchanged
        spend_sig = tuple(
            sorted(
                [(lg.src_id, int(round(lg.desired_ships))) for lg in plan.immediate_legs]
                + [(pid, int(round(amt))) for pid, amt in plan.inner_reserves.items()]
            )
        )
        cache_key = (target.id, spend_sig, len(ctx.planned_captures) + len(ctx.pending_sends))
        cached = self._safety_cache.get(cache_key)
        if cached is not None:
            return cached

        # Build hypothetical post-spend reservation & tunnel state for all-out-rush front check
        test_res = ctx.reservations.copy()
        hyp_ships = dict(ctx.live_ships)
        for lg in plan.immediate_legs:
            test_res.reserve(lg.src_id, lg.desired_ships, max_ships=ctx.live_ships.get(lg.src_id, 0.0))
            hyp_ships[lg.src_id] = max(0.0, hyp_ships.get(lg.src_id, 0.0) - lg.desired_ships)
        for pid, amt in plan.inner_reserves.items():
            test_res.reserve(pid, amt, max_ships=ctx.live_ships.get(pid, 0.0))
            hyp_ships[pid] = max(0.0, hyp_ships.get(pid, 0.0) - amt)

        test_tunnels = self._tunnel_cache.get(target.id)
        if test_tunnels is None:
            test_tunnels = ctx.tunnels.copy()
            test_tunnels.set_tunnelable(target.id)
            self._tunnel_cache[target.id] = test_tunnels
        my_t_key = (target.id, len(ctx.planned_captures))
        test_my_tunnels = self._my_tunnel_cache.get(my_t_key)
        if test_my_tunnels is None and ctx.my_tunnels is not None:
            test_my_tunnels = ctx.my_tunnels.copy()
            test_my_tunnels.set_tunnelable(target.id)
            self._my_tunnel_cache[my_t_key] = test_my_tunnels
        test_plans = dict(ctx.planned_captures)
        test_plans[target.id] = plan.t_cap * speed

        front_risk_pv = 0.0
        fronts_after = test_tunnels.front_planets(sim, ctx.player, set(test_plans.keys()))
        for fp in fronts_after:
            if fp.id == target.id:
                continue
            fp_fa = simulate_full_attack(
                sim,
                test_tunnels,
                ctx.player,
                fp.id,
                reservations=test_res,
                planned_captures=test_plans,
                allow_enemy_redirect=sim.allow_redirect,
                planet_ships_override=ctx.live_ships,
                pending_sends=ctx.pending_sends,
                my_tunnels=test_my_tunnels,
                en_tunnels=ctx.en_tunnels,
            )
            if not fp_fa.owns_at_end:
                front_risk_pv += par.defend_prod_swing_mult * discounted_future_prod(
                    ctx, fp.production, tau_pv, delay_sec=0.0
                )
            front_risk_pv += 2.0 * max(0.0, fp_fa.enemy_prod_from_target)

        # Tunable Minimax Enemy-Neutral-Response check: does spending for `target` unlock
        # a higher-PV neutral capture for the enemy that they couldn't already safely take?
        enemy_resp_pv = 0.0
        if par.expand_enemy_response_weight > 1e-6 and self._en_minimax_pool:
            for n2_id, en_net_pv, base_en_safe in self._en_minimax_pool:
                if n2_id == target.id or base_en_safe:
                    continue
                if en_net_pv < max(1.0, raw_net_pv * 0.85):
                    continue
                en_fa_after = simulate_full_attack(
                    sim,
                    test_tunnels,
                    ctx.opp,
                    n2_id,
                    reservations=None,
                    planned_captures=None,
                    allow_enemy_redirect=sim.allow_redirect,
                    planet_ships_override=hyp_ships,
                    pending_sends=ctx.pending_sends,
                    enemy_planned_captures=test_plans,
                    pending_sends_owner=ctx.player,
                    my_tunnels=ctx.en_tunnels,
                    en_tunnels=test_my_tunnels,
                )
                if en_fa_after.owns_at_end and en_fa_after.enemy_prod_from_target <= 0.5:
                    if en_net_pv > enemy_resp_pv:
                        enemy_resp_pv = en_net_pv

        result = (float(fa_t.net_ships), front_risk_pv, target_risk_pv, enemy_resp_pv)
        self._safety_cache[cache_key] = result
        return result

    def _score_plan(
        self,
        ctx: HiveContext,
        target: Planet,
        plan: VacuumCapturePlan,
        d_my: float,
        d_en: float,
    ) -> Tuple[float, float, float]:
        """Return ``(priority, fa_net, net_pv)`` in unbounded ship units."""
        par = ctx.params
        tau_pv = max(0.5, float(par.expand_prod_discount_tau_sec))
        target_pv = par.expand_pv_scale * discounted_future_prod(ctx, target.production, tau_pv, delay_sec=plan.t_cap)
        exposed_cost = self._unrecovered_expand_cost(ctx, target, plan.rem_cost, plan.t_cap, d_en)
        eff_cost = (
            par.expand_cost_weight * plan.rem_cost
            if par.expand_cost_weight <= 1.0
            else plan.rem_cost + (par.expand_cost_weight - 1.0) * exposed_cost
        )
        # Winning-clock expansion discipline: when already ahead on production, spending
        # unrecovered ships that drop us below a safe ship cushion vs the enemy creates
        # avoidable loss risk (waiting generates free ships from our production lead instead).
        prod_lead = max(
            0.0,
            (ctx.my_total_prod - ctx.en_total_prod) / max(1.0, ctx.my_total_prod + ctx.en_total_prod),
        )
        if prod_lead > 1e-4 and exposed_cost > 1e-4 and ctx.en_total_ships > 1e-4:
            cushion_mult = (1.35 + 0.45 * ctx.enemy_float_ratio) if ctx.sim.allow_redirect else 1.25
            post_my_ships = ctx.my_total_ships - plan.rem_cost
            vuln_ships = min(exposed_cost, max(0.0, cushion_mult * ctx.en_total_ships - post_my_ships))
            if vuln_ships > 1e-4:
                lead_factor = min(1.0, prod_lead / 0.20)
                ship_lead_boost = 1.0 + 0.60 * max(
                    0.0,
                    min(1.0, (ctx.my_total_ships - ctx.en_total_ships) / max(10.0, ctx.en_total_ships)),
                )
                eff_cost += 0.85 * lead_factor * ship_lead_boost * vuln_ships
        our_net_pv = target_pv - eff_cost
        raw_net_pv = target_pv - plan.rem_cost

        fa_net, front_risk_pv, target_risk_pv, en_resp_pv = self._eval_safety_and_minimax(
            ctx, target, plan, our_net_pv, raw_net_pv
        )

        # Smooth enemy-side penalty (0 on our side so CenterControl/ClusterControl rank our-side neutrals cleanly!)
        enemy_side = max(0.0, (d_my - d_en) / max(40.0, d_my + d_en))
        prio = (
            par.expand_base_bias
            + our_net_pv
            + par.expand_continuity_weight * plan.sunk_in_flight
            - par.expand_closer_weight * enemy_side * target_pv
            + par.expand_fa_net_weight * fa_net
            - par.expand_front_loss_weight * front_risk_pv
            - par.expand_target_loss_weight * target_risk_pv
            - par.expand_enemy_response_weight * en_resp_pv
        )
        return prio, fa_net, our_net_pv

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        tau_pv = max(0.5, float(par.expand_prod_discount_tau_sec))

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not my_planets:
            return []

        # Track actually-committed inner reserves from earlier execution rounds on this tick
        if ctx.planned_captures and ctx.expand_staging_reserved:
            for pid, amt in ctx.expand_staging_reserved.items():
                if pid in ctx.expand_busy_until:
                    self._committed_inner_reserves[pid] = amt

        surplus_map = self._expand_surplus_map(ctx)
        live_map = {pid: max(0.0, ctx.available_ships(pid)) for pid in ctx.live_ships}
        has_soft_diff = any(live_map.get(pid, 0.0) > surplus_map.get(pid, 0.0) + 0.5 for pid in live_map)

        # Idle friendly fleets eligible for single-type fleet-redirect neutral captures (Redirects ON)
        idle_fleets: List[Fleet] = []
        if sim.allow_redirect:
            for fl in sim.fleets.values():
                if fl.owner != ctx.player or fl.ships < 1.0 or fl.id in ctx.redirected_fleets:
                    continue
                cur_tp = sim.planets.get(fl.target)
                cur_tl = ctx.timelines.get(fl.target)
                if cur_tp is not None and cur_tl is not None:
                    # Don't divert fleets already defending our planet or winning a neutral/enemy capture
                    if cur_tp.owner == ctx.player and cur_tl.inc_enemy > 0.0:
                        continue
                    if cur_tl.final_owner == ctx.player and cur_tp.owner != ctx.player:
                        continue
                idle_fleets.append(fl)

        actions: List[Action] = []
        candidates = self._candidate_neutrals(ctx)

        for d_my, d_en, target in candidates:
            # Pass A: Clean surplus-first contracting time-circle plan (zero soft-reserve drain!)
            plan_a = solve_vacuum_capture(
                ctx,
                target,
                surplus_map,
                busy_until_map=ctx.expand_busy_until,
                sync_window_sec=par.expand_sync_window_sec,
            )
            best_planet_tcap = plan_a.t_cap if plan_a is not None else 999.0
            emitted_leg_sigs: Set[Tuple[Tuple[int, int], ...]] = set()

            if plan_a is not None and plan_a.immediate_legs:
                prio_a, fa_net_a, net_pv_a = self._score_plan(ctx, target, plan_a, d_my, d_en)
                sig_a = tuple((lg.src_id, int(round(lg.desired_ships))) for lg in plan_a.immediate_legs)
                emitted_leg_sigs.add(sig_a)
                actions.append(
                    Action.make_send(
                        priority=prio_a,
                        mind=self.name,
                        description=f"expand P{target.id} (T={plan_a.t_cap:.1f}s, cost={plan_a.rem_cost:.1f}, fa={fa_net_a:+.0f})",
                        target_id=target.id,
                        legs=list(plan_a.immediate_legs),
                        plans=[
                            Plan(
                                mind=self.name,
                                kind="expand_capture",
                                target_id=target.id,
                                data={
                                    "cap_dist": plan_a.t_cap * speed,
                                    "inner_reserves": dict(plan_a.inner_reserves),
                                    "busy_until": dict(plan_a.busy_until),
                                    "stage_val": max(0.0, net_pv_a),
                                },
                            )
                        ],
                        tags=("expand",),
                        meta={
                            "neutral_cost": plan_a.rem_cost,
                            "cap_dist": plan_a.t_cap * speed,
                            "t_cap": plan_a.t_cap,
                            "fa_net": fa_net_a,
                        },
                    )
                )

            # Pass B: Soft-reserve borrow plan when tapping soft reserves captures noticeably faster
            # (DefendMind / FloatDefenseMind grade this cleanly with pre-arrival payback credit!)
            if has_soft_diff:
                plan_b = solve_vacuum_capture(
                    ctx,
                    target,
                    live_map,
                    busy_until_map=ctx.expand_busy_until,
                    sync_window_sec=par.expand_sync_window_sec,
                )
                if (
                    plan_b is not None
                    and plan_b.immediate_legs
                    and (plan_a is None or plan_b.t_cap < plan_a.t_cap - 0.10)
                ):
                    sig_b = tuple((lg.src_id, int(round(lg.desired_ships))) for lg in plan_b.immediate_legs)
                    if sig_b not in emitted_leg_sigs:
                        emitted_leg_sigs.add(sig_b)
                        best_planet_tcap = min(best_planet_tcap, plan_b.t_cap)
                        prio_b, fa_net_b, net_pv_b = self._score_plan(ctx, target, plan_b, d_my, d_en)
                        actions.append(
                            Action.make_send(
                                priority=prio_b,
                                mind=self.name,
                                description=f"expand-borrow P{target.id} (T={plan_b.t_cap:.1f}s, cost={plan_b.rem_cost:.1f})",
                                target_id=target.id,
                                legs=list(plan_b.immediate_legs),
                                plans=[
                                    Plan(
                                        mind=self.name,
                                        kind="expand_capture",
                                        target_id=target.id,
                                        data={
                                            "cap_dist": plan_b.t_cap * speed,
                                            "inner_reserves": dict(plan_b.inner_reserves),
                                            "busy_until": dict(plan_b.busy_until),
                                            "stage_val": max(0.0, net_pv_b),
                                        },
                                    )
                                ],
                                tags=("expand",),
                                meta={
                                    "neutral_cost": plan_b.rem_cost,
                                    "cap_dist": plan_b.t_cap * speed,
                                    "t_cap": plan_b.t_cap,
                                    "fa_net": fa_net_b,
                                },
                            )
                        )

            # Pass C: Single-type fleet-redirect neutral capture (Redirects ON) for nearby idle fleets!
            if idle_fleets:
                tl_t = ctx.timelines[target.id]
                rem_fl_need = float(target.ships) + 1.0 - tl_t.inc_friendly - ctx.extra_inc_my.get(target.id, 0.0)
                if rem_fl_need > 0.0:
                    d_t_en = min((ctx.tunnels.raw_dist(target.id, ep.id) for ep in en_planets), default=0.0)
                    best_fl_act: Optional[Tuple[float, float, Fleet]] = None
                    for fl in idle_fleets:
                        if fl.target == target.id or fl.ships < rem_fl_need:
                            continue
                        eta_fl = fleet_calibrated_eta(fl, target, sim, include_turn=True)
                        pv_fl = par.expand_pv_scale * discounted_future_prod(ctx, target.production, tau_pv, delay_sec=eta_fl)
                        pv_pl = (
                            par.expand_pv_scale * discounted_future_prod(ctx, target.production, tau_pv, delay_sec=best_planet_tcap)
                            if best_planet_tcap < 900.0
                            else 0.0
                        )
                        # Incremental acceleration gain if planets can take it, or full PV if planets can't
                        gain_pv = (pv_fl - pv_pl) if best_planet_tcap < 900.0 else pv_fl
                        d_fl_en = min((fleet_direct_distance(fl, ep) for ep in en_planets), default=0.0)
                        retreat_sec = max(0.0, (d_t_en - d_fl_en) / speed)
                        prio_fl = (
                            par.expand_fleet_redir_bias
                            + gain_pv
                            - par.expand_cost_weight * rem_fl_need
                            - par.expand_fleet_retreat_weight * float(fl.ships) * retreat_sec
                        )
                        if best_fl_act is None or prio_fl > best_fl_act[0]:
                            best_fl_act = (prio_fl, eta_fl, fl)
                    if best_fl_act is not None:
                        prio_fl, eta_fl, fl = best_fl_act
                        actions.append(
                            Action.make_redirect(
                                priority=prio_fl,
                                mind=self.name,
                                description=f"redir-expand fl#{fl.id} ({fl.ships:.0f}s) -> P{target.id} (eta={eta_fl:.1f}s)",
                                target_id=target.id,
                                fleet_ids=[fl.id],
                                tags=("expand", "redirect_expand"),
                                meta={"neutral_cost": rem_fl_need, "t_cap": eta_fl},
                            )
                        )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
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

        # 2. Soft inner-circle staging reserve grading: penalize draining ships saved for an upcoming capture
        if (
            action.action_type == "send"
            and ctx.expand_staging_reserved
            and not action.has_tag("expand")
            and not action.has_tag("defend")
            and not action.has_tag("evacuate")
            and not action.has_tag("rush_punish")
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

        if abs(delta) > 1e-4:
            return Opinion(delta=delta, mind=self.name, reason=", ".join(reasons))
        return None


class AttackMind(Mind):
    """Coordinated enemy captures, base-trade swaps, attrition push & back-planet harass launches.

    - Planet sends only (offensive fleet redirects are owned by ``FloatMind``).
    - Evaluates ALL enemy planets in exact discounted future-ship PV swing (2 * PV) plus
      nearby lightly-defended enemy-cluster richness, using surplus-first Pass A plus an optional
      soft-borrow Pass B so huge enemy-cluster swaps / base-trades naturally beat weak-planet reserves.
    - Strong fronts with local ship dominance or tunneling reinforcements push hard for attrition
      (10-0 > 110-100); when behind or on a single front without breakthrough, penalizes fruitless
      splatting into fortified fronts and (on Redirects ON) proposes back-planet harasser launches
      that hand off cleanly to ``FloatMind``.
    """

    name = "Attack"

    @staticmethod
    def _enemy_cluster_richness(
        ctx: HiveContext,
        ep: Planet,
        en_planets: Sequence[Planet],
        tau_pv: float,
        tau_cl: float,
        ship_scale: float,
    ) -> Tuple[float, float]:
        """Return ``(nearby_enemy_cluster_pv, nearby_enemy_ships)`` smoothly weighted by ETA."""
        speed = max(1e-6, float(ctx.sim.fleet_speed))
        cl_pv = 0.0
        cl_ships = 0.0
        for oep in en_planets:
            if oep.id == ep.id:
                continue
            eta_oe = ctx.tunnels.dist(ep.id, oep.id) / speed
            w = math.exp(-eta_oe / tau_cl)
            cl_pv += discounted_future_prod(ctx, oep.production, tau_pv, delay_sec=eta_oe) * w
            cl_ships += float(oep.ships) * w
        richness = cl_pv / (1.0 + cl_ships / max(1.0, ship_scale))
        return richness, cl_ships

    def _propose_capture_for_pool(
        self,
        ctx: HiveContext,
        ep: Planet,
        my_planets: Sequence[Planet],
        ships_map: Dict[int, float],
        *,
        ep_cluster_rich: float,
        is_borrow: bool,
        emitted_sigs: Set[Tuple[int, Tuple[Tuple[int, int], ...]]],
    ) -> Optional[Action]:
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
        tl = ctx.timelines[ep.id]
        base_def = tl.final_ships if tl.final_owner == ctx.opp else float(ep.ships)
        already_extra = ctx.extra_inc_my.get(ep.id, 0.0)

        attackers: List[Tuple[float, Planet, float]] = []
        for p in my_planets:
            av = ships_map.get(p.id, 0.0)
            if av >= 1.0:
                d = ctx.tunnels.dist_for_ships(p.id, ep.id, min(av, max(1.0, base_def + 5.0)))
                attackers.append((d, p, av))
        if not attackers:
            return None
        attackers.sort(key=lambda item: item[0])

        cum_ships = 0.0
        chosen: List[Tuple[float, Planet, float]] = []
        for d, p, av in attackers:
            chosen.append((d, p, av))
            cum_ships += av
            eta = d / speed
            need = max(1.0, base_def + float(ep.production) * prod_rate * eta + 1.5 - already_extra)
            if cum_ships >= need:
                target_send = min(cum_ships, need * par.attack_wave_margin)
                legs: List[SendLeg] = []
                rem = target_send
                for _cd, cp, cav in chosen:
                    if rem < 1.0 - 1e-6:
                        break
                    take = min(rem, cav)
                    if take >= 1.0:
                        legs.append(SendLeg(src_id=cp.id, desired_ships=take, use_tunnel=True))
                        rem -= take
                if not legs:
                    return None
                sig = (ep.id, tuple((lg.src_id, int(round(lg.desired_ships))) for lg in legs))
                if sig in emitted_sigs:
                    return None
                emitted_sigs.add(sig)

                fa_ep = ctx.get_full_attack(ep.id)
                sent_tot = sum(lg.desired_ships for lg in legs)
                pv_swing = par.defend_prod_swing_mult * discounted_future_prod(
                    ctx, ep.production, tau_pv, delay_sec=eta
                )
                prio = (
                    par.attack_base_bias
                    + par.attack_pv_scale * pv_swing
                    + par.attack_cluster_richness_weight * ep_cluster_rich
                    + par.attack_fa_net_weight * float(fa_ep.net_ships)
                    - par.attack_cost_weight * sent_tot
                )
                tag_lbl = "attack-swap" if is_borrow else "attack"
                return Action.make_send(
                    priority=prio,
                    mind=self.name,
                    description=f"{tag_lbl} P{ep.id} (send={sent_tot:.0f}s, eta={eta:.1f}s, fa={fa_ep.net_ships:+.0f})",
                    target_id=ep.id,
                    legs=legs,
                    tags=("attack",),
                    meta={"need": need, "fa_net": fa_ep.net_ships, "pv_swing": pv_swing},
                )
        return None

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
        tau_cl = max(0.25, float(par.attack_cluster_tau_sec))

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not my_planets or not en_planets:
            return []

        owned_fronts = [
            sim.planets[pid]
            for pid in ctx.front_ids
            if pid in sim.planets and sim.planets[pid].owner == ctx.player
        ]
        if not owned_fronts:
            owned_fronts = list(my_planets)

        surplus_map = {p.id: ctx.surplus_ships(p.id) for p in my_planets}
        live_map = {p.id: ctx.available_ships(p.id) for p in my_planets}
        has_soft_diff = any(live_map[p.id] > surplus_map[p.id] + 0.5 for p in my_planets)

        actions: List[Action] = []
        emitted_sigs: Set[Tuple[int, Tuple[Tuple[int, int], ...]]] = set()

        # Precompute enemy cluster richness per enemy planet
        en_rich: Dict[int, float] = {}
        for ep in en_planets:
            rich, _cl_sh = self._enemy_cluster_richness(
                ctx, ep, en_planets, tau_pv, tau_cl, par.attack_cluster_ship_scale
            )
            en_rich[ep.id] = rich

        # 1. Coordinated multi-planet captures on ALL enemy planets (Pass A surplus-first + Pass B base-trade swap)
        for ep in en_planets:
            proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
            if proj_owner == ctx.player and proj_ships > 3.0:
                continue
            act_a = self._propose_capture_for_pool(
                ctx,
                ep,
                my_planets,
                surplus_map,
                ep_cluster_rich=en_rich[ep.id],
                is_borrow=False,
                emitted_sigs=emitted_sigs,
            )
            if act_a is not None:
                actions.append(act_a)
            if has_soft_diff:
                act_b = self._propose_capture_for_pool(
                    ctx,
                    ep,
                    my_planets,
                    live_map,
                    ep_cluster_rich=en_rich[ep.id],
                    is_borrow=True,
                    emitted_sigs=emitted_sigs,
                )
                if act_b is not None:
                    actions.append(act_b)

        # 2. Front-line attrition push (when locally ahead / tunneling momentum) & Redirects-ON back-planet harass!
        ship_ratio = ctx.my_total_ships / max(1.0, ctx.en_total_ships)
        empire_adv = (ctx.my_total_ships - ctx.en_total_ships) / max(20.0, ctx.my_total_ships + ctx.en_total_ships)
        single_front_caution = 1.0 if len(owned_fronts) <= 1 else 0.0

        for fp in owned_fronts:
            surplus = surplus_map.get(fp.id, 0.0)
            if surplus < 1.0:
                continue
            fp_fa = ctx.get_full_attack(fp.id)
            inc_to_fp = ctx.timelines[fp.id].inc_friendly + ctx.extra_inc_my.get(fp.id, 0.0)

            # Local ship dominance around front planet `fp` (smooth exponential ETA weighting)
            local_my = float(ctx.live_ships.get(fp.id, 0.0)) + inc_to_fp
            for mp in my_planets:
                if mp.id != fp.id:
                    eta_m = ctx.tunnels.dist(mp.id, fp.id) / speed
                    local_my += float(ctx.live_ships.get(mp.id, 0.0)) * math.exp(-eta_m / tau_cl)
            local_en = 0.0
            for ep in en_planets:
                eta_e = ctx.tunnels.dist(ep.id, fp.id) / speed
                local_en += float(ep.ships) * math.exp(-eta_e / tau_cl)
            local_adv = (local_my - local_en) / max(20.0, local_my + local_en)

            # Smooth push fraction: scales up when locally ahead or empire-wide ahead
            push_frac = max(
                0.15,
                min(
                    1.0,
                    par.attack_pressure_send_frac
                    * (1.0 + max(0.0, local_adv) + max(0.0, ship_ratio - par.attack_ahead_ship_ratio)),
                ),
            )
            send_amt = surplus * push_frac
            if send_amt < 1.0:
                continue

            # 2a. Front attrition / breakthrough push onto best enemy target
            best_push: Optional[Tuple[float, Planet, float]] = None
            for ep in en_planets:
                proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
                if proj_owner == ctx.player and proj_ships > 6.0:
                    continue
                tl = ctx.timelines[ep.id]
                eta = ctx.tunnels.dist_for_ships(fp.id, ep.id, send_amt) / speed
                est_def = max(
                    0.0,
                    (tl.final_ships if tl.final_owner == ctx.opp else float(ep.ships))
                    + float(ep.production) * prod_rate * eta
                    - ctx.extra_inc_my.get(ep.id, 0.0),
                )
                fa_ep = ctx.get_full_attack(ep.id)
                can_capture = send_amt > est_def + 1.0
                pv_swing = par.defend_prod_swing_mult * discounted_future_prod(
                    ctx, ep.production, tau_pv, delay_sec=eta
                )
                if can_capture:
                    prio = (
                        par.attack_base_bias
                        + par.attack_pv_scale * pv_swing
                        + par.attack_cluster_richness_weight * en_rich[ep.id]
                        + par.attack_fa_net_weight * float(fa_ep.net_ships)
                        + par.attack_attrition_weight * max(0.0, local_adv) * send_amt
                        + par.attack_tunnel_momentum_weight * inc_to_fp
                        - par.attack_cost_weight * send_amt
                    )
                else:
                    # Attrition is desirable when locally ahead (10-0 > 110-100) or tunneling into strong front;
                    # when behind or single-front without breakthrough, penalize fruitless splatting!
                    disadv = max(0.0, -local_adv) + max(0.0, -empire_adv) + 0.5 * single_front_caution * (
                        1.0 if fa_ep.net_ships <= 0.0 else 0.0
                    )
                    prio = (
                        par.attack_pressure_bias
                        + par.attack_attrition_weight * max(0.0, local_adv) * send_amt
                        + par.attack_tunnel_momentum_weight * inc_to_fp
                        + par.attack_fa_net_weight * float(fa_ep.net_ships)
                        + 0.15 * par.attack_cluster_richness_weight * en_rich[ep.id]
                        - par.attack_fruitless_splat_weight * disadv * send_amt
                        - 0.25 * par.attack_cost_weight * max(0.0, est_def - send_amt) * 0.2
                    )
                if best_push is None or prio > best_push[0]:
                    best_push = (prio, ep, est_def)

            if best_push is not None:
                prio_p, ep, est_def = best_push
                sig_p = (ep.id, ((fp.id, int(round(send_amt))),))
                if sig_p not in emitted_sigs:
                    emitted_sigs.add(sig_p)
                    actions.append(
                        Action.make_send(
                            priority=prio_p,
                            mind=self.name,
                            description=f"pressure P{ep.id} from P{fp.id} ({send_amt:.0f}s vs {est_def:.0f}, adv={local_adv:+.2f})",
                            target_id=ep.id,
                            legs=[SendLeg(src_id=fp.id, desired_ships=send_amt, use_tunnel=True)],
                            tags=("attack", "pressure_attack"),
                            meta={"need": est_def + 1.5, "local_adv": local_adv},
                        )
                    )

            # 2b. Redirects-ON back-planet harasser launch: send toward an enemy back planet with good
            #     hang-time so FloatMind steers it dynamically instead of splatting into a fortified front!
            if sim.allow_redirect and len(en_planets) >= 2:
                best_harass: Optional[Tuple[float, Planet, float]] = None
                tau_td = max(0.25, float(par.redir_def_threat_tau_sec))
                for ep in en_planets:
                    eta_h = ctx.tunnels.direct_dist_for_ships(fp.id, ep.id, send_amt) / speed
                    # Estimate enemy cluster tie-down around this vector
                    en_cl = 0.0
                    for oep in en_planets:
                        eta_oe = ctx.tunnels.raw_dist(ep.id, oep.id) / speed
                        en_cl += float(oep.ships) * math.exp(-eta_oe / tau_td)
                    tiedown_est = min(send_amt * par.pressure_tiedown_coverage, en_cl)
                    short_hang_pen = max(0.0, par.attack_harass_min_eta_sec - eta_h) * 4.0
                    back_bonus = 1.5 if ep.id not in ctx.enemy_front_ids else 0.0
                    prio_h = (
                        par.attack_harass_bias
                        + back_bonus
                        + par.attack_harass_tiedown_weight * tiedown_est
                        + 0.35 * par.attack_tunnel_momentum_weight * inc_to_fp
                        - short_hang_pen
                    )
                    if best_harass is None or prio_h > best_harass[0]:
                        best_harass = (prio_h, ep, eta_h)
                if best_harass is not None:
                    prio_h, ep_h, eta_h = best_harass
                    sig_h = (ep_h.id, ((fp.id, int(round(send_amt))),))
                    if sig_h not in emitted_sigs:
                        emitted_sigs.add(sig_h)
                        actions.append(
                            Action.make_send(
                                priority=prio_h,
                                mind=self.name,
                                description=f"harass-launch P{fp.id}->P{ep_h.id} ({send_amt:.0f}s, hang={eta_h:.1f}s)",
                                target_id=ep_h.id,
                                legs=[SendLeg(src_id=fp.id, desired_ships=send_amt, use_tunnel=False)],
                                tags=("attack", "harass_launch"),
                                meta={"hang_eta": eta_h},
                            )
                        )

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        tp = ctx.sim.planets.get(action.target_id)
        if tp is None or tp.owner != ctx.opp:
            return None
        tl = ctx.timelines[tp.id]
        if tl.final_owner == ctx.opp and tl.inc_friendly > 0.0:
            ships = action.planned_ships(ctx.sim)
            if tl.final_ships > 0.0 and ships >= tl.final_ships + 1.0:
                par = ctx.params
                pv_swing = par.defend_prod_swing_mult * discounted_future_prod(
                    ctx, tp.production, par.attack_prod_discount_tau_sec, delay_sec=0.0
                )
                bonus = par.attack_grade_finish_pv_scale * pv_swing
                if bonus > 1e-4:
                    return Opinion(delta=bonus, mind=self.name, reason="finishes contested enemy planet (PV)")
        return None


class ExploitEmptyMind(Mind):
    """Explosive empty-territory punish backed by an enemy recapture hold-time model.

    Models how long ``T_hold`` we can hold an enemy planet after capturing it before nearby enemy
    planets and redirectable enemy fleets recapture it:
    - If enemy backup is wide open (long ``T_hold`` -> permanent capture): scores full discounted
      ownership-swing PV plus nearby empty enemy cluster explosion value and pushes extra garrison
      to snowball into empty territory.
    - If enemy neighbors can recapture immediately (tiny ``T_hold``): avoids throwing away a strike
      for a quarter-second of prod denial, while still crediting the tunable APM/action-tax value of
      forcing the enemy onto defense when profitable.
    - Planet strikes only (offensive fleet redirects are owned by ``FloatMind``).
    """

    name = "ExploitEmpty"

    @staticmethod
    def _estimate_hold_and_cluster(
        ctx: HiveContext,
        ep: Planet,
        *,
        strike_eta: float,
        post_cap_garrison: float,
    ) -> Tuple[float, float, bool]:
        """Estimate ``(hold_sec, empty_cluster_pv, forces_enemy_move)`` after capturing ``ep`` at ``strike_eta``."""
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
        tau_cl = max(0.25, float(par.exploit_cluster_tau_sec))
        react = max(0.05, float(par.exploit_recap_reaction_sec))
        rem_match = max(0.0, (int(sim.max_ticks) - int(sim.tick)) * float(sim.tick_dt) - strike_eta)
        if rem_match <= 1e-6:
            return 0.0, 0.0, False

        # Gather enemy recapture waves arriving after strike_eta (other enemy planets + redirectable fleets)
        en_waves: List[Tuple[float, float]] = []  # (hold_elapsed_t, enemy_ships)
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        empty_cluster_pv = 0.0

        for oep in en_planets:
            if oep.id == ep.id:
                continue
            eta_oe = ctx.tunnels.dist(oep.id, ep.id) / speed
            # Enemy reacts after seeing our strike or after landing -> recapture arrives at max(0, eta_oe + react - strike_eta)
            # (or if enemy reacts only at capture, at eta_oe + react; blend cleanly via max(react, eta_oe))
            recap_t = max(react, eta_oe)
            if oep.ships > 0.5:
                en_waves.append((recap_t, float(oep.ships) + float(oep.production) * prod_rate * strike_eta))
            # Neighboring empty enemy planet contributes to "explode into empty territory" PV!
            w_cl = math.exp(-eta_oe / tau_cl)
            emptiness = math.exp(-float(oep.ships) / max(5.0, par.attack_cluster_ship_scale))
            empty_cluster_pv += (
                par.defend_prod_swing_mult
                * discounted_future_prod(ctx, oep.production, tau_pv, delay_sec=strike_eta + eta_oe)
                * w_cl
                * emptiness
            )

        for fl in sim.fleets.values():
            if fl.owner != ctx.opp or fl.ships <= 0.0:
                continue
            if fl.target == ep.id:
                eta_f = fleet_calibrated_eta(fl, ep, sim, include_turn=False)
                if eta_f > strike_eta:
                    en_waves.append((eta_f - strike_eta, float(fl.ships)))
            elif sim.allow_redirect:
                eta_f = fleet_calibrated_eta(fl, ep, sim, include_turn=True)
                recap_t = max(react, eta_f + react - strike_eta)
                en_waves.append((recap_t, float(fl.ships)))

        en_waves.sort(key=lambda item: item[0])
        gar = max(0.5, float(post_cap_garrison))
        cur_t = 0.0
        hold_sec = rem_match
        forces_move = False
        for w_t, w_sh in en_waves:
            if w_t > rem_match:
                break
            dt = max(0.0, w_t - cur_t)
            gar += float(ep.production) * prod_rate * dt
            cur_t = w_t
            gar -= w_sh
            forces_move = True
            if gar < 0.0:
                hold_sec = w_t
                break

        return min(rem_match, hold_sec), empty_cluster_pv, forces_move

    @classmethod
    def _held_pv_swing(cls, ctx: HiveContext, ep: Planet, strike_eta: float, hold_sec: float) -> float:
        """Exact discounted future-ship ownership swing earned over ``[strike_eta, strike_eta + hold_sec]``."""
        if hold_sec <= 1e-6:
            return 0.0
        par = ctx.params
        tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
        pv_start = discounted_future_prod(ctx, ep.production, tau_pv, delay_sec=strike_eta)
        pv_after = discounted_future_prod(ctx, ep.production, tau_pv, delay_sec=strike_eta + hold_sec)
        return par.defend_prod_swing_mult * max(0.0, pv_start - pv_after)

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        en_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        if not my_planets or not en_planets:
            return []

        surplus_map = {p.id: ctx.surplus_ships(p.id) for p in my_planets}
        live_map = {p.id: ctx.available_ships(p.id) for p in my_planets}
        has_soft_diff = any(live_map[p.id] > surplus_map[p.id] + 0.5 for p in my_planets)

        actions: List[Action] = []
        emitted_sigs: Set[Tuple[int, Tuple[Tuple[int, int], ...]]] = set()

        for ep in en_planets:
            proj_owner, proj_ships = _effective_target_state(ctx, ep.id)
            if proj_owner == ctx.player and proj_ships > 2.0:
                continue
            tl = ctx.timelines[ep.id]
            base_def = tl.final_ships if tl.final_owner == ctx.opp else float(ep.ships)
            already_extra = ctx.extra_inc_my.get(ep.id, 0.0)

            for ships_map in ([surplus_map, live_map] if has_soft_diff else [surplus_map]):
                # Find fastest tunnel strike from our planets onto `ep`
                cands: List[Tuple[float, Planet, float]] = []
                for s in my_planets:
                    av = ships_map.get(s.id, 0.0)
                    if av < 1.0:
                        continue
                    eta = ctx.tunnels.dist_for_ships(s.id, ep.id, min(av, max(1.0, base_def + 4.0))) / speed
                    cands.append((eta, s, av))
                if not cands:
                    continue
                cands.sort(key=lambda item: item[0])

                # Assemble minimum capture legs (prefer closest planet, expand multi-planet if needed)
                cum = 0.0
                picked: List[Tuple[float, Planet, float]] = []
                for eta, s, av in cands:
                    picked.append((eta, s, av))
                    cum += av
                    need = max(
                        1.0,
                        base_def + float(ep.production) * prod_rate * eta + par.exploit_safety_margin_ships - already_extra,
                    )
                    if cum >= need:
                        # Probe hold-time with overcommit push so wide-open empty clusters trigger explosive
                        # snowball captures, while guarded clusters (where even overcommit gets recaptured) stay lean!
                        base_extra = max(1.0, par.exploit_safety_margin_ships)
                        max_extra = max(0.0, cum - need) * par.exploit_overcommit_frac
                        hold_sec, empty_cl_pv, forces_move = self._estimate_hold_and_cluster(
                            ctx, ep, strike_eta=eta, post_cap_garrison=base_extra + max_extra
                        )
                        rem_match = max(1.0, (int(sim.max_ticks) - int(sim.tick)) * float(sim.tick_dt) - eta)
                        openness = min(1.0, hold_sec / max(2.0, min(8.0, rem_match)))
                        extra_push = max_extra * openness
                        send_total = need + extra_push

                        legs: List[SendLeg] = []
                        rem = send_total
                        for _ce, cs, cav in picked:
                            if rem < 1.0 - 1e-6:
                                break
                            take = min(rem, cav)
                            if take >= 1.0:
                                legs.append(SendLeg(src_id=cs.id, desired_ships=take, use_tunnel=True))
                                rem -= take
                        if not legs:
                            break
                        sig = (ep.id, tuple((lg.src_id, int(round(lg.desired_ships))) for lg in legs))
                        if sig in emitted_sigs:
                            break
                        emitted_sigs.add(sig)

                        actual_sent = sum(lg.desired_ships for lg in legs)
                        post_gar = max(1.0, actual_sent - max(0.0, need - par.exploit_safety_margin_ships))
                        hold_sec, empty_cl_pv, forces_move = self._estimate_hold_and_cluster(
                            ctx, ep, strike_eta=eta, post_cap_garrison=post_gar
                        )
                        openness = min(1.0, hold_sec / max(2.0, min(8.0, rem_match)))

                        held_pv = self._held_pv_swing(ctx, ep, eta, hold_sec)
                        apm_bonus = par.exploit_force_response_bonus if forces_move else 0.0
                        prio = (
                            par.exploit_base_bias
                            + par.exploit_held_pv_scale * held_pv
                            + par.exploit_cluster_explode_scale * empty_cl_pv * openness
                            + apm_bonus
                            - par.exploit_cost_weight * actual_sent
                        )
                        actions.append(
                            Action.make_send(
                                priority=prio,
                                mind=self.name,
                                description=f"exploit-empty P{ep.id} ({actual_sent:.0f}s, hold={hold_sec:.1f}s, pv={held_pv:.1f})",
                                target_id=ep.id,
                                legs=legs,
                                tags=("attack", "exploit_empty"),
                                meta={"need": need, "hold_sec": hold_sec, "held_pv": held_pv},
                            )
                        )
                        break

        return actions

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        tp = ctx.sim.planets.get(action.target_id)
        if tp is None or tp.owner != ctx.opp:
            return None
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        ships = action.planned_ships(sim)
        if ships < 1.0:
            return None
        # Estimate arrival ETA and recapture hold-time for any action targeting this enemy planet
        if action.action_type == "send" and action.send_legs:
            eta = max(ctx.tunnels.dist(lg.src_id, tp.id) / speed for lg in action.send_legs)
        elif action.action_type == "redirect" and action.fleet_ids:
            etas = [
                fleet_calibrated_eta(sim.fleets[fid], tp, sim, include_turn=True)
                for fid in action.fleet_ids
                if fid in sim.fleets
            ]
            eta = max(etas) if etas else 0.0
        else:
            return None

        tl = ctx.timelines[tp.id]
        base_def = tl.final_ships if tl.final_owner == ctx.opp else float(tp.ships)
        est_def = base_def + float(tp.production) / float(PRODUCTION_DIVISOR) * eta
        if ships <= est_def + 0.5:
            return None
        post_gar = ships - est_def
        hold_sec, empty_cl_pv, _fm = self._estimate_hold_and_cluster(
            ctx, tp, strike_eta=eta, post_cap_garrison=post_gar
        )
        # Weight smoothly by emptiness of target planet (high when target was emptied!)
        emptiness = math.exp(-base_def / max(5.0, par.attack_cluster_ship_scale * 0.6))
        held_pv = self._held_pv_swing(ctx, tp, eta, hold_sec)
        bonus = par.exploit_grade_pv_scale * emptiness * (held_pv + 0.25 * empty_cl_pv)
        if bonus > 1e-4:
            return Opinion(delta=bonus, mind=self.name, reason=f"empty enemy P{tp.id} (hold={hold_sec:.1f}s)")
        return None


class FeedFrontMind(Mind):
    """Shuttles rear surplus to weighted fronts, rebalances fronts, and forward-redirects fleets.

    All front weights, feed priorities, front-to-front rebalancing, forward-tunnel redirects, and
    grades use smooth, threshold-free tunable functions (no trickle cutoffs, no 8%/160u hard walls,
    and calibrated obstacle- + turn-aware fleet ETAs).
    """

    name = "FeedFront"

    def __init__(self) -> None:
        self._front_net_ships: Dict[int, float] = {}
        self._rear_dest_front: Dict[int, int] = {}

    def prepare(self, ctx: HiveContext) -> None:
        self.refresh_fronts(ctx)

    def refresh_fronts(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)

        friendly_planned = set(ctx.planned_captures.keys())
        for p in sim.planets.values():
            if p.owner == 0 and p.id not in friendly_planned:
                tl = ctx.timelines[p.id]
                if tl.final_owner == ctx.player and tl.inc_enemy == 0.0:
                    friendly_planned.add(p.id)

        t_view = ctx.tunnels.copy() if friendly_planned else ctx.tunnels
        for pid in friendly_planned:
            t_view.set_tunnelable(pid)

        front_planets = list(t_view.front_planets(sim, ctx.player, friendly_planned))
        front_id_set = {p.id for p in front_planets}
        # Any owned planet actively threatened by enemy fleets (direct incoming, floating cluster
        # deficit, or an enemy fleet directly within 2.5s flight of this planet) is a live
        # defensive front — never treat it as a "safe rear planet" that drains away from the fight,
        # while avoiding promoting truly safe rear planets that merely hold neighbor cover!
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
        ctx.front_ids = front_id_set
        enemy_fronts = ctx.tunnels.front_planets(sim, ctx.opp)
        ctx.enemy_front_ids = {p.id for p in enemy_fronts}

        ctx.front_weights.clear()
        ctx.forward_targets.clear()
        self._front_net_ships.clear()
        self._rear_dest_front.clear()
        if not front_planets:
            return

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        enemy_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        tau_e = max(0.25, float(par.feed_fw_enemy_eta_tau_sec))

        raw_weights: Dict[int, float] = {}
        for fp in front_planets:
            fa = ctx.get_full_attack(fp.id)
            self._front_net_ships[fp.id] = float(fa.net_ships)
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
            w = (
                par.feed_fw_prod_weight * (float(fp.production) * prod_rate)
                + par.feed_fw_deficit_weight * (max(0.0, -fa.net_ships) + local_def)
                - par.feed_fw_surplus_weight * (max(0.0, fa.net_ships) + local_gar)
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

        eta_exp = max(0.1, float(par.feed_target_eta_exp))
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in ctx.front_ids:
                continue
            # Prefer fronts that actually move ships closer to at least one enemy planet
            # (avoid shuttling rear ships sideways/backwards into a corner "front" like P6).
            forward_fronts = [
                fp
                for fp in front_planets
                if any(
                    t_view.raw_dist(fp.id, ep.id) < t_view.raw_dist(p.id, ep.id) - 1e-3
                    for ep in enemy_planets
                )
            ]
            cand_fronts = forward_fronts if forward_fronts else front_planets
            best_fp: Optional[Planet] = None
            best_val = -1e18
            for fp in cand_fronts:
                eta_pf = max(0.15, t_view.dist(p.id, fp.id) / speed)
                val = ctx.front_weights[fp.id] / (eta_pf ** eta_exp)
                if val > best_val:
                    best_val = val
                    best_fp = fp
            if best_fp is not None:
                alias = t_view.alias_id(p.id, best_fp.id)
                alias_p = sim.planets.get(alias)
                if alias_p is None or (alias_p.owner != ctx.player and alias != best_fp.id):
                    alias = best_fp.id
                ctx.forward_targets[p.id] = alias
                self._rear_dest_front[p.id] = best_fp.id

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))
        max_fw = max(ctx.front_weights.values(), default=1.0)
        actions: List[Action] = []

        # 1. Rear-to-front tunnel feeds (no trickle cutoff: any >=1 surplus ship weighed cleanly)
        for p in sim.planets.values():
            if p.owner != ctx.player or p.id in ctx.front_ids:
                continue
            avail = ctx.surplus_ships(p.id)
            if avail < 1.0:
                continue
            target_id = ctx.forward_targets.get(p.id)
            if target_id is None or target_id == p.id:
                continue
            live_s = float(ctx.live_ships.get(p.id, 0.0))
            keep = float(ctx.soft_reserved(p.id))
            if keep > 1e-6:
                _pct, safe_sent = exact_send_percent(live_s, avail, keep)
                if safe_sent < 1.0 - 1e-6:
                    continue
                send_amt = max(1.0, safe_sent - 1e-4) if safe_sent < live_s - 1e-6 else safe_sent
            else:
                send_amt = avail
            dest_fp = self._rear_dest_front.get(p.id, target_id)
            rel_need = ctx.front_weights.get(dest_fp, max_fw) / max(1e-6, max_fw)
            hop_eta = ctx.tunnels.direct_dist_for_ships(p.id, target_id, send_amt) / speed
            prio = (
                par.feed_base_bias
                + par.feed_ship_weight
                * (send_amt ** par.feed_ship_exp)
                * (1.0 + par.feed_front_need_weight * rel_need)
                - par.feed_eta_penalty * hop_eta
            )
            actions.append(
                Action.make_send(
                    priority=prio,
                    mind=self.name,
                    description=f"feed P{p.id}->P{target_id} ({send_amt:.0f}s)",
                    target_id=target_id,
                    legs=[SendLeg(src_id=p.id, desired_ships=send_amt, use_tunnel=False)],
                    tags=("feed",),
                    ship_merge="sum",
                    prio_merge="sum",
                )
            )

        # 2. Tunable front-to-front rebalancing (strong/safe front -> weaker/higher-need front)
        if par.feed_rebalance_weight > 1e-6 and len(ctx.front_ids) >= 2:
            tau_reb = max(0.25, float(par.feed_rebalance_eta_tau_sec))
            owned_fronts = [
                sim.planets[pid]
                for pid in ctx.front_ids
                if pid in sim.planets and sim.planets[pid].owner == ctx.player
            ]
            for p in owned_fronts:
                surplus = ctx.surplus_ships(p.id)
                rebal_amt = surplus * max(0.0, min(1.0, par.feed_rebalance_send_frac))
                if rebal_amt < 1.0:
                    continue
                w_p = ctx.front_weights.get(p.id, 1.0)
                net_p = self._front_net_ships.get(p.id, 0.0)
                best_reb: Optional[Tuple[float, int, Planet]] = None
                for weak_fp in owned_fronts:
                    if weak_fp.id == p.id:
                        continue
                    w_wk = ctx.front_weights.get(weak_fp.id, 1.0)
                    net_wk = self._front_net_ships.get(weak_fp.id, 0.0)
                    if w_wk <= w_p + 1e-4 or net_p <= net_wk + 1e-4:
                        continue
                    need_gap = (w_wk - w_p) / max(1e-6, max_fw)
                    rebal_eta = ctx.tunnels.dist_for_ships(p.id, weak_fp.id, rebal_amt) / speed
                    prio_r = (
                        par.feed_rebalance_bias
                        + par.feed_rebalance_weight * rebal_amt * need_gap * math.exp(-rebal_eta / tau_reb)
                    )
                    if best_reb is None or prio_r > best_reb[0]:
                        alias = ctx.tunnels.alias_id(p.id, weak_fp.id)
                        alias_p = sim.planets.get(alias)
                        if alias == p.id or alias_p is None or alias_p.owner != ctx.player:
                            alias = weak_fp.id
                        best_reb = (prio_r, alias, weak_fp)
                if best_reb is not None:
                    prio_r, alias, weak_fp = best_reb
                    actions.append(
                        Action.make_send(
                            priority=prio_r,
                            mind=self.name,
                            description=f"rebal-front P{p.id}->P{alias} (for P{weak_fp.id}, {rebal_amt:.0f}s)",
                            target_id=alias,
                            legs=[SendLeg(src_id=p.id, desired_ships=rebal_amt, use_tunnel=False)],
                            tags=("feed", "feed_rebalance"),
                        )
                    )

        # 2b. Defensive cluster distribution under active enemy fleet threat (especially Redirect-ON
        #     floating rushes): prevent an idle hoard from piling up on one tip planet while nearby
        #     high-value cluster planets sit severely under-garrisoned!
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
                    min_e = 999.0
                    t_sh = 0.0
                    for fl in en_fleets_in_flight:
                        if not sim.allow_redirect and fl.target != q.id:
                            continue
                        eta_fl = fleet_calibrated_eta(fl, q, sim, include_turn=(fl.target != q.id))
                        if eta_fl < min_e:
                            min_e = eta_fl
                        t_sh += float(fl.ships) * math.exp(-eta_fl / 4.5)
                    min_eta_map[q.id] = min_e
                    threat_sh_map[q.id] = t_sh
                    if min_e <= 5.5 and (t_sh >= 8.0 or inc_e >= 8.0):
                        threat_cluster.append(q)

                if len(threat_cluster) >= 2:
                    sw: Dict[int, float] = {}
                    for q in threat_cluster:
                        d_boost = 1.35 if inc_e_map[q.id] > 1e-3 else 1.0
                        sw[q.id] = max(15.0, float(q.production)) * math.exp(-min_eta_map[q.id] / 3.5) * d_boost
                    sum_sw = sum(sw.values())
                    total_cl_ships = sum(gar_map[q.id] for q in threat_cluster)
                    if sum_sw > 1e-6 and total_cl_ships >= 16.0:
                        fair_share: Dict[int, float] = {}
                        target_share: Dict[int, float] = {}
                        for q in threat_cluster:
                            fs = total_cl_ships * (sw[q.id] / sum_sw)
                            fair_share[q.id] = fs
                            # Never demand more garrison than the actual nearby enemy mass warrants
                            threat_cap = max(threat_sh_map[q.id] * 1.15, inc_e_map[q.id])
                            target_share[q.id] = min(fs, threat_cap)

                        for p in threat_cluster:
                            if inc_e_map[p.id] > 1e-3:
                                continue
                            keep_floor = max(fair_share[p.id], ctx.redir_def_target.get(p.id, 0.0))
                            excess_p = gar_map[p.id] - keep_floor
                            if excess_p < 6.0:
                                continue
                            # Safe available ships on p: respect hard reserves and keep_floor
                            avail_p = min(
                                ctx.available_ships(p.id),
                                max(0.0, ctx.live_ships.get(p.id, 0.0) - keep_floor),
                            )
                            if avail_p < 3.0:
                                continue
                            best_dist: Optional[Tuple[float, int, Planet, float]] = None
                            for wk in threat_cluster:
                                if wk.id == p.id:
                                    continue
                                shortfall_wk = target_share[wk.id] - gar_map[wk.id]
                                if shortfall_wk < 5.0 or gar_map[p.id] <= gar_map[wk.id] + 8.0:
                                    continue
                                send_amt = min(avail_p, excess_p * 0.55, shortfall_wk)
                                if send_amt < 3.0:
                                    continue
                                alias = ctx.tunnels.alias_id(p.id, wk.id)
                                alias_p = sim.planets.get(alias)
                                if alias == p.id or alias_p is None or alias_p.owner != ctx.player:
                                    alias = wk.id
                                # Avoid funneling into an intermediate hop that already has a larger hoard than p
                                if alias != wk.id and gar_map.get(alias, 0.0) >= gar_map[p.id]:
                                    continue
                                hop_eta = ctx.tunnels.direct_dist_for_ships(p.id, alias, send_amt) / speed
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

        # 3. Forward-tunnel redirects (smooth ship-seconds saved with calibrated ETAs;
        #    replaces crude 8% & 160u cutoffs with FloatDefense cover state!)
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
                # Respect FloatDefense cluster cover on tp (replaces hard 160u anti-feint cutoff!)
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
                hop_eta = ctx.tunnels.direct_dist_for_ships(tp.id, fw_id, float(fl.ships)) / speed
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

    def augment_candidates(self, candidates: List[Action], ctx: HiveContext) -> List[Action]:
        """Propose combine-only forward-shuttling companions for front-advancing neutral expansions.

        When an ExpandMind candidate captures a neutral ``T`` that becomes a new front and turns
        its source planet ``S`` into a rear planet (e.g. P1 -> P10 on seed=2002), FeedFrontMind
        proposes a ``combine_only=True`` companion send from ``S`` to ``T`` so HiveMindBot's
        universal ``consolidate_actions()`` merges Expand + FeedFront into one unified forward
        stack *before* grading (while keeping the standalone minimal expand available if graders
        prefer keeping ships at home).
        """
        if ctx.surrender_active:
            return []
        sim = ctx.sim
        par = ctx.params
        speed = max(1e-6, float(sim.fleet_speed))

        # Collect distinct neutral expansion targets proposed this round that permit consolidation,
        # along with any multi-tick deferred expansion reserves attached to each candidate.
        expand_by_tid: Dict[int, Dict[int, float]] = {}  # tid -> {src_id: min_expand_ships}
        deferred_by_tid: Dict[int, Dict[int, float]] = {}  # tid -> {src_id: max_deferred_reserve}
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
                # Only forward-shuttle onto neutral `tid` if `tid` is genuinely `sid`'s forward
                # tunnel hop toward at least one enemy AND strictly closer to that enemy than `sid`
                # (never shuttle extra ships backwards/sideways into a corner planet like P6!).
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
                deferred_keep = float(deferred_by_tid.get(tid, {}).get(sid, 0.0))
                next_tick_prod = (float(sp.production) / float(PRODUCTION_DIVISOR)) * float(sim.tick_dt)
                deferred_keep_net = max(0.0, deferred_keep - next_tick_prod) if deferred_keep > 1e-6 else 0.0
                keep_total = max(float(ctx.soft_reserved(sid)), deferred_keep_net)
                if keep_total > 1e-6:
                    _pct, safe_total = exact_send_percent(live_s, max(0.0, live_s - keep_total), keep_total)
                    if safe_total < live_s - 1e-6 and safe_total > 1.0:
                        safe_total = max(0.0, safe_total - 1e-4)
                else:
                    safe_total = live_s
                extra_send = max(0.0, safe_total - exp_amt)
                if extra_send < 1.0:
                    continue

                hop_eta = ctx.tunnels.direct_dist_for_ships(sid, tid, extra_send + exp_amt) / speed
                prio = (
                    par.feed_base_bias
                    + par.feed_ship_weight
                    * (extra_send ** par.feed_ship_exp)
                    * (1.0 + par.feed_front_need_weight)
                    - par.feed_eta_penalty * hop_eta
                )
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


# ---------------------------------------------------------------------------
# Proposer-Only Minds
# ---------------------------------------------------------------------------


class TunnelRedirectMind(Mind):
    """Proposer-only efficiency Mind: redirect in-flight friendly fleets onto faster tunnel hops.

    Checks every friendly fleet ``fl`` and its current target ``T`` against all currently-owned
    and planned-capture intermediate tunnel planets ``H`` (provided ``fl`` arrives strictly after
    ``H``'s capture ETA and ``H`` is not projected to fall before arrival). Whenever landing on
    ``H`` and re-launching via the tunnel network reaches ``T`` strictly faster (after turn-radius
    and re-launch latency), proposes a redirect with priority proportional to
    ``ships * time_saved``.
    """

    name = "TunnelRedirect"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        par = ctx.params
        if ctx.surrender_active or not sim.allow_redirect:
            return []

        cap_etas = ctx.planned_tunnel_cap_etas()
        if not cap_etas:
            return []

        t_plan = ctx.get_planned_tunnels()
        speed = max(1e-6, float(sim.fleet_speed))
        tick_dt = max(0.0, float(sim.tick_dt))
        relaunch_sec = max(0.0, float(par.tunnel_redir_relaunch_sec))
        w_ss = float(par.tunnel_redir_ship_sec_weight)
        bias = float(par.tunnel_redir_bias)

        tunnel_planets = [sim.planets[pid] for pid in cap_etas if pid in sim.planets]
        if not tunnel_planets:
            return []

        actions: List[Action] = []
        for fl in sim.fleets.values():
            if fl.owner != ctx.player or fl.ships < 1.0 or fl.id in ctx.redirected_fleets:
                continue
            cur_tp = sim.planets.get(fl.target)
            if cur_tp is None:
                continue

            eta_direct = fleet_calibrated_eta(fl, cur_tp, sim, include_turn=False)
            fl_ships = float(fl.ships)
            best_hop: Optional[Tuple[float, int]] = None  # (time_saved, hop_pid)

            for hp in tunnel_planets:
                hid = hp.id
                if hid == cur_tp.id:
                    continue
                eta_to_h = fleet_calibrated_eta(fl, hp, sim, include_turn=True)
                if eta_to_h + relaunch_sec >= eta_direct:
                    continue
                if hp.owner == 0:
                    if eta_to_h <= cap_etas[hid] + tick_dt:
                        continue
                elif hp.owner == ctx.player:
                    tl_h = ctx.timelines.get(hid)
                    if (
                        tl_h is not None
                        and tl_h.will_flip_to_enemy
                        and tl_h.final_owner != ctx.player
                        and eta_to_h >= tl_h.first_loss_eta - tick_dt
                    ):
                        continue
                else:
                    continue

                eta_h_to_dst = t_plan.dist_for_ships(hid, cur_tp.id, fl_ships) / speed
                time_saved = eta_direct - (eta_to_h + eta_h_to_dst + relaunch_sec)
                if time_saved > 1e-3 and (best_hop is None or time_saved > best_hop[0]):
                    best_hop = (time_saved, hid)

            if best_hop is not None:
                time_saved, hid = best_hop
                prio = bias + w_ss * fl_ships * time_saved
                actions.append(
                    Action.make_redirect(
                        priority=prio,
                        mind=self.name,
                        description=(
                            f"tunnel-redir fl#{fl.id} ({fl_ships:.0f}s, -{time_saved:.2f}s via P{hid}->P{cur_tp.id})"
                        ),
                        target_id=hid,
                        fleet_ids=[fl.id],
                        tags=("tunnel_redirect",),
                        meta={
                            "orig_target_id": cur_tp.id,
                            "time_saved_sec": time_saved,
                        },
                    )
                )

        return actions


class FloatMind(Mind):
    """Unified offensive fleet steering & floating Mind (Redirects-ON).

    Owns all offensive / floating fleet redirects with calibrated obstacle- and turn-radius-aware
    ETAs, exact marginal without-fleet projections (zero double-counted production, zero ``-1e9``
    priority explosions), and pure ship-value (PV) marginal gain pricing ``alt_val - cur_val``:
    1. **Anti-overkill:** diverts strictly excess fleets off already-won targets while leaving the
       decisive capturing fleet(s) intact.
    2. **Opportunistic dives:** steers roaming, losing, or safe rear-feeding fleets onto newly
       emptied or capturable enemy planets priced with ``ExploitEmptyMind``'s recapture hold-time PV.
    3. **Imminent-splat bouncing / feinting:** lets distant harassers glide smoothly without jitter,
       then smoothly ramps urgency as the leading edge approaches a defended planet to bounce toward
       vulnerable high-tie-down enemy flanks (away from heavy enemy ship concentration).
    4. **Retreat / regroup home:** saves losing or excess offensive fleets back onto friendly fronts
       when enemy space is fortified, letting ``PressureMind`` & ``FeedFrontMind`` weigh the trade-off.
    5. **Coordinated multi-fleet focus-fire:** redirects 2+ nearby fleets together as one single-type
       action when combined ships flip a contested or high-PV enemy planet.
    6. **0-planet floating-army re-entry:** never bails out if ``my_planets`` is empty (when
       ``SurrenderMind`` is inactive), steering floating armies onto capturable neutrals/enemies or
       dodging lethal impacts.
    """

    name = "Float"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        sim = ctx.sim
        par = ctx.params
        if ctx.surrender_active or not sim.allow_redirect:
            return []

        my_fleets = [
            fl
            for fl in sim.fleets.values()
            if fl.owner == ctx.player and fl.ships >= 1.0 and fl.id not in ctx.redirected_fleets
        ]
        if not my_fleets:
            return []

        enemy_planets = [p for p in sim.planets.values() if p.owner == ctx.opp]
        my_planets = [p for p in sim.planets.values() if p.owner == ctx.player]
        neutral_planets = [p for p in sim.planets.values() if p.owner == 0]
        if not enemy_planets and not (not my_planets and neutral_planets):
            return []

        speed = max(1e-6, float(sim.fleet_speed))
        tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
        tau_bounce = max(0.15, float(par.float_bounce_eta_tau_sec))
        tau_feint = max(0.5, float(par.float_feint_eta_tau_sec))
        tau_ret = max(0.5, float(par.float_retreat_eta_tau_sec))
        safety_buf = max(0.25, float(par.float_safety_margin_ships))
        max_fw = max(ctx.front_weights.values(), default=1.0)
        ship_adv = ctx.features.ship_advantage if ctx.features is not None else 0.0

        # Precompute nearby enemy ship pool around each enemy planet for feint tie-down leverage
        td_scale = max(1.0, float(par.pressure_tiedown_falloff_scale))
        td_exp = float(par.pressure_tiedown_falloff_exp)
        en_near_ships: Dict[int, float] = {}
        for ep in enemy_planets:
            acc = 0.0
            for oep in enemy_planets:
                d_eo = ctx.tunnels.raw_dist(ep.id, oep.id)
                acc += float(oep.ships) * ((1.0 + d_eo / td_scale) ** (-td_exp))
            en_near_ships[ep.id] = acc

        def _eval_enemy_capture(
            ep: Planet,
            ships: float,
            eta_mid: float,
            def_ships: float,
            contested: bool,
        ) -> float:
            post_gar = ships - def_ships
            margin_f = post_gar / (post_gar + max(0.25, safety_buf * 0.5))
            hold_sec, empty_cl_pv, forces_move = ExploitEmptyMind._estimate_hold_and_cluster(
                ctx, ep, strike_eta=eta_mid, post_cap_garrison=post_gar
            )
            held_pv = ExploitEmptyMind._held_pv_swing(ctx, ep, eta_mid, hold_sec)
            apm_bonus = par.float_force_response_bonus if forces_move else 0.0
            cont_bonus = par.float_contested_finish_bonus if contested else 0.0
            return (
                margin_f * (held_pv + par.float_cluster_weight * empty_cl_pv + apm_bonus + cont_bonus)
                - par.float_capture_cost_weight * max(0.0, def_ships)
                - par.float_transit_cost_per_ship_sec * ships * eta_mid
            )

        actions: List[Action] = []
        eligible_fleets: List[Fleet] = []
        fleet_cur_val: Dict[int, float] = {}
        fleet_role: Dict[int, str] = {}

        # ------------------------------------------------------------------
        # Pass 1: Single-fleet steering (anti-overkill, dives, bounces, retreats, 0-planet re-entry)
        # ------------------------------------------------------------------
        for fl in my_fleets:
            cur_tp = sim.planets.get(fl.target)
            if cur_tp is None:
                cur_val = -float(fl.ships)
                role = "losing"
            elif cur_tp.owner == ctx.player:
                tl_c = ctx.timelines[cur_tp.id]
                # Never hijack fleets defending a direct incoming attack or essential FloatDefense cover
                if tl_c.inc_enemy > 0.0:
                    continue
                rd_goal = ctx.redir_def_target.get(cur_tp.id, 0.0)
                if rd_goal > 1e-4:
                    rem_cov = ctx.live_ships.get(cur_tp.id, 0.0) + max(
                        0.0, tl_c.inc_friendly + ctx.extra_inc_my.get(cur_tp.id, 0.0) - float(fl.ships)
                    )
                    if rem_cov < rd_goal:
                        continue
                cur_eta_mid = fleet_calibrated_eta(fl, cur_tp, sim, include_turn=False)
                rel_fw = (ctx.front_weights.get(cur_tp.id, 0.0) / max(1e-6, max_fw)) if ctx.front_weights else 0.0
                # Baseline 0.0 = ships remain alive: friendly transit pays flight time, earns front value
                cur_val = (
                    par.float_retreat_ship_value * par.float_retreat_front_boost * float(fl.ships) * rel_fw * math.exp(-cur_eta_mid / tau_ret)
                    - par.float_transit_cost_per_ship_sec * float(fl.ships) * cur_eta_mid
                )
                role = "friendly"
            elif cur_tp.owner == 0:
                end_own_wo, end_sh_wo = _project_planet_end_excluding_fleets(ctx, cur_tp, {fl.id})
                is_neu_overkill = end_own_wo == ctx.player and end_sh_wo > 0.5
                if my_planets and not is_neu_overkill:
                    # Leave active ExpandMind / SnipeMind neutral launches untouched
                    continue
                cur_eta_mid, cur_h_front, _ht, _obs = fleet_calibrated_eta_and_spread(
                    fl, cur_tp, sim, include_turn=False
                )
                cur_eta_edge = max(0.0, cur_eta_mid - cur_h_front)
                if is_neu_overkill:
                    cur_val = (
                        par.float_overkill_stay_weight * min(float(fl.ships), max(0.0, safety_buf - end_sh_wo))
                        - par.float_transit_cost_per_ship_sec * float(fl.ships) * cur_eta_mid
                    )
                    role = "overkill"
                else:
                    # 0-planet floating army headed toward a neutral
                    cur_own_wo, cur_sh_wo = _project_planet_excluding_fleets(ctx, cur_tp, cur_eta_mid, {fl.id})
                    if cur_own_wo == 0 and float(fl.ships) > cur_sh_wo:
                        neu_pv = discounted_future_prod(ctx, cur_tp.production, tau_pv, delay_sec=cur_eta_mid)
                        cur_val = (
                            neu_pv
                            - par.float_neutral_cost_weight * cur_sh_wo
                            - par.float_transit_cost_per_ship_sec * float(fl.ships) * cur_eta_mid
                        )
                        role = "capture"
                    else:
                        imminence = math.exp(-cur_eta_edge / tau_bounce)
                        cur_val = -max(0.35, imminence) * par.float_splat_loss_per_ship * float(fl.ships)
                        role = "losing"
            else:
                # Currently targeting an enemy planet
                cur_eta_mid, cur_h_front, _ht, _obs = fleet_calibrated_eta_and_spread(
                    fl, cur_tp, sim, include_turn=False
                )
                cur_eta_edge = max(0.0, cur_eta_mid - cur_h_front)
                cur_own_wo, cur_sh_wo = _project_planet_excluding_fleets(ctx, cur_tp, cur_eta_mid, {fl.id})
                end_own_wo, end_sh_wo = _project_planet_end_excluding_fleets(ctx, cur_tp, {fl.id})

                if end_own_wo == ctx.player or cur_own_wo == ctx.player:
                    rem_gar = end_sh_wo if end_own_wo == ctx.player else cur_sh_wo
                    cur_val = (
                        par.float_overkill_stay_weight * min(float(fl.ships), max(0.0, safety_buf - rem_gar))
                        - par.float_transit_cost_per_ship_sec * float(fl.ships) * cur_eta_mid
                    )
                    role = "overkill"
                elif float(fl.ships) > cur_sh_wo:
                    tl_c = ctx.timelines[cur_tp.id]
                    contested_cur = (tl_c.inc_friendly - float(fl.ships) + ctx.extra_inc_my.get(cur_tp.id, 0.0)) > 0.5
                    cur_val = _eval_enemy_capture(cur_tp, float(fl.ships), cur_eta_mid, cur_sh_wo, contested_cur)
                    role = "capture"
                else:
                    imminence = math.exp(-cur_eta_edge / tau_bounce)
                    if not my_planets:
                        imminence = max(0.35, imminence)
                    cur_td = ctx.fleet_enemy_tiedown.get(fl.id, 0.0)
                    attr_cred = par.float_attrition_credit * max(0.0, ship_adv) * float(fl.ships)
                    splat_cost = max(
                        0.0,
                        par.float_splat_loss_per_ship * float(fl.ships)
                        + par.float_tiedown_loss_weight * cur_td
                        - attr_cred,
                    )
                    # While far away (imminence -> 0), fleet stays alive & threatens enemy cluster!
                    hang_cur = 1.0 - imminence
                    cur_val = (
                        hang_cur * par.float_feint_tiedown_weight * cur_td
                        - imminence * splat_cost
                    )
                    role = "losing"

            eligible_fleets.append(fl)
            fleet_cur_val[fl.id] = cur_val
            fleet_role[fl.id] = role

            cur_tid = cur_tp.id if cur_tp is not None else -1

            # Option A: Best enemy target (dive/capture OR bounce/feint away from enemy mass)
            best_en: Optional[Tuple[float, int, str]] = None  # (alt_val, dst_id, mode)
            for ep in enemy_planets:
                if ep.id == cur_tid:
                    continue
                alt_eta_mid, alt_h_front, _ht, _obs = fleet_calibrated_eta_and_spread(
                    fl, ep, sim, include_turn=True
                )
                alt_eta_edge = max(0.0, alt_eta_mid - alt_h_front)
                turn_sec = fleet_redirect_turn_time(fl, ep, sim)
                turn_cost = par.float_turn_penalty_per_ship_sec * turn_sec * float(fl.ships)

                alt_own, alt_sh = _project_planet_excluding_fleets(ctx, ep, alt_eta_mid, {fl.id})
                alt_end_own, _alt_end_sh = _project_planet_end_excluding_fleets(ctx, ep, {fl.id})
                if alt_own == ctx.player or alt_end_own == ctx.player:
                    continue  # Never redirect onto an already-won enemy planet

                if float(fl.ships) > alt_sh:
                    tl_e = ctx.timelines[ep.id]
                    contested_alt = (tl_e.inc_friendly + ctx.extra_inc_my.get(ep.id, 0.0)) > 0.5
                    alt_val = _eval_enemy_capture(ep, float(fl.ships), alt_eta_mid, alt_sh, contested_alt) - turn_cost
                    mode = "overkill-dive" if role == "overkill" else "dive"
                else:
                    # Floating / feinting toward vulnerable high-tie-down enemy cluster (away from ship mass)
                    hang_ok = 1.0 - math.exp(-alt_eta_edge / tau_bounce)
                    threat_prox = math.exp(-alt_eta_mid / tau_feint)
                    vuln = math.exp(-max(0.0, alt_sh - float(fl.ships)) / max(5.0, float(fl.ships)))
                    est_td = min(float(fl.ships) * par.pressure_tiedown_coverage, en_near_ships.get(ep.id, 0.0))
                    mass_pen = par.float_feint_enemy_mass_penalty * (alt_sh / max(1.0, alt_sh + float(fl.ships)))
                    alt_val = (
                        hang_ok
                        * (par.float_feint_tiedown_weight * est_td * threat_prox * (0.35 + 0.65 * vuln) - mass_pen)
                        - turn_cost
                    )
                    mode = "bounce"

                if best_en is None or alt_val > best_en[0]:
                    best_en = (alt_val, ep.id, mode)

            if best_en is not None:
                alt_val, dst_id, mode = best_en
                gain = alt_val - cur_val
                if gain > 0.0:
                    prio = gain + par.float_redirect_bias
                    tags = ("redirect_attack", "attack") if "dive" in mode else ("float_feint",)
                    actions.append(
                        Action.make_redirect(
                            priority=prio,
                            mind=self.name,
                            description=f"float-{mode} fl#{fl.id} ({fl.ships:.0f}s) P{cur_tid}->P{dst_id} (+{gain:.1f})",
                            target_id=dst_id,
                            fleet_ids=[fl.id],
                            tags=tags,
                            meta={"role": role, "mode": mode, "gain": gain},
                        )
                    )

            # Option B: Best friendly retreat/regroup target (for offensive/overkill fleets only;
            #           same 0.0 = alive-ships baseline so far-away attacks don't immediately self-abort!)
            if my_planets and (cur_tp is None or cur_tp.owner != ctx.player):
                best_ret: Optional[Tuple[float, int]] = None
                for fp in my_planets:
                    if fp.id == cur_tid:
                        continue
                    alt_eta_mid = fleet_calibrated_eta(fl, fp, sim, include_turn=True)
                    turn_sec = fleet_redirect_turn_time(fl, fp, sim)
                    turn_cost = par.float_turn_penalty_per_ship_sec * turn_sec * float(fl.ships)
                    rel_fw = (ctx.front_weights.get(fp.id, 0.0) / max(1e-6, max_fw)) if ctx.front_weights else 0.0
                    # Preserves ships (0 splat loss), pays return transit + turn arc, earns front-positioning credit
                    alt_val = (
                        par.float_retreat_ship_value * par.float_retreat_front_boost * float(fl.ships) * rel_fw * math.exp(-alt_eta_mid / tau_ret)
                        - par.float_transit_cost_per_ship_sec * float(fl.ships) * alt_eta_mid
                        - turn_cost
                    )
                    if best_ret is None or alt_val > best_ret[0]:
                        best_ret = (alt_val, fp.id)
                if best_ret is not None:
                    alt_val, dst_id = best_ret
                    gain = alt_val - cur_val
                    if gain > 0.0:
                        actions.append(
                            Action.make_redirect(
                                priority=gain + par.float_redirect_bias,
                                mind=self.name,
                                description=f"float-retreat fl#{fl.id} ({fl.ships:.0f}s) P{cur_tid}->P{dst_id} (+{gain:.1f})",
                                target_id=dst_id,
                                fleet_ids=[fl.id],
                                tags=("float_retreat",),
                                meta={"role": role, "mode": "retreat", "gain": gain},
                            )
                        )

            # Option C: 0-planet floating-army neutral re-entry / survival dodge
            if not my_planets and neutral_planets:
                best_neu: Optional[Tuple[float, int, str]] = None
                for np_p in neutral_planets:
                    if np_p.id == cur_tid:
                        continue
                    alt_eta_mid, alt_h_front, _ht, _obs = fleet_calibrated_eta_and_spread(
                        fl, np_p, sim, include_turn=True
                    )
                    alt_eta_edge = max(0.0, alt_eta_mid - alt_h_front)
                    turn_sec = fleet_redirect_turn_time(fl, np_p, sim)
                    turn_cost = par.float_turn_penalty_per_ship_sec * turn_sec * float(fl.ships)
                    alt_own, alt_sh = _project_planet_excluding_fleets(ctx, np_p, alt_eta_mid, {fl.id})
                    if alt_own == 0 and float(fl.ships) > alt_sh:
                        neu_pv = discounted_future_prod(ctx, np_p.production, tau_pv, delay_sec=alt_eta_mid)
                        post_gar = float(fl.ships) - alt_sh
                        margin_f = post_gar / (post_gar + max(0.25, safety_buf * 0.5))
                        alt_val = (
                            margin_f * (neu_pv + par.float_retreat_ship_value * post_gar)
                            - par.float_neutral_cost_weight * alt_sh
                            - par.float_transit_cost_per_ship_sec * float(fl.ships) * alt_eta_mid
                            - turn_cost
                        )
                        mode = "reenter"
                    else:
                        hang_ok = 1.0 - math.exp(-alt_eta_edge / tau_bounce)
                        alt_val = -0.5 * (1.0 - hang_ok) * float(fl.ships) - turn_cost
                        mode = "dodge"
                    if best_neu is None or alt_val > best_neu[0]:
                        best_neu = (alt_val, np_p.id, mode)
                if best_neu is not None:
                    alt_val, dst_id, mode = best_neu
                    gain = alt_val - cur_val
                    if gain > 0.0:
                        actions.append(
                            Action.make_redirect(
                                priority=gain + par.float_redirect_bias,
                                mind=self.name,
                                description=f"float-{mode} fl#{fl.id} ({fl.ships:.0f}s) P{cur_tid}->P{dst_id} (+{gain:.1f})",
                                target_id=dst_id,
                                fleet_ids=[fl.id],
                                tags=("redirect_float",),
                                meta={"role": role, "mode": mode, "gain": gain},
                            )
                        )

        # ------------------------------------------------------------------
        # Pass 2: Coordinated multi-fleet focus-fire redirects (2+ fleets when 1 fleet isn't enough)
        # ------------------------------------------------------------------
        if len(eligible_fleets) >= 2 and enemy_planets:
            for ep in enemy_planets:
                end_own, _end_sh = _project_planet_end_excluding_fleets(ctx, ep, set())
                if end_own == ctx.player:
                    continue
                tl_e = ctx.timelines[ep.id]
                contested_ep = (tl_e.inc_friendly + ctx.extra_inc_my.get(ep.id, 0.0)) > 0.5

                cands: List[Tuple[float, float, Fleet]] = []
                single_captures = False
                for fl in eligible_fleets:
                    if fl.target == ep.id:
                        continue
                    eta_f = fleet_calibrated_eta(fl, ep, sim, include_turn=True)
                    alt_own_1, alt_sh_1 = _project_planet_excluding_fleets(ctx, ep, eta_f, {fl.id})
                    if alt_own_1 != ctx.player and float(fl.ships) > alt_sh_1 + safety_buf * 0.25:
                        single_captures = True
                        break
                    turn_f = fleet_redirect_turn_time(fl, ep, sim)
                    cands.append((eta_f, turn_f, fl))
                # Pass 1 already emits lean single-fleet captures; Pass 2 is strictly for 2+ fleet teamwork!
                if single_captures or len(cands) < 2:
                    continue
                cands.sort(key=lambda item: (item[0], -item[2].ships))

                grp_fls: List[Fleet] = []
                grp_fids: List[int] = []
                grp_ships = 0.0
                grp_turn_cost = 0.0
                max_eta = 0.0
                for eta_f, turn_f, fl in cands:
                    grp_fls.append(fl)
                    grp_fids.append(fl.id)
                    grp_ships += float(fl.ships)
                    grp_turn_cost += par.float_turn_penalty_per_ship_sec * turn_f * float(fl.ships)
                    if eta_f > max_eta:
                        max_eta = eta_f
                    if len(grp_fids) < 2:
                        continue
                    alt_own, alt_sh = _project_planet_excluding_fleets(ctx, ep, max_eta, set(grp_fids))
                    if alt_own == ctx.player:
                        break
                    if grp_ships > alt_sh + safety_buf * 0.25:
                        # Compute joint opportunity cost without double-counting overkill on shared cur_tp
                        by_cur: Dict[int, List[Fleet]] = {}
                        for gf in grp_fls:
                            by_cur.setdefault(gf.target, []).append(gf)
                        grp_cur_val = 0.0
                        for ctid, cfls in by_cur.items():
                            if len(cfls) == 1:
                                grp_cur_val += fleet_cur_val[cfls[0].id]
                            else:
                                ctp = sim.planets.get(ctid)
                                if ctp is not None and ctp.owner == ctx.opp:
                                    cf_ids = {f.id for f in cfls}
                                    c_ships = sum(float(f.ships) for f in cfls)
                                    c_eta = max(fleet_calibrated_eta(f, ctp, sim, include_turn=False) for f in cfls)
                                    co_wo, cs_wo = _project_planet_excluding_fleets(ctx, ctp, c_eta, cf_ids)
                                    eo_wo, _es_wo = _project_planet_end_excluding_fleets(ctx, ctp, cf_ids)
                                    if co_wo != ctx.player and eo_wo != ctx.player and c_ships > cs_wo:
                                        grp_cur_val += _eval_enemy_capture(ctp, c_ships, c_eta, cs_wo, False)
                                    else:
                                        grp_cur_val += sum(fleet_cur_val[f.id] for f in cfls)
                                else:
                                    grp_cur_val += sum(fleet_cur_val[f.id] for f in cfls)

                        grp_alt_val = (
                            _eval_enemy_capture(ep, grp_ships, max_eta, alt_sh, contested_ep) - grp_turn_cost
                        )
                        gain = grp_alt_val - grp_cur_val
                        if gain > 0.0:
                            actions.append(
                                Action.make_redirect(
                                    priority=gain + par.float_redirect_bias,
                                    mind=self.name,
                                    description=f"float-focus ({len(grp_fids)}fl, {grp_ships:.0f}s) -> P{ep.id} (+{gain:.1f})",
                                    target_id=ep.id,
                                    fleet_ids=list(grp_fids),
                                    tags=("redirect_attack", "attack"),
                                    meta={"mode": "focus", "gain": gain},
                                )
                            )
                        break

        return actions


class PassMind(Mind):
    """Anchors the baseline priority floor (default 0.0 ship value) below which moves are rejected."""

    name = "Pass"

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        return [Action.make_pass(priority=0.0, mind=self.name, description="pass")]


# ---------------------------------------------------------------------------
# Grader-Only Minds (NEVER suggest actions; purely adjust priorities via Opinion)
# ---------------------------------------------------------------------------


class RedirectStabilityMind(Mind):
    """Grader-only Mind: soft, exponentially decaying penalty (in seconds) discouraging redirect flip-flopping.

    Replaces hard cooldown lockouts: marginal offensive tweaks get filtered out while
    high-priority responses (e.g., reacting when the enemy redirects!) still break through.
    """

    name = "RedirectStability"

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type != "redirect" or not action.fleet_ids or action.target_id is None:
            return None
        par = ctx.params
        sim = ctx.sim
        tick_dt = max(1e-3, float(sim.tick_dt))
        tau_rec = max(1e-3, float(par.redir_stab_recent_decay_sec))
        tau_bt = max(1e-3, float(par.redir_stab_backtrack_decay_sec))

        total_pen = 0.0
        backtrack_hits = 0
        recent_hits = 0

        for fid in action.fleet_ids:
            hist = ctx.fleet_redir_history.get(fid)
            if hist is None:
                continue
            last_tick, prev_target = hist
            dt_sec = max(0.0, float(sim.tick - last_tick) * tick_dt)

            fl = sim.fleets.get(fid)
            ship_mult = 1.0 + par.redir_stab_ship_scale * (float(fl.ships) if fl is not None else 0.0)

            r_pen = par.redir_stab_recent_penalty * math.exp(-dt_sec / tau_rec)
            if r_pen > 1e-4:
                recent_hits += 1
            b_pen = 0.0
            if action.target_id == prev_target:
                b_pen = par.redir_stab_backtrack_penalty * math.exp(-dt_sec / tau_bt)
                if b_pen > 1e-4:
                    backtrack_hits += 1

            total_pen += (r_pen + b_pen) * ship_mult

        if total_pen > 1e-4:
            tag = "backtrack" if backtrack_hits > 0 else "recent-redir"
            return Opinion(delta=-total_pen, mind=self.name, reason=f"{tag}(n={max(recent_hits, backtrack_hits)})")
        return None


class CenterControlMind(Mind):
    """Grader-only Mind: dual static + dynamic in-play median-centered closeness centrality.

    Combines two outlier-resistant congestion-corrected centrality measures (both expressed
    in flight-time seconds faster than the median planet on the map):
    1. **Static all-planet closeness** (using calibrated ``direct_dist`` weighted by prod).
    2. **Dynamic in-play closeness** (using live ``tunnel_dist`` weighted by owned planets
       plus neutrals smoothly weighted by their payback over ``center_inplay_horizon_sec``).
    Both weights are independently tunable in ``HiveMindParams`` so the optimizer can favor
    static, dynamic, or any blend.
    """

    name = "CenterControl"

    def prepare(self, ctx: HiveContext) -> None:
        ctx.dynamic_closeness_adv.clear()
        sim = ctx.sim
        par = ctx.params
        planets = list(sim.planets.values())
        n = len(planets)
        if n <= 1:
            if n == 1:
                ctx.dynamic_closeness_adv[planets[0].id] = 0.0
            return

        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        horizon = max(1.0, float(par.center_inplay_horizon_sec))

        # Weight owned planets by production; weight neutrals smoothly by how cleanly they pay back by `horizon`.
        weights: Dict[int, float] = {}
        for p in planets:
            if p.owner != 0:
                weights[p.id] = max(10.0, float(p.production))
            else:
                gross = float(p.production) * prod_rate * horizon
                if gross > 1e-6:
                    payback_frac = max(0.0, 1.0 - float(p.ships) / gross)
                    weights[p.id] = float(p.production) * payback_frac
                else:
                    weights[p.id] = 0.0

        total_w = sum(weights.values())
        if total_w <= 1e-6:
            for p in planets:
                ctx.dynamic_closeness_adv[p.id] = 0.0
            return

        mean_dists: Dict[int, float] = {}
        for pi in planets:
            w_other = total_w - weights[pi.id]
            if w_other > 1e-6:
                acc = 0.0
                for pj in planets:
                    if pj.id == pi.id:
                        continue
                    wj = weights[pj.id]
                    if wj > 0.0:
                        acc += wj * ctx.tunnels.dist(pi.id, pj.id)
                mean_dists[pi.id] = acc / w_other
            else:
                mean_dists[pi.id] = 0.0

        med_d = float(median(mean_dists.values()))
        inv_speed = 1.0 / speed
        for pid, md in mean_dists.items():
            ctx.dynamic_closeness_adv[pid] = (med_d - md) * inv_speed

    def _planet_centrality_score(self, pid: int, ctx: HiveContext) -> float:
        par = ctx.params
        speed_scale = float(DEFAULT_FLEET_SPEED) / max(1e-6, float(ctx.sim.fleet_speed))
        s_adv = ctx.tunnels.geom.static_closeness_adv.get(pid, 0.0) * speed_scale
        d_adv = ctx.dynamic_closeness_adv.get(pid, 0.0)
        return par.center_static_scale * s_adv + par.center_dynamic_scale * d_adv

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if (
            action.has_tag("defend")
            or action.has_tag("redir_defend")
            or action.has_tag("float_retreat")
            or action.has_tag("float_feint")
        ):
            return None

        par = ctx.params
        sim = ctx.sim
        tp = sim.planets.get(action.target_id)
        if tp is None:
            return None
        t_score = self._planet_centrality_score(action.target_id, ctx)
        ships = action.planned_ships(sim)
        ship_scale = max(1.0, float(par.center_ship_scale))

        if (
            action.has_tag("expand")
            or action.has_tag("attack")
            or action.has_tag("redirect_attack")
            or action.has_tag("exploit_empty")
            or action.has_tag("evacuate_harass")
            or action.has_tag("evacuate_neutral")
            or action.has_tag("redirect_float")
        ):
            prod_scale = (max(1.0, float(tp.production)) / 100.0) ** float(par.center_prod_weight_exp)
            if tp.owner == 0 or action.has_tag("expand") or ships >= float(tp.ships) + 0.5:
                commit_f = 1.0
            else:
                commit_f = ships / (ships + ship_scale)
            delta = (t_score + par.center_bias) * prod_scale * commit_f
            if abs(delta) > 1e-4:
                s_adv = ctx.tunnels.geom.static_closeness_adv.get(action.target_id, 0.0)
                d_adv = ctx.dynamic_closeness_adv.get(action.target_id, 0.0)
                return Opinion(
                    delta=delta,
                    mind=self.name,
                    reason=f"cent(s={s_adv:+.2f}s,d={d_adv:+.2f}s)",
                )
        elif action.has_tag("feed") and action.send_legs:
            src_score = self._planet_centrality_score(action.send_legs[0].src_id, ctx)
            commit_f = ships / (ships + ship_scale)
            delta = (t_score - src_score) * par.center_feed_shift_scale * commit_f
            if abs(delta) > 1e-4:
                return Opinion(delta=delta, mind=self.name, reason=f"cent-shift={delta:+.1f}")
        return None


class ClusterControlMind(Mind):
    """Grader-only Mind: horizon-T payback cluster control with smooth congestion-corrected falloff.

    Evaluates each planet's local production cluster as a function of two tunable time
    horizons (``T_short``, ``T_long``):
    - Neutrals contribute ``max(0, (prod_j / 50) * max(0, T - d_ij / speed) - ships_j)``
      in exact ship units (expensive neutrals that can't pay back by ``T`` contribute 0
      early and smoothly enter cluster value at longer ``T``).
    - Owned planets contribute ``(prod_j / 50) * T``.
    - Both neighbor cluster value and friendly cluster synergy use smooth physical-distance
      falloff ``(1 + d_direct / scale)^(-exp)`` — no arbitrary hard distance cutoff and no
      outlier-sensitive ``max`` normalization.
    """

    name = "ClusterControl"

    def prepare(self, ctx: HiveContext) -> None:
        ctx.cluster_metrics.clear()
        sim = ctx.sim
        par = ctx.params
        planets = list(sim.planets.values())
        n = len(planets)
        if n <= 1:
            if n == 1:
                ctx.cluster_metrics[planets[0].id] = (0.0, 0.0, 0.0)
            return

        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        c_scale = max(1.0, float(par.cluster_falloff_scale))
        c_exp = max(0.1, float(par.cluster_falloff_exp))
        s_scale = max(1.0, float(par.cluster_synergy_scale))
        s_exp = max(0.1, float(par.cluster_synergy_exp))
        t_short = max(1.0, float(par.cluster_horizon_short_sec))
        t_long = max(t_short, float(par.cluster_horizon_long_sec))

        short_raw: Dict[int, float] = {}
        long_raw: Dict[int, float] = {}
        syn_raw: Dict[int, float] = {}

        for pi in planets:
            sh = 0.0
            lg = 0.0
            sy = 0.0
            for pj in planets:
                if pj.id == pi.id:
                    continue
                d_ij = ctx.tunnels.direct_dist(pi.id, pj.id)
                w = (1.0 + d_ij / c_scale) ** (-c_exp)
                rate_j = float(pj.production) * prod_rate

                if pj.owner == 0:
                    eta = d_ij / speed
                    v_short = max(0.0, rate_j * max(0.0, t_short - eta) - float(pj.ships))
                    v_long = max(0.0, rate_j * max(0.0, t_long - eta) - float(pj.ships))
                else:
                    v_short = rate_j * t_short
                    v_long = rate_j * t_long

                sh += w * v_short
                lg += w * v_long

                if pj.owner == ctx.player:
                    w_syn = (1.0 + d_ij / s_scale) ** (-s_exp)
                    sy += w_syn * rate_j

            short_raw[pi.id] = sh
            long_raw[pi.id] = lg
            syn_raw[pi.id] = sy

        med_short = float(median(short_raw.values()))
        med_long = float(median(long_raw.values()))

        for p in planets:
            pid = p.id
            ctx.cluster_metrics[pid] = (
                short_raw[pid] - med_short,
                long_raw[pid] - med_long,
                syn_raw[pid],
            )

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if not (
            action.has_tag("expand")
            or action.has_tag("attack")
            or action.has_tag("redirect_attack")
            or action.has_tag("exploit_empty")
            or action.has_tag("evacuate_neutral")
            or action.has_tag("redirect_float")
        ):
            return None

        par = ctx.params
        sim = ctx.sim
        tp = sim.planets.get(action.target_id)
        if tp is None:
            return None

        short_adv, long_adv, friendly_syn = ctx.cluster_metrics.get(action.target_id, (0.0, 0.0, 0.0))
        syn_mult = 1.0 if action.has_tag("expand") else float(par.cluster_attack_synergy_mult)
        syn_bonus = par.cluster_synergy_weight * friendly_syn * syn_mult

        ships = action.planned_ships(sim)
        if tp.owner == ctx.opp and ships < float(tp.ships) + 0.5:
            commit_f = ships / (ships + max(1.0, float(par.cluster_ship_scale)))
        else:
            commit_f = 1.0

        delta = (
            par.cluster_short_weight * short_adv
            + par.cluster_long_weight * long_adv
            + syn_bonus
            + par.cluster_bias
        ) * commit_f
        if abs(delta) > 1e-4:
            return Opinion(
                delta=delta,
                mind=self.name,
                reason=f"cluster(T1={short_adv:+.1f}sh,T2={long_adv:+.1f}sh,syn={friendly_syn:.2f}/s)",
            )
        return None


class OvercaptureMind(Mind):
    """Grader-only Mind: tunnel-through & defense-aware wasted-excess grading.

    Excess ships above a target's capture cost are penalized ONLY to the extent they exceed
    productive local capacity on ``tp``:
    1. **Follow-on tunnel demand:** desirable neutrals (positive payback over
       ``overcapture_followon_horizon_sec``) and enemy planets reachable through/behind ``tp``,
       weighted by tunnel alignment (detour decay) and hop ETA.
    2. **Post-capture defense demand:** nearby enemy planets and fleets threatening ``tp``
       (so fortifying or reinforcing a contested front is not penalized as wasted overkill).
    Non-splittable single-fleet redirects onto an unwon target are exempt; all remaining wasted
    excess is penalized smoothly and unboundedly with tunable weights.
    """

    name = "Overcapture"

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        if (
            action.has_tag("defend")
            or action.has_tag("redir_defend")
            or action.has_tag("feed")
            or action.has_tag("redirect_trick")
            or action.has_tag("float_retreat")
            or action.has_tag("float_feint")
            or action.has_tag("minimax_expand")
            or action.has_tag("rush_punish")
            or action.has_tag("tunnel_redirect")
        ):
            return None

        sim = ctx.sim
        par = ctx.params
        tp = sim.planets.get(action.target_id)
        if tp is None or tp.owner == ctx.player:
            return None

        ships = action.planned_ships(sim)
        if ships <= 1e-4:
            return None

        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        excl: Set[int] = set(action.fleet_ids) if action.action_type == "redirect" else set()
        end_own, end_sh = _project_planet_end_excluding_fleets(ctx, tp, excl)
        already_won = end_own == ctx.player

        # Compute action's calibrated arrival ETA and representative origin for tunnel-alignment check
        origin_pid: Optional[int] = None
        origin_fl: Optional[Fleet] = None
        eta_act = 0.0
        if action.action_type == "send" and action.send_legs:
            best_leg = max(action.send_legs, key=lambda lg: lg.desired_ships)
            origin_pid = best_leg.src_id
            eta_act = max(ctx.tunnels.dist(lg.src_id, tp.id) / speed for lg in action.send_legs)
        elif action.action_type == "redirect" and action.fleet_ids:
            fls = [sim.fleets[fid] for fid in action.fleet_ids if fid in sim.fleets]
            if not fls:
                return None
            origin_fl = max(fls, key=lambda f: f.ships)
            eta_act = max(fleet_calibrated_eta(f, tp, sim, include_turn=True) for f in fls)
        else:
            return None

        if not already_won:
            # Single-fleet mid-air redirects onto unwon planets cannot be split; snipes size to enemy leftover
            if (action.action_type == "redirect" and len(action.fleet_ids) == 1) or action.has_tag("snipe"):
                return None
            proj_own, proj_sh = _project_planet_excluding_fleets(ctx, tp, eta_act, excl)
            need = 0.0 if proj_own == ctx.player else max(0.0, proj_sh)
            raw_excess = max(0.0, ships - need)
            if raw_excess <= 1e-4:
                return None
        else:
            raw_excess = ships

        # 1. Desirable follow-on cluster demand reachable through/behind tp
        tau_follow = max(0.25, float(par.overcapture_followon_tau_sec))
        tau_detour = max(0.15, float(par.overcapture_tunnel_detour_tau_sec))
        horizon = max(1.0, float(par.overcapture_followon_horizon_sec))
        eta_src_tp = (
            ctx.tunnels.dist(origin_pid, tp.id) / speed
            if origin_pid is not None
            else (fleet_calibrated_eta(origin_fl, tp, sim, include_turn=True) if origin_fl is not None else eta_act)
        )
        followon_demand = 0.0
        if par.overcapture_followon_credit > 1e-6:
            for q in sim.planets.values():
                if q.id == tp.id or q.owner == ctx.player:
                    continue
                eta_tq = ctx.tunnels.direct_dist(tp.id, q.id) / speed
                if q.owner == 0:
                    net_pb = float(q.production) * prod_rate * max(0.0, horizon - eta_tq) - float(q.ships)
                    if net_pb <= 0.0:
                        continue
                    demand_q = float(q.ships) * math.exp(-eta_tq / tau_follow)
                else:
                    demand_q = (float(q.ships) + float(q.production) * prod_rate * eta_tq) * math.exp(
                        -eta_tq / tau_follow
                    )
                if origin_pid is not None:
                    eta_src_q = ctx.tunnels.dist(origin_pid, q.id) / speed
                elif origin_fl is not None:
                    eta_src_q = fleet_calibrated_eta(origin_fl, q, sim, include_turn=True)
                else:
                    eta_src_q = eta_src_tp + eta_tq
                detour_sec = max(0.0, (eta_src_tp + eta_tq) - eta_src_q)
                align = math.exp(-detour_sec / tau_detour)
                followon_demand += align * demand_q

        # 2. Nearby enemy counter-attack threat on tp (front-holding defense credit)
        en_threat = 0.0
        if par.overcapture_defense_credit > 1e-6:
            tau_def = max(0.25, float(par.overcapture_defense_tau_sec))
            for ep in sim.planets.values():
                if ep.owner == ctx.opp and ep.id != tp.id and ep.ships > 0.0:
                    eta_et = ctx.tunnels.dist(ep.id, tp.id) / speed
                    en_threat += float(ep.ships) * math.exp(-eta_et / tau_def)
            for efl in sim.fleets.values():
                if efl.owner == ctx.opp and efl.ships > 0.0:
                    eta_ft = fleet_calibrated_eta(efl, tp, sim, include_turn=sim.allow_redirect)
                    en_threat += float(efl.ships) * math.exp(-eta_ft / tau_def)

        useful_cap = (
            par.overcapture_followon_credit * followon_demand
            + par.overcapture_defense_credit * en_threat
        )

        if already_won:
            rem_useful = max(0.0, useful_cap - end_sh)
            wasted = max(0.0, ships - rem_useful)
            if wasted > 1e-4:
                pen = -par.overcapture_already_won_penalty * wasted
                if pen < -1e-4:
                    return Opinion(
                        delta=pen,
                        mind=self.name,
                        reason=f"already-won wasted +{wasted:.1f} (useful={rem_useful:.0f})",
                    )
        else:
            wasted = max(0.0, raw_excess - useful_cap)
            over_buf = max(0.0, wasted - par.overcapture_excess_threshold)
            if over_buf > 1e-4:
                rate = par.overcapture_excess_penalty if tp.owner == 0 else par.overcapture_enemy_excess_penalty
                pen = -rate * over_buf
                if pen < -1e-4:
                    return Opinion(
                        delta=pen,
                        mind=self.name,
                        reason=f"overcap wasted +{over_buf:.1f} (useful={useful_cap:.0f})",
                    )
        return None


class DefendRushMind(Mind):
    """Grader-only Mind: smooth empire-wide rush detection & anti-overexpansion grading.

    Evaluates enemy all-in commitment across ALL enemy fleets (no minimum-fleet-ship blind spot)
    and grades non-snipe expansions by their unrecovered net ship drain over the rush horizon,
    amplified when expanding puts our total ships behind the enemy or when we already lead in
    production, while relieving the penalty on cheap/large contested middle planets that the
    rushing enemy could otherwise grab to catch up!
    """

    name = "DefendRush"

    def prepare(self, ctx: HiveContext) -> None:
        sim = ctx.sim
        par = ctx.params
        en_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0]
        en_float = sum(float(fl.ships) for fl in en_fleets)
        ctx.enemy_floating_ships = en_float
        en_total = max(1.0, ctx.en_total_ships)
        ctx.enemy_float_ratio = en_float / en_total

        scale_sh = max(1.0, float(par.defend_rush_fleet_scale_ships))
        float_threat = 0.0
        if sim.allow_redirect and en_float > 0.0:
            base = max(0.0, min(0.95, float(par.defend_rush_float_baseline)))
            excess = max(0.0, ctx.enemy_float_ratio - base)
            float_threat = min(1.0, (excess / max(0.05, 1.0 - base)) * (en_float / (en_float + scale_sh)))

        inc_on_me = sum(
            ctx.timelines[p.id].inc_enemy for p in sim.planets.values() if p.owner == ctx.player
        )
        inc_denom = max(1.0, ctx.my_total_ships * max(0.1, float(par.defend_rush_inc_ratio_scale)))
        inc_threat = min(1.0, (inc_on_me / inc_denom) * (inc_on_me / (inc_on_me + scale_sh)))

        ctx.rush_threat_level = max(0.0, min(1.0, max(float_threat, inc_threat)))

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        par = ctx.params
        sim = ctx.sim
        t = ctx.rush_threat_level
        if action.action_type == "pass" or t <= 1e-4:
            return None

        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        speed = max(1e-6, float(sim.fleet_speed))

        # 1. Smooth anti-overexpansion penalty (in ship units) with contested mid catch-up relief
        if action.has_tag("expand") and not action.has_tag("snipe") and not action.has_tag("expand_stalemate"):
            cost = float(action.meta.get("neutral_cost", action.planned_ships(sim)))
            tp = sim.planets.get(action.target_id) if action.target_id is not None else None
            tp_prod = float(tp.production) if tp is not None else 0.0
            # Cap credited payback horizon by actual enemy contact time (don't credit 4.6s of
            # future neutral production when an enemy floating army is < 1s away!).
            payback_h = max(0.0, float(par.defend_rush_payback_horizon_sec))
            if tp is not None and tp.owner == 0:
                t_cap_est = float(action.meta.get("t_cap", 0.0))
                t_en_contact = payback_h + t_cap_est
                en_ps_r = [p for p in sim.planets.values() if p.owner == ctx.opp]
                if en_ps_r:
                    t_en_contact = min(t_en_contact, min(ctx.tunnels.dist(ep.id, tp.id) for ep in en_ps_r) / speed)
                if sim.allow_redirect:
                    for fl in sim.fleets.values():
                        if fl.owner == ctx.opp and fl.ships >= 5.0:
                            fl_eta = fleet_calibrated_eta(fl, tp, sim, include_turn=True)
                            if fl_eta < t_en_contact:
                                t_en_contact = fl_eta
                payback_h = min(payback_h, max(0.0, t_en_contact - t_cap_est))
            rush_drain = max(0.0, cost - tp_prod * prod_rate * payback_h)
            if rush_drain > 1e-4:
                post_deficit = max(0.0, ctx.en_total_ships - (ctx.my_total_ships - cost))
                ship_exposure = post_deficit / max(10.0, ctx.en_total_ships)

                prod_adv = (ctx.my_total_prod - ctx.en_total_prod) / max(1.0, ctx.my_total_prod + ctx.en_total_prod)
                prod_mult = max(0.25, 1.0 + par.defend_rush_prod_lead_slope * prod_adv)

                # Exception: do NOT hand cheap/large contested middle planets to a rushing enemy
                # when production is close/behind; if we ALREADY hold a strong production lead,
                # forcing the enemy to spend ships on mid neutrals helps us rather than hurts us!
                contest_discount = 1.0
                relief_scale = max(0.0, 1.0 - 4.0 * max(0.0, prod_adv))
                if tp is not None and tp.owner == 0 and par.defend_rush_mid_contest_relief * relief_scale > 1e-6:
                    my_ps = [p for p in sim.planets.values() if p.owner == ctx.player]
                    en_ps = [p for p in sim.planets.values() if p.owner == ctx.opp]
                    if my_ps and en_ps:
                        d_my = min(ctx.tunnels.direct_dist(p.id, tp.id) for p in my_ps)
                        d_en = min(ctx.tunnels.direct_dist(ep.id, tp.id) for ep in en_ps)
                        en_access = math.exp(
                            -max(0.0, d_en - d_my) / max(10.0, speed * max(0.25, par.defend_rush_contest_tau_sec))
                        )
                        eff_ratio = (tp_prod * prod_rate) / max(1.0, float(tp.ships))
                        contest_discount = 1.0 / (
                            1.0 + par.defend_rush_mid_contest_relief * relief_scale * en_access * eff_ratio * 10.0
                        )

                pen = (
                    -t
                    * rush_drain
                    * (par.defend_rush_cost_penalty + par.defend_rush_deficit_scale * ship_exposure)
                    * prod_mult
                    * contest_discount
                )
                if pen < -1e-4:
                    return Opinion(delta=pen, mind=self.name, reason=f"rush={t:.2f},drain={rush_drain:.1f}")

        # 1b. Surgical home-abandonment guard on distant cross-map offensive launches under rush:
        #     allows normal harassers and small cleanup strikes freely, while preventing emptying
        #     home below 60% of the enemy's rushing fleet mass on long-range (>2.5s) sends!
        if (
            action.action_type == "send"
            and action.target_id is not None
            and (
                action.has_tag("attack")
                or action.has_tag("pressure_attack")
                or action.has_tag("harass_launch")
            )
            and not action.has_tag("defend")
            and not action.has_tag("evacuate")
            and not action.has_tag("rush_punish")
        ):
            tp = sim.planets.get(action.target_id)
            if tp is not None and tp.owner == ctx.opp and action.send_legs:
                w_sum = 0.0
                eta_sum = 0.0
                for lg in action.send_legs:
                    w = max(0.0, float(lg.desired_ships))
                    if w > 0.0 and lg.src_id in sim.planets:
                        w_sum += w
                        eta_sum += w * (ctx.tunnels.dist_for_ships(lg.src_id, tp.id, w) / speed)
                if w_sum >= 1.0:
                    eta_att = eta_sum / w_sum
                    dist_factor = min(1.0, max(0.0, (eta_att - 2.5) / 3.0))
                    if dist_factor > 1e-4:
                        my_ids = {p.id for p in sim.planets.values() if p.owner == ctx.player}
                        home_ships = sum(ctx.live_ships.get(pid, 0.0) for pid in my_ids) + sum(
                            float(fl.ships)
                            for fl in sim.fleets.values()
                            if fl.owner == ctx.player and fl.target in my_ids
                        )
                        inc_en_home = sum(ctx.timelines[pid].inc_enemy for pid in my_ids if pid in ctx.timelines)
                        en_rush = max(ctx.enemy_floating_ships, inc_en_home)
                        home_need = 0.60 * en_rush
                        post_home = home_ships - w_sum
                        home_def = max(0.0, home_need - post_home)
                        caused_def = min(w_sum, home_def)
                        if caused_def > 1e-4 and en_rush > 1e-4:
                            def_ratio = home_def / max(10.0, en_rush)
                            pen = (
                                -t
                                * dist_factor
                                * caused_def
                                * (par.defend_rush_cost_penalty + par.defend_rush_deficit_scale * def_ratio)
                            )
                            if pen < -1e-4:
                                return Opinion(
                                    delta=pen,
                                    mind=self.name,
                                    reason=f"rush-home-floor(t={t:.2f},eta={eta_att:.1f}s,def={caused_def:.1f})",
                                )

        # 2. Tunable PV-scaled urgency boost for defending our planets under an enemy rush
        if (
            (action.has_tag("defend") or action.has_tag("redir_defend"))
            and action.target_id is not None
            and par.defend_rush_defend_pv_scale > 1e-6
        ):
            tp = sim.planets.get(action.target_id)
            if tp is not None and tp.owner == ctx.player:
                pv = _planet_defense_value(ctx, tp, delay_sec=0.0, saved_garrison=ctx.live_ships.get(tp.id, 0.0))
                bonus = par.defend_rush_defend_pv_scale * t * pv
                if bonus > 1e-4:
                    return Opinion(delta=bonus, mind=self.name, reason=f"anti-rush defense (t={t:.2f})")

        return None


class PressureMind(Mind):
    """Grader-only Mind: front pressure + symmetric enemy tie-down / harass-vs-land grading.

    Runs the same spatial cluster-falloff algorithm as ``FloatDefenseMind`` from the
    enemy's perspective to estimate how many enemy ships each of our fleets ties down:
    - Rewards attacks/redirects threatening dense enemy clusters (high tie-down leverage).
    - Penalizes landing a high-tie-down harassing fleet onto a weak/non-threatening target
      when the capture payback over ``pressure_harass_hold_horizon_sec`` is smaller than
      the positional value of keeping enemy ships pinned!
    """

    name = "Pressure"

    def prepare(self, ctx: HiveContext) -> None:
        ctx.fleet_enemy_tiedown.clear()
        sim = ctx.sim
        par = ctx.params
        if not sim.allow_redirect or par.pressure_tiedown_value_per_ship <= 1e-6:
            return
        my_fleets = [fl for fl in sim.fleets.values() if fl.owner == ctx.player and fl.ships > 0.0]
        if not my_fleets:
            return
        en_cover = compute_cluster_tie_down(
            sim,
            defender_owner=ctx.opp,
            attacker_fleets=my_fleets,
            budget_mult=par.pressure_tiedown_coverage,
            threat_tau_sec=par.redir_def_threat_tau_sec,
            reaction_sec=par.redir_def_reaction_sec,
            edge_frac=par.redir_def_edge_frac,
            edge_buffer_ships=par.redir_def_edge_buffer_ships,
            prod_credit=par.pressure_tiedown_prod_credit,
            neighbor_credit=par.redir_def_neighbor_credit,
            idle_fleet_credit=par.redir_def_idle_fleet_credit,
            busy_fleet_credit=par.redir_def_busy_fleet_credit,
            direct_target_mult=par.redir_def_direct_target_mult,
            urgency_tau_sec=par.redir_def_urgency_tau_sec,
            prod_discount_tau_sec=par.defend_prod_discount_tau_sec,
            tunnels=ctx.tunnels,
        )
        ctx.fleet_enemy_tiedown.update(en_cover.tied_down_by_fleet)

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        if action.action_type == "pass" or action.target_id is None:
            return None
        par = ctx.params
        sim = ctx.sim
        tp = sim.planets.get(action.target_id)
        if tp is None:
            return None

        speed = max(1e-6, float(sim.fleet_speed))
        prod_rate = 1.0 / float(PRODUCTION_DIVISOR)
        ships = action.planned_ships(sim)
        commit_f = ships / (ships + max(1.0, float(par.pressure_ship_scale)))

        # Ship-weighted arrival ETA to target (s): distant cross-map launches cannot
        # immediately pin/pressure an enemy cluster the way close front/floating fleets do.
        eta_sec = 0.0
        if action.action_type == "send" and action.send_legs:
            w_sum = 0.0
            eta_sum = 0.0
            for lg in action.send_legs:
                w = max(0.0, float(lg.desired_ships))
                if w > 0.0 and lg.src_id in sim.planets:
                    w_sum += w
                    eta_sum += w * (ctx.tunnels.dist_for_ships(lg.src_id, tp.id, w) / speed)
            if w_sum > 0.0:
                eta_sec = eta_sum / w_sum
        elif action.action_type == "redirect" and action.fleet_ids:
            w_sum = 0.0
            eta_sum = 0.0
            for fid in action.fleet_ids:
                fl = sim.fleets.get(fid)
                if fl is not None and fl.ships > 0.0:
                    w = float(fl.ships)
                    w_sum += w
                    eta_sum += w * fleet_calibrated_eta(fl, tp, sim, include_turn=True)
            if w_sum > 0.0:
                eta_sec = eta_sum / w_sum
        tau_eta = max(0.5, float(par.pressure_eta_tau_sec))
        eta_decay = math.exp(-eta_sec / tau_eta)

        bonus = 0.0
        reasons: List[str] = []

        # 1. Commitment-scaled front pressure & smooth multi-front leverage on enemy targets
        if (action.has_tag("attack") or action.has_tag("redirect_attack")) and tp.owner == ctx.opp:
            if tp.id in ctx.enemy_front_ids:
                front_b = eta_decay * commit_f * (
                    par.pressure_enemy_front_bonus + par.pressure_front_prod_weight * float(tp.production) * prod_rate
                )
                if front_b > 1e-4:
                    bonus += front_b
                    reasons.append("enemy front")
            my_fronts = [
                sim.planets[pid]
                for pid in ctx.front_ids
                if pid in sim.planets and sim.planets[pid].owner == ctx.player
            ]
            if len(my_fronts) >= 2:
                tau_mf = max(0.25, float(par.pressure_multi_front_tau_sec))
                eff_fronts = sum(
                    math.exp(-(ctx.tunnels.dist(fp.id, tp.id) / speed) / tau_mf) for fp in my_fronts
                )
                extra_fronts = max(0.0, eff_fronts - 1.0)
                mf_b = commit_f * par.pressure_multi_front_bonus * extra_fronts
                if mf_b > 1e-4:
                    bonus += mf_b
                    reasons.append(f"multi-front({eff_fronts:.1f})")

        # 2. Symmetric enemy tie-down & PV harass-vs-land trade-off (Redirects-ON, unbounded & smooth)
        if sim.allow_redirect and par.pressure_tiedown_value_per_ship > 1e-6:
            if tp.owner == ctx.opp and (
                action.has_tag("attack")
                or action.has_tag("redirect_attack")
                or action.has_tag("evacuate_harass")
                or action.has_tag("float_feint")
            ):
                scale = max(1.0, float(par.pressure_tiedown_falloff_scale))
                exp = float(par.pressure_tiedown_falloff_exp)
                en_near_ships = 0.0
                for ep in sim.planets.values():
                    if ep.owner == ctx.opp:
                        d = ctx.tunnels.raw_dist(tp.id, ep.id)
                        en_near_ships += float(ep.ships) * ((1.0 + d / scale) ** (-exp))
                est_tiedown = min(ships * par.pressure_tiedown_coverage, en_near_ships)
                td_bonus = eta_decay * est_tiedown * par.pressure_tiedown_value_per_ship
                if td_bonus > 1e-4:
                    bonus += td_bonus
                    reasons.append(f"ties-down~{est_tiedown:.0f}s")

            # Opportunity cost of pulling a currently pinning fleet off enemy territory
            if (
                action.action_type == "redirect"
                and not action.has_tag("defend")
                and not action.has_tag("redir_defend")
                and not action.has_tag("redirect_trick")
                and not action.has_tag("tunnel_redirect")
            ):
                cur_tied = sum(ctx.fleet_enemy_tiedown.get(fid, 0.0) for fid in action.fleet_ids)
                if cur_tied > 1e-4 and tp.owner != ctx.opp:
                    harass_val = cur_tied * par.pressure_tiedown_value_per_ship
                    if tp.owner == 0:
                        etas = [
                            fleet_calibrated_eta(sim.fleets[fid], tp, sim, include_turn=True)
                            for fid in action.fleet_ids
                            if fid in sim.fleets
                        ]
                        eta_tp = max(etas) if etas else 0.0
                        tau_pv = max(0.5, float(par.attack_prod_discount_tau_sec))
                        hold_h = max(0.1, float(par.pressure_harass_hold_horizon_sec))
                        pv_win = discounted_future_prod(ctx, tp.production, tau_pv, delay_sec=eta_tp) - discounted_future_prod(
                            ctx, tp.production, tau_pv, delay_sec=eta_tp + hold_h
                        )
                        payback = pv_win - float(tp.ships)
                        if payback < harass_val:
                            bonus -= harass_val - max(0.0, payback)
                            reasons.append(f"gives-up harass({cur_tied:.0f}s)")
                    else:
                        bonus -= harass_val
                        reasons.append(f"releases pinned({cur_tied:.0f}s)")

        if abs(bonus) > 1e-4:
            return Opinion(delta=bonus, mind=self.name, reason=", ".join(reasons))
        return None
