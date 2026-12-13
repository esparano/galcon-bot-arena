"""Core Propose + Grade primitives for HiveMind v2.

HiveMind's decision loop follows a unified multi-mind architecture:
- Every ``Mind`` may optionally ``prepare(ctx)`` per-tick shared state/reservations,
  ``suggest_actions(ctx)`` candidate ``Action``s, and/or ``grade_action(action, ctx)``
  by returning an ``Opinion(delta, mind, reason)`` adjusting an action's priority.
- Proposer-only minds only implement ``suggest_actions``.
- Grader-only minds (e.g., ``CenterControlMind``, ``ClusterControlMind``,
  ``OvercaptureMind``, ``DefendRushMind``, ``PressureMind``) only implement
  ``grade_action`` (and optionally ``prepare``).
- Hybrid minds (e.g., ``DefendMind``, ``ExpandMind``, ``AttackMind``,
  ``FeedFrontMind``, ``ExploitEmptyMind``) do both.
- Priority is calibrated roughly in ship-value units; ``PassMind`` anchors 0.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import Fleet, GalconSim, Order, RedirOrder, SendOrder

from .future import FullAttackResult, PlanetTimeline, ShipReservations, simulate_full_attack
from .params import GameFeatures, HiveMindParams, MindWeights
from .tunnels import MapTunnels, TunnelCache, fleet_calibrated_eta

ActionType = Literal["send", "redirect", "pass"]
MergeMode = Literal["none", "cap", "max", "sum"]


def resolve_merge_mode(m1: MergeMode, m2: MergeMode) -> MergeMode:
    """Resolve two consolidation policies; most restrictive wins (none > cap > max > sum)."""
    if m1 == "none" or m2 == "none":
        return "none"
    if m1 == "cap" or m2 == "cap":
        return "cap"
    if m1 == "max" or m2 == "max":
        return "max"
    return "sum"


def ships_for_send_percent(planet_ships: float, pct: int) -> float:
    """Exact Galcon round-half-up ship count launched from ``planet_ships`` at ``pct`` (5..100)."""
    if planet_ships < 1.0 - 1e-9 or pct < 5:
        return 0.0
    p_clamped = max(5, min(100, int(pct)))
    return min(float(planet_ships), float(int(math.floor(float(planet_ships) * (p_clamped / 100.0) + 0.5))))


def exact_send_percent(
    planet_ships: float,
    desired_ships: float,
    reserved_ships: float = 0.0,
) -> Tuple[int, float]:
    """Return ``(percent, actual_ships_sent)`` in 5% increments (5..100) matching Galcon 2's round-half-up send rule."""
    avail = max(0.0, float(planet_ships) - max(0.0, float(reserved_ships)))
    if planet_ships < 1.0 - 1e-9 or avail < 1.0 - 1e-9 or desired_ships < 1.0 - 1e-9:
        return 0, 0.0
    target = min(avail, float(desired_ships))
    if target < 1.0 - 1e-9:
        return 0, 0.0

    raw_pct = int(math.ceil((target / float(planet_ships)) * 100.0))
    pct = max(5, min(100, ((raw_pct + 4) // 5) * 5))

    def _sent(p_val: int) -> float:
        return ships_for_send_percent(planet_ships, p_val)

    sent = _sent(pct)
    while pct > 5 and _sent(pct - 5) >= target - 1e-6:
        pct -= 5
        sent = _sent(pct)
    while pct < 100 and sent < target - 1e-6 and _sent(pct + 5) <= avail + 1e-6:
        pct += 5
        sent = _sent(pct)
    while pct >= 5 and sent > avail + 1e-6:
        pct -= 5
        sent = _sent(pct) if pct >= 5 else 0.0
    if pct < 5 or sent < 1.0 - 1e-9 or sent > avail + 1e-6:
        return 0, 0.0
    return pct, sent


@dataclass(frozen=True)
class Opinion:
    """A priority adjustment contributed by a grading Mind."""

    delta: float
    mind: str
    reason: str


@dataclass(frozen=True)
class Plan:
    """Optional commitment attached to an Action (e.g., planned neutral capture)."""

    mind: str
    kind: str
    target_id: int
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SendLeg:
    """One source planet's contribution inside a ``send`` Action."""

    src_id: int
    desired_ships: float
    use_tunnel: bool = True
    respect_reservations: bool = True
    tap_soft_reserves: bool = False


@dataclass
class Action:
    """A candidate tactical decision proposed by a Mind and graded by all other Minds."""

    action_type: ActionType
    mind_name: str
    initial_priority: float
    description: str
    target_id: Optional[int] = None
    send_legs: Tuple[SendLeg, ...] = ()
    fleet_ids: Tuple[int, ...] = ()
    plans: Tuple[Plan, ...] = ()
    tags: Tuple[str, ...] = ()
    opinions: List[Opinion] = field(default_factory=list)
    # Optional metadata for graders/re-validation (e.g., capture distance, defense deficit)
    meta: Dict[str, Any] = field(default_factory=dict)
    # Optional callback invoked by HiveMindBot ONLY after this Action wins grading and executes
    on_executed: Optional[Callable[["HiveContext"], None]] = field(default=None, repr=False, compare=False)
    # Universal move-consolidation policy for send actions sharing the same first-hop target_id
    ship_merge: MergeMode = "none"
    prio_merge: MergeMode = "none"
    combine_only: bool = False
    source_minds: Tuple[str, ...] = ()

    @classmethod
    def make_send(
        cls,
        *,
        priority: float,
        mind: str,
        description: str,
        target_id: int,
        legs: Sequence[SendLeg],
        plans: Sequence[Plan] = (),
        tags: Sequence[str] = (),
        meta: Optional[Dict[str, Any]] = None,
        on_executed: Optional[Callable[["HiveContext"], None]] = None,
        ship_merge: MergeMode = "none",
        prio_merge: MergeMode = "none",
        combine_only: bool = False,
        source_minds: Sequence[str] = (),
    ) -> "Action":
        return cls(
            action_type="send",
            mind_name=mind,
            initial_priority=float(priority),
            description=description,
            target_id=int(target_id),
            send_legs=tuple(legs),
            plans=tuple(plans),
            tags=tuple(tags),
            meta=dict(meta) if meta else {},
            on_executed=on_executed,
            ship_merge=ship_merge,
            prio_merge=prio_merge,
            combine_only=bool(combine_only),
            source_minds=tuple(source_minds),
        )

    @classmethod
    def make_redirect(
        cls,
        *,
        priority: float,
        mind: str,
        description: str,
        target_id: int,
        fleet_ids: Sequence[int],
        plans: Sequence[Plan] = (),
        tags: Sequence[str] = (),
        meta: Optional[Dict[str, Any]] = None,
        on_executed: Optional[Callable[["HiveContext"], None]] = None,
    ) -> "Action":
        return cls(
            action_type="redirect",
            mind_name=mind,
            initial_priority=float(priority),
            description=description,
            target_id=int(target_id),
            fleet_ids=tuple(int(fid) for fid in fleet_ids),
            plans=tuple(plans),
            tags=tuple(tags),
            meta=dict(meta) if meta else {},
            on_executed=on_executed,
        )

    @classmethod
    def make_pass(
        cls,
        *,
        priority: float = 0.0,
        mind: str = "Pass",
        description: str = "hold",
    ) -> "Action":
        return cls(
            action_type="pass",
            mind_name=mind,
            initial_priority=float(priority),
            description=description,
            tags=("pass",),
        )

    def add_opinion(self, opinion: Opinion) -> None:
        if abs(opinion.delta) > 1e-6:
            self.opinions.append(opinion)

    def overall_priority(self) -> float:
        return self.initial_priority + sum(op.delta for op in self.opinions)

    def has_tag(self, tag: str) -> bool:
        return tag in self.tags

    def contributing_minds(self) -> Tuple[str, ...]:
        """All minds that contributed to this Action (single mind or consolidated minds)."""
        return self.source_minds if self.source_minds else (self.mind_name,)

    def source_planet_ids(self) -> Tuple[int, ...]:
        return tuple(leg.src_id for leg in self.send_legs)

    def planned_ships(self, sim: GalconSim) -> float:
        if self.action_type == "send":
            return sum(leg.desired_ships for leg in self.send_legs)
        if self.action_type == "redirect":
            total = 0.0
            for fid in self.fleet_ids:
                fl = sim.fleets.get(fid)
                if fl is not None:
                    total += float(fl.ships)
            return total
        return 0.0

    def summary(self) -> str:
        ops = ", ".join(f"{o.mind}:{o.delta:+.1f}({o.reason})" for o in self.opinions)
        op_str = f" [{ops}]" if ops else ""
        return (
            f"{self.mind_name}(p0={self.initial_priority:.1f}, p={self.overall_priority():.1f}) "
            f"{self.action_type}->P{self.target_id} {self.description}{op_str}"
        )


@dataclass
class DecisionTrace:
    """Optional diagnostic record of one tick's Propose + Consolidate + Grade deliberation."""

    tick: int
    player: int
    candidates: List[Action]
    chosen: List[Action]
    orders: List[Order]
    features: Optional[GameFeatures] = None
    mind_weights: Dict[str, MindWeights] = field(default_factory=dict)
    # Per-round ranked candidates & winning Action: [(ranked_candidates, chosen_or_none), ...]
    rounds: List[Tuple[List[Action], Optional[Action]]] = field(default_factory=list)


@dataclass
class HiveContext:
    """Shared mutable per-tick planning state passed across HiveMind's Minds."""

    sim: GalconSim
    player: int
    opp: int
    tunnels: MapTunnels
    timelines: Dict[int, PlanetTimeline]
    params: HiveMindParams = field(default_factory=HiveMindParams)
    reservations: ShipReservations = field(default_factory=ShipReservations)
    live_ships: Dict[int, float] = field(default_factory=dict)
    extra_inc_my: Dict[int, float] = field(default_factory=dict)
    pending_sends: List[Tuple[int, int, float]] = field(default_factory=list)  # (src_id, dst_id, ships)
    orders: List[Order] = field(default_factory=list)
    acted_minds: Set[str] = field(default_factory=set)
    redirected_fleets: Set[int] = field(default_factory=set)
    planned_captures: Dict[int, float] = field(default_factory=dict)  # neutral_id -> capture_dist
    front_ids: Set[int] = field(default_factory=set)
    enemy_front_ids: Set[int] = field(default_factory=set)
    defended_need_remaining: Dict[int, float] = field(default_factory=dict)
    jit_defended_ids: Set[int] = field(default_factory=set)
    defend_queued_ids: Set[int] = field(default_factory=set)
    threatened_ids: Set[int] = field(default_factory=set)
    # Full ideal explicit defense reserve per planet (before soft-reserve discount), used by DefendMind grading
    defend_desired_reserved: Dict[int, float] = field(default_factory=dict)
    # Same-tick already-queued reinforcements with calibrated arrival ETAs: dst_id -> [(eta, ships), ...]
    extra_defend_waves: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)
    # FloatDefenseMind cluster-cover accounting (planet_id -> reserved / uncovered deficit / target / eta)
    redir_def_reserved: Dict[int, float] = field(default_factory=dict)
    redir_def_deficit: Dict[int, float] = field(default_factory=dict)
    redir_def_target: Dict[int, float] = field(default_factory=dict)
    redir_def_eta: Dict[int, float] = field(default_factory=dict)
    # SnipeMind ambush accounting: neutral_id -> (enemy_cap_eta, enemy_leftover); planet_id -> soft reserved / value
    snipe_targets: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    snipe_reserved: Dict[int, float] = field(default_factory=dict)
    snipe_reserve_value: Dict[int, float] = field(default_factory=dict)
    # ExpandMind soft contracting-circle staging reserves: planet_id -> soft reserved / expected neutral net PV
    expand_staging_reserved: Dict[int, float] = field(default_factory=dict)
    expand_staging_value: Dict[int, float] = field(default_factory=dict)
    expand_busy_until: Dict[int, float] = field(default_factory=dict)
    expand_relayed_targets: Set[int] = field(default_factory=set)
    # SurrenderMind flag: when True, all planets pass, Evacuate/Float disable, and fleets crash cleanly
    surrender_active: bool = False
    # Symmetric PressureMind enemy tie-down accounting (friendly fleet_id -> enemy ships tied down)
    fleet_enemy_tiedown: Dict[int, float] = field(default_factory=dict)
    # CenterControlMind dynamic in-play closeness advantage (planet_id -> seconds faster than median)
    dynamic_closeness_adv: Dict[int, float] = field(default_factory=dict)
    # ClusterControlMind horizon-T cluster metrics (planet_id -> (short_adv, long_adv, friendly_syn))
    cluster_metrics: Dict[int, Tuple[float, float, float]] = field(default_factory=dict)
    forward_targets: Dict[int, int] = field(default_factory=dict)
    front_weights: Dict[int, float] = field(default_factory=dict)
    rush_threat_level: float = 0.0  # 0..1 enemy rush / floating deathball danger
    enemy_floating_ships: float = 0.0
    enemy_float_ratio: float = 0.0
    my_total_ships: float = 0.0
    en_total_ships: float = 0.0
    my_total_prod: float = 0.0
    en_total_prod: float = 0.0
    # Persistent per-fleet redirect history: fleet_id -> (last_redir_tick, prev_target_id)
    fleet_redir_history: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    features: Optional[GameFeatures] = None
    mind_weights: Dict[str, MindWeights] = field(default_factory=dict)
    full_attack_cache: Dict[int, FullAttackResult] = field(default_factory=dict)
    expand_state_cache: Dict[Any, Any] = field(default_factory=dict)
    my_tunnels: Optional[MapTunnels] = None
    en_tunnels: Optional[MapTunnels] = None
    tunnel_cache: Optional[TunnelCache] = None

    def available_ships(self, planet_id: int) -> float:
        cur = self.live_ships.get(planet_id, 0.0)
        res = self.reservations.get(planet_id)
        return max(0.0, cur - res)

    def soft_reserved(self, planet_id: int) -> float:
        """Total advisory soft+hard reservation desired on ``planet_id`` across defense, ambush & staging Minds."""
        return max(
            self.reservations.get(planet_id),
            self.defend_desired_reserved.get(planet_id, 0.0),
            self.redir_def_reserved.get(planet_id, 0.0),
            self.snipe_reserved.get(planet_id, 0.0),
            self.expand_staging_reserved.get(planet_id, 0.0),
        )

    def surplus_ships(self, planet_id: int) -> float:
        """Zero-risk surplus ships above both hard and advisory soft defense reserves."""
        cur = self.live_ships.get(planet_id, 0.0)
        return max(0.0, cur - self.soft_reserved(planet_id))

    def available_ships_for_defense(self, planet_id: int) -> float:
        """Ships available to defend a real threat, tapping speculative ``FloatDefense`` soft cover."""
        cur = self.live_ships.get(planet_id, 0.0)
        soft = self.redir_def_reserved.get(planet_id, 0.0)
        hard_res = max(0.0, self.reservations.get(planet_id) - soft)
        return max(0.0, cur - hard_res)

    def planned_tunnel_cap_etas(self) -> Dict[int, float]:
        """Return ``{pid: capture_eta_sec}`` for owned planets and planned-capture neutrals.

        Owned planets carry ``0.0``; neutral planets that are projected to flip to ``self.player``
        and stay friendly (via in-flight fleets or same-tick ``planned_captures``) carry their
        earliest stable friendly ownership ETA in seconds.
        """
        speed = max(1e-6, float(self.sim.fleet_speed))
        out: Dict[int, float] = {}
        for pid, p in self.sim.planets.items():
            if p.owner == self.player:
                out[pid] = 0.0
            elif p.owner == 0:
                cap_eta = float("inf")
                tl = self.timelines.get(pid)
                if tl is not None and tl.final_owner == self.player and math.isfinite(tl.friendly_stable_eta):
                    cap_eta = tl.friendly_stable_eta
                if pid in self.planned_captures:
                    pc_eta = float(self.planned_captures[pid]) / speed
                    if pc_eta < cap_eta:
                        cap_eta = pc_eta
                if math.isfinite(cap_eta):
                    out[pid] = cap_eta
        return out

    def get_planned_tunnels(self) -> MapTunnels:
        """Return a cached ``MapTunnels`` snapshot including owned + planned-capture neutrals."""
        cap_etas = self.planned_tunnel_cap_etas()
        extra = [pid for pid in sorted(cap_etas) if not self.tunnels.is_tunnelable(pid)]
        if not extra:
            return self.tunnels
        if self.tunnel_cache is not None:
            t_view = self.tunnels
            for pid in extra:
                t_view = self.tunnel_cache.with_planet(t_view, pid)
            return t_view
        t_view = self.tunnels.copy()
        for pid in extra:
            t_view.set_tunnelable(pid)
        return t_view

    def resolve_tunnel_hop(self, src_id: int, dst_id: int, ships: float) -> int:
        """Resolve the first tunnel hop from ``src_id`` toward ``dst_id``.

        Allows tunneling through owned planets AND planned-capture neutrals whenever our send
        arrives strictly after the neutral's capture ETA (so we are never the first fleet to hit
        an uncaptured neutral) and routing via that hop reduces effective calibrated distance
        (including obstacle split-cloud tail when a blocking planet sits dead-center in the corridor).
        """
        if src_id == dst_id:
            return dst_id
        cap_etas = self.planned_tunnel_cap_etas()
        t_plan = self.get_planned_tunnels()
        speed = max(1e-6, float(self.sim.fleet_speed))
        tick_dt = max(0.0, float(self.sim.tick_dt))
        s_amt = max(1.0, float(ships))

        def _is_hop_ready(hid: int) -> bool:
            hp = self.sim.planets.get(hid)
            if hp is None:
                return False
            if hp.owner == self.player:
                return True
            if hp.owner == 0 and hid in cap_etas:
                arr_eta = t_plan.direct_dist_for_ships(src_id, hid, s_amt) / speed
                return arr_eta > cap_etas[hid] + tick_dt
            return False

        hop = t_plan.alias_id(src_id, dst_id)
        if hop != src_id and hop != dst_id and _is_hop_ready(hop):
            hp = self.sim.planets.get(hop)
            if hp is not None and hp.owner == self.player:
                return hop
            d_via = t_plan.dist_for_ships(src_id, dst_id, s_amt)
            d_dir = t_plan.direct_dist_for_ships(src_id, dst_id, s_amt)
            if d_via < d_dir - 1e-3:
                return hop

        # Obstacle-tail routing check: if a blocking planet sits in the direct corridor
        # `src_id -> dst_id`, test whether routing around it via a clean owned or planned-capture
        # tunnel hop gets the full fleet there faster (accounting for calibrated obstacle tail +
        # 1-tick re-launch latency).
        obs_det = t_plan.geom.fleet_obstacle_detour_dist(src_id, dst_id, s_amt)
        if obs_det > 1.0:
            relaunch_d = speed * tick_dt
            d_eff_dir = t_plan.direct_dist_with_obs_tail(src_id, dst_id, s_amt, tail_weight=0.5)
            best_obs_hop: Optional[Tuple[float, int]] = None
            for hid in cap_etas:
                if hid == src_id or hid == dst_id or not _is_hop_ready(hid):
                    continue
                d_leg1 = t_plan.direct_dist_with_obs_tail(src_id, hid, s_amt, tail_weight=0.5)
                if d_leg1 + relaunch_d >= d_eff_dir:
                    continue
                d_leg2 = t_plan.direct_dist_with_obs_tail(hid, dst_id, s_amt, tail_weight=0.5)
                d_tot = d_leg1 + d_leg2 + relaunch_d
                if d_tot < d_eff_dir - 1e-3 and (best_obs_hop is None or d_tot < best_obs_hop[0]):
                    best_obs_hop = (d_tot, hid)
            if best_obs_hop is not None:
                return best_obs_hop[1]

        owned_hop = self.tunnels.alias_id(src_id, dst_id)
        owned_p = self.sim.planets.get(owned_hop)
        if owned_hop != src_id and owned_hop != dst_id and owned_p is not None and owned_p.owner == self.player:
            return owned_hop
        return dst_id

    def issue_send(
        self,
        src_id: int,
        dst_id: int,
        desired_ships: float,
        *,
        use_tunnel: bool = True,
        respect_reservations: bool = True,
        tap_soft_reserves: bool = False,
        fixed_percent: Optional[int] = None,
        forced_dst: Optional[int] = None,
    ) -> float:
        """Queue a ``SendOrder`` (optionally via owned/planned-capture tunnel alias) and update accounting."""
        if src_id == dst_id:
            return 0.0
        cur_ships = self.live_ships.get(src_id, 0.0)
        if not respect_reservations:
            res = 0.0
        elif tap_soft_reserves:
            res = max(0.0, self.reservations.get(src_id) - self.redir_def_reserved.get(src_id, 0.0))
        else:
            res = self.reservations.get(src_id)
        avail = max(0.0, float(cur_ships) - max(0.0, float(res)))
        if fixed_percent is not None:
            pct = max(5, min(100, int(fixed_percent)))
            sent = ships_for_send_percent(cur_ships, pct)
            if sent < 1.0 - 1e-9 or sent > avail + 1e-6:
                return 0.0
        else:
            pct, sent = exact_send_percent(cur_ships, desired_ships, res)
            if pct <= 0 or sent < 1.0 - 1e-9:
                return 0.0
        if forced_dst is not None:
            actual_dst = int(forced_dst)
        else:
            actual_dst = self.resolve_tunnel_hop(src_id, dst_id, sent) if use_tunnel else dst_id
        if actual_dst == src_id:
            return 0.0
        self.orders.append(SendOrder(src_id=src_id, dst_id=actual_dst, percent=pct))
        self.live_ships[src_id] = max(0.0, cur_ships - sent)
        self.pending_sends.append((src_id, actual_dst, sent))
        self.extra_inc_my[actual_dst] = self.extra_inc_my.get(actual_dst, 0.0) + sent
        if actual_dst != dst_id:
            self.extra_inc_my[dst_id] = self.extra_inc_my.get(dst_id, 0.0) + sent
        speed = max(1e-6, float(self.sim.fleet_speed))
        eta_actual = self.tunnels.direct_dist_for_ships(src_id, actual_dst, sent) / speed
        self.extra_defend_waves.setdefault(actual_dst, []).append((eta_actual, sent))
        if actual_dst != dst_id:
            t_plan = self.get_planned_tunnels()
            eta_final = t_plan.dist_for_ships(src_id, dst_id, sent) / speed
            self.extra_defend_waves.setdefault(dst_id, []).append((eta_final, sent))
        self.full_attack_cache.clear()
        self.expand_state_cache.clear()
        return sent

    def issue_redirect(self, fleet: Fleet, new_dst_id: int) -> bool:
        """Queue a ``RedirOrder`` if redirects are allowed and this fleet hasn't moved yet."""
        if not self.sim.allow_redirect:
            return False
        if fleet.id in self.redirected_fleets or fleet.owner != self.player or fleet.target == new_dst_id:
            return False
        new_tp = self.sim.planets.get(new_dst_id)
        if new_tp is None:
            return False
        self.orders.append(RedirOrder(fleet_id=fleet.id, dst_id=new_dst_id))
        self.redirected_fleets.add(fleet.id)
        self.fleet_redir_history[fleet.id] = (self.sim.tick, fleet.target)
        self.extra_inc_my[fleet.target] = self.extra_inc_my.get(fleet.target, 0.0) - fleet.ships
        self.extra_inc_my[new_dst_id] = self.extra_inc_my.get(new_dst_id, 0.0) + fleet.ships
        eta_new = fleet_calibrated_eta(fleet, new_tp, self.sim, include_turn=True)
        self.extra_defend_waves.setdefault(new_dst_id, []).append((eta_new, float(fleet.ships)))
        self.full_attack_cache.clear()
        self.expand_state_cache.clear()
        return True

    def get_full_attack(self, target_id: int) -> FullAttackResult:
        res = self.full_attack_cache.get(target_id)
        if res is None:
            res = simulate_full_attack(
                self.sim,
                self.tunnels,
                self.player,
                target_id,
                reservations=self.reservations,
                planned_captures=self.planned_captures,
                allow_enemy_redirect=self.sim.allow_redirect,
                planet_ships_override=self.live_ships,
                pending_sends=self.pending_sends,
                my_tunnels=self.my_tunnels,
                en_tunnels=self.en_tunnels,
            )
            self.full_attack_cache[target_id] = res
        return res


def merge_two_actions(a: Action, b: Action, ctx: HiveContext) -> Optional[Action]:
    """Consolidate two compatible ``send`` Actions sharing the same first-hop ``target_id``.

    Respects both actions' ``ship_merge`` and ``prio_merge`` policies (most restrictive wins:
    ``none`` > ``cap`` > ``max`` > ``sum``). Same-mind consolidation requires disjoint ``plans``
    (e.g. tunnel-hop capture + relay); cross-mind consolidation requires disjoint contributing
    minds (no double-counting).
    """
    if a.action_type != "send" or b.action_type != "send":
        return None
    if a.target_id is None or a.target_id != b.target_id:
        return None

    s_mode = resolve_merge_mode(a.ship_merge, b.ship_merge)
    p_mode = resolve_merge_mode(a.prio_merge, b.prio_merge)
    if s_mode == "none" or p_mode == "none":
        return None

    minds_a = set(a.contributing_minds())
    minds_b = set(b.contributing_minds())
    if minds_a & minds_b:
        # Allow same-mind tunnel bundling ONLY when both represent distinct sub-target plans.
        if minds_a != minds_b or len(minds_a) != 1:
            return None
        plans_a = {(pl.kind, pl.target_id) for pl in a.plans}
        plans_b = {(pl.kind, pl.target_id) for pl in b.plans}
        if not plans_a or not plans_b or (plans_a & plans_b):
            return None

    # Merge legs by src_id
    legs_a = {lg.src_id: lg for lg in a.send_legs}
    legs_b = {lg.src_id: lg for lg in b.send_legs}
    cap_a = a.meta.get("max_src_send") if isinstance(a.meta.get("max_src_send"), dict) else None
    cap_b = b.meta.get("max_src_send") if isinstance(b.meta.get("max_src_send"), dict) else None
    all_srcs = list(dict.fromkeys([lg.src_id for lg in a.send_legs] + [lg.src_id for lg in b.send_legs]))
    merged_legs: List[SendLeg] = []
    for sid in all_srcs:
        la = legs_a.get(sid)
        lb = legs_b.get(sid)
        if la is not None and lb is None:
            merged_legs.append(la)
        elif lb is not None and la is None:
            merged_legs.append(lb)
        elif la is not None and lb is not None:
            respect_res = la.respect_reservations and lb.respect_reservations
            tap_soft = la.tap_soft_reserves and lb.tap_soft_reserves
            use_tun = la.use_tunnel and lb.use_tunnel
            if not respect_res:
                max_av = float(ctx.live_ships.get(sid, 0.0))
            elif tap_soft:
                max_av = float(ctx.available_ships_for_defense(sid))
            else:
                max_av = float(ctx.available_ships(sid))
            if s_mode == "sum":
                desired = min(max_av, la.desired_ships + lb.desired_ships)
                # Respect optional source total-send cap (e.g. FeedFront deferred-expand reserve
                # ceiling) without ever shrinking the non-capped anchor leg below its own need.
                if cap_a is not None and sid in cap_a:
                    desired = min(desired, max(lb.desired_ships, float(cap_a[sid])))
                if cap_b is not None and sid in cap_b:
                    desired = min(desired, max(la.desired_ships, float(cap_b[sid])))
            elif s_mode == "max":
                desired = min(max_av, max(la.desired_ships, lb.desired_ships))
            else:  # "cap"
                if a.ship_merge == "cap" and b.ship_merge != "cap":
                    desired = min(max_av, la.desired_ships)
                elif b.ship_merge == "cap" and a.ship_merge != "cap":
                    desired = min(max_av, lb.desired_ships)
                else:
                    desired = min(max_av, min(la.desired_ships, lb.desired_ships))
            if desired >= 1.0 - 1e-6:
                merged_legs.append(
                    SendLeg(
                        src_id=sid,
                        desired_ships=desired,
                        use_tunnel=use_tun,
                        respect_reservations=respect_res,
                        tap_soft_reserves=tap_soft,
                    )
                )
    if not merged_legs:
        return None

    if p_mode == "sum":
        prio = a.initial_priority + b.initial_priority
    else:  # "max" or "cap"
        prio = max(a.initial_priority, b.initial_priority)

    prim = a if not a.combine_only else b
    sec = b if prim is a else a

    merged_minds = tuple(dict.fromkeys(prim.contributing_minds() + sec.contributing_minds()))

    seen_plans: Set[Tuple[str, int]] = set()
    merged_plans: List[Plan] = []
    for pl in prim.plans + sec.plans:
        pk = (pl.kind, pl.target_id)
        if pk not in seen_plans:
            seen_plans.add(pk)
            merged_plans.append(pl)

    merged_tags = tuple(dict.fromkeys(prim.tags + sec.tags + ("consolidated",)))

    merged_meta = dict(prim.meta)
    for k, v in sec.meta.items():
        if k == "consolidation":
            continue
        if k == "branch_total_prod" and k in merged_meta:
            merged_meta[k] = float(merged_meta[k]) + float(v)
        elif k == "min_margin" and k in merged_meta:
            merged_meta[k] = min(float(merged_meta[k]), float(v))
        elif k == "bundled_targets" and k in merged_meta:
            if str(v) and str(v) not in str(merged_meta[k]):
                merged_meta[k] = f"{merged_meta[k]}+{v}"
        elif k not in merged_meta:
            merged_meta[k] = v

    prbt = merged_meta.get("planned_reqs_by_target")
    if isinstance(prbt, dict) and prbt:
        bundled_tids = {
            pl.target_id for pl in merged_plans if pl.kind in ("expand_capture", "expand_relay")
        }
        recomp_def: Dict[int, float] = {}
        for req_tpid, req_srcs in prbt.items():
            if req_tpid in bundled_tids:
                continue
            for spid, damt in req_srcs.items():
                recomp_def[spid] = recomp_def.get(spid, 0.0) + float(damt)
        merged_meta["deferred_src_reserves"] = recomp_def

    def _extract_parts(act: Action) -> List[Dict[str, Any]]:
        prev = act.meta.get("consolidation")
        if isinstance(prev, dict) and isinstance(prev.get("parts"), list):
            return list(prev["parts"])
        return [
            {
                "mind": act.mind_name,
                "target_id": act.target_id,
                "legs": [(lg.src_id, round(float(lg.desired_ships), 1)) for lg in act.send_legs],
                "ships": round(sum(float(lg.desired_ships) for lg in act.send_legs), 1),
                "p0": round(float(act.initial_priority), 2),
                "ship_merge": act.ship_merge,
                "prio_merge": act.prio_merge,
                "combine_only": bool(act.combine_only),
                "desc": act.description,
            }
        ]

    merged_meta["consolidation"] = {
        "ship_mode": s_mode,
        "prio_mode": p_mode,
        "parts": _extract_parts(prim) + _extract_parts(sec),
    }

    cb_a = prim.on_executed
    cb_b = sec.on_executed
    if cb_a is not None and cb_b is not None:
        def _chained_on_exec(_ctx: HiveContext, _ca=cb_a, _cb=cb_b) -> None:
            _ca(_ctx)
            _cb(_ctx)
        merged_cb: Optional[Callable[[HiveContext], None]] = _chained_on_exec
    else:
        merged_cb = cb_a if cb_a is not None else cb_b

    tot_ships = sum(lg.desired_ships for lg in merged_legs)
    desc = f"{prim.description} + {sec.description} [tot={tot_ships:.0f}s]"

    return Action.make_send(
        priority=prio,
        mind=prim.mind_name,
        description=desc,
        target_id=int(prim.target_id),
        legs=merged_legs,
        plans=merged_plans,
        tags=merged_tags,
        meta=merged_meta,
        on_executed=merged_cb,
        ship_merge=s_mode,
        prio_merge=p_mode,
        combine_only=(a.combine_only and b.combine_only),
        source_minds=merged_minds,
    )


def consolidate_actions(candidates: List[Action], ctx: HiveContext) -> List[Action]:
    """Build consolidated send candidates before grading, then drop uncombined ``combine_only`` entries.

    Phase A folds same-mind distinct-plan tunnel actions sharing ``target_id`` (e.g. P6 + P8 via P6).
    Phase B combines cross-mind actions sharing ``target_id`` (e.g. Expand P10 + FeedFront P10),
    keeping standalone actions alongside consolidated ones so graders evaluate the exact ship counts.
    """
    out: List[Action] = list(candidates)
    by_target: Dict[int, List[Action]] = {}
    for act in candidates:
        if (
            act.action_type == "send"
            and act.target_id is not None
            and act.ship_merge != "none"
            and act.prio_merge != "none"
        ):
            by_target.setdefault(act.target_id, []).append(act)

    def _combo_sig(act: Action) -> Tuple[Any, ...]:
        return (
            act.target_id,
            frozenset(act.contributing_minds()),
            frozenset((pl.kind, pl.target_id) for pl in act.plans),
            tuple(sorted((lg.src_id, int(round(lg.desired_ships * 10.0))) for lg in act.send_legs)),
        )

    seen_sigs: Set[Tuple[Any, ...]] = {_combo_sig(a) for a in candidates if not a.combine_only}

    for _tid, grp in by_target.items():
        if len(grp) < 2:
            continue

        # Phase A: Same-mind tunnel-branch folding (e.g. Expand P6 + Expand P8_via_P6)
        by_mind: Dict[str, List[Action]] = {}
        for act in grp:
            by_mind.setdefault(act.mind_name, []).append(act)

        folded_same_mind: List[Action] = []
        for _mname, m_acts in by_mind.items():
            if len(m_acts) < 2:
                continue
            anchors = [a for a in m_acts if not a.combine_only]
            if anchors:
                ordered_pool = sorted(
                    m_acts,
                    key=lambda x: x.initial_priority,
                    reverse=True,
                )
                for anc in anchors:
                    cur = anc
                    merged_any = False
                    for other in ordered_pool:
                        if other is anc:
                            continue
                        nxt = merge_two_actions(cur, other, ctx)
                        if nxt is not None:
                            cur = nxt
                            merged_any = True
                    if merged_any:
                        sig = _combo_sig(cur)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            folded_same_mind.append(cur)
                            out.append(cur)

        # Phase B: Cross-mind consolidation (e.g. Expand P10 + FeedFront P10, or Expand P6+P8 + FeedFront P6)
        pool_all = grp + folded_same_mind
        bases = [a for a in pool_all if not a.combine_only]
        for base in bases:
            b_minds = set(base.contributing_minds())
            partners = sorted(
                [p for p in pool_all if not (b_minds & set(p.contributing_minds()))],
                key=lambda x: x.initial_priority,
                reverse=True,
            )
            if not partners:
                continue
            cur = base
            merged_any = False
            for part in partners:
                nxt = merge_two_actions(cur, part, ctx)
                if nxt is not None:
                    cur = nxt
                    merged_any = True
            if merged_any:
                sig = _combo_sig(cur)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    out.append(cur)

    return [a for a in out if not a.combine_only]


class Mind:
    """Base interface for all HiveMind Minds (proposer-only, grader-only, or hybrid)."""

    name: str = "Mind"

    def prepare(self, ctx: HiveContext) -> None:
        """Optional per-tick analysis / reservation setup before proposals."""

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        """Propose candidate Actions. Grader-only minds leave this returning ``[]``."""
        return []

    def augment_candidates(self, candidates: List[Action], ctx: HiveContext) -> List[Action]:
        """Optional companion Actions proposed in response to other minds' candidates before consolidation."""
        return []

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        """Grade another mind's candidate Action. Proposer-only minds return ``None``."""
        return None
