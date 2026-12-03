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
        return min(float(planet_ships), float(int(math.floor(float(planet_ships) * (p_val / 100.0) + 0.5))))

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
    """Optional diagnostic record of one tick's Propose + Grade deliberation."""

    tick: int
    player: int
    candidates: List[Action]
    chosen: List[Action]
    orders: List[Order]
    features: Optional[GameFeatures] = None
    mind_weights: Dict[str, MindWeights] = field(default_factory=dict)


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

    def issue_send(
        self,
        src_id: int,
        dst_id: int,
        desired_ships: float,
        *,
        use_tunnel: bool = True,
        respect_reservations: bool = True,
        tap_soft_reserves: bool = False,
    ) -> float:
        """Queue a ``SendOrder`` (optionally via owned tunnel alias) and update live ship accounting."""
        if src_id == dst_id:
            return 0.0
        cur_ships = self.live_ships.get(src_id, 0.0)
        if not respect_reservations:
            res = 0.0
        elif tap_soft_reserves:
            res = max(0.0, self.reservations.get(src_id) - self.redir_def_reserved.get(src_id, 0.0))
        else:
            res = self.reservations.get(src_id)
        pct, sent = exact_send_percent(cur_ships, desired_ships, res)
        if pct <= 0 or sent < 1.0 - 1e-9:
            return 0.0
        actual_dst = self.tunnels.alias_id(src_id, dst_id) if use_tunnel else dst_id
        # Never tunnel through an unowned neutral planet!
        actual_p = self.sim.planets.get(actual_dst)
        if actual_dst == src_id or (actual_dst != dst_id and (actual_p is None or actual_p.owner != self.player)):
            actual_dst = dst_id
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
            eta_final = self.tunnels.dist_for_ships(src_id, dst_id, sent) / speed
            self.extra_defend_waves.setdefault(dst_id, []).append((eta_final, sent))
        self.full_attack_cache.clear()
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


class Mind:
    """Base interface for all HiveMind Minds (proposer-only, grader-only, or hybrid)."""

    name: str = "Mind"

    def prepare(self, ctx: HiveContext) -> None:
        """Optional per-tick analysis / reservation setup before proposals."""

    def suggest_actions(self, ctx: HiveContext) -> List[Action]:
        """Propose candidate Actions. Grader-only minds leave this returning ``[]``."""
        return []

    def grade_action(self, action: Action, ctx: HiveContext) -> Optional[Opinion]:
        """Grade another mind's candidate Action. Proposer-only minds return ``None``."""
        return None
