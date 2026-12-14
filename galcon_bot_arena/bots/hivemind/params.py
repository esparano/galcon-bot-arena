"""Central parameter registry and position-conditioned mind weighting for HiveMind.

Structured similarly to optimized WaffleBot (``namespace wopt`` in ``bots.hpp``):
- All tunable weights, biases, context modulations, and per-mind tactical knobs live
  in a single dataclass (``HiveMindParams``) with explicit ``ParamSpec`` bounds and
  group labels so any optimizer (GA, CMA-ES, NES, Bayesian opt, RL) can read/write
  flat float vectors or JSON profiles cleanly.
- ``GameFeatures`` extracts a compact normalized macro-state vector each tick.
- ``MindWeightPolicy`` maps ``GameFeatures -> Dict[mind_name, MindWeights]``:
  - ``LinearWeightPolicy`` (default) computes position-conditioned weights directly
    from ``HiveMindParams``.
  - Future neural networks (PyTorch / LightZero) can drop into the exact same
    ``MindWeightPolicy`` interface without modifying any Mind.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .core import HiveContext


# Fixed behavioral minds that are never weighted or modulated by MindWeightPolicy.
FIXED_MIND_NAMES: Tuple[str, ...] = ("Surrender",)

# Canonical list of weighted HiveMind Mind names (proposers, hybrids, graders).
MIND_NAMES: Tuple[str, ...] = (
    "Defend",
    "FloatDefense",
    "Evacuate",
    "Snipe",
    "DefendRush",
    "FeedFront",
    "TunnelRedirect",
    "Expand",
    "Rush",
    "ExploitEmpty",
    "Attack",
    "Float",
    "Pass",
    "CenterControl",
    "ClusterControl",
    "Overcapture",
    "Pressure",
    "RedirectStability",
)

# Subset of minds exposed to position-conditioned linear context modulation by default.
CONTEXT_MODULATED_MINDS: Tuple[str, ...] = (
    "Defend",
    "FloatDefense",
    "Evacuate",
    "Snipe",
    "Expand",
    "Attack",
    "ExploitEmpty",
    "FeedFront",
    "Float",
    "CenterControl",
    "ClusterControl",
    "Pressure",
    "DefendRush",
    "RedirectStability",
)


@dataclass(frozen=True)
class ParamSpec:
    """Metadata and optimizer bounds for one scalar parameter in ``HiveMindParams``."""

    name: str
    default: float
    low: float
    high: float
    group: str
    description: str = ""


@dataclass(frozen=True)
class MindWeights:
    """Per-tick effective scaling/bias applied to one Mind's proposals and opinions.

    Priority framework: 1.0 priority unit ~ 1.0 expected ship value (analogous to
    pawns in chess). Scaling a Mind's weight changes its influence relative to all
    other Minds in that position.
    """

    propose_weight: float = 1.0
    propose_bias: float = 0.0
    grade_weight: float = 1.0
    grade_bias: float = 0.0


@dataclass(frozen=True)
class GameFeatures:
    """Normalized macro game-state features for position-conditioned mind weighting."""

    early_game: float         # 0..1: fraction of total map production still neutral
    time_progress: float      # 0..1: sim.tick / max_ticks
    ship_advantage: float     # -1..+1: (my_ships - en_ships) / (my_ships + en_ships)
    prod_advantage: float     # -1..+1: (my_prod - en_prod) / (my_prod + en_prod)
    enemy_float_ratio: float  # 0..1: enemy ships in flight / enemy total ships
    my_float_ratio: float     # 0..1: friendly ships in flight / friendly total ships
    threat_ratio: float       # 0..1: enemy ships inbound on my planets / my total ships
    allow_redirect: float     # 0.0 or 1.0

    def as_tuple(self) -> Tuple[float, ...]:
        return (
            self.early_game,
            self.time_progress,
            self.ship_advantage,
            self.prod_advantage,
            self.enemy_float_ratio,
            self.my_float_ratio,
            self.threat_ratio,
            self.allow_redirect,
        )


def extract_game_features(ctx: "HiveContext") -> GameFeatures:
    """Extract normalized macro features from the current ``HiveContext``."""
    sim = ctx.sim
    total_map_prod = sum(float(p.production) for p in sim.planets.values())
    neutral_prod = sum(float(p.production) for p in sim.planets.values() if p.owner == 0)
    early_game = (neutral_prod / total_map_prod) if total_map_prod > 1e-6 else 0.0

    max_ticks = max(1, int(getattr(sim, "max_ticks", 240)))
    time_progress = min(1.0, float(sim.tick) / float(max_ticks))

    tot_ships = max(1.0, ctx.my_total_ships + ctx.en_total_ships)
    ship_adv = (ctx.my_total_ships - ctx.en_total_ships) / tot_ships

    tot_prod = max(1.0, ctx.my_total_prod + ctx.en_total_prod)
    prod_adv = (ctx.my_total_prod - ctx.en_total_prod) / tot_prod

    en_float = sum(fl.ships for fl in sim.fleets.values() if fl.owner == ctx.opp and fl.ships > 0.0)
    my_float = sum(fl.ships for fl in sim.fleets.values() if fl.owner == ctx.player and fl.ships > 0.0)
    en_float_ratio = min(1.0, en_float / max(1.0, ctx.en_total_ships))
    my_float_ratio = min(1.0, my_float / max(1.0, ctx.my_total_ships))

    inc_on_me = sum(
        ctx.timelines[p.id].inc_enemy for p in sim.planets.values() if p.owner == ctx.player
    )
    threat_ratio = min(1.0, inc_on_me / max(10.0, ctx.my_total_ships))

    return GameFeatures(
        early_game=early_game,
        time_progress=time_progress,
        ship_advantage=ship_adv,
        prod_advantage=prod_adv,
        enemy_float_ratio=en_float_ratio,
        my_float_ratio=my_float_ratio,
        threat_ratio=threat_ratio,
        allow_redirect=1.0 if sim.allow_redirect else 0.0,
    )


class MindWeightPolicy(Protocol):
    """Interface for static, linear, or neural-network per-tick mind weighting."""

    def compute_weights(
        self,
        features: GameFeatures,
        mind_names: Sequence[str],
    ) -> Dict[str, MindWeights]:
        """Return effective ``MindWeights`` for every mind on the current tick."""


def _p(
    default: float,
    low: float,
    high: float,
    group: str,
    desc: str = "",
    *,
    tunable: bool = True,
):
    """Helper to attach ``ParamSpec`` metadata cleanly to a ``HiveMindParams`` field."""
    return field(
        default=float(default),
        metadata={
            "low": float(low),
            "high": float(high),
            "group": group,
            "desc": desc,
            "tunable": bool(tunable),
        },
    )


@dataclass
class HiveMindParams:
    """Centralized, optimizer-ready parameter table for all HiveMind Minds.

    All default values are calibrated in approximate ship-value units (1 priority ~ 1 ship)
    and can be exported to / loaded from flat vectors or JSON parameter profiles.
    """

    # ------------------------------------------------------------------
    # 1. Per-Mind Base Proposal & Grading Weights / Biases
    # ------------------------------------------------------------------
    w_defend_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "DefendMind proposal multiplier")
    b_defend_propose: float = _p(0.0, -25.0, 25.0, "mind_weights", "DefendMind proposal bias")
    w_defend_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "DefendMind opinion multiplier")

    w_redir_def_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "FloatDefenseMind proposal multiplier")
    b_redir_def_propose: float = _p(0.0, -20.0, 20.0, "mind_weights", "FloatDefenseMind proposal bias")
    w_redir_def_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "FloatDefenseMind opinion multiplier")

    w_evacuate_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "EvacuateMind proposal multiplier")
    b_evacuate_propose: float = _p(0.0, -15.0, 15.0, "mind_weights", "EvacuateMind proposal bias")

    w_snipe_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "SnipeMind proposal multiplier")
    b_snipe_propose: float = _p(0.0, -15.0, 15.0, "mind_weights", "SnipeMind proposal bias")
    w_snipe_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "SnipeMind opinion multiplier")

    w_expand_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "ExpandMind proposal multiplier")
    b_expand_propose: float = _p(0.0, -20.0, 20.0, "mind_weights", "ExpandMind proposal bias")
    w_expand_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "ExpandMind opinion multiplier")

    w_attack_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "AttackMind proposal multiplier")
    b_attack_propose: float = _p(0.0, -20.0, 20.0, "mind_weights", "AttackMind proposal bias")
    w_attack_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "AttackMind opinion multiplier")

    w_exploit_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "ExploitEmptyMind proposal multiplier")
    b_exploit_propose: float = _p(0.0, -15.0, 15.0, "mind_weights", "ExploitEmptyMind proposal bias")
    w_exploit_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "ExploitEmptyMind opinion multiplier")

    w_feed_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "FeedFrontMind proposal multiplier")
    b_feed_propose: float = _p(0.0, -10.0, 10.0, "mind_weights", "FeedFrontMind proposal bias")
    w_feed_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "FeedFrontMind opinion multiplier")

    w_tunnel_redir_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "TunnelRedirectMind proposal multiplier")
    b_tunnel_redir_propose: float = _p(0.0, -10.0, 10.0, "mind_weights", "TunnelRedirectMind proposal bias")

    w_float_propose: float = _p(1.0, 0.0, 3.0, "mind_weights", "FloatMind proposal multiplier")
    b_float_propose: float = _p(0.0, -15.0, 15.0, "mind_weights", "FloatMind proposal bias")

    w_pass_bias: float = _p(0.0, -10.0, 15.0, "mind_weights", "PassMind threshold (0.0 = break-even ships)")

    w_center_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "CenterControlMind opinion multiplier")
    w_cluster_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "ClusterControlMind opinion multiplier")
    w_overcapture_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "OvercaptureMind opinion multiplier")
    w_defend_rush_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "DefendRushMind opinion multiplier")
    w_pressure_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "PressureMind opinion multiplier")
    w_redir_stab_grade: float = _p(1.0, 0.0, 3.0, "mind_weights", "RedirectStabilityMind opinion multiplier")

    # ------------------------------------------------------------------
    # 2. Position-Conditioned Weight Modulation Slopes (LinearWeightPolicy)
    #    w_eff(mind) = max(0, w_base + c_early*early + c_ship*ship_adv + c_prod*prod_adv + c_threat*threat)
    #    Defaults = 0.0 (neutral baseline ready for GA/CMA-ES or NN replacement).
    # ------------------------------------------------------------------
    ctx_expand_early: float = _p(0.0, -1.5, 2.0, "context_weights", "Boost Expand weight early game")
    ctx_expand_ship_adv: float = _p(0.0, -2.0, 2.0, "context_weights", "Modulate Expand by ship advantage")
    ctx_expand_prod_adv: float = _p(0.0, -2.0, 2.0, "context_weights", "Modulate Expand by prod advantage")
    ctx_expand_threat: float = _p(0.0, -2.0, 1.0, "context_weights", "Suppress Expand under heavy threat")

    ctx_attack_early: float = _p(0.0, -1.5, 1.5, "context_weights", "Modulate Attack early game")
    ctx_attack_ship_adv: float = _p(0.0, -2.0, 2.5, "context_weights", "Boost Attack when ahead on ships")
    ctx_attack_prod_adv: float = _p(0.0, -2.0, 2.0, "context_weights", "Modulate Attack by prod advantage")
    ctx_attack_threat: float = _p(0.0, -2.0, 1.5, "context_weights", "Modulate Attack under threat")

    ctx_defend_ship_adv: float = _p(0.0, -2.0, 2.0, "context_weights", "Modulate Defend by ship advantage")
    ctx_defend_prod_adv: float = _p(0.0, -1.5, 2.5, "context_weights", "Boost Defend when ahead on prod")
    ctx_defend_threat: float = _p(0.0, -1.0, 2.5, "context_weights", "Boost Defend under heavy threat")

    ctx_redir_def_float: float = _p(0.0, -1.0, 2.5, "context_weights", "Boost FloatDefense vs floating army")
    ctx_redir_def_prod_adv: float = _p(0.0, -1.5, 2.0, "context_weights", "Boost FloatDefense when ahead on prod")

    ctx_pressure_ship_adv: float = _p(0.0, -1.5, 2.0, "context_weights", "Modulate Pressure by ship advantage")
    ctx_pressure_early: float = _p(0.0, -1.5, 1.5, "context_weights", "Modulate Pressure early game")

    ctx_center_early: float = _p(0.0, -1.0, 2.0, "context_weights", "Modulate CenterControl early game")
    ctx_cluster_early: float = _p(0.0, -1.0, 2.0, "context_weights", "Modulate ClusterControl early game")

    # ------------------------------------------------------------------
    # 3. FloatDefenseMind (Physics-Based Soft Cluster Cover, Repositioning & Grading)
    # ------------------------------------------------------------------
    redir_def_cluster_budget_mult: float = _p(
        1.15, 0.0, 3.0, "redirect_defense", "Max cluster reserve budget per threat component / enemy fleet ships"
    )
    redir_def_threat_tau_sec: float = _p(
        3.50, 0.50, 12.0, "redirect_defense", "Smooth exponential ETA decay constant (s) for redirect threat"
    )
    redir_def_reaction_sec: float = _p(
        0.40, 0.05, 2.00, "redirect_defense", "Reaction & commit delay (s) before reactive backup launches"
    )
    redir_def_edge_frac: float = _p(
        0.25, 0.0, 0.75, "redirect_defense", "Fraction of enemy fleet modeled at leading cloud edge"
    )
    redir_def_edge_buffer_ships: float = _p(
        2.0, 0.0, 10.0, "redirect_defense", "Smooth anti-cloud-edge insta-capture garrison buffer (ships)"
    )
    redir_def_prod_credit: float = _p(
        0.85, 0.0, 1.5, "redirect_defense", "Credit for planet & neighbor pre-launch production over ETA"
    )
    redir_def_neighbor_credit: float = _p(
        0.75, 0.0, 1.2, "redirect_defense", "Reactive backup credit fraction for closer friendly neighbors"
    )
    redir_def_idle_fleet_credit: float = _p(
        0.75, 0.0, 1.0, "redirect_defense", "Reactive defense credit for nearby non-committed friendly fleets"
    )
    redir_def_busy_fleet_credit: float = _p(
        0.25, 0.0, 1.0, "redirect_defense", "Reactive defense credit for friendly fleets on winning captures"
    )
    redir_def_direct_target_mult: float = _p(
        1.50, 0.50, 4.0, "redirect_defense", "Budget allocation weight multiplier for enemy fleet's direct target"
    )
    redir_def_urgency_tau_sec: float = _p(
        2.20, 0.40, 10.0, "redirect_defense", "Urgency decay constant (s) for allocation, proposals, and grading"
    )
    redir_def_soft_frac: float = _p(
        1.00, 0.0, 1.0, "redirect_defense", "Soft fraction of redirect-defense reserves (1.0 = fully soft)"
    )
    redir_def_propose_bias: float = _p(
        2.0, -15.0, 25.0, "redirect_defense", "Baseline priority offset (ships) for cluster-repositioning sends"
    )
    redir_def_redir_bias: float = _p(
        1.0, -15.0, 25.0, "redirect_defense", "Baseline priority offset (ships) for cluster-repositioning redirects"
    )
    redir_def_propose_pv_scale: float = _p(
        0.45, 0.0, 2.0, "redirect_defense", "Discounted PV multiplier for proactive cluster-repositioning proposals"
    )
    redir_def_propose_eta_tau_sec: float = _p(
        2.00, 0.40, 8.0, "redirect_defense", "Helper transit-time decay constant (s) for repositioning proposals"
    )
    redir_def_propose_cost_weight: float = _p(
        0.12, 0.0, 1.0, "redirect_defense", "Priority cost discount per ship sent in repositioning"
    )
    redir_def_redir_cost_weight: float = _p(
        0.18, 0.0, 1.0, "redirect_defense", "Priority cost discount per fleet ship diverted to repositioning"
    )
    redir_def_grade_reinforce_scale: float = _p(
        0.40, 0.0, 2.0, "redirect_defense", "PV-scaled grade bonus for reinforcing under-covered cluster planets"
    )
    redir_def_grade_drain_scale: float = _p(
        0.45, 0.0, 2.0, "redirect_defense", "PV-scaled grade penalty for draining soft cluster cover"
    )
    redir_def_deficit_drain_mult: float = _p(
        0.80, 0.0, 3.0, "redirect_defense", "Continuous extra drain slope when planet is already in deficit"
    )

    # ------------------------------------------------------------------
    # 4. RedirectStabilityMind (Soft Decaying Anti-Oscillation Grader, in Seconds)
    # ------------------------------------------------------------------
    redir_stab_recent_penalty: float = _p(8.0, 0.0, 40.0, "redirect_stability", "Base penalty for immediate re-redirect")
    redir_stab_recent_decay_sec: float = _p(0.50, 0.05, 4.0, "redirect_stability", "Decay tau (s) for recent redirect")
    redir_stab_backtrack_penalty: float = _p(14.0, 0.0, 60.0, "redirect_stability", "Extra penalty for bouncing to prev target")
    redir_stab_backtrack_decay_sec: float = _p(1.00, 0.10, 6.0, "redirect_stability", "Decay tau (s) for backtrack")
    redir_stab_ship_scale: float = _p(0.04, 0.0, 0.35, "redirect_stability", "Additional stability scale per fleet ship")

    # ------------------------------------------------------------------
    # 5. PressureMind & Symmetric Enemy Tie-Down / Harass Value
    # ------------------------------------------------------------------
    pressure_enemy_front_bonus: float = _p(2.0, 0.0, 10.0, "pressure", "Bonus for pressuring enemy front planet (commitment-scaled)")
    pressure_front_prod_weight: float = _p(1.0, 0.0, 6.0, "pressure", "Extra front-pressure bonus per target prod (ships/sec)")
    pressure_multi_front_bonus: float = _p(2.0, 0.0, 10.0, "pressure", "Bonus per additional nearby friendly front (commitment-scaled)")
    pressure_multi_front_tau_sec: float = _p(3.0, 0.5, 10.0, "pressure", "Smooth ETA decay (s) for counting nearby friendly fronts")
    pressure_ship_scale: float = _p(12.0, 1.0, 40.0, "pressure", "Smooth ship commitment scale for front & multi-front bonuses")
    pressure_tiedown_falloff_scale: float = _p(55.0, 15.0, 160.0, "pressure", "Enemy tie-down falloff scale (physical units)")
    pressure_tiedown_falloff_exp: float = _p(1.6, 0.3, 4.0, "pressure", "Enemy tie-down falloff exponent")
    pressure_tiedown_coverage: float = _p(0.80, 0.0, 1.5, "pressure", "Estimated enemy cover ratio")
    pressure_tiedown_prod_credit: float = _p(0.75, 0.0, 1.5, "pressure", "Estimated enemy prod credit over ETA")
    pressure_tiedown_value_per_ship: float = _p(0.12, 0.0, 0.80, "pressure", "Positional value per enemy ship tied down")
    pressure_harass_hold_horizon_sec: float = _p(4.0, 1.0, 15.0, "pressure", "PV hold window (s) when landing vs keeping enemy pinned")
    pressure_eta_tau_sec: float = _p(5.0, 0.5, 25.0, "pressure", "Flight-ETA decay (s) for front & tie-down pressure bonuses")

    # ------------------------------------------------------------------
    # 6. DefendMind Tactical & Economic Parameters
    # ------------------------------------------------------------------
    defend_jit_window_sec: float = _p(0.65, 0.10, 2.50, "defend", "JIT launch lead-time window (redirects ON)")
    defend_feint_taper_eta_sec: float = _p(1.80, 0.80, 4.00, "defend", "ETA above which non-deficit reserves taper")
    defend_feint_taper_min: float = _p(0.30, 0.05, 1.00, "defend", "Minimum reserve fraction on far-away feints")
    defend_fleet_lead_front_sec: float = _p(1.65, 0.30, 3.50, "defend", "Max lead time to pull fleets to front")
    defend_fleet_lead_rear_sec: float = _p(1.25, 0.30, 3.00, "defend", "Max lead time to pull fleets to rear")
    defend_safety_margin_ships: float = _p(1.00, 0.00, 6.00, "defend", "Extra cushion ships sent above survival buffer")
    defend_survival_buffer_ships: float = _p(1.50, 0.00, 6.00, "defend", "Min surviving garrison margin below which planet is threatened")
    defend_danger_margin_ships: float = _p(8.00, 1.00, 25.00, "defend", "Projected surviving ships below which planet is flagged threatened")
    defend_reserve_soft_frac: float = _p(1.00, 0.00, 1.00, "defend", "Soft fraction of explicit defense reserve (1.0 = always soft)")
    defend_neighbor_future_prod_credit: float = _p(
        0.75, 0.00, 1.50, "defend", "Credit for closer neighbors' pre-launch future prod against far-away attacks"
    )
    defend_planet_eta_margin_sec: float = _p(0.08, 0.00, 0.50, "defend", "Arrival lead buffer (s) required for planet defense helpers")
    defend_fleet_eta_margin_sec: float = _p(0.10, 0.00, 0.50, "defend", "Arrival lead buffer (s) required for fleet defense helpers")
    defend_prod_discount_tau_sec: float = _p(12.0, 2.0, 40.0, "defend", "Exponential discount time constant (s) for future planet production")
    defend_prod_swing_mult: float = _p(2.00, 0.50, 4.00, "defend", "Ownership-swing multiplier on discounted future production")
    defend_garrison_save_weight: float = _p(0.70, 0.00, 2.00, "defend", "Ship-value weight on saving endangered garrison from dying")
    defend_base_bias: float = _p(12.0, -15.0, 50.0, "defend", "Baseline priority offset (ships) for planet-send defense")
    defend_redir_base_bias: float = _p(15.0, -15.0, 50.0, "defend", "Baseline priority offset (ships) for fleet-redirect defense")
    defend_value_scale: float = _p(1.00, 0.20, 3.00, "defend", "Scale on economic ship value (PV prod swing + garrison) for defense")
    defend_cost_weight: float = _p(0.10, 0.00, 1.00, "defend", "Priority cost discount per backup ship sent from planets")
    defend_redir_cost_weight: float = _p(0.05, 0.00, 1.00, "defend", "Priority cost discount per fleet ship diverted to defend")
    defend_fleet_skip_prod_margin: float = _p(15.0, 0.0, 60.0, "defend", "Keep winning enemy-capture fleet if its target exceeds defended prod by this")
    defend_recap_min_prod: float = _p(35.0, 0.0, 90.0, "defend", "Min planet production worth scheduling immediate post-loss recapture")
    defend_recap_max_loss_eta_sec: float = _p(6.0, 1.5, 12.0, "defend", "Max loss ETA (s) to schedule immediate post-loss recapture")
    defend_recap_window_sec: float = _p(3.0, 0.5, 8.0, "defend", "Max delay (s) after loss for recapture legs")
    defend_recap_base_bias: float = _p(4.0, -15.0, 30.0, "defend", "Baseline priority offset (ships) for post-loss recapture")
    defend_recap_value_scale: float = _p(0.85, 0.10, 2.50, "defend", "Scale on discounted production swing for recaptures")
    defend_recap_cost_weight: float = _p(0.45, 0.00, 1.50, "defend", "Priority cost weight per enemy garrison ship on recapture")
    defend_grade_reinforce_scale: float = _p(0.45, 0.00, 2.00, "defend", "Grade bonus scale on threatened planet PV when reinforced")
    defend_grade_drain_scale: float = _p(0.55, 0.00, 2.50, "defend", "Grade penalty scale on threatened planet PV when draining explicit reserves")
    defend_grade_front_empty_penalty: float = _p(3.5, 0.0, 15.0, "defend", "Penalty * rush_threat when emptying a front planet below floor (Redirects ON)")
    defend_grade_front_min_ships: float = _p(5.0, 0.0, 15.0, "defend", "Front-planet garrison floor under rush threat (Redirects ON)")

    # ------------------------------------------------------------------
    # 6b. EvacuateMind Tactical Parameters (Leading-Edge 100% Doomed-Planet Evacuations)
    # ------------------------------------------------------------------
    evac_trigger_eta_sec: float = _p(
        0.42, 0.15, 2.50, "evacuate", "Leading-edge ETA window (s) to launch 100% evacuation before impact"
    )
    evac_harass_value_per_ship: float = _p(
        0.55, 0.0, 2.0, "evacuate", "Mobile-fleet ship value per evacuated ship (Redirects ON)"
    )
    evac_noredir_value_per_ship: float = _p(
        0.35, 0.0, 2.0, "evacuate", "Mobile-fleet ship value per evacuated ship (Redirects OFF)"
    )
    evac_base_bonus: float = _p(2.0, -15.0, 25.0, "evacuate", "Baseline priority offset (ships) for evacuation")
    evac_lost_prod_weight: float = _p(
        1.00, 0.0, 3.0, "evacuate", "Weight on ships of production forfeited before leading-edge impact"
    )
    evac_harass_min_eta_sec: float = _p(
        2.10, 0.50, 5.00, "evacuate", "Preferred min flight ETA (s) for Redirects-ON harasser hang-time"
    )
    evac_splat_penalty_per_sec: float = _p(
        8.5, 0.0, 25.0, "evacuate", "Ship-value penalty per second short of preferred harasser hang-time"
    )
    evac_enemy_harass_bonus: float = _p(
        4.5, -10.0, 20.0, "evacuate", "Baseline ship bonus for launching Redirects-ON harasser into enemy cluster"
    )
    evac_cap_pv_scale: float = _p(
        0.30, 0.0, 1.5, "evacuate", "Scale on discounted future-ship PV for counter-capture destination"
    )
    evac_tiedown_weight: float = _p(
        0.16, 0.0, 1.0, "evacuate", "Ship-value weight on estimated enemy cluster tie-down leverage"
    )
    evac_neutral_pv_scale: float = _p(
        0.35, 0.0, 1.5, "evacuate", "Scale on discounted future-ship PV for replacement neutral destination"
    )
    evac_neutral_cost_weight: float = _p(
        0.35, 0.0, 1.5, "evacuate", "Ship-value cost weight per neutral garrison ship on replacement capture"
    )
    evac_friendly_rally_bonus: float = _p(
        3.5, -10.0, 20.0, "evacuate", "Baseline ship bonus for rallying evacuated garrison to friendly planet"
    )
    evac_rally_eta_penalty: float = _p(
        1.2, 0.0, 6.0, "evacuate", "Ship-value penalty per second of transit time to friendly rally planet"
    )
    evac_rescue_pv_scale: float = _p(
        0.35, 0.0, 1.5, "evacuate", "Scale on threatened ally discounted PV when evacuation rescues it"
    )
    evac_enemy_depth_bonus: float = _p(
        0.45, 0.0, 2.0, "evacuate", "Bonus per evacuated ship * positive enemy-cluster depth"
    )
    evac_core_cluster_penalty: float = _p(
        1.65, 0.0, 5.0, "evacuate", "Penalty per evacuated ship * own-cluster depth (avoid gifting core fortresses)"
    )
    evac_mid_centrality_penalty: float = _p(
        4.5, 0.0, 25.0, "evacuate", "Caution penalty * closeness_adv * (prod/100) for abandoning key mid-planets"
    )

    # ------------------------------------------------------------------
    # 6d. SurrenderMind Fixed Behavior Config (Excluded from Optimizer Vectors)
    # ------------------------------------------------------------------
    surrender_enabled: float = _p(
        1.0, 0.0, 1.0, "surrender", "Enable SurrenderMind (>0.5 active)", tunable=False
    )
    surrender_min_sec: float = _p(
        8.0, 2.0, 40.0, "surrender", "Earliest match time (s) to surrender while still holding planets", tunable=False
    )
    surrender_min_enemy_ships: float = _p(
        50.0, 15.0, 150.0, "surrender", "Min enemy ships before triggering surrender", tunable=False
    )
    surrender_ship_ratio: float = _p(
        0.18, 0.05, 0.45, "surrender", "Surrender when my_ships <= en_ships * ratio", tunable=False
    )
    surrender_prod_ratio: float = _p(
        0.30, 0.05, 0.65, "surrender", "Surrender when my_prod <= en_prod * ratio", tunable=False
    )

    # ------------------------------------------------------------------
    # 6c. SnipeMind Tactical Parameters (Soft-Reserve PV Sniping & Lookahead Anti-Sniping)
    # ------------------------------------------------------------------
    snipe_min_lag_sec: float = _p(0.12, 0.02, 0.80, "snipe", "Min seconds after enemy neutral capture to land snipe")
    snipe_max_lag_sec: float = _p(2.40, 0.40, 5.00, "snipe", "Max seconds after enemy neutral capture to land snipe")
    snipe_wait_horizon_sec: float = _p(
        1.80, 0.0, 4.50, "snipe", "Max seconds to hold soft JIT ambush reserve when closer than enemy"
    )
    snipe_reserve_soft_frac: float = _p(
        1.00, 0.0, 1.0, "snipe", "Soft fraction of JIT snipe ambush reserve (1.0 = always soft)"
    )
    snipe_safety_margin_ships: float = _p(
        2.0, 0.5, 6.0, "snipe", "Extra ships added above projected enemy leftover on neutral snipe"
    )
    snipe_flight_tau_sec: float = _p(
        2.50, 0.50, 8.0, "snipe", "Exponential decay constant (s) on snipe flight time (favors short/mid range)"
    )
    snipe_commit_tau_sec: float = _p(
        2.20, 0.40, 8.0, "snipe", "Decay constant (s) on remaining enemy arrival ETA (Redirects ON commit factor)"
    )
    snipe_presence_slope: float = _p(
        1.20, 0.0, 4.0, "snipe", "Attenuation slope when neutral sits deep in enemy territory vs our presence"
    )
    snipe_reinf_scale_ships: float = _p(
        25.0, 5.0, 100.0, "snipe", "Enemy local-reinforcement ship scale attenuating snipe success"
    )
    snipe_base_bias: float = _p(0.0, -15.0, 25.0, "snipe", "Baseline priority offset (ships) for planet neutral snipe")
    snipe_redir_base_bias: float = _p(
        2.0, -15.0, 25.0, "snipe", "Baseline priority offset (ships) for fleet-redirect neutral snipe"
    )
    snipe_pv_scale: float = _p(
        0.65, 0.0, 2.0, "snipe", "Scale on discounted future-ship PV swing of stealing the neutral"
    )
    snipe_savings_weight: float = _p(
        0.85, 0.0, 2.5, "snipe", "Ship-value weight per neutral ship saved by letting enemy pay first"
    )
    snipe_cost_weight: float = _p(
        0.35, 0.0, 1.5, "snipe", "Priority cost weight per ship committed to the snipe"
    )
    snipe_fleet_overshoot_weight: float = _p(
        0.22, 0.0, 1.5, "snipe", "Priority cost weight per excess ship on a fleet-redirect snipe"
    )
    snipe_lag_penalty: float = _p(2.0, 0.0, 10.0, "snipe", "Ship-value penalty per second of post-capture landing lag")
    snipe_block_expand_scale: float = _p(
        0.85, 0.0, 2.5, "snipe", "Unbounded grader penalty per saved ship to stop premature self-capture"
    )
    snipe_grade_drain_scale: float = _p(
        0.65, 0.0, 2.0, "snipe", "Grader penalty scale on expected ambush PV when draining soft snipe reserve"
    )
    anti_snipe_trigger_eta_sec: float = _p(
        1.00, 0.25, 3.50, "snipe", "Base leading-edge ETA (s) below which anti-snipe peels off"
    )
    anti_snipe_deadline_pad_sec: float = _p(
        0.25, 0.0, 1.00, "snipe", "Extra trigger lead (s) per competing urgent deadline to prevent override"
    )
    anti_snipe_base_bias: float = _p(
        10.0, -10.0, 50.0, "snipe", "Baseline priority offset (ships) for last-second anti-snipe peel-off"
    )
    anti_snipe_ship_scale: float = _p(
        1.00, 0.10, 3.0, "snipe", "Anti-snipe ship value per friendly ship saved from splatting"
    )
    anti_snipe_neutral_scale: float = _p(
        0.45, 0.0, 2.0, "snipe", "Anti-snipe ship value per neutral ship cost avoided gifting to enemy"
    )
    anti_snipe_pv_scale: float = _p(
        0.35, 0.0, 1.5, "snipe", "Anti-snipe scale on neutral discounted future-ship PV avoided gifting"
    )
    anti_snipe_imminence_bonus: float = _p(
        14.0, 0.0, 45.0, "snipe", "Smooth deadline urgency boost * exp(-front_eta / tick_dt) right before impact"
    )
    anti_snipe_counter_pv_scale: float = _p(
        0.25, 0.0, 1.5, "snipe", "Bonus scale on enemy snipe-source discounted PV when counter-punching it"
    )

    # ------------------------------------------------------------------
    # 7. ExpandMind Tactical & Economic Parameters (Vacuum Time-Circle + Soft Safety + Minimax)
    # ------------------------------------------------------------------
    expand_prod_discount_tau_sec: float = _p(
        18.0, 4.0, 50.0, "expand", "Exponential discount time constant (s) for neutral future production PV"
    )
    expand_pv_scale: float = _p(
        1.00, 0.10, 3.0, "expand", "Scale on exact time-discounted future-ship PV of neutral"
    )
    expand_cost_weight: float = _p(
        0.95, 0.10, 2.5, "expand", "Ship-value cost weight per remaining neutral ship required"
    )
    expand_base_bias: float = _p(
        0.0, -15.0, 20.0, "expand", "Baseline priority offset (ships) for neutral expansion"
    )
    expand_continuity_weight: float = _p(
        0.55, 0.0, 2.0, "expand", "Bonus per already-in-flight ship committed toward neutral capture"
    )
    expand_closer_weight: float = _p(
        0.25, -0.5, 1.5, "expand", "Smooth closeness advantage scale * (d_en-d_my)/(d_en+d_my) * PV"
    )
    expand_fa_net_weight: float = _p(
        0.15, 0.0, 1.0, "expand", "Ship-value weight on FullAttack net-ship safety margin"
    )
    expand_front_loss_weight: float = _p(
        0.85, 0.0, 3.0, "expand", "Risk-aversion weight on discounted front territory PV lost in all-out rush"
    )
    expand_target_loss_weight: float = _p(
        1.00, 0.0, 3.0, "expand", "Risk-aversion weight when target neutral itself fails FullAttack"
    )
    expand_target_flip_cost_mult: float = _p(
        1.50, 0.0, 3.0, "expand", "Neutral-ship penalty multiplier when cleared neutral would flip to enemy"
    )
    expand_enemy_response_weight: float = _p(
        0.60, 0.0, 2.5, "expand", "Minimax penalty weight on newly enabled enemy neutral capture PV (0=off)"
    )
    expand_minimax_top_k: float = _p(
        4.0, 0.0, 12.0, "expand", "Max enemy-accessible candidate neutrals checked in minimax response"
    )
    expand_max_en_dist_ratio: float = _p(
        1.25, 0.70, 3.0, "expand", "Evaluate neutrals with d_my <= d_en * ratio + margin"
    )
    expand_dist_margin: float = _p(
        35.0, 0.0, 150.0, "expand", "Additive distance margin (u) for candidate neutral evaluation"
    )
    expand_sync_window_sec: float = _p(
        0.30, 0.05, 1.50, "expand", "Contracting-circle edge launch window (s) so wave lands together"
    )
    expand_staging_horizon_sec: float = _p(
        4.50, 0.50, 12.0, "expand", "Max wait time (s) to hold soft inner-circle staging reserves"
    )
    expand_fleet_redir_bias: float = _p(
        -1.0, -15.0, 15.0, "expand", "Baseline priority offset (ships) for fleet-redirect neutral capture"
    )
    expand_fleet_retreat_weight: float = _p(
        0.22, 0.0, 1.5, "expand", "Cost per ship-second of pulling a forward fleet backward away from enemy"
    )
    expand_grade_planned_scale: float = _p(
        0.60, 0.0, 2.0, "expand", "Grader penalty scale on target PV when non-expand hits planned capture"
    )
    expand_grade_staging_drain_scale: float = _p(
        0.55, 0.0, 2.0, "expand", "Grader penalty scale on staging PV when draining inner-circle save-up"
    )
    # MinimaxExpandMind physics parameters (defaults match MinimaxExpandMind() verbatim)
    mm_w_ship: float = _p(
        0.50, 0.05, 1.50, "expand", "Ship conservation weight vs production growth in minimax leaf evaluation"
    )
    mm_horizon_k: float = _p(
        2.50, 1.00, 5.00, "expand", "Dynamic horizon multiplier T = max(t_min, k * d_CoM)"
    )
    mm_t_min: float = _p(
        8.0, 3.0, 20.0, "expand", "Minimum minimax evaluation horizon (s)"
    )
    mm_margin_r0: float = _p(
        4.0, 0.0, 14.0, "expand", "Condition-1 FullAttack safety margin (ships) when Redirects OFF"
    )
    mm_margin_r1: float = _p(
        4.5, 0.0, 14.0, "expand", "Condition-1 FullAttack base safety margin (ships) when Redirects ON"
    )
    mm_en_float_margin_slope: float = _p(
        0.04, 0.0, 0.12, "expand", "Extra Redirects-ON safety margin per enemy floating ship (capped at 100s)"
    )
    mm_rush_win_margin: float = _p(
        14.0, 4.0, 45.0, "expand", "Phase 0 Rush-Punish win margin threshold (ships)"
    )
    mm_redir_fork_scale: float = _p(
        1.0, 0.0, 2.0, "expand", "Redirect-ON fork penalty weight in FullAttack safety check"
    )
    mm_fa_horizon_mult: float = _p(
        0.25, 0.0, 0.75, "expand", "FullAttack settle-time horizon multiplier for MinimaxExpandMind"
    )
    mm_max_enemy_hold_alpha: float = _p(
        0.35, 0.0, 1.0, "expand", "Max consecutive enemy hold fraction of home-to-home distance before lost in expansion FullAttack"
    )

    # ------------------------------------------------------------------
    # 8. AttackMind & ExploitEmptyMind Parameters (PV Swings, Attrition, Base-Trade & Recapture Model)
    # ------------------------------------------------------------------
    attack_prod_discount_tau_sec: float = _p(
        14.0, 3.0, 45.0, "attack", "Exponential discount time constant (s) for enemy planet PV swing"
    )
    attack_pv_scale: float = _p(
        1.00, 0.10, 3.0, "attack", "Scale on discounted future-ship ownership swing (2 * PV)"
    )
    attack_cost_weight: float = _p(
        0.85, 0.10, 2.5, "attack", "Ship-value cost weight per ship needed to capture enemy planet"
    )
    attack_wave_margin: float = _p(1.12, 1.00, 1.60, "attack", "Over-send safety margin for coordinated captures")
    attack_base_bias: float = _p(0.0, -15.0, 25.0, "attack", "Baseline priority offset (ships) for coordinated captures")
    attack_fa_net_weight: float = _p(
        0.18, 0.0, 1.0, "attack", "Ship-value weight on FullAttack net-ship margin at target"
    )
    attack_cluster_richness_weight: float = _p(
        0.25, 0.0, 2.0, "attack", "Bonus for breaking into rich, lightly-defended enemy clusters"
    )
    attack_cluster_tau_sec: float = _p(
        2.5, 0.4, 8.0, "attack", "Smooth ETA decay (s) for enemy cluster richness & local ship dominance"
    )
    attack_cluster_ship_scale: float = _p(
        25.0, 5.0, 100.0, "attack", "Ship denominator scale for enemy cluster emptiness"
    )
    attack_ahead_ship_ratio: float = _p(1.05, 0.90, 1.40, "attack", "Ship ratio baseline for aggressive attrition")
    attack_attrition_weight: float = _p(
        0.35, 0.0, 2.0, "attack", "Bonus per pushed ship when locally ahead (attrition: 10-0 > 110-100)"
    )
    attack_tunnel_momentum_weight: float = _p(
        0.20, 0.0, 1.5, "attack", "Push momentum bonus per friendly ship currently tunneling into front"
    )
    attack_pressure_bias: float = _p(
        -1.0, -15.0, 15.0, "attack", "Baseline priority offset (ships) for non-capturing front pressure sends"
    )
    attack_pressure_send_frac: float = _p(
        0.55, 0.10, 1.0, "attack", "Fraction of front surplus pushed during local dominance"
    )
    attack_fruitless_splat_weight: float = _p(
        0.65, 0.0, 2.5, "attack", "Penalty per ship for splatting into fortified front when behind or single-front"
    )
    attack_harass_bias: float = _p(
        1.0, -15.0, 20.0, "attack", "Baseline offset (ships) for Redirects-ON back-planet harasser launch"
    )
    attack_harass_tiedown_weight: float = _p(
        0.28, 0.0, 1.5, "attack", "Ship value per estimated enemy ship tied down by back-planet harasser"
    )
    attack_harass_min_eta_sec: float = _p(
        2.2, 0.5, 5.0, "attack", "Preferred hang-time ETA (s) for Redirects-ON back-planet harasser launches"
    )
    attack_grade_finish_pv_scale: float = _p(
        0.35, 0.0, 2.0, "attack", "Unbounded grader bonus scale on PV swing for finishing contested enemy planet"
    )

    exploit_base_bias: float = _p(
        0.0, -15.0, 25.0, "exploit", "Baseline priority offset (ships) for explosive empty-territory punish"
    )
    exploit_held_pv_scale: float = _p(
        1.00, 0.0, 3.0, "exploit", "Scale on discounted future-ship PV swing over estimated hold window"
    )
    exploit_cluster_explode_scale: float = _p(
        0.35, 0.0, 2.0, "exploit", "Bonus scale on nearby empty enemy cluster PV when enemy can't recapture"
    )
    exploit_cluster_tau_sec: float = _p(
        2.5, 0.4, 8.0, "exploit", "Smooth ETA decay (s) for empty enemy cluster explosion value"
    )
    exploit_recap_reaction_sec: float = _p(
        0.50, 0.05, 2.5, "exploit", "Estimated enemy reaction delay (s) before enemy recaptures"
    )
    exploit_force_response_bonus: float = _p(
        1.8, 0.0, 10.0, "exploit", "Ship value of forcing enemy to spend an action defending/recapturing"
    )
    exploit_cost_weight: float = _p(
        0.65, 0.0, 2.0, "exploit", "Ship-value cost weight per strike ship committed"
    )
    exploit_safety_margin_ships: float = _p(
        2.0, 0.5, 6.0, "exploit", "Capture safety cushion above projected enemy garrison at impact"
    )
    exploit_overcommit_frac: float = _p(
        0.30, 0.0, 1.0, "exploit", "Extra surplus fraction pushed into wide-open empty territory to snowball"
    )
    exploit_grade_pv_scale: float = _p(
        0.35, 0.0, 2.0, "exploit", "Unbounded grader bonus scale on held PV swing for attacks on empty planets"
    )

    # ------------------------------------------------------------------
    # 8b. FeedFrontMind Parameters (Smooth Front Weights, Feeds, Rebalance & Fwd Redirects)
    # ------------------------------------------------------------------
    feed_fw_prod_weight: float = _p(
        1.0, 0.0, 4.0, "feed", "Front-weight scale on planet production (ships/sec)"
    )
    feed_fw_deficit_weight: float = _p(
        0.12, 0.0, 1.0, "feed", "Front-weight increase per FullAttack deficit ship"
    )
    feed_fw_surplus_weight: float = _p(
        0.04, 0.0, 0.5, "feed", "Front-weight decrease per FullAttack surplus ship"
    )
    feed_fw_enemy_ship_weight: float = _p(
        0.15, 0.0, 1.0, "feed", "Front-weight per nearby enemy planet ship"
    )
    feed_fw_enemy_prod_weight: float = _p(
        1.20, 0.0, 6.0, "feed", "Front-weight per nearby enemy planet prod (ships/sec)"
    )
    feed_fw_enemy_fleet_weight: float = _p(
        0.25, 0.0, 1.5, "feed", "Front-weight per nearby enemy fleet ship"
    )
    feed_fw_enemy_eta_tau_sec: float = _p(
        3.0, 0.5, 10.0, "feed", "Smooth exponential ETA decay (s) for enemy pressure on fronts"
    )
    feed_target_eta_exp: float = _p(
        1.15, 0.2, 3.0, "feed", "ETA exponent when routing rear planets to weighted fronts"
    )
    feed_base_bias: float = _p(1.5, -10.0, 15.0, "feed", "Baseline priority offset (ships) for rear->front feeds")
    feed_ship_weight: float = _p(0.22, 0.0, 2.0, "feed", "Ship-value scale on sent ships for rear->front feeds")
    feed_ship_exp: float = _p(0.75, 0.2, 1.5, "feed", "Sublinear exponent on sent ships for rear->front feeds")
    feed_front_need_weight: float = _p(
        0.85, 0.0, 3.0, "feed", "Multiplier boost for higher-need destination front"
    )
    feed_eta_penalty: float = _p(0.25, 0.0, 3.0, "feed", "Priority penalty per second of hop transit time")
    feed_neutral_home_keep_frac: float = _p(
        0.10, 0.0, 0.85, "feed", "Deprecated/unused (replaced by multi-tick deferred expansion reserves); kept for profile JSON compat"
    )
    feed_neutral_home_keep_min: float = _p(
        8.0, 0.0, 60.0, "feed", "Deprecated/unused (replaced by multi-tick deferred expansion reserves); kept for profile JSON compat"
    )
    feed_rebalance_bias: float = _p(
        -1.0, -15.0, 15.0, "feed", "Baseline priority offset (ships) for front-to-front rebalancing"
    )
    feed_rebalance_weight: float = _p(
        0.18, 0.0, 2.0, "feed", "Ship-value scale on rebalancing surplus from strong to weaker front"
    )
    feed_rebalance_send_frac: float = _p(
        0.45, 0.1, 1.0, "feed", "Fraction of strong front surplus considered for rebalancing"
    )
    feed_rebalance_eta_tau_sec: float = _p(
        2.5, 0.4, 8.0, "feed", "Transit-time decay (s) for front-to-front rebalancing"
    )
    feed_fwd_redir_bias: float = _p(
        1.0, -10.0, 20.0, "feed", "Baseline priority offset (ships) for forward-tunnel fleet redirects"
    )
    feed_fwd_redir_ship_sec_weight: float = _p(
        0.18, 0.0, 2.0, "feed", "Ship-value per ship-second saved by forward-tunnel redirect"
    )
    feed_grade_front_scale: float = _p(
        2.5, 0.0, 12.0, "feed", "Grader bonus scale * relative front weight for reinforcing a front"
    )
    feed_grade_extend_scale: float = _p(
        2.0, 0.0, 12.0, "feed", "Grader bonus scale for expanding neutrals near our hottest front"
    )
    feed_grade_extend_tau_sec: float = _p(
        2.5, 0.4, 8.0, "feed", "Smooth ETA decay (s) for extending our main front onto neutrals"
    )
    feed_cop_dist_exp: float = _p(
        1.0, 0.0, 3.0, "feed", "Power exponent on tunnel ETA from source S to enemy CoP (urgency bonus for deep rear)"
    )
    feed_cop_ref_sec: float = _p(
        4.0, 1.0, 12.0, "feed", "Reference tunnel ETA (s) normalizing enemy CoP distance urgency factor"
    )
    feed_shuttle_ship_weight: float = _p(
        0.08, 0.0, 1.0, "feed", "Linear ship-value scale on spare_ships * (eta_cop/ref)^alpha for rear->front shuttling"
    )
    feed_tactical_def_weight: float = _p(
        1.0, 0.0, 3.0, "feed", "Priority weight on discounted defense Full-Attack value gain (balance weaknesses first)"
    )
    feed_tactical_off_weight: float = _p(
        0.65, 0.0, 3.0, "feed", "Priority weight on discounted offense Full-Attack value gain (push advantage)"
    )
    feed_hold_discount_tau_sec: float = _p(
        6.0, 1.5, 16.0, "feed", "Future time-discount constant (s) for Full-Attack hold-time & ownership swings"
    )
    feed_weak_tiebreak_weight: float = _p(
        0.35, 0.0, 5.0, "feed", "Minor smooth tiebreaker favoring weaker fronts when Full-Attack margins are steady"
    )
    feed_detour_penalty: float = _p(
        0.45, 0.0, 3.0, "feed", "Relative detour penalty (per extra sec vs S's nearest front) for front tiebreaking"
    )
    feed_detour_tau_sec: float = _p(
        3.0, 0.5, 12.0, "feed", "Exponential tactical-value decay constant (s) per second of detour to a farther front"
    )
    feed_detour_ship_penalty: float = _p(
        0.05, 0.0, 0.5, "feed", "Ship-second detour opportunity cost (per ship per extra sec vs S's nearest front)"
    )

    # ------------------------------------------------------------------
    # 8b2. TunnelRedirectMind Parameters (In-Flight Tunnel Shortcut Efficiency)
    # ------------------------------------------------------------------
    tunnel_redir_bias: float = _p(
        0.0, -10.0, 20.0, "feed", "Baseline priority offset (ships) for TunnelRedirectMind shortcuts"
    )
    tunnel_redir_ship_sec_weight: float = _p(
        1.0, 0.0, 5.0, "feed", "Priority per ship-second saved by redirecting onto a faster tunnel planet"
    )
    tunnel_redir_relaunch_sec: float = _p(
        0.25, 0.0, 1.0, "feed", "Re-launch tick latency (s) charged when landing on an intermediate tunnel planet"
    )

    # ------------------------------------------------------------------
    # 8c. FloatMind Parameters (Offensive Fleet Steering, Bouncing, Retreat & Focus-Fire)
    # ------------------------------------------------------------------
    float_redirect_bias: float = _p(
        0.5, -15.0, 15.0, "float", "Baseline ship-value offset for FloatMind fleet redirects"
    )
    float_bounce_eta_tau_sec: float = _p(
        0.85, 0.2, 4.0, "float", "Leading-edge ETA decay (s) ramping imminent-splat urgency for bouncing/feinting"
    )
    float_splat_loss_per_ship: float = _p(
        1.0, 0.1, 2.5, "float", "Ship-value cost per ship of splatting into a defended enemy planet"
    )
    float_tiedown_loss_weight: float = _p(
        0.30, 0.0, 1.5, "float", "Extra value per pinned enemy ship lost if a floating harasser splats"
    )
    float_attrition_credit: float = _p(
        0.50, 0.0, 1.5, "float", "Attrition credit when ahead on ships for letting a fleet trade on an enemy planet"
    )
    float_overkill_stay_weight: float = _p(
        0.20, 0.0, 1.0, "float", "Residual garrison value per ship when staying on an already-won target"
    )
    float_safety_margin_ships: float = _p(
        2.0, 0.5, 6.0, "float", "Safety buffer above projected garrison for clean captures and excess detection"
    )
    float_capture_cost_weight: float = _p(
        0.15, 0.0, 2.0, "float", "Net trade-friction cost per enemy garrison ship fought (1:1 trades lose ~0 net ships)"
    )
    float_neutral_cost_weight: float = _p(
        0.85, 0.0, 2.0, "float", "Ship-value cost per neutral garrison ship on 0-planet neutral re-entry"
    )
    float_cluster_weight: float = _p(
        0.25, 0.0, 1.5, "float", "Weight on neighboring empty enemy cluster PV when diving onto an enemy planet"
    )
    float_contested_finish_bonus: float = _p(
        2.0, 0.0, 12.0, "float", "Extra ship value for finishing an already-contested enemy planet"
    )
    float_transit_cost_per_ship_sec: float = _p(
        0.05, 0.0, 0.5, "float", "Opportunity cost per ship-second of flight time"
    )
    float_turn_penalty_per_ship_sec: float = _p(
        0.18, 0.0, 1.5, "float", "Turn-delay cost per ship-second of circular redirect arc"
    )
    float_feint_eta_tau_sec: float = _p(
        3.0, 0.5, 10.0, "float", "Proximity decay (s) for enemy tie-down leverage when picking a feint target"
    )
    float_feint_tiedown_weight: float = _p(
        0.32, 0.0, 1.5, "float", "Ship-value per estimated pinned enemy ship when bouncing/feinting"
    )
    float_feint_enemy_mass_penalty: float = _p(
        1.8, 0.0, 10.0, "float", "Penalty for floating directly into heavy local enemy ship concentration"
    )
    float_retreat_ship_value: float = _p(
        0.65, 0.0, 1.5, "float", "Ship value per ship of retreating a losing/excess fleet safely home"
    )
    float_retreat_eta_tau_sec: float = _p(
        4.0, 0.5, 12.0, "float", "Transit-time decay (s) for retreating home to a friendly planet"
    )
    float_retreat_front_boost: float = _p(
        0.35, 0.0, 1.5, "float", "Extra multiplier for retreating onto a high-weight active front"
    )
    float_force_response_bonus: float = _p(
        1.5, 0.0, 10.0, "float", "Ship value of forcing enemy APM to defend/recapture on a fleet dive"
    )

    # ------------------------------------------------------------------
    # 9. Spatial & Risk Grader Parameters
    # ------------------------------------------------------------------
    # CenterControlMind: dual static + dynamic in-play median-centered closeness (signed so optimizer can prefer center OR flanks!)
    center_static_scale: float = _p(1.6, -6.0, 12.0, "graders", "Static all-planet closeness scale (ships/sec, signed)")
    center_dynamic_scale: float = _p(1.6, -6.0, 12.0, "graders", "Dynamic in-play closeness scale (ships/sec, signed)")
    center_inplay_horizon_sec: float = _p(22.0, 5.0, 60.0, "graders", "Neutral payback horizon for dynamic in-play center")
    center_bias: float = _p(0.0, -5.0, 5.0, "graders", "Baseline centrality offset")
    center_feed_shift_scale: float = _p(0.40, -2.0, 2.0, "graders", "Scale for centrality shift on feed moves")
    center_ship_scale: float = _p(12.0, 1.0, 40.0, "graders", "Smooth ship commitment scale for non-capturing attacks & feeds")
    center_prod_weight_exp: float = _p(0.65, 0.0, 1.5, "graders", "Target production exponent (prod/100)^exp scaling centrality")

    # ClusterControlMind: horizon-T payback + smooth congestion-corrected distance falloff (unbounded)
    cluster_falloff_scale: float = _p(65.0, 20.0, 180.0, "graders", "Cluster distance falloff scale (physical units)")
    cluster_falloff_exp: float = _p(2.0, 0.5, 4.0, "graders", "Cluster distance falloff exponent")
    cluster_horizon_short_sec: float = _p(14.0, 4.0, 35.0, "graders", "Short tactical cluster payback horizon T1 (s)")
    cluster_horizon_long_sec: float = _p(32.0, 15.0, 80.0, "graders", "Long strategic cluster payback horizon T2 (s)")
    cluster_short_weight: float = _p(0.08, 0.0, 0.60, "graders", "Ship-priority per short-horizon cluster ship")
    cluster_long_weight: float = _p(0.03, 0.0, 0.30, "graders", "Ship-priority per long-horizon cluster ship")
    cluster_synergy_scale: float = _p(70.0, 20.0, 200.0, "graders", "Friendly cluster synergy falloff scale (units)")
    cluster_synergy_exp: float = _p(2.0, 0.5, 4.0, "graders", "Friendly cluster synergy falloff exponent")
    cluster_synergy_weight: float = _p(1.1, 0.0, 6.0, "graders", "Ship-priority per friendly cluster ships/sec")
    cluster_attack_synergy_mult: float = _p(0.50, 0.0, 2.0, "graders", "Synergy weight multiplier for non-expand offensive moves")
    cluster_ship_scale: float = _p(12.0, 1.0, 40.0, "graders", "Smooth ship commitment scale for non-capturing attacks")
    cluster_bias: float = _p(0.0, -5.0, 5.0, "graders", "Baseline cluster offset")

    # OvercaptureMind: tunnel-through & defense-aware smooth wasted-excess grading
    overcapture_excess_threshold: float = _p(2.5, 0.0, 15.0, "graders", "Soft safety cushion (ships) before penalizing wasted excess")
    overcapture_excess_penalty: float = _p(0.65, 0.0, 2.5, "graders", "Penalty per wasted excess ship on neutral sends")
    overcapture_enemy_excess_penalty: float = _p(0.45, 0.0, 2.5, "graders", "Penalty per wasted excess ship on enemy sends")
    overcapture_already_won_penalty: float = _p(0.85, 0.0, 3.0, "graders", "Penalty per wasted ship sent/redirected to already-won target")
    overcapture_followon_horizon_sec: float = _p(22.0, 5.0, 60.0, "graders", "Neutral payback horizon (s) for desirable follow-on cluster planets")
    overcapture_followon_tau_sec: float = _p(2.8, 0.5, 10.0, "graders", "Flight-time decay (s) for follow-on targets behind target")
    overcapture_tunnel_detour_tau_sec: float = _p(1.5, 0.25, 6.0, "graders", "Detour decay (s) checking how directly target tunnels to follow-on targets")
    overcapture_followon_credit: float = _p(0.85, 0.0, 2.0, "graders", "Credit on follow-on ship demand behind target (exempts gateway pushes)")
    overcapture_defense_credit: float = _p(0.80, 0.0, 2.0, "graders", "Credit on nearby enemy counter-attack threat (exempts front holds)")
    overcapture_defense_tau_sec: float = _p(2.5, 0.5, 10.0, "graders", "Flight-time decay (s) for nearby enemy counter-attack threat on target")
    # DefendRushMind: smooth empire-wide rush detection & anti-overexpansion grading
    defend_rush_float_baseline: float = _p(
        0.35, 0.05, 0.75, "graders", "Enemy float-ratio baseline above which floating rush threat ramps"
    )
    defend_rush_fleet_scale_ships: float = _p(
        20.0, 5.0, 80.0, "graders", "Smooth ship-count scale for enemy rush commitment (no hard min cutoff)"
    )
    defend_rush_inc_ratio_scale: float = _p(
        0.65, 0.15, 1.50, "graders", "Incoming-wave fraction of our ships corresponding to max rush threat"
    )
    defend_rush_payback_horizon_sec: float = _p(
        4.0, 0.0, 15.0, "graders", "Rush survival horizon (s) for crediting fast neutral payback"
    )
    defend_rush_cost_penalty: float = _p(
        0.65, 0.0, 3.0, "graders", "Base penalty per unrecovered drain ship on expands under rush"
    )
    defend_rush_deficit_scale: float = _p(
        1.20, 0.0, 5.0, "graders", "Extra penalty scale when expanding drops us below enemy total ships"
    )
    defend_rush_prod_lead_slope: float = _p(
        0.80, -1.0, 3.0, "graders", "Extra expand-caution slope when we already lead in production"
    )
    defend_rush_contest_tau_sec: float = _p(
        2.0, 0.4, 8.0, "graders", "ETA decay (s) for enemy accessibility to mid catch-up neutrals"
    )
    defend_rush_mid_contest_relief: float = _p(
        1.50, 0.0, 6.0, "graders", "Penalty relief on cheap high-prod mid neutrals enemy could grab to catch up"
    )
    defend_rush_defend_pv_scale: float = _p(
        0.10, 0.0, 1.0, "graders", "PV-scaled urgency boost for defending our planets under an enemy rush"
    )

    # ------------------------------------------------------------------
    # Serialization & Optimizer Vector Interface
    # ------------------------------------------------------------------
    @classmethod
    def param_specs(
        cls,
        groups: Optional[Iterable[str]] = None,
        *,
        include_fixed: bool = False,
    ) -> List[ParamSpec]:
        """Return ordered ``ParamSpec`` descriptors (optionally filtered by parameter group).

        Fixed non-tunable fields (such as ``SurrenderMind`` settings) are excluded unless
        ``include_fixed=True`` so optimizers can never disable or optimize away fixed behaviors.
        """
        group_set = set(groups) if groups is not None else None
        specs: List[ParamSpec] = []
        for f in fields(cls):
            meta = f.metadata
            if not include_fixed and not bool(meta.get("tunable", True)):
                continue
            grp = str(meta.get("group", "misc"))
            if group_set is not None and grp not in group_set:
                continue
            specs.append(
                ParamSpec(
                    name=f.name,
                    default=float(f.default),
                    low=float(meta.get("low", -1e6)),
                    high=float(meta.get("high", 1e6)),
                    group=grp,
                    description=str(meta.get("desc", "")),
                )
            )
        return specs

    def to_dict(self) -> Dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Dict[str, float], *, strict: bool = False) -> "HiveMindParams":
        valid = {f.name for f in fields(cls)}
        kwargs: Dict[str, float] = {}
        for k, v in data.items():
            if k in valid:
                kwargs[k] = float(v)
            elif strict:
                raise KeyError(f"Unknown HiveMindParams key: {k!r}")
        return cls(**kwargs)

    def to_vector(self, groups: Optional[Iterable[str]] = None) -> List[float]:
        return [float(getattr(self, sp.name)) for sp in self.param_specs(groups)]

    def with_vector(
        self,
        vector: Sequence[float],
        *,
        groups: Optional[Iterable[str]] = None,
        clamp: bool = True,
    ) -> "HiveMindParams":
        """Return a new ``HiveMindParams`` with selected specs updated from ``vector``."""
        specs = self.param_specs(groups)
        if len(vector) != len(specs):
            raise ValueError(f"Expected vector of length {len(specs)}, got {len(vector)}")
        data = self.to_dict()
        for sp, val in zip(specs, vector):
            fv = float(val)
            if clamp:
                fv = max(sp.low, min(sp.high, fv))
            data[sp.name] = fv
        return HiveMindParams.from_dict(data)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path, *, strict: bool = False) -> "HiveMindParams":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return cls.from_dict(raw, strict=strict)


class LinearWeightPolicy:
    """Default ``MindWeightPolicy`` computing per-tick mind weights from ``HiveMindParams``."""

    def __init__(self, params: HiveMindParams) -> None:
        self.params = params

    def compute_weights(
        self,
        features: GameFeatures,
        mind_names: Sequence[str],
    ) -> Dict[str, MindWeights]:
        p = self.params
        e = features.early_game
        sa = features.ship_advantage
        pa = features.prod_advantage
        th = features.threat_ratio
        ef = features.enemy_float_ratio

        def _pos(val: float) -> float:
            return max(0.0, val)

        table: Dict[str, MindWeights] = {
            "Defend": MindWeights(
                propose_weight=_pos(
                    p.w_defend_propose + p.ctx_defend_ship_adv * sa + p.ctx_defend_prod_adv * pa + p.ctx_defend_threat * th
                ),
                propose_bias=p.b_defend_propose,
                grade_weight=_pos(
                    p.w_defend_grade + 0.5 * (p.ctx_defend_prod_adv * pa + p.ctx_defend_threat * th)
                ),
            ),
            "FloatDefense": MindWeights(
                propose_weight=_pos(
                    p.w_redir_def_propose + p.ctx_redir_def_float * ef + p.ctx_redir_def_prod_adv * pa
                ),
                propose_bias=p.b_redir_def_propose,
                grade_weight=_pos(
                    p.w_redir_def_grade + p.ctx_redir_def_float * ef + p.ctx_redir_def_prod_adv * pa
                ),
            ),
            "Evacuate": MindWeights(
                propose_weight=_pos(p.w_evacuate_propose),
                propose_bias=p.b_evacuate_propose,
            ),
            "Snipe": MindWeights(
                propose_weight=_pos(p.w_snipe_propose),
                propose_bias=p.b_snipe_propose,
                grade_weight=_pos(p.w_snipe_grade),
            ),
            "Expand": MindWeights(
                propose_weight=_pos(
                    p.w_expand_propose
                    + p.ctx_expand_early * e
                    + p.ctx_expand_ship_adv * sa
                    + p.ctx_expand_prod_adv * pa
                    + p.ctx_expand_threat * th
                ),
                propose_bias=p.b_expand_propose,
                grade_weight=_pos(p.w_expand_grade),
            ),
            "Attack": MindWeights(
                propose_weight=_pos(
                    p.w_attack_propose
                    + p.ctx_attack_early * e
                    + p.ctx_attack_ship_adv * sa
                    + p.ctx_attack_prod_adv * pa
                    + p.ctx_attack_threat * th
                ),
                propose_bias=p.b_attack_propose,
                grade_weight=_pos(p.w_attack_grade),
            ),
            "ExploitEmpty": MindWeights(
                propose_weight=_pos(p.w_exploit_propose + 0.5 * p.ctx_attack_ship_adv * sa),
                propose_bias=p.b_exploit_propose,
                grade_weight=_pos(p.w_exploit_grade),
            ),
            "FeedFront": MindWeights(
                propose_weight=_pos(p.w_feed_propose),
                propose_bias=p.b_feed_propose,
                grade_weight=_pos(p.w_feed_grade),
            ),
            "TunnelRedirect": MindWeights(
                propose_weight=_pos(p.w_tunnel_redir_propose),
                propose_bias=p.b_tunnel_redir_propose,
            ),
            "Float": MindWeights(
                propose_weight=_pos(p.w_float_propose),
                propose_bias=p.b_float_propose,
            ),
            "Pass": MindWeights(propose_weight=1.0, propose_bias=p.w_pass_bias),
            "CenterControl": MindWeights(
                grade_weight=_pos(p.w_center_grade + p.ctx_center_early * e),
            ),
            "ClusterControl": MindWeights(
                grade_weight=_pos(p.w_cluster_grade + p.ctx_cluster_early * e),
            ),
            "Overcapture": MindWeights(grade_weight=_pos(p.w_overcapture_grade)),
            "DefendRush": MindWeights(grade_weight=_pos(p.w_defend_rush_grade)),
            "Pressure": MindWeights(
                grade_weight=_pos(
                    p.w_pressure_grade + p.ctx_pressure_ship_adv * sa + p.ctx_pressure_early * e
                ),
            ),
            "RedirectStability": MindWeights(grade_weight=_pos(p.w_redir_stab_grade)),
        }

        out: Dict[str, MindWeights] = {}
        for name in mind_names:
            if name in FIXED_MIND_NAMES:
                continue
            out[name] = table.get(name, MindWeights())
        return out
