"""Backwards-compatible facade re-exporting the modular ``expand`` package.

The implementation lives in focused modules under ``galcon_bot_arena/bots/hivemind/expand/``:
- ``state.py``: ``_PreFleet``, ``_TickExpandCtx``, ``_ExpandState``, ``compute_horizon_T``, ``_apply_expand``
- ``combat.py``: ``_simulate_full_attack_state``, Condition 1 safety, Condition 3 Rush-Punish
- ``search.py``: leaf evaluation, Step 1 guaranteed captures, Step 2 minimax rollout
- ``feint.py``: Redirect-ON feint protection, conditional mirror pre-launch, tunnel-aware abort-redirect
- ``execution.py``: Phase 0 Rush-Punish & Phase 4 tunnel-routed single-send bundling + Nash-PV pre-staging
- ``mind.py``: ``MinimaxExpandMind`` orchestrator
"""

from __future__ import annotations

import time  # Re-exported so monkeypatching minimax_expand.time.perf_counter works seamlessly

from .expand import (
    MinimaxExpandMind,
    RushPunishMind,
    _ExpandState,
    _PreFleet,
    _TickExpandCtx,
    _active_enemy_neutral_commitments,
    _apply_expand,
    _candidate_neutrals,
    _check_abortable_world2_safety,
    _check_condition1_safety,
    _check_condition3_rush_punish,
    _critical_planets_for,
    _eval_economy,
    _eval_horizon_lead,
    _eval_leaf_score,
    _estimate_launch_front_eta,
    _find_step1_guaranteed_neutral,
    _pooled_cap_dist,
    _simulate_full_attack_state,
    _state_d_com,
    compute_horizon_T,
)
from .future import FULL_ATTACK_SETTLE_SEC

__all__ = [
    "time",
    "FULL_ATTACK_SETTLE_SEC",
    "MinimaxExpandMind",
    "RushPunishMind",
    "compute_horizon_T",
    "_PreFleet",
    "_TickExpandCtx",
    "_ExpandState",
    "_pooled_cap_dist",
    "_apply_expand",
    "_simulate_full_attack_state",
    "_critical_planets_for",
    "_check_condition1_safety",
    "_check_condition3_rush_punish",
    "_state_d_com",
    "_eval_leaf_score",
    "_candidate_neutrals",
    "_eval_horizon_lead",
    "_eval_economy",
    "_find_step1_guaranteed_neutral",
    "_active_enemy_neutral_commitments",
    "_estimate_launch_front_eta",
    "_check_abortable_world2_safety",
]
