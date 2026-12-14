"""HiveMind v1.0.0: Parameterized, Position-Conditioned Propose + Grade Galcon bot.

Architecture:
- Separate Redirects-ON and Redirects-OFF parameter profiles (loaded automatically from
  ``profiles/latest_redir_{on,off}.json`` unless an explicit ``params`` override is passed).
- Every ``Mind`` participates in a unified per-tick deliberation loop:
  1. ``extract_game_features(ctx)`` & ``MindWeightPolicy.compute_weights(...)`` compute
     position-conditioned proposal/grading weights for every Mind on the current tick
     (``LinearWeightPolicy`` driven by ``HiveMindParams`` by default, or any drop-in NN).
  2. ``prepare(ctx)`` computes shared tactical state, explicit & spatial float-defense
     reservations, front weights, and symmetric enemy tie-down metrics.
  3. In each deliberation round (up to ``max_rounds`` per tick):
     - Proposer & hybrid minds call ``suggest_actions(ctx)`` on the exact live state;
       each proposal's ``initial_priority`` is scaled by its Mind's ``propose_weight``
       and shifted by ``propose_bias``.
     - Grader-only & hybrid minds call ``grade_action(action, ctx)``; each returned
       ``Opinion`` is scaled by that grader Mind's ``grade_weight`` + ``grade_bias``.
     - Candidates are ranked by ``overall_priority()`` (calibrated in ~1 ship units)
       and the highest-scoring feasible action above ``Pass`` is executed immediately,
       updating ``live_ships``, ``extra_inc_my``, ``planned_captures``, and
       ``redirected_fleets`` before the next round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from galcon_bot_arena.sim import GalconSim, Order, SendOrder

from .core import (
    Action,
    DecisionTrace,
    HiveContext,
    Mind,
    Opinion,
    SendLeg,
    consolidate_actions,
    exact_send_percent,
    quantize_action,
    quantize_send_percent,
    ships_for_send_percent,
)
from .expand import MinimaxExpandMind, RushMind
from .future import ShipReservations, build_planet_timelines
from .minds import (
    AttackMind,
    CenterControlMind,
    ClusterControlMind,
    DefendMind,
    DefendRushMind,
    EvacuateMind,
    ExpandMind,
    ExploitEmptyMind,
    FeedFrontMind,
    FloatDefenseMind,
    FloatMind,
    OvercaptureMind,
    PassMind,
    PressureMind,
    RedirectStabilityMind,
    SnipeMind,
    SurrenderMind,
    TunnelRedirectMind,
    _effective_target_state,
)
from .params import (
    FIXED_MIND_NAMES,
    HiveMindParams,
    LinearWeightPolicy,
    MindWeightPolicy,
    MindWeights,
    extract_game_features,
)
from .tunnels import MapTunnels, StaticMapGeometry, TunnelCache


def default_minds() -> List[Mind]:
    """Return the default ordered HiveMind roster (hybrids, proposers, and graders)."""
    return [
        # Preparation & core hybrid minds
        # (Surrender prepares first so Evacuate/Float immediately yield when surrendering;
        #  Defend prepares explicit threats next; FloatDefense adds cluster-falloff cover)
        SurrenderMind(),
        DefendMind(),
        FloatDefenseMind(),
        EvacuateMind(),
        SnipeMind(),
        DefendRushMind(),
        FeedFrontMind(),
        ExpandMind(),
        ExploitEmptyMind(),
        AttackMind(),
        # Proposer-only minds
        TunnelRedirectMind(),
        FloatMind(),
        PassMind(),
        # Grader-only minds
        RedirectStabilityMind(),
        CenterControlMind(),
        ClusterControlMind(),
        OvercaptureMind(),
        PressureMind(),
    ]


def minimax_default_minds() -> List[Mind]:
    """Return the full HiveMind roster using ``MinimaxExpandMind`` + standalone ``RushMind``."""
    out: List[Mind] = []
    for m in default_minds():
        if m.name == "Expand":
            out.append(MinimaxExpandMind())
            out.append(RushMind())
        else:
            out.append(m)
    return out


HIVEMIND_VERSION = "1.0.13"
HIVEMIND_VERSION_ON = "1.0.13"
HIVEMIND_VERSION_OFF = "1.0.8-nr"
PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
_PROFILE_CACHE: Dict[Tuple[str, float], HiveMindParams] = {}


def load_default_params(allow_redirect: bool) -> HiveMindParams:
    """Load the saved ``latest_redir_{on,off}.json`` profile if present, else default ``HiveMindParams()``."""
    fname = "latest_redir_on.json" if allow_redirect else "latest_redir_off.json"
    path = PROFILES_DIR / fname
    if not path.is_file():
        return HiveMindParams()
    mtime = path.stat().st_mtime
    ckey = (str(path), mtime)
    cached = _PROFILE_CACHE.get(ckey)
    if cached is not None:
        return cached
    loaded = HiveMindParams.load_json(path)
    _PROFILE_CACHE[ckey] = loaded
    return loaded


@dataclass
class _TickMoveLock:
    """Enforces Galcon / MiniZero single-click legality on a tick when ``one_move_per_tick=True``.

    One Galcon move is a single clicked destination ``dst_id`` combining:
    - Any subset of friendly planets (each at most once, tracked in ``used_src_ids``) sending to
      ``dst_id`` at ONE shared send percentage ``pct`` (5..100 in 5% steps), AND/OR
    - Any subset of pre-tick friendly fleets redirecting to that exact same ``dst_id``.
    """

    dst_id: Optional[int] = None
    pct: Optional[int] = None
    used_src_ids: Set[int] = field(default_factory=set)


class HiveMindBot:
    """Modular, parameterizable Propose + Grade HiveMind bot (``GalconBot`` protocol)."""

    version: str = HIVEMIND_VERSION

    def __init__(
        self,
        *,
        minds: Optional[Sequence[Mind]] = None,
        params: Optional[HiveMindParams] = None,
        params_redir_on: Optional[HiveMindParams] = None,
        params_redir_off: Optional[HiveMindParams] = None,
        weight_policy: Optional[MindWeightPolicy] = None,
        record_trace: bool = False,
        max_rounds: int = 16,
        one_move_per_tick: bool = True,
    ) -> None:
        self._geom: Optional[StaticMapGeometry] = None
        self._geom_sig: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
        self._tunnel_cache: Optional[TunnelCache] = None
        self._fleet_redir_history: Dict[int, Tuple[int, int]] = {}
        if params is not None:
            self.params_redir_on: HiveMindParams = params
            self.params_redir_off: HiveMindParams = params
        else:
            self.params_redir_on = (
                params_redir_on if params_redir_on is not None else load_default_params(allow_redirect=True)
            )
            self.params_redir_off = (
                params_redir_off if params_redir_off is not None else load_default_params(allow_redirect=False)
            )
        self.params: HiveMindParams = self.params_redir_on
        self._explicit_weight_policy: Optional[MindWeightPolicy] = weight_policy
        self._policy_on: MindWeightPolicy = (
            weight_policy if weight_policy is not None else LinearWeightPolicy(self.params_redir_on)
        )
        self._policy_off: MindWeightPolicy = (
            weight_policy if weight_policy is not None else LinearWeightPolicy(self.params_redir_off)
        )
        self.weight_policy: MindWeightPolicy = self._policy_on
        self.minds: List[Mind] = list(minds) if minds is not None else default_minds()
        self.record_trace: bool = bool(record_trace)
        self.max_rounds: int = max(1, int(max_rounds))
        self.one_move_per_tick: bool = bool(one_move_per_tick)
        self.last_decision_trace: Optional[DecisionTrace] = None

    def reset(self) -> None:
        self._geom = None
        self._geom_sig = None
        if self._tunnel_cache is not None:
            self._tunnel_cache.clear()
        self._tunnel_cache = None
        self._fleet_redir_history.clear()
        self.last_decision_trace = None
        for mind in self.minds:
            reset_fn = getattr(mind, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def _get_geometry(self, sim: GalconSim) -> StaticMapGeometry:
        sig = tuple(
            (p.id, int(round(p.x * 10)), int(round(p.y * 10)), int(round(p.production)))
            for p in sorted(sim.planets.values(), key=lambda x: x.id)
        )
        if self._geom is None or self._geom_sig != sig:
            self._geom = StaticMapGeometry(list(sim.planets.values()))
            self._geom_sig = sig
            self._tunnel_cache = TunnelCache(self._geom)
        return self._geom

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if player not in (1, 2) or not sim.planets:
            return []
        opp = 2 if player == 1 else 1

        has_my_planets = any(p.owner == player for p in sim.planets.values())
        has_my_fleets = any(fl.owner == player and fl.ships > 0.0 for fl in sim.fleets.values())
        if not has_my_planets and not (sim.allow_redirect and has_my_fleets):
            return []

        geom = self._get_geometry(sim)
        tcache = self._tunnel_cache
        if tcache is None:
            tcache = TunnelCache(geom)
            self._tunnel_cache = tcache
        tcache.begin_frame()
        my_ids: List[int] = []
        en_ids: List[int] = []
        for p in sim.planets.values():
            if p.owner == player:
                my_ids.append(p.id)
            elif p.owner == opp:
                en_ids.append(p.id)
        non_neutral_ids = my_ids + en_ids
        tunnels = tcache.get(non_neutral_ids)
        my_tunnels = tcache.get(my_ids)
        en_tunnels = tcache.get(en_ids)
        timelines = build_planet_timelines(sim, player)

        live_ships: Dict[int, float] = {
            p.id: float(p.ships) for p in sim.planets.values() if p.owner == player
        }
        fronts = tunnels.front_planets(sim, player)
        enemy_fronts = tunnels.front_planets(sim, opp)

        # Prune vanished fleets from persistent redirect history (used by RedirectStabilityMind).
        if self._fleet_redir_history:
            alive_fids = set(sim.fleets.keys())
            for fid in list(self._fleet_redir_history.keys()):
                if fid not in alive_fids or sim.tick < self._fleet_redir_history[fid][0]:
                    self._fleet_redir_history.pop(fid, None)

        active_params = self.params_redir_on if sim.allow_redirect else self.params_redir_off
        active_policy = (
            self._explicit_weight_policy
            if self._explicit_weight_policy is not None
            else (self._policy_on if sim.allow_redirect else self._policy_off)
        )
        self.params = active_params
        self.weight_policy = active_policy

        ctx = HiveContext(
            sim=sim,
            player=player,
            opp=opp,
            tunnels=tunnels,
            timelines=timelines,
            params=active_params,
            reservations=ShipReservations(),
            live_ships=live_ships,
            front_ids={p.id for p in fronts if p.owner == player},
            enemy_front_ids={p.id for p in enemy_fronts},
            my_total_ships=float(sim.total_ships(player)),
            en_total_ships=float(sim.total_ships(opp)),
            my_total_prod=float(sim.total_production(player)),
            en_total_prod=float(sim.total_production(opp)),
            fleet_redir_history=self._fleet_redir_history,
            my_tunnels=my_tunnels,
            en_tunnels=en_tunnels,
            tunnel_cache=tcache,
        )

        # Phase 0: Compute position-conditioned Mind weights for weighted minds (fixed minds like Surrender are unweighted).
        features = extract_game_features(ctx)
        weighted_mind_names = [m.name for m in self.minds if m.name not in FIXED_MIND_NAMES]
        raw_weights = active_policy.compute_weights(features, weighted_mind_names)
        mind_weights = {k: v for k, v in raw_weights.items() if k not in FIXED_MIND_NAMES}
        ctx.features = features
        ctx.mind_weights = mind_weights
        default_mw = MindWeights()

        # Phase 1: Prepare shared tactical state & reservations once per tick.
        for mind in self.minds:
            mind.prepare(ctx)

        # Phase 2: Iterative Propose -> Augment -> Consolidate -> (Lock/Snap) -> Grade -> Execute loop.
        first_round_candidates: List[Action] = []
        trace_rounds: List[Tuple[List[Action], Optional[Action]]] = []
        chosen: List[Action] = []
        pass_floor = mind_weights.get("Pass", default_mw).propose_bias
        move_lock = _TickMoveLock()

        for round_idx in range(self.max_rounds):
            candidates: List[Action] = []
            for mind in self.minds:
                is_fixed = mind.name in FIXED_MIND_NAMES
                mw = default_mw if is_fixed else mind_weights.get(mind.name, default_mw)
                if not is_fixed and mind.name != "Pass" and mw.propose_weight <= 1e-9 and abs(mw.propose_bias) <= 1e-9:
                    continue
                proposed = mind.suggest_actions(ctx)
                if proposed:
                    if not is_fixed and (mw.propose_weight != 1.0 or mw.propose_bias != 0.0):
                        for action in proposed:
                            action.initial_priority = mw.propose_weight * action.initial_priority + mw.propose_bias
                    candidates.extend(proposed)

            if not candidates:
                break

            # Companion proposals (order-independent) before universal move consolidation
            base_snapshot = list(candidates)
            for mind in self.minds:
                is_fixed = mind.name in FIXED_MIND_NAMES
                mw = default_mw if is_fixed else mind_weights.get(mind.name, default_mw)
                if not is_fixed and mind.name != "Pass" and mw.propose_weight <= 1e-9 and abs(mw.propose_bias) <= 1e-9:
                    continue
                aug = mind.augment_candidates(base_snapshot, ctx)
                if aug:
                    if not is_fixed and (mw.propose_weight != 1.0 or mw.propose_bias != 0.0):
                        for action in aug:
                            action.initial_priority = mw.propose_weight * action.initial_priority + mw.propose_bias
                    candidates.extend(aug)

            # Universal consolidation (combines ideal desired_ships BEFORE quantization)
            candidates = consolidate_actions(candidates, ctx)
            if not candidates:
                break

            # Under 1-move-per-tick (Round 1+), filter & snap candidates to Round 0's locked
            # actual first-hop destination & send percentage before quantization & grading.
            if self.one_move_per_tick and move_lock.dst_id is not None:
                candidates = self._filter_and_snap_for_move_lock(candidates, ctx, move_lock)
                if not any(a.action_type != "pass" for a in candidates):
                    break

            # Quantize ONCE right before grading so every grader evaluates exact 5% actual_ships
            q_candidates: List[Action] = []
            for cand in candidates:
                qa = quantize_action(cand, ctx)
                if qa is not None:
                    q_candidates.append(qa)
            candidates = q_candidates
            if not candidates:
                break

            for action in candidates:
                contrib = set(action.contributing_minds())
                for mind in self.minds:
                    if mind.name in contrib:
                        continue
                    is_fixed = mind.name in FIXED_MIND_NAMES
                    mw = default_mw if is_fixed else mind_weights.get(mind.name, default_mw)
                    if not is_fixed and mw.grade_weight <= 1e-9 and abs(mw.grade_bias) <= 1e-9:
                        continue
                    opinion = mind.grade_action(action, ctx)
                    if opinion is not None:
                        scaled_delta = opinion.delta if is_fixed else (mw.grade_weight * opinion.delta + mw.grade_bias)
                        if abs(scaled_delta) > 1e-6:
                            action.add_opinion(
                                Opinion(delta=scaled_delta, mind=opinion.mind, reason=opinion.reason)
                            )

            candidates.sort(key=lambda a: a.overall_priority(), reverse=True)
            if round_idx == 0:
                first_round_candidates = candidates

            executed = False
            round_winner: Optional[Action] = None
            for action in candidates:
                if action.action_type == "pass" or action.overall_priority() <= pass_floor:
                    break
                if self._try_execute_action(action, ctx, move_lock=move_lock if self.one_move_per_tick else None):
                    ctx.acted_minds.update(action.contributing_minds())
                    if action.on_executed is not None:
                        action.on_executed(ctx)
                    chosen.append(action)
                    round_winner = action
                    executed = True
                    break

            if self.record_trace:
                trace_rounds.append((list(candidates), round_winner))

            if not executed:
                break

        final_orders = self._coalesce_same_tick_sends(sim, ctx.orders, ctx.pending_sends)
        if self.record_trace:
            self.last_decision_trace = DecisionTrace(
                tick=sim.tick,
                player=player,
                candidates=first_round_candidates,
                chosen=chosen,
                orders=list(final_orders),
                features=features,
                mind_weights=dict(mind_weights),
                rounds=trace_rounds,
            )

        return final_orders

    @staticmethod
    def _coalesce_same_tick_sends(
        sim: GalconSim,
        orders: Sequence[Order],
        pending_sends: Sequence[Tuple[int, int, float]],
    ) -> List[Order]:
        """Coalesce duplicate same-tick ``(src_id, dst_id)`` ``SendOrder``s emitted across rounds.

        Within-round ``consolidate_actions()`` merges compatible proposals before voting; this
        post-pass ensures that if multiple rounds on the same tick send from the same planet to
        the same destination, the sim receives ONE clean combined ``SendOrder`` per ``(src, dst)``.
        """
        seen_pairs: set[Tuple[int, int]] = set()
        has_dup = False
        for o in orders:
            if isinstance(o, SendOrder):
                key = (o.src_id, o.dst_id)
                if key in seen_pairs:
                    has_dup = True
                    break
                seen_pairs.add(key)
        if not has_dup:
            return list(orders)

        # Sum sent ships per unique (src_id, dst_id) preserving first-seen order
        summed: Dict[Tuple[int, int], float] = {}
        for src_id, dst_id, sh in pending_sends:
            k = (int(src_id), int(dst_id))
            summed[k] = summed.get(k, 0.0) + max(0.0, float(sh))

        rem_ships: Dict[int, float] = {
            pid: float(p.ships) for pid, p in sim.planets.items()
        }
        emitted_keys: set[Tuple[int, int]] = set()
        out: List[Order] = []
        for o in orders:
            if not isinstance(o, SendOrder):
                out.append(o)
                continue
            key = (o.src_id, o.dst_id)
            if key in emitted_keys:
                continue
            emitted_keys.add(key)
            desired = summed.get(key, 0.0)
            cur = rem_ships.get(o.src_id, 0.0)
            if cur < 1.0 - 1e-9 or desired < 1.0 - 1e-9:
                continue
            pct, sent = exact_send_percent(cur, min(cur, desired), 0.0)
            if pct > 0 and sent >= 1.0 - 1e-9:
                out.append(SendOrder(src_id=o.src_id, dst_id=o.dst_id, percent=pct))
                rem_ships[o.src_id] = max(0.0, cur - sent)
        return out

    @staticmethod
    def _leg_reservation_and_avail(leg: SendLeg, ctx: HiveContext) -> Tuple[float, float, float]:
        """Return ``(cur_ships, reserved_ships, avail_ships)`` for a ``SendLeg``."""
        cur = float(ctx.live_ships.get(leg.src_id, 0.0))
        if not leg.respect_reservations:
            res = 0.0
        elif leg.tap_soft_reserves:
            res = max(0.0, float(ctx.reservations.get(leg.src_id)) - float(ctx.redir_def_reserved.get(leg.src_id, 0.0)))
        else:
            res = float(ctx.reservations.get(leg.src_id))
        avail = max(0.0, cur - max(0.0, res))
        return cur, res, avail

    @classmethod
    def _resolve_leg_spec(
        cls,
        leg: SendLeg,
        target_id: int,
        ctx: HiveContext,
        *,
        min_ships: float = 0.0,
    ) -> Optional[Tuple[int, int, float]]:
        """Resolve ``(actual_hop_dst, pct, sent_ships)`` for ``leg`` on live ``ctx`` without mutating state."""
        if leg.src_id == target_id:
            return None
        cur, res, avail = cls._leg_reservation_and_avail(leg, ctx)
        if leg.percent >= 5 and leg.actual_ships is not None:
            pct = max(5, min(100, (int(round(leg.percent)) // 5) * 5))
            sent = ships_for_send_percent(cur, pct)
            if sent < 1.0 - 1e-9 or sent > avail + 1e-6:
                return None
        else:
            ideal = float(leg.ideal_ships if leg.ideal_ships is not None else leg.desired_ships)
            want = min(avail, ideal)
            if want < 1.0 - 1e-9:
                return None
            pct, sent = quantize_send_percent(cur, want, res, rounding=leg.rounding, min_ships=min_ships)
            if pct <= 0 or sent < 1.0 - 1e-9:
                return None
        actual_dst = ctx.resolve_tunnel_hop(leg.src_id, target_id, sent) if leg.use_tunnel else int(target_id)
        if actual_dst == leg.src_id:
            return None
        return actual_dst, pct, sent

    @classmethod
    def _filter_and_snap_for_move_lock(
        cls,
        candidates: Sequence[Action],
        ctx: HiveContext,
        lock: _TickMoveLock,
    ) -> List[Action]:
        """Filter Round 1+ candidates to those legally combinable into ``lock``'s single Galcon move.

        - Redirects targeting ``lock.dst_id`` (unredirected pre-tick fleets) are kept cleanly
          (matching Galcon & MiniZero ``multiselect_allow_joint=True``).
        - Sends whose actual first-hop destination equals ``lock.dst_id`` from planets not in
          ``lock.used_src_ids`` are:
            * kept unmodified if ``lock.pct is None`` (Round 0 was a redirect, no send yet);
            * snapped to ``lock.pct`` (snap-down + 1-ship rounding tolerance, strictly respecting
              hard reservations) and proportionally re-weighted so all minds re-grade the exact
              snapped ship counts against ``Pass``.
        """
        assert lock.dst_id is not None
        locked_dst = int(lock.dst_id)
        locked_pct = lock.pct
        out: List[Action] = []

        for action in candidates:
            if action.action_type == "pass":
                out.append(action)
                continue

            if action.action_type == "redirect":
                if action.target_id != locked_dst or not ctx.sim.allow_redirect:
                    continue
                rem_fids = [
                    fid
                    for fid in action.fleet_ids
                    if fid not in ctx.redirected_fleets
                    and (fl := ctx.sim.fleets.get(fid)) is not None
                    and fl.owner == ctx.player
                    and fl.target != locked_dst
                ]
                if not rem_fids:
                    continue
                if len(rem_fids) == len(action.fleet_ids):
                    out.append(action)
                else:
                    orig_sh = sum(
                        float(ctx.sim.fleets[fid].ships)
                        for fid in action.fleet_ids
                        if fid in ctx.sim.fleets
                    )
                    rem_sh = sum(float(ctx.sim.fleets[fid].ships) for fid in rem_fids)
                    scale = min(1.0, rem_sh / max(1e-6, orig_sh)) if action.initial_priority > 0.0 else 1.0
                    out.append(
                        Action.make_redirect(
                            priority=action.initial_priority * scale,
                            mind=action.mind_name,
                            description=action.description,
                            target_id=locked_dst,
                            fleet_ids=rem_fids,
                            tags=action.tags,
                            meta=dict(action.meta),
                            on_executed=action.on_executed,
                        )
                    )
                continue

            if action.action_type != "send" or action.target_id is None or not action.send_legs:
                continue

            orig_total = sum(float(lg.desired_ships) for lg in action.send_legs)
            if orig_total < 1e-6:
                continue

            if locked_pct is None:
                # Round 0 was a Redirect to `locked_dst`; any send resolving to `locked_dst` is eligible!
                kept_legs: List[SendLeg] = []
                for lg in action.send_legs:
                    if lg.src_id in lock.used_src_ids:
                        continue
                    spec = cls._resolve_leg_spec(lg, action.target_id, ctx)
                    if spec is not None and spec[0] == locked_dst:
                        kept_legs.append(lg)
                if not kept_legs:
                    continue
                if len(kept_legs) == len(action.send_legs):
                    out.append(action)
                else:
                    kept_tot = sum(float(lg.desired_ships) for lg in kept_legs)
                    scale = min(1.0, kept_tot / orig_total) if action.initial_priority > 0.0 else 1.0
                    out.append(
                        Action.make_send(
                            priority=action.initial_priority * scale,
                            mind=action.mind_name,
                            description=action.description,
                            target_id=action.target_id,
                            legs=kept_legs,
                            plans=action.plans,
                            tags=action.tags,
                            meta=dict(action.meta),
                            on_executed=action.on_executed,
                            ship_merge=action.ship_merge,
                            prio_merge=action.prio_merge,
                            combine_only=action.combine_only,
                            source_minds=action.contributing_minds(),
                        )
                    )
                continue

            # locked_pct is set: snap-and-regrade every eligible leg at `locked_pct`
            snapped_legs: List[SendLeg] = []
            changed_any = False
            for lg in action.send_legs:
                if lg.src_id in lock.used_src_ids or lg.src_id == locked_dst:
                    continue
                cur, _res, avail = cls._leg_reservation_and_avail(lg, ctx)
                snapped_sent = ships_for_send_percent(cur, locked_pct)
                if snapped_sent < 1.0 - 1e-9 or snapped_sent > avail + 1e-6:
                    continue
                ideal = float(lg.ideal_ships if lg.ideal_ships is not None else lg.desired_ships)
                # Respect `at_most` strictly; otherwise snap-down + 1-ship rounding tolerance
                upper_ok = ideal + (1e-6 if lg.rounding == "at_most" else (1.0 + 1e-6))
                if snapped_sent > upper_ok:
                    continue
                hop = (
                    ctx.resolve_tunnel_hop(lg.src_id, action.target_id, snapped_sent)
                    if lg.use_tunnel
                    else int(action.target_id)
                )
                if hop != locked_dst:
                    continue
                if abs(snapped_sent - ideal) > 0.5:
                    changed_any = True
                snapped_legs.append(
                    SendLeg(
                        src_id=lg.src_id,
                        desired_ships=snapped_sent,
                        use_tunnel=lg.use_tunnel,
                        respect_reservations=lg.respect_reservations,
                        tap_soft_reserves=lg.tap_soft_reserves,
                        rounding=lg.rounding,
                        percent=int(locked_pct),
                        actual_ships=snapped_sent,
                        ideal_ships=ideal,
                    )
                )

            if not snapped_legs:
                continue

            snapped_tot = sum(float(lg.desired_ships) for lg in snapped_legs)
            scale = min(1.0, snapped_tot / orig_total) if action.initial_priority > 0.0 else 1.0
            meta_copy = dict(action.meta)
            meta_copy["locked_pct"] = int(locked_pct)
            meta_copy["forced_hop_dst"] = locked_dst
            desc = (
                f"{action.description} [snap {locked_pct}%->{snapped_tot:.0f}s]"
                if (changed_any or len(snapped_legs) < len(action.send_legs))
                else action.description
            )
            out.append(
                Action.make_send(
                    priority=action.initial_priority * scale,
                    mind=action.mind_name,
                    description=desc,
                    target_id=action.target_id,
                    legs=snapped_legs,
                    plans=action.plans,
                    tags=action.tags,
                    meta=meta_copy,
                    on_executed=action.on_executed,
                    ship_merge=action.ship_merge,
                    prio_merge=action.prio_merge,
                    combine_only=action.combine_only,
                    source_minds=action.contributing_minds(),
                )
            )

        return out

    def _try_execute_action(
        self,
        action: Action,
        ctx: HiveContext,
        *,
        move_lock: Optional[_TickMoveLock] = None,
    ) -> bool:
        """Execute one winning Action against current ``ctx`` and update state."""
        sim = ctx.sim

        if action.action_type == "redirect":
            if not sim.allow_redirect or action.target_id is None:
                return False
            if move_lock is not None and move_lock.dst_id is not None and action.target_id != move_lock.dst_id:
                return False
            issued_any = False
            for fid in action.fleet_ids:
                fl = sim.fleets.get(fid)
                if fl is None or fl.id in ctx.redirected_fleets:
                    continue
                if ctx.issue_redirect(fl, action.target_id):
                    issued_any = True
            if issued_any:
                if move_lock is not None and move_lock.dst_id is None:
                    move_lock.dst_id = int(action.target_id)
                if action.has_tag("defend"):
                    ctx.defend_queued_ids.add(action.target_id)
            return issued_any

        if action.action_type != "send" or action.target_id is None or not action.send_legs:
            return False

        target_id = action.target_id
        tp = sim.planets.get(target_id)
        if tp is None:
            return False

        if action.has_tag("expand") and not action.has_tag("expand_stalemate"):
            plan_tids = [pl.target_id for pl in action.plans if pl.kind == "expand_capture"]
            relay_tids = [pl.target_id for pl in action.plans if pl.kind == "expand_relay"]
            if plan_tids and not relay_tids and all(tid in ctx.planned_captures for tid in plan_tids):
                return False
            if relay_tids and not plan_tids and all(tid in ctx.expand_relayed_targets for tid in relay_tids):
                return False
            if not relay_tids and (not plan_tids or (len(plan_tids) == 1 and plan_tids[0] == target_id)):
                if target_id in ctx.planned_captures:
                    return False
                tl = ctx.timelines[target_id]
                already_inc = tl.inc_friendly + ctx.extra_inc_my.get(target_id, 0.0)
                if (
                    tp.owner == 0
                    and not action.has_tag("expand_accelerate")
                    and (tl.final_owner == ctx.player or already_inc >= tp.ships + 0.5)
                ):
                    return False
        elif (action.has_tag("attack") or action.has_tag("exploit_empty")) and not action.has_tag("rush_punish"):
            proj_owner, proj_ships = _effective_target_state(ctx, target_id)
            if proj_owner == ctx.player and proj_ships > 8.0:
                return False

        launched = 0.0
        is_evac = action.has_tag("evacuate")
        all_legs_executed = True

        if move_lock is None:
            min_src = action.meta.get("min_src_send") if isinstance(action.meta.get("min_src_send"), dict) else None
            for leg in action.send_legs:
                if not leg.respect_reservations:
                    avail = ctx.live_ships.get(leg.src_id, 0.0)
                elif leg.tap_soft_reserves:
                    avail = ctx.available_ships_for_defense(leg.src_id)
                else:
                    avail = ctx.available_ships(leg.src_id)
                want = min(avail, leg.effective_ships)
                if want >= 1.0 - 1e-9:
                    sent = ctx.issue_send(
                        leg.src_id,
                        target_id,
                        want,
                        use_tunnel=leg.use_tunnel,
                        respect_reservations=leg.respect_reservations,
                        tap_soft_reserves=leg.tap_soft_reserves,
                        fixed_percent=leg.percent if leg.percent >= 5 else None,
                        rounding=leg.rounding,
                        min_ships=float(min_src.get(leg.src_id, 0.0)) if min_src else 0.0,
                    )
                    launched += sent
                    if sent > 0.0 and is_evac:
                        ctx.extra_inc_my[leg.src_id] = ctx.extra_inc_my.get(leg.src_id, 0.0) - sent
        else:
            # Strict single-Galcon-move execution: never alter Round 0's leg percentages!
            if move_lock.pct is not None:
                # Round 1+ snap-and-regrade execution at locked (dst_id, pct)
                assert move_lock.dst_id is not None
                for leg in action.send_legs:
                    if leg.src_id in move_lock.used_src_ids:
                        all_legs_executed = False
                        continue
                    sent = ctx.issue_send(
                        leg.src_id,
                        target_id,
                        leg.desired_ships,
                        use_tunnel=leg.use_tunnel,
                        respect_reservations=leg.respect_reservations,
                        tap_soft_reserves=leg.tap_soft_reserves,
                        fixed_percent=move_lock.pct,
                        forced_dst=move_lock.dst_id,
                    )
                    if sent >= 1.0 - 1e-9:
                        launched += sent
                        move_lock.used_src_ids.add(leg.src_id)
                        if is_evac:
                            ctx.extra_inc_my[leg.src_id] = ctx.extra_inc_my.get(leg.src_id, 0.0) - sent
                    else:
                        all_legs_executed = False
            else:
                # First send of this tick (either Round 0, or Round 1 after a Round 0 Redirect to dst_id)
                resolved: List[Tuple[SendLeg, int, int, float]] = []
                for leg in action.send_legs:
                    if leg.src_id in move_lock.used_src_ids:
                        continue
                    spec = self._resolve_leg_spec(leg, target_id, ctx)
                    if spec is None:
                        continue
                    hop_dst, pct, sh = spec
                    if move_lock.dst_id is not None and hop_dst != move_lock.dst_id:
                        continue
                    resolved.append((leg, hop_dst, pct, sh))
                if not resolved:
                    return False

                if action.has_tag("rush") and len(resolved) > 1:
                    # For full-map rushes, launch the largest-ship matching (hop_dst, pct) wave together
                    group_ships: Dict[Tuple[int, int], float] = {}
                    for _lg, hd, pc, sh in resolved:
                        group_ships[(hd, pc)] = group_ships.get((hd, pc), 0.0) + sh
                    anchor_dst, anchor_pct = max(group_ships.items(), key=lambda kv: kv[1])[0]
                else:
                    # Preserve primary leg's exact unmodified (hop_dst, pct); rely on Round 1+ for extra planets
                    anchor_dst, anchor_pct = resolved[0][1], resolved[0][2]

                executed_count = 0
                for leg, hop_dst, pct, _sh in resolved:
                    if hop_dst != anchor_dst or pct != anchor_pct or leg.src_id in move_lock.used_src_ids:
                        continue
                    sent = ctx.issue_send(
                        leg.src_id,
                        target_id,
                        leg.desired_ships,
                        use_tunnel=leg.use_tunnel,
                        respect_reservations=leg.respect_reservations,
                        tap_soft_reserves=leg.tap_soft_reserves,
                        fixed_percent=anchor_pct,
                        forced_dst=anchor_dst,
                    )
                    if sent >= 1.0 - 1e-9:
                        launched += sent
                        move_lock.used_src_ids.add(leg.src_id)
                        executed_count += 1
                        if is_evac:
                            ctx.extra_inc_my[leg.src_id] = ctx.extra_inc_my.get(leg.src_id, 0.0) - sent

                if executed_count > 0:
                    move_lock.dst_id = anchor_dst
                    move_lock.pct = anchor_pct
                all_legs_executed = executed_count == len(resolved) and len(resolved) == len(action.send_legs)

        if launched < 1.0 - 1e-9:
            return False

        if action.has_tag("defend") and all_legs_executed:
            ctx.defend_queued_ids.add(target_id)

        for plan in action.plans:
            if plan.kind == "expand_relay":
                if all_legs_executed:
                    ctx.expand_relayed_targets.add(plan.target_id)
                continue
            if plan.kind == "expand_capture":
                if not all_legs_executed and launched < float(action.meta.get("need", 0.0)) - 1e-6:
                    continue
                ctx.planned_captures[plan.target_id] = float(plan.data.get("cap_dist", 0.0))
                if ctx.my_tunnels is not None and not ctx.my_tunnels.is_tunnelable(plan.target_id):
                    if ctx.tunnel_cache is not None:
                        ctx.my_tunnels = ctx.tunnel_cache.with_planet(ctx.my_tunnels, plan.target_id)
                    else:
                        ctx.my_tunnels = ctx.my_tunnels.copy()
                        ctx.my_tunnels.set_tunnelable(plan.target_id)
                inner_res = plan.data.get("inner_reserves")
                if isinstance(inner_res, dict):
                    stage_val = float(plan.data.get("stage_val", 0.0))
                    for sid, amt in inner_res.items():
                        if amt > 1e-4 and sid in ctx.live_ships:
                            ctx.expand_staging_reserved[sid] = min(
                                ctx.live_ships[sid],
                                ctx.expand_staging_reserved.get(sid, 0.0) + float(amt),
                            )
                            ctx.expand_staging_value[sid] = max(
                                ctx.expand_staging_value.get(sid, 0.0), stage_val
                            )
                busy_upd = plan.data.get("busy_until")
                if isinstance(busy_upd, dict):
                    for sid, b_t in busy_upd.items():
                        ctx.expand_busy_until[sid] = max(ctx.expand_busy_until.get(sid, 0.0), float(b_t))
                ctx.full_attack_cache.clear()
                for mind in self.minds:
                    if isinstance(mind, FeedFrontMind):
                        mind.refresh_fronts(ctx)

        return True
