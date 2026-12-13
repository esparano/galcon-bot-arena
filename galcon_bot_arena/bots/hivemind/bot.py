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

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from galcon_bot_arena.sim import GalconSim, Order, SendOrder

from .core import Action, DecisionTrace, HiveContext, Mind, Opinion, consolidate_actions, exact_send_percent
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

        # Phase 2: Iterative Propose -> Augment -> Consolidate -> Grade -> Execute loop on live state.
        first_round_candidates: List[Action] = []
        trace_rounds: List[Tuple[List[Action], Optional[Action]]] = []
        chosen: List[Action] = []
        pass_floor = mind_weights.get("Pass", default_mw).propose_bias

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

            # Universal consolidation (same-tunnel & cross-mind compatible sends), dropping uncombined combine_only
            candidates = consolidate_actions(candidates, ctx)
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
                if self._try_execute_action(action, ctx):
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

    def _try_execute_action(self, action: Action, ctx: HiveContext) -> bool:
        """Execute one winning Action against current ``ctx`` and update state."""
        sim = ctx.sim

        if action.action_type == "redirect":
            if not sim.allow_redirect or action.target_id is None:
                return False
            issued_any = False
            for fid in action.fleet_ids:
                fl = sim.fleets.get(fid)
                if fl is None or fl.id in ctx.redirected_fleets:
                    continue
                if ctx.issue_redirect(fl, action.target_id):
                    issued_any = True
            if issued_any and action.has_tag("defend"):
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
                if tp.owner == 0 and (tl.final_owner == ctx.player or already_inc >= tp.ships + 0.5):
                    return False
        elif (action.has_tag("attack") or action.has_tag("exploit_empty")) and not action.has_tag("rush_punish"):
            proj_owner, proj_ships = _effective_target_state(ctx, target_id)
            if proj_owner == ctx.player and proj_ships > 8.0:
                return False

        launched = 0.0
        is_evac = action.has_tag("evacuate")
        for leg in action.send_legs:
            if not leg.respect_reservations:
                avail = ctx.live_ships.get(leg.src_id, 0.0)
            elif leg.tap_soft_reserves:
                avail = ctx.available_ships_for_defense(leg.src_id)
            else:
                avail = ctx.available_ships(leg.src_id)
            want = min(avail, leg.desired_ships)
            if want >= 1.0:
                sent = ctx.issue_send(
                    leg.src_id,
                    target_id,
                    want,
                    use_tunnel=leg.use_tunnel,
                    respect_reservations=leg.respect_reservations,
                    tap_soft_reserves=leg.tap_soft_reserves,
                )
                launched += sent
                if sent > 0.0 and is_evac:
                    ctx.extra_inc_my[leg.src_id] = ctx.extra_inc_my.get(leg.src_id, 0.0) - sent

        if launched < 1.0 - 1e-9:
            return False

        if action.has_tag("defend"):
            ctx.defend_queued_ids.add(target_id)

        for plan in action.plans:
            if plan.kind == "expand_relay":
                ctx.expand_relayed_targets.add(plan.target_id)
                continue
            if plan.kind == "expand_capture":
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
