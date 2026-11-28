"""HiveMind v2: Iterative Propose + Grade multi-mind Galcon bot.

Architecture:
- Every ``Mind`` participates in a unified per-tick deliberation loop:
  1. ``prepare(ctx)`` computes shared tactical state & reservations once per tick.
  2. In each deliberation round (up to ``max_rounds`` per tick):
     - Proposer & hybrid minds call ``suggest_actions(ctx)`` on the exact live state.
     - Grader-only & hybrid minds call ``grade_action(action, ctx)`` to attach
       ``Opinion(delta, mind, reason)`` adjustments to other minds' proposals.
     - Candidates are ranked by ``overall_priority()`` and the highest-scoring
       positive-priority feasible action is executed immediately, updating
       ``live_ships``, ``extra_inc_my``, ``planned_captures``, and ``redirected_fleets``.
     - Loop terminates cleanly as soon as ``Pass`` (priority 0.0) wins or no
       positive-priority feasible action remains.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from galcon_bot_arena.sim import GalconSim, Order

from .core import Action, DecisionTrace, HiveContext, Mind
from .future import ShipReservations, build_planet_timelines
from .minds import (
    AttackMind,
    CenterControlMind,
    ClusterControlMind,
    DefendMind,
    DefendRushMind,
    ExpandMind,
    ExploitEmptyMind,
    FeedFrontMind,
    FloatMind,
    OvercaptureMind,
    PassMind,
    PressureMind,
    RedirectMind,
    _effective_target_state,
)
from .tunnels import MapTunnels, StaticMapGeometry


def default_minds() -> List[Mind]:
    """Return the default ordered HiveMind v2 roster (hybrids, proposers, and graders)."""
    return [
        # Preparation & core hybrid minds
        DefendMind(),
        DefendRushMind(),
        FeedFrontMind(),
        ExpandMind(),
        ExploitEmptyMind(),
        AttackMind(),
        # Proposer-only minds
        FloatMind(),
        RedirectMind(),
        PassMind(),
        # Grader-only minds
        CenterControlMind(),
        ClusterControlMind(),
        OvercaptureMind(),
        PressureMind(),
    ]


class HiveMindBot:
    """Modular Propose + Grade Python HiveMind bot implementing the ``GalconBot`` protocol."""

    def __init__(
        self,
        *,
        minds: Optional[Sequence[Mind]] = None,
        record_trace: bool = False,
        max_rounds: int = 16,
    ) -> None:
        self._geom: Optional[StaticMapGeometry] = None
        self._geom_sig: Optional[Tuple[Tuple[int, int, int, int], ...]] = None
        self._fleet_redir_history: Dict[int, Tuple[int, int]] = {}
        self.minds: List[Mind] = list(minds) if minds is not None else default_minds()
        self.record_trace: bool = bool(record_trace)
        self.max_rounds: int = max(1, int(max_rounds))
        self.last_decision_trace: Optional[DecisionTrace] = None

    def reset(self) -> None:
        self._geom = None
        self._geom_sig = None
        self._fleet_redir_history.clear()
        self.last_decision_trace = None

    def _get_geometry(self, sim: GalconSim) -> StaticMapGeometry:
        sig = tuple(
            (p.id, int(round(p.x * 10)), int(round(p.y * 10)), int(round(p.production)))
            for p in sorted(sim.planets.values(), key=lambda x: x.id)
        )
        if self._geom is None or self._geom_sig != sig:
            self._geom = StaticMapGeometry(list(sim.planets.values()))
            self._geom_sig = sig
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
        non_neutral_ids = [p.id for p in sim.planets.values() if p.owner != 0]
        tunnels = MapTunnels(geom, tunnelable_ids=non_neutral_ids)
        timelines = build_planet_timelines(sim, player)

        live_ships: Dict[int, float] = {
            p.id: float(p.ships) for p in sim.planets.values() if p.owner == player
        }
        fronts = tunnels.front_planets(sim, player)
        enemy_fronts = tunnels.front_planets(sim, opp)

        # Prune vanished fleets from persistent redirect cooldown history.
        if self._fleet_redir_history:
            alive_fids = set(sim.fleets.keys())
            for fid in list(self._fleet_redir_history.keys()):
                if fid not in alive_fids or sim.tick < self._fleet_redir_history[fid][0]:
                    self._fleet_redir_history.pop(fid, None)

        ctx = HiveContext(
            sim=sim,
            player=player,
            opp=opp,
            tunnels=tunnels,
            timelines=timelines,
            reservations=ShipReservations(),
            live_ships=live_ships,
            front_ids={p.id for p in fronts if p.owner == player},
            enemy_front_ids={p.id for p in enemy_fronts},
            my_total_ships=float(sim.total_ships(player)),
            en_total_ships=float(sim.total_ships(opp)),
            my_total_prod=float(sim.total_production(player)),
            en_total_prod=float(sim.total_production(opp)),
            fleet_redir_history=self._fleet_redir_history,
        )

        # Phase 1: Prepare shared tactical state & reservations once per tick.
        for mind in self.minds:
            mind.prepare(ctx)

        # Phase 2: Iterative Propose -> Grade -> Execute loop on live state!
        # Each round picks the single highest-scoring positive-priority action, applies it
        # immediately (updating live_ships / extra_inc_my / planned_captures / redirected_fleets),
        # and re-deliberates so subsequent orders see the exact updated state without conflicts.
        first_round_candidates: List[Action] = []
        chosen: List[Action] = []

        for round_idx in range(self.max_rounds):
            candidates: List[Action] = []
            for mind in self.minds:
                proposed = mind.suggest_actions(ctx)
                if proposed:
                    candidates.extend(proposed)

            if not candidates:
                break

            for action in candidates:
                for mind in self.minds:
                    if mind.name == action.mind_name:
                        continue
                    opinion = mind.grade_action(action, ctx)
                    if opinion is not None:
                        action.add_opinion(opinion)

            candidates.sort(key=lambda a: a.overall_priority(), reverse=True)
            if round_idx == 0:
                first_round_candidates = candidates

            executed = False
            for action in candidates:
                if action.action_type == "pass" or action.overall_priority() <= 0.0:
                    break
                if self._try_execute_action(action, ctx):
                    chosen.append(action)
                    executed = True
                    break

            if not executed:
                break

        if self.record_trace:
            self.last_decision_trace = DecisionTrace(
                tick=sim.tick,
                player=player,
                candidates=first_round_candidates,
                chosen=chosen,
                orders=list(ctx.orders),
            )

        return ctx.orders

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
            return issued_any

        if action.action_type != "send" or action.target_id is None or not action.send_legs:
            return False

        target_id = action.target_id
        tp = sim.planets.get(target_id)
        if tp is None:
            return False

        # Guard against sending to an already-captured/overkilled target
        if action.has_tag("expand") and not action.has_tag("expand_stalemate"):
            if target_id in ctx.planned_captures:
                return False
            tl = ctx.timelines[target_id]
            already_inc = tl.inc_friendly + ctx.extra_inc_my.get(target_id, 0.0)
            if tp.owner == 0 and (tl.final_owner == ctx.player or already_inc >= tp.ships + 0.5):
                return False
        elif action.has_tag("attack") or action.has_tag("exploit_empty"):
            proj_owner, proj_ships = _effective_target_state(ctx, target_id)
            if proj_owner == ctx.player and proj_ships > 8.0:
                return False

        launched = 0.0
        for leg in action.send_legs:
            avail = ctx.available_ships(leg.src_id) if leg.respect_reservations else ctx.live_ships.get(leg.src_id, 0.0)
            want = min(avail, leg.desired_ships)
            if want >= 1.0:
                launched += ctx.issue_send(
                    leg.src_id,
                    target_id,
                    want,
                    use_tunnel=leg.use_tunnel,
                    respect_reservations=leg.respect_reservations,
                )

        if launched < 1.0 - 1e-9:
            return False

        for plan in action.plans:
            if plan.kind == "expand_capture":
                ctx.planned_captures[plan.target_id] = float(plan.data.get("cap_dist", 0.0))
                ctx.full_attack_cache.clear()
                # Refresh front-planet classification so FeedFrontMind & AttackMind immediately
                # see our newly-planned front expansion on the very next round!
                for mind in self.minds:
                    if isinstance(mind, FeedFrontMind):
                        mind.refresh_fronts(ctx)

        return True
