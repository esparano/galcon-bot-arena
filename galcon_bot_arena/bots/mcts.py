"""Pure MCTS (zero neural network) bot powered by ``galcon_bot_arena.sim``."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from galcon_bot_arena.sim import (
    FastGalconCppSim,
    GalconSim,
    HAS_FAST_SIM_CPP,
    Order,
    RedirOrder,
    SendOrder,
    evaluate_galcon_state,
)

# Internal search action: None (pass), a single Order, or a tuple of RedirOrders.
SearchAction = Union[None, SendOrder, RedirOrder, Tuple[RedirOrder, ...]]


class _MCTSNode:
    __slots__ = ("player", "prior", "visits", "value_sum", "children", "expanded")

    def __init__(self, player: int, prior: float = 1.0) -> None:
        self.player: int = player
        self.prior: float = prior
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[SearchAction, "_MCTSNode"] = {}
        self.expanded: bool = False

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _score_and_prune_actions(
    sim_snap: GalconSim,
    player: int,
    *,
    send_percents: Sequence[int] = (50,),
    min_send_ships: float = 1.0,
    allow_redirect: bool = False,
    max_actions: int = 10,
    prior_temp: float = 1.5,
) -> List[Tuple[SearchAction, float]]:
    """Generate top-K heuristic candidate actions and normalized softmax priors (no NN)."""
    opp = 2 if player == 1 else 1
    planets = list(sim_snap.planets.values())
    if not planets:
        return [(None, 1.0)]

    inc_my: Dict[int, float] = {}
    inc_en: Dict[int, float] = {}
    for fl in sim_snap.fleets.values():
        if fl.owner == player:
            inc_my[fl.target] = inc_my.get(fl.target, 0.0) + fl.ships
        elif fl.owner == opp:
            inc_en[fl.target] = inc_en.get(fl.target, 0.0) + fl.ships

    my_planets = [p for p in planets if p.owner == player]
    en_planets = [p for p in planets if p.owner == opp]
    if not my_planets and not allow_redirect:
        return [(None, 1.0)]

    if en_planets:
        en_cx = sum(p.x for p in en_planets) / len(en_planets)
        en_cy = sum(p.y for p in en_planets) / len(en_planets)
    else:
        en_cx, en_cy = 0.0, 0.0

    speed = max(sim_snap.fleet_speed, 1e-6)
    scored: List[Tuple[SearchAction, float]] = []

    eligible_sources = [p for p in my_planets if p.ships >= min_send_ships]
    eligible_sources.sort(key=lambda p: p.ships, reverse=True)
    if len(eligible_sources) > 8:
        eligible_sources = eligible_sources[:8]

    pcts = tuple(max(1, min(100, int(pct))) for pct in send_percents) or (50,)

    for src in eligible_sources:
        src_en_dist = math.hypot(src.x - en_cx, src.y - en_cy) if en_planets else 0.0
        for pct in pcts:
            send_ships = min(src.ships, float(int(math.floor(src.ships * (pct / 100.0) + 0.5))))
            if send_ships < 1.0 - 1e-9:
                continue
            src_threat = inc_en.get(src.id, 0.0) - (src.ships - send_ships + inc_my.get(src.id, 0.0))
            drain_penalty = 2.0 if src_threat > 0.0 else 0.0

            for dst in planets:
                if dst.id == src.id:
                    continue
                raw_d = math.hypot(dst.x - src.x, dst.y - src.y)
                travel_d = max(0.0, raw_d - src.radius - dst.radius)
                eta = travel_d / speed

                dst_inc_my = inc_my.get(dst.id, 0.0)
                dst_inc_en = inc_en.get(dst.id, 0.0)

                if dst.owner == 0:
                    eff_cost = dst.ships + dst_inc_en - dst_inc_my
                    if eff_cost <= 0.0:
                        continue
                    if send_ships > eff_cost:
                        roi = (dst.production + 10.0) / (eff_cost + 8.0 + 4.5 * eta)
                        score = 2.2 * roi + 0.6 - drain_penalty
                    elif send_ships > 0.6 * eff_cost and dst_inc_my > 0.0:
                        roi = (dst.production + 5.0) / (eff_cost + 12.0 + 5.0 * eta)
                        score = 1.1 * roi - drain_penalty
                    else:
                        score = -1.2 - 0.02 * eff_cost - drain_penalty
                elif dst.owner == opp:
                    est_def = dst.ships + (dst.production / 50.0) * eta + dst_inc_en - dst_inc_my
                    if send_ships > est_def:
                        val = (dst.production + 20.0) / (max(1.0, est_def) + 8.0 + 4.0 * eta)
                        score = 2.6 * val + 0.9 - drain_penalty
                    else:
                        val = (dst.production + 10.0) / (max(1.0, est_def) + 20.0 + 6.0 * eta)
                        score = 0.8 * val - 0.4 - drain_penalty
                else:
                    threat = dst_inc_en - (dst.ships + dst_inc_my + (dst.production / 50.0) * eta)
                    if threat > 0.0:
                        save_bonus = 2.0 if send_ships >= threat else 1.0
                        score = save_bonus + (dst.production / 40.0) / (1.0 + 0.5 * eta) - drain_penalty
                    elif en_planets:
                        dst_en_dist = math.hypot(dst.x - en_cx, dst.y - en_cy)
                        if dst_en_dist + 15.0 < src_en_dist and src.ships >= 10.0:
                            score = 0.35 + (src_en_dist - dst_en_dist) / (120.0 + 20.0 * eta) - drain_penalty
                        else:
                            continue
                    else:
                        continue

                scored.append((SendOrder(src_id=src.id, dst_id=dst.id, percent=pct), score))

    if allow_redirect:
        my_fleets = [fl for fl in sim_snap.fleets.values() if fl.owner == player and fl.ships >= 1.0]
        my_fleets.sort(key=lambda f: f.ships, reverse=True)
        for fl in my_fleets[:4]:
            for dst in planets:
                if dst.id == fl.target:
                    continue
                eta = max(0.0, math.hypot(dst.x - fl.x, dst.y - fl.y) - dst.radius) / speed
                if dst.owner == opp:
                    est_def = dst.ships + (dst.production / 50.0) * eta
                    if fl.ships > est_def:
                        sc = 1.8 * (dst.production + 15.0) / (max(1.0, est_def) + 10.0 + 4.0 * eta)
                        scored.append((RedirOrder(fleet_id=fl.id, dst_id=dst.id), sc))
                elif dst.owner == 0 and fl.ships > dst.ships:
                    sc = 1.5 * (dst.production + 10.0) / (dst.ships + 10.0 + 4.0 * eta)
                    scored.append((RedirOrder(fleet_id=fl.id, dst_id=dst.id), sc))
                elif dst.owner == player:
                    threat = inc_en.get(dst.id, 0.0) - (dst.ships + inc_my.get(dst.id, 0.0))
                    if threat > 0.0:
                        scored.append((RedirOrder(fleet_id=fl.id, dst_id=dst.id), 1.6 / (1.0 + 0.5 * eta)))

    scored.sort(key=lambda item: item[1], reverse=True)
    top = scored[: max(1, max_actions - 1)]
    pass_score = 0.45
    candidates: List[Tuple[SearchAction, float]] = [(None, pass_score)] + top

    inv_t = 1.0 / max(prior_temp, 1e-3)
    max_s = max(s for _, s in candidates)
    exps = [math.exp((s - max_s) * inv_t) for _, s in candidates]
    total_e = sum(exps) or 1.0
    return [(act, e / total_e) for (act, _), e in zip(candidates, exps)]


class GalconMCTSSearch:
    """Standalone zero-NN PUCT MCTS engine backed by FastGalconCppSim (with Python fallback)."""

    def __init__(
        self,
        *,
        num_simulations: int = 16,
        c_puct: float = 0.5,
        max_actions: int = 10,
        max_depth: int = 8,
        eval_horizon: int = 40,
        rollout_ticks: int = 0,
        prior_temp: float = 1.5,
        send_percents: Sequence[int] = (50,),
        send_percent: Optional[int] = None,
        min_send_ships: float = 1.0,
        allow_redirect: bool = False,
        alternating_turns: bool = True,
    ) -> None:
        self.num_simulations = max(1, int(num_simulations))
        self.c_puct = float(c_puct)
        self.max_actions = max(2, int(max_actions))
        self.max_depth = max(1, int(max_depth))
        self.eval_horizon = max(4, int(eval_horizon))
        self.rollout_ticks = max(0, int(rollout_ticks))
        self.prior_temp = float(prior_temp)
        if send_percent is not None:
            self.send_percents = (max(1, min(100, int(send_percent))),)
        else:
            self.send_percents = tuple(max(1, min(100, int(p))) for p in send_percents) or (50,)
        self.min_send_ships = float(min_send_ships)
        self.allow_redirect = bool(allow_redirect)
        self.alternating_turns = bool(alternating_turns)

    @property
    def send_percent(self) -> int:
        return self.send_percents[0]

    @send_percent.setter
    def send_percent(self, value: int) -> None:
        self.send_percents = (max(1, min(100, int(value))),)

    @staticmethod
    def _to_order_dict(player: int, action: SearchAction) -> Dict[int, List[Any]]:
        if action is None:
            return {}
        if isinstance(action, tuple):
            return {player: list(action)}
        return {player: [action]}

    def _expand_node(self, node: _MCTSNode, sim_snap: GalconSim) -> None:
        priors = _score_and_prune_actions(
            sim_snap,
            node.player,
            send_percents=self.send_percents,
            min_send_ships=self.min_send_ships,
            allow_redirect=self.allow_redirect,
            max_actions=self.max_actions,
            prior_temp=self.prior_temp,
        )
        opp = 2 if node.player == 1 else 1
        next_player = opp if self.alternating_turns else node.player
        for act, p in priors:
            node.children[act] = _MCTSNode(player=next_player, prior=p)
        node.expanded = True

    def _select_child(self, node: _MCTSNode) -> Tuple[SearchAction, _MCTSNode]:
        sqrt_n = math.sqrt(float(node.visits) + 1e-8)
        c_puct = self.c_puct
        best_score = -1e18
        best_act: SearchAction = None
        best_child: Optional[_MCTSNode] = None
        for act, child in node.children.items():
            q = (-child.q_value) if self.alternating_turns else child.q_value
            u = c_puct * child.prior * sqrt_n / (1.0 + child.visits)
            sc = q + u
            if sc > best_score:
                best_score = sc
                best_act = act
                best_child = child
        assert best_child is not None
        return best_act, best_child

    def search(
        self,
        root_sim: GalconSim,
        player: int,
        *,
        allowed_actions: Optional[Sequence[Tuple[SearchAction, float]]] = None,
    ) -> Tuple[SearchAction, Dict[SearchAction, Tuple[int, float]]]:
        """Run PUCT MCTS from ``root_sim`` for ``player`` and return (best_action, visit_stats)."""
        root = _MCTSNode(player=player, prior=1.0)
        if allowed_actions is not None:
            opp = 2 if player == 1 else 1
            next_p = opp if self.alternating_turns else player
            for act, p in allowed_actions:
                root.children[act] = _MCTSNode(player=next_p, prior=p)
            root.expanded = True
        else:
            self._expand_node(root, root_sim)

        if len(root.children) <= 1:
            only_act = next(iter(root.children.keys()), None)
            return only_act, {only_act: (1, 0.0)}

        use_fast_cpp = HAS_FAST_SIM_CPP and len(root_sim.planets) <= 64 and len(root_sim.fleets) <= 512
        root_cpp: Optional[FastGalconCppSim] = None
        scratch_cpp: Optional[FastGalconCppSim] = None
        if use_fast_cpp:
            try:
                root_cpp = FastGalconCppSim.from_sim(root_sim)
                scratch_cpp = root_cpp.clone()
            except ValueError:
                use_fast_cpp = False
                root_cpp = None
                scratch_cpp = None

        try:
            for _ in range(self.num_simulations):
                node = root
                path: List[_MCTSNode] = [node]
                depth = 0

                if use_fast_cpp and root_cpp is not None and scratch_cpp is not None:
                    scratch_cpp.copy_from(root_cpp)
                    while node.expanded and node.children and depth < self.max_depth and not scratch_cpp.done:
                        act, child = self._select_child(node)
                        scratch_cpp.step(self._to_order_dict(node.player, act))
                        node = child
                        path.append(node)
                        depth += 1

                    if not scratch_cpp.done and not node.expanded and depth < self.max_depth:
                        self._expand_node(node, scratch_cpp.to_summary_sim(use_cpp=False))

                    if scratch_cpp.done:
                        w = scratch_cpp.winner()
                        leaf_val = 1.0 if w == node.player else (0.0 if w == 0 else -1.0)
                    else:
                        if self.rollout_ticks > 0:
                            scratch_cpp.step_n_ticks(self.rollout_ticks)
                        if scratch_cpp.done:
                            w = scratch_cpp.winner()
                            leaf_val = 1.0 if w == node.player else (0.0 if w == 0 else -1.0)
                        else:
                            leaf_val = float(scratch_cpp.evaluate_heuristic(node.player, horizon=self.eval_horizon))
                else:
                    sim_copy = root_sim.clone(use_cpp=False)
                    while node.expanded and node.children and depth < self.max_depth and not sim_copy.done:
                        act, child = self._select_child(node)
                        sim_copy.step(self._to_order_dict(node.player, act))
                        node = child
                        path.append(node)
                        depth += 1

                    if not sim_copy.done and not node.expanded and depth < self.max_depth:
                        self._expand_node(node, sim_copy)

                    if sim_copy.done:
                        w = sim_copy.winner()
                        leaf_val = 1.0 if w == node.player else (0.0 if w == 0 else -1.0)
                    else:
                        for _r in range(self.rollout_ticks):
                            if sim_copy.done:
                                break
                            sim_copy.step({})
                        if sim_copy.done:
                            w = sim_copy.winner()
                            leaf_val = 1.0 if w == node.player else (0.0 if w == 0 else -1.0)
                        else:
                            leaf_val = float(evaluate_galcon_state(sim_copy, node.player, horizon=self.eval_horizon))

                v = leaf_val
                for n in reversed(path):
                    n.visits += 1
                    n.value_sum += v
                    if self.alternating_turns:
                        v = -v
        finally:
            if scratch_cpp is not None:
                scratch_cpp.close()
            if root_cpp is not None:
                root_cpp.close()

        stats: Dict[SearchAction, Tuple[int, float]] = {}
        best_act: SearchAction = None
        best_key = (-1, -1e18)
        for act, child in root.children.items():
            q_root = (-child.q_value) if self.alternating_turns else child.q_value
            stats[act] = (child.visits, q_root)
            key = (child.visits, q_root)
            if key > best_key:
                best_key = key
                best_act = act
        return best_act, stats


class GalconSimMCTSBot:
    """Standalone GalconSim MCTS bot returning ``List[Order]`` for ``sim.step({player: orders})``."""

    def __init__(
        self,
        *,
        num_simulations: int = 16,
        c_puct: float = 0.5,
        max_actions: int = 10,
        max_depth: int = 8,
        eval_horizon: int = 40,
        rollout_ticks: int = 0,
        prior_temp: float = 1.5,
        send_percents: Sequence[int] = (50,),
        min_send_ships: float = 1.0,
        allow_redirect: Optional[bool] = None,
        alternating_turns: bool = True,
    ) -> None:
        self._allow_redirect_override = allow_redirect
        self.search_engine = GalconMCTSSearch(
            num_simulations=num_simulations,
            c_puct=c_puct,
            max_actions=max_actions,
            max_depth=max_depth,
            eval_horizon=eval_horizon,
            rollout_ticks=int(rollout_ticks),
            prior_temp=prior_temp,
            send_percents=send_percents,
            min_send_ships=min_send_ships,
            allow_redirect=bool(allow_redirect) if allow_redirect is not None else False,
            alternating_turns=alternating_turns,
        )

    def reset(self) -> None:
        pass

    def act_with_stats(
        self, sim: GalconSim, player: int
    ) -> Tuple[List[Order], Dict[SearchAction, Tuple[int, float]]]:
        if self._allow_redirect_override is None:
            self.search_engine.allow_redirect = bool(sim.allow_redirect)
        best_act, stats = self.search_engine.search(sim, int(player))
        if best_act is None:
            return [], stats
        if isinstance(best_act, tuple):
            return list(best_act), stats
        return [best_act], stats

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        orders, _ = self.act_with_stats(sim, player)
        return orders
