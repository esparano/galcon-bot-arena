"""HiveMind bot scaffold (ready for modular port of Lua ``bot_hivemind``)."""

from __future__ import annotations

from typing import List

from galcon_bot_arena.sim import GalconSim, Order

from galcon_bot_arena.bots.mcts import _score_and_prune_actions


class HiveMindBot:
    """Initial HiveMind scaffold implementing the ``GalconBot`` protocol.

    Currently delegates to the fast domain heuristic action scorer as a placeholder
    while the full Lua ``bot_hivemind`` modules (Voronoi map control, coordinated
    multi-planet attacks, defense/snipe timing, tunneling, redirect micro) are ported.
    """

    def __init__(self, send_percents=(25, 50, 75, 100)) -> None:
        self.send_percents = tuple(send_percents)

    def reset(self) -> None:
        pass

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        priors = _score_and_prune_actions(
            sim,
            player,
            send_percents=self.send_percents,
            allow_redirect=bool(sim.allow_redirect),
            max_actions=8,
        )
        if not priors:
            return []
        best_act = max(priors, key=lambda kv: kv[1])[0]
        if best_act is None:
            return []
        if isinstance(best_act, tuple):
            return list(best_act)
        return [best_act]
