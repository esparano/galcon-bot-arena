"""Common bot protocol and simple baseline bots for ``galcon_bot_arena.sim.GalconSim``."""

from __future__ import annotations

import random
from typing import List, Protocol, Sequence

from galcon_bot_arena.sim import GalconSim, Order, SendOrder


class GalconBot(Protocol):
    """Protocol implemented by all simultaneous-tick ``GalconSim`` bots."""

    def act(self, sim: GalconSim, player: int) -> Sequence[Order]:
        ...

    def reset(self) -> None:
        ...


class PassBot:
    """Trivial baseline bot that never issues any orders."""

    def reset(self) -> None:
        pass

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        return []


class RandomSimBot:
    """Baseline bot that sends a random 50% fleet from a random owned planet."""

    def __init__(self, seed: int = 0, send_percent: int = 50) -> None:
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self.send_percent = max(1, min(100, int(send_percent)))

    def reset(self) -> None:
        self._rng = random.Random(self._seed)

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        sources = [p for p in sim.planets.values() if p.owner == player and p.ships >= 2.0]
        all_planets = list(sim.planets.values())
        if not sources or len(all_planets) < 2:
            return []
        src = self._rng.choice(sources)
        targets = [p for p in all_planets if p.id != src.id]
        dst = self._rng.choice(targets)
        return [SendOrder(src_id=src.id, dst_id=dst.id, percent=self.send_percent)]
