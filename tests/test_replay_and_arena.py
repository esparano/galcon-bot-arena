"""Tests for the shared 20 Hz HTML replay viewer and simultaneous SimArena."""

from __future__ import annotations

from typing import List

from galcon_bot_arena.arena import BotSpec, SimArena
from galcon_bot_arena.replay import (
    BUNDLED_ASSETS_DIR,
    load_g2_sprites,
    record_sim_match_20hz,
    render_replay_html,
)
from galcon_bot_arena.sim import GalconSim, Order, SendOrder


class _PassBot:
    def act(self, sim: GalconSim, player: int) -> List[Order]:
        return []


class _GreedyExpandBot:
    """Tiny test bot that sends 50% from its largest planet to the cheapest non-owned planet."""

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        mine = [p for p in sim.planets.values() if p.owner == player and p.ships >= 10.0]
        targets = [p for p in sim.planets.values() if p.owner != player]
        if not mine or not targets:
            return []
        src = max(mine, key=lambda p: p.ships)
        dst = min(targets, key=lambda p: p.ships)
        if src.ships * 0.5 > dst.ships:
            return [SendOrder(src_id=src.id, dst_id=dst.id, percent=50)]
        return []


def test_bundled_sprites_and_sim_replay_html_render(tmp_path) -> None:
    for fname in ("ship-classic.png", "spark.png", "spark-glow.png"):
        assert (BUNDLED_ASSETS_DIR / fname).is_file()
    sprites = load_g2_sprites()
    assert set(sprites["ships"].keys()) == {"classic"}
    assert sprites["fx"]["spark_hostile"].startswith("data:image/png;base64,")

    b1 = _GreedyExpandBot()
    b2 = _PassBot()
    rec = record_sim_match_20hz(
        b1.act,
        b2.act,
        p1_name="greedy",
        p2_name="pass",
        seed=42,
        num_planets=8,
        max_ticks=25,
        title="Sim Replay Unit Test",
    )
    assert rec["substeps"] == 5
    assert len(rec["frames"]) == 1 + rec["steps"] * 5
    assert rec["sends"][0] > 0
    # Verify exact schema expected by replay_viewer_template.html
    assert rec["p1_name"] == "greedy"
    assert rec["p2_name"] == "pass"
    assert rec["map_seed"] == 42
    assert rec["category"] == "Sim Match"
    assert rec["grid_square_size"] > 0
    assert len(rec["planets"]) == 8
    for p in rec["planets"]:
        assert len(p) == 5  # [id, x, y, production, radius]
        assert p[4] > 0  # finite positive radius

    html = render_replay_html([rec], g2_data_dir=tmp_path / "missing_g2")
    assert "/*__REPLAY_DATA__*/[]" not in html
    assert "/*__G2_SPRITES__*/{ ships: {}, fx: {} }" not in html
    assert "Sim Replay Unit Test" in html


def test_sim_arena_round_robin_elo() -> None:
    arena = SimArena(num_planets=8, max_ticks=120, max_workers=1)
    assert arena.sim_kwargs["allow_redirect"] is True
    bots = [
        BotSpec("pass", _PassBot),
        BotSpec("greedy", _GreedyExpandBot),
    ]
    res = arena.run_round_robin(bots, seeds=[10, 11], anchor_name="pass")
    assert res.estimates["pass"].elo == 0.0
    assert res.estimates["greedy"].elo > 0.0
    assert res.estimates["greedy"].wins == 4
    assert "greedy" in res.format_leaderboard()
