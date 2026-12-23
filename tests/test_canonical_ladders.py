"""Tests for canonical galcon-bot-arena ladder discovery, fixed-anchor BT, and checkpoint registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from galcon_bot_arena.cli import _save_ladder_file
from galcon_bot_arena.elo import EloLadder, MatchRecord, fit_bradley_terry_elo_fixed_anchors
from galcon_bot_arena.ladders import (
    DEFAULT_LADDERS_DIR,
    find_ladder_for_config,
    ladder_filename_for_config,
    load_canonical_ladder,
    register_external_checkpoint,
    sim_config_from_lightzero_env_cfg,
    sim_config_from_minizero_cfg,
)


def test_canonical_6p_ladder_exists_and_matches_lightzero_and_minizero_configs():
    lz_cfg = {
        "env_id": "Galcon",
        "num_planets": 6,
        "grid_max_x": 100.0,
        "grid_max_y": 100.0,
        "grid_square_size": 25.0,
        "neutral_min_cost": 0.0,
        "neutral_max_cost": 10.0,
        "neutral_min_production": 15.0,
        "neutral_max_production": 100.0,
        "max_episode_steps": 100,
        "enable_fleet_redirection": False,
    }
    mz_kv = {
        "env_galcon_num_planets": "6",
        "env_galcon_grid_max_x": "100.0",
        "env_galcon_grid_max_y": "100.0",
        "env_galcon_neutral_min_cost": "0.0",
        "env_galcon_neutral_max_cost": "10.0",
        "env_galcon_neutral_min_production": "15.0",
        "env_galcon_neutral_max_production": "100.0",
        "env_galcon_max_episode_steps": "100",
        "env_galcon_enable_fleet_redirection": "false",
    }
    sim_lz = sim_config_from_lightzero_env_cfg(lz_cfg)
    sim_mz = sim_config_from_minizero_cfg(mz_kv)
    assert sim_lz == sim_mz
    assert ladder_filename_for_config(sim_lz) == "g2_200x200_6p_sym_ns0-10_np15-100_t100_noredir.json"

    matched = find_ladder_for_config(sim_lz)
    assert matched is not None
    assert matched.parent == DEFAULT_LADDERS_DIR

    canon = load_canonical_ladder(matched)
    fixed = canon.fixed_elos()
    assert fixed["bot:random"] == pytest.approx(0.0, abs=1e-6)
    assert "bot:hivemind" in fixed
    assert "bot:wafflenn" in fixed
    assert "bot:waffleopt" in fixed
    assert len(canon.bot_rungs) >= 14
    assert len(canon.checkpoint_rungs) >= 9
    assert "ref:sgaz_64ch_rb20_416k" in fixed
    for r in canon.checkpoint_rungs:
        mp = r.resolved_model_path(canon.ladders_dir)
        cp = r.resolved_config_path(canon.ladders_dir)
        assert mp is not None and mp.is_file()
        assert cp is not None and cp.is_file()


def test_fixed_anchor_bt_never_drifts_canonical_bot_ratings():
    fixed = {"bot:random": 0.0, "bot:expand": 284.2, "bot:waffleopt": 835.0}
    matches = [
        MatchRecord("cand", "bot:expand", wins_a=10, draws=0, losses_a=0),
        MatchRecord("cand", "bot:waffleopt", wins_a=8, draws=0, losses_a=8),
    ]
    est = fit_bradley_terry_elo_fixed_anchors(
        player_ids=["bot:random", "bot:expand", "bot:waffleopt", "cand"],
        matches=matches,
        fixed_elos=fixed,
        anchor_id="bot:random",
    )
    assert est["bot:random"].elo == pytest.approx(0.0, abs=1e-9)
    assert est["bot:expand"].elo == pytest.approx(284.2, abs=1e-9)
    assert est["bot:waffleopt"].elo == pytest.approx(835.0, abs=1e-9)
    assert est["bot:waffleopt"].elo_std == 0.0
    assert est["cand"].elo == pytest.approx(835.0, abs=20.0)


def test_register_external_checkpoint_preserves_bot_elos_and_cli_save(tmp_path: Path):
    ladder = EloLadder(anchor_bots=("random", "expand", "waffleopt"), anchor_elo=0.0)
    ladder.record_match("bot:expand", "bot:random", 16, 0, 4)
    ladder.record_match("bot:waffleopt", "bot:expand", 18, 0, 2)
    ladder.fit_ratings()
    sim_cfg = sim_config_from_lightzero_env_cfg(
        {"num_planets": 6, "grid_max_x": 100.0, "grid_max_y": 100.0, "neutral_max_cost": 10.0, "max_episode_steps": 100}
    )
    lpath = tmp_path / ladder_filename_for_config(sim_cfg)
    _save_ladder_file(lpath, ladder, sim_cfg)
    before_waffle = load_canonical_ladder(lpath).fixed_elos()["bot:waffleopt"]

    fake_pt = tmp_path / "src_model.pt"
    fake_cfg = tmp_path / "src_model.cfg"
    fake_pt.write_bytes(b"pt-bytes")
    fake_cfg.write_text("env_galcon_num_planets=6\n", encoding="utf-8")

    reg = register_external_checkpoint(
        lpath,
        player_id="ref:test_ckpt",
        kind="minizero",
        elo=1111.5,
        elo_std=22.0,
        model_path=fake_pt,
        config_path=fake_cfg,
        simulations=50,
    )
    assert reg.player_id == "ref:test_ckpt"

    canon = load_canonical_ladder(lpath)
    assert canon.fixed_elos()["bot:waffleopt"] == pytest.approx(before_waffle, abs=1e-9)
    assert canon.fixed_elos()["ref:test_ckpt"] == pytest.approx(1111.5, abs=1e-6)

    # Re-saving the native ladder via CLI helper must preserve migrated checkpoints
    _save_ladder_file(lpath, ladder, sim_cfg)
    canon2 = load_canonical_ladder(lpath)
    assert "ref:test_ckpt" in canon2.fixed_elos()
    raw = json.loads(lpath.read_text(encoding="utf-8"))
    assert len(raw["checkpoints"]) == 1


def test_curate_benchmark_rungs_deduplicates_all_canonical_ladders():
    """Verify curate_benchmark_rungs() yields a lean, personality-preserving rung set across all 6 canonical ladders."""
    ladder_files = sorted(DEFAULT_LADDERS_DIR.glob("*.json"))
    assert len(ladder_files) >= 6
    for lpath in ladder_files:
        canon = load_canonical_ladder(lpath)
        curated = canon.curate_benchmark_rungs()
        ids = {r.player_id for r in curated}
        bots = [r for r in curated if r.kind == "bot"]
        ckpts = [r for r in curated if r.kind != "bot"]

        # Anchor + personality bots preserved; wafflenn preferred over wafflenn_main; pass excluded
        assert "bot:random" in ids
        assert "bot:sparky" in ids
        assert "bot:waffleopt" in ids or "bot:waffle" in ids
        assert "bot:wafflenn" in ids
        if canon.sim_config.get("allow_redirect", False):
            raw_ids = {r.player_id for r in canon.bot_rungs}
            raw_ckpt_ids = {r.player_id for r in canon.checkpoint_rungs}
            for gz_id in (
                "gz_0.7.3c_pure",
                "gz_0.7.3c_50ms",
                "gz_0.7.3c_mcts50",
                "gz_0.7.4_pure",
                "gz_0.7.4_50ms",
                "gz_0.7.4_mcts50",
                "gz_0.7.4h_pure",
                "gz_0.7.4h_50ms",
                "gz_0.7.4h_mcts50",
                "gz_0.8.0_waffle_pure",
                "gz_0.8.0_waffle_50ms",
                "gz_0.8.0_waffle_mcts50",
                "gz_1.0.0_pure",
                "gz_1.0.0_50ms",
                "gz_1.0.0_mcts50",
            ):
                assert f"bot:{gz_id}" in raw_ids, f"bot:{gz_id} missing from {lpath.name}"
            for gz_id in (
                "gz_0.7.4_pure",
                "gz_0.7.4_50ms",
                "gz_0.7.4_mcts50",
                "gz_0.8.0_waffle_pure",
                "gz_0.8.0_waffle_50ms",
                "gz_0.8.0_waffle_mcts50",
                "gz_1.0.0_pure",
                "gz_1.0.0_50ms",
                "gz_1.0.0_mcts50",
            ):
                assert gz_id in raw_ckpt_ids, f"checkpoint {gz_id} missing from {lpath.name}"
            assert "gz_0.8.0_waffle_mcts50" in ids
            if int(canon.sim_config.get("num_planets", 0)) <= 26:
                assert "gz_1.0.0_mcts50" in ids
            assert "bot:gz_1.0.0_mcts50" not in ids
            assert "bot:gz_0.8.0_waffle_mcts50" not in ids
            assert "bot:gz_0.7.4_mcts50" not in ids
            if "bot:wafflenn_cmb4" in raw_ids:
                assert "bot:wafflenn_cmb4" in ids
                assert "bot:wafflenn_ce1b" not in ids
                assert "bot:wafflenn_im7" not in ids
                assert "bot:wafflenn_im5" not in ids
                assert "bot:wafflenn_nore1b" not in ids
            elif "bot:wafflenn_ce1b" in raw_ids:
                assert "bot:wafflenn_ce1b" in ids
                assert "bot:wafflenn_im7" not in ids
                assert "bot:wafflenn_im5" not in ids
                assert "bot:wafflenn_nore1b" not in ids
            elif "bot:wafflenn_im7" in raw_ids:
                assert "bot:wafflenn_im7" in ids
                assert "bot:wafflenn_im5" not in ids
            else:
                assert "bot:wafflenn_im5" in ids
            if "bot:wafflenn_av1_s5" in raw_ids:
                assert "bot:wafflenn_av1_s5" in ids
            if int(canon.sim_config.get("num_planets", 0)) <= 32:
                # All 12 static Gen 8.5, Gen 8.6, Gen 8.6 Soup4, and Gen 8.7d Soup3 (Hydra + Beam) bots must be
                # calibrated on <=32p redirect ladders, with no legacy unversioned bot:gen8_pure / bot:gen8_search entries.
                assert "bot:gen8_pure" not in raw_ids
                assert "bot:gen8_search" not in raw_ids
                for expected_id in (
                    "bot:gen8_5_pure",
                    "bot:gen8_5_search",
                    "bot:gen8_6_pure",
                    "bot:gen8_6_search",
                    "bot:gen8_6_mcts",
                    "bot:gen8_6_soup4_pure",
                    "bot:gen8_6_soup4_search",
                    "bot:gen8_6_soup4_mcts",
                    "bot:gen8_7d_soup3_pure",
                    "bot:gen8_7d_soup3_search",
                    "bot:gen8_7d_soup3_mcts",
                    "bot:gen8_7d_soup3_beam",
                ):
                    assert expected_id in raw_ids, f"{expected_id} missing from {lpath.name}"
                assert "bot:gen8_5_pure" not in ids
                assert "bot:gen8_6_pure" not in ids
                assert "bot:gen8_7d_soup3_pure" not in ids
                assert "bot:gen8_5_search" not in ids
                assert "bot:gen8_6_search" not in ids
                assert "bot:gen8_6_mcts" not in ids
                assert "bot:gen8_6_soup4_pure" not in ids
                assert "bot:gen8_6_soup4_search" not in ids
                assert "bot:gen8_6_soup4_mcts" not in ids
                assert "bot:gen8_7d_soup3_search" not in ids
                assert "bot:gen8_7d_soup3_mcts" not in ids
                assert "bot:gen8_7d_soup3_beam" not in ids
        assert "bot:wafflenn_main" not in ids
        assert "bot:wafflenn_tun2" not in ids
        assert "bot:wafflenn_ns1" not in ids
        assert "bot:pass" not in ids
        assert 5 <= len(bots) <= 12

        # playable_bot_names() inherits curated roster by default (curate=True)
        default_names = canon.playable_bot_names(include_pass=False, include_mcts=True)
        full_names = canon.playable_bot_names(include_pass=False, include_mcts=True, curate=False)
        assert default_names[0] == "random"
        assert len(default_names) == len(bots)
        assert len(default_names) < len(full_names)
        assert "wafflenn" in default_names
        assert "wafflenn_main" not in default_names

        # Neural checkpoints deduplicated while preserving top 2
        if canon.checkpoint_rungs:
            assert len(ckpts) <= 6
            top2_raw = {r.player_id for r in canon.checkpoint_rungs[-2:]}
            assert top2_raw.issubset(ids)

