"""Tests for Galcon 3 20 Hz multi-player/team replay recording and mode overlays."""

from __future__ import annotations

from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.replay import (
    find_g2_data_dir,
    load_g2_sprites,
    record_g3_match_20hz,
    render_replay_html,
)


def test_load_g2_sprites_includes_multiplayer_and_team_skins() -> None:
    assets = load_g2_sprites(find_g2_data_dir())
    assert "classic" in assets["ships"]
    pack = assets["ships"]["classic"]
    for key in ("p1", "p2", "p3", "p4", "p_purple", "p_orange"):
        assert key in pack and pack[key].startswith("data:image/png;base64,")


def test_record_g3_map_generators_and_render() -> None:
    replays = []
    for gen in ("saand", "philgen3_asym", "philgen3_sym", "philgen3_fair_asym", "classic_g3"):
        rec = record_g3_match_20hz(
            [make_bot("pvp_predict_4aps"), make_bot("pvp_predict_4aps")],
            game_mode="elim",
            map_generator=gen,
            seed=11,
            max_ticks=20,
        )
        assert rec["mode_info"]["map_generator"] == gen
        assert rec["mode_info"]["rules_profile"] == "g3_standard"
        assert len(rec["planets"]) == 24
        assert len(rec["frames"]) > 1
        replays.append(rec)

    html = render_replay_html(replays, g2_data_dir=find_g2_data_dir())
    assert "EMPIRES AREA" in html
    assert "DIVIDE WALL" in html
    assert "p_purple" in html
    assert "PALETTE_BY_SPRITE" in html
    assert "winnerColor" in html
    assert "playerTeamColor" in html


def test_record_g3_all_7_official_modes_metadata_and_events() -> None:
    # 1. Elim (SAAND)
    r_elim = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps"), make_bot("pvp_predict_4aps")],
        game_mode="elim",
        seed=7,
        max_ticks=24,
    )
    assert r_elim["mode_info"]["mode"] == "elim"
    assert len(r_elim["mode_info"]["players"]) == 2

    # 2. FFA (4 players)
    r_ffa = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps") for _ in range(4)],
        game_mode="ffa",
        seed=7,
        max_ticks=24,
    )
    assert r_ffa["mode_info"]["mode"] == "ffa"
    assert len(r_ffa["mode_info"]["players"]) == 4
    assert len(r_ffa["frames"][0]["ps"]) == 4

    # 3. Zap (4 players + Zap Hill + laser trigger with short clock)
    r_zap = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps") for _ in range(4)],
        game_mode="zap",
        seed=7,
        max_ticks=120,
        mode_clock=2.0,
    )
    assert r_zap["mode_info"]["hill_kind"] == "zap"
    assert r_zap["mode_info"]["hill_idx"] >= 0
    assert any("m" in fr and "zl" in fr["m"] for fr in r_zap["frames"])

    # 4. King (4 players + King Hill)
    r_king = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps") for _ in range(4)],
        game_mode="king",
        seed=7,
        max_ticks=40,
    )
    assert r_king["mode_info"]["hill_kind"] == "king"
    assert r_king["mode_info"]["hill_idx"] >= 0

    # 5. Teams (2v2 shared teams)
    r_teams = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps") for _ in range(4)],
        game_mode="teams",
        seed=7,
        max_ticks=24,
    )
    assert r_teams["mode_info"]["shared_teams"] is True
    assert r_teams["mode_info"]["player_teams"] == {"1": 1, "2": 1, "3": 2, "4": 2}
    t_players = {p["id"]: p for p in r_teams["mode_info"]["players"]}
    assert (t_players[1]["team"], t_players[1]["color"], t_players[1]["sprite"]) == (1, "#4A9EFF", "p1")
    assert (t_players[2]["team"], t_players[2]["color"], t_players[2]["sprite"]) == (1, "#A855F7", "p_purple")
    assert (t_players[3]["team"], t_players[3]["color"], t_players[3]["sprite"]) == (2, "#FF5C5C", "p2")
    assert (t_players[4]["team"], t_players[4]["color"], t_players[4]["sprite"]) == (2, "#FB923C", "p_orange")

    # 6. Empires (2v2 Delaunay triangles + shields + dynamic prod)
    r_emp = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps") for _ in range(4)],
        game_mode="empires",
        seed=7,
        max_ticks=24,
    )
    assert len(r_emp["mode_info"]["triangles"]) > 0
    assert len(r_emp["mode_info"]["bases"]) == 4
    assert len(r_emp["frames"][0]["p"][0]) == 4  # [owner, ships10, prod, flags]
    assert "ea" in r_emp["frames"][0]["m"]

    # 7. Divide (mirror wall + shatter event after short clock)
    r_div = record_g3_match_20hz(
        [make_bot("pvp_predict_4aps"), make_bot("pvp_predict_4aps")],
        game_mode="divide",
        seed=7,
        max_ticks=24,
        mode_clock=2.0,
    )
    assert r_div["mode_info"]["mode"] == "divide"
    assert any("m" in fr and "dv" in fr["m"] for fr in r_div["frames"])
    assert any("m" in fr and fr["m"].get("ds") == 1 for fr in r_div["frames"])
