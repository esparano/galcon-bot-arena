"""Tests for the shared 20 Hz HTML replay viewer and simultaneous SimArena."""

from __future__ import annotations

from typing import List

from galcon_bot_arena.arena import BotSpec, SimArena
from galcon_bot_arena.cli import main as cli_main, parse_match_spec, parse_seeds
from galcon_bot_arena.replay import (
    BUNDLED_ASSETS_DIR,
    load_g2_sprites,
    record_sim_match_20hz,
    render_replay_html,
)
from galcon_bot_arena.sim import GalconSim, Order, RedirOrder, SendOrder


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


class _RedirectingBot:
    """Sends a fleet on tick 0, then redirects it to another planet on tick 1."""

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        mine = [p for p in sim.planets.values() if p.owner == player]
        others = [p for p in sim.planets.values() if p.owner != player]
        if not mine or len(others) < 2:
            return []
        if sim.tick == 0:
            return [SendOrder(src_id=mine[0].id, dst_id=others[0].id, percent=50)]
        if sim.tick == 1:
            my_fleets = [f for f in sim.fleets.values() if f.owner == player]
            if my_fleets and my_fleets[0].target != others[1].id:
                return [RedirOrder(fleet_id=my_fleets[0].id, dst_id=others[1].id)]
        return []


def test_replay_records_and_renders_redirect_events(tmp_path) -> None:
    b1 = _RedirectingBot()
    b2 = _PassBot()
    rec = record_sim_match_20hz(
        b1.act,
        b2.act,
        p1_name="redir_bot",
        p2_name="pass",
        seed=7,
        num_planets=8,
        max_ticks=10,
        allow_redirect=True,
    )
    assert rec["sends"] == [1, 0]
    assert rec["redirects"] == [1, 0]
    redir_frames = [f for f in rec["frames"] if f.get("r")]
    assert len(redir_frames) == 1
    rd = redir_frames[0]["r"][0]
    assert len(rd) == 7  # [player, fid, fx10, fy10, old_idx, new_idx, ships10]
    assert rd[0] == 1
    assert rd[4] != rd[5]

    html = render_replay_html([rec], g2_data_dir=tmp_path / "missing_g2")
    assert "chkRedirects" in html
    assert "redirColor" in html


def test_cli_parsers_and_subcommands(tmp_path, capsys) -> None:
    assert parse_seeds("100..102") == [100, 101, 102]
    assert parse_seeds("1,3-5") == [1, 3, 4, 5]
    assert parse_match_spec("waffleopt:sparkyn:100") == ("waffleopt", "sparkyn", 100)
    assert parse_match_spec("mcts:16 vs hivemind@108") == ("mcts:16", "hivemind", 108)
    assert parse_match_spec("greedy/pass", default_seed=42) == ("greedy", "pass", 42)

    assert cli_main(["bots"]) == 0
    out = capsys.readouterr().out
    assert "Registered bots" in out
    assert "waffleopt" in out

    rep_html = tmp_path / "cli_replay.html"
    assert (
        cli_main(
            [
                "replay",
                "--match",
                "random:pass:42",
                "--planets",
                "8",
                "--max-ticks",
                "20",
                "--out",
                str(rep_html),
            ]
        )
        == 0
    )
    assert rep_html.is_file()
    assert "random vs pass (seed 42)" in rep_html.read_text(encoding="utf-8")

    rr_json = tmp_path / "rr.json"
    rr_html = tmp_path / "rr.html"
    assert (
        cli_main(
            [
                "tournament",
                "--bots",
                "random,pass",
                "--seeds",
                "10..11",
                "--planets",
                "8",
                "--max-ticks",
                "40",
                "--workers",
                "1",
                "--json-out",
                str(rr_json),
                "--replays-out",
                str(rr_html),
                "--num-replays",
                "1",
            ]
        )
        == 0
    )
    assert rr_json.is_file()
    assert rr_html.is_file()


def test_sim_arena_run_pairs_sharded_matches_serial() -> None:
    from galcon_bot_arena.bots import make_bot_spec

    pairs = [(make_bot_spec("greedy"), make_bot_spec("random"))]
    seeds = [10, 11, 12, 13]
    serial = SimArena(num_planets=8, max_ticks=60, max_workers=1).run_pairs(pairs, seeds=seeds)
    sharded = SimArena(num_planets=8, max_ticks=60, max_workers=4).run_pairs(pairs, seeds=seeds)
    assert len(serial) == len(sharded) == 1
    assert (serial[0].wins_a, serial[0].draws, serial[0].losses_a) == (
        sharded[0].wins_a,
        sharded[0].draws,
        sharded[0].losses_a,
    )


def test_cli_ladder_calibrate_eval_and_show(tmp_path, capsys) -> None:
    import json
    import pytest

    ladder_file = tmp_path / "elo_ladder.json"
    # 1. Initial calibration
    assert (
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ladder_file),
                "--bots",
                "random,pass,greedy",
                "--seeds",
                "10..11",
                "--planets",
                "8",
                "--max-ticks",
                "40",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    assert ladder_file.is_file()
    d1 = json.loads(ladder_file.read_text(encoding="utf-8"))
    n_matches_1 = len(d1["ladder"]["matches"])
    assert n_matches_1 == 3  # C(3, 2)

    # 2. Incompatible sim_config without --reset should raise ValueError
    with pytest.raises(ValueError, match="sim_config"):
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ladder_file),
                "--bots",
                "random,greedy",
                "--seeds",
                "12",
                "--planets",
                "12",
                "--max-ticks",
                "40",
                "--workers",
                "1",
            ]
        )

    # 3. Incremental calibration appends matches
    assert (
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ladder_file),
                "--bots",
                "random,pass,greedy",
                "--seeds",
                "12",
                "--planets",
                "8",
                "--max-ticks",
                "40",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    d2 = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert len(d2["ladder"]["matches"]) == 6

    # 4. Dry-run eval does not mutate saved ladder file
    assert (
        cli_main(
            [
                "ladder",
                "eval",
                "arcade",
                "--as",
                "arcade_dry",
                "--file",
                str(ladder_file),
                "--opponents",
                "auto",
                "--num-opponents",
                "2",
                "--seeds",
                "20",
                "--workers",
                "1",
                "--dry-run",
            ]
        )
        == 0
    )
    d_dry = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert "arcade_dry" not in d_dry["ladder"]["players"]
    assert len(d_dry["ladder"]["matches"]) == 6

    # 5. Persisted eval records candidate + optional eval replay HTML
    eval_html = tmp_path / "eval_replays.html"
    assert (
        cli_main(
            [
                "ladder",
                "eval",
                "arcade",
                "--as",
                "arcade_v1",
                "--file",
                str(ladder_file),
                "--opponents",
                "greedy,random",
                "--seeds",
                "21",
                "--workers",
                "1",
                "--replays-out",
                str(eval_html),
                "--num-replays",
                "1",
            ]
        )
        == 0
    )
    d3 = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert "arcade_v1" in d3["ladder"]["players"]
    assert len(d3["ladder"]["matches"]) == 8
    assert eval_html.is_file()

    # 6. Show command renders leaderboard & eval history
    capsys.readouterr()
    assert cli_main(["ladder", "show", "--file", str(ladder_file)]) == 0
    out = capsys.readouterr().out
    assert "arcade_v1" in out
    assert "bot:greedy" in out
    assert "Recent evaluations:" in out

    # 7. Auto-derived ladder filenames encode full map/rules config (including sym vs asym, redir vs noredir)
    from galcon_bot_arena.cli import (
        _resolve_ladder_path,
        build_parser,
    )

    p = build_parser()
    assert (
        str(_resolve_ladder_path(p.parse_args(["ladder", "show"]))).replace("\\", "/")
        == "ladders/g2_480x320_16p_sym_ns0-45_np15-100_t240_redir.json"
    )
    assert (
        str(_resolve_ladder_path(p.parse_args(["ladder", "show", "--no-redirect"]))).replace("\\", "/")
        == "ladders/g2_480x320_16p_sym_ns0-45_np15-100_t240_noredir.json"
    )
    assert (
        str(
            _resolve_ladder_path(
                p.parse_args(
                    [
                        "ladder",
                        "show",
                        "--width",
                        "600",
                        "--height",
                        "400",
                        "--planets",
                        "24",
                        "--asymmetric",
                        "--neutral-ships-min",
                        "5",
                        "--neutral-ships-max",
                        "50",
                        "--neutral-prod-min",
                        "20",
                        "--neutral-prod-max",
                        "80",
                        "--home-ships",
                        "120",
                        "--max-ticks",
                        "300",
                    ]
                )
            )
        ).replace("\\", "/")
        == "ladders/g2_600x400_24p_asym_ns5-50_np20-80_h120-100_t300_redir.json"
    )

    # 7b. ladder list displays saved ladders in a directory
    capsys.readouterr()
    assert cli_main(["ladder", "list", "--dir", str(tmp_path)]) == 0
    list_out = capsys.readouterr().out
    assert "elo_ladder.json" in list_out
    assert "Saved ladders" in list_out

    # 8. Mismatched width or neutral cost range must also be rejected on existing ladder
    with pytest.raises(ValueError, match="sim_config"):
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ladder_file),
                "--bots",
                "random,greedy",
                "--seeds",
                "13",
                "--planets",
                "8",
                "--width",
                "600",
                "--max-ticks",
                "40",
                "--workers",
                "1",
            ]
        )
    with pytest.raises(ValueError, match="sim_config"):
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ladder_file),
                "--bots",
                "random,greedy",
                "--seeds",
                "13",
                "--planets",
                "8",
                "--neutral-ships-max",
                "60",
                "--max-ticks",
                "40",
                "--workers",
                "1",
            ]
        )


def test_generate_galcon_map_custom_bounds_and_neutral_ranges() -> None:
    from galcon_bot_arena.sim import generate_galcon_map

    for sym in (True, False):
        planets = generate_galcon_map(
            seed=99,
            num_planets=12,
            width=640.0,
            height=400.0,
            home_ships=120.0,
            home_prod=90.0,
            neutral_ships_min=10,
            neutral_ships_max=20,
            neutral_prod_min=30,
            neutral_prod_max=60,
            symmetric=sym,
        )
        assert len(planets) == 12
        homes = [p for p in planets if p.owner != 0]
        neutrals = [p for p in planets if p.owner == 0]
        assert len(homes) == 2
        assert all(p.ships == 120.0 and p.production == 90.0 for p in homes)
        assert all(10.0 <= p.ships <= 20.0 for p in neutrals)
        assert all(30.0 <= p.production <= 60.0 for p in neutrals)
        assert all(0.0 <= p.x <= 640.0 and 0.0 <= p.y <= 400.0 for p in planets)


def test_map_density_and_auto_size_presets() -> None:
    import pytest
    from galcon_bot_arena.sim import (
        MAP_AUTO_SIZE_PRESETS,
        MAP_DENSITY_PRESETS,
        GalconSim,
        generate_galcon_map,
        resolve_map_dimensions,
    )

    # Legacy default stays 480x320.
    assert resolve_map_dimensions(num_planets=16) == (480.0, 320.0)
    assert resolve_map_dimensions(num_planets=24, width=600.0, height=400.0) == (600.0, 400.0)

    # Exact official G2 mod_botwar standard/large dimensions from 9800 u^2/planet at 3:2.
    assert resolve_map_dimensions(num_planets=48, auto_size="g2_botwar") == (840.0, 560.0)
    assert resolve_map_dimensions(num_planets=65, symmetric=False, auto_size="g2_botwar") == (977.0, 652.0)
    # Small-map floor prevents tiny N from collapsing.
    assert resolve_map_dimensions(num_planets=4, auto_size="g2_botwar") == (300.0, 200.0)

    # Tight 1v1 preset & numeric density with custom aspect ratio.
    assert resolve_map_dimensions(num_planets=24, auto_size="g2_1v1") == (502.0, 335.0)
    assert resolve_map_dimensions(num_planets=24, density="tight") == (502.0, 335.0)
    assert resolve_map_dimensions(num_planets=24, auto_size=True, density=12000.0, aspect_ratio=4.0 / 3.0) == (
        620.0,
        465.0,
    )

    # Every named density preset & auto-size preset places all 24 planets cleanly.
    for d_name in MAP_DENSITY_PRESETS:
        w, h = resolve_map_dimensions(num_planets=24, density=d_name)
        planets = generate_galcon_map(seed=17, num_planets=24, density=d_name)
        assert len(planets) == 24
        assert all(0.0 <= p.x <= w and 0.0 <= p.y <= h for p in planets)

    for a_name in MAP_AUTO_SIZE_PRESETS:
        w, h = resolve_map_dimensions(num_planets=24, auto_size=a_name)
        sim = GalconSim.create(seed=17, num_planets=24, auto_size=a_name)
        assert (sim.width, sim.height) == (w, h)
        assert len(sim.planets) == 24

    # SimArena & record_sim_match_20hz accept density/auto_size directly.
    arena = SimArena(num_planets=24, auto_size="g2_1v1", max_ticks=20, max_workers=1)
    assert (arena.sim_kwargs["width"], arena.sim_kwargs["height"]) == (502.0, 335.0)

    rec = record_sim_match_20hz(
        _PassBot().act,
        _PassBot().act,
        seed=5,
        num_planets=24,
        density="open",
        max_ticks=5,
    )
    assert len(rec["planets"]) == 24

    # Validation checks.
    with pytest.raises(ValueError, match="Cannot specify explicit width/height"):
        resolve_map_dimensions(num_planets=24, width=600.0, density="tight")
    with pytest.raises(ValueError, match="Cannot specify explicit width/height"):
        resolve_map_dimensions(num_planets=24, height=400.0, auto_size=True)
    with pytest.raises(ValueError, match="Unknown density preset"):
        resolve_map_dimensions(num_planets=24, density="nonexistent")
    with pytest.raises(ValueError, match="Unknown auto_size preset"):
        resolve_map_dimensions(num_planets=24, auto_size="nonexistent")
    with pytest.raises(ValueError, match="Invalid density"):
        resolve_map_dimensions(num_planets=24, density=0.5)
    with pytest.raises(ValueError, match="Invalid aspect_ratio"):
        resolve_map_dimensions(num_planets=24, auto_size=True, aspect_ratio=0.1)


def test_cli_density_and_auto_size_args() -> None:
    import pytest
    from galcon_bot_arena.cli import _resolve_ladder_path, build_parser

    p = build_parser()
    assert (
        str(_resolve_ladder_path(p.parse_args(["ladder", "show", "--planets", "48", "--auto-size"]))).replace("\\", "/")
        == "ladders/g2_840x560_48p_sym_ns0-45_np15-100_t240_redir.json"
    )
    assert (
        str(
            _resolve_ladder_path(p.parse_args(["ladder", "show", "--planets", "24", "--auto-size", "g2_1v1"]))
        ).replace("\\", "/")
        == "ladders/g2_502x335_24p_sym_ns0-45_np15-100_t240_redir.json"
    )
    assert (
        str(_resolve_ladder_path(p.parse_args(["ladder", "show", "--planets", "24", "--density", "tight"]))).replace(
            "\\", "/"
        )
        == "ladders/g2_502x335_24p_sym_ns0-45_np15-100_t240_redir.json"
    )
    assert (
        str(_resolve_ladder_path(p.parse_args(["ladder", "show", "--planets", "24", "--density", "12000"]))).replace(
            "\\", "/"
        )
        == "ladders/g2_657x438_24p_sym_ns0-45_np15-100_t240_redir.json"
    )
    with pytest.raises(ValueError, match="Cannot specify explicit width/height"):
        _resolve_ladder_path(p.parse_args(["ladder", "show", "--width", "600", "--density", "tight"]))


def test_cli_ladder_no_save_checkpoints_and_pruning(tmp_path, capsys) -> None:
    import json
    import pytest

    # 1. Calibrate a normal ladder and evaluate 3 checkpoints of the same bot
    ladder_file = tmp_path / "train_ladder.json"
    assert (
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ladder_file),
                "--bots",
                "random,pass,greedy",
                "--seeds",
                "10..11",
                "--planets",
                "8",
                "--max-ticks",
                "40",
                "--workers",
                "1",
            ]
        )
        == 0
    )

    for label in ("arcade_v1", "arcade_v2"):
        assert (
            cli_main(
                [
                    "ladder",
                    "eval",
                    "arcade",
                    "--as",
                    label,
                    "--file",
                    str(ladder_file),
                    "--opponents",
                    "random,greedy",
                    "--seeds",
                    "20",
                    "--workers",
                    "1",
                ]
            )
            == 0
        )

    # 2. --no-save-checkpoint logs eval_history & last_candidate_elo without persisting checkpoint or matches
    d_before = json.loads(ladder_file.read_text(encoding="utf-8"))
    matches_before = len(d_before["ladder"]["matches"])
    assert (
        cli_main(
            [
                "ladder",
                "eval",
                "arcade",
                "--as",
                "arcade_ephemeral",
                "--file",
                str(ladder_file),
                "--opponents",
                "random,greedy",
                "--seeds",
                "21",
                "--workers",
                "1",
                "--no-save-checkpoint",
            ]
        )
        == 0
    )
    d_eph = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert "arcade_ephemeral" not in d_eph["ladder"]["players"]
    assert len(d_eph["ladder"]["matches"]) == matches_before
    assert d_eph["ladder"]["eval_history"][-1]["player_id"] == "arcade_ephemeral"
    assert d_eph["ladder"]["eval_history"][-1]["saved_checkpoint"] is False

    # 3. --no-save (alias for --dry-run) does not touch JSON at all
    hist_len = len(d_eph["ladder"]["eval_history"])
    assert (
        cli_main(
            [
                "ladder",
                "eval",
                "arcade",
                "--as",
                "arcade_nosave",
                "--file",
                str(ladder_file),
                "--opponents",
                "random,greedy",
                "--seeds",
                "22",
                "--workers",
                "1",
                "--no-save",
            ]
        )
        == 0
    )
    d_nosave = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert "arcade_nosave" not in d_nosave["ladder"]["players"]
    assert len(d_nosave["ladder"]["eval_history"]) == hist_len

    # 4. eval with --prune-keep-latest 1 --prune-keep-best 0 keeps only the newly saved checkpoint
    assert (
        cli_main(
            [
                "ladder",
                "eval",
                "arcade",
                "--as",
                "arcade_v3",
                "--file",
                str(ladder_file),
                "--opponents",
                "random,greedy",
                "--seeds",
                "23",
                "--workers",
                "1",
                "--prune-keep-latest",
                "1",
                "--prune-keep-best",
                "0",
            ]
        )
        == 0
    )
    d_pruned = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert "arcade_v3" in d_pruned["ladder"]["players"]
    assert "arcade_v1" not in d_pruned["ladder"]["players"]
    assert "arcade_v2" not in d_pruned["ladder"]["players"]

    # 5. Standalone `ladder prune` with --dry-run and real removal (--players / --bot)
    assert (
        cli_main(
            [
                "ladder",
                "prune",
                "--file",
                str(ladder_file),
                "--bot",
                "arcade",
                "--keep-latest",
                "0",
                "--keep-best",
                "0",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "arcade_v3" in json.loads(ladder_file.read_text(encoding="utf-8"))["ladder"]["players"]

    with pytest.raises(ValueError, match="Cannot combine --players"):
        cli_main(["ladder", "prune", "--file", str(ladder_file), "--players", "arcade_v3", "--bot", "arcade"])

    assert (
        cli_main(
            [
                "ladder",
                "prune",
                "--file",
                str(ladder_file),
                "--players",
                "arcade_v3",
            ]
        )
        == 0
    )
    d_after_prune = json.loads(ladder_file.read_text(encoding="utf-8"))
    assert "arcade_v3" not in d_after_prune["ladder"]["players"]
    assert len(d_after_prune["ladder"]["matches"]) == 3  # back to original calibration matches

    # 6. Calibrate ladder with --no-save-checkpoints disables checkpoint persistence by default
    ephemeral_ladder = tmp_path / "no_ckpt_ladder.json"
    assert (
        cli_main(
            [
                "ladder",
                "calibrate",
                "--file",
                str(ephemeral_ladder),
                "--bots",
                "random,greedy",
                "--seeds",
                "10..11",
                "--planets",
                "8",
                "--max-ticks",
                "40",
                "--workers",
                "1",
                "--no-save-checkpoints",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "ladder",
                "eval",
                "arcade",
                "--as",
                "arcade_auto_transient",
                "--file",
                str(ephemeral_ladder),
                "--opponents",
                "random,greedy",
                "--seeds",
                "20",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    d_nc = json.loads(ephemeral_ladder.read_text(encoding="utf-8"))
    assert d_nc["ladder"]["save_checkpoints"] is False
    assert "arcade_auto_transient" not in d_nc["ladder"]["players"]
    assert len(d_nc["ladder"]["matches"]) == 1
    assert d_nc["ladder"]["eval_history"][-1]["saved_checkpoint"] is False

    # `ladder show` prints [unsaved] tag cleanly
    capsys.readouterr()
    assert cli_main(["ladder", "show", "--file", str(ephemeral_ladder)]) == 0
    assert "[unsaved]" in capsys.readouterr().out


def test_replay_estimated_values_and_resign_threshold() -> None:
    from galcon_bot_arena.replay import record_sim_match_20hz, render_replay_html

    def _val_fn(sim):
        s1 = max(1.0, float(sim.total_ships(1)))
        s2 = max(1.0, float(sim.total_ships(2)))
        adv = (s1 - s2) / (s1 + s2)
        return (adv, -adv)

    rep = record_sim_match_20hz(
        lambda sim, p: [],
        lambda sim, p: [],
        seed=42,
        num_planets=6,
        max_ticks=8,
        value_fn=_val_fn,
        resign_threshold=-0.95,
        value_label="Test Value Curve",
    )
    assert rep["resign_threshold"] == -0.95
    assert rep["value_label"] == "Test Value Curve"
    assert all("v" in fr and len(fr["v"]) == 2 for fr in rep["frames"])
    html = render_replay_html([rep])
    assert "valueSparkCanvas" in html
    assert "hudP1Val" in html and "hudP2Val" in html
    assert "Test Value Curve" in html
