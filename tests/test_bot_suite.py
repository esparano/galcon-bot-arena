"""Structural and smoke tests for the unified ``bot_suite/`` multi-language directory."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent.parent / "bot_suite"

EXPECTED_BOTS = [
    "galconzero_1.0.0",
    "galconzero_0.8.0_waffle",
    "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400",
    "minizero_exp_20p_ms_explore_v2_pct_iter346500",
    "wafflenn_im5_ctl",
    "wafflenn_im7_ctl",
    "wafflenn_av1_s5",
    "wafflenn_ce1b",
    "aclaybrook_gen8_5_lean_v3_pure",
    "aclaybrook_gen8_5_lean_v3_search_v3_clean",
    "aclaybrook_gen8_6_pure",
    "aclaybrook_gen8_6_search_v3",
    "aclaybrook_gen8_6_mcts_v4",
    "aclaybrook_gen8_6_soup4_pure",
    "aclaybrook_gen8_6_soup4_search_v3",
    "aclaybrook_gen8_6_soup4_mcts_v4",
    "aclaybrook_gen8_7d_soup3_pure",
    "aclaybrook_gen8_7d_soup3_search_v3",
    "aclaybrook_gen8_7d_soup3_mcts_v4",
    "aclaybrook_gen8_7d_soup3_beam",
]


def test_bot_suite_directory_layout() -> None:
    assert (SUITE_DIR / "README.md").is_file()
    assert (SUITE_DIR / "benchmark_parity.py").is_file()
    assert (SUITE_DIR / "shared" / "wafflenn_cpp" / "wafflenn_core.hpp").is_file()
    assert (SUITE_DIR / "shared" / "wafflenn_cpp" / "wafflenn_obs.hpp").is_file()
    assert (SUITE_DIR / "shared" / "wafflenn_cpp" / "wafflenn_capi.cpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_core.hpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_sim.hpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_search.hpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_mcts.hpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_beam.hpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_capi.cpp").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_weights.bin").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_6_weights.bin").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_6_soup4_weights.bin").is_file()
    assert (SUITE_DIR / "shared" / "gen8_cpp" / "gen8_7d_soup3_weights.bin").is_file()

    for bot in EXPECTED_BOTS:
        bdir = SUITE_DIR / bot
        assert bdir.is_dir(), f"Missing bot_suite/{bot}"
        assert (bdir / "README.md").is_file()
        assert (bdir / "cpp").is_dir()
        assert (bdir / "python").is_dir()
        assert (bdir / "python" / "bot.py").is_file()
        assert (bdir / "vex").is_dir()


def test_bot_suite_wafflenn_all_languages() -> None:
    for bot in ("wafflenn_im5_ctl", "wafflenn_im7_ctl", "wafflenn_av1_s5", "wafflenn_ce1b"):
        bdir = SUITE_DIR / bot
        assert (bdir / "cpp" / "bot.cpp").is_file()
        assert (bdir / "cpp" / "Makefile").is_file()
        for fn in ("nn.vex", "nnbot.vex", "nnw.vex", "nnw_stubs.vex"):
            assert (bdir / "vex" / fn).is_file(), f"Missing {bot}/vex/{fn}"

        spec = importlib.util.spec_from_file_location(f"suite_{bot}", bdir / "python" / "bot.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.BOT_ID == bot
        inst = mod.create_bot()
        assert inst is not None


def test_bot_suite_minizero_all_languages() -> None:
    for folder, cfg_name in (
        ("galconzero_1.0.0", "galcon_20p_katago_rr_expand_rb.cfg"),
        ("galconzero_0.8.0_waffle", "galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg"),
    ):
        bdir = SUITE_DIR / folder
        assert (bdir / "cpp" / cfg_name).is_file()
        assert (bdir / "python" / "bot.py").is_file()
        for fn in ("mznet.vex", "mzbot.vex", "mzw.vex", "mzw_080w_stubs.vex", "mznet_test.vex", "mzbot_test.vex"):
            assert (bdir / "vex" / fn).is_file(), f"Missing {folder}/vex/{fn}"
        spec = importlib.util.spec_from_file_location(f"suite_{folder}", bdir / "python" / "bot.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.BOT_ID == folder

    mz_v74 = SUITE_DIR / "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400"
    assert (mz_v74 / "cpp" / "exp_20p_v6_pcr_deep_boot_wafflenn.cfg").is_file()
    assert (mz_v74 / "python" / "bot.py").is_file()
    for fn in ("mznet.vex", "mzbot.vex", "mzw.vex", "mznet_test.vex"):
        assert (mz_v74 / "vex" / fn).is_file()

    spec = importlib.util.spec_from_file_location("suite_mz_v74", mz_v74 / "python" / "bot.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.BOT_ID == "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400"

    mz = SUITE_DIR / "minizero_exp_20p_ms_explore_v2_pct_iter346500"
    assert (mz / "cpp" / "exp_20p_ms_explore_v2_pct.cfg").is_file()
    assert (mz / "python" / "bot.py").is_file()
    for fn in ("mznet.vex", "mzbot.vex", "mzw.vex", "mznet_test.vex"):
        assert (mz / "vex" / fn).is_file()


def test_bot_suite_aclaybrook_gen8_all_languages() -> None:
    specs = [
        ("aclaybrook_gen8_5_lean_v3_pure", ("gen8.vex", "gen8bot.vex", "gen8w.vex", "gen8_test.vex")),
        ("aclaybrook_gen8_5_lean_v3_search_v3_clean", ("gen8search.vex", "gen8search_test.vex")),
        ("aclaybrook_gen8_6_pure", ("gen86.vex", "gen86bot.vex", "gen86w.vex", "gen86_test.vex")),
        ("aclaybrook_gen8_6_search_v3", ("gen86search.vex", "gen86search_test.vex")),
        ("aclaybrook_gen8_6_mcts_v4", ("gen86mcts.vex", "gen86mcts_test.vex")),
        ("aclaybrook_gen8_6_soup4_pure", ("gen86soup4.vex", "gen86soup4bot.vex", "gen86soup4w.vex", "gen86soup4_test.vex")),
        ("aclaybrook_gen8_6_soup4_search_v3", ("gen86soup4search.vex", "gen86soup4search_test.vex")),
        ("aclaybrook_gen8_6_soup4_mcts_v4", ("gen86soup4mcts.vex", "gen86soup4mcts_test.vex")),
        ("aclaybrook_gen8_7d_soup3_pure", ("gen87dsoup3.vex", "gen87dsoup3bot.vex", "gen87dsoup3w.vex", "gen87dsoup3_test.vex")),
        ("aclaybrook_gen8_7d_soup3_search_v3", ("gen87dsoup3search.vex", "gen87dsoup3search_test.vex")),
        ("aclaybrook_gen8_7d_soup3_mcts_v4", ("gen87dsoup3mcts.vex", "gen87dsoup3mcts_test.vex")),
        ("aclaybrook_gen8_7d_soup3_beam", ("gen87dsoup3beam.vex", "gen87dsoup3beam_test.vex")),
    ]
    for bot, vex_files in specs:
        bdir = SUITE_DIR / bot
        assert (bdir / "cpp" / "bot.cpp").is_file()
        assert (bdir / "cpp" / "Makefile").is_file()
        assert (bdir / "python" / "bot.py").is_file()
        for fn in vex_files:
            assert (bdir / "vex" / fn).is_file(), f"Missing {bot}/vex/{fn}"
        spec = importlib.util.spec_from_file_location(f"suite_{bot}", bdir / "python" / "bot.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.BOT_ID == bot
