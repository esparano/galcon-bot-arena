"""Unified bot factory and ``SimArena`` ``BotSpec`` builder for ``galcon_bots``."""

from __future__ import annotations

from typing import Any, Dict, List

from galcon_bot_arena.arena import BotSpec

from galcon_bot_arena.bots.aclaybrook import (
    AClaybrookGen8Bot,
    GEN8_5_PURE_VERSION,
    GEN8_5_SEARCH_VERSION,
    GEN8_6_MCTS_VERSION,
    GEN8_6_PURE_VERSION,
    GEN8_6_SEARCH_VERSION,
    GEN8_6_SOUP4_MCTS_VERSION,
    GEN8_6_SOUP4_PURE_VERSION,
    GEN8_6_SOUP4_SEARCH_VERSION,
    GEN8_7D_SOUP3_BEAM_VERSION,
    GEN8_7D_SOUP3_MCTS_VERSION,
    GEN8_7D_SOUP3_PURE_VERSION,
    GEN8_7D_SOUP3_SEARCH_VERSION,
)
from galcon_bot_arena.bots.base import PassBot, RandomSimBot
from galcon_bot_arena.bots.cpp import CPP_BOT_KINDS, CPP_BOT_TYPES, GalconSimCppBot
from galcon_bot_arena.bots.galconzero import (
    GZ_0_7_3C_50MS_VERSION,
    GZ_0_7_3C_MCTS50_VERSION,
    GZ_0_7_3C_PURE_VERSION,
    GZ_0_7_4_50MS_VERSION,
    GZ_0_7_4_MCTS50_VERSION,
    GZ_0_7_4_PURE_VERSION,
    GZ_0_7_4H_50MS_VERSION,
    GZ_0_7_4H_MCTS50_VERSION,
    GZ_0_7_4H_PURE_VERSION,
    GZ_0_8_0_WAFFLE_50MS_VERSION,
    GZ_0_8_0_WAFFLE_MCTS50_VERSION,
    GZ_0_8_0_WAFFLE_PURE_VERSION,
    GZ_0_9_0_50MS_VERSION,
    GZ_0_9_0_MCTS50_VERSION,
    GZ_0_9_0_PURE_VERSION,
    GZ_0_10_1_50MS_VERSION,
    GZ_0_10_1_MCTS50_VERSION,
    GZ_0_10_1_PURE_VERSION,
    GalconZeroBot,
)
from galcon_bot_arena.bots.hivemind import HIVEMIND_VERSION_OFF, HIVEMIND_VERSION_ON, HiveMindBot
from galcon_bot_arena.bots.mcts import GalconSimMCTSBot
from galcon_bot_arena.bots.pvp_predict import (
    PVP_PREDICT_1APS_VERSION,
    PVP_PREDICT_4APS_VERSION,
    PVPPredictBot,
)
from galcon_bot_arena.bots.wafflenn import (
    AV1_S5_WEIGHTS_PATH,
    CE1B_WEIGHTS_PATH,
    CF1_A_WEIGHTS_PATH,
    CF2_B_WEIGHTS_PATH,
    CMB4_WEIGHTS_PATH,
    EXPAND1_WEIGHTS_PATH,
    IM5_CTL_WEIGHTS_PATH,
    IM7_CTL_WEIGHTS_PATH,
    NORE1B_WEIGHTS_PATH,
    NS1_WEIGHTS_PATH,
    TUN2_WEIGHTS_PATH,
    WAFFLENN_AV1_S5_VERSION,
    WAFFLENN_CE1B_VERSION,
    WAFFLENN_CF1_A_VERSION,
    WAFFLENN_CF2_B_VERSION,
    WAFFLENN_CMB4_VERSION,
    WAFFLENN_EXPAND1_VERSION,
    WAFFLENN_IM5_VERSION,
    WAFFLENN_IM7_VERSION,
    WAFFLENN_MAIN_ONLY_VERSION,
    WAFFLENN_NORE1B_VERSION,
    WAFFLENN_NS1_VERSION,
    WAFFLENN_TUN2_VERSION,
    WAFFLENN_VERSION,
    WaffleNNBot,
)

BOT_VERSIONS: Dict[str, str] = {
    "pass": "baseline",
    "random": "baseline",
    "mcts": "PUCT MCTS (32 sims)",
    "hivemind": f"v{HIVEMIND_VERSION_ON} / {HIVEMIND_VERSION_OFF}",
    "wafflenn": WAFFLENN_VERSION,
    "wafflenn_main": WAFFLENN_MAIN_ONLY_VERSION,
    "wafflenn_im5": WAFFLENN_IM5_VERSION,
    "wafflenn_im7": WAFFLENN_IM7_VERSION,
    "wafflenn_av1_s5": WAFFLENN_AV1_S5_VERSION,
    "wafflenn_expand1": WAFFLENN_EXPAND1_VERSION,
    "wafflenn_ce1b": WAFFLENN_CE1B_VERSION,
    "wafflenn_cmb4": WAFFLENN_CMB4_VERSION,
    "wafflenn_cf1_a": WAFFLENN_CF1_A_VERSION,
    "wafflenn_cf2_b": WAFFLENN_CF2_B_VERSION,
    "wafflenn_nore1b": WAFFLENN_NORE1B_VERSION,
    "wafflenn_tun2": WAFFLENN_TUN2_VERSION,
    "wafflenn_ns1": WAFFLENN_NS1_VERSION,
    "gen8_5_pure": GEN8_5_PURE_VERSION,
    "gen8_5_search": GEN8_5_SEARCH_VERSION,
    "gen8_6_pure": GEN8_6_PURE_VERSION,
    "gen8_6_search": GEN8_6_SEARCH_VERSION,
    "gen8_6_mcts": GEN8_6_MCTS_VERSION,
    "gen8_6_soup4_pure": GEN8_6_SOUP4_PURE_VERSION,
    "gen8_6_soup4_search": GEN8_6_SOUP4_SEARCH_VERSION,
    "gen8_6_soup4_mcts": GEN8_6_SOUP4_MCTS_VERSION,
    "gen8_7d_soup3_pure": GEN8_7D_SOUP3_PURE_VERSION,
    "gen8_7d_soup3_search": GEN8_7D_SOUP3_SEARCH_VERSION,
    "gen8_7d_soup3_mcts": GEN8_7D_SOUP3_MCTS_VERSION,
    "gen8_7d_soup3_beam": GEN8_7D_SOUP3_BEAM_VERSION,
    "gz_0.7.3c_pure": GZ_0_7_3C_PURE_VERSION,
    "gz_0.7.3c_50ms": GZ_0_7_3C_50MS_VERSION,
    "gz_0.7.3c_mcts50": GZ_0_7_3C_MCTS50_VERSION,
    "gz_0.7.4_pure": GZ_0_7_4_PURE_VERSION,
    "gz_0.7.4_50ms": GZ_0_7_4_50MS_VERSION,
    "gz_0.7.4_mcts50": GZ_0_7_4_MCTS50_VERSION,
    "gz_0.7.4h_pure": GZ_0_7_4H_PURE_VERSION,
    "gz_0.7.4h_50ms": GZ_0_7_4H_50MS_VERSION,
    "gz_0.7.4h_mcts50": GZ_0_7_4H_MCTS50_VERSION,
    "gz_0.8.0_waffle_pure": GZ_0_8_0_WAFFLE_PURE_VERSION,
    "gz_0.8.0_waffle_50ms": GZ_0_8_0_WAFFLE_50MS_VERSION,
    "gz_0.8.0_waffle_mcts50": GZ_0_8_0_WAFFLE_MCTS50_VERSION,
    "gz_0.9.0_pure": GZ_0_9_0_PURE_VERSION,
    "gz_0.9.0_50ms": GZ_0_9_0_50MS_VERSION,
    "gz_0.9.0_mcts50": GZ_0_9_0_MCTS50_VERSION,
    "gz_0.10.1_pure": GZ_0_10_1_PURE_VERSION,
    "gz_0.10.1_50ms": GZ_0_10_1_50MS_VERSION,
    "gz_0.10.1_mcts50": GZ_0_10_1_MCTS50_VERSION,
    "waffle": "waffle3z (waffle.lua)",
    "waffleopt": "waffle3z-opt (GalconModVault)",
    "sparky": "Sparky v1.6 (4Hz FIFO)",
    "sparkyn": "Sparky v1.6 (native)",
    "greedy": "arena-baseline",
    "expand": "arena-baseline",
    "pressure": "arena-baseline",
    "arcade": "arena-baseline",
    "counter": "waffle3z + rush-counter",
    "pvp_predict": PVP_PREDICT_1APS_VERSION,
    "pvp_predict_4aps": PVP_PREDICT_4APS_VERSION,
}


def get_bot_version(name: str) -> str:
    """Return a concise human-readable version/provenance string for a registered bot spec."""
    key = str(name).strip().lower()
    if key in BOT_VERSIONS:
        return BOT_VERSIONS[key]
    if key in ("waffle_nn", "waffle-nn"):
        return WAFFLENN_VERSION
    if key in ("wafflenn-main", "wafflenn:main"):
        return WAFFLENN_MAIN_ONLY_VERSION
    if key in ("wafflenn-im5", "wafflenn:im5", "wafflenn_im5_ctl", "im5_ctl"):
        return WAFFLENN_IM5_VERSION
    if key in ("wafflenn-im7", "wafflenn:im7", "wafflenn_im7_ctl", "im7_ctl"):
        return WAFFLENN_IM7_VERSION
    if key in ("wafflenn-av1-s5", "wafflenn:av1_s5", "av1_s5", "av1-s5"):
        return WAFFLENN_AV1_S5_VERSION
    if key in ("wafflenn-expand1", "wafflenn:expand1", "expand1", "expanding_net"):
        return WAFFLENN_EXPAND1_VERSION
    if key in ("wafflenn-ce1b", "wafflenn:ce1b", "ce1b"):
        return WAFFLENN_CE1B_VERSION
    if key in ("wafflenn-cmb4", "wafflenn:cmb4", "cmb4"):
        return WAFFLENN_CMB4_VERSION
    if key in ("wafflenn-cf1-a", "wafflenn:cf1_a", "cf1_a", "cf1-a", "one_fleet_net", "onefleet_net"):
        return WAFFLENN_CF1_A_VERSION
    if key in ("wafflenn-cf2-b", "wafflenn:cf2_b", "cf2_b", "cf2-b", "two_fleet_net", "twofleet_net"):
        return WAFFLENN_CF2_B_VERSION
    if key in ("wafflenn-nore1b", "wafflenn:nore1b", "nore1b", "noreinforce_net", "no_reinforce_net"):
        return WAFFLENN_NORE1B_VERSION
    if key in ("wafflenn-tun2", "wafflenn:tun2", "tun2", "limited_net"):
        return WAFFLENN_TUN2_VERSION
    if key in ("wafflenn-ns1", "wafflenn:ns1", "ns1", "nocounts_net"):
        return WAFFLENN_NS1_VERSION
    if key in (
        "gen8_5_pure",
        "gen8.5_pure",
        "gen8_5_lean_v3_pure",
        "aclaybrook_gen8_5_pure",
        "aclaybrook_gen8_5_lean_v3_pure",
        # Legacy bare aliases strictly pinned to frozen Gen 8.5 (never a moving target)
        "gen8_pure",
        "gen8",
        "gen8-pure",
        "gen8:pure",
        "aclaybrook_gen8",
        "aclaybrook-gen8",
        "aclaybrook_gen8_pure",
    ):
        return GEN8_5_PURE_VERSION
    if key in (
        "gen8_5_search",
        "gen8.5_search",
        "gen8_5_lean_v3_search",
        "gen8_5_lean_v3_search_v3_clean",
        "aclaybrook_gen8_5_search",
        "aclaybrook_gen8_5_lean_v3_search",
        "aclaybrook_gen8_5_lean_v3_search_v3_clean",
        # Legacy bare aliases strictly pinned to frozen Gen 8.5 (never a moving target)
        "gen8_search",
        "gen8-search",
        "gen8:search",
        "aclaybrook_gen8_search",
        "aclaybrook-gen8-search",
    ):
        return GEN8_5_SEARCH_VERSION
    if key in (
        "gen8_6_pure",
        "gen8.6_pure",
        "gen8-6-pure",
        "aclaybrook_gen8_6_pure",
    ):
        return GEN8_6_PURE_VERSION
    if key in (
        "gen8_6_search",
        "gen8.6_search",
        "gen8-6-search",
        "gen8_6_search_v3",
        "aclaybrook_gen8_6_search",
        "aclaybrook_gen8_6_search_v3",
    ):
        return GEN8_6_SEARCH_VERSION
    if key in (
        "gen8_6_mcts",
        "gen8.6_mcts",
        "gen8-6-mcts",
        "gen8_6_mcts_v4",
        "gen8_6_search_v4",
        "aclaybrook_gen8_6_mcts",
        "aclaybrook_gen8_6_mcts_v4",
        # Legacy alias
        "gen8_mcts",
        "gen8-mcts",
        "gen8:mcts",
    ):
        return GEN8_6_MCTS_VERSION
    if key in (
        "gen8_6_soup4_pure",
        "gen8.6_soup4_pure",
        "gen8-6-soup4-pure",
        "aclaybrook_gen8_6_soup4_pure",
    ):
        return GEN8_6_SOUP4_PURE_VERSION
    if key in (
        "gen8_6_soup4_search",
        "gen8.6_soup4_search",
        "gen8-6-soup4-search",
        "gen8_6_soup4_search_v3",
        "aclaybrook_gen8_6_soup4_search",
        "aclaybrook_gen8_6_soup4_search_v3",
    ):
        return GEN8_6_SOUP4_SEARCH_VERSION
    if key in (
        "gen8_6_soup4_mcts",
        "gen8.6_soup4_mcts",
        "gen8-6-soup4-mcts",
        "gen8_6_soup4_mcts_v4",
        "gen8_6_soup4_search_v4",
        "aclaybrook_gen8_6_soup4_mcts",
        "aclaybrook_gen8_6_soup4_mcts_v4",
    ):
        return GEN8_6_SOUP4_MCTS_VERSION
    if key in (
        "gen8_7d_soup3_pure",
        "gen8.7d_soup3_pure",
        "gen8-7d-soup3-pure",
        "gen8_7d_pure",
        "gen8.7d_pure",
        "gen8_7d_hydra_pure",
        "aclaybrook_gen8_7d_soup3_pure",
        "aclaybrook_hydra_pure",
        "hydra",
        "hydra_pure",
        "hydra-pure",
    ):
        return GEN8_7D_SOUP3_PURE_VERSION
    if key in (
        "gen8_7d_soup3_search",
        "gen8.7d_soup3_search",
        "gen8-7d-soup3-search",
        "gen8_7d_soup3_search_v3",
        "gen8_7d_search",
        "gen8.7d_search",
        "gen8_7d_hydra_search",
        "aclaybrook_gen8_7d_soup3_search",
        "aclaybrook_gen8_7d_soup3_search_v3",
        "aclaybrook_hydra_search",
        "hydra_search",
        "hydra-search",
    ):
        return GEN8_7D_SOUP3_SEARCH_VERSION
    if key in (
        "gen8_7d_soup3_mcts",
        "gen8.7d_soup3_mcts",
        "gen8-7d-soup3-mcts",
        "gen8_7d_soup3_mcts_v4",
        "gen8_7d_soup3_search_v4",
        "gen8_7d_mcts",
        "gen8.7d_mcts",
        "gen8_7d_hydra_mcts",
        "aclaybrook_gen8_7d_soup3_mcts",
        "aclaybrook_gen8_7d_soup3_mcts_v4",
        "aclaybrook_hydra_mcts",
        "hydra_mcts",
        "hydra-mcts",
    ):
        return GEN8_7D_SOUP3_MCTS_VERSION
    if key in (
        "gen8_7d_soup3_beam",
        "gen8.7d_soup3_beam",
        "gen8-7d-soup3-beam",
        "gen8_7d_beam",
        "gen8.7d_beam",
        "gen8_7d_hydra_beam",
        "gen8_beam",
        "gen8-beam",
        "aclaybrook_gen8_7d_soup3_beam",
        "aclaybrook_hydra_beam",
        "hydra_beam",
        "hydra-beam",
    ):
        return GEN8_7D_SOUP3_BEAM_VERSION
    if key in (
        "gz_0.7.3c_pure",
        "gz_v0.7.3c_pure",
        "gz-0.7.3c-pure",
        "galconzero_0.7.3c_pure",
        "galconzero_v0.7.3c_pure",
    ):
        return GZ_0_7_3C_PURE_VERSION
    if key in (
        "gz_0.7.3c_50ms",
        "gz_v0.7.3c_50ms",
        "gz-0.7.3c-50ms",
        "gz_0.7.3c",
        "gz_v0.7.3c",
        "galconzero_0.7.3c",
        "galconzero_0.7.3c_50ms",
        "galconzero_v0.7.3c_50ms",
    ):
        return GZ_0_7_3C_50MS_VERSION
    if key in (
        "gz_0.7.3c_mcts50",
        "gz_v0.7.3c_mcts50",
        "gz-0.7.3c-mcts50",
        "galconzero_0.7.3c_mcts50",
        "galconzero_v0.7.3c_mcts50",
    ):
        return GZ_0_7_3C_MCTS50_VERSION
    if key in (
        "gz_0.7.4_pure",
        "gz_v0.7.4_pure",
        "gz-0.7.4-pure",
        "galconzero_0.7.4_pure",
        "galconzero_v0.7.4_pure",
    ):
        return GZ_0_7_4_PURE_VERSION
    if key in (
        "gz_0.7.4_50ms",
        "gz_v0.7.4_50ms",
        "gz-0.7.4-50ms",
        "gz_0.7.4",
        "gz_v0.7.4",
        "galconzero_0.7.4",
        "galconzero_0.7.4_50ms",
        "galconzero_v0.7.4_50ms",
        "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400",
    ):
        return GZ_0_7_4_50MS_VERSION
    if key in (
        "gz_0.7.4_mcts50",
        "gz_v0.7.4_mcts50",
        "gz-0.7.4-mcts50",
        "galconzero_0.7.4_mcts50",
        "galconzero_v0.7.4_mcts50",
    ):
        return GZ_0_7_4_MCTS50_VERSION
    if key in (
        "gz_0.7.4h_pure",
        "gz_v0.7.4h_pure",
        "gz-0.7.4h-pure",
        "galconzero_0.7.4h_pure",
        "galconzero_v0.7.4h_pure",
    ):
        return GZ_0_7_4H_PURE_VERSION
    if key in (
        "gz_0.7.4h_50ms",
        "gz_v0.7.4h_50ms",
        "gz-0.7.4h-50ms",
        "gz_0.7.4h",
        "gz_v0.7.4h",
        "galconzero_0.7.4h",
        "galconzero_0.7.4h_50ms",
        "galconzero_v0.7.4h_50ms",
    ):
        return GZ_0_7_4H_50MS_VERSION
    if key in (
        "gz_0.7.4h_mcts50",
        "gz_v0.7.4h_mcts50",
        "gz-0.7.4h-mcts50",
        "galconzero_0.7.4h_mcts50",
        "galconzero_v0.7.4h_mcts50",
    ):
        return GZ_0_7_4H_MCTS50_VERSION
    if key in (
        "gz_0.8.0_waffle_pure",
        "gz_0.8.0-waffle_pure",
        "gz_v0.8.0_waffle_pure",
        "gz_v0.8.0-waffle_pure",
        "gz-0.8.0-waffle-pure",
        "galconzero_0.8.0_waffle_pure",
        "galconzero_0.8.0-waffle_pure",
        "galconzero_v0.8.0-waffle_pure",
    ):
        return GZ_0_8_0_WAFFLE_PURE_VERSION
    if key in (
        "gz_0.8.0_waffle_50ms",
        "gz_0.8.0-waffle_50ms",
        "gz_v0.8.0_waffle_50ms",
        "gz_v0.8.0-waffle_50ms",
        "gz-0.8.0-waffle-50ms",
        "gz_0.8.0_waffle",
        "gz_0.8.0-waffle",
        "gz_v0.8.0-waffle",
        "galconzero_0.8.0_waffle",
        "galconzero_0.8.0-waffle",
        "galconzero_0.8.0_waffle_50ms",
        "galconzero_0.8.0-waffle_50ms",
        "galconzero_v0.8.0-waffle_50ms",
    ):
        return GZ_0_8_0_WAFFLE_50MS_VERSION
    if key in (
        "gz_0.8.0_waffle_mcts50",
        "gz_0.8.0-waffle_mcts50",
        "gz_v0.8.0_waffle_mcts50",
        "gz_v0.8.0-waffle_mcts50",
        "gz-0.8.0-waffle-mcts50",
        "galconzero_0.8.0_waffle_mcts50",
        "galconzero_0.8.0-waffle_mcts50",
        "galconzero_v0.8.0-waffle_mcts50",
    ):
        return GZ_0_8_0_WAFFLE_MCTS50_VERSION
    if key in (
        "gz_0.9.0_pure",
        "gz_v0.9.0_pure",
        "gz-0.9.0-pure",
        "gz_0.9_pure",
        "galconzero_0.9.0_pure",
        "galconzero_v0.9.0_pure",
    ):
        return GZ_0_9_0_PURE_VERSION
    if key in (
        "gz_0.9.0_50ms",
        "gz_v0.9.0_50ms",
        "gz-0.9.0-50ms",
        "gz_0.9.0",
        "gz_v0.9.0",
        "gz_0.9",
        "gz_0.9_50ms",
        "galconzero_0.9.0",
        "galconzero_0.9.0_50ms",
        "galconzero_v0.9.0_50ms",
    ):
        return GZ_0_9_0_50MS_VERSION
    if key in (
        "gz_0.9.0_mcts50",
        "gz_v0.9.0_mcts50",
        "gz-0.9.0-mcts50",
        "gz_0.9_mcts50",
        "galconzero_0.9.0_mcts50",
        "galconzero_v0.9.0_mcts50",
    ):
        return GZ_0_9_0_MCTS50_VERSION
    if key in (
        "gz_0.10.1_pure",
        "gz_v0.10.1_pure",
        "gz-0.10.1-pure",
        "gz_0.10_pure",
        "galconzero_0.10.1_pure",
        "galconzero_v0.10.1_pure",
        "galconzero_pure",
    ):
        return GZ_0_10_1_PURE_VERSION
    if key in (
        "gz_0.10.1_50ms",
        "gz_v0.10.1_50ms",
        "gz-0.10.1-50ms",
        "gz_0.10.1",
        "gz_v0.10.1",
        "gz_0.10",
        "gz_0.10_50ms",
        "galconzero",
        "galconzero_0.10.1",
        "galconzero_0.10.1_50ms",
        "galconzero_v0.10.1_50ms",
        "galconzero_50ms",
    ):
        return GZ_0_10_1_50MS_VERSION
    if key in (
        "gz_0.10.1_mcts50",
        "gz_v0.10.1_mcts50",
        "gz-0.10.1-mcts50",
        "gz_0.10_mcts50",
        "galconzero_0.10.1_mcts50",
        "galconzero_v0.10.1_mcts50",
        "galconzero_mcts50",
    ):
        return GZ_0_10_1_MCTS50_VERSION
    if key in ("pvp-predict", "pvp_predict_1aps", "pvp-predict-1aps"):
        return PVP_PREDICT_1APS_VERSION
    if key in ("pvp-predict-4aps", "pvp-predict_4aps"):
        return PVP_PREDICT_4APS_VERSION
    if key in ("pvp_predict_3aps", "pvp-predict-3aps"):
        return "G3 pvp-predict (3 APS)"
    if key.startswith("pvp_predict:") or key.startswith("pvp-predict:"):
        aps_str = key.split(":", 1)[1].strip()
        try:
            aps = float(aps_str)
        except ValueError:
            return ""
        if not (aps > 0.0) or aps == float("inf"):
            return ""
        aps_lbl = str(int(aps)) if aps.is_integer() else f"{aps:g}"
        return f"G3 pvp-predict ({aps_lbl} APS)"
    if key.startswith("mcts:") or (key.startswith("mcts") and key[4:].isdigit()):
        sims_str = key.split(":", 1)[1] if ":" in key else key[4:]
        if sims_str.isdigit():
            return f"PUCT MCTS ({int(sims_str)} sims)"
    return ""


def list_bots() -> List[str]:
    """Return all registered bot names (excluding parameterized ``mcts:<sims>`` forms)."""
    return [
        "pass",
        "random",
        "mcts",
        "hivemind",
        "wafflenn",
        "wafflenn_main",
        "wafflenn_im5",
        "wafflenn_im7",
        "wafflenn_av1_s5",
        "wafflenn_expand1",
        "wafflenn_ce1b",
        "wafflenn_cmb4",
        "wafflenn_cf1_a",
        "wafflenn_cf2_b",
        "wafflenn_nore1b",
        "wafflenn_tun2",
        "wafflenn_ns1",
        "gen8_5_pure",
        "gen8_5_search",
        "gen8_6_pure",
        "gen8_6_search",
        "gen8_6_mcts",
        "gen8_6_soup4_pure",
        "gen8_6_soup4_search",
        "gen8_6_soup4_mcts",
        "gen8_7d_soup3_pure",
        "gen8_7d_soup3_search",
        "gen8_7d_soup3_mcts",
        "gen8_7d_soup3_beam",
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
        "gz_0.9.0_pure",
        "gz_0.9.0_50ms",
        "gz_0.9.0_mcts50",
        "gz_0.10.1_pure",
        "gz_0.10.1_50ms",
        "gz_0.10.1_mcts50",
        "pvp_predict",
        "pvp_predict_4aps",
        *CPP_BOT_TYPES,
    ]


def make_bot(name: str, **kwargs: Any) -> Any:
    """Instantiate a ``GalconSim`` bot by name (e.g. ``'waffle'``, ``'wafflenn'``, ``'wafflenn_im7'``, ``'mcts:16'``)."""
    key = str(name).strip().lower()
    if key == "pass":
        return PassBot(**kwargs)
    if key == "random":
        return RandomSimBot(**kwargs)
    if key == "hivemind":
        return HiveMindBot(**kwargs)
    if key in ("wafflenn", "waffle_nn", "waffle-nn"):
        return WaffleNNBot(**kwargs)
    if key in ("wafflenn_main", "wafflenn-main", "wafflenn:main"):
        kw = dict(kwargs)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_im5", "wafflenn-im5", "wafflenn:im5", "wafflenn_im5_ctl", "im5_ctl"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", IM5_CTL_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_im7", "wafflenn-im7", "wafflenn:im7", "wafflenn_im7_ctl", "im7_ctl"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", IM7_CTL_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_av1_s5", "wafflenn-av1-s5", "wafflenn:av1_s5", "av1_s5", "av1-s5"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", AV1_S5_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_expand1", "wafflenn-expand1", "wafflenn:expand1", "expand1", "expanding_net"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", EXPAND1_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        kw.setdefault("locked", True)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_ce1b", "wafflenn-ce1b", "wafflenn:ce1b", "ce1b"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", CE1B_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_cmb4", "wafflenn-cmb4", "wafflenn:cmb4", "cmb4"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", CMB4_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_cf1_a", "wafflenn-cf1-a", "wafflenn:cf1_a", "cf1_a", "cf1-a", "one_fleet_net", "onefleet_net"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", CF1_A_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        kw.setdefault("max_fleets", 1)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_cf2_b", "wafflenn-cf2-b", "wafflenn:cf2_b", "cf2_b", "cf2-b", "two_fleet_net", "twofleet_net"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", CF2_B_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        kw.setdefault("max_fleets", 2)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_nore1b", "wafflenn-nore1b", "wafflenn:nore1b", "nore1b", "noreinforce_net", "no_reinforce_net"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", NORE1B_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        kw.setdefault("no_own", True)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_tun2", "wafflenn-tun2", "wafflenn:tun2", "tun2", "limited_net"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", TUN2_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        kw.setdefault("limited", True)
        return WaffleNNBot(**kw)
    if key in ("wafflenn_ns1", "wafflenn-ns1", "wafflenn:ns1", "ns1", "nocounts_net"):
        kw = dict(kwargs)
        kw.setdefault("weights_path", NS1_WEIGHTS_PATH)
        kw.setdefault("use_opening_net", False)
        return WaffleNNBot(**kw)
    if key in (
        "gen8_5_pure",
        "gen8.5_pure",
        "gen8_5_lean_v3_pure",
        "aclaybrook_gen8_5_pure",
        "aclaybrook_gen8_5_lean_v3_pure",
        "gen8_pure",
        "gen8",
        "gen8-pure",
        "gen8:pure",
        "aclaybrook_gen8",
        "aclaybrook-gen8",
        "aclaybrook_gen8_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.5")
        kw.setdefault("mode", "pure")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_5_search",
        "gen8.5_search",
        "gen8_5_lean_v3_search",
        "gen8_5_lean_v3_search_v3_clean",
        "aclaybrook_gen8_5_search",
        "aclaybrook_gen8_5_lean_v3_search",
        "aclaybrook_gen8_5_lean_v3_search_v3_clean",
        "gen8_search",
        "gen8-search",
        "gen8:search",
        "aclaybrook_gen8_search",
        "aclaybrook-gen8-search",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.5")
        kw.setdefault("mode", "search")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_6_pure",
        "gen8.6_pure",
        "gen8-6-pure",
        "aclaybrook_gen8_6_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.6")
        kw.setdefault("mode", "pure")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_6_search",
        "gen8.6_search",
        "gen8-6-search",
        "gen8_6_search_v3",
        "aclaybrook_gen8_6_search",
        "aclaybrook_gen8_6_search_v3",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.6")
        kw.setdefault("mode", "search")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_6_mcts",
        "gen8.6_mcts",
        "gen8-6-mcts",
        "gen8_6_mcts_v4",
        "gen8_6_search_v4",
        "aclaybrook_gen8_6_mcts",
        "aclaybrook_gen8_6_mcts_v4",
        "gen8_mcts",
        "gen8-mcts",
        "gen8:mcts",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.6")
        kw.setdefault("mode", "mcts")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_6_soup4_pure",
        "gen8.6_soup4_pure",
        "gen8-6-soup4-pure",
        "aclaybrook_gen8_6_soup4_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.6_soup4")
        kw.setdefault("mode", "pure")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_6_soup4_search",
        "gen8.6_soup4_search",
        "gen8-6-soup4-search",
        "gen8_6_soup4_search_v3",
        "aclaybrook_gen8_6_soup4_search",
        "aclaybrook_gen8_6_soup4_search_v3",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.6_soup4")
        kw.setdefault("mode", "search")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_6_soup4_mcts",
        "gen8.6_soup4_mcts",
        "gen8-6-soup4-mcts",
        "gen8_6_soup4_mcts_v4",
        "gen8_6_soup4_search_v4",
        "aclaybrook_gen8_6_soup4_mcts",
        "aclaybrook_gen8_6_soup4_mcts_v4",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.6_soup4")
        kw.setdefault("mode", "mcts")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_7d_soup3_pure",
        "gen8.7d_soup3_pure",
        "gen8-7d-soup3-pure",
        "gen8_7d_pure",
        "gen8.7d_pure",
        "gen8_7d_hydra_pure",
        "aclaybrook_gen8_7d_soup3_pure",
        "aclaybrook_hydra_pure",
        "hydra",
        "hydra_pure",
        "hydra-pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.7d_soup3")
        kw.setdefault("mode", "pure")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_7d_soup3_search",
        "gen8.7d_soup3_search",
        "gen8-7d-soup3-search",
        "gen8_7d_soup3_search_v3",
        "gen8_7d_search",
        "gen8.7d_search",
        "gen8_7d_hydra_search",
        "aclaybrook_gen8_7d_soup3_search",
        "aclaybrook_gen8_7d_soup3_search_v3",
        "aclaybrook_hydra_search",
        "hydra_search",
        "hydra-search",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.7d_soup3")
        kw.setdefault("mode", "search")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_7d_soup3_mcts",
        "gen8.7d_soup3_mcts",
        "gen8-7d-soup3-mcts",
        "gen8_7d_soup3_mcts_v4",
        "gen8_7d_soup3_search_v4",
        "gen8_7d_mcts",
        "gen8.7d_mcts",
        "gen8_7d_hydra_mcts",
        "aclaybrook_gen8_7d_soup3_mcts",
        "aclaybrook_gen8_7d_soup3_mcts_v4",
        "aclaybrook_hydra_mcts",
        "hydra_mcts",
        "hydra-mcts",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.7d_soup3")
        kw.setdefault("mode", "mcts")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gen8_7d_soup3_beam",
        "gen8.7d_soup3_beam",
        "gen8-7d-soup3-beam",
        "gen8_7d_beam",
        "gen8.7d_beam",
        "gen8_7d_hydra_beam",
        "gen8_beam",
        "gen8-beam",
        "aclaybrook_gen8_7d_soup3_beam",
        "aclaybrook_hydra_beam",
        "hydra_beam",
        "hydra-beam",
    ):
        kw = dict(kwargs)
        kw.setdefault("generation", "8.7d_soup3")
        kw.setdefault("mode", "beam")
        return AClaybrookGen8Bot(**kw)
    if key in (
        "gz_0.7.3c_pure",
        "gz_v0.7.3c_pure",
        "gz-0.7.3c-pure",
        "galconzero_0.7.3c_pure",
        "galconzero_v0.7.3c_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.3c")
        kw.setdefault("mode", "pure")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.3c_50ms",
        "gz_v0.7.3c_50ms",
        "gz-0.7.3c-50ms",
        "gz_0.7.3c",
        "gz_v0.7.3c",
        "galconzero_0.7.3c",
        "galconzero_0.7.3c_50ms",
        "galconzero_v0.7.3c_50ms",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.3c")
        kw.setdefault("mode", "50ms")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.3c_mcts50",
        "gz_v0.7.3c_mcts50",
        "gz-0.7.3c-mcts50",
        "galconzero_0.7.3c_mcts50",
        "galconzero_v0.7.3c_mcts50",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.3c")
        kw.setdefault("mode", "mcts50")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.4_pure",
        "gz_v0.7.4_pure",
        "gz-0.7.4-pure",
        "galconzero_0.7.4_pure",
        "galconzero_v0.7.4_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.4")
        kw.setdefault("mode", "pure")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.4_50ms",
        "gz_v0.7.4_50ms",
        "gz-0.7.4-50ms",
        "gz_0.7.4",
        "gz_v0.7.4",
        "galconzero_0.7.4",
        "galconzero_0.7.4_50ms",
        "galconzero_v0.7.4_50ms",
        "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.4")
        kw.setdefault("mode", "50ms")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.4_mcts50",
        "gz_v0.7.4_mcts50",
        "gz-0.7.4-mcts50",
        "galconzero_0.7.4_mcts50",
        "galconzero_v0.7.4_mcts50",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.4")
        kw.setdefault("mode", "mcts50")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.4h_pure",
        "gz_v0.7.4h_pure",
        "gz-0.7.4h-pure",
        "galconzero_0.7.4h_pure",
        "galconzero_v0.7.4h_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.4h")
        kw.setdefault("mode", "pure")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.4h_50ms",
        "gz_v0.7.4h_50ms",
        "gz-0.7.4h-50ms",
        "gz_0.7.4h",
        "gz_v0.7.4h",
        "galconzero_0.7.4h",
        "galconzero_0.7.4h_50ms",
        "galconzero_v0.7.4h_50ms",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.4h")
        kw.setdefault("mode", "50ms")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.7.4h_mcts50",
        "gz_v0.7.4h_mcts50",
        "gz-0.7.4h-mcts50",
        "galconzero_0.7.4h_mcts50",
        "galconzero_v0.7.4h_mcts50",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.7.4h")
        kw.setdefault("mode", "mcts50")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.8.0_waffle_pure",
        "gz_0.8.0-waffle_pure",
        "gz_v0.8.0_waffle_pure",
        "gz_v0.8.0-waffle_pure",
        "gz-0.8.0-waffle-pure",
        "galconzero_0.8.0_waffle_pure",
        "galconzero_0.8.0-waffle_pure",
        "galconzero_v0.8.0-waffle_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.8.0-waffle")
        kw.setdefault("mode", "pure")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.8.0_waffle_50ms",
        "gz_0.8.0-waffle_50ms",
        "gz_v0.8.0_waffle_50ms",
        "gz_v0.8.0-waffle_50ms",
        "gz-0.8.0-waffle-50ms",
        "gz_0.8.0_waffle",
        "gz_0.8.0-waffle",
        "gz_v0.8.0-waffle",
        "galconzero_0.8.0_waffle",
        "galconzero_0.8.0-waffle",
        "galconzero_0.8.0_waffle_50ms",
        "galconzero_0.8.0-waffle_50ms",
        "galconzero_v0.8.0-waffle_50ms",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.8.0-waffle")
        kw.setdefault("mode", "50ms")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.8.0_waffle_mcts50",
        "gz_0.8.0-waffle_mcts50",
        "gz_v0.8.0_waffle_mcts50",
        "gz_v0.8.0-waffle_mcts50",
        "gz-0.8.0-waffle-mcts50",
        "galconzero_0.8.0_waffle_mcts50",
        "galconzero_0.8.0-waffle_mcts50",
        "galconzero_v0.8.0-waffle_mcts50",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.8.0-waffle")
        kw.setdefault("mode", "mcts50")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.9.0_pure",
        "gz_v0.9.0_pure",
        "gz-0.9.0-pure",
        "gz_0.9_pure",
        "galconzero_0.9.0_pure",
        "galconzero_v0.9.0_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.9.0")
        kw.setdefault("mode", "pure")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.9.0_50ms",
        "gz_v0.9.0_50ms",
        "gz-0.9.0-50ms",
        "gz_0.9.0",
        "gz_v0.9.0",
        "gz_0.9",
        "gz_0.9_50ms",
        "galconzero_0.9.0",
        "galconzero_0.9.0_50ms",
        "galconzero_v0.9.0_50ms",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.9.0")
        kw.setdefault("mode", "50ms")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.9.0_mcts50",
        "gz_v0.9.0_mcts50",
        "gz-0.9.0-mcts50",
        "gz_0.9_mcts50",
        "galconzero_0.9.0_mcts50",
        "galconzero_v0.9.0_mcts50",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.9.0")
        kw.setdefault("mode", "mcts50")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.10.1_pure",
        "gz_v0.10.1_pure",
        "gz-0.10.1-pure",
        "gz_0.10_pure",
        "galconzero_0.10.1_pure",
        "galconzero_v0.10.1_pure",
        "galconzero_pure",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.10.1")
        kw.setdefault("mode", "pure")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.10.1_50ms",
        "gz_v0.10.1_50ms",
        "gz-0.10.1-50ms",
        "gz_0.10.1",
        "gz_v0.10.1",
        "gz_0.10",
        "gz_0.10_50ms",
        "galconzero",
        "galconzero_0.10.1",
        "galconzero_0.10.1_50ms",
        "galconzero_v0.10.1_50ms",
        "galconzero_50ms",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.10.1")
        kw.setdefault("mode", "50ms")
        return GalconZeroBot(**kw)
    if key in (
        "gz_0.10.1_mcts50",
        "gz_v0.10.1_mcts50",
        "gz-0.10.1-mcts50",
        "gz_0.10_mcts50",
        "galconzero_0.10.1_mcts50",
        "galconzero_v0.10.1_mcts50",
        "galconzero_mcts50",
    ):
        kw = dict(kwargs)
        kw.setdefault("version", "0.10.1")
        kw.setdefault("mode", "mcts50")
        return GalconZeroBot(**kw)
    if key in ("pvp_predict", "pvp-predict", "pvp_predict_1aps", "pvp-predict-1aps"):
        kw = dict(kwargs)
        kw.setdefault("actions_per_second", 1.0)
        kw.setdefault("initial_delay", 0.5)
        return PVPPredictBot(**kw)
    if key in ("pvp_predict_4aps", "pvp-predict-4aps"):
        kw = dict(kwargs)
        kw.setdefault("actions_per_second", 4.0)
        kw.setdefault("initial_delay", 0.0)
        return PVPPredictBot(**kw)
    if key in ("pvp_predict_3aps", "pvp-predict-3aps"):
        kw = dict(kwargs)
        kw.setdefault("actions_per_second", 3.0)
        return PVPPredictBot(**kw)
    if key.startswith("pvp_predict:") or key.startswith("pvp-predict:"):
        aps_str = key.split(":", 1)[1].strip()
        try:
            aps = float(aps_str)
        except ValueError as exc:
            raise ValueError(f"Invalid pvp_predict bot spec: {name!r}") from exc
        if not (aps > 0.0) or aps == float("inf"):
            raise ValueError(f"Invalid pvp_predict bot spec: {name!r}")
        kw = dict(kwargs)
        kw.setdefault("actions_per_second", aps)
        return PVPPredictBot(**kw)
    if key == "mcts":
        return GalconSimMCTSBot(**kwargs)
    if key in ("pvp-predict", "pvp_predict_1aps", "pvp-predict-1aps"):
        return PVP_PREDICT_1APS_VERSION
    if key in ("pvp-predict-4aps", "pvp-predict_4aps"):
        return PVP_PREDICT_4APS_VERSION
    if key in ("pvp_predict_3aps", "pvp-predict-3aps"):
        return "G3 pvp-predict (3 APS)"
    if key.startswith("pvp_predict:") or key.startswith("pvp-predict:"):
        aps_str = key.split(":", 1)[1].strip()
        try:
            aps = float(aps_str)
        except ValueError:
            return ""
        if not (aps > 0.0) or aps == float("inf"):
            return ""
        aps_lbl = str(int(aps)) if aps.is_integer() else f"{aps:g}"
        return f"G3 pvp-predict ({aps_lbl} APS)"
    if key.startswith("mcts:") or (key.startswith("mcts") and key[4:].isdigit()):
        sims_str = key.split(":", 1)[1] if ":" in key else key[4:]
        if not sims_str.isdigit() or int(sims_str) < 1:
            raise ValueError(f"Invalid MCTS bot spec: {name!r}")
        return GalconSimMCTSBot(num_simulations=int(sims_str), **kwargs)
    if key in CPP_BOT_KINDS:
        return GalconSimCppBot(bot_type=key, **kwargs)
    raise ValueError(f"Unknown Galcon bot: {name!r} (available: {list_bots()})")


def make_bot_spec(name: str, **kwargs: Any) -> BotSpec:
    """Build a picklable ``galcon_bot_arena.arena.BotSpec`` for multiprocessing tournaments."""
    return BotSpec(name=name, factory=make_bot, kwargs={"name": name, **kwargs})
