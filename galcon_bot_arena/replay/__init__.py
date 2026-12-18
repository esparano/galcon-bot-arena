"""Shared 20 Hz HTML5 replay recorder, procedural sprite loader, and viewer generator."""

from .replay_viewer import (
    BUNDLED_ASSETS_DIR,
    BUNDLED_SHIP_SKINS,
    DEFAULT_G2_DATA_DIRS,
    G2_SHIP_SKINS,
    TEMPLATE_PATH,
    _alpha_key_g2_color_fx,
    _find_landed_units,
    _tint_g2_sprite,
    build_compact_snapshot,
    collect_substep_hits,
    find_g2_data_dir,
    load_g2_sprites,
    record_g3_match_20hz,
    record_sim_match_20hz,
    render_replay_html,
    snapshot_pre_substep_fleets,
)

__all__ = [
    "BUNDLED_ASSETS_DIR",
    "BUNDLED_SHIP_SKINS",
    "DEFAULT_G2_DATA_DIRS",
    "G2_SHIP_SKINS",
    "TEMPLATE_PATH",
    "_alpha_key_g2_color_fx",
    "_find_landed_units",
    "_tint_g2_sprite",
    "build_compact_snapshot",
    "collect_substep_hits",
    "find_g2_data_dir",
    "load_g2_sprites",
    "record_g3_match_20hz",
    "record_sim_match_20hz",
    "render_replay_html",
    "snapshot_pre_substep_fleets",
]
