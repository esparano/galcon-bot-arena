# `aclaybrook_gen8_7d_soup3_search_v3`

- **Full Version ID**: `aclaybrook_gen8_7d_soup3_search_v3` — `aclaybrook_gen8.7d_soup3_search_v3 (7ceeeb0, b5+b6+b7, 1382K)` (upstream alias: `hydra_search`)
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `7ceeeb0` (3-checkpoint soup `g87d_b5+b6+b7`, frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_7d_soup3_7ceeeb0.pt`)
- **Architecture**: 6L × 128d SwiGLU Relational Transformer (1,381,936 params, v2 fixed-denominator norm) + Search v3 (`max_candidates=8`, `c_noredir` + `c_tact_redir`, round-trip synthetic candidate filter `d29f288`, opening-aware 1-ply lookahead `H=10/8`, opponent reply, active 2-ply reactive override verification).
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_search.hpp`, `gen8_7d_soup3_weights.bin`).
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="search")` wrapper.
  - `vex/`: Pure-VEX port (`gen87dsoup3search.vex`, `gen87dsoup3search_test.vex`) importing `gen87dsoup3`.
