# `aclaybrook_gen8_7d_soup3_mcts_v4`

- **Full Version ID**: `aclaybrook_gen8_7d_soup3_mcts_v4` — `aclaybrook_gen8.7d_soup3_mcts_v4 (7ceeeb0, b5+b6+b7, 1382K)` (upstream alias: `hydra_mcts`)
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `7ceeeb0` (3-checkpoint soup `g87d_b5+b6+b7`, frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_7d_soup3_7ceeeb0.pt`)
- **Architecture**: 6L × 128d SwiGLU Relational Transformer (1,381,936 params, v2 fixed-denominator norm) + Search v4 batched PUCT MCTS (`sims=24`, `leaf_batch=8`, `max_depth=3`, board-size-aware `step_ticks`, automatic Search v3 fallback above 20 planets).
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_mcts.hpp`, `gen8_7d_soup3_weights.bin`).
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="mcts")` wrapper.
  - `vex/`: Pure-VEX port (`gen87dsoup3mcts.vex`, `gen87dsoup3mcts_test.vex`) importing `gen87dsoup3` & `gen87dsoup3search`.
