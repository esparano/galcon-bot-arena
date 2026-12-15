# `aclaybrook_gen8_7d_soup3_beam`

- **Full Version ID**: `aclaybrook_gen8_7d_soup3_beam` — `aclaybrook_gen8.7d_soup3_beam (7ceeeb0+f76fa7f, b5+b6+b7, 1382K)` (upstream aliases: `hydra_beam`, `gen8_beam`)
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `f76fa7f` (using frozen 3-checkpoint Hydra soup `7ceeeb0` `g87d_b5+b6+b7`, static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_7d_soup3_7ceeeb0.pt`)
- **Architecture**: 6L × 128d SwiGLU Relational Transformer (1,381,936 params, v2 fixed-denominator norm) + Matched-Horizon Progressive 4-Ply Reactive Beam Search (Stage 1 exact Search v3 1-ply screen -> top `beam_k=4` -> `root_op_k=2` symmetric opponent branching -> `react_steps=(2,2,2,2)` + board-aware flight tail `board_step_ticks+2` -> prune `4->2` after ply 2 -> `override_margin=0.025`; runs natively across all `<=32p` boards).
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_beam.hpp`, `gen8_7d_soup3_weights.bin`).
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="beam")` wrapper.
  - `vex/`: Pure-VEX port (`gen87dsoup3beam.vex`, `gen87dsoup3beam_test.vex`) importing `gen87dsoup3` & `gen87dsoup3search`.
