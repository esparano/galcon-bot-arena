# `aclaybrook_gen8_7d_soup3_pure`

- **Full Version ID**: `aclaybrook_gen8_7d_soup3_pure` — `aclaybrook_gen8.7d_soup3_pure (7ceeeb0, b5+b6+b7, 1382K)` (upstream aliases: `hydra`, `hydra_pure`)
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `7ceeeb0` (3-checkpoint soup `g87d_b5+b6+b7`, frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_7d_soup3_7ceeeb0.pt`)
- **Architecture**: 6-layer SwiGLU Relational Transformer (`D=128, H=4, dim_ff=256`, 1,381,936 params), 48-col entity + 16-col global + 10-col pairwise edge-bias MLP (`rel_arrival`, `divert_race`) with per-layer pair bias, v2 fixed-denominator normalization (`d29f288`), unified autoregressive multi-target decoder (`K<=3` opening & midgame), and 4-query WDL value head.
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_core.hpp`, exact float32 `G8W3` `gen8_7d_soup3_weights.bin`). Zero external dependencies.
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="pure")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen87dsoup3.vex`, `gen87dsoup3bot.vex`, compact string-packed `gen87dsoup3w.vex`, `gen87dsoup3_test.vex`) passing `vexigo.exe test` 4/4.
