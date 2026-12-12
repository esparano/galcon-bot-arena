# `aclaybrook_gen8_6_pure`

- **Full Version ID**: `aclaybrook_gen8_6_pure` — `aclaybrook_gen8.6_pure (a93bb71, 1.08M)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `a93bb71` (frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_6_a93bb71.pt`)
- **Architecture**: 4-layer SwiGLU Relational Transformer (`D=128, H=4, dim_ff=256`, 1,076,780 params), 48-col entity + 16-col global + 10-col pairwise edge-bias MLP (`rel_arrival`, `divert_race`) with per-layer pair bias, unified autoregressive multi-target decoder (`K<=3` opening & midgame), and 4-query WDL value head.
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_core.hpp`, exact float32 `gen8_6_weights.bin`). Zero external dependencies.
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.6", mode="pure")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen86.vex`, `gen86bot.vex`, `gen86w.vex` int8 16-group packed, `gen86_test.vex`) passing `vexigo.exe test` 4/4.
