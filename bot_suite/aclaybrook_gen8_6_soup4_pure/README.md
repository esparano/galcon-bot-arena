# `aclaybrook_gen8_6_soup4_pure`

- **Full Version ID**: `aclaybrook_gen8_6_soup4_pure` — `aclaybrook_gen8.6_soup4_pure (92bbc26, b47+50+52+54, 476K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `92bbc26` (4-checkpoint soup `b47+50+52+54`, frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_6_soup4_92bbc26.pt`)
- **Architecture**: 4-layer SwiGLU Relational Transformer (`D=128, H=4, dim_ff=256`, 1,076,780 params), 48-col entity + 16-col global + 10-col pairwise edge-bias MLP (`rel_arrival`, `divert_race`) with per-layer pair bias, unified autoregressive multi-target decoder (`K<=3` opening & midgame), and 4-query WDL value head.
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_core.hpp`, exact float32 `gen8_6_soup4_weights.bin`). Zero external dependencies.
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.6_soup4", mode="pure")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen86soup4.vex`, `gen86soup4bot.vex`, `gen86soup4w.vex` int8 16-group packed, `gen86soup4_test.vex`) passing `vexigo.exe test` 4/4.
