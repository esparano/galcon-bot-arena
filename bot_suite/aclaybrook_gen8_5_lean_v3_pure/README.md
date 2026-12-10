# `aclaybrook_gen8_5_lean_v3_pure`

- **Full Version ID**: `aclaybrook_gen8_5_lean_v3_pure` — `aclaybrook_gen8.5_lean_v3_pure (099e192, 409K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `099e192` (`checkpoints/galcon_gen8_pure.pt`)
- **Architecture**: 2-layer SwiGLU Relational Transformer (`D=96, H=4, dim_ff=192`, 408,924 params), 48-col entity + 16-col global + 8-col surface-ETA pairwise edge-bias MLP, decoupled autoregressive multi-target decoder (`K<=3` opening / `K<=2` midgame), and 4-query WDL value head.
- **Implementations (all standalone & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/gen8_core.hpp`, exact float32 `gen8_weights.bin`). Zero external dependencies, **0 diverged ticks** vs Python.
  - `python/`: Runnable `AClaybrookGen8Bot(mode="pure")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen8.vex`, `gen8bot.vex`, `gen8w.vex` int8 16-group packed, `gen8_test.vex`) passing `vexigo.exe test` 4/4 at 7–12 ms/tick.
