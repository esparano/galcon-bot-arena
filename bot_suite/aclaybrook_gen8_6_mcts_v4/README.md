# `aclaybrook_gen8_6_mcts_v4`

- **Full Version ID**: `aclaybrook_gen8_6_mcts_v4` — `aclaybrook_gen8.6_mcts_v4 (b08bff6, 1.08M)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commits `a93bb71` / `b08bff6` (frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_6_a93bb71.pt`)
- **Architecture**: Gen 8.6 4L × 128d Relational Transformer + `GalconGen8MCTSAgent` (Search v4: board-size-aware PUCT over macro actions, `sims=24`, `leaf_batch=8`, `max_depth=3`, `c_puct=1.25`, `override_margin=0.03`, `step_ticks=4/5/6` on 16p/20p/26p, automatic Search v3 fallback when `num_planets > 20`).
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/{gen8_core.hpp, gen8_sim.hpp, gen8_search.hpp, gen8_mcts.hpp}`, exact float32 `gen8_6_weights.bin`).
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.6", mode="mcts")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen86mcts.vex` importing `gen86` & `gen86search`, `gen86mcts_test.vex`) passing `vexigo.exe test` 3/3.
