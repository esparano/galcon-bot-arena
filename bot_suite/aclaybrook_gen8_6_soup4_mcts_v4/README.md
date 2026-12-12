# `aclaybrook_gen8_6_soup4_mcts_v4`

- **Full Version ID**: `aclaybrook_gen8_6_soup4_mcts_v4` — `aclaybrook_gen8.6_soup4_mcts_v4 (b08bff6/92bbc26, b47+50+52+54, 476K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commits `92bbc26` / `b08bff6` (4-checkpoint soup `b47+50+52+54`, frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_6_soup4_92bbc26.pt`)
- **Architecture**: Gen 8.6 Soup4 4L × 128d Relational Transformer + `GalconGen8MCTSAgent` (Search v4: board-size-aware PUCT over macro actions, `sims=24`, `leaf_batch=8`, `max_depth=3`, `c_puct=1.25`, `override_margin=0.03`, `step_ticks=4/5/6` on 16p/20p/26p, automatic Search v3 fallback when `num_planets > 20`).
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/{gen8_core.hpp, gen8_sim.hpp, gen8_search.hpp, gen8_mcts.hpp}`, exact float32 `gen8_6_soup4_weights.bin`).
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.6_soup4", mode="mcts")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen86soup4mcts.vex` importing `gen86soup4` & `gen86soup4search`, `gen86soup4mcts_test.vex`) passing `vexigo.exe test` 3/3.
