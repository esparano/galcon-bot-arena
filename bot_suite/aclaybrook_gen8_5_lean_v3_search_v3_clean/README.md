# `aclaybrook_gen8_5_lean_v3_search_v3_clean`

- **Full Version ID**: `aclaybrook_gen8_5_lean_v3_search_v3_clean` — `aclaybrook_gen8.5_lean_v3_search_v3_clean (099e192, 409K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `099e192` (`checkpoints/galcon_gen8_pure.pt`)
- **Architecture**: Same 409K SwiGLU Relational Transformer + `GalconGen8SearchAgent` (`search_start_t=2.0`, `top_k=3`, `max_candidates=6`, 1-ply rollout `H=10` open / `H=8` mid, `heur_horizon=24`, opponent reply modeling, `conf_skip_prob=0.94`, active 2-ply reactive override verification `ply2_step=3, ply2_horizon=6`, override margins `0.035/0.025`).
- **Implementations (all standalone & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/{gen8_core.hpp, gen8_sim.hpp, gen8_search.hpp}`, exact float32 `gen8_weights.bin`). Zero external dependencies.
  - `python/`: Runnable `AClaybrookGen8Bot(mode="search")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen8search.vex` importing `gen8`, `gen8search_test.vex`) with self-contained 20 Hz rollout sim & `sim_eval_heuristic`, passing `vexigo.exe test` 3/3 at 10–75 ms/tick.
