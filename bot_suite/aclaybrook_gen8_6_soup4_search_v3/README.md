# `aclaybrook_gen8_6_soup4_search_v3`

- **Full Version ID**: `aclaybrook_gen8_6_soup4_search_v3` — `aclaybrook_gen8.6_soup4_search_v3 (92bbc26, b47+50+52+54, 476K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `92bbc26` (4-checkpoint soup `b47+50+52+54`, frozen static snapshot `galcon_bot_arena/bots/aclaybrook/weights/gen8_6_soup4_92bbc26.pt`)
- **Architecture**: Gen 8.6 Soup4 4L × 128d Relational Transformer + `GalconGen8SearchAgent` (`search_start_t=2.0`, `top_k=3`, `max_candidates=8`, redirect-discipline `c_noredir` + tactical redirect candidates, 1-ply rollout `H=10` open / `H=8` mid, `heur_horizon=24`, opponent reply modeling, `conf_skip_prob=0.94`, active 2-ply reactive override verification `ply2_step=3, ply2_horizon=6`, override margins `0.035/0.025`).
- **Implementations (all standalone, static & parity-verified)**:
  - `cpp/`: Standalone C++17 engine (`bot.cpp`, `Makefile`, `../../shared/gen8_cpp/{gen8_core.hpp, gen8_sim.hpp, gen8_search.hpp}`, exact float32 `gen8_6_soup4_weights.bin`).
  - `python/`: Runnable static `AClaybrookGen8Bot(generation="8.6_soup4", mode="search")` wrapper over `galcon_bot_arena.bots.aclaybrook`.
  - `vex/`: Pure-VEX port (`gen86soup4search.vex` importing `gen86soup4`, `gen86soup4search_test.vex`) passing `vexigo.exe test` 3/3.
