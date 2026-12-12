# `aclaybrook_gen8_6_soup4_mcts_v4` — Standalone C++17 Implementation

Standalone C++17 port of AClaybrook's **Gen 8.6 Soup4 Search v4 MCTS** (`AClaybrook/galcon@b08bff6`, `GalconGen8MCTSAgent`, `sims=24`, `leaf_batch=8`, `max_depth=3`, automatic Search v3 fallback above 20 planets).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_6_soup4_mcts_v4/cpp all
./bot_suite/aclaybrook_gen8_6_soup4_mcts_v4/cpp/bot bot_suite/shared/gen8_cpp/gen8_6_soup4_weights.bin
```

- Shared headers: `bot_suite/shared/gen8_cpp/{gen8_core.hpp, gen8_sim.hpp, gen8_search.hpp, gen8_mcts.hpp, gen8_capi.cpp}`
- Rollout physics: links directly against `galcon_bot_arena/sim/sim_core.cpp` for bit-exact 20 Hz rollouts and `sim_eval_heuristic` (`12/12` exact state parity and `0/267` diverged paired-game ticks vs Python).
- Exact float32 weights: `bot_suite/shared/gen8_cpp/gen8_6_soup4_weights.bin`
- Zero external dependencies (standard C++17 STL only).
