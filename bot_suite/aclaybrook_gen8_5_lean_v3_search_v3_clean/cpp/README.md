# `aclaybrook_gen8_5_lean_v3_search_v3_clean` — Standalone C++17 Implementation

Exact C++17 port of AClaybrook's **Gen 8.5 Lean v3 Search v3_clean** (`AClaybrook/galcon@099e192`, `GalconGen8SearchAgent`), combining the 409K SwiGLU relational transformer (`gen8_core.hpp`) with `gen8_sim.hpp` (linked directly to `galcon_bot_arena/sim/sim_core.cpp` for bit-exact 20 Hz rollouts & `sim_eval_heuristic`) and opening-aware 1-ply / 2-ply lookahead search (`gen8_search.hpp`).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_5_lean_v3_search_v3_clean/cpp all
./bot_suite/aclaybrook_gen8_5_lean_v3_search_v3_clean/cpp/bot bot_suite/shared/gen8_cpp/gen8_weights.bin
```

- Verified `12/12 (100.0%)` exact state parity and `0/283` diverged paired-game ticks vs Python (`11.01 ms/tick` 1T CPU, `2.44×` speedup).
- Zero external dependencies (standard C++17 STL only).
