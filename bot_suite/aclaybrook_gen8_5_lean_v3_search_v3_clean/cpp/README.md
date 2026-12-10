# `aclaybrook_gen8_5_lean_v3_search_v3_clean` — Standalone C++17 Implementation

Exact standalone C++17 port of AClaybrook's **Gen 8.5 Lean v3 Search v3_clean** (`AClaybrook/galcon@099e192`, `GalconGen8SearchAgent`), combining the 409K SwiGLU relational transformer (`gen8_core.hpp`) with a self-contained 20 Hz Galcon forward-rollout simulator (`gen8_sim.hpp`) and opening-aware 1-ply / 2-ply lookahead search (`gen8_search.hpp`).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_5_lean_v3_search_v3_clean/cpp all
./bot_suite/aclaybrook_gen8_5_lean_v3_search_v3_clean/cpp/bot bot_suite/shared/gen8_cpp/gen8_weights.bin
```

- Zero external dependencies (standard C++17 STL only).
