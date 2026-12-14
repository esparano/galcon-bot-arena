# `aclaybrook_gen8_7d_soup3_search_v3` — Standalone C++17 Implementation

Exact standalone C++17 port of AClaybrook's **Gen 8.7d Soup3 Search v3 (Hydra Search)** (`AClaybrook/galcon@7ceeeb0`, 6L × 128d 1,381,936 params + Search v3 lookahead + `d29f288` v2 norm & synthetic round-trip filter).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_7d_soup3_search_v3/cpp all
./bot_suite/aclaybrook_gen8_7d_soup3_search_v3/cpp/bot bot_suite/shared/gen8_cpp/gen8_7d_soup3_weights.bin
```

- Shared headers: `bot_suite/shared/gen8_cpp/gen8_search.hpp`, `gen8_core.hpp`, `gen8_sim.hpp`, `gen8_capi.cpp`
- Exact float32 weights: `bot_suite/shared/gen8_cpp/gen8_7d_soup3_weights.bin` (`G8W3`)
- Links `galcon_bot_arena/sim/sim_core.cpp` for 100% exact rollout parity with Python.
