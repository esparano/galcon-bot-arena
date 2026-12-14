# `aclaybrook_gen8_7d_soup3_pure` — Standalone C++17 Implementation

Exact standalone C++17 port of AClaybrook's **Gen 8.7d Soup3 Pure (Hydra)** (`AClaybrook/galcon@7ceeeb0`, 1,381,936 float32 params, 6L × 128d SwiGLU relational transformer with per-layer pair bias + `pair_dim=10` + `midgame_k_max=3` + `d29f288` v2 normalization).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_7d_soup3_pure/cpp all
./bot_suite/aclaybrook_gen8_7d_soup3_pure/cpp/bot bot_suite/shared/gen8_cpp/gen8_7d_soup3_weights.bin
```

- Shared headers: `bot_suite/shared/gen8_cpp/gen8_core.hpp`, `gen8_capi.cpp`
- Exact float32 weights: `bot_suite/shared/gen8_cpp/gen8_7d_soup3_weights.bin` (`G8W3`, exported via `export_gen8_weights.py --v2-norm`)
- Zero external dependencies (standard C++17 STL only).
