# `aclaybrook_gen8_6_soup4_pure` — Standalone C++17 Implementation

Exact standalone C++17 port of AClaybrook's **Gen 8.6 Soup4 Pure** (`AClaybrook/galcon@92bbc26`, 1,076,780 float32 params, 4L × 128d SwiGLU relational transformer with per-layer pair bias + `pair_dim=10` + `midgame_k_max=3`).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_6_soup4_pure/cpp all
./bot_suite/aclaybrook_gen8_6_soup4_pure/cpp/bot bot_suite/shared/gen8_cpp/gen8_6_soup4_weights.bin
```

- Shared headers: `bot_suite/shared/gen8_cpp/gen8_core.hpp`, `gen8_capi.cpp`
- Exact float32 weights: `bot_suite/shared/gen8_cpp/gen8_6_soup4_weights.bin` (`G8W2`, exported via `export_gen8_weights.py`)
- Zero external dependencies (standard C++17 STL only).
