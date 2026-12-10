# `aclaybrook_gen8_5_lean_v3_pure` — Standalone C++17 Implementation

Exact standalone C++17 port of AClaybrook's **Gen 8.5 Lean v3 Pure** (`AClaybrook/galcon@099e192`, `checkpoints/galcon_gen8_pure.pt`, 408,924 float32 params, 2L × 96d SwiGLU relational transformer + autoregressive multi-target decoder).

## Build & Run

```bash
make -C bot_suite/aclaybrook_gen8_5_lean_v3_pure/cpp all
./bot_suite/aclaybrook_gen8_5_lean_v3_pure/cpp/bot bot_suite/shared/gen8_cpp/gen8_weights.bin
```

- Shared headers: `bot_suite/shared/gen8_cpp/gen8_core.hpp`, `gen8_capi.cpp`
- Exact float32 weights: `bot_suite/shared/gen8_cpp/gen8_weights.bin` (exported via `export_gen8_weights.py`)
- Zero external dependencies (standard C++17 STL only).
