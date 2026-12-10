# `aclaybrook_gen8_5_lean_v3_pure`

- **Full Version ID**: `aclaybrook_gen8_5_lean_v3_pure` — `aclaybrook_gen8.5_lean_v3_pure (099e192, 409K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `099e192` (`checkpoints/galcon_gen8_pure.pt`)
- **Architecture**: 2-layer Transformer (D=96, H=4, ff=384, 409K params), 38-col entity + 10-col global features, direct argmax policy.
- **Implementations**:
  - `python/`: Runnable `AClaybrookGen8Bot(mode="pure")` wrapper over `galcon_bot_arena.bots.aclaybrook` (uses C++ `sim_core.cpp` for search lookahead when `mode="search"`).
  - `cpp/`: C++17 porting scaffold (`spec.hpp` + `README.md`) ready for pure C++17 / LibTorch inference + C++ `sim_batch_lookahead_gen8` integration.
  - `vex/`: VEX porting scaffold (`README.md`) targeting int8 4x4 packed weights + 2L D=96 Transformer matching `nn.vex` / `mznet.vex`.
