# `aclaybrook_gen8_5_lean_v3_search_v3_clean`

- **Full Version ID**: `aclaybrook_gen8_5_lean_v3_search_v3_clean` — `aclaybrook_gen8.5_lean_v3_search_v3_clean (099e192, 409K)`
- **Upstream Repo**: `https://github.com/AClaybrook/galcon` @ commit `099e192` (`checkpoints/galcon_gen8_pure.pt`)
- **Architecture**: Same Gen 8.5 Lean v3 409K Transformer + Search v3_clean: K=3 batched C++ lookahead (16 ticks / 4s via sim_batch_lookahead_gen8) + heuristic guard.
- **Implementations**:
  - `python/`: Runnable `AClaybrookGen8Bot(mode="search")` wrapper over `galcon_bot_arena.bots.aclaybrook` (uses C++ `sim_core.cpp` for search lookahead when `mode="search"`).
  - `cpp/`: C++17 porting scaffold (`spec.hpp` + `README.md`) ready for pure C++17 / LibTorch inference + C++ `sim_batch_lookahead_gen8` integration.
  - `vex/`: VEX porting scaffold (`README.md`) targeting int8 4x4 packed weights + 2L D=96 Transformer matching `nn.vex` / `mznet.vex`.
