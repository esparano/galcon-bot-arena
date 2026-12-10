# `wafflenn_av1_s5`

- **Full Version ID**: `wafflenn_av1_s5` — `av1_s5 (mod v0.0.53-126, 5-copy model soup)`
- **Architecture**: TF=73, GF=21, D=96, HEADS=4, LAYERS=2, 329K int8 4x4 weights, growCols 81-pt grid + Track()
- **Implementations**:
  - `cpp/`: Standalone C++17 inference engine (`bot.cpp` -> `shared/wafflenn_cpp/wafflenn_core.hpp`), directly parses `../vex/nnw.vex` with zero external dependencies. Build via `make` in `cpp/`.
  - `python/`: Pure-NumPy `WaffleNNBot` (`galcon_bot_arena.bots.wafflenn`) loading exact lossless NPZ weights.
  - `vex/`: Official Waffle VEX source (`nn.vex`, `nnbot.vex`, `nnw.vex`).
