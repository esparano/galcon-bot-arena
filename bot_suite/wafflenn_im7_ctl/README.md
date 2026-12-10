# `wafflenn_im7_ctl`

- **Full Version ID**: `wafflenn_im7_ctl` — `im7_ctl (mod v0.0.53-126)`
- **Architecture**: TF=38, GF=10, D=96, HEADS=4, LAYERS=2, 260K int8 4x4 weights
- **Implementations**:
  - `cpp/`: Standalone C++17 inference engine (`bot.cpp` -> `shared/wafflenn_cpp/wafflenn_core.hpp`), directly parses `../vex/nnw.vex` with zero external dependencies. Build via `make` in `cpp/`.
  - `python/`: Pure-NumPy `WaffleNNBot` (`galcon_bot_arena.bots.wafflenn`) loading exact lossless NPZ weights.
  - `vex/`: Official Waffle VEX source (`nn.vex`, `nnbot.vex`, `nnw.vex`).
