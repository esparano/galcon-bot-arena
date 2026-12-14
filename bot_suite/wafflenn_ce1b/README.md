# `wafflenn_ce1b`

- **Full Version ID**: `wafflenn_ce1b` — `ce1b (mod v0.0.54, expert iteration + wide/multi-size/clock-aware)`
- **Architecture**: TF=73, GF=33, D=96, HEADS=4, LAYERS=2, 322K int8 4x4 weights, `growCols` 81-pt grid + `Track()` + 12 wide/clock/rate globals + `fleetsByRelevance` (>64 fleets)
- **Implementations**:
  - `cpp/`: Standalone C++17 inference engine (`bot.cpp` -> `shared/wafflenn_cpp/wafflenn_core.hpp` + `wafflenn_obs.hpp`), directly parses `../vex/nnw.vex` with zero external dependencies. Build via `make` in `cpp/`.
  - `python/`: Pure-NumPy `WaffleNNBot` (`galcon_bot_arena.bots.wafflenn`) loading exact lossless NPZ weights.
  - `vex/`: Official Waffle VEX source (`nn.vex`, `nnbot.vex`, `nnw.vex`, `nnw_stubs.vex`).
