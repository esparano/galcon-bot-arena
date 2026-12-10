# `minizero_exp_20p_ms_explore_v2_pct_iter346500`

Our current highest-rated MiniZero checkpoint (**2038.22 Elo** on `standard20` 50-sim Gumbel MCTS).

- **Full Version ID**: `minizero_exp_20p_ms_explore_v2_pct_iter346500`
- **Architecture**: 4-layer Entity Transformer (`D=80`, `H=4`, `ff=160`, ~240K params), target-first multi-select (planets + fleets) + conditional 20-bucket (5%..100%) send-percentage head + value head.
- **Checkpoint**: `/home/evan/minizero_runs/exp_20p_ms_explore_v2_pct/model/weight_iter_346500.pt` (TorchScript)
- **Implementations**:
  - `cpp/`: Official MiniZero C++ LibTorch engine (`minizero_galcon -mode console`) + exact `exp_20p_ms_explore_v2_pct.cfg` (50-sim Sampled Gumbel MCTS, ~68 ms/tick on 1 CPU thread).
  - `python/`: `MiniZeroEntityMCTSPlayer` wrapping the TorchScript `.pt` directly on `GalconSim` (`simulations=0` raw policy ~2.4 ms/tick, or `simulations=50` Python MCTS ~95 ms/tick).
  - `vex/`: Standalone pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`) exported via `galcon_bot_arena.g3_bridge.export_minizero_vex --parity` (int8 per-channel quantized, passes `vexigo test` within `< 0.002` logit/value diff).
