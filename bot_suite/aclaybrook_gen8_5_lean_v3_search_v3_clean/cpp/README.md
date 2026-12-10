# C++ Porting Folder (`aclaybrook_gen8_5_lean_v3_search_v3_clean`)

- **Version**: `aclaybrook_gen8.5_lean_v3_search_v3_clean (099e192, 409K)`
- **Status**: Scaffold ready for standalone C++17 port.
- **Note**: In `AClaybrook/galcon` (`099e192`), the 16-tick lookahead rollouts (`sim_batch_lookahead_gen8`) already run in compiled C++ (`galcon/sim_core.cpp`), while the 2-layer `D=96` Transformer forward pass runs in PyTorch (`galcon/gen8_model.py`).
- **Next step for full C++ parity**: Export `checkpoints/galcon_gen8_pure.pt` (409K params) to float32 binary or TorchScript and wire `forward()` against `bot_suite/benchmark_parity.py`.
