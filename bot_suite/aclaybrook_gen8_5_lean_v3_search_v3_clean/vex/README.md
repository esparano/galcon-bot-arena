# VEX Porting Folder (`aclaybrook_gen8_5_lean_v3_search_v3_clean`)

- **Version**: `aclaybrook_gen8.5_lean_v3_search_v3_clean (099e192, 409K)`
- **Status**: Scaffold ready for pure-VEX port.
- **Porting blueprint**:
  - Network is `2 layers x D=96 x 4 heads` (`409K` params), identical scale to Waffle's `nn.vex` (`D=96, L=2, H=4`), so it fits comfortably within Galcon Playtest's VEX runtime budget using int8 4x4 block quantization (`export_minizero_vex` / `nnw.vex` format).
  - Verify bit-faithful parity against `python/bot.py` via `bot_suite/benchmark_parity.py` + `vexigo test`.
