# `aclaybrook_gen8_6_soup4_pure` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.6 Soup4 Pure** (`AClaybrook/galcon@92bbc26`, 4L × 128d, 1,076,780 params) for Galcon Playtest (`g3` / `vexigo.exe`).

## Files
- `gen86soup4w.vex`: Int8 16-element group-quantized weights (3 bytes packed per float, ~3.83 MB, unpacked directly into `WQKV`/`WGATE`/`WUP`/`WLIN` via `Init(budget)` without an intermediate flat buffer).
- `gen86soup4.vex`: Full Gen 7 + Gen 8.6 (`pair_dim=10`, per-layer pair bias) feature extractor, 4-layer SwiGLU relational transformer (using VEX SIMD `matmul`, `layernorm`, `softmax`, `transpose` with zero-allocation in-place residual/bias/SiLU loops), autoregressive multi-target decoder (`K<=3`), and 4-query WDL value head.
- `gen86soup4bot.vex`: Galcon Playtest `galcon.Items` live driver (`Step(me, tick)`).
- `gen86soup4_test.vex`: Auto-generated PyTorch ↔ VEX parity tests (`vexigo.exe test`, 4/4 live game snapshots pass).
