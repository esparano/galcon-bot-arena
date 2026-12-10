# `aclaybrook_gen8_5_lean_v3_pure` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.5 Lean v3 Pure** (`AClaybrook/galcon@099e192`, 408,924 params) for Galcon Playtest (`g3` / `vexigo.exe`).

## Files
- `gen8w.vex`: Int8 16-element group-quantized weights (3 bytes packed per float, ~1.49 MB, unpacked incrementally via `Init(budget)`).
- `gen8.vex`: Full Gen 7 + Gen 8 feature extractor, SwiGLU relational transformer (using VEX SIMD `matmul`, `layernorm`, `softmax`, `transpose`), autoregressive multi-target decoder, and 4-query WDL value head.
- `gen8bot.vex`: Galcon Playtest `galcon.Items` live driver (`Step(me, tick)`).
- `gen8_test.vex`: Auto-generated PyTorch ↔ VEX parity tests (`vexigo.exe test`, 4/4 live game snapshots pass at 7–12 ms/tick).
