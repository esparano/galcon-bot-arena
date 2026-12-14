# `aclaybrook_gen8_7d_soup3_pure` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.7d Soup3 Pure (Hydra)** (`AClaybrook/galcon@7ceeeb0`, 6L × 128d, 1,381,936 params) for Galcon Playtest (`g3` / `vexigo.exe`).

## Files
- `gen87dsoup3w.vex`: Int8 16-element group-quantized compact ASCII string-packed weights (`const WP`, zero VEX heap for packed storage, unpacked directly into `WQKV`/`WGATE`/`WUP`/`WLIN` via `Init(budget)`).
- `gen87dsoup3.vex`: Full Gen 7 + Gen 8.7d (`pair_dim=10`, per-layer pair bias, `USE_V2_NORM=true`) feature extractor, 6-layer SwiGLU relational transformer (chunked pair MLP + VEX SIMD `matmul`/`layernorm`/`softmax`/`transpose`), autoregressive multi-target decoder (`K<=3`), and 4-query WDL value head.
- `gen87dsoup3bot.vex`: Galcon Playtest `galcon.Items` live driver (`Step(me, tick)`).
- `gen87dsoup3_test.vex`: Auto-generated PyTorch ↔ VEX parity tests (`vexigo.exe test`, 4/4 live game snapshots pass).
