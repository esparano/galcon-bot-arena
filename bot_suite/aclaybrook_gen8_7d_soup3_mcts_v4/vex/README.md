# `aclaybrook_gen8_7d_soup3_mcts_v4` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.7d Soup3 Search v4 MCTS (Hydra MCTS)** (`AClaybrook/galcon@7ceeeb0`, 6L × 128d + 24-sim batched PUCT MCTS + automatic Search v3 fallback above 20 planets).

## Files
- `gen87dsoup3mcts.vex`: Board-size-aware PUCT tree search importing `gen87dsoup3` & `gen87dsoup3search`.
- `gen87dsoup3mcts_test.vex`: Auto-generated Python ↔ VEX parity tests (`vexigo.exe test`).
