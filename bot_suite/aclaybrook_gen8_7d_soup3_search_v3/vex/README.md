# `aclaybrook_gen8_7d_soup3_search_v3` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.7d Soup3 Search v3 (Hydra Search)** (`AClaybrook/galcon@7ceeeb0`, 6L × 128d + Search v3 with `d29f288` v2 norm & synthetic round-trip filter).

## Files
- `gen87dsoup3search.vex`: Self-contained 20 Hz forward-rollout simulator + `EvalHeuristic` + `BuildSearchRoot` + `ActSearch` importing `gen87dsoup3`.
- `gen87dsoup3search_test.vex`: Auto-generated Python ↔ VEX parity tests (`vexigo.exe test`).
