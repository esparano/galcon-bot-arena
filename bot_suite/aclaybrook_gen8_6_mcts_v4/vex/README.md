# `aclaybrook_gen8_6_mcts_v4` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.6 Search v4 MCTS** (`AClaybrook/galcon@b08bff6`) for Galcon Playtest (`g3` / `vexigo.exe`).

## Files
- `gen86mcts.vex`: Imports `gen86` and `gen86search`, implementing board-size-aware PUCT MCTS (`sims=24`, `leaf_batch=8`, `max_depth=3`, `v3_above_planets=20`) and live `Step(me, tick)` driver.
- `gen86mcts_test.vex`: Auto-generated Python ↔ VEX parity tests (`vexigo.exe test`, 3/3 pass covering tick-0 pure delegation, 20p MCTS, and 26p Search v3 fallback).
