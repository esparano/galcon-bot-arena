# `aclaybrook_gen8_5_lean_v3_search_v3_clean` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.5 Lean v3 Search v3_clean** (`AClaybrook/galcon@099e192`, `GalconGen8SearchAgent`) for Galcon Playtest (`g3` / `vexigo.exe`).

## Files
- `gen8search.vex`: Imports the pure-VEX transformer from package `gen8` (`../aclaybrook_gen8_5_lean_v3_pure/vex`) and adds a self-contained 20 Hz Galcon rollout simulator, exact `sim_eval_heuristic`, Top-K AR continuation + HOLD + disjoint combo + tick-0 split candidates, opponent reply modeling, 1-ply lookahead (`H=10` open / `H=8` mid), active 2-ply reactive override verification (`step=3, H=6`), and live `galcon.Items` driver (`Step(me, tick)`).
- `gen8search_test.vex`: Auto-generated Python ↔ VEX parity tests (`vexigo.exe test`, 3/3 snapshots pass at 10–75 ms/tick).
