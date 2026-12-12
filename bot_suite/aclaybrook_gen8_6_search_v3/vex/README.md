# `aclaybrook_gen8_6_search_v3` — Pure-VEX Implementation

Standalone pure-VEX port of AClaybrook's **Gen 8.6 Search v3** (`AClaybrook/galcon@a93bb71`) for Galcon Playtest (`g3` / `vexigo.exe`).

## Files
- `gen86search.vex`: Imports `gen86` and adds a self-contained 20 Hz Galcon forward-rollout simulator, `EvalHeuristic`, Gen 8.6 candidate pool (`max_candidates=8`, `c_noredir`, `tacticalRedirectCand`), 1-ply + active 2-ply reactive override lookahead, and live `Step(me, tick)` driver.
- `gen86search_test.vex`: Auto-generated Python ↔ VEX parity tests (`vexigo.exe test`, 3/3 pass).
