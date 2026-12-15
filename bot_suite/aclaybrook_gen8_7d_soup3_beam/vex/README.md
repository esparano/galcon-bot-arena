# Pure VEX — `gen87dsoup3beam` (Hydra Beam Search)

Pure-VEX port of AClaybrook's `GalconGen8BeamSearchAgent` (`AClaybrook/galcon@f76fa7f`, frozen `7ceeeb0` Hydra 6L × 128d soup weights).

- Imports `gen87dsoup3` (weights & transformer) and `gen87dsoup3search` (20 Hz rollout sim & root candidate builder).
- Runs exact Stage 1 Search v3 1-ply screen + Stage 2 progressive 4-ply reactive beam search (`beam_k=4`, `root_op_k=2`, `react_steps=(2,2,2,2)` + board-aware tail, prune `4->2` after ply 2) across all `<=32p` boards.
- Note: Like `gen87dsoup3search` and `gen87dsoup3mcts`, multi-rollout transformer evaluation in pure interpreted VEX is slower than real-time 250 ms/tick; for live Galcon Playtest (`g3_mod/nnarcade`), use `HYDRA` (pure VEX, ~35 ms/tick) or `ARENA BOT` → `hydra_beam` over the SQLite IPC bridge.
