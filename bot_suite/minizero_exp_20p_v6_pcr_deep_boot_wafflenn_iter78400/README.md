# `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` (`GalconZero v0.7.4`)

Our current highest-rated MiniZero checkpoint (**2368.6 ± 50.2 Elo** on canonical `standard20` 50-sim Gumbel MCTS, `84.8%` vs `wafflenn_av1_s5` at `iter 69,600`; published at latest checkpoint `iter 78,400`).

- **Full Version ID**: `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` (`GalconZero v0.7.4`)
- **Architecture**: 4-layer Fast Bipartite Entity Transformer (`D=80`, `H=4`, `ff=160`, `v6` 76ch entity schema: `v2_core` + 1.0× exact `PlanetTimeline` + safe surplus + `log1p K` obstacle edge), target-first multi-select (planets + fleets) + conditional 20-bucket (5%..100%) send-percentage head + value head.
- **Training**: Bootstrapped via 6k-step offline BC from noisy `wafflenn_av1_s5` self-play, then continued with deep KataGo PCR RL (`full=128`, `full_m=16`, `K_root=24`, `p_full=0.40`).
- **Checkpoint**: `/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model/weight_iter_78400.pt` (TorchScript)
- **Tuned `<= 50 ms` 1-thread CPU MCTS Defaults**: Sampled Gumbel MCTS with **`S=14`, `K=4`, `m=4`, `actor_gumbel_sigma_scale_c=0.5`, `think_batch_size=1`** (~45.5 ms/move mean; add `actor_mcts_think_time_limit=0.045` for a hard 47 ms p95 cap). For high-budget offline strength (`S=200`), use `K=16, m=32`.
- **Implementations**:
  - `cpp/`: Official MiniZero C++ LibTorch engine (`minizero_galcon -mode console`) + exact `exp_20p_v6_pcr_deep_boot_wafflenn.cfg`.
  - `python/`: `MiniZeroEntityMCTSPlayer` wrapping the TorchScript `.pt` directly on `GalconSim` (exact `v6` encoder verified to `1.19e-7` max feature diff vs C++; defaults to `simulations=14, sample_k=4, c_scale=0.5`, or pass `simulations=0` for ~2.8 ms raw policy).
  - `vex/`: Standalone pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`) exported via `galcon_bot_arena.g3_bridge.export_minizero_vex --version 0.7.4 --parity` (int8 group-quantized, `6/6 PASS` in `vexigo test mznet` with `<= 2.1e-6` logit/value diff, ~32 ms/move with `K=4` 1-tick reranker or ~6 ms raw).
