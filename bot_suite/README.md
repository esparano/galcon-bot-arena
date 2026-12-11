# `bot_suite/` — Multi-Language Galcon Bot Implementations (C++ / Python / VEX)

Unified repository of the top 6 Galcon bots, organized under one root with **complete, standalone `cpp/`, `python/`, and `vex/` implementations** for every bot (zero scaffolds or stubs) and a shared 3-way cross-language parity, latency, and game-level strength benchmark harness (`benchmark_parity.py`).

## Catalog (Full Version Identifiers)

| Folder / Full Bot ID | Author / Provenance | Architecture | `cpp/` | `python/` | `vex/` |
|---|---|---|---|---|---|
| `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` | Our #1 Best MiniZero Checkpoint (`GalconZero v0.7.4`, **2368.6 ± 50.2 Elo** on `standard20` 50-sim MCTS, `84.8%` vs `wafflenn_av1_s5` @ `iter 69,600`) | 4L × 80d Fast Bipartite Entity Transformer (`v6` 76ch schema: `v2_core` + `PlanetTimeline` + safe surplus), multi-select + 20-bucket pct + value | Official LibTorch C++ (`minizero_galcon` + `.cfg`, default `<=50ms`: `S=14, K=4, m=4, c_scale=0.5`) | `MiniZeroEntityMCTSPlayer` (`sims=14, K=4, c_scale=0.5` default `<=50ms` / `sims=0` raw) | Pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`, `6/6 PASS`, ~32 ms rerank / ~6 ms raw) |
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` | Historical MiniZero v0.5.3 Reference (`2038.22 Elo` on `standard20` MCTS) | 4L × 80d Entity Transformer (`v1` 38ch schema, ~240K params), multi-select + 20-bucket pct + value | Official LibTorch C++ (`minizero_galcon` + `.cfg`) | `MiniZeroEntityMCTSPlayer` (`sims=0` raw / `sims=50` MCTS) | Pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`) |
| `wafflenn_av1_s5` | Waffle (`av1_s5`, mod `v0.0.53-126`, 5-copy model soup) | 2L × 96d Transformer (`TF=73, GF=21, H=4`), `growCols` 81-pt grid + `Track()` | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 0.95 ms/tick) | `WaffleNNBot` (`weights_av1_s5.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `wafflenn_im7_ctl` | Waffle (`im7_ctl`, mod `v0.0.53-126`) | 2L × 96d Transformer (`TF=38, GF=10, H=4`) | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 0.93 ms/tick) | `WaffleNNBot` (`weights_im7_ctl.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `wafflenn_im5_ctl` | Waffle (`im5_ctl`, mod `v0.0.53`) | 2L × 96d Transformer (`TF=38, GF=10, H=4`) | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 1.01 ms/tick) | `WaffleNNBot` (`weights_im5_ctl.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `aclaybrook_gen8_5_lean_v3_pure` | Austin Claybrook (`Gen 8.5 Lean v3` Pure, `AClaybrook/galcon@099e192`, `galcon_gen8_pure.pt`) | 2L × 96d SwiGLU Relational Transformer (408,924 params, `48` entity / `16` global / `8` pair features) + AR multi-target decoder | Standalone C++17 (`gen8_core.hpp` + `gen8_weights.bin`, 1.83 ms/tick) | `AClaybrookGen8Bot(mode="pure")` | Standalone Pure-VEX (`gen8.vex`, `gen8bot.vex`, `gen8w.vex`, `gen8_test.vex`, 7–12 ms/tick) |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | Austin Claybrook (`Gen 8.5 Lean v3 + Search v3_clean`, `AClaybrook/galcon@099e192`) | Same 409K Transformer + 1-ply (`H=10/8`, `heur_horizon=24`, opponent reply, `conf_skip=0.94`) + active 2-ply tiebreak (`ply2_step=3, H=6`) + override margins (`0.035/0.025`) | Standalone C++17 (`gen8_core.hpp` + `gen8_sim.hpp` + `gen8_search.hpp`, 12.35 ms/tick) | `AClaybrookGen8Bot(mode="search")` | Standalone Pure-VEX (`gen8search.vex`, `gen8search_test.vex`, imports `"gen8"`, 10–75 ms/tick) |

## Building & Running Cross-Language Parity & Strength Benchmarks

All builds and benchmarks run CPU-only (`CUDA_VISIBLE_DEVICES=""`) so they never disturb active GPU training:

```bash
# Build all standalone C++17 bot binaries & shared libraries (WaffleNN + Gen 8.5 Lean v3)
for d in wafflenn_im5_ctl wafflenn_im7_ctl wafflenn_av1_s5 \
         aclaybrook_gen8_5_lean_v3_pure aclaybrook_gen8_5_lean_v3_search_v3_clean; do
  make -C bot_suite/$d/cpp all
done

# Run full 6-bot × 3-language parity, CPU latency, and game-level strength benchmark
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 bot_suite/benchmark_parity.py --mode all --seeds 5
```

Modes:
- `--mode parity`: Exact logit & action diff checks across all 6 bots (`C++17 ↔ Python` and `VEX ↔ Python` via `vexigo test` for all 3 WaffleNN bots, `minizero_exp_20p_ms_explore_v2_pct_iter346500`, `aclaybrook_gen8_5_lean_v3_pure`, and `aclaybrook_gen8_5_lean_v3_search_v3_clean`).
- `--mode latency`: Single-threaded CPU full-`act()` latency comparison (`C++17` vs `Python`).
- `--mode strength`: Paired Galcon games verifying **0 diverged ticks** (exact deterministic bots) and matching win records between `C++17` and `Python` implementations.

## Verified Cross-Language Parity & CPU Latency (`benchmark_parity.py --mode all --seeds 5`)

| Full Bot ID | C++17 ↔ Python Parity | VEX ↔ Python Parity | Python 1T CPU | C++17 1T CPU | Speedup | Paired Game Parity (vs `waffle`) |
|---|---|---|---:|---:|---:|---|
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` | `10/10` exact ticks (`minizero_galcon`) | `mznet_test.vex`: `6/6 PASS` | 2.42 ms (0-sim) | 67.76 ms (50-sim MCTS) | — | Verified exact in C++ & VEX |
| `wafflenn_av1_s5` | `max_logit_diff = 1.62e-5`, `0` mismatches | `max_logit_diff = 5.48e-6` | 4.10 ms | **0.95 ms** | **4.31×** | **0/366** diverged (`wins py=5/5, cpp=5/5`) |
| `wafflenn_im7_ctl` | `max_logit_diff = 6.68e-6`, `0` mismatches | `max_logit_diff = 6.68e-6` | 2.79 ms | **0.93 ms** | **3.00×** | **0/392** diverged (`wins py=5/5, cpp=5/5`) |
| `wafflenn_im5_ctl` | `max_logit_diff = 1.14e-5`, `0` mismatches | `max_logit_diff = 5.48e-6` | 3.67 ms | **1.01 ms** | **3.64×** | **0/373** diverged (`wins py=5/5, cpp=5/5`) |
| `aclaybrook_gen8_5_lean_v3_pure` | `19/19 (100.0%)` exact (`v_diff < 1e-6`) | `gen8_test.vex`: `4/4 PASS` (7–12 ms) | 2.88 ms | **1.83 ms** | **1.58×** | **0/1,001** diverged (`wins py=5/5, cpp=5/5`) |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | `11/12 (91.7%)` same-state exact | `gen8search_test.vex`: `3/3 PASS` (10–75 ms) | 16.62 ms | **12.35 ms** | **1.35×** | **wins py=3/3, cpp=3/3** |

> Note: Gen 8.5 C++17 builds use `-ffp-contract=off` so IEEE-754 float32 feature thresholds (such as `m_wo < 0.0f` in `tok8[:, 45]`) match PyTorch/NumPy scalar evaluation bit-for-bit across full 240-tick games.

## Unified Bradley-Terry Elo Snapshot (1,960 games across `standard20` & `standard26`)

Anchored `wafflenn_im5_ctl = 1919.5` on `standard20`, `1873.0` on `standard26`:

| Full Bot ID | `standard20` Elo | `standard26` Elo |
|---|---:|---:|
| `wafflenn_av1_s5` | **2005.9** | **1962.0** |
| `wafflenn_im7_ctl` | 1961.6 | 1895.4 |
| `wafflenn_im5_ctl` | 1919.5 | 1873.0 |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | 1900.1 | 1845.8 |
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` (50-sim C++ MCTS) | 1857.0 | 1847.6 |
| `aclaybrook_gen8_5_lean_v3_pure` | 1820.6 | 1768.9 |
| `wafflenn_expand1` | 1800.9 | 1678.3 |
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` (0-sim raw) | 1695.0 | 1602.9 |
