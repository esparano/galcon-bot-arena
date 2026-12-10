# `bot_suite/` — Multi-Language Galcon Bot Implementations (C++ / Python / VEX)

Unified repository of the top 6 Galcon bots, organized under one root with **`cpp/`**, **`python/`**, and **`vex/`** subfolders per bot and a shared cross-language parity & strength benchmark harness (`benchmark_parity.py`).

## Catalog (Full Version Identifiers)

| Folder / Full Bot ID | Author / Provenance | Architecture | `cpp/` | `python/` | `vex/` |
|---|---|---|---|---|---|
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` | Our #1 Best MiniZero Checkpoint (`2038.22 Elo` on `standard20`) | 4L × 80d Entity Transformer (~240K params), multi-select + 20-bucket pct + value | Official LibTorch C++ (`minizero_galcon` + `.cfg`) | `MiniZeroEntityMCTSPlayer` (`sims=0` raw / `sims=50` MCTS) | Pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`) |
| `wafflenn_av1_s5` | Waffle (`av1_s5`, mod `v0.0.53-126`, 5-copy model soup) | 2L × 96d Transformer (`TF=73, GF=21, H=4`), `growCols` 81-pt grid + `Track()` | Standalone C++17 (`wafflenn_core.hpp`, ~0.66 ms/fwd) | `WaffleNNBot` (`weights_av1_s5.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `wafflenn_im7_ctl` | Waffle (`im7_ctl`, mod `v0.0.53-126`) | 2L × 96d Transformer (`TF=38, GF=10, H=4`) | Standalone C++17 (`wafflenn_core.hpp`, ~0.66 ms/fwd) | `WaffleNNBot` (`weights_im7_ctl.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `wafflenn_im5_ctl` | Waffle (`im5_ctl`, mod `v0.0.53`) | 2L × 96d Transformer (`TF=38, GF=10, H=4`) | Standalone C++17 (`wafflenn_core.hpp`, ~0.65 ms/fwd) | `WaffleNNBot` (`weights_im5_ctl.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `aclaybrook_gen8_5_lean_v3_pure` | Austin Claybrook (`Gen 8.5 Lean v3` Pure, `AClaybrook/galcon@099e192`) | 2L × 96d Transformer (409K params, `38` entity / `10` global features) | Porting scaffold (`README.md`) | `AClaybrookGen8Bot(mode="pure")` | Porting scaffold (`README.md`) |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | Austin Claybrook (`Gen 8.5 Lean v3 + Search v3_clean`, `AClaybrook/galcon@099e192`) | Same 409K Transformer + `K=3` 16-tick C++ lookahead (`sim_batch_lookahead_gen8`) + heuristic guard | Porting scaffold (`README.md`; C++ sim in `sim_core.cpp`) | `AClaybrookGen8Bot(mode="search")` | Porting scaffold (`README.md`) |

## Running Cross-Language Parity & Strength Benchmarks

All benchmarks run CPU-only (`CUDA_VISIBLE_DEVICES=""`) so they never disturb active GPU training:

```bash
# Build standalone C++17 WaffleNN engines & shared libraries
for d in wafflenn_im5_ctl wafflenn_im7_ctl wafflenn_av1_s5; do
  make -C bot_suite/$d/cpp all
done

# Run full cross-language parity, latency, and game-level strength parity checks
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 bot_suite/benchmark_parity.py --mode all
```

Modes:
- `--mode parity`: Exact logit & action diff checks (`C++ vs Python` and `VEX vs Python` for all 3 WaffleNN bots, `C++ vs Python` + `PyTorch vs VEX` via `vexigo test` for `minizero_exp_20p_ms_explore_v2_pct_iter346500`, Python determinism for Gen 8.5).
- `--mode latency`: Single-threaded CPU forward-pass latency comparison (`C++17` vs `Python/NumPy`).
- `--mode strength`: Paired Galcon games verifying **0 diverged ticks** and identical win records between `C++` and `Python` implementations.

## Verified Parity & Tournament Snapshot (1,960 games across `standard20` & `standard26`)

### Cross-Language Parity (`benchmark_parity.py --mode all`)
- `wafflenn_im5_ctl`: C++ ↔ Python `max_logit_diff = 1.14e-5` (0/373 diverged ticks), VEX ↔ Python `max_logit_diff = 5.48e-6`
- `wafflenn_im7_ctl`: C++ ↔ Python `max_logit_diff = 6.68e-6` (0/392 diverged ticks), VEX ↔ Python `max_logit_diff = 6.68e-6`
- `wafflenn_av1_s5`: C++ ↔ Python `max_logit_diff = 1.62e-5` (0/366 diverged ticks), VEX ↔ Python `max_logit_diff = 5.48e-6`
- `minizero_exp_20p_ms_explore_v2_pct_iter346500`: C++ `minizero_galcon` ↔ Python `GalconSim` `10/10` exact tick matches; PyTorch ↔ VEX `mznet_test.vex` `6/6 PASS`

### Unified Bradley-Terry Elo (anchored `wafflenn_im5_ctl = 1919.5` on `standard20`, `1873.0` on `standard26`)

| Full Bot ID | `standard20` Elo | `standard26` Elo | CPU ms/tick (1T) |
|---|---:|---:|---:|
| `wafflenn_av1_s5` | **2005.9** | **1962.0** | 2.25 ms |
| `wafflenn_im7_ctl` | 1961.6 | 1895.4 | 1.79 ms |
| `wafflenn_im5_ctl` | 1919.5 | 1873.0 | 1.80 ms |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | 1900.1 | 1845.8 | 10.47 ms |
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` (50-sim C++ MCTS) | 1857.0 | 1847.6 | 67.76 ms |
| `aclaybrook_gen8_5_lean_v3_pure` | 1820.6 | 1768.9 | 1.92 ms |
| `wafflenn_expand1` | 1800.9 | 1678.3 | 2.26 ms |
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` (0-sim raw) | 1695.0 | 1602.9 | 2.42 ms |

