# `bot_suite/` — Multi-Language Galcon Bot Implementations (C++ / Python / VEX)

Unified repository of the top 10 Galcon bots, organized under one root with **complete, standalone `cpp/`, `python/`, and `vex/` implementations** for every bot (zero scaffolds or stubs, zero external repo dependencies — all checkpoints frozen statically inside `galcon-bot-arena`) and a shared 3-way cross-language parity, latency, and game-level strength benchmark harness (`benchmark_parity.py`).

## Catalog (Full Version Identifiers)

| Folder / Full Bot ID | Author / Provenance | Architecture | `cpp/` | `python/` | `vex/` |
|---|---|---|---|---|---|
| `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` | Our #1 Best MiniZero Checkpoint (`GalconZero v0.7.4`, **2371.4 ± 21.3 Elo** on `standard20` 50-sim MCTS, `85.0%` vs `wafflenn_av1_s5` across 40 games) | 4L × 80d Fast Bipartite Entity Transformer (`v6` 76ch schema: `v2_core` + `PlanetTimeline` + safe surplus), multi-select + 20-bucket pct + value | Official LibTorch C++ (`minizero_galcon` + `.cfg`, default `<=50ms`: `S=14, K=4, m=4, c_scale=0.5`) | `MiniZeroEntityMCTSPlayer` (simultaneous 2-half-ply + pessimistic FPU, `sims=14, K=4, c_scale=0.5` default `<=50ms` / `sims=50, K=8, c_scale=1.0` / `sims=0` raw) | Pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`, `7/7 PASS`, supports `ModePure` ~2–4 ms, `ModeRerank` K=4 ~10–15 ms, and simultaneous `ModeMcts50ms` S=14 ~48 ms) |
| `minizero_exp_20p_ms_explore_v2_pct_iter346500` | Historical MiniZero v0.5.3 Reference (`2038.22 Elo` on `standard20` MCTS) | 4L × 80d Entity Transformer (`v1` 38ch schema, ~240K params), multi-select + 20-bucket pct + value | Official LibTorch C++ (`minizero_galcon` + `.cfg`) | `MiniZeroEntityMCTSPlayer` (`sims=0` raw / `sims=50` MCTS) | Pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mznet_test.vex`) |
| `wafflenn_ce1b` | Waffle (`ce1b`, mod `v0.0.54`, expert iteration + wide/multi-size/clock-aware) | 2L × 96d Transformer (`TF=73, GF=33, H=4`), `growCols` 81-pt grid + `Track()` + 12 wide/clock/rate globals + `fleetsByRelevance` | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 1.01 ms/tick) | `WaffleNNBot` (`weights_ce1b.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`, live in `g3_mod/nnarcade`) |
| `wafflenn_av1_s5` | Waffle (`av1_s5`, mod `v0.0.53-126`, 5-copy model soup) | 2L × 96d Transformer (`TF=73, GF=21, H=4`), `growCols` 81-pt grid + `Track()` | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 0.95 ms/tick) | `WaffleNNBot` (`weights_av1_s5.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `wafflenn_im7_ctl` | Waffle (`im7_ctl`, mod `v0.0.53-126`) | 2L × 96d Transformer (`TF=38, GF=10, H=4`) | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 0.83 ms/tick) | `WaffleNNBot` (`weights_im7_ctl.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `wafflenn_im5_ctl` | Waffle (`im5_ctl`, mod `v0.0.53`) | 2L × 96d Transformer (`TF=38, GF=10, H=4`) | Standalone C++17 (`wafflenn_core.hpp` + `wafflenn_obs.hpp`, 0.88 ms/tick) | `WaffleNNBot` (`weights_im5_ctl.npz`) | Official VEX (`nn.vex`, `nnbot.vex`, `nnw.vex`) |
| `aclaybrook_gen8_5_lean_v3_pure` | Austin Claybrook (`Gen 8.5 Lean v3` Pure, frozen `AClaybrook/galcon@099e192`) | 2L × 96d SwiGLU Relational Transformer (408,924 params, `48` entity / `16` global / `8` pair features) + AR multi-target decoder (`K<=3/2`) | Standalone C++17 (`gen8_core.hpp` + `gen8_weights.bin`, 2.21 ms/tick) | Static `AClaybrookGen8Bot(generation="8.5", mode="pure")` | Standalone Pure-VEX (`gen8.vex`, `gen8bot.vex`, `gen8w.vex`, `gen8_test.vex`, 7–14 ms/tick) |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | Austin Claybrook (`Gen 8.5 Lean v3 + Search v3_clean`, frozen `AClaybrook/galcon@099e192`) | Same 409K Transformer + 1-ply (`H=10/8`, `heur_horizon=24`, opponent reply, `conf_skip=0.94`) + active 2-ply tiebreak (`ply2_step=3, H=6`) + override margins (`0.035/0.025`) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp`, 11.01 ms/tick) | Static `AClaybrookGen8Bot(generation="8.5", mode="search")` | Standalone Pure-VEX (`gen8search.vex`, `gen8search_test.vex`, imports `"gen8"`, 6–62 ms/tick) |
| `aclaybrook_gen8_6_pure` | Austin Claybrook (`Gen 8.6` Pure, frozen `AClaybrook/galcon@a93bb71`) | 4L × 128d SwiGLU Relational Transformer (1,076,780 params, `pair_dim=10` `rel_arrival` + `divert_race`, per-layer pair bias, unified `K<=3`) | Standalone C++17 (`gen8_core.hpp` + `gen8_6_weights.bin`, 6.24 ms/tick) | Static `AClaybrookGen8Bot(generation="8.6", mode="pure")` | Standalone Pure-VEX (`gen86.vex`, `gen86bot.vex`, `gen86w.vex`, `gen86_test.vex`, 30–50 ms/tick) |
| `aclaybrook_gen8_6_search_v3` | Austin Claybrook (`Gen 8.6 + Search v3`, frozen `AClaybrook/galcon@a93bb71`) | Same 1.08M Transformer + Search v3 (`max_candidates=8`, `c_noredir` + `tactical_redirect`, 1-ply + 2-ply reactive override) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp`, 34.54 ms/tick) | Static `AClaybrookGen8Bot(generation="8.6", mode="search")` | Standalone Pure-VEX (`gen86search.vex`, `gen86search_test.vex`, imports `"gen86"`, 39–424 ms/tick) |
| `aclaybrook_gen8_6_mcts_v4` | Austin Claybrook (`Gen 8.6 + Search v4 MCTS`, frozen `AClaybrook/galcon@b08bff6`) | Same 1.08M Transformer + board-size-aware PUCT MCTS (`sims=24`, `leaf_batch=8`, `max_depth=3`, `v3_above_planets=20` fallback) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp` + `gen8_mcts.hpp`, 82.74 ms/tick) | Static `AClaybrookGen8Bot(generation="8.6", mode="mcts")` | Standalone Pure-VEX (`gen86mcts.vex`, `gen86mcts_test.vex`, imports `"gen86"` & `"gen86search"`, 27–769 ms/tick) |
| `aclaybrook_gen8_6_soup4_pure` | Austin Claybrook (`Gen 8.6 Soup4` Pure, 4-ckpt soup `b47+50+52+54`, frozen `AClaybrook/galcon@92bbc26`) | 4L × 128d SwiGLU Relational Transformer (1,050,712 params, `pair_dim=10`, per-layer pair bias, unified `K<=3`) | Standalone C++17 (`gen8_core.hpp` + `gen8_6_soup4_weights.bin`) | Static `AClaybrookGen8Bot(generation="8.6_soup4", mode="pure")` | Standalone Pure-VEX (`gen86soup4.vex`, `gen86soup4bot.vex`, `gen86soup4w.vex`, `gen86soup4_test.vex`, 20–40 ms/tick, Base-85 compact, live in `g3_mod/nnarcade`) |
| `aclaybrook_gen8_6_soup4_search_v3` | Austin Claybrook (`Gen 8.6 Soup4 + Search v3`, frozen `AClaybrook/galcon@92bbc26`) | Same 1.05M Soup4 Transformer + Search v3 (`max_candidates=8`, `c_noredir` + `tactical_redirect`, 1-ply + 2-ply reactive override) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp` + `gen8_6_soup4_weights.bin`) | Static `AClaybrookGen8Bot(generation="8.6_soup4", mode="search")` | Standalone Pure-VEX (`gen86soup4search.vex`, `gen86soup4search_test.vex`, imports `"gen86soup4"`, 15–437 ms/tick) |
| `aclaybrook_gen8_6_soup4_mcts_v4` | Austin Claybrook (`Gen 8.6 Soup4 + Search v4 MCTS`, frozen `AClaybrook/galcon@b08bff6/92bbc26`) | Same 1.05M Soup4 Transformer + board-size-aware PUCT MCTS (`sims=24`, `leaf_batch=8`, `max_depth=3`, `v3_above_planets=20` fallback) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp` + `gen8_mcts.hpp` + `gen8_6_soup4_weights.bin`) | Static `AClaybrookGen8Bot(generation="8.6_soup4", mode="mcts")` | Standalone Pure-VEX (`gen86soup4mcts.vex`, `gen86soup4mcts_test.vex`, imports `"gen86soup4"` & `"gen86soup4search"`, 18–1149 ms/tick) |
| `aclaybrook_gen8_7d_soup3_pure` | Austin Claybrook (`Gen 8.7d Soup3 / Hydra` Pure, 3-ckpt soup `g87d_b5+b6+b7`, frozen `AClaybrook/galcon@7ceeeb0`) | 6L × 128d SwiGLU Relational Transformer (1,381,936 params, `pair_dim=10`, per-layer pair bias, unified `K<=3`, v2 fixed-denominator norm) | Standalone C++17 (`gen8_core.hpp` + `gen8_7d_soup3_weights.bin` `G8W3`, 9.00 ms/tick) | Static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="pure")` | Standalone Pure-VEX (`gen87dsoup3.vex`, `gen87dsoup3bot.vex`, `gen87dsoup3w.vex`, `gen87dsoup3_test.vex`, 25–54 ms/tick, Base-85 compact + `SetLowMem`, live in `g3_mod/nnarcade`) |
| `aclaybrook_gen8_7d_soup3_search_v3` | Austin Claybrook (`Gen 8.7d Soup3 / Hydra + Search v3`, frozen `AClaybrook/galcon@7ceeeb0`) | Same 1.38M Hydra Transformer + Search v3 (`max_candidates=8`, `c_noredir` + `tactical_redirect` + round-trip filter, 1-ply + 2-ply reactive override) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp` + `gen8_7d_soup3_weights.bin`, 46.19 ms/tick) | Static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="search")` | Standalone Pure-VEX (`gen87dsoup3search.vex`, `gen87dsoup3search_test.vex`, imports `"gen87dsoup3"`, `3/3 PASS`) |
| `aclaybrook_gen8_7d_soup3_mcts_v4` | Austin Claybrook (`Gen 8.7d Soup3 / Hydra + Search v4 MCTS`, frozen `AClaybrook/galcon@7ceeeb0`) | Same 1.38M Hydra Transformer + board-size-aware PUCT MCTS (`sims=24`, `leaf_batch=8`, `max_depth=3`, `v3_above_planets=20` fallback) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp` + `gen8_mcts.hpp` + `gen8_7d_soup3_weights.bin`, 110.59 ms/tick) | Static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="mcts")` | Standalone Pure-VEX (`gen87dsoup3mcts.vex`, `gen87dsoup3mcts_test.vex`, imports `"gen87dsoup3"` & `"gen87dsoup3search"`, `3/3 PASS`) |
| `aclaybrook_gen8_7d_soup3_beam` | Austin Claybrook (`Gen 8.7d Soup3 / Hydra Beam`, frozen `AClaybrook/galcon@f76fa7f`, **2447.2 Elo** on 20p / **2767.8 Elo** on 26p) | Same 1.38M Hydra Transformer + Matched-Horizon Progressive 4-Ply Reactive Beam Search (`beam_k=4`, `root_op_k=2`, `react_steps=(2,2,2,2)` + `tail`, prune `4->2` after ply 2, native across all `<=32p` boards) | C++17 (`gen8_core.hpp` + `gen8_sim.hpp` linked to `sim_core.cpp` + `gen8_search.hpp` + `gen8_beam.hpp` + `gen8_7d_soup3_weights.bin`, 239.33 ms/tick) | Static `AClaybrookGen8Bot(generation="8.7d_soup3", mode="beam")` | Standalone Pure-VEX (`gen87dsoup3beam.vex`, `gen87dsoup3beam_test.vex`, imports `"gen87dsoup3"` & `"gen87dsoup3search"`, `3/3 PASS`, 34–2022 ms) |

## Building & Running Cross-Language Parity & Strength Benchmarks

All builds and benchmarks run CPU-only (`CUDA_VISIBLE_DEVICES=""`) so they never disturb active GPU training:

```bash
# Build all standalone C++17 bot binaries & shared libraries (WaffleNN + Gen 8.5 + Gen 8.6)
for d in wafflenn_im5_ctl wafflenn_im7_ctl wafflenn_av1_s5 wafflenn_ce1b \
         aclaybrook_gen8_5_lean_v3_pure aclaybrook_gen8_5_lean_v3_search_v3_clean \
         aclaybrook_gen8_6_pure aclaybrook_gen8_6_search_v3 aclaybrook_gen8_6_mcts_v4; do
  make -C bot_suite/$d/cpp all
done

# Run full cross-language parity, CPU latency, and game-level strength benchmark
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 bot_suite/benchmark_parity.py --mode all --seeds 3
```

Modes:
- `--mode parity`: Exact logit & action diff checks across all standalone bots (`C++17 ↔ Python` and `VEX ↔ Python` via `vexigo test` for all 3 WaffleNN bots, `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400`, both Gen 8.5 bots, and all 3 Gen 8.6 bots).
- `--mode latency`: Single-threaded CPU full-`act()` latency comparison (`C++17` vs `Python`).
- `--mode strength`: Paired Galcon games verifying **0 diverged ticks** (exact deterministic bots) and matching win records between `C++17` and `Python` implementations.

## Verified Cross-Language Parity & CPU Latency (`benchmark_parity.py --mode all --seeds 3`)

| Full Bot ID | C++17 ↔ Python Parity | VEX ↔ Python Parity | Python 1T CPU | C++17 1T CPU | Speedup | Paired Game Parity (vs `waffle`) |
|---|---|---|---:|---:|---:|---|
| `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` | `minizero_galcon` (`S=14, K=4, c=0.5`) | `mznet_test.vex`: `6/6 PASS` | — | ~45 ms (14-sim) | — | Verified exact in C++ & VEX |
| `wafflenn_ce1b` | `max_logit_diff = 1.05e-5`, `0` mismatches | `max_logit_diff = 9.54e-6` | 4.56 ms | **1.01 ms** | **4.51×** | **0/358** diverged (`wins py=5/5, cpp=5/5`) |
| `wafflenn_av1_s5` | `max_logit_diff = 1.62e-5`, `0` mismatches | `max_logit_diff = 5.48e-6` | 4.03 ms | **0.95 ms** | **4.22×** | **0/155** diverged (`wins py=3/3, cpp=3/3`) |
| `wafflenn_im7_ctl` | `max_logit_diff = 6.68e-6`, `0` mismatches | `max_logit_diff = 6.68e-6` | 2.71 ms | **0.83 ms** | **3.27×** | **0/203** diverged (`wins py=3/3, cpp=3/3`) |
| `wafflenn_im5_ctl` | `max_logit_diff = 1.14e-5`, `0` mismatches | `max_logit_diff = 5.48e-6` | 3.09 ms | **0.88 ms** | **3.49×** | **0/184** diverged (`wins py=3/3, cpp=3/3`) |
| `aclaybrook_gen8_5_lean_v3_pure` | `19/19 (100.0%)` exact (`v_diff < 1e-6`) | `gen8_test.vex`: `4/4 PASS` (7–14 ms) | 5.78 ms | **2.21 ms** | **2.61×** | **0/521** diverged (`wins py=3/3, cpp=3/3`) |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen8search_test.vex`: `3/3 PASS` (6–62 ms) | 26.88 ms | **11.01 ms** | **2.44×** | **0/283** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_6_pure` | `19/19 (100.0%)` exact (`v_diff < 1e-6`) | `gen86_test.vex`: `4/4 PASS` (30–50 ms) | 7.99 ms | **6.24 ms** | **1.28×** | **0/356** diverged (`wins py=3/3, cpp=3/3`) |
| `aclaybrook_gen8_6_search_v3` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen86search_test.vex`: `3/3 PASS` (39–424 ms) | 33.55 ms | **34.54 ms** | **0.97×** | **0/83** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_6_mcts_v4` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen86mcts_test.vex`: `3/3 PASS` (27–769 ms) | 85.31 ms | **82.74 ms** | **1.03×** | **0/267** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_6_soup4_pure` | `19/19 (100.0%)` exact (`v_diff < 1e-6`) | `gen86soup4_test.vex`: `4/4 PASS` (17–50 ms) | 8.25 ms | **6.73 ms** | **1.23×** | **0/598** diverged (`wins py=2/3, cpp=2/3`) |
| `aclaybrook_gen8_6_soup4_search_v3` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen86soup4search_test.vex`: `3/3 PASS` (15–437 ms) | 28.51 ms | **29.72 ms** | **0.96×** | **0/99** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_6_soup4_mcts_v4` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen86soup4mcts_test.vex`: `3/3 PASS` (18–1149 ms) | 80.84 ms | **77.70 ms** | **1.04×** | **0/117** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_7d_soup3_pure` | `19/19 (100.0%)` exact (`v_diff < 1e-6`) | `gen87dsoup3_test.vex`: `4/4 PASS` (25–54 ms) | 8.70 ms | **9.00 ms** | **0.97×** | **0/552** diverged (`wins py=3/3, cpp=3/3`) |
| `aclaybrook_gen8_7d_soup3_search_v3` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen87dsoup3search_test.vex`: `3/3 PASS` | 34.40 ms | **46.19 ms** | **0.74×** | **0/334** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_7d_soup3_mcts_v4` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen87dsoup3mcts_test.vex`: `3/3 PASS` (40–1527 ms) | 96.12 ms | **110.59 ms** | **0.87×** | **0/309** diverged (`wins py=2/2, cpp=2/2`) |
| `aclaybrook_gen8_7d_soup3_beam` | `12/12 (100.0%)` exact (`sim_core.cpp`) | `gen87dsoup3beam_test.vex`: `3/3 PASS` (34–2022 ms) | 193.55 ms | **239.33 ms** | **0.81×** | **0/475** diverged (`wins py=2/2, cpp=2/2`) |

> Note: Gen 8.5, Gen 8.6, and Gen 8.7d C++17 builds use `-ffp-contract=off` and link directly against `galcon_bot_arena/sim/sim_core.cpp` so both neural feature thresholds and 20 Hz search/MCTS/beam rollouts match Python bit-for-bit (`100.0%` exact state parity and `0` diverged ticks across every bot).

## Canonical Fixed-Anchor Bradley-Terry Elo Snapshot (`ladders/*_redir.json`)

| Full Bot ID | Canonical Ladder ID | `6p` Elo | `16p` Elo | `20p` Elo | `26p` Elo | `48p` Elo |
|---|---|---:|---:|---:|---:|---:|
| `aclaybrook_gen8_7d_soup3_beam` (`7ceeeb0+f76fa7f`, Hydra Beam) | `bot:gen8_7d_soup3_beam` | 1337.7 ± 24.9 | 2062.0 ± 28.4 | **2447.2 ± 27.1** | **2767.8 ± 30.2** | — |
| `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` (50-sim MCTS) | `bot:gz_0.7.4_mcts50` | 1459.0 ± 24.8 | 1993.8 ± 31.0 | 2371.4 ± 21.3 | 2649.2 ± 32.4 | 2927.4 ± 47.5 |
| `aclaybrook_gen8_7d_soup3_mcts_v4` (`7ceeeb0`, `b5+b6+b7` Hydra) | `bot:gen8_7d_soup3_mcts` | 1318.8 ± 22.5 | **2080.3 ± 32.5** | 2355.1 ± 21.0 | 2673.6 ± 32.9 | — |
| `aclaybrook_gen8_7d_soup3_search_v3` (`7ceeeb0`, `b5+b6+b7` Hydra) | `bot:gen8_7d_soup3_search` | 1281.5 ± 22.5 | 2056.1 ± 31.9 | 2335.2 ± 20.7 | 2673.6 ± 32.9 | — |
| `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` (`<=50ms` MCTS) | `bot:gz_0.7.4_50ms` | 1351.6 ± 22.7 | 1946.2 ± 30.9 | 2308.1 ± 20.4 | 2630.0 ± 32.0 | 2823.5 ± 42.4 |
| `minizero_exp_20p_boot_wafflenn_katago_rr_expand_rb_iter99500` (50-sim MCTS) | `bot:gz_0.7.4h_mcts50` | **1489.2 ± 28.9** | 1955.0 ± 29.5 | 2266.9 ± 27.5 | 2594.3 ± 31.2 | 2828.4 ± 41.0 |
| `aclaybrook_gen8_7d_soup3_pure` (`7ceeeb0`, `b5+b6+b7` Hydra) | `bot:gen8_7d_soup3_pure` | 1230.3 ± 22.8 | 2053.8 ± 31.8 | 2259.0 ± 20.0 | 2606.5 ± 31.8 | — |
| `minizero_exp_20p_katago_rr_expand_rb_iter136400` (50-sim MCTS) | `bot:gz_0.7.3c_mcts50` | 1443.6 ± 27.8 | 1999.2 ± 29.9 | 2245.5 ± 27.3 | 2594.3 ± 31.2 | 2574.9 ± 37.4 |
| `wafflenn_ce1b` (`v0.0.54`, expert iteration) | `bot:wafflenn_ce1b` | 1358.5 ± 23.4 | 1982.0 ± 23.6 | 2233.2 ± 23.9 | 2623.3 ± 24.0 | **3012.1 ± 38.5** |
| `minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400` (0-sim pure) | `bot:gz_0.7.4_pure` | 1275.9 ± 25.3 | 1991.5 ± 29.9 | 2214.1 ± 30.4 | 2557.5 ± 31.1 | 2492.1 ± 42.0 |
| `minizero_exp_20p_boot_wafflenn_katago_rr_expand_rb_iter99500` (`<=50ms` MCTS) | `bot:gz_0.7.4h_50ms` | 1458.5 ± 28.1 | 1928.1 ± 29.5 | 2203.3 ± 27.3 | 2465.9 ± 30.6 | 2790.3 ± 39.7 |
| `minizero_exp_20p_katago_rr_expand_rb_iter136400` (`<=50ms` MCTS) | `bot:gz_0.7.3c_50ms` | 1348.1 ± 27.0 | 2012.1 ± 30.1 | 2106.8 ± 28.3 | 2443.9 ± 30.8 | 2452.1 ± 40.0 |
| `minizero_exp_20p_boot_wafflenn_katago_rr_expand_rb_iter99500` (0-sim pure) | `bot:gz_0.7.4h_pure` | 1207.2 ± 28.7 | 1821.7 ± 30.8 | 2028.2 ± 30.4 | 2394.0 ± 31.6 | 2466.5 ± 39.5 |
| `minizero_exp_20p_katago_rr_expand_rb_iter136400` (0-sim pure) | `bot:gz_0.7.3c_pure` | 1087.8 ± 33.3 | 1798.8 ± 31.4 | 1974.7 ± 32.4 | 2309.5 ± 34.1 | 2281.0 ± 49.5 |
| `aclaybrook_gen8_6_soup4_mcts_v4` (`92bbc26`, `b47+50+52+54`) | `bot:gen8_6_soup4_mcts` | 1290.0 ± 21.5 | 1983.7 ± 21.8 | 2238.1 ± 22.1 | 2516.5 ± 22.0 | — |
| `aclaybrook_gen8_6_soup4_search_v3` (`92bbc26`, `b47+50+52+54`) | `bot:gen8_6_soup4_search` | 1308.9 ± 21.7 | 1952.2 ± 21.6 | 2233.5 ± 22.1 | 2516.5 ± 22.0 | — |
| `aclaybrook_gen8_6_soup4_pure` (`92bbc26`, `b47+50+52+54`) | `bot:gen8_6_soup4_pure` | 1187.0 ± 22.0 | 1838.7 ± 22.2 | 2157.8 ± 21.7 | 2430.0 ± 22.0 | — |
| `aclaybrook_gen8_6_search_v3` | `bot:gen8_6_search` | 1168.5 ± 24.3 | 1915.3 ± 23.9 | 2214.6 ± 25.7 | 2563.4 ± 26.7 | — |
| `aclaybrook_gen8_6_mcts_v4` | `bot:gen8_6_mcts` | 1184.4 ± 24.1 | 1956.4 ± 24.6 | 2197.5 ± 25.3 | 2563.4 ± 26.7 | — |
| `aclaybrook_gen8_6_pure` | `bot:gen8_6_pure` | 1074.8 ± 26.2 | 1865.3 ± 23.6 | 2157.6 ± 24.7 | 2422.4 ± 24.5 | — |
| `wafflenn_av1_s5` | `bot:wafflenn_av1_s5` | 1325.3 | 1891.7 | 2124.5 | 2469.3 | 2836.0 |
| `wafflenn_im7_ctl` | `bot:wafflenn_im7` | 1291.4 | 1827.7 | 2023.0 | 2323.0 | 2584.7 |
| `wafflenn_im5_ctl` | `bot:wafflenn_im5` | 1236.7 | 1797.6 | 2007.8 | 2321.8 | 2606.1 |
| `aclaybrook_gen8_5_lean_v3_search_v3_clean` | `bot:gen8_5_search` | 1095.0 | 1786.0 | 1976.6 | 2298.0 | — |
| `aclaybrook_gen8_5_lean_v3_pure` | `bot:gen8_5_pure` | 1006.4 | 1668.9 | 1885.0 | 2226.3 | — |
