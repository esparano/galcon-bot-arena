# GalconZero `1.0.0` & `0.8.0-waffle` Release

Two frozen, self-contained **GalconZero** neural bots available in **Python**, **C++ (LibTorch)**, and **standalone Pure VEX** (Galcon Playtest / g3 mod — zero external daemon required):

- **`GalconZero 1.0.0`** — Trained **100% from scratch via AlphaZero/KataGo self-play** (zero imitation/bootstrapping). **#1 overall** on `16p`, `20p` (**`2638` Elo** @ 50-sim; **`2682` Elo** @ 200-sim), and `26p` (**`2760` Elo**, `16–0` vs. Hydra Beam).
- **`GalconZero 0.8.0-waffle`** — Bootstrapped from WaffleNN `av1_s5` then trained with deep-PCR RL. **#2** on `16p / 20p / 26p` and **#1 overall** on extreme out-of-distribution board sizes **`6p` (`1557`)** and **`48p` (`2909`)**.

---

## Elo Ratings (Canonical Redirect Ladders, Official Timeout Rule)

All ratings are fixed-anchor Bradley-Terry Elos anchored to `random = 0` (`ladders/*_redir.json`, zero anchor drift):

| Bot | Mode | `6p` | `16p` | `20p` | `26p` | `48p` |
|---|---|---:|---:|---:|---:|---:|
| **`gz_1.0.0`** *(200-sim)* | `S=200, K=16, m=32` | — | — | **`2682.0 ± 35.1`** | — | — |
| **`gz_1.0.0_mcts50`** | `S=50, K=8, m=8` | `1539.3 ± 29.1` | **`2173.8 ± 29.3`** | **`2637.9 ± 32.5`** | **`2760.4 ± 34.8`** | `2819.5 ± 34.8` |
| **`gz_0.8.0_waffle`** *(200-sim)* | `S=200, K=16, m=32` | — | — | `2585.4 ± 37.2` | — | — |
| **`gz_0.8.0_waffle_mcts50`** | `S=50, K=8, m=8` | **`1557.4 ± 29.6`** | `2090.7 ± 27.1` | `2488.0 ± 26.5` | `2679.0 ± 31.6` | **`2908.5 ± 36.6`** |
| **`gz_1.0.0_50ms`** | `S=14, K=4, m=4, c=0.5` | `1419.0 ± 27.0` | `2066.8 ± 26.7` | `2434.7 ± 25.4` | `2603.6 ± 30.0` | `2694.0 ± 35.4` |
| **`gz_0.8.0_waffle_50ms`** | `S=14, K=4, m=4, c=0.5` | `1410.4 ± 27.0` | `2033.5 ± 26.3` | `2387.4 ± 24.8` | `2519.8 ± 29.6` | `2825.2 ± 34.9` |
| **`gz_0.8.0_waffle_pure`** | `0`-sim policy | `1284.3 ± 27.8` | `1922.3 ± 26.8` | `2277.5 ± 24.8` | `2486.1 ± 29.9` | `2779.9 ± 34.6` |
| **`gz_1.0.0_pure`** | `0`-sim policy | `1252.3 ± 28.5` | `1979.3 ± 26.2` | `2247.5 ± 25.2` | `2515.6 ± 29.6` | `2717.4 ± 35.0` |
| *Reference:* `gz_0.7.4_mcts50` | prev GalconZero #1 | `1464.5` | `1976.8` | `2349.0` | `2530.0` | `2899.4` |
| *Reference:* `gen8_7d_soup3_beam` | Hydra 8.7d 4-ply Beam | `1320.3` | `2008.3` | `2300.1` | `2580.5` | — |
| *Reference:* `wafflenn_ce1b` | WaffleNN `ce1b` | `1358.3` | `1930.9` | `2241.1` | `2487.7` | `2830.4` |

Headline `20p` matchups for `gz_1.0.0_mcts50`: **`24–0`** vs. `wafflenn_ce1b`, **`22–2`** vs. `gen8_7d_soup3_beam`, **`19–5`** vs. `gz_0.7.4_mcts50`, **`16–8`** vs. `gz_0.8.0_waffle_mcts50` (and **`47–1`** vs. `gz_0.7.4_mcts50` at `200`-sim).

---

## Model Overview

- **Architecture:** `4`-layer × `80d` Fast Bipartite Entity Transformer (`~294K` parameters, `2.8 MB` TorchScript `.pt`) over `v6` `76`-channel planet/fleet features (`v2_core` + exact `PlanetTimeline` arrivals + safe surplus + `log1p K` obstacle edges).
- **Action Space:** Simultaneous `0.25s` ticks (`20 Hz` physics), target-first multi-select (`P(d) · Subset(S|d) · P(q|S,d)`) supporting joint planet sends, mid-flight fleet redirection, and `5%..100%` send percentages, plus a scalar value head.
- **Training & Distillation:** Trained on `20p` maps with KataGo `~1.3×` replay ratio, expanding replay window, deep Playout Cap Randomization (`full=128–160, p_full=0.40`), staged LR cooldown (`3e-4 → 1e-4 → 3e-5`), and **noise-free `MCTS200` offline relabeling + full-network distillation**. Each version ships as **one unified distilled checkpoint** used across every simulation budget (`0`, `14`, `50`, and `200` sims).

---

## Simulation Budgets & Latency (20p, 1-Thread CPU)

All search modes use noise-free **Simultaneous Sampled Gumbel MCTS** (`gamma=0.998`, `c_visit=50`, `think_batch_size=1`):

| Mode | Bot Suffix | Sims (`S`) | `K` | `m` | `c_scale` | 1T CPU Latency (C++ / VEX) |
|---|---|---:|---:|---:|---:|---|
| **Pure Policy** | `_pure` | `0` | `1` | — | — | `~2–4 ms` |
| **Real-Time (`≤ 50 ms`)** | `_50ms` | `14` | `4` | `4` | `0.5` | `~45 ms` C++ / `~45–62 ms` VEX |
| **Standard Search** | `_mcts50` | `50` | `8` | `8` | `1.0` | `~140 ms` C++ / `~180–220 ms` VEX |
| **High-Budget Search** | `mode="mcts200"` | `200` | `16` | `32` | `1.0` | `~645–707 ms` C++ |

---

## How to Run & Evaluate

### 1. Python / CLI (`galcon-bot-arena`)

```bash
# Install in editable mode (Python 3.10+, PyTorch CPU or CUDA)
pip install -e .

# Run a head-to-head match on standard 20p (use CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 for clean CPU runs)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  galcon-arena match --bot-a gz_1.0.0_50ms --bot-b wafflenn_ce1b \
    --preset standard20 --seeds 1000..1019

# Available registered bot IDs:
#   gz_1.0.0_pure, gz_1.0.0_50ms, gz_1.0.0_mcts50
#   gz_0.8.0_waffle_pure, gz_0.8.0_waffle_50ms, gz_0.8.0_waffle_mcts50
```

```python
from galcon_bot_arena.bots import make_bot

bot_50ms  = make_bot("gz_1.0.0_50ms", device="cpu")
bot_200   = make_bot("galconzero", version="1.0.0", mode="mcts200", device="cpu")
bot_waff  = make_bot("gz_0.8.0_waffle_mcts50", device="cpu")
```

### 2. Play Live in Galcon Playtest (`g3_mod/nnarcade`, Standalone Pure VEX)

No Python, PyTorch, or external bridge needed — all 6 GalconZero bots (`GZ 1.0 PURE / 50MS / MCTS50`, `GZ 0.8W PURE / 50MS / MCTS50`), `HYDRA 8.7D PURE / BEAM`, and `WAFFLENN CE1B` run natively inside the game:

1. Unzip the latest `g3_mod/releases/galcon_bot_arena_mod_*.zip` (or point directly to `g3_mod/nnarcade`).
2. In **Galcon Playtest** (`v0.0.54-1+`), tap the diskette icon on the sign-in screen and select the `nnarcade` folder (or launch with `-mod <path>/nnarcade`).

### 3. Standalone Multi-Language Suites & Parity Verification (`bot_suite/`)

- **C++ / Python / VEX packages:** `bot_suite/galconzero_1.0.0/` and `bot_suite/galconzero_0.8.0_waffle/` (frozen weights in `galcon_bot_arena/bots/galconzero/weights/`).
- **Verify C++ ↔ Python and PyTorch ↔ VEX parity:**
  ```bash
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
    python3 bot_suite/benchmark_parity.py --mode parity \
      --bots galconzero_1.0.0,galconzero_0.8.0_waffle,aclaybrook_gen8_7d_soup3_beam
  ```
