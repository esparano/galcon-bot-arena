# HiveMind Optimization Protocol & Handoff Guide

> **Related Docs & Scripts:**
> - **Auto-Generated Release History:** [`PROMOTED_RELEASES.md`](PROMOTED_RELEASES.md) (generated from [`profiles/history.json`](profiles/history.json))
> - **Pooled Multi-Map Gate:** [`scripts/hivemind_opt/pooled_gate.py`](../../../scripts/hivemind_opt/pooled_gate.py)
> - **Release Promoter:** [`scripts/hivemind_opt/promote_from_pooled_report.py`](../../../scripts/hivemind_opt/promote_from_pooled_report.py)
> - **Release Table Renderer:** [`scripts/hivemind_opt/render_promoted_releases.py`](../../../scripts/hivemind_opt/render_promoted_releases.py)

This document captures the full HiveMind optimization protocol, architectural constraints, seed partition ledger, proven playbook, and Campaign 5 `MinimaxExpandMind` status so any session or worktree can resume cleanly with zero lost context.

---

## 1. Current Promoted Champions (`main` @ `bf31532`, Legacy `ExpandMind` Default)

| Track | Current Champion | Gate ΔElo ± CI95 (`8,640g`) | 16p / 26p Split | Mirror ΔElo | Top-4 C++ WR | Official 16p Ladder Elo | vs `36b61e6` (`200g`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Redirects-ON** | **[`v1.0.13`](profiles/v1.0.13.json)** | **+29.88 ± 14.07** `[+16.2, +44.3]` | `+35.0` / `+25.2` | `+63.3` (`59.0%`) | `78.92%` (`+0.46pp`) | **`+1328.4 ± 36.4`** (`#1`, `+100` vs `waffleopt`) | **+233.9 Elo** vs `v1.0.7` |
| **Redirects-OFF** | **[`v1.0.8-nr`](profiles/v1.0.8-nr.json)** | **+17.75 ± 13.32** `[+4.3, +30.9]` | `+10.7` / `+24.9` | `+45.5` (`56.5%`) | `75.23%` (`26p` 4-for-4) | **`+1393.2 ± 38.4`** (`+180` vs `sparkyn`) | **+110.8 Elo** vs `v1.0.5-nr` |

---

## 2. Non-Negotiable Constraints

1. **Always 1 Send Per Tick (`Expand` / Smith's Rule):** Never relax 1-send-per-tick in `MinimaxExpandMind` or `HiveMindBot` expansion execution.
2. **No Arbitrary Hard Thresholds:** Avoid brittle cutoffs (such as `"if num_planets >= 3"`). Keep decision logic smooth and physics-grounded.
3. **Compute Cap (`<= 6` CPU Threads Total):** Keep total concurrency `<= 6` across all active workers/subprocesses at all times, and pin single-threaded BLAS/OpenMP in every worker:
   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
   ```
   *(WSL environment: `/home/evan/miniconda3/envs/lightzero/bin/python`.)*
4. **Never Reuse Formal Gate Seeds:** Every formal promotion gate MUST run on a fresh, untouched seed block from Section 4 below, and immediately record the used block here when completed.

---

## 3. Official Promotion Gate & Release Workflow

### Pooled Multi-Map Promotion Gate (`scripts/hivemind_opt/pooled_gate.py`)
- **Opponent Pool & Weights:** **`1/3` Incumbent** (direct paired H2H mirror) + **`2/3` Top-4 C++ Field** (`waffleopt`, `waffle`, `sparky`, `sparkyn`; `1/6` each) on `50% 16p (480×320)` + `50% 26p_botwar (auto_size="g2_botwar", 618×412)`.
- **Estimator:** Exact Paired-Seed Common Random Numbers (CRN, both sides swapped) + Joint Weighted Bradley-Terry MLE (`2 * w_cpp` Fisher scaling) with stratified paired-seed bootstrap 95% CI (`B=2000`).
- **Pass Criteria (ALL required):**
  1. `pooled_combined.elo_diff >= +15.0`
  2. `pooled_combined.ci95_half_width < 15.0` (`max_ci_half_width=14.5`, typically `~480` pairs/opp = `4,800` cand-games / `8,640` total games)
  3. `mirror_vs_incumbent.elo_diff >= -15.0`
  4. `greedy` sanity check passes cleanly (`seed=2002`, `16p`, and `26p_botwar`).

### CLI Usage
```bash
# Run Pooled Multi-Map Gate (Redirects-ON; add --no-redirect for Redirects-OFF)
# Use --cand-expand minimax --inc-expand legacy to A/B MinimaxExpandMind vs ExpandMind without editing bot.py
python scripts/hivemind_opt/pooled_gate.py \
  --cand path/to/candidate.json \
  --inc galcon_bot_arena/bots/hivemind/profiles/latest_redir_on.json \
  --seed-start 344000 --max-pairs 480 --batch-pairs 60 --workers 6 \
  --inc-cache /tmp/inc_cache_344k.json \
  --out /tmp/gate_report_344k.json

# Promote a passing report (bumps profiles/, history.json, bot.py, and PROMOTED_RELEASES.md)
python scripts/hivemind_opt/promote_from_pooled_report.py \
  /tmp/gate_report_344k.json "<method>" "<summary notes>"

# Submit to official 16p Elo ladders (and commit + push to main)
python -m galcon_bot_arena ladder eval hivemind --as hivemind_v1.0.14 --opponents all --seeds 2000..2019 --workers 6
python -m galcon_bot_arena ladder eval hivemind --as hivemind_v1.0.9-nr --no-redirect --opponents all --seeds 2000..2019 --workers 6
```

---

## 4. Used Seed Partition Ledger (Do Not Reuse for Formal Gates)

| Seed Block | Track / Usage | Outcome |
| :--- | :--- | :--- |
| `40k`, `41k`, `42k` | Fixed anchor benchmark suites (`42k` = 9-bot `16p`+`26p_botwar`, `720g`) | Benchmark reference |
| `50k..107k` | Campaigns 1–2 mirror gates (`v1.0.1..v1.0.10`, `v1.0.1-nr..v1.0.5-nr`) | Legacy mirror gates |
| `110k`, `112k` | Pooled Gate retroactive audit (`v1.0.9` vs `v1.0.8`, `v1.0.10` vs `v1.0.8`) | Rejected `v1.0.9`, validated `v1.0.10` |
| `300k` (`240p`) | **`v1.0.6-nr`** Formal Pooled Gate (OFF) | **PASS** (`+20.15 ± 13.51`) |
| `302k` (`360p`) | **`v1.0.7-nr`** Formal Pooled Gate (OFF) | **PASS** (`+24.73 ± 14.48`) |
| `304k` (`360p`) | **`v1.0.11`** Formal Pooled Gate (ON) | **PASS** (`+19.49 ± 14.05`) |
| `306k` (`60p`), `308k` (`180p`) | `v1.0.8-nr` failed gate attempts (OFF) | Futility FAIL |
| `310k` (`480p`) | **`v1.0.8-nr`** Formal Pooled Gate (OFF) | **PASS** (`+17.75 ± 13.32`) |
| `314k` (`120p`) | `v1.0.9-nr` 202-D DE gate attempt (OFF) | Futility FAIL (`-12.40`) |
| `336k` (`480p`) | **`v1.0.12`** Formal Pooled Gate (ON) | **PASS** (`+19.60 ± 14.44`) |
| `340k` (`480p`) | **`v1.0.13`** Formal Pooled Gate (ON) | **PASS** (`+29.88 ± 14.07`) |
| `360k..451k` | Cross-codebase A/Bs (`360k`, `380k`) & Zero-leak LOO ablations | Diagnostics |
| `445k`, `448k`, `455k`, `458k`, `468k`, `475k` | `80p` Campaign 5 `MinimaxExpandMind` dev validation blocks | Dev screening |
| `610k`, `620k`, `630k`, `640k` | Campaign 5 CMA-ES training blocks | Training only |
| **`344_000+`** | **Next untouched Redirects-ON Formal Gate seed** | **UNUSED (Safe)** |
| **`318_000+`** | **Next untouched Redirects-OFF Formal Gate seed** | **UNUSED (Safe)** |

---

## 5. Proven Optimization Playbook & Known Pitfalls

1. **Zero-Leak LOO Ablation First:** Always ablate Minds via `MindWeights(0, 0, 0, 0)` (never merely zeroing `w_*`, which still allows `b_*_propose` bias leakage).
2. **Optimize Exact Pooled BT Elo, Never Raw Linear `pool_wr`:** At ~80% WR vs C++ bots, raw `pool_wr` over-weights the 50% mirror ~2.5× relative to C++ bots and pushes optimizers into mirror-specialist / C++-weak basins. Always score training candidates with `solve_pooled_bt_elo(...)` (`1/3` Incumbent + `2/3` Top-4).
3. **Compact High-SNR Surgical Passes (`<= 32–40D`, `10–12p` CRN/eval, `sigma0 ≈ 0.08–0.09`):**
   - Alternate Stage-1 surgical fixes (e.g., `v1.0.10`, `v1.0.7-nr`, `v1.0.12`, `v1.0.13`) with Pure Stage-2 `LinearWeightPolicy` recalibration (`v1.0.11`), keeping all other ~260 params bit-for-bit frozen.
   - Avoid dense CMA-ES above `~40D` at low per-eval sample counts (low per-dim SNR).
4. **Sparse Elitist Exact-CRN Pooled DE (`CR=0.16`):** Effective for global multi-basin recombination (`v1.0.6-nr`, `v1.0.7`) when seeded with diverse basins.
5. **Known Cliffs & Traps:**
   - **Redirects-OFF `CenterControl` cliff:** Cutting `w_center_grade` below `~0.55` bleeds `-3` to `-8pp` vs `waffle`/`waffleopt` on `16p`. Keep `w_center_grade ≈ 0.65–0.75`.
   - **`0.0`-boundary reflection drift:** Never include already-zeroed Mind weights inside clipped CMA-ES — one-sided `[0, 1]` clipping causes upward random-walk drift (`0.0 → 0.44`). Freeze zeroed Minds outside CMA-ES.
   - **Never weaken `ExpandMind` / `MinimaxExpandMind` defense reserves:** Dropping `defend_desired_reserved` / `redir_def_reserved` from `expand/state.py` caused `-40.5 Elo` (ON) and `-181.7 Elo` (OFF) regressions because expand poached JIT Wave-1/Wave-2 defense ships.
   - **Never ban `FeedFront` to `tp.owner == 0` on Redirects-OFF:** Caused `-28.0 Elo` regression (`sparkyn` dropped `-15.0pp`).

---

## 6. Campaign 5 `MinimaxExpandMind` Status (Starting Point for `v1.0.14`)

`MinimaxExpandMind` and all fixes below are already checked into `main` (commit `1416db5`), with `ExpandMind()` kept as default in `bot.py` until `MinimaxExpandMind` passes the `+15.0` Pooled Gate.

### Already Completed & Verified
- Exposed 9 `mm_*` physics tunables in [`params.py`](params.py), synced dynamically in `MinimaxExpandMind._sync_from_params(ctx)`.
- Fixed `26p_botwar` wall-clock timeout starvation (`time_budget_ms=50.0`, `budget_grace_max_ms=10.0`; worth `+55.7 Elo` on `26p` ON, `+13.7 Elo` on OFF).
- Fixed contested-neutral rejection loop (`blocked_expand_idxs`), deferred branch staging reserves (`deferred_reserves`), near-tie multi-branch grader emission (`b_prod >= top_prod - 15.0`, strictly 1 send/tick), and Redirects-ON idle-fleet `redirect_expand`.
- **Best Dev Benchmarks (`80p` vs Legacy Champions):**
  - **Redirects-ON (`455k` vs `v1.0.13`):** `+5.47 ± 35.64` overall (**`16p +36.03`** [`Top-4 82.03%`, `+5.31pp`; **`waffleopt 80.63%`, `+6.88pp`**], Mirror `49.4%`, `26p -23.1`; `Fix1+2+3` `+3.66` with `26p -10.7`).
  - **Redirects-OFF (`448k` vs `v1.0.8-nr`):** `-11.37 ± 35.66` overall (`16p` Top-4 `+1.56pp`, `26p` Mirror `+34.9`).

### Open `v1.0.14` Targets (Strictly 1 Send/Tick, No Hard Thresholds)
1. **Re-benchmark tightened near-tie Upgrade A (`b_prod >= top_prod - 15.0`)** on `455k`/`458k` (ON) and `448k`/`475k` (OFF) — earlier `+5.47`/`-23.48` runs predated the `15.0` prod-gap clamp that stopped `ClusterControl` from overriding `160p` tunnel chains on `26p_botwar`.
2. **Co-adapt `Attack(pressure)` on Redirects-ON:** `v1.0.13` has `b_attack_propose = +13.36` and `attack_pressure_bias = +9.53`, causing Rounds 2–9 of Tick 0 to dump `~80–84` ships off `P1` right after `MinimaxExpandMind`'s single opening send. Calming `Attack(pressure)` (`attack_pressure_bias=0, b_attack_propose=0, w_attack_propose=1`) gained `+12.5pp` on the hardest mirror block (`630036..47`). Keep `w_attack_propose >= 0.45` so mid-game offense doesn't collapse.
3. **Replace Binary `eff >= margin` Veto with Smooth Risk Scoring:** Eliminates hard stall cliffs where all neutrals barely miss `margin` (e.g., `seed 2002` vs `greedy` where `P4` scores `+3.96 < 4.5`, or `448029` `exp=1` in 480 ticks).
4. **Reconcile Unit Tests Before Switching `default_minds()`:** Calibrate `rush_punish` priority so it doesn't overpower `FloatMind` overkill dives (`test_float_mind_overkill`), and verify `test_hivemind_beats_pass_and_greedy_cleanly` (`seed 2002`) + `test_minimax_bug8_multimind_integration_b_c_d` (`seed 2004`).
