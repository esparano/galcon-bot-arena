---
name: import-aclaybrook-bot
description: >-
  End-to-end pipeline to download Austin Claybrook's latest Galcon bot from
  AClaybrook/galcon, freeze weights and integrate into galcon-bot-arena, verify
  100% upstream parity, calibrate on all applicable canonical redirect ladders
  with zero anchor drift, add its 20p Elo GOAL benchmark to MiniZero TensorBoard,
  translate to standalone C++17 / Python / compact Base-85 pure VEX in bot_suite/,
  integrate into g3_mod/nnarcade (Galcon Playtest) under VEX's 16 MB heap budget,
  package a verified standalone release zip, and commit/merge/push cleanly.
  Use whenever the user asks to download, import, calibrate, port, or add
  Austin's / AClaybrook's latest Galcon bot.
---

# Import Latest AClaybrook (`AClaybrook/galcon`) Bot

End-to-end runbook for importing a new AClaybrook release into `galcon-bot-arena`, calibrating it on canonical ladders, adding its 20p Elo GOAL benchmark to MiniZero TensorBoard, porting it to standalone C++17 / Python / pure VEX in `bot_suite/`, and shipping it inside Galcon Playtest (`g3_mod/nnarcade`).

## Safety & Environment Guardrails

- **CPU-Only Execution (Anti-TDR):** Local RTX 5080 and WSL2 CPUs actively run MiniZero SP/OP training. **Never** launch CUDA from PyTorch during imports, parity checks, or calibrations. Always prefix WSL2 Python commands with:
  ```bash
  nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/evan/miniconda3/envs/lightzero/bin/python3
  ```
- **CPU Thread Cap:** Cap parallel calibration pools at `--workers 6`.
- **Atomic Ladder Writes:** `elo_ladder_galcon.py` polls canonical ladders every 15s; only mutate raw ladder JSONs via atomic `os.replace` (handled by `scripts/calibrate_fixed_anchor.py`).
- **Git Discipline:** Immediately commit, merge to `main`, and push to `origin/main` after **Milestone 1** (Python bot + ladders) and **Milestone 2** (`bot_suite/` + `g3_mod/` + release zip + docs). Never stage `profiles/` or unrelated edits.

---

## Phase 1 — Pull Upstream & Audit Architecture Diffs

1. Pull Austin's repo in WSL2 and inspect recent commits & checkpoints:
   ```bash
   cd /home/evan/AClaybrook-galcon && git pull --ff-only && git log -n 10 --oneline
   ```
2. **Always diff upstream model/feature/search code** against the previous frozen commit (e.g. `92bbc26`, `7ceeeb0`) so subtle feature or search changes are caught **without breaking previously frozen generations**:
   ```bash
   git diff <prev_sha>..HEAD -- galcon/gen8_model.py galcon/gen8_mcts.py galcon/gen8_search.py galcon/bots/
   ```
   Check specifically for:
   - `model_config` changes (`n_layers`, `d_model`, `n_heads`, `dim_ff`, `pair_dim`, `per_layer_pair_bias`, `midgame_k_max`, `opening_swap_t`).
   - Normalization / feature changes (e.g. `use_v2_norm`: `glob[11] = F/64.0`, `step_sum[2] = n_lt/32.0`, fp16 `> 5.0` threshold `5.001953125`, round-trip candidate filter in search/MCTS). Gate new behavior behind a boolean flag (`use_v2_norm` or new flag) defaulted `False` for older frozen versions.
   - Check checkpoint structure (`model_config`, `model_state_dict`, optional `opening_model_state_dict`, parameter count).

---

## Phase 2 — Freeze Weights & Integrate Python Bots

1. Copy the new `.pt` checkpoint into `galcon_bot_arena/bots/aclaybrook/weights/<slug>_<shortsha>.pt`.
2. Wire the new generation across:
   - `galcon_bot_arena/bots/aclaybrook/__init__.py` — export `GEN<X>_WEIGHTS_PATH` and version constants.
   - `galcon_bot_arena/bots/aclaybrook/extract.py` & `model.py` — add any gated feature/arch changes while keeping prior frozen generations bit-exact.
   - `galcon_bot_arena/bots/aclaybrook/bot.py` — add generation parsing, default weight path, feature flags, and version strings for `pure`, `search`, `mcts`.
   - `galcon_bot_arena/bots/registry.py`, `galcon_bot_arena/bots/__init__.py`, `galcon_bot_arena/cli.py` — register canonical IDs (`<slug>_pure`, `<slug>_search`, `<slug>_mcts`) and friendly aliases (e.g. upstream nickname).
   - `galcon_bot_arena/ladders.py` — update curated roster (`_CURATED_BOT_PREFERENCES` / deduplication) so the strongest variant is included while keeping the curated roster `<= 12` bots.
   - `tests/test_aclaybrook_gen8_bot.py` — add smoke tests for the new generation and aliases.
3. **Verify 100% bit-exact parity vs `/home/evan/AClaybrook-galcon`** across `pure`, `search`, and `mcts` on multi-seed midgame states (0 mismatches out of >=25 states per mode), and run:
   ```bash
   nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     /home/evan/miniconda3/envs/lightzero/bin/python3 -m pytest -q tests/test_aclaybrook_gen8_bot.py
   ```

---

## Phase 3 — Calibrate on Canonical Redirect Ladders & Milestone 1 Push

Gen 8 bots cap at `GEN8_MAX_PLANETS = 32`, so calibrate across all canonical redirect ladders with `num_planets <= 32` (`6p`, `16p`, `20p`, `26p`):

```bash
cd /mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena
nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/evan/miniconda3/envs/lightzero/bin/python3 -u scripts/calibrate_fixed_anchor.py \
  --bots <slug>_pure,<slug>_search,<slug>_mcts \
  --seeds 8000..8019 --workers 6 --mcts-mirrors-search-above 20
```

- `calibrate_fixed_anchor.py` plays 20 symmetric paired seeds (40 games/pair) against the top 5 anchors plus round-robin among candidates, fits fixed-anchor Bradley-Terry ratings (**zero drift** on all existing anchors), and writes ladder JSONs atomically.
- On `>20p` maps, `--mcts-mirrors-search-above 20` avoids slow redundant MCTS games if search v4 is identical or prohibitively slow (adjust only if needed).
- Update `tests/test_canonical_ladders.py` with the new canonical IDs and curated-roster assertions, then run:
  ```bash
  nice -n 10 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /home/evan/miniconda3/envs/lightzero/bin/python3 -m pytest -q tests/test_aclaybrook_gen8_bot.py tests/test_canonical_ladders.py
  ```
- **Milestone 1 Commit, Merge to `main`, and Push:** Stage ONLY `galcon_bot_arena/`, `ladders/`, `scripts/calibrate_fixed_anchor.py`, and `tests/test_aclaybrook_gen8_bot.py` + `tests/test_canonical_ladders.py` (never `profiles/`), commit, verify on `main`, and push to `origin/main`.

---

## Phase 4 — Add 20p Elo GOAL Benchmarks to MiniZero TensorBoard

Read the calibrated **20p** Elos from `ladders/g2_542x361_20p_sym_ns0-35_np15-100_t240_redir.json` and add flat GOAL reference lines (both Pure and MCTS/strongest variant, matching WaffleNN's GOAL lines) via `scripts/add_tensorboard_goal.py`:

```bash
cd /mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena
/home/evan/miniconda3/envs/lightzero/bin/python3 scripts/add_tensorboard_goal.py \
  --name <tb_slug>_pure --bot bot:<slug>_pure --register --no-restart
/home/evan/miniconda3/envs/lightzero/bin/python3 scripts/add_tensorboard_goal.py \
  --name <tb_slug>_mcts --bot bot:<slug>_mcts --register
```

- Verify via `bash /mnt/c/Users/Evan/.gemini/config/skills/minizero-sp-cluster/scripts/start_tensorboard.sh --list` and `curl -sI http://127.0.0.1:6006`.
- Always link TensorBoard using `http://127.0.0.1:6006/...` (never `localhost`) with the pinned key metrics URL from `minizero-sp-cluster`.

---

## Phase 5 — Translate to Standalone C++17, Python, and Pure VEX (`bot_suite/`)

1. **Update shared C++17 & exporter** (`bot_suite/shared/gen8_cpp/`):
   - If Phase 1 found any new feature/search flag, propagate it into `export_gen8_weights.py` (binary header `G8W3` + VEX `const`), `gen8_core.hpp`, `gen8_search.hpp`, `gen8_mcts.hpp`, `gen8_capi.cpp`.
   - Export exact float32 `.bin` and **Base-85 compact string-packed** VEX weights (`const WP` + `const WSC_P`, zero permanent `[]float` heap tax):
     ```bash
     /home/evan/miniconda3/envs/lightzero/bin/python3 bot_suite/shared/gen8_cpp/export_gen8_weights.py \
       --ckpt galcon_bot_arena/bots/aclaybrook/weights/<slug>_<shortsha>.pt \
       --bin-out bot_suite/shared/gen8_cpp/<slug>_weights.bin \
       --vex-out bot_suite/aclaybrook_<slug>_pure/vex/<vexpkg>w.vex \
       --vex-pkg <vexpkg> \
       --label "aclaybrook_<label> (<shortsha>, <params>K)" \
       --v2-norm --compact-wp
     ```
2. **Create all 3 `bot_suite/` packages** (mirroring `bot_suite/aclaybrook_gen8_7d_soup3_{pure,search_v3,mcts_v4}`):
   - `cpp/{bot.cpp,Makefile,README.md}` — compile with `-O3 -std=c++17 -Wall -Wextra` (0 warnings).
   - `python/bot.py` — standalone wrapper.
   - `vex/{<vexpkg>.vex,<vexpkg>bot.vex,<vexpkg>w.vex,<vexpkg>_test.vex,README.md}` (+ `<vexpkg>search*.vex`, `<vexpkg>mcts*.vex`).
   - Check `LIN_*` and `LN_*` index constants carefully when `n_layers` changes! Each extra transformer layer shifts `LIN_STEP_CTX..LIN_VAL_WDL_5` by `+4` and `LN_FINAL..LN_VAL_WDL` by `+2`.
3. **Generate & verify cross-language parity** (`gen_gen8_vex_tests.py`, `benchmark_parity.py`, `tests/test_bot_suite.py`):
   - Add the new family to `bot_suite/shared/gen8_cpp/gen_gen8_vex_tests.py` and generate `*_test.vex` files.
   - Add the new bots to `bot_suite/benchmark_parity.py`, `tests/test_bot_suite.py`, and `bot_suite/README.md`.
   - Verify 100.0% C++17 vs Python parity, full-game strength parity (`0` diverged ticks), and VEX parity (`PASS` on all pure/search/mcts `*_test.vex` via `vexigo.exe`).

---

## Phase 6 — Integrate into Galcon Playtest (`g3_mod/nnarcade`) Under VEX's 16 MB Heap Limit

### Critical VEX VM Memory Architecture

VEX enforces a **16 MiB (`16,777,216` B) live-memory ceiling** checked mid-execution and between frames:
- `[]float` is **4 bytes/float (`float32`)**, and `const` strings count 1 byte/char in `memstat()`.
- Always use `--compact-wp` **Base-85** (`1.25 B/weight` `const WP` + `2.5 B/scale` 16-bit `const WSC_P`) — never large `var WSC = []float{...}` arrays, which permanently tax heap even when a bot is unloaded.
- Implement `SetLowMem(bool)` + `unpackInto()` in `<vexpkg>.vex`:
  - **1v1 vs Human / Classic / Mirror (`lowMem = false`):** All layers stay unpacked in RAM for full speed (`~20–50 ms/move`).
  - **Watch Mode paired with another neural net (`lowMem = true`):** Transformer layers stay packed in `const WP` and stream layer-by-layer into a single reusable `layerBuf` during `Encode()`, saving `2.6–4.0 MiB` of resident heap so **every** neural-vs-neural Watch pairing fits with generous headroom.
- Ensure `Unload()` clears every package global slice/buffer (never leave unpacked weights or MCTS trees pinned when switching bots).

### Mod Integration Checklist

1. Copy `<vexpkg>.vex`, `<vexpkg>bot.vex`, `<vexpkg>w.vex`, and `<vexpkg>_test.vex` into `g3_mod/<vexpkg>/`.
2. Edit `g3_mod/nnarcade/nnarcade.vex`:
   - Import `"<vexpkg>"`.
   - Add `Side<Name>` constant, `SideName`, `SideLabel`, `SideKey`, `SideTip` (include calibrated 20p Elo and measured VEX ms/move), and place it right next to `SideHydra`/`SideSoup4` in `menuSides()`.
   - Wire `<Name>Ready`, `<Name>Wanted`, `SetLowMem(needsNet || needsMz || needsSoup4 || ...)`, `Unload()`, `Init(2000)` in `Tick()`, `SetMap` in both `Deal` and `dealClassic`, `Reset()`, and `Step()` for Blue & Red in `tickGalcon()`.
3. Edit `g3_mod/nnarcade/nnarcade_test.vex`:
   - Add `Side<Name>` to `testStandaloneVexBots`.
   - Add live Watch-mode tests pairing the new bot with WaffleNN, GalconZero 50ms, and the previous heaviest AClaybrook model, plus switching back to `You vs <Name>` to assert `LowMem() == false`.
4. Run full `vexigo.exe` verification from `g3_mod/`:
   ```powershell
   $vex = "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe"
   & $vex test <vexpkg>
   & $vex test gen87dsoup3
   & $vex test gen86soup4
   & $vex test mznet
   & $vex test nnarcade
   ```
   Every single test must pass (`0` memory-limit failures).
5. Update `g3_mod/package_standalone_mod.ps1` (`$files` + embedded `_pkg_verify_test.vex`), `g3_mod/PLAY.txt`, `g3_mod/README_BOTS.md`, and `g3_mod/nnarcade/README.txt`.
6. Build & verify the standalone release zip and archive under `g3_mod/releases/`:
   ```powershell
   $ts = Get-Date -Format "yyyy-MM-dd_HHmm"
   .\g3_mod\package_standalone_mod.ps1 -OutZip "C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\releases\galcon_bot_arena_mod_$ts.zip"
   ```
7. Run final `pytest` (`tests/test_aclaybrook_gen8_bot.py`, `tests/test_canonical_ladders.py`, `tests/test_bot_suite.py`) and **Milestone 2 Commit, Merge to `main`, and Push** (`bot_suite/`, `g3_mod/`, `scripts/add_tensorboard_goal.py`, `.agents/skills/import-aclaybrook-bot/`, `tests/test_bot_suite.py`).
