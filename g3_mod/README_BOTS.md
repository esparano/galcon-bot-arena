# Galcon Playtest (g3) Bot Testing Mod — Extended Edition

Based on Waffle's `galcon_nn_mod` (`ce1b` neural net, two-tab PLAYERS/MAP menu, mod v0.0.54+), extended with:

1. **Standalone Pure-VEX `GalconZero v0.7.4` (`GALCONZERO PURE`, `GALCONZERO K4`, `GALCONZERO 50MS`)**
   - Package: `mznet/` (`mznet.vex`, `mzbot.vex`, `mzw.vex`) — see `galconzero_versions.json` for the full `0.X.Y` version-to-checkpoint mapping.
   - `GalconZero v0.7.4`: `4L × 80d` Fast Bipartite Entity Transformer (`v6` 76ch schema, `exp_20p_v6_pcr_deep_boot_wafflenn` @ `weight_iter_78400.pt`), target-first multi-select (`P(d) * Subset(S | d) * P(q | S, d)`), joint planet+fleet selection, 5%..100% conditional send-percentage head + value head.
   - Three standalone modes right in the menu (**zero external daemon**):
     - **`GALCONZERO PURE`** (`ModePure`): 0-sim raw policy (~2–4 ms/move, `< 2.1e-6` parity with PyTorch).
     - **`GALCONZERO K4`** (`ModeRerank`): 1-tick `K=4` value-head reranker + opponent greedy reply (~7–14 ms/move).
     - **`GALCONZERO 50MS`** (`ModeMcts50ms`): Full simultaneous 2-half-ply 14-sim Sampled Gumbel MCTS with C++ pessimistic FPU (`S=14, K=4, m=4, c_scale=0.5, gamma=0.998`, ~35–49 ms/move staged across ~3–6 frames, **2308 Elo** on 20p).
2. **Standalone Pure-VEX `AClaybrook Gen 8.6 Soup4` (`GEN 8.6 S4 PURE`) & `AClaybrook Gen 8.7d Soup3 / Hydra` (`HYDRA 8.7D PURE`) — Directly Inside `g3_mod/nnarcade/`**
   - **`GEN 8.6 S4 PURE`** (`gen86soup4/`): frozen `AClaybrook/galcon@92bbc26` (`b47+50+52+54` 4-checkpoint soup, 4L × 128d 1.05M SwiGLU Relational Transformer, ~20–40 ms/move on `<=32` planets, **2158 Elo** on 20p).
   - **`HYDRA 8.7D PURE`** (`gen87dsoup3/`): frozen `AClaybrook/galcon@7ceeeb0` (`g87d_b5+b6+b7` 3-checkpoint soup, 6L × 128d 1.38M SwiGLU Relational Transformer with v2 fixed-denominator normalization, ~25–54 ms/move on `<=32` planets, **2259 Elo** on 20p / **2607 Elo** on 26p).
   - Both use Base-85 compact string-packed weights+scales (`const WP` + `const WSC_P`, zero permanent `[]float` heap tax) + automatic `SetLowMem` Watch-mode transformer-layer streaming + on-demand load/unload so every 1v1 pairing (including Watch matches like `GALCONZERO 50MS vs HYDRA 8.7D PURE`, `GEN 8.6 S4 PURE vs HYDRA 8.7D PURE`, and `WAFFLENN CE1B vs HYDRA 8.7D PURE`) fits cleanly under VEX's 16 MB live-heap limit while 1v1 vs Human runs full-speed unpacked.
3. **External SQLite IPC Bridge (`bridge/` + `galcon_bot_arena.g3_bridge`)**
   - **`GZ BRIDGE`**: `GalconZero v0.7.4` with calibrated **`<= 50 ms` Sampled Gumbel MCTS defaults (`S=14, K=4, m=4, c_scale=0.5`, ~45.5 ms/move on 1 CPU thread)**; hot-swappable checkpoints & sim budgets via `--mz-model`, `--mz-sims`, `--mz-sample-k`, and `--mz-c-scale`.
   - **`HIVEMIND`**: `galcon-bot-arena` HiveMind bot.
   - **`ARENA BOT`**: Type **any** `galcon-bot-arena` bot name right in the menu (`waffleopt`, `counter`, `pressure`, `expand`, `greedy`, `arcade`, `wafflenn_ce1b`, `wafflenn_nore1b`, `wafflenn_av1_s5`, `wafflenn_im7`, `wafflenn_im5`, `wafflenn`, `wafflenn_main`, `waffle`, `sparky`, `sparkyn`, `mcts`, `random`, `pass`, `hydra`, `hydra_search`, `hydra_mcts`, `hydra_beam` [2447 Elo on 20p / 2768 Elo on 26p, ~194 ms/move CPU], `gen8_6_soup4_search`, `gen8_6_soup4_mcts`, `gz_0.7.3c_mcts50`, `gz_0.7.4h_mcts50`, or `mz_raw`, `mz_mcts:100`).
3. **Custom Arena UX Enhancements**
   - **Map Seed Picker** on both the `PLAYERS` and `MAP` tabs (accepts integer or text seeds; blank = fresh random map).
   - **Pause Freeze + Seed Retry/New-Seed Menu**: Opening the pause menu (`Esc`) pauses the clock, simulation, fleets, production, and bots, and lets you edit/retry the current seed or launch a new seed immediately.
   - **Results Seed Retry/New-Seed Screen**: Shows the exact seed played with `RETRY SEED` and `NEW SEED` actions.
   - **Bot-vs-Bot Countdown Cap**: Caps countdown at 1 second when watching bot-vs-bot matches.

## Quick Start

1. **Open the mod in Galcon Playtest:**
   - Tap the diskette icon at the top right of the sign-in screen and select `galcon-bot-arena/g3_mod/nnarcade`
   - Or launch through Steam:
     ```powershell
     Start-Process "C:\Program Files (x86)\Steam\steam.exe" -ArgumentList @("-applaunch", "5155210", "-mod", "C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\nnarcade")
     ```
2. **Play standalone right away (no bridge required):** `WAFFLENN CE1B`, `GALCONZERO PURE`, `GALCONZERO K4`, `GALCONZERO 50MS`, `GEN 8.6 S4 PURE`, `HYDRA 8.7D PURE`, `WAFFLE`, `SPARKY`, and `SPARKY+` all work out of the box with no background process.
3. **Enable bridge bots (`GZ BRIDGE`, `HIVEMIND`, `ARENA BOT`):**
   Run the one-command launcher in PowerShell:
   ```powershell
   .\g3_mod\start_bridge.ps1
   ```
   - Defaults to **WSL2 full-C++ worker** (all 15 `galcon-bot-arena` bots including C++ `waffleopt`/`counter`/`sparkyn` + fast C++ `sim_core.so` for MCTS & Gen 6.5 Search) paired with a **native Windows SQLite WAL relay** (zero cross-OS SQLite lock issues).
   - Pass `-Local` to run purely on Windows Python (no WSL2; supports `MZ MCTS`, `GEN 6.5`, `GEN 6.5+`, `HIVEMIND`, `wafflenn`, `mcts`).
   - Pass `-Device cuda` if you want GPU inference (defaults to `-Device cpu` so training runs are never disturbed).
   - Pass `-MzModel <path> -MzSims <N>` to test any new MiniZero Entity Transformer checkpoint.

## Re-exporting a Newer GalconZero Checkpoint to Pure VEX

`export_minizero_vex` auto-detects the checkpoint's feature schema (`v1`–`v6`) and edge dimension (`8` or `9`) directly from the `.pt` file, and resolves registered `0.X.Y` release IDs from `g3_mod/galconzero_versions.json`:

```powershell
# Export a registered version from g3_mod/galconzero_versions.json:
python -m galcon_bot_arena.g3_bridge.export_minizero_vex --version 0.7.4 --out g3_mod\mznet --parity

# Or export any checkpoint directly (v1, v2, v3, v4, v5, or v6 auto-detected):
python -m galcon_bot_arena.g3_bridge.export_minizero_vex `
    --model \\wsl.localhost\Ubuntu\home\evan\minizero_runs\<run>\model\weight_iter_<step>.pt `
    --label "GalconZero v0.X.Y" `
    --out g3_mod\mznet --parity
cd g3_mod
& "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe" test mznet
```
