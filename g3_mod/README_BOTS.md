# Galcon Playtest (g3) Bot Testing Mod — Extended Edition

Based on Waffle's `galcon_nn_mod` (`im7_ctl`, `tun2` Limited Net, `ns1` No-Counts Net, two-tab PLAYERS/MAP menu, mod v0.0.53-126+), extended with:

1. **Standalone Pure-VEX `GalconZero v0.7.4` (`GALCONZERO`)**
   - Package: `mznet/` (`mznet.vex`, `mzbot.vex`, `mzw.vex`) — see `galconzero_versions.json` for the full `0.X.Y` version-to-checkpoint mapping.
   - `GalconZero v0.7.4`: `4L × 80d` Fast Bipartite Entity Transformer (`v6` 76ch schema, `exp_20p_v6_pcr_deep_boot_wafflenn` @ `weight_iter_78400.pt`), target-first multi-select (`P(d) * Subset(S | d) * P(q | S, d)`), joint planet+fleet selection, 5%..100% conditional send-percentage head + value head (**~2369 Elo** @ 50-sim MCTS, `84.8%` vs `wafflenn_av1_s5`).
   - Runs **100% inside Galcon Playtest** in **~32 ms/move** (~8 frames at `MoveBudget=150`, ~4–5 ms/frame) with zero external daemon (`< 2.1e-6` float32 parity with PyTorch on both policy and value heads). Set `mznet.RerankK = 1` for ~6 ms raw-policy mode.
2. **External SQLite IPC Bridge (`bridge/` + `galcon_bot_arena.g3_bridge`)**
   - **`GALCONZERO MCTS`**: `GalconZero v0.7.4` with calibrated **`<= 50 ms` Sampled Gumbel MCTS defaults (`S=14, K=4, m=4, c_scale=0.5`, ~45.5 ms/move on 1 CPU thread)**; hot-swappable checkpoints & sim budgets via `--mz-model`, `--mz-sims`, `--mz-sample-k`, and `--mz-c-scale`.
   - **`GEN 6.5` / `GEN 6.5+`**: AClaybrook Gen 6.5 Pure and Gen 6.5 Search (`AClaybrook-galcon/checkpoints/galcon_gen6_pure.pt`).
   - **`HIVEMIND`**: `galcon-bot-arena` HiveMind bot.
   - **`ARENA BOT`**: Type **any** `galcon-bot-arena` bot name right in the menu (`waffleopt`, `counter`, `pressure`, `expand`, `greedy`, `arcade`, `wafflenn_im5`, `wafflenn`, `wafflenn_main`, `waffle`, `sparky`, `sparkyn`, `mcts`, `random`, `pass`, or `mz_raw`, `mz_mcts:100`, `ac:w31_search`).
3. **Custom Arena UX Enhancements**
   - **Map Seed Picker** on both the `PLAYERS` and `MAP` tabs (accepts integer or text seeds; blank = fresh random map).
   - **Pause Freeze + Seed Retry/New-Seed Menu**: Opening the pause menu (`Esc`) pauses the clock, simulation, fleets, production, and bots, and lets you edit/retry the current seed or launch a new seed immediately.
   - **Results Seed Retry/New-Seed Screen**: Shows the exact seed played with `RETRY SEED` and `NEW SEED` actions.
   - **Bot-vs-Bot Countdown Cap**: Caps countdown at 1 second when watching bot-vs-bot matches.

## Quick Start

1. **Open the mod in Galcon Playtest:**
   - Tap the diskette icon at the top right of the sign-in screen and select `galcon-bot-arena/g3_mod/nnarcade`
   - Or launch from terminal:
     ```powershell
     & "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\galcon.exe" -mod "C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\nnarcade"
     ```
2. **Play standalone right away:** `WAFFLE NN`, `MZ ETF`, `WAFFLE`, `SPARKY`, and `SPARKY+` all work out of the box with no background process.
3. **Enable bridge bots (`MZ MCTS`, `GEN 6.5`, `GEN 6.5+`, `HIVEMIND`, `ARENA BOT`):**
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
