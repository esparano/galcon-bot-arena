# Galcon Playtest (g3) Bot Testing Mod — Extended Edition

Based on Waffle's `galcon_nn_mod` (`im5_ctl`, mod v0.0.53), extended with:

1. **Standalone Pure-VEX MiniZero Entity Transformer (`MZ ETF`)**
   - Package: `mznet/` (`mznet.vex`, `mzbot.vex`, `mzw.vex`)
   - Exported from `exp_20p_etf_4l80_sim025_vs010_aux` (`4L × 80d` Fast Bipartite Entity Transformer, 10 landing ETA buckets, 5%..100% conditional send-percentage head + fleet redirection).
   - Runs **100% inside Galcon Playtest** in **2–4 ms/move** with zero external daemon (`< 1e-5` float32 parity with PyTorch).
2. **External SQLite IPC Bridge (`bridge/` + `galcon_bot_arena.g3_bridge`)**
   - **`MZ MCTS`**: MiniZero Entity Transformer with full **50-sim Sampled Gumbel MCTS** (hot-swappable checkpoints via `--mz-model` and `--mz-sims`).
   - **`GEN 6.5` / `GEN 6.5+`**: AClaybrook Gen 6.5 Pure and Gen 6.5 Search (`AClaybrook-galcon/checkpoints/galcon_gen6_pure.pt`).
   - **`HIVEMIND`**: `galcon-bot-arena` HiveMind bot.
   - **`ARENA BOT`**: Type **any** `galcon-bot-arena` bot name right in the menu (`waffleopt`, `counter`, `pressure`, `expand`, `greedy`, `arcade`, `wafflenn_im5`, `wafflenn`, `wafflenn_main`, `waffle`, `sparky`, `sparkyn`, `mcts`, `random`, `pass`, or `mz_raw`, `mz_mcts:100`, `ac:w31_search`).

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

## Re-exporting a Newer MiniZero Entity Transformer to Pure VEX

```powershell
python -m galcon_bot_arena.g3_bridge.export_minizero_vex `
    --model \\wsl.localhost\Ubuntu\home\evan\minizero_runs\<run>\model\weight_iter_<step>.pt `
    --out g3_mod\mznet --parity
cd g3_mod
& "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe" test mznet
```
