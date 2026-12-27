# Galcon Playtest (g3) Bot Testing Mod — Extended Edition

Based on Waffle's `galcon_nn_mod` (`ce1b` neural net, two-tab PLAYERS/MAP menu, mod v0.0.54+), extended with:

> **Pure-VEX Shadow-Particle Search (`mznet`):** Stateless / point-mass multi-step rollouts diverge in Galcon 3 because G3 exposes aggregate `(X, Y, Radius)` per fleet rather than individual ship coordinates/headings. `mznet/mzbot.vex` solves this with a stateful `O(K·F)` shadow-particle tracker (`mznet.Track(elapsed)` + `mznet.NewMatch()`, zero `O(m²)` ship-ship separation) that reconstructs obstacle-wrapped fleet geometry and turning arcs across ticks, enabling strong standalone **`GZ 0.9 1-PLY`** and **`GZ 0.9 MCTS14`** seats inside VEX's 16.67 ms/frame and 16 MB heap budgets.

1. **Standalone Pure-VEX `GalconZero v0.10.0` / `v0.9.0` / `v0.8.0-waffle` (`RAW` / `PONDER`) — Zero Bridge!**
   - Package: `mznet/` (`mznet.vex`, `mzbot.vex`, `mzw_0100.vex`, `mzw.vex`, `mzw_080w.vex`) — see `galconzero_versions.json` for the full version-to-checkpoint mapping.
   - Architecture: `6L × 96d` (`1.30M` params, `0.10.0`) & `4L × 80d` (`673K` params, `0.9.0` / `0.8.0-waffle`) Fast Bipartite Entity Transformer (`v6` 76ch schema), target-first multi-select (`P(d) · Subset(S | d) · P(q | S, d)`), joint planet+fleet selection, 20-bucket (`5%..100%`) send-percentage head + value head.
   - **`GZ 0.10 RAW` / `GZ 0.10 PONDER`**: `6L × 96d` pure self-play `iter 240,240` + `MCTS200` distill (`~2250` Raw / `~2510` Ponder Elo on `20p`, decisive endgames).
   - **`GZ 0.9 RAW`** (`ModePure`, pure self-play `iter 388,800` + `MCTS200` distill): 1-frame 0-sim raw policy (`~2–4 ms/move`, `2247.5` Elo on `20p`, `2515.6` on `26p`).
   - **`GZ 0.9 PONDER`** (`ModeMcts50ms`): anytime live tree search using G3's native `approxsim` (`~2450` Elo on `20p`).
   - **`GZ 0.8W RAW` / `GZ 0.8W PONDER`** (WaffleNN-bootstrapped `iter 257,300` + `MCTS200` distill): 1-frame 0-sim raw policy (`2277.5` Elo on `20p`, `2779.9` on `48p`) and live tree search (`~2430` Elo on `20p`).
   - *(For deeper external C++ MCTS — `gz_0.9.0_mcts50`, `gz_0.8.0_waffle_mcts50`, `mz_mcts:200` — flip `EnableBridgeUI = true` and use `GZ BRIDGE` or `ARENA BOT` via `start_bridge.ps1`.)*
2. **Standalone Pure-VEX `AClaybrook Gen 8.7d Soup3 / Hydra` (`HYDRA 8.7D RAW`) — Directly Inside `g3_mod/nnarcade/`**
   - **`HYDRA 8.7D RAW`** (`gen87dsoup3/`): frozen `AClaybrook/galcon@7ceeeb0` (`g87d_b5+b6+b7` 3-checkpoint soup, 6L × 128d 1.38M SwiGLU Relational Transformer, row-chunked VEX SIMD + multi-frame staging: `~4–8 ms` / 1–2 frames on `20p`, `~35 ms` / 7 frames at `<= 12 ms/frame` on `28p/48f`, `2230.1` Elo on `20p`, zero Elo loss vs sync against `wafflenn_ce1b`).
   - Uses Base-85 compact string-packed weights+scales + automatic `SetLowMem` streaming whenever paired with another neural net + on-demand load/unload so every 1v1 pairing (including Watch matches like `GZ 0.10 RAW vs GZ 0.9 RAW`, `GZ 0.10 RAW/PONDER vs HYDRA 8.7D RAW`, `HYDRA vs HYDRA`, and `WAFFLENN CMB4 vs HYDRA 8.7D RAW`) fits cleanly inside VEX's 16 MB live-heap limit (`25/25 PASS` in `vexigo test nnarcade`). *(For 4-ply reactive beam search `hydra_beam` with exact multi-ship rollouts, use `ARENA BOT` via `start_bridge.ps1`.)*
3. **External SQLite IPC Bridge (`bridge/` + `galcon_bot_arena.g3_bridge`)**
   - **`GZ BRIDGE`**: Defaults to `GalconZero v0.9.0` (`gz_0.9.0_iter388800_distill.pt`) with calibrated `<= 50 ms` Sampled Gumbel MCTS defaults (`S=14, K=4, m=4, c_scale=0.5`); hot-swappable checkpoints & sim budgets via `--mz-model`, `--mz-sims`, `--mz-sample-k`, and `--mz-c-scale`.
   - **`HIVEMIND`**: `galcon-bot-arena` HiveMind bot.
   - **`ARENA BOT`**: Type **any** `galcon-bot-arena` bot name right in the menu (`gz_0.9.0_mcts50`, `gz_0.9.0_50ms`, `gz_0.9.0_pure`, `gz_0.8.0_waffle_mcts50`, `hydra_beam`, `wafflenn_ce1b`, `waffleopt`, `counter`, `pressure`, `expand`, `mz_mcts:200`, etc.).
4. **Custom Arena UX Enhancements**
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
2. **Play standalone right away (no bridge required):** `WAFFLENN CMB4`, `GZ 0.10 RAW`, `GZ 0.10 PONDER`, `GZ 0.9 RAW`, `GZ 0.9 PONDER`, `GZ 0.8W RAW`, `GZ 0.8W PONDER`, `HYDRA 8.7D RAW`, `WAFFLE`, `SPARKY`, and `SPARKY+` all work out of the box with no background process.
3. **Enable bridge bots (`GZ BRIDGE`, `HIVEMIND`, `ARENA BOT`):**
   ```powershell
   .\g3_mod\start_bridge.ps1
   ```
   - Pass `-Local` to run purely on Windows Python (no WSL2).
   - Pass `-Device cuda` if you want GPU inference (defaults to `-Device cpu` so training runs are never disturbed).
   - Pass `-MzModel <path> -MzSims <N>` to test any new MiniZero Entity Transformer checkpoint.

## Re-exporting a Newer GalconZero Checkpoint to Pure VEX

`export_minizero_vex` auto-detects the checkpoint's feature schema (`v1`–`v6`) and edge dimension (`8` or `9`) directly from the `.pt` file, and resolves registered release IDs from `g3_mod/galconzero_versions.json`:

```powershell
# Export a registered version from g3_mod/galconzero_versions.json:
python -m galcon_bot_arena.g3_bridge.export_minizero_vex --version 0.9.0 --out g3_mod\mznet --parity
python -m galcon_bot_arena.g3_bridge.export_minizero_vex --version 0.8.0-waffle --slot-suffix _080W --out g3_mod\mznet --out-file mzw_080w.vex --parity

cd g3_mod
& "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe" test mznet
& "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe" test nnarcade
```
