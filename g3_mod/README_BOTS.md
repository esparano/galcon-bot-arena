# Galcon Playtest (g3) Bot Testing Mod — Extended Edition

Based on Waffle's `galcon_nn_mod` (`ce1b` neural net, two-tab PLAYERS/MAP menu, mod v0.0.54+), extended with:

> **Pure-VEX Shadow-Particle Search (`mznet`):** Stateless / point-mass multi-step rollouts diverge in Galcon 3 because G3 exposes aggregate `(X, Y, Radius)` per fleet rather than individual ship coordinates/headings. `mznet/mzbot.vex` solves this with a stateful `O(K·F)` shadow-particle tracker (`mznet.Track(elapsed)` + `mznet.NewMatch()`, zero `O(m²)` ship-ship separation) that reconstructs obstacle-wrapped fleet geometry and turning arcs across ticks, enabling strong standalone **`GZ 1.0 1-PLY`** and **`GZ 1.0 MCTS14`** seats inside VEX's 16.67 ms/frame and 16 MB heap budgets.

1. **Standalone Pure-VEX `GalconZero v1.0.0` (`PURE` / `1-PLY` / `MCTS14`) & `v0.8.0-waffle` (`PURE`) — Zero Bridge!**
   - Package: `mznet/` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mzw_080w.vex`) — see `galconzero_versions.json` for the full version-to-checkpoint mapping.
   - Architecture: `4L × 80d` Fast Bipartite Entity Transformer (`v6` 76ch schema, `~294K` params), target-first multi-select (`P(d) · Subset(S | d) · P(q | S, d)`), joint planet+fleet selection, 20-bucket (`5%..100%`) send-percentage head + value head. Compact Base-85 int8 weight packs (`const WP` + `const WSC_P`, `1036 KiB` each, `<= 9.85e-4` parity vs PyTorch, `14/14 PASS`).
   - **`GZ 1.0 PURE`** (`ModePure`, pure self-play `iter 388,800` + `MCTS200` distill): 1-frame 0-sim raw policy (`~2–4 ms/move`, `2247.5` Elo on `20p`, `2515.6` on `26p`).
   - **`GZ 1.0 1-PLY`** (`ModeRerank`, `K=4, opp=1, Shadow K=8`, `MzRerankBudget=260`): stateful `O(8·F)` shadow-particle 1-tick reranker (`~7–15 ms` single-frame on `20p`, `~22–30 ms` / 2 frames on `28p`; `+116 Elo` over Pure on G3 rules, matching exact multi-ship Oracle).
   - **`GZ 1.0 MCTS14`** (`ModeMcts50ms`, `S=14, K=4, m=4, c_scale=0.5, Shadow K=6`, `MzMctsBudget=160`): multi-ply Sampled Gumbel MCTS with stateful shadow-particle physics (`~50–82 ms` staged across 4–5 frames at `<= 16 ms/frame`, zero frame drops; `+220–298 Elo` over Pure on G3 rules, beats `wafflenn_ce1b` `75.0%` / `+191 Elo`).
   - **`GZ 0.8W PURE`** (`ModePure`, WaffleNN-bootstrapped `iter 257,300` + `MCTS200` distill): 1-frame 0-sim raw policy (`~2–4 ms/move`, `2277.5` Elo on `20p`, `2779.9` on `48p`).
   - *(For deeper external C++ MCTS — `gz_1.0.0_mcts50`, `gz_0.8.0_waffle_mcts50`, `mz_mcts:200` — use `GZ BRIDGE` or `ARENA BOT` via `start_bridge.ps1`.)*
2. **Standalone Pure-VEX `AClaybrook Gen 8.7d Soup3 / Hydra` (`HYDRA 8.7D PURE`) — Directly Inside `g3_mod/nnarcade/`**
   - **`HYDRA 8.7D PURE`** (`gen87dsoup3/`): frozen `AClaybrook/galcon@7ceeeb0` (`g87d_b5+b6+b7` 3-checkpoint soup, 6L × 128d 1.38M SwiGLU Relational Transformer, row-chunked VEX SIMD + multi-frame staging: `~4–8 ms` / 1–2 frames on `20p`, `~35 ms` / 7 frames at `<= 12 ms/frame` on `28p/48f`, `2230.1` Elo on `20p`, zero Elo loss vs sync against `wafflenn_ce1b`).
   - Uses Base-85 compact string-packed weights+scales + automatic `SetLowMem` streaming (`LOWMEM_KEEP_LAYERS = 3`) whenever paired with another neural net + on-demand load/unload so every 1v1 pairing (including Watch matches like `GZ 1.0 PURE vs GZ 0.8W PURE`, `GZ 1.0 PURE/MCTS14 vs HYDRA 8.7D PURE`, `HYDRA vs HYDRA`, and `WAFFLENN CE1B vs HYDRA 8.7D PURE`) fits cleanly inside VEX's 16 MB live-heap limit (`12/12 PASS` in `vexigo test nnarcade`). *(For 4-ply reactive beam search `hydra_beam` with exact multi-ship rollouts, use `ARENA BOT` via `start_bridge.ps1`.)*
3. **External SQLite IPC Bridge (`bridge/` + `galcon_bot_arena.g3_bridge`)**
   - **`GZ BRIDGE`**: Defaults to `GalconZero v1.0.0` (`gz_1.0.0_iter388800_distill.pt`) with calibrated `<= 50 ms` Sampled Gumbel MCTS defaults (`S=14, K=4, m=4, c_scale=0.5`); hot-swappable checkpoints & sim budgets via `--mz-model`, `--mz-sims`, `--mz-sample-k`, and `--mz-c-scale`.
   - **`HIVEMIND`**: `galcon-bot-arena` HiveMind bot.
   - **`ARENA BOT`**: Type **any** `galcon-bot-arena` bot name right in the menu (`gz_1.0.0_mcts50`, `gz_1.0.0_50ms`, `gz_1.0.0_pure`, `gz_0.8.0_waffle_mcts50`, `hydra_beam`, `wafflenn_ce1b`, `waffleopt`, `counter`, `pressure`, `expand`, `mz_mcts:200`, etc.).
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
2. **Play standalone right away (no bridge required):** `WAFFLENN CE1B`, `GZ 1.0 PURE`, `GZ 1.0 1-PLY`, `GZ 1.0 MCTS14`, `GZ 0.8W PURE`, `HYDRA 8.7D PURE`, `WAFFLE`, `SPARKY`, and `SPARKY+` all work out of the box with no background process.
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
python -m galcon_bot_arena.g3_bridge.export_minizero_vex --version 1.0.0 --out g3_mod\mznet --parity
python -m galcon_bot_arena.g3_bridge.export_minizero_vex --version 0.8.0-waffle --slot-suffix _080W --out g3_mod\mznet --out-file mzw_080w.vex --parity

cd g3_mod
& "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe" test mznet
& "C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe" test nnarcade
```
