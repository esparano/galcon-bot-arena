# Agent Guidelines (`galcon-bot-arena`)

## HTML Previews & Replays
- Always render HTML files (such as 20 Hz replay viewers) live in the browser rather than only sending the raw HTML code or `file://` source links (which open as text in the editor).
- Serve generated HTML files over a local HTTP server (e.g., `python -m http.server`) and open the rendered page in the browser pane so the user sees and can interact with the live preview directly.

## Bug Reports & Before/After Replays
- Whenever reporting or investigating a bot gameplay/decision bug, build a concrete **BEFORE** 20 Hz replay scenario first (when feasible) so the user can see the buggy behavior live in action before deciding on a fix.
- Once the fix is implemented, update the replay viewer to show **BEFORE and AFTER side-by-side** (separate tabs in the same multi-tab 20 Hz HTML viewer) alongside unit tests covering the exact scenario.

## Git Workflow (Commit, Merge to Main, Push)
- After every agreed-upon bug fix, feature, or ladder calibration is implemented and verified with passing tests, immediately **commit** the change, **merge to `main`**, and **push to `origin/main`** right away instead of batching multiple fixes uncommitted.
- Never stage or modify `profiles/` or unrelated external working-tree edits (such as active optimizer profile outputs).

## HiveMind Optimization Protocol
- Before tuning, gating, or promoting HiveMind profiles, read `galcon_bot_arena/bots/hivemind/OPTIMIZATION.md` (covers the Pooled Multi-Map Gate in `scripts/hivemind_opt/`, untouched seed ledger, strict 1-send/tick & no-hard-thresholds rules, and `<= 6` total CPU threads cap).

## Galcon Playtest (g3) Bot Testing Mod (`g3_mod/`)
- Extended copy of Waffle's `galcon_nn_mod` (`im5_ctl`, mod v0.0.53) living in `g3_mod/` with:
  - **Standalone pure-VEX MiniZero Entity Transformer (`MZ ETF`)** in `g3_mod/mznet/` (re-export any checkpoint with `python -m galcon_bot_arena.g3_bridge.export_minizero_vex --model <pt> --out g3_mod/mznet --parity`, verify via `vexigo.exe test mznet`).
  - **SQLite IPC bridge (`g3_mod/bridge/` + `galcon_bot_arena.g3_bridge`)** serving `MZ MCTS` (50-sim Entity TF MCTS), `GEN 6.5` / `GEN 6.5+` (AClaybrook), `HIVEMIND`, and `ARENA BOT` (any of the 15 `galcon-bot-arena` bots typed in the menu).
- **Pure-VEX Search Modes (`mznet` Stateful Shadow-Particle Tracker):** Do **not** use point-mass or stateless rollouts for multi-step VEX search (they diverge on planet-wrapped fleets and lost turn headings). `mznet/mzbot.vex` solves this with a persistent per-match `O(K·F)` shadow-particle tracker (`mznet.Track(elapsed)` + `mznet.NewMatch()`, zero `O(m²)` ship-ship separation, strictly public G3 fields) powering both **`GZ 1.0 1-PLY`** (`ModeRerank`, `K=12` particles, 1 frame `~7–16 ms` on 20p) and **`GZ 1.0 MCTS14`** (`ModeMcts50ms`, `S=14`, `K=8` particles, staged 4–6 frames `<=16 ms/frame`). Keep Hydra (`gen87dsoup3`) 0-sim pure-policy only.
- **Important Steam launch gotcha:** Do **not** launch `galcon.exe` directly outside Steam (it hits `SteamAPI_RestartAppIfNecessary()` and exits with code 0). Always launch Galcon Playtest (AppID `5155210`) via Steam:
  ```powershell
  Start-Process "C:\Program Files (x86)\Steam\steam.exe" -ArgumentList @("-applaunch", "5155210", "-mod", "C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\nnarcade")
  ```
- **Start the external bot bridge** (WSL2 full-C++ worker on `127.0.0.1:17420` + native Windows SQLite WAL relay watching `g3_mod\nnarcade\local.sqlite`, defaulting to `--device cpu` so GPU training runs aren't disturbed):
  ```powershell
  C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\start_bridge.ps1
  ```
  - Pass `-Local` to run natively on Windows Python without WSL2, `-Device cuda` for GPU inference, or `-MzModel <pt> -MzSims <N>` to test other MiniZero Entity Transformer checkpoints.
  - Press **F5** inside Galcon Playtest after starting the bridge to refresh the menu indicator to `BRIDGE: ONLINE`.
