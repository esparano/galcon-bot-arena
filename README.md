# galcon-bot-arena

Unified Galcon physics simulator, tournament arena, 20 Hz HTML5 replay viewer, and bot suite (used both standalone and as the shared physics/Elo/bot backend for `LightZero`).

## Repo Structure

```text
galcon_bot_arena/
  sim/      Calibrated C++17 multi-ship Galcon 2/3 physics engine (sim_core.cpp,
            fast_sim_cpp.py, sim.py, rules.py) with Waffle G2 physics fixes
  elo/      Pure-NumPy Bradley-Terry MLE Elo solver, Swiss/ladder scheduler, EloLadder
  replay/   Interactive 20 Hz HTML5 replay recorder & viewer + procedural ship/spark sprites
  arena/    Multiprocessing simultaneous-tick GalconSim tournament arena (SimArena)
  probes/   Real Galcon 2 Lua physics & spawn probe mods, verifier, and recorded G2 traces
  bots/
    base.py       Common GalconBot protocol + PassBot / RandomSimBot baselines
    mcts.py       Pure C++ PUCT MCTS search engine & GalconSimMCTSBot (zero-NN)
    cpp/          Auto-compiled C++17 benchmark bots (Waffle, WaffleOpt, Sparky,
                  SparkyN, Greedy, Expand, Pressure, Arcade, Counter)
    hivemind/     HiveMind bot (Python port & evolution targeting Galcon 3 / Vex)
    registry.py   Unified make_bot() & SimArena make_bot_spec() factory
tests/      Full pytest suite covering sim, Elo, replay viewer, arena, probes, and all bots
```

## Quick Start (WSL + Windows C: Drive)

```bash
cd /mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena
/home/evan/miniconda3/envs/lightzero/bin/pytest -v
```

## CLI Usage

```bash
# List all registered bots (C++17 & Python)
python -m galcon_bot_arena bots

# Run a parallel round-robin tournament + auto-record top 20 Hz replays
python -m galcon_bot_arena tournament --bots all --seeds 100..109 --replays-out replays/round_robin.html

# Record specific 20 Hz replays (with mid-flight redirect arcs) and serve locally
python -m galcon_bot_arena replay \
  --match waffleopt:sparkyn:100 \
  --match waffleopt:waffle:102 \
  --match "mcts:16 vs hivemind@108" \
  --out replays/showcase.html --serve --port 8765

# Persistent calibrated Elo ladders (filenames auto-derived from map/rules config)
python -m galcon_bot_arena ladder list                          # list all saved ladders in ladders/
python -m galcon_bot_arena ladder show                          # g2_480x320_16p_sym_ns0-45_np15-100_t240_redir.json
python -m galcon_bot_arena ladder show --no-redirect            # g2_480x320_16p_sym_ns0-45_np15-100_t240_noredir.json

# Evaluate a candidate on either leaderboard (~5s)
python -m galcon_bot_arena ladder eval hivemind --as hivemind_v1
python -m galcon_bot_arena ladder eval hivemind --as hivemind_v1 --no-redirect
python -m galcon_bot_arena ladder eval mcts:32 --dry-run

# Calibrate a custom map/rules distribution (auto-names file in ladders/)
python -m galcon_bot_arena ladder calibrate --width 600 --height 400 --planets 24 --neutral-ships-max 50 --asymmetric
```

## Notes / Known Gaps
- **Galcon 3 (`G3_STANDARD`) physics parity:** Currently only the G3 planet radius formula (`8 + 0.16 * prod`), `physical_ship_count` (`galcon/fleet.go`), and `0–50` neutral ship range are reflected; turn rate, ship separation, opposing-owner separation, stuck-unit jitter, spawn settle gap, send rounding edge cases, and G3 map generation still need to be verified against the real Galcon 3 executable / probes.
