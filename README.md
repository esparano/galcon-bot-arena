# galcon-hivemind

Standalone Python + C++17 Galcon physics simulator, Galcon 2/3 physics verification suite, and (next phase) the Python port & evolution of **HiveMind** — a modular, pure-heuristic Galcon bot targeting Galcon 3 (with an eventual Vex port and optional value-net integration later).

## Repo Structure

```text
sim/        Auto-compiled C++17 Galcon physics engine (sim_core.cpp, fast_sim_cpp.py, sim.py)
            and versioned G2/G3 rules profiles (rules.py)
bots/       Standalone pure-search / heuristic bots (mcts_bot.py: zero-NN C++ MCTS baseline)
probes/     Real Galcon 2 physics probe mod (mod_physics_probe.lua, mod_spawn_probe.lua)
            + Python parity verifier (verify_physics.py) and recorded traces (traces/)
tests/      Pytest suite covering C++/Python simulator parity, probe verification, and bots
```

## Quick Start (WSL + Windows C: Drive)

The repo lives on `C:\Users\Evan\Documents\GitHub\galcon-hivemind`, and runs cleanly from WSL where `/usr/bin/g++` auto-compiles `sim/sim_core.cpp` into `/tmp`:

```bash
cd /mnt/c/Users/Evan/Documents/GitHub/galcon-hivemind

# Run tests (verifies C++ compilation, C++/Python bit-exact parity, and probe verifier):
/home/evan/miniconda3/envs/lightzero/bin/pytest -q

# Self-check the physics verifier pipeline:
/home/evan/miniconda3/envs/lightzero/bin/python3 -m probes.verify_physics --self-check -v
```

## Verifying `sim_core.cpp` Against Real Galcon 2 Physics

1. Copy [`probes/mod_physics_probe.lua`](probes/mod_physics_probe.lua) into your Galcon 2 mods directory.
2. Launch it in Galcon 2. It automatically runs 10 deterministic micro-scenarios at native 60 Hz physics (8× fast-forward) and logs full 20 Hz trajectories to both `g2.data` and `%APPDATA%\Galcon 2\cuzcode.log`.
3. Once the screen says **Physics Probe Complete!**, extract and diff the trace against `sim_core.cpp`:

```bash
/home/evan/miniconda3/envs/lightzero/bin/python3 -m probes.verify_physics \
  --from-log \
  --save-trace probes/traces/g2_latest.json \
  --verbose
```

### Scenarios Covered
1. `free_flight_1` — single-ship flight speed, spawn offset, arrival radius
2. `free_flight_20` — 20-ship flock flight & gradual landing spread
3. `free_flight_100` — 100-ship large flock elongation & arrival curve
4. `prod_and_rounding` — production rates (`15/50/100`), `planet_r(prod)`, fractional ships & send rounding
5. `obstacle_center_20` — dead-center antipode obstacle pushout
6. `obstacle_offset_60` — 60 ships grazing an off-center large planet
7. `bottleneck_gap_60` — 60 ships squeezing through a 24u 2-planet bottleneck
8. `multi_fleet_same_target` — staggered friendly fleets converging on one target
9. `redirect_90_and_180` — 90° turn and 180° U-turn redirect turning radius & speed
10. `contested_capture` — simultaneous equal 3-way combat + staggered neutral capture
