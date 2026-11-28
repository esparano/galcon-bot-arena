# galcon-bots

Collection of Galcon bots built on [`galcon-tools`](https://github.com/esparano/galcon-tools) (calibrated C++17 Galcon 2/3 physics simulator, Bradley-Terry Elo arena, and 20 Hz HTML5 replay viewer).

## Repo Structure

```text
galcon_bots/
  base.py       Common GalconBot protocol + PassBot / RandomSimBot baselines
  mcts.py       Pure C++ PUCT MCTS search engine & GalconSimMCTSBot (zero-NN)
  cpp/          Auto-compiled C++17 benchmark bots (Waffle, WaffleOpt, Sparky,
                SparkyN, Greedy, Expand, Pressure, Arcade, Counter) with both
                native GalconSim and LightZero GalconEnv adapters
  hivemind/     HiveMind bot (Python port & evolution targeting Galcon 3 / Vex)
  registry.py   Unified bot factory & SimArena BotSpec builder
tests/          Pytest suite covering MCTS, all 9 C++ bots, registry, and SimArena
```

## Quick Start (WSL + Windows C: Drive)

```bash
cd /mnt/c/Users/Evan/Documents/GitHub/galcon-bots
/home/evan/miniconda3/envs/lightzero/bin/pytest -v
```
