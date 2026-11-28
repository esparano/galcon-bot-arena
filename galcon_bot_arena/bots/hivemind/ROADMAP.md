# HiveMind Design Notes, Idea Log & Discussion Queue

## Versioning (Semantic Versioning)
- **`v0.1.0`**: Initial scaffold (`hivemind_v0_scaffold` — baseline before real HiveMind logic).
- **`v0.2.0`**: First sequential Python port (tunnels, timelines, `FullAttackSimulation`, 5 sequential minds).
- **`v1.0.0`**: True **Propose + Grade** (`Action` / `Opinion` / `Mind`) multi-mind engine with grader-only and hybrid minds, ship-conserving `FullAttackSimulation`, and Joint Planet + Fleet defense (`#1` No-Redirect `+1250.0`, `#4` Redirects-ON `+1052.3`).
- **`v1.1.0`** *(current)*: Centralized `HiveMindParams` (`params.py`, modeled after optimized WaffleBot), position-conditioned `MindWeightPolicy` (`GameFeatures` + `LinearWeightPolicy`, NN drop-in ready), standalone `RedirectDefenseMind` (cluster-falloff reservations + grading), symmetric enemy tie-down in `PressureMind`, and soft decaying `RedirectStabilityMind` replacing hard redirect lockouts.

---

## Core Design Principles
1. **1 Priority Unit ≈ 1 Ship Value:** Analogous to pawns/centipawns in chess — every proposed action and every grading `Opinion` is expressed conceptually in expected net ships gained or lost (`+5` ≈ gaining 5 ships of value; `-10` ≈ losing 10 ships).
2. **Non-Prescriptive & Optimizer-Driven:** Avoid hard-coded behavioral bans (like rigid redirect cooldown lockouts). Give the bot clean, expressive tactical tools and expose every weight, decay, threshold, and falloff in `HiveMindParams` so self-play / evolutionary / RL optimization discovers what is optimal.
3. **Composable Propose + Grade + Weight Modulation:** Minds independently propose (`suggest_actions`), grade (`grade_action`), or both; a `MindWeightPolicy` scales each Mind's relative influence based on the current position (`GameFeatures`), allowing a linear schedule today and a neural network later without touching any Mind's logic.

---

## Idea Log (Experiments & Future Minds)
1. **PASS Action Modeling:**
   - Experiment comparing explicit `PassMind` (a candidate action at `0.0` + tunable bias that other minds could also grade) vs. implicit default `PASS` whenever all proposed moves have negative expected ship gain (`overall_priority <= 0`).
2. **Splitting `ExpandMind` into Specialized Minds:**
   - **`EarlyExpandMind`:** Focused on early-game expansion up to the optimal production lead while still surviving a full all-out rush.
   - **`FreePickupMind` / `ObviousCaptureMind`:** Immediately captures no-brainer pickups (e.g., giant 0-cost planet in the center or right next to our home cluster) with minimal computation.
   - **`MidRushMind`:** Detects strong twin/cluster neutral planets in the center of the map and makes it extremely high priority to commit everything to the middle as fast as possible (tunneling if helpful).
3. **Enemy Tie-Down & Harass-vs-Land Trade-off (`PressureMind` / `HarassMind`):**
   - Mirror `RedirectDefenseMind`'s spatial cluster-falloff algorithm from the **enemy's** perspective to quantify how many enemy ships a floating friendly fleet ties down.
   - Model the inherent positional value of a harassing fleet near enemy planets: keep redirecting/threatening unless landing yields net captured + denied production greater than the harassing fleet's positional value.
   - *(Initial symmetric tie-down & harass-vs-land grading wired in `v1.1.0`; expand with active harass-steering proposals in future versions.)*
4. **Shallow Minimax / 2-to-4-Ply MCTS Expansion Lookahead Mind:**
   - Evaluate capture ordering and opponent counter-expansions: e.g., *"if we spend 25 ships to take one big neutral, does that open up the enemy to take two cheaper neutrals with higher combined production?"*
   - Could live either inside an expansion proposer or as a dedicated **Expansion Minimax Grader Mind** that penalizes captures opening superior opponent counter-expansions.
5. **Parameter Optimization (after design review):**
   - Multi-core evolutionary search (CMA-ES / NES / Tournament GA + self-play) over `HiveMindParams`, with train/validation seed splits and separate vs. unified Redirects-ON / Redirects-OFF profiles.
   - Later: train a neural `MindWeightPolicy` (PyTorch / LightZero) predicting per-tick Mind weights directly from board features.

---

## Discussion Queue (Before Running Optimizer)
- [ ] Walk through **each individual Mind** in `minds.py`: code structure, proposal priority formulas (in ship units), decision logic, and grading opinions.
- [ ] Walk through **`StaticMapGeometry`** (`tunnels.py`): congestion-corrected distances, **map centrality**, and **production cluster density** algorithms in detail.
- [ ] Review **`HiveMindParams`**, **`GameFeatures`**, and **`LinearWeightPolicy`** bounds & parameter groups before running the first evolutionary optimizer pass.
