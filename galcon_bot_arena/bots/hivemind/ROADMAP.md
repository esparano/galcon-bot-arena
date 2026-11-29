# HiveMind Design Notes, Idea Log & Discussion Queue

## Versioning (Semantic Versioning)
- **`v0.1.0`**: Initial scaffold (`hivemind_v0_scaffold` — baseline before real HiveMind logic).
- **`v0.2.0`**: First sequential Python port (tunnels, timelines, `FullAttackSimulation`, 5 sequential minds).
- **`v0.3.0`**: True **Propose + Grade** (`Action` / `Opinion` / `Mind`) multi-mind engine with grader-only and hybrid minds, ship-conserving `FullAttackSimulation`, and Joint Planet + Fleet defense (`#1` No-Redirect `+1250.0`, `#4` Redirects-ON `+1052.3`).
- **`v0.3.1`**: Centralized `HiveMindParams` (`params.py`, modeled after optimized WaffleBot), position-conditioned `MindWeightPolicy` (`GameFeatures` + `LinearWeightPolicy`, NN drop-in ready), standalone `RedirectDefenseMind` (cluster-falloff reservations + grading), symmetric enemy tie-down in `PressureMind`, and soft decaying `RedirectStabilityMind` replacing hard redirect lockouts.
- **`v0.3.2`**: Simulator-calibrated analytic obstruction flight-distance model in `StaticMapGeometry` (unseen Val RMSE `5.88u / 0.15s` vs. legacy `17.03u / 0.43s`, 2.3x faster), outlier-proof median-centered dual centrality (static all-planet + dynamic in-play) in `CenterControlMind`, and dual horizon-$T$ payback + smooth congestion-corrected falloff in `ClusterControlMind`.
- **`v0.3.3`**: Added `EvacuateMind` — fires a 100% fleet out of imminently doomed planets with no possibility of backup saving them, converting doomed garrisons into high-value Redirects-ON harassers / counter-captures / replacement neutrals / friendly rallies right before impact, with full `HiveMindParams` parameterization (`evacuate` group) and `ctx.jit_defended_ids` / `ctx.defend_queued_ids` guards.
- **`v0.3.4`**: Added hybrid `SnipeMind` (split-second planet & fleet-redirect neutral sniping, JIT ambush reservations, anti-self-snipe grading, and last-second leading-edge `fleet_front_distance` anti-snipe redirects that hold bait while far and counter-punch exposed snipe sources), deduplicating snipe/redirect-trick logic out of `ExpandMind` and `RedirectMind` (`#4` Redirects-ON `+1081.8`, `42.5%` vs `bot:waffleopt`).
- **`v0.3.5`**: Added `SurrenderMind` (passes all planets, disables `EvacuateMind`/`FloatMind`, crashes remaining fleets into nearest absorbing high-value neutral without capturing it) and refined `EvacuateMind` (never evacuates last planet alive, prefers enemy-cluster outposts over own-cluster/central mid-planets — `#4` Redirects-ON `+1091.3`, Redirects-OFF `+1236.3`).
- **`v0.3.6`**: Upgraded `tunnels.py` to the directed (asymmetric $t$-weighted) + fleet-size-aware (`1..100` ship) flight-distance model with directed Floyd-Warshall relaxation and `dist_for_ships` / `direct_dist_for_ships` wired into `simulate_full_attack`, `DefendMind`, `SnipeMind`, and `EvacuateMind` (later refit against G2 `sys_loop`-aligned `GalconSim` physics).
- **`v1.0.0`** *(current)*: Completed full 17-Mind redesign across every Mind in pure discounted ship-PV units, 100% soft reserves, seconds-only time constants, zero hard thresholds/caps, contracting time-circle expansion (`ExpandMind`), recapture hold-time `ExploitEmptyMind`, unified `FloatMind` + `FloatDefenseMind`, tunnel-aware `OvercaptureMind`, commitment-scaled `CenterControl`/`ClusterControl`/`Pressure`, and separate saved Redirects-ON / Redirects-OFF profiles (`profiles/v1.0.0_redir_{on,off}.json`). Patch bumps (`v1.0.1`, `v1.0.2`, ...) are promoted only when held-out paired evaluation clears `>= +15 Elo` with `95% CI < 15`.

---

## Core Design Principles
1. **1 Priority Unit ≈ 1 Ship Value:** Analogous to pawns/centipawns in chess — every proposed action and every grading `Opinion` is expressed conceptually in expected net ships gained or lost (`+5` ≈ gaining 5 ships of value; `-10` ≈ losing 10 ships).
2. **Non-Prescriptive & Optimizer-Driven:** Avoid hard-coded behavioral bans (like rigid redirect cooldown lockouts). Give the bot clean, expressive tactical tools and expose every weight, decay, threshold, and falloff in `HiveMindParams` so self-play / evolutionary / RL optimization discovers what is optimal.
3. **Composable Propose + Grade + Weight Modulation:** Minds independently propose (`suggest_actions`), grade (`grade_action`), or both; a `MindWeightPolicy` scales each Mind's relative influence based on the current position (`GameFeatures`), allowing a linear schedule today and a neural network later without touching any Mind's logic.

---

## Idea Log (Experiments & Future Minds)
1. **PASS Action Modeling:**
   - Keep `Pass` as an explicit action, with a tunable `w_pass_grade` scale controlling how strongly opinions affect `Pass` (so if global `Pass` grading hurts local far-side opportunities, the optimizer can dial it cleanly to `0.0`).
2. **Action Deduplication Before Grading:**
   - Deduplicate identical/near-identical proposals across overlapping minds (keyed by `(action_type, target_id, source_ids, quantized_ships)` for sends, `(action_type, target_id, fleet_ids)` for redirects).
   - Merge by taking **max** (or tunable max/avg blend) priority — never raw sum — unioning tags/plans and recording `proposer_minds` so merged proposers don't re-grade their own move.
   - Cache expensive grader evaluations (e.g. `ExpansionLookaheadMind`) per tick by `(target_id, ships)`.
3. **Splitting `ExpandMind` into Specialized Minds:**
   - **`EarlyExpandMind`:** Focused on early-game expansion up to the optimal production lead while still surviving a full all-out rush.
   - **`FreePickupMind` / `ObviousCaptureMind`:** Immediately captures no-brainer pickups (e.g., giant 0-cost planet in the center or right next to our home cluster) with minimal computation.
   - **`MidRushMind`:** Detects strong twin/cluster neutral planets in the center of the map and makes it extremely high priority to commit everything to the middle as fast as possible (tunneling if helpful).
4. **Enemy Tie-Down & Harass-vs-Land Trade-off (`PressureMind` / `HarassMind`):**
   - Mirror `RedirectDefenseMind`'s spatial cluster-falloff algorithm from the **enemy's** perspective to quantify how many enemy ships a floating friendly fleet ties down.
   - Model the inherent positional value of a harassing fleet near enemy planets: keep redirecting/threatening unless landing yields net captured + denied production greater than the harassing fleet's positional value.
   - *(Initial symmetric tie-down & harass-vs-land grading wired in `v0.3.1`; expand with active harass-steering proposals in future versions.)*
5. **Shallow Minimax / 2-to-4-Ply Expansion Lookahead Grader (`ExpansionLookaheadMind`):**
   - Select rush-safe capturable neutrals for the side to move, rank by heuristic, keep top-$N$ (plus `Pass`).
   - Simulate capture (updating ships/prod/ownership, which shifts the 100% rush viability for the opponent's response), recurse 2–4 plies with alpha-beta, and grade **any** expansion mind's proposal in ship units.
6. **Exact / Simulator-Calibrated Obstruction Flight Distances (`StaticMapGeometry`):** *(Implemented in `v0.3.2`; upgraded to directed fleet-size-aware model in `v0.3.6`)*
   - Benchmarked against 20 Hz `GalconSim` (40 train + 20 unseen validation maps, 10-ship & 25-ship fleets): fitted analytic corridor detour (`CORRIDOR_SPREAD_PAD = 12.0`, `OBSTACLE_DETOUR_COEF = 1.194`, `LAUNCH_SPREAD_LAG = 3.8`) cut unseen RMSE from `17.03u` (legacy `diff^2/120`) down to **`5.88u (0.15s)`** at **`0.415 ms/map`**.
7. **Upgraded Map Centrality & Horizon-$T$ Cluster Control (`tunnels.py` / `minds.py`):** *(Implemented in `v0.3.2`)*
   - **Dual Centrality (optimizable blend):** Both static all-planet and dynamic in-play closeness centrality using congestion-corrected/tunnel distances, centered around the **median** (in flight-time seconds) rather than dividing by outlier-sensitive `max_r`.
   - **Horizon-$T$ Cluster Control:** Replaced fixed `120u` friendly synergy with smooth congestion-corrected distance falloff $(1 + d / \text{scale})^{-\text{exp}}$ (tunable scale & exponent in physical units) and weighted neighbor neutrals by net ship payback over tunable horizons $T_{\text{short}}$ & $T_{\text{long}}$: $\max(0,\; (\text{prod}_j / 50)\cdot\max(0, T - d/\text{speed}) - \text{ships}_j)$.
8. **Parameter Optimization (after design review):**
   - Multi-core evolutionary search (CMA-ES / NES / Tournament GA + self-play) over `HiveMindParams`, with train/validation seed splits and separate vs. unified Redirects-ON / Redirects-OFF profiles.
   - Later: train a neural `MindWeightPolicy` (PyTorch / LightZero) predicting per-tick Mind weights directly from board features.

---

## Discussion Queue (Before Running Optimizer)
- [x] Walk through **`StaticMapGeometry`** (`tunnels.py`): congestion distances, map centrality, and production cluster density (upgrade plan agreed above!).
- [ ] Walk through **each individual Mind** in `minds.py`: code structure, proposal priority formulas (in ship units), decision logic, and grading opinions (including letting `DefendMind` tap soft `RedirectDefense` cluster reserves when saving explicit threats, and upgrading `StaticMapGeometry` to the directed fleet-size-aware flight-distance model).
- [ ] Review **`HiveMindParams`**, **`GameFeatures`**, and **`LinearWeightPolicy`** bounds & parameter groups before running the first evolutionary optimizer pass.
