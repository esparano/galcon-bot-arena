GalconZero v0.7.4 — Standalone Pure-VEX Bot for Galcon Playtest (g3)
====================================================================

Files in this package (`mznet/`):
  - mznet.vex       : Pure-VEX Entity Transformer forward pass (policy + value heads)
  - mzbot.vex       : Game glue, feature encoder (v1-v6 auto-selected), and 1-tick K=4 value reranker
  - mzw.vex         : Int8 group-quantized weights (`MODEL_LABEL = "GalconZero v0.7.4"`, `weight_iter_78400.pt`, v6 76ch)
  - mznet_test.vex  : Optional PyTorch->VEX numerical parity tests (`vexigo test mznet`)
  - mzbot_test.vex  : Optional end-to-end 20p staged/one-shot tests (`vexigo test mznet`)

Dependencies:
  - Only imports `"galcon"` (no external bridge, Python, or SQLite needed).
  - Server-side only (no entry needed in `content.txt`).

Drop-in integration (mirrors Waffle's `nn` package):
  1. Copy the `mznet/` folder into your mod root alongside `vex.mod` and `nn/`.
  2. Wire it into your room / arena:

     import "mznet"

     // Startup: unpack quantized weights (chunked per frame, or all at once in headless arena)
     ready := mznet.Init(400) // or: for !mznet.Init(50000) {}

     // Match start (3rd arg = match time limit in seconds; 0 defaults to 180s)
     mznet.SetMap(w, h, limitSecs)

     // Headless / batch arena (one-shot, ~31 ms/move on 20p):
     applied := mznet.Act(int(botID), elapsedSecs)

     // Interactive frame-budgeted loop (~7 frames at MoveBudget=150, ~4.5 ms/frame):
     mznet.Start(int(botID), elapsedSecs)
     if mznet.Advance(MoveBudget) && mznet.Applied > 0 { /* apply APM cooldown */ }

     // Match end / reset:
     mznet.Cancel()

Optional runtime tuning knobs:
  - mznet.RerankK = 4         // 4 = 1-tick K=4 value reranker (~31 ms, ~1810 Elo); 1 = raw 0-sim policy (~5 ms, ~1700 Elo)
  - mznet.RerankOpp = true    // true = include opponent 0-sim greedy reply in 1-tick preview
  - mznet.RerankPriorW = 0.05 // Gumbel-style score = V + RerankPriorW * prior_logit

Rules & cadence:
  - Trained for 4 Hz (0.25s) simultaneous decisions with fleet redirection enabled,
    multi-planet + joint planet/fleet selection, and 5%..100% sends in 5% steps
    (standard Galcon 2 SPEED = 40.0, SHIP_RADIUS = 6.0).

Verify locally:
  vexigo test mznet
