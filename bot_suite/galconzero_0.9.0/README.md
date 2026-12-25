# `galconzero_0.9.0` (`GalconZero v0.9.0` — Pure Self-Play Champion)

Our `0.9.0` release and **#1 overall bot on `16p` (`2219.6`), `20p` (`2629.7`), and `26p` (`2758.8`)**, trained **100% from scratch via AlphaZero/KataGo self-play** (zero imitation/bootstrapping) followed by staged LR cooldown (`3e-4 → 1e-4 → 3e-5` to `iter 388,800`) and noise-free `MCTS200` offline relabeling + distillation.

- **Full Version ID**: `galconzero_0.9.0` (`exp_20p_katago_rr_expand_rb`, `iter 388,800` + `MCTS200` distillation)
- **Frozen Unified Checkpoint**: `galcon_bot_arena/bots/galconzero/weights/gz_0.9.0_iter388800_distill.pt` (`2.8 MB` TorchScript)
- **Architecture**: `4`-layer × `80d` Fast Bipartite Entity Transformer (`v6` 76-channel entity schema: `v2_core` + exact `PlanetTimeline` + safe surplus + `log1p K` obstacle edges), target-first multi-select (`P(d) · Subset(S|d) · P(q|S,d)`) with joint planet + fleet selection, 20-bucket (`5%..100%`) send-percentage head, and scalar value head (`~294K` params).
- **Canonical Fixed-Anchor Elo (`ladders/*_redir.json`, zero anchor drift)**:
  - `gz_0.9.0_pure` (`0`-sim, `~2–4 ms`): `6p` `1252.3`, `16p` `1979.3`, `20p` **`2247.5 ± 25.2`**, `26p` `2515.6`, `48p` `2717.4`
  - `gz_0.9.0_50ms` (`S=14, K=4, m=4, c=0.5`, `<=50 ms` 1T CPU): `6p` `1362.6`, `16p` `2092.5`, `20p` **`2411.0 ± 24.4`**, `26p` `2627.9`, `48p` `2674.9`
  - `gz_0.9.0_mcts50` (`S=50, K=8, m=8, c=1.0`, `~140–220 ms`): `6p` `1497.6`, `16p` **`2219.6 ± 27.6` (#1)**, `20p` **`2629.7 ± 27.9` (#1)**, `26p` **`2758.8 ± 33.4` (#1)**, `48p` `2798.0`
  - `mcts200` (`S=200, K=16, m=32, c=1.0`, `~645 ms` 1T CPU C++): `20p` **`2682.0 ± 35.1`** (`3`-anchor BT: `34–2–24` vs `gz_0.9.0_mcts50`, `47–1` vs `gz_0.7.4_mcts50`, `37–11` vs `gen8_7d_soup3_beam`)
- **Implementations (verified `10/10` C++ ↔ Python and `7/7 PASS` PyTorch ↔ VEX parity)**:
  - `cpp/`: Official MiniZero C++ LibTorch engine (`minizero_galcon -mode console`) + `galcon_20p_katago_rr_expand_rb.cfg`.
  - `python/`: `GalconZeroBot(version="0.9.0", mode=...)` wrapping `MiniZeroEntityMCTSPlayer` (`mode` in `pure`, `50ms`, `mcts50`, `mcts200`).
  - `vex/`: Standalone pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mzw_080w_stubs.vex`, `mznet_test.vex`, `mzbot_test.vex`; compact Base-85 int8 `1036 KiB`, max logit diff `9.85e-4`, `ModePure` `~2–4 ms`, `ModeMcts50ms` `~45–60 ms`, `ModeMcts50` `~180–220 ms`, live in `g3_mod/nnarcade`).
