# `galconzero_0.8.0_waffle` (`GalconZero v0.8.0-waffle` — WaffleNN-Bootstrapped)

WaffleNN-bootstrapped `GalconZero` release (`#2` on `16p/20p/26p` and **#1 overall on extreme OOD board sizes `6p` [`1557.4`] and `48p` [`2908.5`]**), initialized with 6k-step offline BC from `wafflenn_av1_s5` followed by KataGo deep-PCR RL, staged LR cooldown (`3e-4 → 1e-4 → 3e-5` to `iter 257,300`), and noise-free `MCTS200` offline relabeling + distillation.

- **Full Version ID**: `galconzero_0.8.0_waffle` (`exp_20p_boot_wafflenn_katago_rr_expand_rb`, `iter 257,300` + `MCTS200` distillation)
- **Frozen Unified Checkpoint**: `galcon_bot_arena/bots/galconzero/weights/gz_0.8.0_waffle_iter257300_distill.pt` (`2.8 MB` TorchScript)
- **Architecture**: Same `4`-layer × `80d` Fast Bipartite Entity Transformer (`v6` 76-channel entity schema, target-first multi-select + 20-bucket pct + value head, `~294K` params).
- **Canonical Fixed-Anchor Elo (`ladders/*_redir.json`, zero anchor drift)**:
  - `gz_0.8.0_waffle_pure` (`0`-sim, `~2–4 ms`): `6p` `1284.3`, `16p` `1922.3`, `20p` **`2277.5 ± 24.8`**, `26p` `2486.1`, `48p` `2779.9`
  - `gz_0.8.0_waffle_50ms` (`S=14, K=4, m=4, c=0.5`, `<=50 ms` 1T CPU): `6p` `1410.4`, `16p` `2033.5`, `20p` **`2387.4 ± 24.8`**, `26p` `2519.8`, `48p` `2825.2`
  - `gz_0.8.0_waffle_mcts50` (`S=50, K=8, m=8, c=1.0`, `~140–220 ms`): `6p` **`1557.4 ± 29.6` (#1)**, `16p` `2090.7 ± 27.1` (#2), `20p` **`2488.0 ± 26.5` (#2)**, `26p` `2679.0 ± 31.6` (#2), `48p` **`2908.5 ± 36.6` (#1)**
  - `mcts200` (`S=200, K=16, m=32, c=1.0`, `~707 ms` 1T CPU C++): `20p` **`2585.4 ± 37.2`** (`2`-anchor BT: `39–1–20` vs `gz_0.8.0_waffle_mcts50`, `37–11` vs `gz_0.7.4_mcts50`)
- **Implementations (verified `10/10` C++ ↔ Python and `7/7 PASS` PyTorch ↔ VEX parity)**:
  - `cpp/`: Official MiniZero C++ LibTorch engine (`minizero_galcon -mode console`) + `galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg`.
  - `python/`: `GalconZeroBot(version="0.8.0-waffle", mode=...)` wrapping `MiniZeroEntityMCTSPlayer` (`mode` in `pure`, `50ms`, `mcts50`, `mcts200`).
  - `vex/`: Standalone pure-VEX `mznet` (`mznet.vex`, `mzbot.vex`, `mzw.vex`, `mzw_080w_stubs.vex`, `mznet_test.vex`, `mzbot_test.vex`; compact Base-85 int8 `1037 KiB`, max logit diff `5.43e-4`, `ModePure` `~2–4 ms`, `ModeMcts50ms` `~45–62 ms`, `ModeMcts50` `~180–220 ms`, live in `g3_mod/nnarcade`).
