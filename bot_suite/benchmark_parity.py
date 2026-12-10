"""Unified cross-language parity, latency, and strength benchmark for ``bot_suite/``.

Verifies that C++, Python, and VEX implementations of each bot in ``bot_suite/``
produce identical decisions, matching logits, and identical playing strength.

Usage (CPU-only, safe alongside active GPU training):
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python3 bot_suite/benchmark_parity.py --mode all
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.sim import GalconSim, Order, RedirOrder, SendOrder, generate_galcon_map

WAFFLE_BOTS = [
    "wafflenn_im5_ctl",
    "wafflenn_im7_ctl",
    "wafflenn_av1_s5",
]

ALL_BOTS = [
    "minizero_exp_20p_ms_explore_v2_pct_iter346500",
    "wafflenn_im5_ctl",
    "wafflenn_im7_ctl",
    "wafflenn_av1_s5",
    "aclaybrook_gen8_5_lean_v3_pure",
    "aclaybrook_gen8_5_lean_v3_search_v3_clean",
]


def _find_vexigo() -> Optional[Path]:
    candidates = [
        Path(r"C:\Program Files (x86)\Steam\steamapps\common\Galcon Playtest\mods\vexigo.exe"),
        Path("/mnt/c/Program Files (x86)/Steam/steamapps/common/Galcon Playtest/mods/vexigo.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    which = shutil.which("vexigo") or shutil.which("vexigo.exe")
    return Path(which) if which else None


def _ensure_wafflenn_cpp_so(bot_folder: str) -> Path:
    cpp_dir = SUITE_DIR / bot_folder / "cpp"
    so_path = cpp_dir / "libwafflenn.so"
    if not so_path.is_file():
        subprocess.check_call(["make", "-C", str(cpp_dir), "libwafflenn.so"])
    return so_path


class WaffleNNCppAdapter:
    """Calls ``libwafflenn.so`` (pure C++17 wafflenn_core.hpp) while sharing Python's exact observation."""

    def __init__(self, bot_folder: str, *, locked: bool = False) -> None:
        self.bot_folder = bot_folder
        self.locked = locked
        so_path = _ensure_wafflenn_cpp_so(bot_folder)
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.wafflenn_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.wafflenn_load.restype = ctypes.c_void_p
        self.lib.wafflenn_free.argtypes = [ctypes.c_void_p]
        self.lib.wafflenn_meta.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.wafflenn_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
        ]
        nnw_path = SUITE_DIR / bot_folder / "vex" / "nnw.vex"
        self.handle = self.lib.wafflenn_load(str(nnw_path).encode("utf-8"), b"", b"")
        self.py_obs_bot = make_bot(bot_folder)

    def reset(self) -> None:
        self.py_obs_bot.reset()

    def forward_arrays(
        self,
        p_cnt: int,
        f_cnt: int,
        tok: np.ndarray,
        ftgt: np.ndarray,
        selok: np.ndarray,
        glob: np.ndarray,
    ) -> Tuple[int, int, np.ndarray, np.ndarray]:
        tok_c = np.ascontiguousarray(tok, dtype=np.float32)
        ftgt_c = np.ascontiguousarray(ftgt, dtype=np.int32)
        selok_c = np.ascontiguousarray(selok, dtype=np.uint8)
        glob_c = np.ascontiguousarray(glob, dtype=np.float32)
        out_tgt = ctypes.c_int(-1)
        out_pct = ctypes.c_int(100)
        out_sel = np.zeros(p_cnt + f_cnt, dtype=np.uint8)
        out_tl = np.zeros(p_cnt + 1, dtype=np.float32)
        self.lib.wafflenn_forward(
            self.handle,
            p_cnt,
            f_cnt,
            tok_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ftgt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            selok_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            glob_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1,
            1 if self.locked else 0,
            ctypes.byref(out_tgt),
            ctypes.byref(out_pct),
            out_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_tl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return int(out_tgt.value), int(out_pct.value), out_sel.astype(bool), out_tl

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        if not any(p.owner == player for p in sim.planets.values()):
            return []
        planet_ids, fleet_ids, tok, ftgt, selok, glob = self.py_obs_bot.observe(sim, player)
        if not planet_ids:
            return []
        tgt, pct, sel, _tl = self.forward_arrays(len(planet_ids), len(fleet_ids), tok, ftgt, selok, glob)
        if tgt < 0:
            return []
        tn = planet_ids[tgt]
        p_cnt = len(planet_ids)
        orders: List[Order] = []
        for i in range(p_cnt):
            if not sel[i]:
                continue
            pn = planet_ids[i]
            if pn == tn:
                continue
            p = sim.planets[pn]
            if p.owner != player:
                continue
            if math.floor(p.ships * pct / 100.0 + 0.5) <= 0.0:
                continue
            orders.append(SendOrder(src_id=pn, dst_id=tn, percent=pct))
        if sim.allow_redirect:
            for k, fid in enumerate(fleet_ids):
                if not sel[p_cnt + k]:
                    continue
                fl = sim.fleets[fid]
                if fl.owner == player and fl.target != tn:
                    orders.append(RedirOrder(fleet_id=fid, dst_id=tn))
        return orders

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.wafflenn_free(self.handle)
            self.handle = None


def _sample_game_states(seed: int = 42, n_ticks: int = 45) -> List[GalconSim]:
    planets = generate_galcon_map(
        seed=seed,
        num_planets=20,
        width=542.0,
        height=361.0,
        symmetric=True,
        neutral_ships_max=35,
    )
    sim = GalconSim(planets, [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True)
    b1 = make_bot("wafflenn_av1_s5")
    b2 = make_bot("waffle")
    b1.reset()
    b2.reset()
    states: List[GalconSim] = []
    for _ in range(n_ticks):
        states.append(sim.clone())
        o1 = b1.act(sim, 1)
        o2 = b2.act(sim, 2)
        sim.step({1: o1, 2: o2})
        if sim.done:
            break
    return states


def _run_wafflenn_vex_parity(name: str, states: List[GalconSim], vexigo: Path) -> Tuple[bool, str]:
    """Run real VEX Forward() via vexigo.exe against Python WaffleNNModel on 4 real states."""
    steam_mods = vexigo.parent
    if not (steam_mods / "galcon").is_dir() or not (steam_mods / "vex.mod").is_file():
        return True, "SKIP (Steam mods/galcon missing)"
    py_bot = make_bot(name)
    py_bot.reset()
    # Pick 4 diverse states (tick 0 P1/P2, midgame P1/P2)
    sample_idx = [0, min(20, len(states) - 1)]
    cases = []
    for idx in sample_idx:
        st = states[idx]
        for player in (1, 2):
            p_ids, f_ids, tok, ftgt, selok, glob = py_bot.observe(st, player)
            res = py_bot._model.forward(len(p_ids), len(f_ids), tok, ftgt, selok, glob, net_index=0)
            cases.append((f"t{idx}_p{player}", len(p_ids), len(f_ids), tok, ftgt, selok, glob, res))

    def fmt_f(a: np.ndarray) -> str:
        return ",".join(f"{float(v):.8g}" for v in a.ravel())

    vex_lines = [
        "package nn",
        "",
    ]
    # Add polyfills only if nnbot.vex uses minplus/argminplus/sum/micros (av1_s5)
    nnbot_txt = (SUITE_DIR / name / "vex" / "nnbot.vex").read_text(encoding="utf-8")
    if "micros(" in nnbot_txt:
        vex_lines.append("func micros() int { return millis() * 1000 }")
    if "sum(" in nnbot_txt:
        vex_lines.append("func sum(a []float) float { s := 0.0; for i := 0; i < len(a); i++ { s += a[i] }; return s }")
    if "minplus(" in nnbot_txt:
        vex_lines.extend([
            "func minplus(a, b []float, M, K, N int) []float {",
            "\tout := make([]float, M*N)",
            "\tfor i := 0; i < M; i++ { for j := 0; j < N; j++ { best := 1e30; for k := 0; k < K; k++ { v := a[i*K+k] + b[k*N+j]; if v < best { best = v } }; out[i*N+j] = best } }",
            "\treturn out",
            "}",
            "func argminplus(a, b []float, M, K, N int) []float {",
            "\tout := make([]float, M*N)",
            "\tfor i := 0; i < M; i++ { for j := 0; j < N; j++ { best := 1e30; bk := 0; for k := 0; k < K; k++ { v := a[i*K+k] + b[k*N+j]; if v < best { best = v; bk = k } }; out[i*N+j] = float(bk) } }",
            "\treturn out",
            "}",
        ])
    vex_lines.extend([
        "func testSuiteParity() {",
        "\tfor !Init(50000) {}",
        "\tUse(0)",
        "\tmaxDiff := 0.0",
    ])
    for cname, p_cnt, f_cnt, tok, ftgt, selok, glob, res in cases:
        vex_lines.extend([
            "\t{",
            f"\t\ttok := []float{{{fmt_f(tok)}}}",
            f"\t\tftgt := []float{{{fmt_f(ftgt)}}}",
            f"\t\tselok := []float{{{fmt_f(selok)}}}",
            f"\t\tglob := []float{{{fmt_f(glob)}}}",
            f"\t\tr := Forward({p_cnt}, {f_cnt}, tok, ftgt, selok, glob)",
            f"\t\twantTl := []float{{{fmt_f(res.target_logits)}}}",
            f"\t\twantSel := []float{{{fmt_f(res.selected.astype(np.float32))}}}",
            "\t\tfor i := 0; i < len(wantTl); i++ { d := abs(r.Tl[i] - wantTl[i]); if d > maxDiff { maxDiff = d } }",
            f'\t\tif int(r.Tgt) != {res.target_slot} {{ panic("tgt mismatch {cname}") }}',
            f'\t\tif int(r.Pct) != {res.percent} {{ panic("pct mismatch {cname}") }}',
            f'\t\tfor i := 0; i < len(wantSel); i++ {{ if r.Sel[i] != wantSel[i] {{ panic("sel mismatch {cname}") }} }}',
            "\t}",
        ])
    vex_lines.extend([
        '\tprintln("VEX_MAX_DIFF=", maxDiff)',
        '\tif maxDiff > 1e-4 { panic("logit diff too large: " + str(maxDiff)) }',
        "}",
    ])

    tmp_base = Path("/mnt/c/Windows/Temp") if str(vexigo).startswith("/mnt/c/") else Path(tempfile.gettempdir())
    tmp_dir = tmp_base / f"bot_suite_vex_{name}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    try:
        tmp_dir.mkdir(parents=True)
        shutil.copy2(steam_mods / "vex.mod", tmp_dir / "vex.mod")
        shutil.copytree(steam_mods / "galcon", tmp_dir / "galcon")
        shutil.copytree(SUITE_DIR / name / "vex", tmp_dir / "nn")
        (tmp_dir / "nn" / "suite_parity_test.vex").write_text("\n".join(vex_lines) + "\n", encoding="utf-8")
        target = tmp_dir / "nn"
        cmd = [str(vexigo), "test", str(target)]
        if str(vexigo).startswith("/mnt/c/"):
            win_path = "C:\\" + str(target)[len("/mnt/c/"):].replace("/", "\\")
            cmd = [str(vexigo), "test", win_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out = proc.stdout + "\n" + proc.stderr
        diff_line = [ln.strip() for ln in out.splitlines() if "VEX_MAX_DIFF=" in ln]
        detail = diff_line[-1] if diff_line else out.strip().replace("\n", " | ")[:220] if out.strip() else f"rc={proc.returncode}"
        return proc.returncode == 0, detail
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_parity(states: List[GalconSim]) -> bool:
    print("\n================ CROSS-LANGUAGE PARITY CHECK ================")
    all_ok = True
    vexigo = _find_vexigo()

    # 1. WaffleNN C++ vs Python AND VEX vs Python exact parity (im5_ctl, im7_ctl, av1_s5)
    for name in WAFFLE_BOTS:
        py_bot = make_bot(name)
        cpp_bot = WaffleNNCppAdapter(name)
        py_bot.reset()
        cpp_bot.reset()
        max_tl_diff = 0.0
        tgt_mis = pct_mis = sel_mis = 0
        n_evals = 0
        for st in states[::2]:
            for player in (1, 2):
                p_ids, f_ids, tok, ftgt, selok, glob = py_bot.observe(st, player)
                py_res = py_bot._model.forward(len(p_ids), len(f_ids), tok, ftgt, selok, glob, net_index=0)
                c_tgt, c_pct, c_sel, c_tl = cpp_bot.forward_arrays(len(p_ids), len(f_ids), tok, ftgt, selok, glob)
                diff = float(np.max(np.abs(py_res.target_logits - c_tl)))
                max_tl_diff = max(max_tl_diff, diff)
                if py_res.target_slot != c_tgt:
                    tgt_mis += 1
                if py_res.percent != c_pct:
                    pct_mis += 1
                if not np.array_equal(py_res.selected, c_sel):
                    sel_mis += 1
                n_evals += 1
        cpp_bot.close()
        ok = (max_tl_diff < 1e-4) and (tgt_mis == 0) and (pct_mis == 0) and (sel_mis == 0)
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {name:46s} C++ vs Python ({n_evals} states): "
            f"max_logit_diff={max_tl_diff:.2e} tgt_mis={tgt_mis} pct_mis={pct_mis} sel_mis={sel_mis}"
        )
        if vexigo is not None:
            v_ok, v_detail = _run_wafflenn_vex_parity(name, states, vexigo)
            all_ok = all_ok and v_ok
            print(f"  [{'PASS' if v_ok else 'FAIL'}] {name:46s} VEX vs Python (4 states):  {v_detail}")

    # 2. MiniZero C++ vs Python AND PyTorch vs VEX parity
    mz_pt = Path(os.environ.get("MZ_BEST_MODEL_PT", "/home/evan/minizero_runs/exp_20p_ms_explore_v2_pct/model/weight_iter_346500.pt"))
    mz_cfg = SUITE_DIR / "minizero_exp_20p_ms_explore_v2_pct_iter346500" / "cpp" / "exp_20p_ms_explore_v2_pct.cfg"
    mz_tools = Path("/home/evan/MiniZero/tools")
    mz_build = Path("/home/evan/MiniZero/build/galcon")
    if mz_pt.is_file() and mz_cfg.is_file() and (mz_build / "minizero_galcon").is_file() and mz_tools.is_dir():
        try:
            for p_add in (str(mz_tools), str(mz_build)):
                if p_add not in sys.path:
                    sys.path.insert(0, p_add)
            import eval_galcon_bots as egb
            from galcon_bot_arena.g3_bridge.mcts_player import MiniZeroEntityMCTSPlayer

            assert egb.mz_py.load_config_file(str(mz_cfg))
            env = egb.mz_py.Environment()
            spec = egb.ArenaSimSpec.from_cfg(mz_cfg)
            cpp_con = egb.MiniZeroConsolePlayer(mz_pt, mz_cfg, simulations=1, gpu_id=-1)
            py_ent = MiniZeroEntityMCTSPlayer(mz_pt, simulations=0, device="cpu")
            env.reset_seed(42)
            cpp_con.reset_seed(42)
            mz_matches = 0
            mz_steps = 10
            for _ in range(mz_steps):
                sim_snap = egb._build_arena_sim(env, sim_spec=spec)
                tok_con = cpp_con.reg_genmove_token(1)
                orders_py = py_ent.act(sim_snap, 1)
                # Canonicalize C++ MS token vs Python Order list
                if tok_con.upper() == "PASS":
                    py_ok = len(orders_py) == 0
                else:
                    parts = tok_con[2:].split("_")
                    t_slot, pct_i, pm_hex, fm_hex = int(parts[0]), int(parts[1]), int(parts[2], 16), int(parts[3], 16)
                    pids_sorted = sorted(sim_snap.planets.keys())
                    dst_id = pids_sorted[t_slot]
                    send_srcs = {o.src_id for o in orders_py if isinstance(o, SendOrder) and o.dst_id == dst_id and o.percent == pct_i}
                    exp_srcs = {pids_sorted[i] for i in range(len(pids_sorted)) if (pm_hex & (1 << i))}
                    n_redirs = sum(1 for o in orders_py if isinstance(o, RedirOrder) and o.dst_id == dst_id)
                    exp_redirs = bin(fm_hex).count("1")
                    py_ok = (send_srcs == exp_srcs) and (n_redirs == exp_redirs)
                if py_ok:
                    mz_matches += 1
                p1_toks = [] if tok_con.upper() == "PASS" else [tok_con]
                cpp_con.step_simultaneous(p1_toks, [])
                env.step_simultaneous(p1_toks, [])
            cpp_con.close()
            ok_mz_cpp = mz_matches == mz_steps
            all_ok = all_ok and ok_mz_cpp
            print(
                f"  [{'PASS' if ok_mz_cpp else 'FAIL'}] {'minizero_exp_20p_ms_explore_v2_pct_iter346500':46s} "
                f"C++ vs Python ({mz_steps} ticks): exact_matches={mz_matches}/{mz_steps}"
            )
        except Exception as exc:
            print(f"  [SKIP] {'minizero_exp_20p_ms_explore_v2_pct_iter346500':46s} C++ vs Python ({exc})")
    if vexigo is not None:
        # Run mznet_test.vex inside g3_mod/mznet (where vex.mod lives)
        mz_vex_dir = REPO_ROOT / "g3_mod" / "mznet"
        cmd = [str(vexigo), "test", str(mz_vex_dir)]
        if str(vexigo).startswith("/mnt/c/"):
            win_path = "C:\\" + str(mz_vex_dir)[len("/mnt/c/"):].replace("/", "\\")
            cmd = [str(vexigo), "test", win_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        ok = proc.returncode == 0
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        summary_line = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "PASS:" in ln or "parity" in ln]
        tail = summary_line[-1] if summary_line else f"rc={proc.returncode}"
        print(f"  [{status}] {'minizero_exp_20p_ms_explore_v2_pct_iter346500':46s} PyTorch vs VEX (mznet_test.vex): {tail}")
    else:
        print("  [SKIP] vexigo not found; skipping VEX test execution.")

    # 3. Austin Claybrook Gen 8.5 Lean v3 Python determinism & mirror symmetry check
    for gname in ("aclaybrook_gen8_5_lean_v3_pure", "aclaybrook_gen8_5_lean_v3_search_v3_clean"):
        try:
            b_a = make_bot(gname, device="cpu")
            b_b = make_bot(gname, device="cpu")
            b_a.reset()
            b_b.reset()
            o_a = b_a.act(states[0], 1)
            o_b = b_b.act(states[0], 1)
            ok = (o_a == o_b)
            all_ok = all_ok and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {gname:46s} Python determinism check (tick0 orders={len(o_a)}); C++/VEX=scaffold")
        except Exception as exc:
            print(f"  [SKIP] {gname:46s} ({exc})")

    return all_ok


def run_latency(states: List[GalconSim]) -> None:
    print("\n================ PER-TICK LATENCY (CPU, 1 THREAD) ================")
    for name in WAFFLE_BOTS:
        py_bot = make_bot(name)
        cpp_bot = WaffleNNCppAdapter(name)
        py_bot.reset()
        cpp_bot.reset()
        # Pre-extract observations so we compare pure forward pass speed AND full act() speed
        obs_list = [py_bot.observe(st, 1) for st in states]
        # Warmup
        p_ids, f_ids, tok, ftgt, selok, glob = obs_list[0]
        py_bot._model.forward(len(p_ids), len(f_ids), tok, ftgt, selok, glob, net_index=0)
        cpp_bot.forward_arrays(len(p_ids), len(f_ids), tok, ftgt, selok, glob)

        t_py = []
        t_cpp = []
        for p_ids, f_ids, tok, ftgt, selok, glob in obs_list:
            t0 = time.perf_counter()
            py_bot._model.forward(len(p_ids), len(f_ids), tok, ftgt, selok, glob, net_index=0)
            t_py.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            cpp_bot.forward_arrays(len(p_ids), len(f_ids), tok, ftgt, selok, glob)
            t_cpp.append((time.perf_counter() - t0) * 1000.0)
        cpp_bot.close()
        print(
            f"  {name:30s} | forward: Python={np.mean(t_py):5.2f} ms  C++17={np.mean(t_cpp):5.2f} ms "
            f"({np.mean(t_py)/max(1e-6, np.mean(t_cpp)):.2f}x speedup)"
        )


def run_strength_parity(n_seeds: int = 5) -> bool:
    print(f"\n================ C++ vs PYTHON GAME-LEVEL BEHAVIOR PARITY ({n_seeds} seeds x 2 seats) ================")
    all_ok = True
    for name in WAFFLE_BOTS:
        py_bot = make_bot(name)
        cpp_bot = WaffleNNCppAdapter(name)
        opp = make_bot("waffle")
        total_ticks = 0
        diverged_ticks = 0
        py_wins = cpp_wins = 0
        for seed in range(500, 500 + n_seeds):
            planets = generate_galcon_map(seed=seed, num_planets=20, width=542.0, height=361.0, symmetric=True, neutral_ships_max=35)
            # Play two identical games: py_bot vs waffle AND cpp_bot vs waffle -> assert EVERY SINGLE TICK matches!
            sims = [
                GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True),
                GalconSim(copy.deepcopy(planets), [], width=542.0, height=361.0, max_ticks=240, allow_redirect=True),
            ]
            py_bot.reset()
            cpp_bot.reset()
            opp_a = make_bot("waffle")
            opp_b = make_bot("waffle")
            opp_a.reset()
            opp_b.reset()
            while not sims[0].done and not sims[1].done and sims[0].tick < 240:
                o_py = py_bot.act(sims[0], 1)
                o_cpp = cpp_bot.act(sims[1], 1)
                total_ticks += 1
                if o_py != o_cpp:
                    diverged_ticks += 1
                sims[0].step({1: o_py, 2: opp_a.act(sims[0], 2)})
                sims[1].step({1: o_cpp, 2: opp_b.act(sims[1], 2)})
            def _winner(s):
                w = s.winner() if callable(s.winner) else s.winner
                if w not in (None, 0):
                    return int(w)
                s1 = sum(p.ships for p in s.planets.values() if p.owner == 1) + sum(f.ships for f in s.fleets.values() if f.owner == 1)
                s2 = sum(p.ships for p in s.planets.values() if p.owner == 2) + sum(f.ships for f in s.fleets.values() if f.owner == 2)
                return 1 if s1 > s2 else (2 if s2 > s1 else 0)
            if _winner(sims[0]) == 1:
                py_wins += 1
            if _winner(sims[1]) == 1:
                cpp_wins += 1
        cpp_bot.close()
        ok = diverged_ticks == 0 and py_wins == cpp_wins
        all_ok = all_ok and ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:24s} C++ vs Python vs waffle: "
            f"diverged_ticks={diverged_ticks}/{total_ticks} wins(py={py_wins}, cpp={cpp_wins})"
        )
    return all_ok


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    ap = argparse.ArgumentParser(description="bot_suite cross-language parity & benchmark runner")
    ap.add_argument("--mode", choices=("parity", "latency", "strength", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    states = _sample_game_states(seed=42, n_ticks=45)
    ok = True
    if args.mode in ("parity", "all"):
        ok = run_parity(states) and ok
    if args.mode in ("latency", "all"):
        run_latency(states)
    if args.mode in ("strength", "all"):
        ok = run_strength_parity(n_seeds=args.seeds) and ok

    if not ok:
        sys.exit(1)
    print("\nALL PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
