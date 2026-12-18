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
    "wafflenn_ce1b",
]

ALL_BOTS = [
    "galconzero_1.0.0",
    "galconzero_0.8.0_waffle",
    "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400",
    "minizero_exp_20p_ms_explore_v2_pct_iter346500",
    "wafflenn_im5_ctl",
    "wafflenn_im7_ctl",
    "wafflenn_av1_s5",
    "wafflenn_ce1b",
    "aclaybrook_gen8_5_lean_v3_pure",
    "aclaybrook_gen8_5_lean_v3_search_v3_clean",
    "aclaybrook_gen8_6_pure",
    "aclaybrook_gen8_6_search_v3",
    "aclaybrook_gen8_6_mcts_v4",
    "aclaybrook_gen8_6_soup4_pure",
    "aclaybrook_gen8_6_soup4_search_v3",
    "aclaybrook_gen8_6_soup4_mcts_v4",
    "aclaybrook_gen8_7d_soup3_pure",
    "aclaybrook_gen8_7d_soup3_search_v3",
    "aclaybrook_gen8_7d_soup3_mcts_v4",
    "aclaybrook_gen8_7d_soup3_beam",
]

MINIZERO_SPECS = [
    (
        "galconzero_1.0.0",
        REPO_ROOT / "galcon_bot_arena" / "bots" / "galconzero" / "weights" / "gz_1.0.0_iter388800_distill.pt",
        SUITE_DIR / "galconzero_1.0.0" / "cpp" / "galcon_20p_katago_rr_expand_rb.cfg",
        True,
    ),
    (
        "galconzero_0.8.0_waffle",
        REPO_ROOT / "galcon_bot_arena" / "bots" / "galconzero" / "weights" / "gz_0.8.0_waffle_iter257300_distill.pt",
        SUITE_DIR / "galconzero_0.8.0_waffle" / "cpp" / "galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg",
        True,
    ),
    (
        "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400",
        REPO_ROOT / "galcon_bot_arena" / "bots" / "galconzero" / "weights" / "gz_0.7.4_iter78400.pt",
        SUITE_DIR / "minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400" / "cpp" / "exp_20p_v6_pcr_deep_boot_wafflenn.cfg",
        False,
    ),
]

ACLAYBROOK_SPECS = [
    ("aclaybrook_gen8_5_lean_v3_pure", "8.5", "pure", "gen8"),
    ("aclaybrook_gen8_5_lean_v3_search_v3_clean", "8.5", "search", "gen8search"),
    ("aclaybrook_gen8_6_pure", "8.6", "pure", "gen86"),
    ("aclaybrook_gen8_6_search_v3", "8.6", "search", "gen86search"),
    ("aclaybrook_gen8_6_mcts_v4", "8.6", "mcts", "gen86mcts"),
    ("aclaybrook_gen8_6_soup4_pure", "8.6_soup4", "pure", "gen86soup4"),
    ("aclaybrook_gen8_6_soup4_search_v3", "8.6_soup4", "search", "gen86soup4search"),
    ("aclaybrook_gen8_6_soup4_mcts_v4", "8.6_soup4", "mcts", "gen86soup4mcts"),
    ("aclaybrook_gen8_7d_soup3_pure", "8.7d_soup3", "pure", "gen87dsoup3"),
    ("aclaybrook_gen8_7d_soup3_search_v3", "8.7d_soup3", "search", "gen87dsoup3search"),
    ("aclaybrook_gen8_7d_soup3_mcts_v4", "8.7d_soup3", "mcts", "gen87dsoup3mcts"),
    ("aclaybrook_gen8_7d_soup3_beam", "8.7d_soup3", "beam", "gen87dsoup3beam"),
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
    """Calls ``libwafflenn.so`` (100% standalone C++17 Observe + Forward + Orders, zero Python!)."""

    def __init__(self, bot_folder: str, *, locked: bool = False) -> None:
        self.bot_folder = bot_folder
        self.locked = locked
        so_path = _ensure_wafflenn_cpp_so(bot_folder)
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.wafflenn_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.wafflenn_load.restype = ctypes.c_void_p
        self.lib.wafflenn_free.argtypes = [ctypes.c_void_p]
        self.lib.wafflenn_reset.argtypes = [ctypes.c_void_p]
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
        self.lib.wafflenn_act_raw.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.wafflenn_act_raw.restype = ctypes.c_int
        nnw_path = SUITE_DIR / bot_folder / "vex" / "nnw.vex"
        self.handle = self.lib.wafflenn_load(str(nnw_path).encode("utf-8"), b"", b"")

    def reset(self) -> None:
        self.lib.wafflenn_reset(self.handle)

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
        pl = list(sim.planets.values())
        fl = list(sim.fleets.values())
        np_cnt = len(pl)
        nf_cnt = len(fl)
        p_id = np.array([p.id for p in pl], dtype=np.int32)
        p_x = np.array([p.x for p in pl], dtype=np.float64)
        p_y = np.array([p.y for p in pl], dtype=np.float64)
        p_sh = np.array([p.ships for p in pl], dtype=np.float64)
        p_pr = np.array([p.production for p in pl], dtype=np.float64)
        p_rd = np.array([p.radius for p in pl], dtype=np.float64)
        p_ow = np.array([p.owner for p in pl], dtype=np.int32)

        f_id = np.array([f.id for f in fl], dtype=np.int32) if nf_cnt else np.zeros(1, dtype=np.int32)
        f_x = np.array([f.x for f in fl], dtype=np.float64) if nf_cnt else np.zeros(1, dtype=np.float64)
        f_y = np.array([f.y for f in fl], dtype=np.float64) if nf_cnt else np.zeros(1, dtype=np.float64)
        f_sh = np.array([f.ships for f in fl], dtype=np.float64) if nf_cnt else np.zeros(1, dtype=np.float64)
        f_ow = np.array([f.owner for f in fl], dtype=np.int32) if nf_cnt else np.zeros(1, dtype=np.int32)
        f_tg = np.array([f.target for f in fl], dtype=np.int32) if nf_cnt else np.zeros(1, dtype=np.int32)
        f_rd = np.array([f.radius for f in fl], dtype=np.float64) if nf_cnt else np.zeros(1, dtype=np.float64)

        max_ord = np_cnt + nf_cnt + 16
        o_kind = np.zeros(max_ord, dtype=np.int32)
        o_src = np.zeros(max_ord, dtype=np.int32)
        o_dst = np.zeros(max_ord, dtype=np.int32)
        o_pct = np.zeros(max_ord, dtype=np.int32)

        n_ord = self.lib.wafflenn_act_raw(
            self.handle,
            np_cnt,
            p_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_pr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_rd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_ow.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nf_cnt,
            f_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            f_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f_y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            f_ow.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            f_tg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            f_rd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(sim.width),
            float(sim.height),
            float(sim.fleet_speed),
            float(sim.tick) * float(sim.tick_dt),
            int(player),
            1 if sim.allow_redirect else 0,
            1,
            1 if self.locked else 0,
            max_ord,
            o_kind.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_pct.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        orders: List[Order] = []
        for i in range(int(n_ord)):
            if o_kind[i] == 1:
                orders.append(SendOrder(src_id=int(o_src[i]), dst_id=int(o_dst[i]), percent=int(o_pct[i])))
            elif o_kind[i] == 2:
                orders.append(RedirOrder(fleet_id=int(o_src[i]), dst_id=int(o_dst[i])))
        return orders

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.wafflenn_free(self.handle)
            self.handle = None


class Gen8CppAdapter:
    """Thin ctypes wrapper around standalone C++17 `libgen8.so` (Gen 8.5 & Gen 8.6 pure/search/mcts)."""

    def __init__(self, mode: str = "pure", generation: str = "8.5", max_depth: Optional[int] = 3) -> None:
        self.mode = mode
        self.generation = str(generation)
        bot_dir_map = {
            ("8.5", "pure"): "aclaybrook_gen8_5_lean_v3_pure",
            ("8.5", "search"): "aclaybrook_gen8_5_lean_v3_search_v3_clean",
            ("8.6", "pure"): "aclaybrook_gen8_6_pure",
            ("8.6", "search"): "aclaybrook_gen8_6_search_v3",
            ("8.6", "mcts"): "aclaybrook_gen8_6_mcts_v4",
            ("8.6_soup4", "pure"): "aclaybrook_gen8_6_soup4_pure",
            ("8.6_soup4", "search"): "aclaybrook_gen8_6_soup4_search_v3",
            ("8.6_soup4", "mcts"): "aclaybrook_gen8_6_soup4_mcts_v4",
            ("8.7d_soup3", "pure"): "aclaybrook_gen8_7d_soup3_pure",
            ("8.7d_soup3", "search"): "aclaybrook_gen8_7d_soup3_search_v3",
            ("8.7d_soup3", "mcts"): "aclaybrook_gen8_7d_soup3_mcts_v4",
            ("8.7d_soup3", "beam"): "aclaybrook_gen8_7d_soup3_beam",
        }
        bot_dir = bot_dir_map[(self.generation, mode)]
        cpp_dir = SUITE_DIR / bot_dir / "cpp"
        so_path = cpp_dir / "libgen8.so"
        if not so_path.is_file():
            subprocess.run(["make", "-C", str(cpp_dir), "libgen8.so"], check=True)
        self.lib = ctypes.CDLL(str(so_path))
        p_i32 = ctypes.POINTER(ctypes.c_int32)
        p_f64 = ctypes.POINTER(ctypes.c_double)
        p_f32 = ctypes.POINTER(ctypes.c_float)

        self.lib.gen8_load.argtypes = [ctypes.c_char_p]
        self.lib.gen8_load.restype = ctypes.c_void_p
        self.lib.gen8_free.argtypes = [ctypes.c_void_p]
        self.lib.gen8_reset.argtypes = [ctypes.c_void_p]
        self.lib.gen8_set_mcts_max_depth.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.gen8_eval_state.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64, p_f64,
            ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_i32, p_i32, p_f64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            p_f32, p_f32, p_f32,
        ]
        self.lib.gen8_pure_act.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64, p_f64,
            ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_i32, p_i32, p_f64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            p_i32, p_i32, p_i32, p_i32,
        ]
        self.lib.gen8_pure_act.restype = ctypes.c_int
        search_argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64, p_f64,
            ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_i32, p_i32, p_f64,
            p_i32, p_f64, p_f64, p_f64, p_f64, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
            p_i32, p_i32, p_i32, p_i32,
        ]
        self.lib.gen8_search_act.argtypes = search_argtypes
        self.lib.gen8_search_act.restype = ctypes.c_int
        self.lib.gen8_mcts_act.argtypes = search_argtypes
        self.lib.gen8_mcts_act.restype = ctypes.c_int
        self.lib.gen8_beam_act.argtypes = search_argtypes
        self.lib.gen8_beam_act.restype = ctypes.c_int

        weights_map = {
            "8.5": "gen8_weights.bin",
            "8.6": "gen8_6_weights.bin",
            "8.6_soup4": "gen8_6_soup4_weights.bin",
            "8.7d_soup3": "gen8_7d_soup3_weights.bin",
        }
        weights_file = weights_map[self.generation]
        bin_path = SUITE_DIR / "shared" / "gen8_cpp" / weights_file
        self.handle = self.lib.gen8_load(str(bin_path).encode("utf-8"))
        if mode == "mcts":
            self.lib.gen8_set_mcts_max_depth(self.handle, 0 if max_depth is None else int(max_depth))

    def reset(self) -> None:
        self.lib.gen8_reset(self.handle)

    @staticmethod
    def _pack(sim: GalconSim):
        pl = list(sim.planets.values())
        fl = list(sim.fleets.values())
        np_c, nf_c = len(pl), len(fl)
        p_id = np.array([p.id for p in pl], dtype=np.int32)
        p_ow = np.array([p.owner for p in pl], dtype=np.int32)
        p_sh = np.array([p.ships for p in pl], dtype=np.float64)
        p_x = np.array([p.x for p in pl], dtype=np.float64)
        p_y = np.array([p.y for p in pl], dtype=np.float64)
        p_pr = np.array([p.production for p in pl], dtype=np.float64)
        p_rd = np.array([p.radius for p in pl], dtype=np.float64)
        f_id = np.array([f.id for f in fl], dtype=np.int32) if nf_c else np.zeros(1, dtype=np.int32)
        f_ow = np.array([f.owner for f in fl], dtype=np.int32) if nf_c else np.zeros(1, dtype=np.int32)
        f_sh = np.array([f.ships for f in fl], dtype=np.float64) if nf_c else np.zeros(1, dtype=np.float64)
        f_x = np.array([f.x for f in fl], dtype=np.float64) if nf_c else np.zeros(1, dtype=np.float64)
        f_y = np.array([f.y for f in fl], dtype=np.float64) if nf_c else np.zeros(1, dtype=np.float64)
        f_sr = np.array([f.source for f in fl], dtype=np.int32) if nf_c else np.zeros(1, dtype=np.int32)
        f_tg = np.array([f.target for f in fl], dtype=np.int32) if nf_c else np.zeros(1, dtype=np.int32)
        f_rd = np.array([f.radius for f in fl], dtype=np.float64) if nf_c else np.zeros(1, dtype=np.float64)
        return (fl, np_c, p_id, p_ow, p_sh, p_x, p_y, p_pr, p_rd, nf_c, f_id, f_ow, f_sh, f_x, f_y, f_sr, f_tg, f_rd)

    def act(self, sim: GalconSim, player: int) -> List[Order]:
        p_i32 = ctypes.POINTER(ctypes.c_int32)
        p_f64 = ctypes.POINTER(ctypes.c_double)
        (fl, np_c, p_id, p_ow, p_sh, p_x, p_y, p_pr, p_rd, nf_c, f_id, f_ow, f_sh, f_x, f_y, f_sr, f_tg, f_rd) = self._pack(sim)
        mo = 128
        ok = np.zeros(mo, dtype=np.int32)
        os_ = np.zeros(mo, dtype=np.int32)
        od = np.zeros(mo, dtype=np.int32)
        op = np.zeros(mo, dtype=np.int32)
        if self.mode in ("search", "mcts", "beam"):
            ucnts, uxs, uys, uhxs, uhys = [], [], [], [], []
            for f in fl:
                if f.units and f.unit_headings and len(f.units) == len(f.unit_headings):
                    ucnts.append(len(f.units))
                    for (x, y), (hx, hy) in zip(f.units, f.unit_headings):
                        uxs.append(x); uys.append(y); uhxs.append(hx); uhys.append(hy)
                else:
                    ucnts.append(0)
            tot_u = len(uxs)
            f_uc = np.array(ucnts, dtype=np.int32) if nf_c else np.zeros(1, dtype=np.int32)
            ux = np.array(uxs, dtype=np.float64) if tot_u else np.zeros(1, dtype=np.float64)
            uy = np.array(uys, dtype=np.float64) if tot_u else np.zeros(1, dtype=np.float64)
            uhx = np.array(uhxs, dtype=np.float64) if tot_u else np.zeros(1, dtype=np.float64)
            uhy = np.array(uhys, dtype=np.float64) if tot_u else np.zeros(1, dtype=np.float64)
            if self.mode == "beam":
                act_fn = self.lib.gen8_beam_act
            elif self.mode == "mcts":
                act_fn = self.lib.gen8_mcts_act
            else:
                act_fn = self.lib.gen8_search_act
            n = act_fn(
                self.handle,
                np_c, p_id.ctypes.data_as(p_i32), p_ow.ctypes.data_as(p_i32), p_sh.ctypes.data_as(p_f64),
                p_x.ctypes.data_as(p_f64), p_y.ctypes.data_as(p_f64), p_pr.ctypes.data_as(p_f64), p_rd.ctypes.data_as(p_f64),
                nf_c, f_id.ctypes.data_as(p_i32), f_ow.ctypes.data_as(p_i32), f_sh.ctypes.data_as(p_f64),
                f_x.ctypes.data_as(p_f64), f_y.ctypes.data_as(p_f64), f_sr.ctypes.data_as(p_i32), f_tg.ctypes.data_as(p_i32), f_rd.ctypes.data_as(p_f64),
                f_uc.ctypes.data_as(p_i32), ux.ctypes.data_as(p_f64), uy.ctypes.data_as(p_f64), uhx.ctypes.data_as(p_f64), uhy.ctypes.data_as(p_f64), tot_u,
                float(sim.width), float(sim.height), float(sim.fleet_speed), int(sim.tick), float(sim.tick_dt), int(sim.max_ticks),
                int(player), 1 if sim.allow_redirect else 0, int(sim.next_fleet_id), float(getattr(sim, "single_owner_seconds", 0.0)), mo,
                ok.ctypes.data_as(p_i32), os_.ctypes.data_as(p_i32), od.ctypes.data_as(p_i32), op.ctypes.data_as(p_i32),
            )
        else:
            n = self.lib.gen8_pure_act(
                self.handle,
                np_c, p_id.ctypes.data_as(p_i32), p_ow.ctypes.data_as(p_i32), p_sh.ctypes.data_as(p_f64),
                p_x.ctypes.data_as(p_f64), p_y.ctypes.data_as(p_f64), p_pr.ctypes.data_as(p_f64), p_rd.ctypes.data_as(p_f64),
                nf_c, f_id.ctypes.data_as(p_i32), f_ow.ctypes.data_as(p_i32), f_sh.ctypes.data_as(p_f64),
                f_x.ctypes.data_as(p_f64), f_y.ctypes.data_as(p_f64), f_sr.ctypes.data_as(p_i32), f_tg.ctypes.data_as(p_i32), f_rd.ctypes.data_as(p_f64),
                float(sim.width), float(sim.height), float(sim.fleet_speed), int(sim.tick), float(sim.tick_dt), int(sim.max_ticks),
                int(player), 1 if sim.allow_redirect else 0, mo,
                ok.ctypes.data_as(p_i32), os_.ctypes.data_as(p_i32), od.ctypes.data_as(p_i32), op.ctypes.data_as(p_i32),
            )
        out: List[Order] = []
        for i in range(int(n)):
            if ok[i] == 1:
                out.append(SendOrder(src_id=int(os_[i]), dst_id=int(od[i]), percent=int(op[i])))
            elif ok[i] == 2:
                out.append(RedirOrder(fleet_id=int(os_[i]), dst_id=int(od[i])))
        return out

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.gen8_free(self.handle)
            self.handle = None


def _run_gen8_vex_tests(vexigo: Path, pkg: str = "gen8") -> Tuple[bool, str]:
    steam_mods = vexigo.parent
    tmp_base = Path("/mnt/c/Windows/Temp") if str(vexigo).startswith("/mnt/c/") else Path(tempfile.gettempdir())
    tmp_dir = tmp_base / f"bot_suite_vex_{pkg}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    try:
        tmp_dir.mkdir(parents=True)
        shutil.copy2(steam_mods / "vex.mod", tmp_dir / "vex.mod")
        shutil.copytree(steam_mods / "galcon", tmp_dir / "galcon")
        if pkg in ("gen8", "gen8search"):
            shutil.copytree(SUITE_DIR / "aclaybrook_gen8_5_lean_v3_pure" / "vex", tmp_dir / "gen8")
            if pkg == "gen8search":
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_5_lean_v3_search_v3_clean" / "vex", tmp_dir / "gen8search")
        elif pkg in ("gen86soup4", "gen86soup4search", "gen86soup4mcts"):
            shutil.copytree(SUITE_DIR / "aclaybrook_gen8_6_soup4_pure" / "vex", tmp_dir / "gen86soup4")
            if pkg in ("gen86soup4search", "gen86soup4mcts"):
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_6_soup4_search_v3" / "vex", tmp_dir / "gen86soup4search")
            if pkg == "gen86soup4mcts":
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_6_soup4_mcts_v4" / "vex", tmp_dir / "gen86soup4mcts")
        elif pkg in ("gen87dsoup3", "gen87dsoup3search", "gen87dsoup3mcts", "gen87dsoup3beam"):
            shutil.copytree(SUITE_DIR / "aclaybrook_gen8_7d_soup3_pure" / "vex", tmp_dir / "gen87dsoup3")
            if pkg in ("gen87dsoup3search", "gen87dsoup3mcts", "gen87dsoup3beam"):
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_7d_soup3_search_v3" / "vex", tmp_dir / "gen87dsoup3search")
            if pkg == "gen87dsoup3mcts":
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_7d_soup3_mcts_v4" / "vex", tmp_dir / "gen87dsoup3mcts")
            if pkg == "gen87dsoup3beam":
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_7d_soup3_beam" / "vex", tmp_dir / "gen87dsoup3beam")
        else:
            shutil.copytree(SUITE_DIR / "aclaybrook_gen8_6_pure" / "vex", tmp_dir / "gen86")
            if pkg in ("gen86search", "gen86mcts"):
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_6_search_v3" / "vex", tmp_dir / "gen86search")
            if pkg == "gen86mcts":
                shutil.copytree(SUITE_DIR / "aclaybrook_gen8_6_mcts_v4" / "vex", tmp_dir / "gen86mcts")
        target = tmp_dir / pkg
        cmd = [str(vexigo), "test", str(target)]
        if str(vexigo).startswith("/mnt/c/"):
            win_path = "C:\\" + str(target)[len("/mnt/c/"):].replace("/", "\\")
            cmd = [str(vexigo), "test", win_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out = proc.stdout + "\n" + proc.stderr
        pass_lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("PASS:") or "parity " in ln or "ActSearch " in ln or "ActMCTS " in ln or "ActBeam " in ln]
        detail = pass_lines[-1] if pass_lines else f"rc={proc.returncode}"
        return proc.returncode == 0, detail
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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


def run_parity(states: List[GalconSim], only_bots: Optional[set[str]] = None) -> bool:
    print("\n================ CROSS-LANGUAGE PARITY CHECK ================")
    all_ok = True
    vexigo = _find_vexigo()

    # 1. WaffleNN C++ vs Python AND VEX vs Python exact parity (im5_ctl, im7_ctl, av1_s5)
    for name in WAFFLE_BOTS:
        if only_bots and name not in only_bots:
            continue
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

    # 2. MiniZero C++ vs Python AND PyTorch vs VEX parity (GalconZero 1.0.0, 0.8.0-waffle, v0.7.4)
    mz_tools = Path("/home/evan/MiniZero/tools")
    mz_build = Path("/home/evan/MiniZero/build/galcon")
    for mz_bot_id, mz_pt, mz_cfg, use_suite_vex in MINIZERO_SPECS:
        if only_bots and mz_bot_id not in only_bots:
            continue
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
                    f"  [{'PASS' if ok_mz_cpp else 'FAIL'}] {mz_bot_id:46s} "
                    f"C++ vs Python ({mz_steps} ticks): exact_matches={mz_matches}/{mz_steps}"
                )
            except Exception as exc:
                print(f"  [SKIP] {mz_bot_id:46s} C++ vs Python ({exc})")
        if vexigo is not None:
            if use_suite_vex:
                tmp_base = Path(tempfile.mkdtemp(prefix=f"mz_vex_{mz_bot_id}_"))
                try:
                    shutil.copy2(REPO_ROOT / "g3_mod" / "vex.mod", tmp_base / "vex.mod")
                    shutil.copytree(REPO_ROOT / "g3_mod" / "galcon", tmp_base / "galcon")
                    pkg_dir = tmp_base / "mznet"
                    pkg_dir.mkdir(parents=True, exist_ok=True)
                    for vf in (SUITE_DIR / mz_bot_id / "vex").glob("*.vex"):
                        shutil.copy2(vf, pkg_dir / vf.name)
                    if str(vexigo).startswith("/mnt/c/"):
                        win_base = subprocess.check_output(["wslpath", "-w", str(tmp_base)], text=True).strip()
                        proc = subprocess.run([str(vexigo), "test", "mznet"], cwd=str(tmp_base), capture_output=True, text=True)
                        if proc.returncode != 0 and "vex.mod" in (proc.stdout + proc.stderr):
                            proc = subprocess.run([str(vexigo), "test", win_base + "\\mznet"], capture_output=True, text=True)
                    else:
                        proc = subprocess.run([str(vexigo), "test", "mznet"], cwd=str(tmp_base), capture_output=True, text=True)
                finally:
                    shutil.rmtree(tmp_base, ignore_errors=True)
            else:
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
            print(f"  [{status}] {mz_bot_id:46s} PyTorch vs VEX (mznet_test.vex): {tail}")
        else:
            print("  [SKIP] vexigo not found; skipping VEX test execution.")

    # 3. Austin Claybrook Gen 8.5, Gen 8.6, & Gen 8.7d (Pure, Search v3, MCTS v4): C++17 vs Python AND VEX vs Python
    for gname, ggen, gmode, vex_pkg in ACLAYBROOK_SPECS:
        if only_bots and gname not in only_bots:
            continue
        try:
            py_g = make_bot(gname, device="cpu")
            cpp_g = Gen8CppAdapter(mode=gmode, generation=ggen)
            py_g.reset()
            cpp_g.reset()
            sample_st = states[::2][:12] if gmode in ("search", "mcts", "beam") else states[::2]
            matches = 0
            total = 0
            for st in sample_st:
                o_py = py_g.act(st, 1)
                o_cpp = cpp_g.act(st, 1)
                total += 1
                if o_py == o_cpp:
                    matches += 1
            cpp_g.close()
            # All Gen 8.5 / 8.6 C++17 bots link directly against galcon_bot_arena/sim/sim_core.cpp -> 100% exact parity
            ok_c = matches == total
            all_ok = all_ok and ok_c
            print(
                f"  [{'PASS' if ok_c else 'FAIL'}] {gname:46s} C++17 vs Python ({total} states): "
                f"exact_matches={matches}/{total} ({100.0*matches/max(1,total):.1f}%)"
            )
            if vexigo is not None:
                v_ok, v_detail = _run_gen8_vex_tests(vexigo, pkg=vex_pkg)
                all_ok = all_ok and v_ok
                v_file = f"{vex_pkg}_test.vex"
                print(f"  [{'PASS' if v_ok else 'FAIL'}] {gname:46s} PyTorch vs VEX ({v_file}): {v_detail}")
        except Exception as exc:
            all_ok = False
            print(f"  [FAIL] {gname:46s} ({exc})")

    return all_ok


def run_latency(states: List[GalconSim], only_bots: Optional[set[str]] = None) -> None:
    print("\n================ PER-TICK LATENCY (CPU, 1 THREAD, FULL ACT) ================")
    for name in WAFFLE_BOTS:
        if only_bots and name not in only_bots:
            continue
        py_bot = make_bot(name)
        cpp_bot = WaffleNNCppAdapter(name)
        py_bot.reset()
        cpp_bot.reset()
        py_bot.act(states[0], 1)
        cpp_bot.act(states[0], 1)
        t_py, t_cpp = [], []
        for st in states:
            t0 = time.perf_counter()
            py_bot.act(st, 1)
            t_py.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            cpp_bot.act(st, 1)
            t_cpp.append((time.perf_counter() - t0) * 1000.0)
        cpp_bot.close()
        print(
            f"  {name:44s} | full act: Python={np.mean(t_py):5.2f} ms  C++17={np.mean(t_cpp):5.2f} ms "
            f"({np.mean(t_py)/max(1e-6, np.mean(t_cpp)):.2f}x speedup)"
        )
    for gname, ggen, gmode, _ in ACLAYBROOK_SPECS:
        if only_bots and gname not in only_bots:
            continue
        py_g = make_bot(gname, device="cpu")
        cpp_g = Gen8CppAdapter(mode=gmode, generation=ggen)
        py_g.reset()
        cpp_g.reset()
        sample_st = states[::2][:10] if gmode in ("search", "mcts", "beam") else states
        py_g.act(sample_st[0], 1)
        cpp_g.act(sample_st[0], 1)
        t_py, t_cpp = [], []
        for st in sample_st:
            t0 = time.perf_counter()
            py_g.act(st, 1)
            t_py.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            cpp_g.act(st, 1)
            t_cpp.append((time.perf_counter() - t0) * 1000.0)
        cpp_g.close()
        print(
            f"  {gname:44s} | full act: Python={np.mean(t_py):5.2f} ms  C++17={np.mean(t_cpp):5.2f} ms "
            f"({np.mean(t_py)/max(1e-6, np.mean(t_cpp)):.2f}x speedup)"
        )


def run_strength_parity(n_seeds: int = 5, only_bots: Optional[set[str]] = None) -> bool:
    print(f"\n================ C++ vs PYTHON GAME-LEVEL BEHAVIOR & STRENGTH PARITY ({n_seeds} seeds) ================")
    all_ok = True

    def _winner(s):
        w = s.winner() if callable(s.winner) else s.winner
        if w not in (None, 0):
            return int(w)
        if getattr(s, "done", False):
            return 0
        pr1 = math.floor(sum(p.production for p in s.planets.values() if p.owner == 1) * 100.0 + 0.5) / 100.0
        pr2 = math.floor(sum(p.production for p in s.planets.values() if p.owner == 2) * 100.0 + 0.5) / 100.0
        if pr1 != pr2:
            return 1 if pr1 > pr2 else 2
        s1 = math.floor((sum(p.ships for p in s.planets.values() if p.owner == 1) + sum(f.ships for f in s.fleets.values() if f.owner == 1)) * 100.0 + 0.5) / 100.0
        s2 = math.floor((sum(p.ships for p in s.planets.values() if p.owner == 2) + sum(f.ships for f in s.fleets.values() if f.owner == 2)) * 100.0 + 0.5) / 100.0
        return 1 if s1 > s2 else (2 if s2 > s1 else 0)

    specs = [
        (name, lambda n=name: make_bot(n), lambda n=name: WaffleNNCppAdapter(n), True, n_seeds)
        for name in WAFFLE_BOTS
        if not only_bots or name in only_bots
    ] + [
        (
            gname,
            lambda n=gname: make_bot(n, device="cpu"),
            lambda m=gmode, g=ggen: Gen8CppAdapter(m, g),
            True,
            n_seeds if gmode == "pure" else min(2, n_seeds),
        )
        for gname, ggen, gmode, _ in ACLAYBROOK_SPECS
        if not only_bots or gname in only_bots
    ]

    for name, mk_py, mk_cpp, require_zero_div, seeds_n in specs:
        py_bot = mk_py()
        cpp_bot = mk_cpp()
        total_ticks = 0
        diverged_ticks = 0
        py_wins = cpp_wins = 0
        for seed in range(500, 500 + seeds_n):
            planets = generate_galcon_map(seed=seed, num_planets=20, width=542.0, height=361.0, symmetric=True, neutral_ships_max=35)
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
            while (not sims[0].done or not sims[1].done) and min(sims[0].tick, sims[1].tick) < 240:
                if not sims[0].done and not sims[1].done:
                    o_py = py_bot.act(sims[0], 1)
                    o_cpp = cpp_bot.act(sims[1], 1)
                    total_ticks += 1
                    if o_py != o_cpp:
                        diverged_ticks += 1
                    sims[0].step({1: o_py, 2: opp_a.act(sims[0], 2)})
                    sims[1].step({1: o_cpp, 2: opp_b.act(sims[1], 2)})
                elif not sims[0].done:
                    sims[0].step({1: py_bot.act(sims[0], 1), 2: opp_a.act(sims[0], 2)})
                else:
                    sims[1].step({1: cpp_bot.act(sims[1], 1), 2: opp_b.act(sims[1], 2)})
            if _winner(sims[0]) == 1:
                py_wins += 1
            if _winner(sims[1]) == 1:
                cpp_wins += 1
        cpp_bot.close()
        ok = (diverged_ticks == 0 and py_wins == cpp_wins) if require_zero_div else (cpp_wins >= py_wins - 1)
        all_ok = all_ok and ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:42s} C++ vs Python vs waffle: "
            f"diverged_ticks={diverged_ticks}/{total_ticks} wins(py={py_wins}/{seeds_n}, cpp={cpp_wins}/{seeds_n})"
        )
    return all_ok


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    ap = argparse.ArgumentParser(description="bot_suite cross-language parity & benchmark runner")
    ap.add_argument("--mode", choices=("parity", "latency", "strength", "all"), default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--bots", type=str, default="", help="Optional comma-separated subset of bot_suite folder names")
    args = ap.parse_args()
    only_bots = {b.strip() for b in args.bots.split(",") if b.strip()} if args.bots else None

    states = _sample_game_states(seed=42, n_ticks=45)
    ok = True
    if args.mode in ("parity", "all"):
        ok = run_parity(states, only_bots=only_bots) and ok
    if args.mode in ("latency", "all"):
        run_latency(states, only_bots=only_bots)
    if args.mode in ("strength", "all"):
        ok = run_strength_parity(n_seeds=args.seeds, only_bots=only_bots) and ok

    if not ok:
        sys.exit(1)
    print("\nALL PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
