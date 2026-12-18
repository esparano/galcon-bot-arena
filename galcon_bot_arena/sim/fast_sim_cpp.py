"""Auto-compiled C++17 Galcon physics accelerator and standalone POD ``SimState`` wrapper.

Compiles ``galcon/sim_core.cpp`` via::

    g++ -O3 -march=native -ffp-contract=off -shared -fPIC -std=c++17

into a SHA-256 hash-keyed shared library in the OS temp directory (shared across worker
processes via atomic ``os.replace``). Using ``-ffp-contract=off`` and ``std::sqrt(dx*dx+dy*dy)``
guarantees bit-exact IEEE-754 float64 parity with ``GalconSim._step_physics_python()``.

On Windows (``win32``) or when ``g++`` is unavailable, gracefully sets
``HAS_FAST_SIM_CPP = False`` so ``GalconSim`` transparently falls back to pure Python.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from .sim import Fleet, GalconSim, Order, Planet

_PRODUCTION_DIVISOR = 50.0
_SHIP_RADIUS = 6.0
_SHIP_SEP_DIST = 12.5
_SHIP_SEP_STIFFNESS = 1.0
_SHIP_SEP_MAX_DISP = 6.0
_SPAWN_AREA_RADIUS = 6.0
_SPAWN_SETTLE_ITERS = 0
_SPAWN_SETTLE_TOL = 0.05
_ANTIPODE_ESCAPE_TANGENT = 0.0
_SHIP_TURN_RATE = math.pi * 40.0 / 32.0  # Real G2 (unit_move @0x453ac0): 3.92699 rad/s (225 deg/s)
_SHIP_TURN_MIN_SPEED_FACTOR = 1.0
_SEP_MODE_PER_SHIP_CAP = 1
_GOLDEN_ANGLE = 2.399963229728653
_SPAWN_SPIRAL_STEP = 0.05
_EPS_DIST2 = 1e-12

_SIM_MAX_PLANETS = 64
_SIM_MAX_FLEETS = 512
_SIM_MAX_UNITS = 4096
_SIM_SEARCH_MAX_FLEETS = 400
_SIM_SEARCH_MAX_UNITS = 3200

_COMPILE_FLAGS = ("-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC", "-std=c++17")
_C_VP = ctypes.c_void_p
_C_I32 = ctypes.c_int32
_C_F64 = ctypes.c_double


class COrder(ctypes.Structure):
    """C ABI order record matching ``struct COrder`` in ``sim_core.cpp``."""

    _fields_ = [
        ("kind", ctypes.c_int32),
        ("player", ctypes.c_int32),
        ("a", ctypes.c_int32),
        ("b", ctypes.c_int32),
        ("percent", ctypes.c_int32),
    ]


class CModeView(ctypes.Structure):
    """C ABI mode status view matching ``struct g3_modes::ModeView``."""

    _fields_ = [
        ("game_mode", ctypes.c_int32),
        ("mode_elapsed", ctypes.c_double),
        ("mode_timer", ctypes.c_double),
        ("mode_clock", ctypes.c_double),
        ("hill_idx", ctypes.c_int32),
        ("hill_owner", ctypes.c_int32),
        ("hill_timer", ctypes.c_double),
        ("divide_enabled", ctypes.c_int32),
        ("empires_prod_ready", ctypes.c_int32),
        ("n_triangles", ctypes.c_int32),
        ("empires_area_scores", ctypes.c_double * 16),
        ("zap_nuked_fleets", ctypes.c_int32),
        ("king_nuked", ctypes.c_int32),
        ("zap_line_t", ctypes.c_double),
    ]


class CSimStateView(ctypes.Structure):
    """Zero-copy C ABI view into a live ``SimState``'s contiguous planet & fleet buffers."""

    _fields_ = [
        ("tick", ctypes.c_int32),
        ("max_ticks", ctypes.c_int32),
        ("done", ctypes.c_int32),
        ("winner", ctypes.c_int32),
        ("n_planets", ctypes.c_int32),
        ("n_fleets", ctypes.c_int32),
        ("tick_dt", ctypes.c_double),
        ("fleet_speed", ctypes.c_double),
        ("prod_divisor", ctypes.c_double),
        ("p_id", ctypes.c_void_p),
        ("p_owner", ctypes.c_void_p),
        ("p_ships", ctypes.c_void_p),
        ("p_x", ctypes.c_void_p),
        ("p_y", ctypes.c_void_p),
        ("p_prod", ctypes.c_void_p),
        ("p_radius", ctypes.c_void_p),
        ("fl_target_idx", ctypes.c_void_p),
        ("fl_owner", ctypes.c_void_p),
        ("fl_ships", ctypes.c_void_p),
        ("fl_cx", ctypes.c_void_p),
        ("fl_cy", ctypes.c_void_p),
    ]


def _materialize_fleet_units_local(cx: float, cy: float, count: int) -> List[List[float]]:
    k = max(1, int(count))
    cx_f = float(cx)
    cy_f = float(cy)
    if k == 1:
        return [[cx_f, cy_f]]
    units: List[List[float]] = []
    for j in range(k):
        rj = _SPAWN_SPIRAL_STEP * math.sqrt(float(j))
        ang = _GOLDEN_ANGLE * float(j)
        units.append([cx_f + rj * math.cos(ang), cy_f + rj * math.sin(ang)])
    return units


def _materialize_unit_headings_local(
    units: Sequence[Sequence[float]],
    target_planet: Optional["Planet"],
) -> List[List[float]]:
    if target_planet is None:
        return [[1.0, 0.0] for _ in units]
    tx = float(target_planet.x)
    ty = float(target_planet.y)
    headings: List[List[float]] = []
    for u in units:
        dx = tx - float(u[0])
        dy = ty - float(u[1])
        d2 = dx * dx + dy * dy
        if d2 > _EPS_DIST2:
            d = math.sqrt(d2)
            headings.append([dx / d, dy / d])
        else:
            headings.append([1.0, 0.0])
    return headings


def _load_or_build_lib() -> Optional[ctypes.CDLL]:
    if sys.platform == "win32":
        return None
    gpp = shutil.which("g++")
    if not gpp:
        return None
    sim_dir = Path(__file__).resolve().parent
    cpp_path = sim_dir / "sim_core.cpp"
    if not cpp_path.is_file():
        return None

    try:
        src_parts = [cpp_path.read_bytes()]
        for hdr_name in ("g3_modes.hpp", "g3_mapgen.hpp"):
            hdr_path = sim_dir / hdr_name
            if hdr_path.is_file():
                src_parts.append(hdr_path.read_bytes())
        src_bytes = b"\n".join(src_parts)
    except OSError:
        return None

    flags_key = " ".join(_COMPILE_FLAGS).encode("utf-8")
    h = hashlib.sha256(src_bytes + flags_key).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "galcon_fast_sim_cpp_cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    so_path = cache_dir / f"galcon_sim_core_{h}.so"

    if not so_path.is_file():
        pid = os.getpid()
        so_tmp = cache_dir / f"galcon_sim_core_{h}_{pid}.so"
        try:
            subprocess.run(
                [gpp, *_COMPILE_FLAGS, str(cpp_path), "-lm", "-o", str(so_tmp)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.replace(so_tmp, so_path)
        except Exception:
            try:
                so_tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    try:
        lib = ctypes.CDLL(str(so_path))

        lib.step_physics_cpp.argtypes = [
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_F64, _C_F64, _C_I32, _C_F64, _C_F64, _C_F64, _C_I32, _C_F64, _C_F64, _C_F64, _C_F64,
        ]
        lib.step_physics_cpp.restype = _C_I32

        lib.step_physics_cpp_ex.argtypes = [
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_F64, _C_F64, _C_I32, _C_F64, _C_F64, _C_F64, _C_I32, _C_F64, _C_F64, _C_F64, _C_F64,
            _C_I32, _C_I32, _C_F64, _C_F64, _C_I32, _C_F64,
        ]
        lib.step_physics_cpp_ex.restype = _C_I32

        lib.sim_create.argtypes = [
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_F64, _C_F64, _C_F64, _C_F64, _C_I32, _C_I32, _C_F64,
            _C_F64, _C_F64, _C_I32, _C_I32, _C_F64, _C_F64, _C_F64,
        ]
        lib.sim_create.restype = _C_VP

        lib.sim_set_meta.argtypes = [_C_VP, _C_I32, _C_I32, _C_I32, _C_I32]
        lib.sim_set_meta.restype = None

        lib.sim_set_single_owner_seconds.argtypes = [_C_VP, _C_F64]
        lib.sim_set_single_owner_seconds.restype = None

        lib.sim_get_single_owner_seconds.argtypes = [_C_VP]
        lib.sim_get_single_owner_seconds.restype = _C_F64

        lib.sim_load_fleets.argtypes = [
            _C_VP, _C_I32, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_I32, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_load_fleets.restype = _C_I32

        lib.sim_destroy.argtypes = [_C_VP]
        lib.sim_destroy.restype = None

        lib.sim_clone.argtypes = [_C_VP]
        lib.sim_clone.restype = _C_VP

        lib.sim_copy_into.argtypes = [_C_VP, _C_VP]
        lib.sim_copy_into.restype = None

        lib.sim_send_order.argtypes = [_C_VP, _C_I32, _C_I32, _C_I32, _C_I32]
        lib.sim_send_order.restype = _C_I32

        lib.sim_redir_order.argtypes = [_C_VP, _C_I32, _C_I32, _C_I32]
        lib.sim_redir_order.restype = None

        lib.sim_step_with_orders.argtypes = [_C_VP, _C_I32, _C_VP]
        lib.sim_step_with_orders.restype = None

        lib.sim_step_ticks.argtypes = [_C_VP, _C_I32]
        lib.sim_step_ticks.restype = _C_I32

        lib.sim_get_meta.argtypes = [_C_VP, _C_VP]
        lib.sim_get_meta.restype = None

        lib.sim_get_config.argtypes = [_C_VP, _C_VP, _C_VP]
        lib.sim_get_config.restype = None

        lib.sim_read_planets.argtypes = [_C_VP, _C_VP, _C_VP]
        lib.sim_read_planets.restype = None

        lib.sim_read_planets_full.argtypes = [
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_read_planets_full.restype = None

        lib.sim_read_fleets.argtypes = [
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_read_fleets.restype = None

        lib.sim_read_units.argtypes = [_C_VP, _C_VP, _C_VP]
        lib.sim_read_units.restype = None

        lib.sim_read_unit_headings.argtypes = [_C_VP, _C_VP, _C_VP]
        lib.sim_read_unit_headings.restype = None

        lib.sim_get_state_view.argtypes = [_C_VP, _C_VP]
        lib.sim_get_state_view.restype = None

        lib.sim_eval_heuristic_from_po.argtypes = [_C_VP, _C_I32, _C_VP, _C_I32]
        lib.sim_eval_heuristic_from_po.restype = _C_F64

        lib.sim_eval_heuristic.argtypes = [_C_VP, _C_I32, _C_I32]
        lib.sim_eval_heuristic.restype = _C_F64

        lib.sim_update_planets.argtypes = [
            _C_VP, _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
            _C_F64, _C_F64, _C_I32, _C_I32,
        ]
        lib.sim_update_planets.restype = _C_I32

        lib.sim_spawn_fleet_exact.argtypes = [
            _C_VP, _C_I32, _C_I32, _C_I32, _C_F64, _C_I32,
            _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_spawn_fleet_exact.restype = _C_I32

        lib.sim_set_fleet_target_by_id.argtypes = [_C_VP, _C_I32, _C_I32]
        lib.sim_set_fleet_target_by_id.restype = _C_I32

        lib.sim_step_physics_and_read.argtypes = [
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_step_physics_and_read.restype = _C_I32

        lib.sim_read_fleet_units_by_id.argtypes = [
            _C_VP, _C_I32, _C_VP, _C_VP, _C_VP, _C_VP, _C_I32,
        ]
        lib.sim_read_fleet_units_by_id.restype = _C_I32

        lib.sim_encode_obs_and_mask.argtypes = [
            _C_VP, _C_I32, _C_I32, _C_I32, _C_F64, _C_F64, _C_F64, _C_I32,
            _C_F64, _C_F64, _C_F64, _C_F64, _C_F64, _C_F64, _C_I32, _C_I32,
            _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_encode_obs_and_mask.restype = _C_I32

        lib.sim_pick_bot_action.argtypes = [
            _C_VP, _C_I32, _C_I32, _C_I32, _C_F64, _C_F64, _C_F64,
            _C_F64, _C_F64, _C_I32, _C_I32, ctypes.c_uint64,
        ]
        lib.sim_pick_bot_action.restype = _C_I32

        lib.sim_set_rules_mode.argtypes = [_C_VP, _C_I32]
        lib.sim_set_rules_mode.restype = None

        lib.sim_set_rules_flags.argtypes = [
            _C_VP, _C_I32, _C_I32, _C_I32, _C_I32, _C_I32, _C_I32, _C_F64, _C_F64, _C_F64,
        ]
        lib.sim_set_rules_flags.restype = None

        lib.sim_set_single_owner_end_seconds.argtypes = [_C_VP, _C_F64]
        lib.sim_set_single_owner_end_seconds.restype = None

        lib.sim_get_single_owner_end_seconds.argtypes = [_C_VP]
        lib.sim_get_single_owner_end_seconds.restype = _C_F64

        lib.sim_set_player_teams.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_set_player_teams.restype = None

        lib.sim_get_player_teams.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_get_player_teams.restype = None

        lib.sim_set_planet_flags.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_set_planet_flags.restype = None

        lib.sim_get_planet_flags.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_get_planet_flags.restype = None

        lib.sim_set_planet_region.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_set_planet_region.restype = None

        lib.sim_get_planet_region.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_get_planet_region.restype = None

        lib.sim_set_fleet_regions.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_set_fleet_regions.restype = None

        lib.sim_get_fleet_regions.argtypes = [_C_VP, _C_VP, _C_I32]
        lib.sim_get_fleet_regions.restype = None

        lib.sim_read_unit_slide_state.argtypes = [_C_VP, _C_VP, _C_VP]
        lib.sim_read_unit_slide_state.restype = None

        lib.sim_load_unit_slide_state.argtypes = [_C_VP, _C_VP, _C_VP, _C_I32]
        lib.sim_load_unit_slide_state.restype = None

        lib.sim_can_send.argtypes = [_C_VP, _C_I32, _C_I32, _C_I32]
        lib.sim_can_send.restype = _C_I32

        lib.sim_can_redirect.argtypes = [_C_VP, _C_I32, _C_I32, _C_I32]
        lib.sim_can_redirect.restype = _C_I32

        lib.sim_send_order_f.argtypes = [_C_VP, _C_I32, _C_I32, _C_I32, _C_F64]
        lib.sim_send_order_f.restype = _C_I32

        lib.sim_generate_g3_map.argtypes = [
            _C_I32, ctypes.c_uint64, _C_I32, _C_I32, _C_I32, _C_VP, _C_I32,
            _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP, _C_VP,
        ]
        lib.sim_generate_g3_map.restype = _C_I32

        lib.sim_set_game_mode.argtypes = [
            _C_VP, _C_I32, _C_F64, _C_F64, ctypes.c_uint64, _C_VP, _C_I32,
        ]
        lib.sim_set_game_mode.restype = None

        lib.sim_get_mode_view.argtypes = [_C_VP, _C_VP]
        lib.sim_get_mode_view.restype = None

        return lib
    except Exception:
        return None


_LIB: Optional[ctypes.CDLL] = _load_or_build_lib()
_STEP_PHYSICS_FN = _LIB.step_physics_cpp if _LIB is not None else None
_STEP_PHYSICS_EX_FN = _LIB.step_physics_cpp_ex if _LIB is not None else None
HAS_FAST_SIM_CPP: bool = _LIB is not None


class _PhysicsScratch:
    """Reusable per-thread ctypes scratch buffers (dynamically resized on overflow)."""

    def __init__(self) -> None:
        self.p_cap = 0
        self.fl_cap = 0
        self.u_cap = 0
        self.ord_cap = 0
        self._alloc_planets(_SIM_MAX_PLANETS)
        self._alloc_fleets(_SIM_MAX_FLEETS)
        self._alloc_units(_SIM_MAX_UNITS)
        self._alloc_orders(64)
        self.cfg_f64 = (ctypes.c_double * 10)()
        self.cfg_i32 = (ctypes.c_int32 * 4)()
        self.ptr_cfg_f64 = ctypes.addressof(self.cfg_f64)
        self.ptr_cfg_i32 = ctypes.addressof(self.cfg_i32)
        self.spawn_cx = ctypes.c_double(0.0)
        self.spawn_cy = ctypes.c_double(0.0)
        self.spawn_rad = ctypes.c_double(0.0)
        self.spawn_nu = ctypes.c_int32(0)
        self.ptr_spawn_cx = ctypes.addressof(self.spawn_cx)
        self.ptr_spawn_cy = ctypes.addressof(self.spawn_cy)
        self.ptr_spawn_rad = ctypes.addressof(self.spawn_rad)
        self.ptr_spawn_nu = ctypes.addressof(self.spawn_nu)

    def _alloc_planets(self, cap: int) -> None:
        self.p_cap = cap
        self.p_id = (ctypes.c_int32 * cap)()
        self.p_owner = (ctypes.c_int32 * cap)()
        self.p_ships = (ctypes.c_double * cap)()
        self.p_x = (ctypes.c_double * cap)()
        self.p_y = (ctypes.c_double * cap)()
        self.p_prod = (ctypes.c_double * cap)()
        self.p_radius = (ctypes.c_double * cap)()
        self.p_flags = (ctypes.c_int32 * cap)()
        self.p_region = (ctypes.c_double * cap)()
        self.player_team = (ctypes.c_int32 * 16)(*range(16))
        self.ptr_p_id = ctypes.addressof(self.p_id)
        self.ptr_p_owner = ctypes.addressof(self.p_owner)
        self.ptr_p_ships = ctypes.addressof(self.p_ships)
        self.ptr_p_x = ctypes.addressof(self.p_x)
        self.ptr_p_y = ctypes.addressof(self.p_y)
        self.ptr_p_prod = ctypes.addressof(self.p_prod)
        self.ptr_p_radius = ctypes.addressof(self.p_radius)
        self.ptr_p_flags = ctypes.addressof(self.p_flags)
        self.ptr_p_region = ctypes.addressof(self.p_region)
        self.ptr_player_team = ctypes.addressof(self.player_team)

    def _alloc_fleets(self, cap: int) -> None:
        self.fl_cap = cap
        self.fl_id = (ctypes.c_int32 * cap)()
        self.fl_owner = (ctypes.c_int32 * cap)()
        self.fl_source = (ctypes.c_int32 * cap)()
        self.fl_tgt = (ctypes.c_int32 * cap)()
        self.fl_spu = (ctypes.c_double * cap)()
        self.fl_start = (ctypes.c_int32 * cap)()
        self.fl_cnt = (ctypes.c_int32 * cap)()
        self.fl_ships = (ctypes.c_double * cap)()
        self.fl_cx = (ctypes.c_double * cap)()
        self.fl_cy = (ctypes.c_double * cap)()
        self.fl_rad = (ctypes.c_double * cap)()
        self.fl_region = (ctypes.c_double * cap)()
        self.ptr_fl_id = ctypes.addressof(self.fl_id)
        self.ptr_fl_owner = ctypes.addressof(self.fl_owner)
        self.ptr_fl_source = ctypes.addressof(self.fl_source)
        self.ptr_fl_tgt = ctypes.addressof(self.fl_tgt)
        self.ptr_fl_spu = ctypes.addressof(self.fl_spu)
        self.ptr_fl_start = ctypes.addressof(self.fl_start)
        self.ptr_fl_cnt = ctypes.addressof(self.fl_cnt)
        self.ptr_fl_ships = ctypes.addressof(self.fl_ships)
        self.ptr_fl_cx = ctypes.addressof(self.fl_cx)
        self.ptr_fl_cy = ctypes.addressof(self.fl_cy)
        self.ptr_fl_rad = ctypes.addressof(self.fl_rad)
        self.ptr_fl_region = ctypes.addressof(self.fl_region)

    def _alloc_units(self, cap: int) -> None:
        self.u_cap = cap
        self.ux = (ctypes.c_double * cap)()
        self.uy = (ctypes.c_double * cap)()
        self.uhx = (ctypes.c_double * cap)()
        self.uhy = (ctypes.c_double * cap)()
        self.u_px = (ctypes.c_double * cap)()
        self.u_py = (ctypes.c_double * cap)()
        self.u_age = (ctypes.c_int32 * cap)()
        self.u_uid = (ctypes.c_int32 * cap)()
        self.u_tr = (ctypes.c_double * cap)()
        self.u_tc = (ctypes.c_double * cap)()
        self.u_slide = (ctypes.c_int32 * cap)()
        self.u_collide = (ctypes.c_int32 * cap)()
        self.ptr_ux = ctypes.addressof(self.ux)
        self.ptr_uy = ctypes.addressof(self.uy)
        self.ptr_uhx = ctypes.addressof(self.uhx)
        self.ptr_uhy = ctypes.addressof(self.uhy)
        self.ptr_u_px = ctypes.addressof(self.u_px)
        self.ptr_u_py = ctypes.addressof(self.u_py)
        self.ptr_u_age = ctypes.addressof(self.u_age)
        self.ptr_u_uid = ctypes.addressof(self.u_uid)
        self.ptr_u_tr = ctypes.addressof(self.u_tr)
        self.ptr_u_tc = ctypes.addressof(self.u_tc)
        self.ptr_u_slide = ctypes.addressof(self.u_slide)
        self.ptr_u_collide = ctypes.addressof(self.u_collide)

    def _alloc_orders(self, cap: int) -> None:
        self.ord_cap = cap
        self.orders = (COrder * cap)()
        self.ptr_orders = ctypes.addressof(self.orders)

    def ensure_planets(self, n: int) -> None:
        if n > self.p_cap:
            self._alloc_planets(max(self.p_cap * 2, n))

    def ensure_fleets(self, n: int) -> None:
        if n > self.fl_cap:
            self._alloc_fleets(max(self.fl_cap * 2, n))

    def ensure_units(self, n: int) -> None:
        if n > self.u_cap:
            self._alloc_units(max(self.u_cap * 2, n))

    def ensure_orders(self, n: int) -> None:
        if n > self.ord_cap:
            self._alloc_orders(max(self.ord_cap * 2, n))


_TLS = threading.local()


def _get_scratch() -> _PhysicsScratch:
    sc = getattr(_TLS, "scratch", None)
    if sc is None:
        sc = _PhysicsScratch()
        _TLS.scratch = sc
    return sc


def step_physics_cpp(sim: "GalconSim") -> None:
    """Drop-in C++ physics accelerator for ``GalconSim.step()`` with bit-exact Python parity.

    Packs ``sim.planets`` (sorted by ``id``) and ``sim.fleets`` (insertion order) into reusable
    ctypes scratch buffers (dynamically resized if larger than the static fast-path), runs the
    C++17 20 Hz substep kernel, and writes updated planet and surviving fleet state back in place.
    """
    fn = _STEP_PHYSICS_FN
    fn_ex = _STEP_PHYSICS_EX_FN
    if fn is None:
        sim._step_physics_python()
        return

    sim_planets = sim.planets
    n_planets = len(sim_planets)
    if n_planets <= 0:
        return

    planet_ids = sorted(sim_planets.keys())
    planets = [sim_planets[pid] for pid in planet_ids]

    rules_mode = int(getattr(sim, "rules_mode", 0))
    use_tangent_slide = 1 if getattr(sim, "use_tangent_slide", False) else 0
    tick_rate_correction = 1 if getattr(sim, "tick_rate_correction", False) else 0
    fleet_radius_base = float(getattr(sim, "fleet_radius_base", 0.0))
    ship_sep_dist = float(getattr(sim, "ship_sep_dist", _SHIP_SEP_DIST))
    stuck_jitter_seconds = float(getattr(sim, "stuck_jitter_seconds", 1.20))
    has_shared_teams = sim.has_shared_teams() if hasattr(sim, "has_shared_teams") else False
    has_flags = any(int(getattr(p, "flags", 0)) != 0 for p in planets)
    use_ex = (
        fn_ex is not None
        and (
            rules_mode != 0
            or use_tangent_slide != 0
            or tick_rate_correction != 0
            or fleet_radius_base != 0.0
            or ship_sep_dist != _SHIP_SEP_DIST
            or has_shared_teams
            or has_flags
        )
    )

    sc = _get_scratch()
    sc.ensure_planets(n_planets)
    p_owner = sc.p_owner
    p_ships = sc.p_ships
    p_x = sc.p_x
    p_y = sc.p_y
    p_prod = sc.p_prod
    p_radius = sc.p_radius
    p_flags = sc.p_flags

    for i, p in enumerate(planets):
        p_owner[i] = p.owner
        p_ships[i] = p.ships
        p_x[i] = p.x
        p_y[i] = p.y
        p_prod[i] = p.production
        p_radius[i] = p.radius
        p_flags[i] = int(getattr(p, "flags", 0))

    if use_ex:
        pt_arr = sc.player_team
        team_map = getattr(sim, "player_teams", None)
        pt_arr[0] = 0
        for pi in range(1, 16):
            pt_arr[pi] = int(team_map.get(pi, pi)) if team_map else pi

    sim_fleets = sim.fleets
    n_fleets = len(sim_fleets)
    substeps = max(1, int(sim.physics_substeps))

    if n_fleets == 0:
        if use_ex:
            fn_ex(
                n_planets,
                sc.ptr_p_owner,
                sc.ptr_p_ships,
                sc.ptr_p_x,
                sc.ptr_p_y,
                sc.ptr_p_prod,
                sc.ptr_p_radius,
                sc.ptr_p_flags,
                sc.ptr_player_team,
                0,
                sc.ptr_fl_owner,
                sc.ptr_fl_tgt,
                sc.ptr_fl_spu,
                sc.ptr_fl_start,
                sc.ptr_fl_cnt,
                sc.ptr_fl_ships,
                sc.ptr_fl_cx,
                sc.ptr_fl_cy,
                sc.ptr_fl_rad,
                0,
                sc.ptr_ux,
                sc.ptr_uy,
                sc.ptr_uhx,
                sc.ptr_uhy,
                sc.ptr_u_px,
                sc.ptr_u_py,
                sc.ptr_u_age,
                sc.ptr_u_uid,
                sc.ptr_u_tr,
                sc.ptr_u_tc,
                sc.ptr_u_slide,
                sc.ptr_u_collide,
                sim.tick_dt,
                sim.fleet_speed,
                substeps,
                _SHIP_RADIUS,
                _SHIP_SEP_STIFFNESS,
                _SHIP_SEP_MAX_DISP,
                _SEP_MODE_PER_SHIP_CAP,
                _PRODUCTION_DIVISOR,
                _ANTIPODE_ESCAPE_TANGENT,
                _SHIP_TURN_RATE,
                _SHIP_TURN_MIN_SPEED_FACTOR,
                rules_mode,
                use_tangent_slide,
                ship_sep_dist,
                stuck_jitter_seconds,
                tick_rate_correction,
                fleet_radius_base,
            )
        else:
            fn(
                n_planets,
                sc.ptr_p_owner,
                sc.ptr_p_ships,
                sc.ptr_p_x,
                sc.ptr_p_y,
                sc.ptr_p_prod,
                sc.ptr_p_radius,
                0,
                sc.ptr_fl_owner,
                sc.ptr_fl_tgt,
                sc.ptr_fl_spu,
                sc.ptr_fl_start,
                sc.ptr_fl_cnt,
                sc.ptr_fl_ships,
                sc.ptr_fl_cx,
                sc.ptr_fl_cy,
                sc.ptr_fl_rad,
                0,
                sc.ptr_ux,
                sc.ptr_uy,
                sc.ptr_uhx,
                sc.ptr_uhy,
                sc.ptr_u_px,
                sc.ptr_u_py,
                sc.ptr_u_age,
                sc.ptr_u_uid,
                sc.ptr_u_tr,
                sc.ptr_u_tc,
                sim.tick_dt,
                sim.fleet_speed,
                substeps,
                _SHIP_RADIUS,
                _SHIP_SEP_STIFFNESS,
                _SHIP_SEP_MAX_DISP,
                _SEP_MODE_PER_SHIP_CAP,
                _PRODUCTION_DIVISOR,
                _ANTIPODE_ESCAPE_TANGENT,
                _SHIP_TURN_RATE,
                _SHIP_TURN_MIN_SPEED_FACTOR,
            )
        for i, p in enumerate(planets):
            p.owner = p_owner[i]
            p.ships = p_ships[i]
        return

    fleets = list(sim_fleets.values())
    total_units = 0
    for fl in fleets:
        units = fl.units
        if not units:
            units = _materialize_fleet_units_local(fl.x, fl.y, fl.num_units)
            fl.units = units
        m = len(units)
        fl.num_units = m
        if fl.unit_headings is None or len(fl.unit_headings) != m:
            fl.unit_headings = _materialize_unit_headings_local(units, sim_planets.get(fl.target))
        total_units += m

    sc.ensure_fleets(n_fleets)
    sc.ensure_units(total_units)

    id_to_idx = {pid: i for i, pid in enumerate(planet_ids)}
    fl_owner = sc.fl_owner
    fl_tgt = sc.fl_tgt
    fl_spu = sc.fl_spu
    fl_start = sc.fl_start
    fl_cnt = sc.fl_cnt
    ux = sc.ux
    uy = sc.uy
    uhx = sc.uhx
    uhy = sc.uhy
    u_px = sc.u_px
    u_py = sc.u_py
    u_age = sc.u_age
    u_uid = sc.u_uid
    u_tr = sc.u_tr
    u_tc = sc.u_tc
    u_slide = sc.u_slide
    u_collide = sc.u_collide

    next_uid = int(getattr(sim, "_next_uid", 0))
    pos = 0
    for fi, fl in enumerate(fleets):
        units = fl.units
        headings = fl.unit_headings
        m = len(units)
        fl_owner[fi] = fl.owner
        fl_tgt[fi] = id_to_idx.get(fl.target, -1)
        fl_spu[fi] = fl.ships / (m if m > 1 else 1)
        fl_start[fi] = pos
        fl_cnt[fi] = m
        f_px = getattr(fl, "_u_px", None)
        f_py = getattr(fl, "_u_py", None)
        f_age = getattr(fl, "_u_age", None)
        f_uid = getattr(fl, "_u_uid", None)
        f_tr = getattr(fl, "_u_tr", None)
        f_tc = getattr(fl, "_u_tc", None)
        f_slide = getattr(fl, "_u_slide_planet", None)
        f_collide = getattr(fl, "_u_collide_planet", None)
        has_slide = f_slide is not None and f_collide is not None and len(f_slide) == m
        has_meta = (
            f_px is not None
            and f_py is not None
            and f_age is not None
            and f_uid is not None
            and f_tr is not None
            and f_tc is not None
            and len(f_px) == m
        )
        if has_meta:
            for j in range(m):
                u = units[j]
                h = headings[j]
                ux[pos] = u[0]
                uy[pos] = u[1]
                uhx[pos] = h[0]
                uhy[pos] = h[1]
                u_px[pos] = f_px[j]
                u_py[pos] = f_py[j]
                u_age[pos] = f_age[j]
                u_uid[pos] = f_uid[j]
                u_tr[pos] = f_tr[j]
                u_tc[pos] = f_tc[j]
                u_slide[pos] = f_slide[j] if has_slide else -1
                u_collide[pos] = f_collide[j] if has_slide else -1
                pos += 1
        else:
            for j, (u, h) in enumerate(zip(units, headings)):
                ux[pos] = u[0]
                uy[pos] = u[1]
                uhx[pos] = h[0]
                uhy[pos] = h[1]
                u_px[pos] = u[0]
                u_py[pos] = u[1]
                u_age[pos] = 0
                u_uid[pos] = next_uid
                next_uid += 1
                u_tr[pos] = _SHIP_TURN_RATE
                u_tc[pos] = 0.0
                u_slide[pos] = f_slide[j] if has_slide else -1
                u_collide[pos] = f_collide[j] if has_slide else -1
                pos += 1
    if hasattr(sim, "__dict__"):
        sim._next_uid = next_uid

    if use_ex:
        fn_ex(
            n_planets,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_p_x,
            sc.ptr_p_y,
            sc.ptr_p_prod,
            sc.ptr_p_radius,
            sc.ptr_p_flags,
            sc.ptr_player_team,
            n_fleets,
            sc.ptr_fl_owner,
            sc.ptr_fl_tgt,
            sc.ptr_fl_spu,
            sc.ptr_fl_start,
            sc.ptr_fl_cnt,
            sc.ptr_fl_ships,
            sc.ptr_fl_cx,
            sc.ptr_fl_cy,
            sc.ptr_fl_rad,
            total_units,
            sc.ptr_ux,
            sc.ptr_uy,
            sc.ptr_uhx,
            sc.ptr_uhy,
            sc.ptr_u_px,
            sc.ptr_u_py,
            sc.ptr_u_age,
            sc.ptr_u_uid,
            sc.ptr_u_tr,
            sc.ptr_u_tc,
            sc.ptr_u_slide,
            sc.ptr_u_collide,
            sim.tick_dt,
            sim.fleet_speed,
            substeps,
            _SHIP_RADIUS,
            _SHIP_SEP_STIFFNESS,
            _SHIP_SEP_MAX_DISP,
            _SEP_MODE_PER_SHIP_CAP,
            _PRODUCTION_DIVISOR,
            _ANTIPODE_ESCAPE_TANGENT,
            _SHIP_TURN_RATE,
            _SHIP_TURN_MIN_SPEED_FACTOR,
            rules_mode,
            use_tangent_slide,
            ship_sep_dist,
            stuck_jitter_seconds,
            tick_rate_correction,
            fleet_radius_base,
        )
    else:
        fn(
            n_planets,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_p_x,
            sc.ptr_p_y,
            sc.ptr_p_prod,
            sc.ptr_p_radius,
            n_fleets,
            sc.ptr_fl_owner,
            sc.ptr_fl_tgt,
            sc.ptr_fl_spu,
            sc.ptr_fl_start,
            sc.ptr_fl_cnt,
            sc.ptr_fl_ships,
            sc.ptr_fl_cx,
            sc.ptr_fl_cy,
            sc.ptr_fl_rad,
            total_units,
            sc.ptr_ux,
            sc.ptr_uy,
            sc.ptr_uhx,
            sc.ptr_uhy,
            sc.ptr_u_px,
            sc.ptr_u_py,
            sc.ptr_u_age,
            sc.ptr_u_uid,
            sc.ptr_u_tr,
            sc.ptr_u_tc,
            sim.tick_dt,
            sim.fleet_speed,
            substeps,
            _SHIP_RADIUS,
            _SHIP_SEP_STIFFNESS,
            _SHIP_SEP_MAX_DISP,
            _SEP_MODE_PER_SHIP_CAP,
            _PRODUCTION_DIVISOR,
            _ANTIPODE_ESCAPE_TANGENT,
            _SHIP_TURN_RATE,
            _SHIP_TURN_MIN_SPEED_FACTOR,
        )

    for i, p in enumerate(planets):
        p.owner = p_owner[i]
        p.ships = p_ships[i]

    fl_ships = sc.fl_ships
    fl_cx = sc.fl_cx
    fl_cy = sc.fl_cy
    fl_rad = sc.fl_rad
    for fi, fl in enumerate(fleets):
        kept = fl_cnt[fi]
        if kept <= 0:
            del sim_fleets[fl.id]
        else:
            st = fl_start[fi]
            end = st + kept
            fl.units = list(map(list, zip(ux[st:end], uy[st:end])))
            fl.unit_headings = list(map(list, zip(uhx[st:end], uhy[st:end])))
            if hasattr(fl, "__dict__"):
                fl._u_px = list(u_px[st:end])
                fl._u_py = list(u_py[st:end])
                fl._u_age = list(u_age[st:end])
                fl._u_uid = list(u_uid[st:end])
                fl._u_tr = list(u_tr[st:end])
                fl._u_tc = list(u_tc[st:end])
                if use_ex:
                    fl._u_slide_planet = list(u_slide[st:end])
                    fl._u_collide_planet = list(u_collide[st:end])
            fl.num_units = kept
            fl.ships = fl_ships[fi]
            fl.x = fl_cx[fi]
            fl.y = fl_cy[fi]
            fl.radius = fl_rad[fi]


_ORDER_TYPES: Optional[tuple] = None
_SIM_TYPES: Optional[tuple] = None


def _get_order_types() -> tuple:
    global _ORDER_TYPES
    if _ORDER_TYPES is None:
        from .sim import RedirOrder, SendOrder

        _ORDER_TYPES = (SendOrder, RedirOrder)
    return _ORDER_TYPES


def _get_sim_types() -> tuple:
    global _SIM_TYPES
    if _SIM_TYPES is None:
        from .sim import Fleet, GalconSim, Planet

        _SIM_TYPES = (Fleet, GalconSim, Planet)
    return _SIM_TYPES


class FastGalconCppSim:
    """High-throughput Python wrapper around an opaque C++17 POD ``SimState*`` handle.

    Designed for ultra-fast tree search / multi-tick rollouts (zero-allocation ``copy_from``
    and native C++ ``step_n_ticks``) while maintaining bit-exact parity with ``GalconSim``.
    """

    __slots__ = (
        "_handle",
        "_lib",
        "_meta",
        "_ptr_meta",
        "_state_view",
        "_ptr_state_view",
        "_mode_view",
        "_ptr_mode_view",
        "_rules_profile",
    )

    def __init__(self, _handle: int, *, rules_profile: Optional[object] = None) -> None:
        if not HAS_FAST_SIM_CPP or _LIB is None:
            raise RuntimeError("FastGalconCppSim requires compiled C++ sim_core library (HAS_FAST_SIM_CPP is False)")
        if not _handle:
            raise RuntimeError("Invalid null C++ SimState handle")
        self._handle: Optional[int] = int(_handle)
        self._lib: ctypes.CDLL = _LIB
        self._meta = (ctypes.c_int32 * 7)()
        self._ptr_meta = ctypes.addressof(self._meta)
        self._state_view = CSimStateView()
        self._ptr_state_view = ctypes.addressof(self._state_view)
        self._mode_view = CModeView()
        self._ptr_mode_view = ctypes.addressof(self._mode_view)
        self._rules_profile = rules_profile

    def close(self) -> None:
        handle = self._handle
        if handle is not None:
            self._handle = None
            lib = self._lib
            if lib is not None:
                lib.sim_destroy(handle)

    def __enter__(self) -> "FastGalconCppSim":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @classmethod
    def can_represent(
        cls,
        sim: "GalconSim",
        *,
        max_fleets: int = _SIM_SEARCH_MAX_FLEETS,
        max_units: int = _SIM_SEARCH_MAX_UNITS,
    ) -> bool:
        """Return ``True`` iff ``sim`` fits safely inside the native C++ ``SimState`` limits.

        Leaves default headroom (``400 / 512`` fleets, ``3200 / 4096`` units) so multi-ply search
        rollouts spawning new fleets never hit fixed POD capacity limits, and respects
        ``sim.use_cpp`` so pure-Python test sims cleanly fall back to ``sim.clone()``.
        """
        if not HAS_FAST_SIM_CPP or _LIB is None:
            return False
        if not getattr(sim, "use_cpp", True):
            return False
        n_planets = len(sim.planets)
        if n_planets <= 0 or n_planets > _SIM_MAX_PLANETS:
            return False
        fl_lim = min(int(max_fleets), _SIM_MAX_FLEETS)
        if len(sim.fleets) > fl_lim:
            return False
        u_lim = min(int(max_units), _SIM_MAX_UNITS)
        total_units = 0
        for fl in sim.fleets.values():
            total_units += len(fl.units) if fl.units else max(1, int(fl.num_units))
            if total_units > u_lim:
                return False
        return True

    def _require_handle(self) -> int:
        handle = self._handle
        if handle is None:
            raise RuntimeError("FastGalconCppSim handle has already been destroyed")
        return handle

    def _read_meta(self) -> ctypes.Array:
        self._lib.sim_get_meta(self._require_handle(), self._ptr_meta)
        return self._meta

    @classmethod
    def from_sim(cls, sim: "GalconSim") -> "FastGalconCppSim":
        """Create an independent native C++ ``SimState`` initialized from ``sim``."""
        if not HAS_FAST_SIM_CPP or _LIB is None:
            raise RuntimeError("FastGalconCppSim is unavailable (HAS_FAST_SIM_CPP is False)")

        planet_ids = sorted(sim.planets.keys())
        planets = [sim.planets[pid] for pid in planet_ids]
        n_planets = len(planets)
        if n_planets > _SIM_MAX_PLANETS:
            raise ValueError(f"FastGalconCppSim supports at most {_SIM_MAX_PLANETS} planets (got {n_planets})")

        fleets = list(sim.fleets.values())
        n_fleets = len(fleets)
        if n_fleets > _SIM_MAX_FLEETS:
            raise ValueError(f"FastGalconCppSim supports at most {_SIM_MAX_FLEETS} fleets (got {n_fleets})")

        unit_lists: List[List[List[float]]] = []
        heading_lists: List[List[List[float]]] = []
        total_units = 0
        for fl in fleets:
            units = fl.units if fl.units else _materialize_fleet_units_local(fl.x, fl.y, fl.num_units)
            if fl.unit_headings is not None and len(fl.unit_headings) == len(units):
                headings = fl.unit_headings
            else:
                headings = _materialize_unit_headings_local(units, sim.planets.get(fl.target))
            unit_lists.append(units)
            heading_lists.append(headings)
            total_units += len(units)
        if total_units > _SIM_MAX_UNITS:
            raise ValueError(f"FastGalconCppSim supports at most {_SIM_MAX_UNITS} physical units (got {total_units})")

        sc = _get_scratch()
        sc.ensure_planets(max(1, n_planets))
        p_id = sc.p_id
        p_owner = sc.p_owner
        p_ships = sc.p_ships
        p_x = sc.p_x
        p_y = sc.p_y
        p_prod = sc.p_prod
        p_radius = sc.p_radius
        p_flags = sc.p_flags
        p_region = sc.p_region

        for i, p in enumerate(planets):
            p_id[i] = p.id
            p_owner[i] = p.owner
            p_ships[i] = p.ships
            p_x[i] = p.x
            p_y[i] = p.y
            p_prod[i] = p.production
            p_radius[i] = p.radius
            p_flags[i] = int(getattr(p, "flags", 0))
            p_region[i] = float(getattr(p, "region", 0.0))

        handle = _LIB.sim_create(
            n_planets,
            sc.ptr_p_id,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_p_x,
            sc.ptr_p_y,
            sc.ptr_p_prod,
            sc.ptr_p_radius,
            float(sim.width),
            float(sim.height),
            float(sim.fleet_speed),
            float(sim.tick_dt),
            int(sim.max_ticks),
            max(1, int(sim.physics_substeps)),
            _SHIP_RADIUS,
            _SHIP_SEP_STIFFNESS,
            _SHIP_SEP_MAX_DISP,
            _SEP_MODE_PER_SHIP_CAP,
            1 if sim.allow_redirect else 0,
            _ANTIPODE_ESCAPE_TANGENT,
            _SHIP_TURN_RATE,
            _SHIP_TURN_MIN_SPEED_FACTOR,
        )
        if not handle:
            raise RuntimeError("sim_create returned null handle")

        try:
            _LIB.sim_set_rules_flags(
                handle,
                int(getattr(sim, "rules_mode", 0)),
                1 if getattr(sim, "use_tangent_slide", False) else 0,
                1 if getattr(sim, "use_g3_fleet_spawn", False) else 0,
                1 if getattr(sim, "exact_float_sends", False) else 0,
                1 if getattr(sim, "use_item_table_cap", True) else 0,
                1 if getattr(sim, "tick_rate_correction", False) else 0,
                float(getattr(sim, "fleet_radius_base", 0.0)),
                float(getattr(sim, "stuck_jitter_seconds", 1.20)),
                float(getattr(sim, "ship_sep_dist", _SHIP_SEP_DIST)),
            )
            _LIB.sim_set_single_owner_end_seconds(
                handle,
                float(getattr(sim, "single_owner_end_seconds", 3.0)),
            )
            team_map = getattr(sim, "player_teams", None)
            pt_arr = sc.player_team
            pt_arr[0] = 0
            for pi in range(1, 16):
                pt_arr[pi] = int(team_map.get(pi, pi)) if team_map else pi
            _LIB.sim_set_player_teams(handle, sc.ptr_player_team, 16)
            if n_planets > 0:
                _LIB.sim_set_planet_flags(handle, sc.ptr_p_flags, n_planets)
                _LIB.sim_set_planet_region(handle, sc.ptr_p_region, n_planets)
            _LIB.sim_set_meta(
                handle,
                int(sim.tick),
                int(sim.next_fleet_id),
                1 if sim.done else 0,
                int(sim.winner()),
            )
            _LIB.sim_set_single_owner_seconds(
                handle,
                float(getattr(sim, "single_owner_seconds", 0.0)),
            )
            if n_fleets > 0:
                sc.ensure_fleets(n_fleets)
                sc.ensure_units(max(1, total_units))
                id_to_idx = {pid: i for i, pid in enumerate(planet_ids)}
                fl_id = sc.fl_id
                fl_owner = sc.fl_owner
                fl_source = sc.fl_source
                fl_tgt = sc.fl_tgt
                fl_ships = sc.fl_ships
                fl_cx = sc.fl_cx
                fl_cy = sc.fl_cy
                fl_rad = sc.fl_rad
                fl_start = sc.fl_start
                fl_cnt = sc.fl_cnt
                fl_region = sc.fl_region
                ux = sc.ux
                uy = sc.uy
                uhx = sc.uhx
                uhy = sc.uhy
                u_slide = sc.u_slide
                u_collide = sc.u_collide

                pos = 0
                for fi, (fl, units, headings) in enumerate(zip(fleets, unit_lists, heading_lists)):
                    m = len(units)
                    fl_id[fi] = fl.id
                    fl_owner[fi] = fl.owner
                    fl_source[fi] = fl.source
                    fl_tgt[fi] = id_to_idx.get(fl.target, -1)
                    fl_ships[fi] = fl.ships
                    fl_cx[fi] = fl.x
                    fl_cy[fi] = fl.y
                    fl_rad[fi] = fl.radius
                    fl_start[fi] = pos
                    fl_cnt[fi] = m
                    fl_region[fi] = float(getattr(fl, "region", 0.0))
                    f_slide = getattr(fl, "_u_slide_planet", None)
                    f_collide = getattr(fl, "_u_collide_planet", None)
                    has_slide = f_slide is not None and f_collide is not None and len(f_slide) == m
                    for j, (u, h) in enumerate(zip(units, headings)):
                        ux[pos] = u[0]
                        uy[pos] = u[1]
                        uhx[pos] = h[0]
                        uhy[pos] = h[1]
                        u_slide[pos] = f_slide[j] if has_slide else -1
                        u_collide[pos] = f_collide[j] if has_slide else -1
                        pos += 1

                rc = _LIB.sim_load_fleets(
                    handle,
                    n_fleets,
                    sc.ptr_fl_id,
                    sc.ptr_fl_owner,
                    sc.ptr_fl_source,
                    sc.ptr_fl_tgt,
                    sc.ptr_fl_ships,
                    sc.ptr_fl_cx,
                    sc.ptr_fl_cy,
                    sc.ptr_fl_rad,
                    sc.ptr_fl_start,
                    sc.ptr_fl_cnt,
                    total_units,
                    sc.ptr_ux,
                    sc.ptr_uy,
                    sc.ptr_uhx,
                    sc.ptr_uhy,
                )
                if rc != 0:
                    raise RuntimeError("sim_load_fleets failed")
                _LIB.sim_set_fleet_regions(handle, sc.ptr_fl_region, n_fleets)
                if total_units > 0:
                    _LIB.sim_load_unit_slide_state(handle, sc.ptr_u_slide, sc.ptr_u_collide, total_units)
            mode_state = getattr(sim, "mode_state", None)
            if mode_state is not None and int(getattr(mode_state, "game_mode", 0)) != 0:
                _LIB.sim_set_game_mode(
                    handle,
                    int(mode_state.game_mode),
                    float(getattr(mode_state, "mode_clock", 0.0)),
                    float(getattr(mode_state, "mode_timer", 180.0)),
                    int(getattr(mode_state, "rng_hi", 1)),
                    0,
                    0,
                )
        except Exception:
            _LIB.sim_destroy(handle)
            raise

        return cls(handle, rules_profile=getattr(sim, "rules_profile", None))

    def clone(self) -> "FastGalconCppSim":
        """Allocate a fresh independent C++ copy of this simulation state."""
        new_handle = self._lib.sim_clone(self._require_handle())
        if not new_handle:
            raise RuntimeError("sim_clone returned null handle")
        return FastGalconCppSim(new_handle, rules_profile=self._rules_profile)

    def copy_from(self, other: "FastGalconCppSim") -> None:
        """Zero-allocation overwrite of ``self`` with ``other``'s full simulation state."""
        self._lib.sim_copy_into(other._require_handle(), self._require_handle())
        self._rules_profile = other._rules_profile

    def set_rules_mode(self, rules_mode: Union[int, str]) -> None:
        from .rules import get_rules_profile

        if isinstance(rules_mode, str):
            prof = get_rules_profile(rules_mode)
            mode_i = int(prof.rules_mode)
        else:
            mode_i = 1 if int(rules_mode) != 0 else 0
            prof = get_rules_profile("g3_standard" if mode_i else "g2_classic")
        self._lib.sim_set_rules_mode(self._require_handle(), mode_i)
        self._rules_profile = prof

    def set_game_mode(
        self,
        mode: Union[str, int],
        *,
        mode_clock: float = 0.0,
        mode_timer: float = 180.0,
        rng_seed: int = 1,
        player_teams: Optional[Sequence[int]] = None,
    ) -> None:
        from .g3_modes import parse_mode_name

        mode_id = parse_mode_name(mode)
        pt_ptr = 0
        n_pt = 0
        if player_teams:
            n_pt = min(len(player_teams), 15)
            arr = (ctypes.c_int32 * n_pt)(*[int(x) for x in player_teams[:n_pt]])
            pt_ptr = ctypes.addressof(arr)
        self._lib.sim_set_game_mode(
            self._require_handle(),
            int(mode_id),
            float(mode_clock),
            float(mode_timer),
            int(rng_seed),
            pt_ptr,
            n_pt,
        )

    def get_mode_view(self) -> CModeView:
        self._lib.sim_get_mode_view(self._require_handle(), self._ptr_mode_view)
        return self._mode_view

    def can_send(self, player: int, src_id: int, dst_id: int) -> bool:
        return bool(self._lib.sim_can_send(self._require_handle(), int(player), int(src_id), int(dst_id)))

    def can_redirect(self, player: int, fleet_id: int, dst_id: int) -> bool:
        return bool(self._lib.sim_can_redirect(self._require_handle(), int(player), int(fleet_id), int(dst_id)))

    def step(self, orders_by_player: Dict[int, Sequence["Order"]]) -> None:
        """Execute simultaneous player orders and advance one tick in native C++."""
        handle = self._require_handle()
        if not orders_by_player:
            self._lib.sim_step_with_orders(handle, 0, 0)
            return

        SendOrder, RedirOrder = _get_order_types()
        has_float_pct = False
        for orders in orders_by_player.values():
            for order in orders:
                if isinstance(order, SendOrder) and isinstance(order.percent, float):
                    has_float_pct = True
                    break
            if has_float_pct:
                break

        if has_float_pct:
            for pid in sorted(orders_by_player.keys()):
                for order in orders_by_player[pid]:
                    if isinstance(order, SendOrder):
                        self._lib.sim_send_order_f(
                            handle, int(pid), int(order.src_id), int(order.dst_id), float(order.percent)
                        )
                    elif isinstance(order, RedirOrder):
                        self._lib.sim_redir_order(handle, int(pid), int(order.fleet_id), int(order.dst_id))
            self._lib.sim_step_with_orders(handle, 0, 0)
            return

        sc = _get_scratch()
        n_orders = 0
        for pid in sorted(orders_by_player.keys()):
            for order in orders_by_player[pid]:
                if isinstance(order, SendOrder):
                    sc.ensure_orders(n_orders + 1)
                    co = sc.orders[n_orders]
                    co.kind = 0
                    co.player = pid
                    co.a = order.src_id
                    co.b = order.dst_id
                    co.percent = int(order.percent)
                    n_orders += 1
                elif isinstance(order, RedirOrder):
                    sc.ensure_orders(n_orders + 1)
                    co = sc.orders[n_orders]
                    co.kind = 1
                    co.player = pid
                    co.a = order.fleet_id
                    co.b = order.dst_id
                    co.percent = 0
                    n_orders += 1

        if n_orders == 0:
            self._lib.sim_step_with_orders(handle, 0, 0)
        else:
            self._lib.sim_step_with_orders(handle, n_orders, sc.ptr_orders)

    def step_n_ticks(self, n: int) -> None:
        """Advance up to ``n`` order-free ticks in a tight native C++ loop (stops early if done)."""
        n_i = int(n)
        if n_i > 0:
            self._lib.sim_step_ticks(self._require_handle(), n_i)

    def get_state_view(self) -> CSimStateView:
        """Populate and return a zero-copy ``CSimStateView`` pointing into live C++ arrays."""
        self._lib.sim_get_state_view(self._require_handle(), self._ptr_state_view)
        return self._state_view

    def evaluate_heuristic(self, player: int, horizon: int = 24) -> float:
        """Evaluate tactical heuristic value in ``[-1, +1]`` natively in C++ (matches ``evaluate_galcon_state``)."""
        return float(self._lib.sim_eval_heuristic(self._require_handle(), int(player), int(horizon)))

    def evaluate_heuristic_from_po(self, player: int, po_all_ptr: int, horizon: int = 24) -> float:
        """Evaluate tactical heuristic value natively in C++ reusing an already-projected ``po_all`` buffer."""
        return float(
            self._lib.sim_eval_heuristic_from_po(self._require_handle(), int(player), int(po_all_ptr), int(horizon))
        )

    def read_planets_light(self) -> Tuple[List[int], List["Planet"]]:
        """Read only the planet list (skipping fleets and ``GalconSim`` wrapper) for fast order decoding."""
        _, _, Planet = _get_sim_types()
        handle = self._require_handle()
        meta = self._read_meta()
        np_ = int(meta[3])
        if np_ <= 0:
            return [], []
        sc = _get_scratch()
        sc.ensure_planets(np_)
        self._lib.sim_read_planets_full(
            handle,
            sc.ptr_p_id,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_p_x,
            sc.ptr_p_y,
            sc.ptr_p_prod,
            sc.ptr_p_radius,
        )
        p_id = sc.p_id
        p_owner = sc.p_owner
        p_ships = sc.p_ships
        p_x = sc.p_x
        p_y = sc.p_y
        p_prod = sc.p_prod
        p_radius = sc.p_radius
        planet_ids: List[int] = []
        planets: List["Planet"] = []
        for i in range(np_):
            pid = p_id[i]
            planet_ids.append(pid)
            planets.append(Planet(pid, p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_radius[i]))
        return planet_ids, planets

    def to_summary_sim(self, *, use_cpp: Optional[bool] = None) -> "GalconSim":
        """Materialize a lightweight read-only ``GalconSim`` snapshot without copying per-unit arrays.

        Reads planet state and fleet summaries (``id, owner, ships, x, y, source, target, radius,
        num_units``) directly from C++ into a ``GalconSim`` instance (leaving ``units`` and
        ``unit_headings`` as ``None``), suitable for feature extraction, heuristic evaluation,
        and order decoding inside search rollouts.
        """
        Fleet, GalconSim, Planet = _get_sim_types()

        handle = self._require_handle()
        meta = self._read_meta()
        tick = int(meta[0])
        done = bool(meta[1])
        winner = int(meta[2])
        np_ = int(meta[3])
        nf = int(meta[4])
        next_fid = int(meta[6])

        sc = _get_scratch()
        self._lib.sim_get_config(handle, sc.ptr_cfg_f64, sc.ptr_cfg_i32)
        cfg_f64 = sc.cfg_f64
        cfg_i32 = sc.cfg_i32

        planets_dict: Dict[int, Planet] = {}
        idx_to_pid: List[int] = []
        if np_ > 0:
            sc.ensure_planets(np_)
            self._lib.sim_read_planets_full(
                handle,
                sc.ptr_p_id,
                sc.ptr_p_owner,
                sc.ptr_p_ships,
                sc.ptr_p_x,
                sc.ptr_p_y,
                sc.ptr_p_prod,
                sc.ptr_p_radius,
            )
            self._lib.sim_get_planet_flags(handle, sc.ptr_p_flags, np_)
            self._lib.sim_get_planet_region(handle, sc.ptr_p_region, np_)
            p_id = sc.p_id
            p_owner = sc.p_owner
            p_ships = sc.p_ships
            p_x = sc.p_x
            p_y = sc.p_y
            p_prod = sc.p_prod
            p_radius = sc.p_radius
            p_flags = sc.p_flags
            p_region = sc.p_region
            for i in range(np_):
                pid = p_id[i]
                idx_to_pid.append(pid)
                planets_dict[pid] = Planet(
                    pid,
                    p_owner[i],
                    p_ships[i],
                    p_x[i],
                    p_y[i],
                    p_prod[i],
                    p_radius[i],
                    int(p_flags[i]),
                    float(p_region[i]),
                )

        fleets_dict: Dict[int, Fleet] = {}
        if nf > 0:
            sc.ensure_fleets(nf)
            self._lib.sim_read_fleets(
                handle,
                sc.ptr_fl_id,
                sc.ptr_fl_owner,
                sc.ptr_fl_source,
                sc.ptr_fl_tgt,
                sc.ptr_fl_start,
                sc.ptr_fl_cnt,
                sc.ptr_fl_ships,
                sc.ptr_fl_cx,
                sc.ptr_fl_cy,
                sc.ptr_fl_rad,
            )
            self._lib.sim_get_fleet_regions(handle, sc.ptr_fl_region, nf)
            fl_id = sc.fl_id
            fl_owner = sc.fl_owner
            fl_source = sc.fl_source
            fl_tgt = sc.fl_tgt
            fl_cnt = sc.fl_cnt
            fl_ships = sc.fl_ships
            fl_cx = sc.fl_cx
            fl_cy = sc.fl_cy
            fl_rad = sc.fl_rad
            fl_region = sc.fl_region
            for fi in range(nf):
                fid = fl_id[fi]
                tgt_idx = fl_tgt[fi]
                tgt_pid = idx_to_pid[tgt_idx] if 0 <= tgt_idx < np_ else -1
                fleets_dict[fid] = Fleet(
                    fid,
                    fl_owner[fi],
                    fl_ships[fi],
                    fl_cx[fi],
                    fl_cy[fi],
                    fl_source[fi],
                    tgt_pid,
                    fl_rad[fi],
                    fl_cnt[fi],
                    None,
                    None,
                    float(fl_region[fi]),
                )

        from .rules import get_rules_profile

        prof = self._rules_profile if self._rules_profile is not None else get_rules_profile("g2_classic")
        self._lib.sim_get_player_teams(handle, sc.ptr_player_team, 16)
        player_teams = {0: 0}
        for pi in range(1, 16):
            tm = int(sc.player_team[pi])
            if tm != pi:
                player_teams[pi] = tm

        sim = object.__new__(GalconSim)
        sim.rules_profile = prof
        sim.rules_mode = int(prof.rules_mode)
        sim.use_tangent_slide = bool(prof.use_tangent_slide)
        sim.use_g3_fleet_spawn = bool(prof.use_g3_fleet_spawn)
        sim.exact_float_sends = bool(prof.exact_float_sends)
        sim.use_item_table_cap = bool(prof.use_item_table_cap)
        sim.fleet_radius_base = float(prof.fleet_radius_base)
        sim.stuck_jitter_seconds = float(prof.stuck_jitter_seconds)
        sim.ship_sep_dist = float(prof.ship_sep_dist)
        sim.tick_rate_correction = bool(prof.tick_rate_correction)
        sim.single_owner_end_seconds = float(self._lib.sim_get_single_owner_end_seconds(handle))
        sim.player_teams = player_teams
        sim.mode_state = None
        sim.planets = planets_dict
        sim.fleets = fleets_dict
        sim.width = float(cfg_f64[0])
        sim.height = float(cfg_f64[1])
        sim.fleet_speed = float(cfg_f64[2])
        sim.tick_dt = float(cfg_f64[3])
        sim.max_ticks = int(cfg_i32[0])
        sim.tick = tick
        sim.next_fleet_id = next_fid
        sim.allow_redirect = bool(cfg_i32[3])
        sim.physics_substeps = max(1, int(cfg_i32[1]))
        sim.use_cpp = bool(HAS_FAST_SIM_CPP) if use_cpp is None else bool(use_cpp and HAS_FAST_SIM_CPP)
        sim.done = done
        sim._winner = winner
        sim.single_owner_seconds = float(self._lib.sim_get_single_owner_seconds(handle))
        return sim

    def to_sim(self, *, use_cpp: Optional[bool] = None) -> "GalconSim":
        """Materialize the current C++ state back into a Python ``GalconSim``."""
        Fleet, GalconSim, Planet = _get_sim_types()

        handle = self._require_handle()
        meta = self._read_meta()
        tick = int(meta[0])
        done = bool(meta[1])
        winner = int(meta[2])
        np_ = int(meta[3])
        nf = int(meta[4])
        nu = int(meta[5])
        next_fid = int(meta[6])

        sc = _get_scratch()
        self._lib.sim_get_config(handle, sc.ptr_cfg_f64, sc.ptr_cfg_i32)
        cfg_f64 = sc.cfg_f64
        cfg_i32 = sc.cfg_i32
        planets: List[Planet] = []
        idx_to_pid: List[int] = []
        if np_ > 0:
            sc.ensure_planets(np_)
            self._lib.sim_read_planets_full(
                handle,
                sc.ptr_p_id,
                sc.ptr_p_owner,
                sc.ptr_p_ships,
                sc.ptr_p_x,
                sc.ptr_p_y,
                sc.ptr_p_prod,
                sc.ptr_p_radius,
            )
            self._lib.sim_get_planet_flags(handle, sc.ptr_p_flags, np_)
            self._lib.sim_get_planet_region(handle, sc.ptr_p_region, np_)
            for i in range(np_):
                pid = sc.p_id[i]
                idx_to_pid.append(pid)
                planets.append(
                    Planet(
                        id=pid,
                        owner=sc.p_owner[i],
                        ships=sc.p_ships[i],
                        x=sc.p_x[i],
                        y=sc.p_y[i],
                        production=sc.p_prod[i],
                        radius=sc.p_radius[i],
                        flags=int(sc.p_flags[i]),
                        region=float(sc.p_region[i]),
                    )
                )

        fleets: List[Fleet] = []
        if nf > 0:
            sc.ensure_fleets(nf)
            self._lib.sim_read_fleets(
                handle,
                sc.ptr_fl_id,
                sc.ptr_fl_owner,
                sc.ptr_fl_source,
                sc.ptr_fl_tgt,
                sc.ptr_fl_start,
                sc.ptr_fl_cnt,
                sc.ptr_fl_ships,
                sc.ptr_fl_cx,
                sc.ptr_fl_cy,
                sc.ptr_fl_rad,
            )
            self._lib.sim_get_fleet_regions(handle, sc.ptr_fl_region, nf)
            if nu > 0:
                sc.ensure_units(nu)
                self._lib.sim_read_units(handle, sc.ptr_ux, sc.ptr_uy)
                self._lib.sim_read_unit_headings(handle, sc.ptr_uhx, sc.ptr_uhy)
                self._lib.sim_read_unit_slide_state(handle, sc.ptr_u_slide, sc.ptr_u_collide)
            ux = sc.ux
            uy = sc.uy
            uhx = sc.uhx
            uhy = sc.uhy
            u_slide = sc.u_slide
            u_collide = sc.u_collide
            for fi in range(nf):
                tgt_idx = sc.fl_tgt[fi]
                tgt_pid = idx_to_pid[tgt_idx] if 0 <= tgt_idx < np_ else -1
                st = sc.fl_start[fi]
                cnt = sc.fl_cnt[fi]
                units = list(map(list, zip(ux[st : st + cnt], uy[st : st + cnt]))) if cnt > 0 else []
                unit_headings = list(map(list, zip(uhx[st : st + cnt], uhy[st : st + cnt]))) if cnt > 0 else []
                fl_obj = Fleet(
                    id=sc.fl_id[fi],
                    owner=sc.fl_owner[fi],
                    ships=sc.fl_ships[fi],
                    x=sc.fl_cx[fi],
                    y=sc.fl_cy[fi],
                    source=sc.fl_source[fi],
                    target=tgt_pid,
                    radius=sc.fl_rad[fi],
                    num_units=cnt,
                    units=units,
                    unit_headings=unit_headings,
                    region=float(sc.fl_region[fi]),
                )
                if cnt > 0:
                    fl_obj._u_slide_planet = list(u_slide[st : st + cnt])
                    fl_obj._u_collide_planet = list(u_collide[st : st + cnt])
                fleets.append(fl_obj)

        from .rules import get_rules_profile

        prof = self._rules_profile if self._rules_profile is not None else get_rules_profile("g2_classic")
        self._lib.sim_get_player_teams(handle, sc.ptr_player_team, 16)
        player_teams = {0: 0}
        for pi in range(1, 16):
            tm = int(sc.player_team[pi])
            if tm != pi:
                player_teams[pi] = tm

        sim = GalconSim(
            planets,
            fleets,
            width=cfg_f64[0],
            height=cfg_f64[1],
            fleet_speed=cfg_f64[2],
            tick_dt=cfg_f64[3],
            max_ticks=cfg_i32[0],
            tick=tick,
            next_fleet_id=next_fid,
            allow_redirect=bool(cfg_i32[3]),
            physics_substeps=cfg_i32[1],
            use_cpp=use_cpp,
            rules_profile=prof,
            single_owner_end_seconds=float(self._lib.sim_get_single_owner_end_seconds(handle)),
            player_teams=player_teams,
        )
        sim.done = done
        sim._winner = winner
        sim.single_owner_seconds = float(self._lib.sim_get_single_owner_seconds(handle))
        return sim

    @property
    def tick(self) -> int:
        return int(self._read_meta()[0])

    @property
    def done(self) -> bool:
        return bool(self._read_meta()[1])

    def winner(self) -> int:
        return int(self._read_meta()[2])

    @property
    def num_planets(self) -> int:
        return int(self._read_meta()[3])

    @property
    def num_fleets(self) -> int:
        return int(self._read_meta()[4])

    @property
    def num_units(self) -> int:
        return int(self._read_meta()[5])

    @property
    def single_owner_seconds(self) -> float:
        return float(self._lib.sim_get_single_owner_seconds(self._require_handle()))


def generate_g3_map_cpp(
    mode: Union[str, int],
    seed: int,
    num_players: int,
    num_planets: int,
    centered: bool = False,
    player_teams: Optional[Sequence[int]] = None,
) -> Tuple[List["Planet"], Tuple[float, float, float, float], int, List[int]]:
    """Generate an official G3 mode map via native C++ ``sim_generate_g3_map``."""
    if not HAS_FAST_SIM_CPP or _LIB is None:
        raise RuntimeError("generate_g3_map_cpp requires compiled C++ sim_core library")
    from .g3_modes import parse_mode_name

    _, _, Planet = _get_sim_types()
    mode_id = parse_mode_name(mode)
    cap = max(_SIM_MAX_PLANETS, int(num_planets) + 8)
    out_id = (ctypes.c_int32 * cap)()
    out_owner = (ctypes.c_int32 * cap)()
    out_ships = (ctypes.c_double * cap)()
    out_x = (ctypes.c_double * cap)()
    out_y = (ctypes.c_double * cap)()
    out_prod = (ctypes.c_double * cap)()
    out_radius = (ctypes.c_double * cap)()
    out_flags = (ctypes.c_int32 * cap)()
    out_region = (ctypes.c_double * cap)()
    out_bounds = (ctypes.c_double * 4)()
    out_hill_idx = ctypes.c_int32(-1)
    out_teams = (ctypes.c_int32 * 16)()

    pt_ptr = 0
    if player_teams:
        arr = (ctypes.c_int32 * 16)(*range(16))
        for i, tm in enumerate(player_teams[:15]):
            arr[i + 1] = int(tm)
        pt_ptr = ctypes.addressof(arr)

    np_ = int(
        _LIB.sim_generate_g3_map(
            int(mode_id),
            int(seed),
            int(num_players),
            int(num_planets),
            1 if centered else 0,
            pt_ptr,
            cap,
            ctypes.addressof(out_id),
            ctypes.addressof(out_owner),
            ctypes.addressof(out_ships),
            ctypes.addressof(out_x),
            ctypes.addressof(out_y),
            ctypes.addressof(out_prod),
            ctypes.addressof(out_radius),
            ctypes.addressof(out_flags),
            ctypes.addressof(out_region),
            ctypes.addressof(out_bounds),
            ctypes.addressof(out_hill_idx),
            ctypes.addressof(out_teams),
        )
    )
    if np_ < 0:
        raise RuntimeError(f"sim_generate_g3_map failed with code {np_}")
    planets = [
        Planet(
            id=int(out_id[i]),
            owner=int(out_owner[i]),
            ships=float(out_ships[i]),
            x=float(out_x[i]),
            y=float(out_y[i]),
            production=float(out_prod[i]),
            radius=float(out_radius[i]),
            flags=int(out_flags[i]),
            region=float(out_region[i]),
        )
        for i in range(np_)
    ]
    bounds_xywh = (float(out_bounds[0]), float(out_bounds[1]), float(out_bounds[2]), float(out_bounds[3]))
    teams_list = [int(out_teams[i]) for i in range(16)]
    return planets, bounds_xywh, int(out_hill_idx.value), teams_list


class EnvCppSimHandle:
    """Persistent C++17 POD ``SimState*`` backing ``GalconEnv`` with zero per-tick unit marshalling.

    Keeps physical ship unit arrays resident in C++ across ticks while exposing scalar planet/fleet
    updates in one C ABI call and lazy per-fleet unit reads on demand (e.g. ``render()`` or tests).
    """

    __slots__ = ("_handle", "_lib")

    def __init__(self, handle: int) -> None:
        if not HAS_FAST_SIM_CPP or _LIB is None or not handle:
            raise RuntimeError("EnvCppSimHandle requires compiled C++ sim_core library and valid handle")
        self._handle: Optional[int] = int(handle)
        self._lib: ctypes.CDLL = _LIB

    def close(self) -> None:
        handle = self._handle
        if handle is not None:
            self._handle = None
            lib = self._lib
            if lib is not None:
                lib.sim_destroy(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def clone(self) -> Optional["EnvCppSimHandle"]:
        handle = self._handle
        if handle is None or self._lib is None:
            return None
        new_handle = self._lib.sim_clone(handle)
        if not new_handle:
            return None
        return EnvCppSimHandle(new_handle)

    @classmethod
    def create(
        cls,
        planets_sorted: Sequence[object],
        *,
        width: float,
        height: float,
        fleet_speed: float,
        tick_dt: float,
        physics_substeps: int,
        allow_redirect: bool,
    ) -> Optional["EnvCppSimHandle"]:
        if not HAS_FAST_SIM_CPP or _LIB is None:
            return None
        n_planets = len(planets_sorted)
        if n_planets <= 0 or n_planets > _SIM_MAX_PLANETS:
            return None
        sc = _get_scratch()
        sc.ensure_planets(n_planets)
        p_id = sc.p_id
        p_owner = sc.p_owner
        p_ships = sc.p_ships
        p_x = sc.p_x
        p_y = sc.p_y
        p_prod = sc.p_prod
        p_radius = sc.p_radius
        for i, p in enumerate(planets_sorted):
            p_id[i] = p.id
            p_owner[i] = p.owner
            p_ships[i] = p.ships
            p_x[i] = p.x
            p_y[i] = p.y
            p_prod[i] = p.production
            p_radius[i] = p.radius
        handle = _LIB.sim_create(
            n_planets,
            sc.ptr_p_id,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_p_x,
            sc.ptr_p_y,
            sc.ptr_p_prod,
            sc.ptr_p_radius,
            float(width),
            float(height),
            float(fleet_speed),
            float(tick_dt),
            1_000_000_000,
            max(1, int(physics_substeps)),
            _SHIP_RADIUS,
            _SHIP_SEP_STIFFNESS,
            _SHIP_SEP_MAX_DISP,
            _SEP_MODE_PER_SHIP_CAP,
            1 if allow_redirect else 0,
            _ANTIPODE_ESCAPE_TANGENT,
            _SHIP_TURN_RATE,
            _SHIP_TURN_MIN_SPEED_FACTOR,
        )
        if not handle:
            return None
        return cls(handle)

    def update_planets(
        self,
        planets_sorted: Sequence[object],
        *,
        fleet_speed: float,
        tick_dt: float,
        physics_substeps: int,
        clear_fleets: bool = False,
    ) -> bool:
        handle = self._handle
        if handle is None:
            return False
        n_planets = len(planets_sorted)
        if n_planets <= 0 or n_planets > _SIM_MAX_PLANETS:
            return False
        sc = _get_scratch()
        sc.ensure_planets(n_planets)
        p_id = sc.p_id
        p_owner = sc.p_owner
        p_ships = sc.p_ships
        p_x = sc.p_x
        p_y = sc.p_y
        p_prod = sc.p_prod
        p_radius = sc.p_radius
        for i, p in enumerate(planets_sorted):
            p_id[i] = p.id
            p_owner[i] = p.owner
            p_ships[i] = p.ships
            p_x[i] = p.x
            p_y[i] = p.y
            p_prod[i] = p.production
            p_radius[i] = p.radius
        rc = self._lib.sim_update_planets(
            handle,
            n_planets,
            sc.ptr_p_id,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_p_x,
            sc.ptr_p_y,
            sc.ptr_p_prod,
            sc.ptr_p_radius,
            float(fleet_speed),
            float(tick_dt),
            max(1, int(physics_substeps)),
            1 if clear_fleets else 0,
        )
        return rc == 0

    def load_fleets(
        self,
        fleets: Sequence[object],
        planet_by_id: Dict[int, object],
        id_to_idx: Dict[int, int],
    ) -> bool:
        handle = self._handle
        if handle is None:
            return False
        n_fleets = len(fleets)
        if n_fleets > _SIM_MAX_FLEETS:
            return False
        if n_fleets == 0:
            rc = self._lib.sim_load_fleets(
                handle, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            )
            return rc == 0

        unit_lists: List[List[List[float]]] = []
        heading_lists: List[List[List[float]]] = []
        total_units = 0
        for fl in fleets:
            units = fl.units
            if not units:
                units = _materialize_fleet_units_local(fl.x, fl.y, fl.num_units)
            m = len(units)
            fl.num_units = m
            headings = fl.unit_headings
            if headings is None or len(headings) != m:
                headings = _materialize_unit_headings_local(units, planet_by_id.get(fl.target))
            unit_lists.append(units)
            heading_lists.append(headings)
            total_units += m
            if total_units > _SIM_MAX_UNITS:
                return False

        sc = _get_scratch()
        sc.ensure_fleets(n_fleets)
        sc.ensure_units(max(1, total_units))
        fl_id = sc.fl_id
        fl_owner = sc.fl_owner
        fl_source = sc.fl_source
        fl_tgt = sc.fl_tgt
        fl_ships = sc.fl_ships
        fl_cx = sc.fl_cx
        fl_cy = sc.fl_cy
        fl_rad = sc.fl_rad
        fl_start = sc.fl_start
        fl_cnt = sc.fl_cnt
        ux = sc.ux
        uy = sc.uy
        uhx = sc.uhx
        uhy = sc.uhy

        pos = 0
        for fi, (fl, units, headings) in enumerate(zip(fleets, unit_lists, heading_lists)):
            m = len(units)
            fl_id[fi] = fl.id
            fl_owner[fi] = fl.owner
            fl_source[fi] = fl.source
            fl_tgt[fi] = id_to_idx.get(fl.target, -1)
            fl_ships[fi] = fl.ships
            fl_cx[fi] = fl.x
            fl_cy[fi] = fl.y
            fl_rad[fi] = fl.radius
            fl_start[fi] = pos
            fl_cnt[fi] = m
            for u, h in zip(units, headings):
                ux[pos] = u[0]
                uy[pos] = u[1]
                uhx[pos] = h[0]
                uhy[pos] = h[1]
                pos += 1

        rc = self._lib.sim_load_fleets(
            handle,
            n_fleets,
            sc.ptr_fl_id,
            sc.ptr_fl_owner,
            sc.ptr_fl_source,
            sc.ptr_fl_tgt,
            sc.ptr_fl_ships,
            sc.ptr_fl_cx,
            sc.ptr_fl_cy,
            sc.ptr_fl_rad,
            sc.ptr_fl_start,
            sc.ptr_fl_cnt,
            total_units,
            sc.ptr_ux,
            sc.ptr_uy,
            sc.ptr_uhx,
            sc.ptr_uhy,
        )
        return rc == 0

    def spawn_fleet_exact(
        self,
        owner: int,
        src_idx: int,
        dst_idx: int,
        ships_to_send: float,
        fleet_id: int,
    ) -> tuple:
        handle = self._handle
        if handle is None:
            return (-1, 0.0, 0.0, 0.0, 0)
        sc = _get_scratch()
        rc = self._lib.sim_spawn_fleet_exact(
            handle,
            owner,
            src_idx,
            dst_idx,
            ships_to_send,
            fleet_id,
            sc.ptr_spawn_cx,
            sc.ptr_spawn_cy,
            sc.ptr_spawn_rad,
            sc.ptr_spawn_nu,
        )
        return (rc, sc.spawn_cx.value, sc.spawn_cy.value, sc.spawn_rad.value, sc.spawn_nu.value)

    def set_fleet_target(self, fleet_id: int, dst_idx: int) -> bool:
        handle = self._handle
        if handle is None:
            return False
        return bool(self._lib.sim_set_fleet_target_by_id(handle, fleet_id, dst_idx))

    def step_physics_and_read(self, planets_sorted: Sequence[object], fleets: List[object]) -> List[object]:
        handle = self._handle
        if handle is None:
            raise RuntimeError("EnvCppSimHandle handle is closed")
        n_planets = len(planets_sorted)
        sc = _get_scratch()
        sc.ensure_planets(n_planets)
        n_fleets_before = len(fleets)
        if n_fleets_before > 0:
            sc.ensure_fleets(n_fleets_before)
        n_surviving = self._lib.sim_step_physics_and_read(
            handle,
            sc.ptr_p_owner,
            sc.ptr_p_ships,
            sc.ptr_fl_id,
            sc.ptr_fl_cnt,
            sc.ptr_fl_ships,
            sc.ptr_fl_cx,
            sc.ptr_fl_cy,
            sc.ptr_fl_rad,
        )

        p_owner = sc.p_owner
        p_ships = sc.p_ships
        for i, p in enumerate(planets_sorted):
            own = p_owner[i]
            p.owner = own
            p.ships = p_ships[i]
            p.neutral = (own == 0)

        if n_surviving <= 0:
            if n_fleets_before > 0:
                return []
            return fleets

        fl_id = sc.fl_id
        fl_cnt = sc.fl_cnt
        fl_ships = sc.fl_ships
        fl_cx = sc.fl_cx
        fl_cy = sc.fl_cy
        fl_rad = sc.fl_rad

        if n_surviving == n_fleets_before:
            for i in range(n_surviving):
                fl = fleets[i]
                fl.num_units = fl_cnt[i]
                fl.ships = fl_ships[i]
                fl.x = fl_cx[i]
                fl.y = fl_cy[i]
                fl.radius = fl_rad[i]
                fl._units = None
                fl._unit_headings = None
            return fleets

        surviving: List[object] = []
        j = 0
        for i in range(n_surviving):
            target_fid = fl_id[i]
            while fleets[j].id != target_fid:
                j += 1
            fl = fleets[j]
            fl.num_units = fl_cnt[i]
            fl.ships = fl_ships[i]
            fl.x = fl_cx[i]
            fl.y = fl_cy[i]
            fl.radius = fl_rad[i]
            fl._units = None
            fl._unit_headings = None
            surviving.append(fl)
            j += 1
        return surviving

    def read_fleet_units(self, fleet_id: int) -> tuple:
        handle = self._handle
        if handle is None:
            return None, None
        sc = _get_scratch()
        sc.ensure_units(_SIM_MAX_UNITS)
        cnt = self._lib.sim_read_fleet_units_by_id(
            handle,
            fleet_id,
            sc.ptr_ux,
            sc.ptr_uy,
            sc.ptr_uhx,
            sc.ptr_uhy,
            sc.u_cap,
        )
        if cnt < 0:
            return None, None
        if cnt == 0:
            return [], []
        ux = sc.ux
        uy = sc.uy
        uhx = sc.uhx
        uhy = sc.uhy
        units = list(map(list, zip(ux[:cnt], uy[:cnt])))
        headings = list(map(list, zip(uhx[:cnt], uhy[:cnt])))
        return units, headings

    def encode_obs_and_mask(
        self,
        cur_player: int,
        grid_width: int,
        grid_height: int,
        grid_max_x: float,
        grid_max_y: float,
        grid_square_size: float,
        fleet_top_k: int,
        max_expected_ships: float,
        max_expected_production: float,
        max_fleet_radius: float,
        max_expected_eta: float,
        send_ratio: float,
        min_send_ships: float,
        enable_fleet_redirection: bool,
        n_buckets: int,
        ptr_bucket_lowers: int,
        ptr_bucket_uppers: int,
        ptr_out_obs: int,
        ptr_out_mask: int,
    ) -> bool:
        handle = self._handle
        if handle is None:
            return False
        rc = self._lib.sim_encode_obs_and_mask(
            handle,
            cur_player,
            grid_width,
            grid_height,
            grid_max_x,
            grid_max_y,
            grid_square_size,
            fleet_top_k,
            max_expected_ships,
            max_expected_production,
            max_fleet_radius,
            max_expected_eta,
            send_ratio,
            min_send_ships,
            1 if enable_fleet_redirection else 0,
            n_buckets,
            ptr_bucket_lowers,
            ptr_bucket_uppers,
            ptr_out_obs,
            ptr_out_mask,
        )
        return rc == 0

    def pick_bot_action(
        self,
        cur_player: int,
        grid_width: int,
        grid_height: int,
        grid_max_x: float,
        grid_max_y: float,
        grid_square_size: float,
        send_ratio: float,
        min_send_ships: float,
        enable_fleet_redirection: bool,
        mode: int,
        rng_val: int = 0,
    ) -> int:
        handle = self._handle
        if handle is None:
            return -1
        return int(
            self._lib.sim_pick_bot_action(
                handle,
                cur_player,
                grid_width,
                grid_height,
                grid_max_x,
                grid_max_y,
                grid_square_size,
                send_ratio,
                min_send_ships,
                1 if enable_fleet_redirection else 0,
                mode,
                rng_val & 0xFFFFFFFFFFFFFFFF,
            )
        )


__all__ = [
    "COrder",
    "EnvCppSimHandle",
    "FastGalconCppSim",
    "HAS_FAST_SIM_CPP",
    "step_physics_cpp",
]
