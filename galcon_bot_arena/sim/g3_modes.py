"""Exact Python port of Galcon 3's 7 official game modes (Elim, FFA, Zap, King, Teams, Empires, Divide)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

from .g3_maps import (
    PCG,
    Bounds,
    DelaunayPoint,
    MapStyle,
    PlanetSpec,
    PlayerSpec,
    PresetConfig,
    g3_delaunay_triangulate,
    g3_empires_triangle_area,
    g3_generate_map,
    g3_hill_radius,
    g3_preset,
    g3_production_to_radius,
    g3_settle,
    go_round,
)
from .rules import G2_CLASSIC, G3_STANDARD, RulesProfile, get_rules_profile

if TYPE_CHECKING:
    from .sim import GalconSim, Planet

MODE_CLASSIC = 0
MODE_ELIM = 1
MODE_FFA = 2
MODE_ZAP = 3
MODE_KING = 4
MODE_TEAMS = 5
MODE_EMPIRES = 6
MODE_DIVIDE = 7

MODE_NAME_TO_ID: Dict[str, int] = {
    "classic": MODE_CLASSIC,
    "elim": MODE_ELIM,
    "ffa": MODE_FFA,
    "zap": MODE_ZAP,
    "king": MODE_KING,
    "teams": MODE_TEAMS,
    "empires": MODE_EMPIRES,
    "divide": MODE_DIVIDE,
}

MODE_ID_TO_NAME: Dict[int, str] = {v: k for k, v in MODE_NAME_TO_ID.items()}

FLAG_SHIELD = 1 << 10           # 1024
FLAG_NO_ENEMY_TARGET = 1 << 11  # 2048

DIVIDE_LANE_STRIDE = 1000.0
DIVIDE_HALF_GAP = 16.0
DIVIDE_DEFAULT_CLOCK = 30.0

ZAP_MIN_T = 1.0
ZAP_LASER_T = 0.25
ZAP_HILL_PROD = 200.0
ZAP_DEFAULT_CLOCK = 10.0

KING_MIN_T = 1.0
KING_DEFAULT_CLOCK = 15.0

HILL_SETTLE_RADIUS_SCALE = 1.5

EMPIRES_HOME_UNLOCK_DELAY = 15.0
EMPIRES_PRODUCTION_DELAY = 0.25

STANDOFF_WINDOW = 60

MODE_DEFAULT_TIMERS: Dict[int, float] = {
    MODE_CLASSIC: 60.0,
    MODE_ELIM: 90.0,
    MODE_FFA: 180.0,
    MODE_ZAP: 180.0,
    MODE_KING: 180.0,
    MODE_TEAMS: 180.0,
    MODE_EMPIRES: 180.0,
    MODE_DIVIDE: 120.0,
}


def parse_mode_name(mode: Union[str, int]) -> int:
    if isinstance(mode, int):
        if mode in MODE_ID_TO_NAME:
            return mode
        raise ValueError(f"Unknown game mode id: {mode!r}")
    key = str(mode).strip().lower()
    if key in MODE_NAME_TO_ID:
        return MODE_NAME_TO_ID[key]
    raise ValueError(f"Unknown game mode: {mode!r}")


def base_region(region: float) -> float:
    m = math.fmod(region, DIVIDE_LANE_STRIDE)
    return m + DIVIDE_LANE_STRIDE if m < 0.0 else m


@dataclass
class EmpiresTriangle:
    a_id: int
    b_id: int
    c_id: int
    area: float
    team: int = 0


@dataclass
class ModeView:
    game_mode: int
    mode_elapsed: float
    mode_timer: float
    mode_clock: float
    hill_idx: int
    hill_owner: int
    hill_timer: float
    divide_enabled: bool
    empires_prod_ready: bool
    n_triangles: int
    empires_area_scores: Dict[int, float]
    zap_nuked_fleets: bool
    king_nuked: bool
    zap_line_t: float
    zap_last_target_idx: int = -1
    zap_last_owner: int = 0
    standoff_revolt_fired: bool = False


@dataclass
class ModeState:
    """Mutable per-match mode engine state for all 7 official G3 modes."""

    game_mode: int = MODE_CLASSIC
    mode_elapsed: float = 0.0
    mode_timer: float = 0.0
    mode_timer_total: float = 0.0
    mode_clock: float = 0.0
    rng_hi: int = 1
    rng_lo: int = 1 ^ 0x9E3779B97F4A7C15

    # Standoff (FFA, King)
    standoff_enabled: bool = False
    standoff_t: float = 0.0
    standoff_shots: List[Tuple[Dict[int, int], float]] = field(default_factory=list)
    standoff_revolt_fired: bool = False

    # Zap
    zap_enabled: bool = False
    zap_hill_id: int = -1
    zap_owner: int = 0
    zap_t: float = 0.0
    zap_clock: float = ZAP_DEFAULT_CLOCK
    zap_line_t: float = 0.0
    zap_nuked_fleets: bool = False
    zap_last_target_id: int = -1
    zap_last_owner: int = 0

    # King
    king_enabled: bool = False
    king_hill_id: int = -1
    king_owner: int = 0
    king_t: float = 0.0
    king_clock: float = KING_DEFAULT_CLOCK
    king_nuked: bool = False

    # Empires
    empires_enabled: bool = False
    empires_prod_ready: bool = False
    empires_bases: Dict[int, bool] = field(default_factory=dict)
    empires_home_teams: Dict[int, int] = field(default_factory=dict)
    empires_base_prod: Dict[int, float] = field(default_factory=dict)
    empires_track_owner: Dict[int, int] = field(default_factory=dict)
    empires_triangles: List[EmpiresTriangle] = field(default_factory=list)
    empires_area_scores: Dict[int, float] = field(default_factory=dict)

    # Divide
    divide_enabled: bool = False
    divide_clock: float = DIVIDE_DEFAULT_CLOCK
    divide_region: float = 0.0

    def clone(self) -> "ModeState":
        return ModeState(
            game_mode=self.game_mode,
            mode_elapsed=self.mode_elapsed,
            mode_timer=self.mode_timer,
            mode_timer_total=self.mode_timer_total,
            mode_clock=self.mode_clock,
            rng_hi=self.rng_hi,
            rng_lo=self.rng_lo,
            standoff_enabled=self.standoff_enabled,
            standoff_t=self.standoff_t,
            standoff_shots=[(dict(p_own), float(tot)) for p_own, tot in self.standoff_shots],
            standoff_revolt_fired=self.standoff_revolt_fired,
            zap_enabled=self.zap_enabled,
            zap_hill_id=self.zap_hill_id,
            zap_owner=self.zap_owner,
            zap_t=self.zap_t,
            zap_clock=self.zap_clock,
            zap_line_t=self.zap_line_t,
            zap_nuked_fleets=self.zap_nuked_fleets,
            zap_last_target_id=self.zap_last_target_id,
            zap_last_owner=self.zap_last_owner,
            king_enabled=self.king_enabled,
            king_hill_id=self.king_hill_id,
            king_owner=self.king_owner,
            king_t=self.king_t,
            king_clock=self.king_clock,
            king_nuked=self.king_nuked,
            empires_enabled=self.empires_enabled,
            empires_prod_ready=self.empires_prod_ready,
            empires_bases=dict(self.empires_bases),
            empires_home_teams=dict(self.empires_home_teams),
            empires_base_prod=dict(self.empires_base_prod),
            empires_track_owner=dict(self.empires_track_owner),
            empires_triangles=[
                EmpiresTriangle(t.a_id, t.b_id, t.c_id, t.area, t.team)
                for t in self.empires_triangles
            ],
            empires_area_scores=dict(self.empires_area_scores),
            divide_enabled=self.divide_enabled,
            divide_clock=self.divide_clock,
            divide_region=self.divide_region,
        )

    @classmethod
    def init_for_sim(
        cls,
        sim: "GalconSim",
        mode: Union[str, int],
        *,
        mode_clock: float = 0.0,
        mode_timer: float = 0.0,
        rng_seed: int = 1,
        hill_idx: int = -1,
    ) -> "ModeState":
        mode_id = parse_mode_name(mode)
        st = cls(
            game_mode=mode_id,
            mode_timer_total=max(0.0, float(mode_timer)),
            mode_timer=max(0.0, float(mode_timer)),
            mode_clock=float(mode_clock),
        )
        rng = PCG(1 if rng_seed == 0 else int(rng_seed))
        st.rng_hi = rng.hi
        st.rng_lo = rng.lo

        pids_sorted = sorted(sim.planets.keys())
        if hill_idx < 0 and mode_id in (MODE_ZAP, MODE_KING):
            if mode_id == MODE_ZAP:
                for i in range(len(pids_sorted) - 1, -1, -1):
                    if sim.planets[pids_sorted[i]].production >= 199.0:
                        hill_idx = i
                        break
            else:
                hr = g3_hill_radius()
                for i in range(len(pids_sorted) - 1, -1, -1):
                    pl = sim.planets[pids_sorted[i]]
                    if pl.owner == 0 and pl.production <= 0.0 and abs(pl.radius - hr) < 1e-3:
                        hill_idx = i
                        break

        hill_pid = pids_sorted[hill_idx] if 0 <= hill_idx < len(pids_sorted) else -1

        if mode_id in (MODE_FFA, MODE_KING):
            st.standoff_enabled = True
            st.standoff_t = 0.0
            st._standoff_snapshot(sim)

        if mode_id == MODE_ZAP:
            st.zap_enabled = True
            st.zap_hill_id = hill_pid
            st.zap_clock = float(mode_clock) if mode_clock > 0.0 else ZAP_DEFAULT_CLOCK
            st.zap_owner = sim.planets[hill_pid].owner if hill_pid in sim.planets else 0

        if mode_id == MODE_KING:
            st.king_enabled = True
            st.king_hill_id = hill_pid
            st.king_clock = float(mode_clock) if mode_clock > 0.0 else KING_DEFAULT_CLOCK
            st.king_owner = sim.planets[hill_pid].owner if hill_pid in sim.planets else 0

        if mode_id == MODE_EMPIRES:
            st.empires_enabled = True
            st.empires_prod_ready = False
            pts: List[DelaunayPoint] = []
            for pid in pids_sorted:
                pl = sim.planets[pid]
                st.empires_track_owner[pid] = pl.owner
                st.empires_base_prod[pid] = pl.production
                if pl.owner > 0:
                    st.empires_bases[pid] = True
                    st.empires_home_teams[pid] = sim.team_of(pl.owner)
                    pl.flags |= FLAG_SHIELD | FLAG_NO_ENEMY_TARGET
                else:
                    st.empires_bases[pid] = False
                    st.empires_home_teams[pid] = 0
                pts.append(DelaunayPoint(id=pid, x=pl.x, y=pl.y))
            mesh = g3_delaunay_triangulate(pts)
            for tri in mesh:
                a = sim.planets[tri.a]
                b = sim.planets[tri.b]
                c = sim.planets[tri.c]
                area = go_round(g3_empires_triangle_area(a.x, a.y, b.x, b.y, c.x, c.y))
                st.empires_triangles.append(
                    EmpiresTriangle(a_id=tri.a, b_id=tri.b, c_id=tri.c, area=area, team=0)
                )

        if mode_id == MODE_DIVIDE:
            st.divide_enabled = True
            st.divide_clock = float(mode_clock) if mode_clock > 0.0 else DIVIDE_DEFAULT_CLOCK
            st.divide_region = 0.0

        return st

    def to_view(self, sim: "GalconSim") -> ModeView:
        pids_sorted = sorted(sim.planets.keys())
        pid_to_idx = {pid: i for i, pid in enumerate(pids_sorted)}
        if self.zap_enabled:
            h_idx = pid_to_idx.get(self.zap_hill_id, -1)
            h_own = self.zap_owner
            h_tmr = self.zap_t
        elif self.king_enabled:
            h_idx = pid_to_idx.get(self.king_hill_id, -1)
            h_own = self.king_owner
            h_tmr = self.king_t
        else:
            h_idx = -1
            h_own = 0
            h_tmr = 0.0
        return ModeView(
            game_mode=self.game_mode,
            mode_elapsed=self.mode_elapsed,
            mode_timer=self.mode_timer,
            mode_clock=self.mode_clock,
            hill_idx=h_idx,
            hill_owner=h_own,
            hill_timer=h_tmr,
            divide_enabled=self.divide_enabled,
            empires_prod_ready=self.empires_prod_ready,
            n_triangles=len(self.empires_triangles),
            empires_area_scores=dict(self.empires_area_scores),
            zap_nuked_fleets=self.zap_nuked_fleets,
            king_nuked=self.king_nuked,
            zap_line_t=self.zap_line_t,
            zap_last_target_idx=pid_to_idx.get(self.zap_last_target_id, -1),
            zap_last_owner=self.zap_last_owner,
            standoff_revolt_fired=self.standoff_revolt_fired,
        )

    def _load_rng(self) -> PCG:
        return PCG(self.rng_hi, self.rng_lo)

    def _save_rng(self, rng: PCG) -> None:
        self.rng_hi = rng.hi
        self.rng_lo = rng.lo

    def _standoff_snapshot(self, sim: "GalconSim") -> None:
        p_owners = {pid: pl.owner for pid, pl in sim.planets.items()}
        tot = sum(pl.ships for pl in sim.planets.values()) + sum(fl.ships for fl in sim.fleets.values())
        self.standoff_shots.append((p_owners, tot))
        if len(self.standoff_shots) > 64:
            self.standoff_shots = self.standoff_shots[-64:]

    def _tick_standoff(self, sim: "GalconSim", dt: float) -> None:
        self.standoff_revolt_fired = False
        if not self.standoff_enabled:
            return
        prev = int(math.trunc(self.standoff_t))
        self.standoff_t += dt
        cur = int(math.trunc(self.standoff_t))
        if prev == cur:
            return

        teams = set()
        for pl in sim.planets.values():
            tm = sim.team_of(pl.owner)
            if tm > 0:
                teams.add(tm)
        for fl in sim.fleets.values():
            if fl.ships > 0.0:
                tm = sim.team_of(fl.owner)
                if tm > 0:
                    teams.add(tm)
        if len(teams) <= 2:
            return

        self._standoff_snapshot(sim)
        if len(self.standoff_shots) <= STANDOFF_WINDOW:
            return
        self.standoff_shots.pop(0)
        old_owners, old_total = self.standoff_shots[0]
        new_owners, new_total = self.standoff_shots[-1]
        for pid, own in new_owners.items():
            if old_owners.get(pid) != own:
                return
        if new_total < old_total:
            return

        totals: Dict[int, float] = {}
        for pl in sim.planets.values():
            if pl.owner > 0:
                totals[pl.owner] = totals.get(pl.owner, 0.0) + pl.ships
        for fl in sim.fleets.values():
            if fl.owner > 0:
                totals[fl.owner] = totals.get(fl.owner, 0.0) + fl.ships
        best_owner = 0
        best_ships = 0.0
        for own in sorted(totals.keys()):
            if totals[own] > best_ships:
                best_ships = totals[own]
                best_owner = own
        if best_owner == 0:
            return

        targets: List[Tuple[int, int]] = []
        for pid in sorted(sim.planets.keys()):
            if sim.planets[pid].owner == best_owner:
                targets.append((0, pid))
        for fid in sim.fleets.keys():
            if sim.fleets[fid].owner == best_owner:
                targets.append((1, fid))
        if not targets:
            return

        rng = self._load_rng()
        rng.shuffle(targets)
        self._save_rng(rng)

        revolt_count = (len(targets) + 1) // 2
        for kind, tid in targets[:revolt_count]:
            if kind == 0:
                pl = sim.planets[tid]
                if pl.production > 0.0:
                    pl.owner = 0
            else:
                sim.fleets.pop(tid, None)
        self.standoff_shots.clear()
        self.standoff_revolt_fired = True

    def _calc_zap_clock(self) -> float:
        shave = (self.mode_timer / self.mode_timer_total) if self.mode_timer_total >= 1.0 else 1.0
        return max(ZAP_MIN_T, self.zap_clock * shave) - ZAP_LASER_T

    def _tick_zap(self, sim: "GalconSim", dt: float) -> None:
        if not self.zap_enabled or self.zap_hill_id not in sim.planets:
            return
        owner = sim.planets[self.zap_hill_id].owner
        if self.zap_owner != owner:
            self.zap_owner = owner
            self.zap_t = 0.0
            self.zap_nuked_fleets = False
            return
        if self.zap_owner == 0:
            return

        zc = self._calc_zap_clock()
        if self.zap_line_t > 0.0:
            self.zap_line_t -= dt
            if self.zap_line_t <= 0.0:
                self.zap_last_target_id = -1
                self.zap_last_owner = 0
        else:
            self.zap_t += dt

        if self.zap_t > zc and self.zap_line_t <= 0.0:
            self.zap_t = 0.0
            owner_team = sim.team_of(self.zap_owner)
            targets: List[int] = []
            team_totals: Dict[int, float] = {}
            for pid in sorted(sim.planets.keys()):
                if pid == self.zap_hill_id:
                    continue
                pl = sim.planets[pid]
                pt = sim.team_of(pl.owner)
                if pt != owner_team:
                    targets.append(pid)
                    team_totals[pt] = team_totals.get(pt, 0.0) + pl.ships
            if not targets:
                return
            for fl in sim.fleets.values():
                ft = sim.team_of(fl.owner)
                if ft in team_totals:
                    team_totals[ft] += fl.ships

            sorted_teams = sorted(team_totals.keys())
            total_weight = sum(team_totals[tm] for tm in sorted_teams)
            rng = self._load_rng()
            target_pid = targets[0]
            if total_weight > 0.0:
                r = rng.float64() * total_weight
                selected_team = sorted_teams[-1]
                for tm in sorted_teams:
                    r -= team_totals[tm]
                    if r <= 0.0:
                        selected_team = tm
                        break
                team_planets = [pid for pid in targets if sim.team_of(sim.planets[pid].owner) == selected_team]
                if team_planets:
                    idx = int(math.trunc(rng.float64() * float(len(team_planets))))
                    target_pid = team_planets[min(idx, len(team_planets) - 1)]
            self._save_rng(rng)

            self.zap_line_t = ZAP_LASER_T
            self.zap_last_target_id = target_pid
            self.zap_last_owner = self.zap_owner
            target_pl = sim.planets[target_pid]
            old_owner = target_pl.owner
            for fl in sim.fleets.values():
                if fl.target == target_pid and fl.owner == old_owner:
                    target_pl.ships += fl.ships
            target_pl.owner = self.zap_owner

            enemy_count = sum(
                1
                for pid, pl in sim.planets.items()
                if pid != self.zap_hill_id and sim.team_of(pl.owner) != owner_team
            )
            if enemy_count <= 1 and not self.zap_nuked_fleets:
                self.zap_nuked_fleets = True
                to_del = [
                    fid
                    for fid, fl in sim.fleets.items()
                    if sim.team_of(fl.owner) != owner_team and sim.team_of(fl.owner) != 0
                ]
                for fid in to_del:
                    del sim.fleets[fid]

    def _calc_king_clock(self) -> float:
        shave = (self.mode_timer / self.mode_timer_total) if self.mode_timer_total >= 1.0 else 1.0
        return max(KING_MIN_T, self.king_clock * shave)

    def _tick_king(self, sim: "GalconSim", dt: float) -> None:
        if not self.king_enabled or self.king_hill_id not in sim.planets:
            return
        owner = sim.planets[self.king_hill_id].owner
        if owner != self.king_owner:
            self.king_owner = owner
            self.king_t = 0.0
        if self.king_owner == 0:
            return

        hc = self._calc_king_clock()
        self.king_t += dt
        if self.king_t > hc and not self.king_nuked:
            self.king_nuked = True
            owner_team = sim.team_of(self.king_owner)
            for pl in sim.planets.values():
                pt = sim.team_of(pl.owner)
                if pt != 0 and pt != owner_team:
                    pl.owner = 0
            to_del = [fid for fid, fl in sim.fleets.items() if fl.owner != self.king_owner]
            for fid in to_del:
                del sim.fleets[fid]

    def _tick_divide(self, sim: "GalconSim", dt: float) -> None:
        if not self.divide_enabled:
            return
        self.divide_clock = max(0.0, self.divide_clock - dt)
        if self.divide_clock > 0.0:
            return
        for pl in sim.planets.values():
            if pl.region != self.divide_region and abs(base_region(pl.region) - self.divide_region) < 1e-6:
                pl.region = self.divide_region
        for fl in sim.fleets.values():
            if fl.region != self.divide_region and abs(base_region(fl.region) - self.divide_region) < 1e-6:
                fl.region = self.divide_region
        self.divide_enabled = False

    def _empires_update_triangles(self, sim: "GalconSim") -> None:
        scores: Dict[int, float] = {}
        for tri in self.empires_triangles:
            ta = sim.team_of(sim.planets[tri.a_id].owner)
            tb = sim.team_of(sim.planets[tri.b_id].owner)
            tc = sim.team_of(sim.planets[tri.c_id].owner)
            tm = ta if (ta != 0 and tb == ta and tc == ta) else 0
            tri.team = tm
            if tm > 0:
                scores[tm] = scores.get(tm, 0.0) + tri.area
        self.empires_area_scores = scores

    def _empires_update_production(self, sim: "GalconSim", force: bool) -> None:
        active = set()
        for tri in self.empires_triangles:
            if tri.team != 0:
                active.add(tri.a_id)
                active.add(tri.b_id)
                active.add(tri.c_id)
        for pid, pl in sim.planets.items():
            if self.empires_bases.get(pid, False):
                continue
            prod = self.empires_base_prod[pid] if pid in active else 0.0
            if force or pl.production != prod:
                pl.production = prod

    def _empires_best_team(self, sim: "GalconSim") -> int:
        if not self.empires_area_scores:
            return 0
        ships: Dict[int, float] = {}
        for pl in sim.planets.values():
            tm = sim.team_of(pl.owner)
            if tm > 0:
                ships[tm] = ships.get(tm, 0.0) + pl.ships
        for fl in sim.fleets.values():
            tm = sim.team_of(fl.owner)
            if tm > 0:
                ships[tm] = ships.get(tm, 0.0) + fl.ships
        best = 0
        best_score = 0.0
        best_ships = -1.0
        for tm in sorted(self.empires_area_scores.keys()):
            sc = self.empires_area_scores[tm]
            if sc <= 0.0:
                continue
            sh = ships.get(tm, 0.0)
            if (
                best == 0
                or sc > best_score
                or (sc == best_score and sh > best_ships)
                or (sc == best_score and sh == best_ships and tm < best)
            ):
                best = tm
                best_score = sc
                best_ships = sh
        if best == 0 or best_score <= 1.0:
            return 0
        return best

    def _tick_empires(self, sim: "GalconSim", dt: float) -> bool:
        if not self.empires_enabled:
            return False

        # 1. Unlock isolated empire homes after 15.0s
        if self.mode_elapsed >= EMPIRES_HOME_UNLOCK_DELAY:
            has_expansion = set()
            for pid, pl in sim.planets.items():
                if self.empires_bases.get(pid, False):
                    continue
                tm = sim.team_of(pl.owner)
                if tm > 0:
                    has_expansion.add(tm)
            for pid, is_base in self.empires_bases.items():
                if not is_base:
                    continue
                pl = sim.planets[pid]
                tm = sim.team_of(pl.owner)
                if tm <= 0 or tm in has_expansion:
                    continue
                pl.flags &= ~(FLAG_SHIELD | FLAG_NO_ENEMY_TARGET)

        # 2. Production activation after 0.25s
        if not self.empires_prod_ready and self.mode_elapsed >= EMPIRES_PRODUCTION_DELAY:
            self.empires_prod_ready = True
            self._empires_update_triangles(sim)
            self._empires_update_production(sim, force=True)

        # 3. Ownership changes
        changed = False
        for pid, pl in sim.planets.items():
            if self.empires_track_owner.get(pid) != pl.owner:
                self.empires_track_owner[pid] = pl.owner
                changed = True
        if changed:
            self._empires_update_triangles(sim)
            if self.empires_prod_ready:
                self._empires_update_production(sim, force=False)

        if self.mode_elapsed <= 1.0 and sim.tick < sim.max_ticks:
            return True

        best = self._empires_best_team(sim)

        # 4. Timeout check
        if sim.tick >= sim.max_ticks or (self.mode_timer_total > 0.0 and self.mode_timer <= 0.0):
            if best > 0:
                sim.done = True
                sim._winner = best
                return True
            return False

        # 5. Base capture instant win
        cap_winner = 0
        conflict = False
        for pid, is_base in self.empires_bases.items():
            if not is_base:
                continue
            ht = self.empires_home_teams.get(pid, 0)
            tm = sim.team_of(sim.planets[pid].owner)
            if ht == 0 or tm == 0 or tm == ht:
                continue
            if cap_winner != 0 and cap_winner != tm:
                conflict = True
            else:
                cap_winner = tm
        if not conflict and cap_winner != 0:
            sim.done = True
            sim._winner = cap_winner
            return True

        # 6. Area conquest check
        nonbase_teams = {
            sim.team_of(pl.owner)
            for pid, pl in sim.planets.items()
            if not self.empires_bases.get(pid, False)
        }
        if len(nonbase_teams) <= 1 and best > 0:
            enemy_fleets = any(
                fl.ships > 0.0 and sim.team_of(fl.owner) != best for fl in sim.fleets.values()
            )
            if not enemy_fleets:
                sim.done = True
                sim._winner = best
                return True
            sim.single_owner_seconds += dt
            if sim.single_owner_seconds >= sim.single_owner_end_seconds - 1e-9:
                sim.done = True
                sim._winner = best
                return True
        else:
            sim.single_owner_seconds = 0.0

        return True

    def step_mode(self, sim: "GalconSim", dt: float) -> bool:
        if self.game_mode == MODE_CLASSIC:
            return False
        self.mode_elapsed += dt
        if self.mode_timer > 0.0:
            self.mode_timer = max(0.0, self.mode_timer - dt)
        self._tick_standoff(sim, dt)
        self._tick_divide(sim, dt)
        self._tick_zap(sim, dt)
        self._tick_king(sim, dt)
        return self._tick_empires(sim, dt)


@dataclass
class GeneratedModeMap:
    bounds: Bounds
    planets: List[PlanetSpec]
    flags: List[int]
    regions: List[float]
    player_teams: Dict[int, int]
    hill_idx: int = -1


def generate_g3_mode_map(
    mode: Union[str, int],
    seed: int = 42,
    *,
    num_players: Optional[int] = None,
    num_planets: Optional[int] = None,
    centered: bool = False,
    player_teams: Optional[Sequence[int]] = None,
) -> GeneratedModeMap:
    """Generate an official G3 mode map matching ``g3_modes.hpp::generate_g3_mode_map`` bit-for-bit."""
    mode_id = parse_mode_name(mode)
    mname = MODE_ID_TO_NAME[mode_id]
    if mode_id == MODE_CLASSIC:
        cfg = g3_preset("elim", players=num_players if num_players and num_players > 0 else 2)
        if cfg.players > 2:
            cfg.map_style = MapStyle.ASYMMETRIC
            cfg.philgen_category = "ffa"
    else:
        cfg = g3_preset(mname, players=num_players if num_players and num_players > 0 else None)

    if num_planets is not None and int(num_planets) > 0:
        cfg.planets = int(num_planets)
    cfg.centered = True

    np_count = cfg.players
    players: List[PlayerSpec] = []
    pteams: Dict[int, int] = {}
    for i in range(np_count):
        pid = i + 1
        if player_teams is not None and i < len(player_teams):
            tm = int(player_teams[i])
        elif cfg.teams == 2:
            tm = 1 if i < np_count // 2 else 2
        else:
            tm = pid
        players.append(PlayerSpec(id=pid, team=tm))
        pteams[pid] = tm

    gmap = g3_generate_map(cfg, seed=int(seed), players=players)
    bounds = gmap.bounds
    planets = list(gmap.planets)
    rng = PCG(int(seed))

    hill_idx = -1
    if mode_id in (MODE_ZAP, MODE_KING):
        real_r = g3_hill_radius()
        hill = PlanetSpec(
            id=len(planets) + 1,
            x=bounds.x + bounds.w / 2.0,
            y=bounds.y + bounds.h / 2.0,
            production=ZAP_HILL_PROD if mode_id == MODE_ZAP else 0.0,
            ships=go_round(rng.float64() * 50.0) if mode_id == MODE_ZAP else 0.0,
            owner=0,
            radius=real_r * HILL_SETTLE_RADIUS_SCALE,
        )
        hill_idx = len(planets)
        planets.append(hill)
        if not cfg.skip_settle:
            g3_settle(planets, bounds, rng)
        planets[hill_idx].radius = real_r

    n_pl = len(planets)
    flags = [0] * n_pl
    regions = [0.0] * n_pl

    if mode_id == MODE_EMPIRES:
        for i in range(n_pl):
            if planets[i].owner > 0:
                flags[i] |= FLAG_SHIELD | FLAG_NO_ENEMY_TARGET

    if mode_id == MODE_DIVIDE:
        owners_list: List[int] = []
        sum_x: Dict[int, float] = {}
        cnt_o: Dict[int, int] = {}
        for p in planets:
            if p.owner <= 0:
                continue
            if p.owner not in cnt_o:
                owners_list.append(p.owner)
                sum_x[p.owner] = 0.0
                cnt_o[p.owner] = 0
            sum_x[p.owner] += p.x
            cnt_o[p.owner] += 1
        if len(owners_list) == 2 and cnt_o[owners_list[0]] == cnt_o[owners_list[1]]:
            owners_list.sort()
            left, right = owners_list[0], owners_list[1]
            if sum_x[right] < sum_x[left]:
                left, right = right, left
            cx = bounds.x + bounds.w / 2.0
            cy = bounds.y + bounds.h / 2.0

            ids = sorted(range(n_pl), key=lambda i: planets[i].id)
            cands: List[Tuple[float, int, int, int, int]] = []
            for ii in range(len(ids)):
                for jj in range(ii + 1, len(ids)):
                    ia, ib = ids[ii], ids[jj]
                    oa, ob = planets[ia].owner, planets[ib].owner
                    if oa == 0 or ob == 0:
                        match = oa == ob
                    else:
                        match = (oa == left and ob == right) or (oa == right and ob == left)
                    if not match:
                        continue
                    cost = math.hypot(planets[ia].x + planets[ib].x - 2.0 * cx, planets[ia].y + planets[ib].y - 2.0 * cy)
                    cands.append((cost, planets[ia].id, planets[ib].id, ia, ib))
            cands.sort(key=lambda t: (t[0], t[1], t[2]))

            used = [False] * n_pl
            pairs: List[Tuple[int, int]] = []
            for _, _, _, ia, ib in cands:
                if used[ia] or used[ib]:
                    continue
                used[ia] = used[ib] = True
                if planets[ib].owner == left or (planets[ia].owner == 0 and planets[ib].x < planets[ia].x):
                    ia, ib = ib, ia
                pairs.append((ia, ib))
            prizes = [i for i in ids if not used[i]]

            gap = DIVIDE_HALF_GAP
            for pi in prizes:
                gap = max(gap, DIVIDE_HALF_GAP + planets[pi].radius)

            sources: List[PlanetSpec] = []
            for ia, _ in pairs:
                sp = PlanetSpec(
                    id=planets[ia].id,
                    x=planets[ia].x,
                    y=planets[ia].y,
                    production=planets[ia].production,
                    ships=planets[ia].ships,
                    owner=planets[ia].owner,
                    radius=planets[ia].radius,
                    team=planets[ia].team,
                )
                if sp.x > cx:
                    sp.x = 2.0 * cx - sp.x
                    sp.y = 2.0 * cy - sp.y
                sources.append(sp)
            left_bounds = Bounds(bounds.x - gap, bounds.y, bounds.w / 2.0, bounds.h)
            g3_settle(sources, left_bounds, rng)

            for k, (ia, ib) in enumerate(pairs):
                s = sources[k]
                planets[ia].x = s.x
                planets[ia].y = s.y
                planets[ia].production = s.production
                planets[ia].ships = s.ships
                regions[ia] = DIVIDE_LANE_STRIDE

                planets[ib].x = 2.0 * cx - s.x
                planets[ib].y = 2.0 * cy - s.y
                if planets[ib].owner == 0:
                    planets[ib].production = s.production
                    planets[ib].ships = s.ships
                    planets[ib].radius = s.radius
                regions[ib] = 2.0 * DIVIDE_LANE_STRIDE
            for pi in prizes:
                planets[pi].x = cx
                planets[pi].y = cy
                regions[pi] = 0.0

    if not centered:
        ox = bounds.w / 2.0
        oy = bounds.h / 2.0
        for pl in planets:
            pl.x += ox
            pl.y += oy
        bounds = Bounds(0.0, 0.0, bounds.w, bounds.h)

    for i, pl in enumerate(planets):
        pl.id = i + 1

    return GeneratedModeMap(
        bounds=bounds,
        planets=planets,
        flags=flags,
        regions=regions,
        player_teams=pteams,
        hill_idx=hill_idx,
    )


def create_g3_match(
    mode: Union[str, int] = "elim",
    seed: int = 42,
    *,
    players: Optional[int] = None,
    planets: Optional[int] = None,
    centered: bool = False,
    player_teams: Optional[Sequence[int]] = None,
    rules_profile: Union[str, RulesProfile] = G3_STANDARD,
    tick_dt: Optional[float] = None,
    physics_substeps: Optional[int] = None,
    max_ticks: Optional[int] = None,
    mode_clock: float = 0.0,
    single_owner_end_seconds: Optional[float] = None,
    use_cpp: Optional[bool] = None,
) -> "GalconSim":
    """Construct a ready-to-play ``GalconSim`` for any of the 7 official G3 modes."""
    from .sim import GalconSim, Planet

    prof = get_rules_profile(rules_profile)
    mode_id = parse_mode_name(mode)
    gmap = generate_g3_mode_map(
        mode_id,
        seed=int(seed),
        num_players=players,
        num_planets=planets,
        centered=centered,
        player_teams=player_teams,
    )
    dt = float(tick_dt) if tick_dt is not None else prof.tick_dt
    sub = int(physics_substeps) if physics_substeps is not None else prof.physics_substeps
    default_timer = MODE_DEFAULT_TIMERS.get(mode_id, 180.0)
    mt = int(max_ticks) if max_ticks is not None else int(round(default_timer / dt))
    num_pl_players = max(len(gmap.player_teams), 2)
    if single_owner_end_seconds is not None:
        so_end = float(single_owner_end_seconds)
    else:
        so_end = 3.0 if num_pl_players <= 2 else 30.0

    sim_planets = [
        Planet(
            id=p.id,
            owner=p.owner,
            ships=p.ships,
            x=p.x,
            y=p.y,
            production=p.production,
            radius=p.radius,
            flags=gmap.flags[i],
            region=gmap.regions[i],
        )
        for i, p in enumerate(gmap.planets)
    ]
    sim = GalconSim(
        sim_planets,
        width=gmap.bounds.w,
        height=gmap.bounds.h,
        fleet_speed=prof.fleet_speed,
        tick_dt=dt,
        max_ticks=mt,
        physics_substeps=sub,
        use_cpp=use_cpp,
        rules_profile=prof,
        single_owner_end_seconds=so_end,
        player_teams=gmap.player_teams,
    )
    sim.set_game_mode(
        mode_id,
        mode_clock=mode_clock,
        mode_timer=float(mt) * dt,
        rng_seed=int(seed) if int(seed) != 0 else 1,
        hill_idx=gmap.hill_idx,
    )
    return sim
