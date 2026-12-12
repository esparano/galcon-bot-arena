#pragma once
// C++17 20 Hz Galcon forward-rollout simulator & lookahead heuristic
// for AClaybrook's Gen 8.5 / Gen 8.6 Search v3 and Search v4 (MCTS).
//
// Links directly against the ground-truth `galcon_bot_arena/sim/sim_core.cpp`
// C ABI (`SimState*`, `sim_create`, `sim_load_fleets`, `sim_clone`,
// `sim_copy_into`, `sim_send_order`, `sim_redir_order`, `sim_step_ticks`,
// `sim_eval_heuristic`) so C++17 rollouts execute the exact same 20 Hz
// physics, spawning, separation, heading turn-rate, obstacle pushout,
// single-owner countdown, and heuristic as `GalconSim`.

#include "gen8_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

// Forward declarations matching `galcon_bot_arena/sim/sim_core.cpp` C ABI.
struct SimState;

struct SimStateView {
    int32_t tick;
    int32_t max_ticks;
    int32_t done;
    int32_t winner;
    int32_t n_planets;
    int32_t n_fleets;
    double tick_dt;
    double fleet_speed;
    double prod_divisor;
    const int32_t* p_id;
    const int32_t* p_owner;
    const double* p_ships;
    const double* p_x;
    const double* p_y;
    const double* p_prod;
    const double* p_radius;
    const int32_t* fl_target_idx;
    const int32_t* fl_owner;
    const double* fl_ships;
    const double* fl_cx;
    const double* fl_cy;
};

extern "C" {
SimState* sim_create(
    int32_t n_planets,
    const int32_t* p_id,
    const int32_t* p_owner,
    const double* p_ships,
    const double* p_x,
    const double* p_y,
    const double* p_prod,
    const double* p_radius,
    double width,
    double height,
    double fleet_speed,
    double tick_dt,
    int32_t max_ticks,
    int32_t substeps,
    double ship_radius,
    double sep_stiffness,
    double max_sep_push,
    int32_t sep_mode,
    int32_t allow_redirect,
    double obstacle_escape_eps,
    double turn_rate,
    double turn_min_speed_factor
);
void sim_set_meta(SimState* st, int32_t tick, int32_t next_fleet_id, int32_t done, int32_t winner);
void sim_set_single_owner_seconds(SimState* st, double seconds);
int32_t sim_load_fleets(
    SimState* st,
    int32_t n_fleets,
    const int32_t* fl_id,
    const int32_t* fl_owner,
    const int32_t* fl_source_id,
    const int32_t* fl_target_idx,
    const double* fl_ships,
    const double* fl_cx,
    const double* fl_cy,
    const double* fl_radius,
    const int32_t* fl_unit_start,
    const int32_t* fl_unit_count,
    int32_t n_units,
    const double* ux,
    const double* uy,
    const double* uhx,
    const double* uhy
);
void sim_destroy(SimState* st);
SimState* sim_clone(const SimState* src);
void sim_copy_into(const SimState* src, SimState* dst);
int32_t sim_send_order(SimState* st, int32_t player, int32_t src_id, int32_t dst_id, int32_t percent);
void sim_redir_order(SimState* st, int32_t player, int32_t fleet_id, int32_t dst_id);
int32_t sim_step_ticks(SimState* st, int32_t n_ticks);
void sim_get_meta(const SimState* st, int32_t* out_meta);
void sim_get_state_view(const SimState* st, SimStateView* out);
void sim_read_fleets(
    const SimState* st,
    int32_t* out_id,
    int32_t* out_owner,
    int32_t* out_source_id,
    int32_t* out_target_idx,
    int32_t* out_unit_start,
    int32_t* out_unit_count,
    double* out_ships,
    double* out_cx,
    double* out_cy,
    double* out_radius
);
double sim_eval_heuristic(const SimState* st, int32_t player, int32_t horizon);
} // extern "C"

namespace gen8 {

struct SimUnitInput {
    double x;
    double y;
    double hx;
    double hy;
};

struct RolloutSim {
    static constexpr double kPi = 3.14159265358979323846;
    static constexpr double kGoldenAngle = 2.399963229728653;
    static constexpr double kSpawnSpiralStep = 0.05;
    static constexpr double kEpsDist2 = 1e-12;
    static constexpr double kSepStiff = 1.0;
    static constexpr double kMaxSepPush = 6.0;
    static constexpr int32_t kSepModePerShipCap = 1;
    static constexpr double kObstacleEscapeEps = 0.0;
    static constexpr double kTurnRate = kPi * 40.0 / 32.0;
    static constexpr double kTurnMinSpeedFactor = 1.0;
    static constexpr int kSimMaxFleets = 512;
    static constexpr int kSimMaxUnits = 4096;

    double width = 542.0;
    double height = 361.0;
    double fleet_speed = 40.0;
    double tick_dt = 0.25;
    int max_ticks = 240;
    int substeps = 5;
    int tick = 0;
    int next_fleet_id = 10000;
    bool allow_redirect = true;
    bool done = false;
    int winner = 0;

    std::vector<PlanetInput> planets; // sorted by planet id, synced with st_

private:
    SimState* st_ = nullptr;

    void release() {
        if (st_) {
            sim_destroy(st_);
            st_ = nullptr;
        }
    }

    void sync_from_core() {
        if (!st_) return;
        SimStateView view{};
        sim_get_state_view(st_, &view);
        tick = view.tick;
        done = (view.done != 0);
        winner = view.winner;
        const int np = view.n_planets;
        planets.resize(np);
        for (int i = 0; i < np; ++i) {
            planets[i] = {
                view.p_id[i],
                view.p_owner[i],
                view.p_ships[i],
                view.p_x[i],
                view.p_y[i],
                view.p_prod[i],
                view.p_radius[i],
            };
        }
    }

public:
    RolloutSim() = default;

    ~RolloutSim() {
        release();
    }

    // Free underlying SimState immediately (zero CPU cost vs freeing at tree teardown).
    void release_state() {
        release();
        planets.clear();
        planets.shrink_to_fit();
    }

    RolloutSim(const RolloutSim& other)
        : width(other.width),
          height(other.height),
          fleet_speed(other.fleet_speed),
          tick_dt(other.tick_dt),
          max_ticks(other.max_ticks),
          substeps(other.substeps),
          tick(other.tick),
          next_fleet_id(other.next_fleet_id),
          allow_redirect(other.allow_redirect),
          done(other.done),
          winner(other.winner),
          planets(other.planets),
          st_(other.st_ ? sim_clone(other.st_) : nullptr) {}

    RolloutSim& operator=(const RolloutSim& other) {
        if (this == &other) return *this;
        width = other.width;
        height = other.height;
        fleet_speed = other.fleet_speed;
        tick_dt = other.tick_dt;
        max_ticks = other.max_ticks;
        substeps = other.substeps;
        tick = other.tick;
        next_fleet_id = other.next_fleet_id;
        allow_redirect = other.allow_redirect;
        done = other.done;
        winner = other.winner;
        planets = other.planets;
        if (st_ && other.st_) {
            sim_copy_into(other.st_, st_);
        } else {
            release();
            if (other.st_) st_ = sim_clone(other.st_);
        }
        return *this;
    }

    RolloutSim(RolloutSim&& other) noexcept
        : width(other.width),
          height(other.height),
          fleet_speed(other.fleet_speed),
          tick_dt(other.tick_dt),
          max_ticks(other.max_ticks),
          substeps(other.substeps),
          tick(other.tick),
          next_fleet_id(other.next_fleet_id),
          allow_redirect(other.allow_redirect),
          done(other.done),
          winner(other.winner),
          planets(std::move(other.planets)),
          st_(other.st_) {
        other.st_ = nullptr;
    }

    RolloutSim& operator=(RolloutSim&& other) noexcept {
        if (this == &other) return *this;
        release();
        width = other.width;
        height = other.height;
        fleet_speed = other.fleet_speed;
        tick_dt = other.tick_dt;
        max_ticks = other.max_ticks;
        substeps = other.substeps;
        tick = other.tick;
        next_fleet_id = other.next_fleet_id;
        allow_redirect = other.allow_redirect;
        done = other.done;
        winner = other.winner;
        planets = std::move(other.planets);
        st_ = other.st_;
        other.st_ = nullptr;
        return *this;
    }

    int find_planet_idx(int32_t pid) const {
        for (int i = 0; i < static_cast<int>(planets.size()); ++i) {
            if (planets[i].id == pid) return i;
        }
        return -1;
    }

    void init_from_inputs(
        const PlanetInput* pl_in, int n_planets,
        const FleetInput* fl_in, int n_fleets,
        const int32_t* fl_unit_counts, // optional: nullptr to synthesize units
        const SimUnitInput* units_flat, // optional
        double w, double h, double speed, int cur_tick, double dt, int max_t,
        bool allow_redir, int next_fid = 0, double single_owner_seconds = 0.0
    ) {
        release();

        width = w;
        height = h;
        fleet_speed = speed;
        tick = cur_tick;
        tick_dt = dt;
        max_ticks = max_t;
        allow_redirect = allow_redir;
        done = false;
        winner = 0;

        planets.assign(pl_in, pl_in + n_planets);
        std::sort(planets.begin(), planets.end(), [](const PlanetInput& a, const PlanetInput& b) {
            return a.id < b.id;
        });

        const int np = static_cast<int>(planets.size());
        std::vector<int32_t> p_id(np), p_owner(np);
        std::vector<double> p_ships(np), p_x(np), p_y(np), p_prod(np), p_radius(np);
        for (int i = 0; i < np; ++i) {
            p_id[i] = planets[i].id;
            p_owner[i] = planets[i].owner;
            p_ships[i] = planets[i].ships;
            p_x[i] = planets[i].x;
            p_y[i] = planets[i].y;
            p_prod[i] = planets[i].prod;
            p_radius[i] = planets[i].radius;
        }

        st_ = sim_create(
            np,
            p_id.data(), p_owner.data(), p_ships.data(),
            p_x.data(), p_y.data(), p_prod.data(), p_radius.data(),
            width, height, fleet_speed, tick_dt, max_ticks, substeps,
            kShipRadius, kSepStiff, kMaxSepPush, kSepModePerShipCap,
            allow_redirect ? 1 : 0, kObstacleEscapeEps, kTurnRate, kTurnMinSpeedFactor
        );
        if (!st_) return;

        int max_fid = 999;
        for (int i = 0; i < n_fleets; ++i) {
            if (fl_in[i].id > max_fid) max_fid = fl_in[i].id;
        }
        next_fleet_id = (next_fid > max_fid) ? next_fid : (max_fid + 1);
        sim_set_meta(st_, tick, next_fleet_id, 0, 0);
        sim_set_single_owner_seconds(st_, single_owner_seconds);

        if (n_fleets > 0) {
            std::vector<int32_t> fl_id, fl_owner, fl_source, fl_tgt, fl_start, fl_cnt;
            std::vector<double> fl_ships, fl_cx, fl_cy, fl_rad;
            std::vector<double> ux, uy, uhx, uhy;
            fl_id.reserve(n_fleets);
            fl_owner.reserve(n_fleets);
            fl_source.reserve(n_fleets);
            fl_tgt.reserve(n_fleets);
            fl_start.reserve(n_fleets);
            fl_cnt.reserve(n_fleets);
            fl_ships.reserve(n_fleets);
            fl_cx.reserve(n_fleets);
            fl_cy.reserve(n_fleets);
            fl_rad.reserve(n_fleets);

            int u_cursor = 0;
            for (int i = 0; i < n_fleets; ++i) {
                const auto& fi = fl_in[i];
                const int ti = find_planet_idx(fi.target_id);
                const int ucnt = fl_unit_counts ? fl_unit_counts[i] : 0;
                if (ti < 0 || fi.ships <= 0.0) {
                    u_cursor += ucnt;
                    continue;
                }
                if (static_cast<int>(fl_id.size()) >= kSimMaxFleets) {
                    u_cursor += ucnt;
                    continue;
                }
                const int start = static_cast<int>(ux.size());
                int count = 0;
                if (fl_unit_counts && units_flat && ucnt > 0) {
                    if (start + ucnt > kSimMaxUnits) {
                        u_cursor += ucnt;
                        continue;
                    }
                    count = ucnt;
                    for (int u = 0; u < ucnt; ++u) {
                        ux.push_back(units_flat[u_cursor + u].x);
                        uy.push_back(units_flat[u_cursor + u].y);
                        uhx.push_back(units_flat[u_cursor + u].hx);
                        uhy.push_back(units_flat[u_cursor + u].hy);
                    }
                    u_cursor += ucnt;
                } else {
                    // Fallback unit materialization matching `fast_sim_cpp.py:_materialize_fleet_units_local`
                    int parts = std::max(1, static_cast<int>(std::floor(std::min(fi.ships, std::sqrt(17.0 * fi.ships)))));
                    if (start + parts > kSimMaxUnits) {
                        parts = std::max(0, kSimMaxUnits - start);
                    }
                    if (parts <= 0) continue;
                    count = parts;
                    const double tx = planets[ti].x;
                    const double ty = planets[ti].y;
                    for (int j = 0; j < parts; ++j) {
                        double xj = fi.x;
                        double yj = fi.y;
                        if (parts > 1) {
                            const double rj = kSpawnSpiralStep * std::sqrt(static_cast<double>(j));
                            const double ang = kGoldenAngle * static_cast<double>(j);
                            xj = fi.x + rj * std::cos(ang);
                            yj = fi.y + rj * std::sin(ang);
                        }
                        const double dx = tx - xj;
                        const double dy = ty - yj;
                        const double d2 = dx * dx + dy * dy;
                        double hxj = 1.0, hyj = 0.0;
                        if (d2 > kEpsDist2) {
                            const double d = std::sqrt(d2);
                            hxj = dx / d;
                            hyj = dy / d;
                        }
                        ux.push_back(xj);
                        uy.push_back(yj);
                        uhx.push_back(hxj);
                        uhy.push_back(hyj);
                    }
                }
                fl_id.push_back(fi.id);
                fl_owner.push_back(fi.owner);
                fl_source.push_back(fi.source_id);
                fl_tgt.push_back(ti);
                fl_ships.push_back(fi.ships);
                fl_cx.push_back(fi.x);
                fl_cy.push_back(fi.y);
                fl_rad.push_back(fi.radius);
                fl_start.push_back(start);
                fl_cnt.push_back(count);
            }

            if (!fl_id.empty()) {
                sim_load_fleets(
                    st_,
                    static_cast<int32_t>(fl_id.size()),
                    fl_id.data(), fl_owner.data(), fl_source.data(), fl_tgt.data(),
                    fl_ships.data(), fl_cx.data(), fl_cy.data(), fl_rad.data(),
                    fl_start.data(), fl_cnt.data(),
                    static_cast<int32_t>(ux.size()),
                    ux.data(), uy.data(), uhx.data(), uhy.data()
                );
            }
        }
        sync_from_core();
    }

    void apply_send(int player, int32_t src_id, int32_t dst_id, int pct_in) {
        if (!st_ || done) return;
        sim_send_order(st_, player, src_id, dst_id, pct_in);
    }

    void apply_orders(int player, const std::vector<OrderOut>& orders) {
        if (!st_ || done) return;
        for (const auto& o : orders) {
            if (o.kind == 1) {
                sim_send_order(st_, player, o.src_id, o.dst_id, o.percent);
            } else if (o.kind == 2 && allow_redirect) {
                sim_redir_order(st_, player, o.src_id, o.dst_id);
            }
        }
        sync_from_core();
    }

    void step_one_tick() {
        if (!st_ || done) return;
        // Step 1 tick at a time so `fl_spu` is recomputed each tick identically to `GalconSim.step()`.
        sim_step_ticks(st_, 1);
        sync_from_core();
    }

    // Export current fleets to FleetInput vector for feature extraction
    void to_fleet_inputs(std::vector<FleetInput>& out) const {
        out.clear();
        if (!st_) return;
        int32_t meta[7] = {};
        sim_get_meta(st_, meta);
        const int nf = meta[4];
        if (nf <= 0) return;

        int32_t fl_id[kSimMaxFleets];
        int32_t fl_owner[kSimMaxFleets];
        int32_t fl_source[kSimMaxFleets];
        int32_t fl_tgt[kSimMaxFleets];
        int32_t fl_ustart[kSimMaxFleets];
        int32_t fl_ucnt[kSimMaxFleets];
        double fl_ships[kSimMaxFleets];
        double fl_cx[kSimMaxFleets];
        double fl_cy[kSimMaxFleets];
        double fl_rad[kSimMaxFleets];

        sim_read_fleets(
            st_,
            fl_id, fl_owner, fl_source, fl_tgt, fl_ustart, fl_ucnt,
            fl_ships, fl_cx, fl_cy, fl_rad
        );
        const int np = static_cast<int>(planets.size());
        out.resize(nf);
        for (int i = 0; i < nf; ++i) {
            const int tidx = fl_tgt[i];
            const int32_t tid = (tidx >= 0 && tidx < np) ? planets[tidx].id : -1;
            out[i] = {fl_id[i], fl_owner[i], fl_ships[i], fl_cx[i], fl_cy[i], fl_source[i], tid, fl_rad[i]};
        }
    }

    // Direct call to `galcon_bot_arena/sim/sim_core.cpp:sim_eval_heuristic`
    double eval_heuristic(int player, int horizon = 24) const {
        if (!st_) return 0.0;
        return sim_eval_heuristic(st_, player, horizon);
    }
};

} // namespace gen8
