#pragma once
// Standalone C++17 20 Hz Galcon forward-rollout simulator & lookahead heuristic
// for AClaybrook's Gen 8.5 Lean v3 Search v3_clean (`GalconGen8SearchAgent`).
//
// Zero external dependencies. Matches GalconSim 20 Hz (5 substeps/tick) physics:
//   - Production growth (prod / 50 * sub_dt)
//   - Exact send rounding: min(ships, floor(ships * pct / 100 + 0.5))
//   - Physical ship count: floor(min(ships, sqrt(17 * ships), avail * ships / total_planet_ships))
//   - Heading turn rate limit (pi*40/32 rad/s), touch-to-land combat, obstacle pushout,
//     and same-(owner,target) Gauss-Seidel separation
//   - Exact `sim_eval_heuristic` (0.45*ship + 0.90*fut_ship + 0.50*prod + 1.10*fut_prod, tanh)

#include "gen8_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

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
    static constexpr double kTieEps = 1e-9;
    static constexpr double kArrivalEps = 1e-9;
    static constexpr double kSepDist = 12.5;
    static constexpr double kSepStiff = 1.0;
    static constexpr double kMaxSepPush = 6.0;
    static constexpr double kTurnRate = kPi * 40.0 / 32.0;
    static constexpr int kItemsMax = 4096;
    static constexpr int kItemsReserved = 16;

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

    std::vector<PlanetInput> planets; // sorted by planet id
    struct SimFleet {
        int32_t id;
        int32_t owner;
        int32_t source_id;
        int32_t target_idx;
        double ships;
        double spu;
        double cx;
        double cy;
        double radius;
        std::vector<double> ux, uy, uhx, uhy;
    };
    std::vector<SimFleet> fleets;

    static inline double hash_u01(uint32_t seed) {
        uint32_t x = seed;
        x ^= (x >> 16);
        x *= 0x7FEB352Du;
        x ^= (x >> 15);
        x *= 0x846CA68Bu;
        x ^= (x >> 16);
        return static_cast<double>(x) / 4294967296.0;
    }

    static inline int physical_ship_count(double ships, double total_planet_ships, int item_count) {
        if (ships < 1.0 - kTieEps) return 0;
        int avail = kItemsMax - item_count - kItemsReserved;
        if (avail < 0) avail = 0;
        avail /= 2;
        double parts = std::floor(ships);
        double sq = std::sqrt(17.0 * ships);
        if (sq < parts) parts = sq;
        parts = std::floor(parts);
        if (total_planet_ships > 0.0) {
            double ac = (static_cast<double>(avail) * ships) / total_planet_ships;
            if (ac < parts) parts = ac;
            parts = std::floor(parts);
        }
        int p = static_cast<int>(parts);
        return p < 1 ? 1 : p;
    }

    int find_planet_idx(int32_t pid) const {
        for (int i = 0; i < static_cast<int>(planets.size()); ++i) {
            if (planets[i].id == pid) return i;
        }
        return -1;
    }

    int item_count() const {
        int u = 0;
        for (const auto& f : fleets) u += static_cast<int>(f.ux.size());
        return 3 + static_cast<int>(planets.size()) + static_cast<int>(fleets.size()) + u;
    }

    void init_from_inputs(
        const PlanetInput* pl_in, int n_planets,
        const FleetInput* fl_in, int n_fleets,
        const int32_t* fl_unit_counts, // optional: nullptr to synthesize units
        const SimUnitInput* units_flat, // optional
        double w, double h, double speed, int cur_tick, double dt, int max_t,
        bool allow_redir, int next_fid = 0
    ) {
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
        std::sort(planets.begin(), planets.end(), [](const PlanetInput& a, const PlanetInput& b) { return a.id < b.id; });

        fleets.clear();
        fleets.reserve(n_fleets);
        int max_fid = 999;
        int u_cursor = 0;
        for (int i = 0; i < n_fleets; ++i) {
            const auto& fi = fl_in[i];
            if (fi.id > max_fid) max_fid = fi.id;
            int ti = find_planet_idx(fi.target_id);
            int ucnt = fl_unit_counts ? fl_unit_counts[i] : 0;
            if (ti < 0 || fi.ships <= 0.0) {
                u_cursor += ucnt;
                continue;
            }
            SimFleet sf;
            sf.id = fi.id;
            sf.owner = fi.owner;
            sf.source_id = fi.source_id;
            sf.target_idx = ti;
            sf.ships = fi.ships;
            sf.cx = fi.x;
            sf.cy = fi.y;
            sf.radius = fi.radius;
            if (fl_unit_counts && units_flat && ucnt > 0) {
                sf.spu = fi.ships / static_cast<double>(ucnt);
                sf.ux.resize(ucnt);
                sf.uy.resize(ucnt);
                sf.uhx.resize(ucnt);
                sf.uhy.resize(ucnt);
                for (int u = 0; u < ucnt; ++u) {
                    sf.ux[u] = units_flat[u_cursor + u].x;
                    sf.uy[u] = units_flat[u_cursor + u].y;
                    sf.uhx[u] = units_flat[u_cursor + u].hx;
                    sf.uhy[u] = units_flat[u_cursor + u].hy;
                }
                u_cursor += ucnt;
            } else {
                // Synthesize compact deterministic unit disc matching (cx, cy, radius)
                int parts = std::max(1, static_cast<int>(std::floor(std::min(fi.ships, std::sqrt(17.0 * fi.ships)))));
                sf.spu = fi.ships / static_cast<double>(parts);
                sf.ux.resize(parts);
                sf.uy.resize(parts);
                sf.uhx.resize(parts);
                sf.uhy.resize(parts);
                double dx = planets[ti].x - fi.x;
                double dy = planets[ti].y - fi.y;
                double d = std::sqrt(dx * dx + dy * dy);
                double hx0 = (d > 1e-6) ? (dx / d) : 1.0;
                double hy0 = (d > 1e-6) ? (dy / d) : 0.0;
                double disc_r = (parts > 1 && fi.radius > 0.0) ? fi.radius : 0.0;
                double base_ang = 2.0 * kPi * hash_u01(static_cast<uint32_t>(fi.id) * 1000003u);
                for (int j = 0; j < parts; ++j) {
                    double r = (parts > 1) ? (disc_r * std::sqrt((static_cast<double>(j) + 0.5) / static_cast<double>(parts))) : 0.0;
                    double ang = base_ang + kGoldenAngle * static_cast<double>(j);
                    sf.ux[j] = fi.x + r * std::cos(ang);
                    sf.uy[j] = fi.y + r * std::sin(ang);
                    sf.uhx[j] = hx0;
                    sf.uhy[j] = hy0;
                }
            }
            fleets.push_back(std::move(sf));
        }
        next_fleet_id = (next_fid > max_fid) ? next_fid : (max_fid + 1);
    }

    void apply_send(int player, int32_t src_id, int32_t dst_id, int pct_in) {
        if (src_id == dst_id) return;
        int si = find_planet_idx(src_id);
        int di = find_planet_idx(dst_id);
        if (si < 0 || di < 0 || planets[si].owner != player) return;
        if (planets[si].ships < 1.0 - kTieEps) return;
        int pct = std::max(1, std::min(100, pct_in));
        double rounded = std::floor(planets[si].ships * (static_cast<double>(pct) / 100.0) + 0.5);
        double send_ships = std::min(planets[si].ships, rounded);
        if (send_ships < 1.0 - kTieEps) return;

        double tot_pl_ships = 0.0;
        for (const auto& p : planets) if (p.ships > 0.0) tot_pl_ships += p.ships;
        int parts = physical_ship_count(send_ships, tot_pl_ships, item_count());
        if (parts <= 0) return;

        planets[si].ships = std::max(0.0, planets[si].ships - send_ships);

        double dx = planets[di].x - planets[si].x;
        double dy = planets[di].y - planets[si].y;
        double raw_d = std::sqrt(dx * dx + dy * dy);
        double hx0 = (raw_d > 1e-6) ? (dx / raw_d) : 1.0;
        double hy0 = (raw_d > 1e-6) ? (dy / raw_d) : 0.0;

        SimFleet sf;
        sf.id = next_fleet_id++;
        sf.owner = player;
        sf.source_id = src_id;
        sf.target_idx = di;
        sf.ships = send_ships;
        sf.spu = send_ships / static_cast<double>(parts);
        sf.ux.resize(parts);
        sf.uy.resize(parts);
        sf.uhx.resize(parts);
        sf.uhy.resize(parts);

        if (parts == 1) {
            double sr = planets[si].radius + kShipRadius;
            sf.ux[0] = planets[si].x + hx0 * sr;
            sf.uy[0] = planets[si].y + hy0 * sr;
            sf.uhx[0] = hx0;
            sf.uhy[0] = hy0;
            sf.cx = sf.ux[0];
            sf.cy = sf.uy[0];
            sf.radius = 0.0;
        } else {
            double lx = planets[si].x + hx0 * planets[si].radius;
            double ly = planets[si].y + hy0 * planets[si].radius;
            double tx = planets[di].x, ty = planets[di].y;
            double base_ang = 2.0 * kPi * hash_u01(static_cast<uint32_t>(sf.id) * 1000003u);
            double spawn_disc_r = kShipRadius * std::sqrt(static_cast<double>(parts));
            double sum_x = 0.0, sum_y = 0.0;
            for (int j = 0; j < parts; ++j) {
                double r = spawn_disc_r * std::sqrt((static_cast<double>(j) + 0.5) / static_cast<double>(parts));
                double ang = base_ang + kGoldenAngle * static_cast<double>(j);
                double px = lx + r * std::cos(ang);
                double py = ly + r * std::sin(ang);
                double hdx = tx - px, hdy = ty - py;
                double hd2 = hdx * hdx + hdy * hdy;
                double chx = hx0, chy = hy0;
                if (hd2 > 1e-12) {
                    double hd = std::sqrt(hd2);
                    chx = hdx / hd;
                    chy = hdy / hd;
                }
                sf.ux[j] = px + chx * kShipRadius;
                sf.uy[j] = py + chy * kShipRadius;
                sf.uhx[j] = chx;
                sf.uhy[j] = chy;
                sum_x += sf.ux[j];
                sum_y += sf.uy[j];
            }
            sf.cx = sum_x / static_cast<double>(parts);
            sf.cy = sum_y / static_cast<double>(parts);
            double max_r2 = 0.0;
            for (int j = 0; j < parts; ++j) {
                double ex = sf.ux[j] - sf.cx, ey = sf.uy[j] - sf.cy;
                double d2 = ex * ex + ey * ey;
                if (d2 > max_r2) max_r2 = d2;
            }
            sf.radius = std::sqrt(max_r2);
        }
        fleets.push_back(std::move(sf));
    }

    void apply_orders(int player, const std::vector<OrderOut>& orders) {
        for (const auto& o : orders) {
            if (o.kind == 1) {
                apply_send(player, o.src_id, o.dst_id, o.percent);
            } else if (o.kind == 2 && allow_redirect) {
                int di = find_planet_idx(o.dst_id);
                if (di < 0) continue;
                for (auto& f : fleets) {
                    if (f.id == o.src_id && f.owner == player && f.target_idx != di) {
                        f.target_idx = di;
                        break;
                    }
                }
            }
        }
    }

    void check_terminal() {
        bool a1 = false, a2 = false;
        for (const auto& p : planets) {
            if (p.owner == 1) a1 = true;
            else if (p.owner == 2) a2 = true;
        }
        for (const auto& f : fleets) {
            if (f.ships > 0.0) {
                if (f.owner == 1) a1 = true;
                else if (f.owner == 2) a2 = true;
            }
        }
        if (a1 && !a2) { done = true; winner = 1; return; }
        if (a2 && !a1) { done = true; winner = 2; return; }
        if (!a1 && !a2) { done = true; winner = 0; return; }
        if (tick >= max_ticks) {
            done = true;
            double s1 = 0.0, s2 = 0.0, p1 = 0.0, p2 = 0.0;
            for (const auto& p : planets) {
                if (p.owner == 1) { s1 += p.ships; p1 += p.prod; }
                else if (p.owner == 2) { s2 += p.ships; p2 += p.prod; }
            }
            for (const auto& f : fleets) {
                if (f.owner == 1) s1 += f.ships;
                else if (f.owner == 2) s2 += f.ships;
            }
            double sc1 = s1 + 12.0 * (p1 / kProdDivisor);
            double sc2 = s2 + 12.0 * (p2 / kProdDivisor);
            if (std::fabs(sc1 - sc2) < 1e-3) winner = 0;
            else winner = (sc1 > sc2) ? 1 : 2;
        }
    }

    void step_one_tick() {
        if (done) return;
        const int np = static_cast<int>(planets.size());
        const double sub_dt = tick_dt / static_cast<double>(substeps);
        const double sub_step = fleet_speed * sub_dt;
        const double max_turn = kTurnRate * sub_dt;
        const double cos_max = std::cos(max_turn);
        const double sin_max = std::sin(max_turn);
        const double min_sep2 = kSepDist * kSepDist;
        const double half_k = 0.5 * kSepStiff;
        const double cap2 = kMaxSepPush * kMaxSepPush;

        double p_mr[kMaxPlanets], p_mr2[kMaxPlanets], p_lr[kMaxPlanets], p_prod_sub[kMaxPlanets];
        for (int i = 0; i < np; ++i) {
            p_mr[i] = planets[i].radius + kShipRadius;
            p_mr2[i] = p_mr[i] * p_mr[i];
            p_lr[i] = p_mr[i] + kArrivalEps;
            p_prod_sub[i] = (planets[i].prod / kProdDivisor) * sub_dt;
        }

        struct ArrB { double s[3] = {0.0, 0.0, 0.0}; bool dirty = false; };
        ArrB arr[kMaxPlanets];

        for (int sub = 0; sub < substeps; ++sub) {
            // 1. Production
            for (int i = 0; i < np; ++i) {
                if (planets[i].owner > 0) planets[i].ships += p_prod_sub[i];
                arr[i].dirty = false;
                arr[i].s[0] = arr[i].s[1] = arr[i].s[2] = 0.0;
            }

            // 2. Move + touch-to-land
            for (auto& f : fleets) {
                if (f.ux.empty()) continue;
                int tgt = f.target_idx;
                double tx = planets[tgt].x, ty = planets[tgt].y;
                double lr = p_lr[tgt];
                double lr2 = (lr + 1e-6) * (lr + 1e-6);
                int n = static_cast<int>(f.ux.size());
                int write = 0;
                for (int u = 0; u < n; ++u) {
                    double x = f.ux[u], y = f.uy[u];
                    double dx = tx - x, dy = ty - y;
                    double dist = std::sqrt(dx * dx + dy * dy);
                    if (dist > 0.0) {
                        double des_x = dx / dist, des_y = dy / dist;
                        double hx = f.uhx[u], hy = f.uhy[u];
                        double dot = hx * des_x + hy * des_y;
                        if (dot >= cos_max) {
                            hx = des_x; hy = des_y;
                            if (dist <= sub_step) { x = tx; y = ty; }
                            else { x += hx * sub_step; y += hy * sub_step; }
                        } else {
                            double cross = hx * des_y - hy * des_x;
                            double s_rot = (cross >= 0.0 ? 1.0 : -1.0) * sin_max;
                            double nhx = hx * cos_max - hy * s_rot;
                            double nhy = hx * s_rot + hy * cos_max;
                            double hn = std::sqrt(nhx * nhx + nhy * nhy);
                            if (hn > 0.0) { hx = nhx / hn; hy = nhy / hn; }
                            else { hx = des_x; hy = des_y; }
                            x += hx * sub_step;
                            y += hy * sub_step;
                        }
                        f.uhx[u] = hx; f.uhy[u] = hy;
                    }
                    double ldx = tx - x, ldy = ty - y;
                    double ld2 = ldx * ldx + ldy * ldy;
                    if (ld2 <= lr2 && std::sqrt(ld2) <= lr) {
                        if (!arr[tgt].dirty) {
                            arr[tgt].dirty = true;
                            int ow = planets[tgt].owner;
                            if (ow >= 0 && ow <= 2) arr[tgt].s[ow] += planets[tgt].ships;
                        }
                        if (f.owner >= 0 && f.owner <= 2) arr[tgt].s[f.owner] += f.spu;
                    } else {
                        if (write != u) {
                            f.ux[write] = x; f.uy[write] = y;
                            f.uhx[write] = f.uhx[u]; f.uhy[write] = f.uhy[u];
                        } else {
                            f.ux[write] = x; f.uy[write] = y;
                        }
                        ++write;
                    }
                }
                if (write != n) {
                    f.ux.resize(write); f.uy.resize(write);
                    f.uhx.resize(write); f.uhy.resize(write);
                    f.ships = static_cast<double>(write) * f.spu;
                }
            }

            // 3. Resolve planet landings
            for (int i = 0; i < np; ++i) {
                if (!arr[i].dirty) continue;
                double s0 = arr[i].s[0], s1 = arr[i].s[1], s2 = arr[i].s[2];
                int top_o = 0;
                double top_v = s0, sec_v = 0.0;
                if (s1 >= top_v && s1 >= s2) { top_o = 1; top_v = s1; sec_v = std::max(s0, s2); }
                else if (s2 >= top_v && s2 >= s1) { top_o = 2; top_v = s2; sec_v = std::max(s0, s1); }
                else { top_o = 0; top_v = s0; sec_v = std::max(s1, s2); }
                if (std::fabs(top_v - sec_v) <= kTieEps) {
                    planets[i].ships = 0.0;
                } else {
                    planets[i].owner = top_o;
                    planets[i].ships = top_v - sec_v;
                }
            }

            // 4. Obstacle planet pushout + intra-fleet Gauss-Seidel separation
            for (auto& f : fleets) {
                int n = static_cast<int>(f.ux.size());
                if (n <= 0) continue;
                int tgt = f.target_idx;
                for (int u = 0; u < n; ++u) {
                    double x = f.ux[u], y = f.uy[u];
                    for (int pi = 0; pi < np; ++pi) {
                        if (pi == tgt) continue;
                        double dx = x - planets[pi].x;
                        double dy = y - planets[pi].y;
                        double d2 = dx * dx + dy * dy;
                        if (d2 < p_mr2[pi]) {
                            double d = std::sqrt(d2);
                            double nx = (d > 1e-6) ? (dx / d) : 1.0;
                            double ny = (d > 1e-6) ? (dy / d) : 0.0;
                            x = planets[pi].x + nx * p_mr[pi];
                            y = planets[pi].y + ny * p_mr[pi];
                        }
                    }
                    f.ux[u] = x; f.uy[u] = y;
                }
                if (n > 1) {
                    std::vector<double> ox = f.ux, oy = f.uy;
                    for (int a = 0; a < n; ++a) {
                        double ax = f.ux[a], ay = f.uy[a];
                        for (int b = a + 1; b < n; ++b) {
                            double dx = f.ux[b] - ax, dy = f.uy[b] - ay;
                            double d2 = dx * dx + dy * dy;
                            if (d2 < min_sep2) {
                                double d = (d2 > 1e-12) ? std::sqrt(d2) : 0.0;
                                double nx, ny;
                                if (d > 0.0) { nx = dx / d; ny = dy / d; }
                                else {
                                    double ang = kGoldenAngle * static_cast<double>(a * 31 + b + 1);
                                    nx = std::cos(ang); ny = std::sin(ang);
                                }
                                double push = half_k * (kSepDist - d);
                                ax -= nx * push; ay -= ny * push;
                                f.ux[b] += nx * push; f.uy[b] += ny * push;
                            }
                        }
                        f.ux[a] = ax; f.uy[a] = ay;
                    }
                    for (int u = 0; u < n; ++u) {
                        double dx = f.ux[u] - ox[u], dy = f.uy[u] - oy[u];
                        double d2 = dx * dx + dy * dy;
                        if (d2 > cap2) {
                            double sc = kMaxSepPush / std::sqrt(d2);
                            f.ux[u] = ox[u] + dx * sc;
                            f.uy[u] = oy[u] + dy * sc;
                        }
                    }
                }
            }
        }

        // Compact dead fleets & recompute centroids/radii
        size_t wf = 0;
        for (size_t i = 0; i < fleets.size(); ++i) {
            auto& f = fleets[i];
            if (f.ux.empty()) continue;
            int n = static_cast<int>(f.ux.size());
            double sx = 0.0, sy = 0.0;
            for (int u = 0; u < n; ++u) { sx += f.ux[u]; sy += f.uy[u]; }
            f.cx = sx / static_cast<double>(n);
            f.cy = sy / static_cast<double>(n);
            double mr2 = 0.0;
            for (int u = 0; u < n; ++u) {
                double dx = f.ux[u] - f.cx, dy = f.uy[u] - f.cy;
                double d2 = dx * dx + dy * dy;
                if (d2 > mr2) mr2 = d2;
            }
            f.radius = std::sqrt(mr2);
            f.ships = static_cast<double>(n) * f.spu;
            if (wf != i) fleets[wf] = std::move(f);
            ++wf;
        }
        fleets.resize(wf);
        ++tick;
        check_terminal();
    }

    // Export current fleets to FleetInput vector for feature extraction
    void to_fleet_inputs(std::vector<FleetInput>& out) const {
        out.resize(fleets.size());
        for (size_t i = 0; i < fleets.size(); ++i) {
            const auto& f = fleets[i];
            out[i] = {f.id, f.owner, f.ships, f.cx, f.cy, f.source_id, planets[f.target_idx].id, f.radius};
        }
    }

    // Exact match to AClaybrook/galcon/galcon/sim_core.cpp:sim_eval_heuristic
    double eval_heuristic(int player, int horizon = 24) const {
        if (done) return (winner == player) ? 1.0 : ((winner == 0) ? 0.0 : -1.0);
        const int np = static_cast<int>(planets.size());
        if (np <= 0) return 0.0;
        const int H = (horizon > 0 && horizon <= 64) ? horizon : 24;
        const int opp = (player == 1) ? 2 : 1;
        const double step_dist = std::max(1e-6, fleet_speed * tick_dt);

        double my_ships = 0.0, en_ships = 0.0, my_prod = 0.0, en_prod = 0.0;
        for (int i = 0; i < np; ++i) {
            if (planets[i].owner == player) { my_ships += planets[i].ships; my_prod += planets[i].prod; }
            else if (planets[i].owner == opp) { en_ships += planets[i].ships; en_prod += planets[i].prod; }
        }

        float my_arr[kMaxPlanets * 64] = {};
        float en_arr[kMaxPlanets * 64] = {};
        uint8_t has_inc[kMaxPlanets] = {};
        double fut_my_ships = 0.0, fut_en_ships = 0.0;

        for (const auto& f : fleets) {
            if (f.owner == player) my_ships += f.ships;
            else if (f.owner == opp) en_ships += f.ships;
            int idx_p = f.target_idx;
            if (idx_p < 0 || idx_p >= np) {
                if (f.owner == player) fut_my_ships += f.ships;
                else if (f.owner == opp) fut_en_ships += f.ships;
                continue;
            }
            double dx = planets[idx_p].x - f.cx;
            double dy = planets[idx_p].y - f.cy;
            double dist = std::max(0.0, std::sqrt(dx * dx + dy * dy) - planets[idx_p].radius - kShipRadius);
            int eta = static_cast<int>(std::ceil((dist - kArrivalEps) / step_dist));
            if (eta < 1) eta = 1;
            int ti = eta - 1;
            if (ti >= 0 && ti < H) {
                has_inc[idx_p] = 1;
                if (f.owner == player) my_arr[idx_p * H + ti] += static_cast<float>(f.ships);
                else en_arr[idx_p * H + ti] += static_cast<float>(f.ships);
            } else {
                if (f.owner == player) fut_my_ships += f.ships;
                else if (f.owner == opp) fut_en_ships += f.ships;
            }
        }

        double fut_my_prod = 0.0, fut_en_prod = 0.0;
        for (int i = 0; i < np; ++i) {
            int cur_owner = (planets[i].owner == player) ? 1 : ((planets[i].owner == 0) ? 0 : -1);
            double cur_ships = planets[i].ships;
            double g_i = (planets[i].prod / kProdDivisor) * tick_dt;
            if (has_inc[i]) {
                int base = i * H;
                for (int t = 0; t < H; ++t) {
                    if (cur_owner != 0) cur_ships += g_i;
                    double ma = static_cast<double>(my_arr[base + t]);
                    double ea = static_cast<double>(en_arr[base + t]);
                    if (ma > 0.0 || ea > 0.0) {
                        double f_my = ma + ((cur_owner == 1) ? cur_ships : 0.0);
                        double f_en = ea + ((cur_owner == -1) ? cur_ships : 0.0);
                        double f_nu = (cur_owner == 0) ? cur_ships : 0.0;
                        double top_v, sec_v;
                        int top_o;
                        if (f_my >= f_en && f_my >= f_nu) { top_v = f_my; top_o = 1; sec_v = std::max(f_en, f_nu); }
                        else if (f_en >= f_my && f_en >= f_nu) { top_v = f_en; top_o = -1; sec_v = std::max(f_my, f_nu); }
                        else { top_v = f_nu; top_o = 0; sec_v = std::max(f_my, f_en); }
                        if (std::fabs(top_v - sec_v) <= kTieEps) {
                            cur_ships = 0.0;
                        } else {
                            cur_owner = top_o;
                            cur_ships = top_v - sec_v;
                        }
                    }
                }
            } else if (cur_owner != 0) {
                cur_ships += g_i * static_cast<double>(H);
            }
            if (cur_owner > 0) { fut_my_prod += planets[i].prod; fut_my_ships += cur_ships; }
            else if (cur_owner < 0) { fut_en_prod += planets[i].prod; fut_en_ships += cur_ships; }
        }

        double ship_adv = (my_ships - en_ships) / std::max(30.0, my_ships + en_ships);
        double fut_ship_adv = (fut_my_ships - fut_en_ships) / std::max(30.0, fut_my_ships + fut_en_ships);
        double prod_adv = (my_prod - en_prod) / std::max(40.0, my_prod + en_prod);
        double fut_prod_adv = (fut_my_prod - fut_en_prod) / std::max(40.0, fut_my_prod + fut_en_prod);
        return std::tanh(0.45 * ship_adv + 0.90 * fut_ship_adv + 0.50 * prod_adv + 1.10 * fut_prod_adv);
    }
};

} // namespace gen8
