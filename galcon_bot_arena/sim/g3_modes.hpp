#pragma once

// Exact C++17 port of Galcon 3's 7 official game modes (Elim, FFA, Zap, King, Teams, Empires, Divide)
// embedded as pure POD state inside SimState so sim_clone / sim_copy_into remain zero-allocation memcpy.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "g3_mapgen.hpp"

namespace g3_modes {

constexpr int32_t MODE_CLASSIC = 0;
constexpr int32_t MODE_ELIM = 1;
constexpr int32_t MODE_FFA = 2;
constexpr int32_t MODE_ZAP = 3;
constexpr int32_t MODE_KING = 4;
constexpr int32_t MODE_TEAMS = 5;
constexpr int32_t MODE_EMPIRES = 6;
constexpr int32_t MODE_DIVIDE = 7;

constexpr int32_t FLAG_SHIELD = (1 << 10);           // 1024
constexpr int32_t FLAG_NO_ENEMY_TARGET = (1 << 11);  // 2048

constexpr int32_t MAX_PLAYERS = 16;
constexpr int32_t MAX_PLANETS = 64;
constexpr int32_t MAX_FLEETS = 512;
constexpr int32_t MAX_TRIANGLES = 192;
constexpr int32_t STANDOFF_WINDOW = 60;
constexpr int32_t STANDOFF_BUF = 64;

constexpr double DIVIDE_LANE_STRIDE = 1000.0;
constexpr double DIVIDE_HALF_GAP = 16.0;
constexpr double DIVIDE_DEFAULT_CLOCK = 30.0;

constexpr double ZAP_MIN_T = 1.0;
constexpr double ZAP_LASER_T = 0.25;
constexpr double ZAP_HILL_PROD = 200.0;
constexpr double ZAP_DEFAULT_CLOCK = 10.0;

constexpr double KING_MIN_T = 1.0;
constexpr double KING_DEFAULT_CLOCK = 15.0;

constexpr double HILL_SETTLE_RADIUS_SCALE = 1.5;

constexpr double EMPIRES_HOME_UNLOCK_DELAY = 15.0;
constexpr double EMPIRES_PRODUCTION_DELAY = 0.25;

inline int32_t parse_mode_name(const char* name) {
    if (!name) return MODE_CLASSIC;
    std::string s(name);
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (s == "classic") return MODE_CLASSIC;
    if (s == "elim") return MODE_ELIM;
    if (s == "ffa") return MODE_FFA;
    if (s == "zap") return MODE_ZAP;
    if (s == "king") return MODE_KING;
    if (s == "teams") return MODE_TEAMS;
    if (s == "empires") return MODE_EMPIRES;
    if (s == "divide") return MODE_DIVIDE;
    return MODE_CLASSIC;
}

inline const char* mode_name_from_id(int32_t mode) {
    switch (mode) {
        case MODE_ELIM: return "elim";
        case MODE_FFA: return "ffa";
        case MODE_ZAP: return "zap";
        case MODE_KING: return "king";
        case MODE_TEAMS: return "teams";
        case MODE_EMPIRES: return "empires";
        case MODE_DIVIDE: return "divide";
        default: return "classic";
    }
}

inline double base_region(double region) {
    const double m = std::fmod(region, DIVIDE_LANE_STRIDE);
    return (m < 0.0) ? (m + DIVIDE_LANE_STRIDE) : m;
}

inline int32_t team_of_owner(int32_t owner, const int32_t* player_team) {
    if (owner <= 0) return 0;
    if (player_team && owner < MAX_PLAYERS) {
        return player_team[owner];
    }
    return owner;
}

struct ModeView {
    int32_t game_mode;
    double mode_elapsed;
    double mode_timer;
    double mode_clock;
    int32_t hill_idx;
    int32_t hill_owner;
    double hill_timer;
    int32_t divide_enabled;
    int32_t empires_prod_ready;
    int32_t n_triangles;
    double empires_area_scores[MAX_PLAYERS];
    int32_t zap_nuked_fleets;
    int32_t king_nuked;
    double zap_line_t;
};

struct ModeState {
    int32_t game_mode = MODE_CLASSIC;
    double mode_elapsed = 0.0;
    double mode_timer = 0.0;
    double mode_timer_total = 0.0;
    double mode_clock = 0.0;
    uint64_t rng_hi = 1ULL;
    uint64_t rng_lo = 1ULL ^ 0x9e3779b97f4a7c15ULL;

    // Standoff
    int32_t standoff_enabled = 0;
    double standoff_t = 0.0;
    int32_t standoff_count = 0;
    int32_t shot_p_owner[STANDOFF_BUF][MAX_PLANETS]{};
    double shot_total_ships[STANDOFF_BUF]{};

    // Zap
    int32_t zap_enabled = 0;
    int32_t zap_hill_idx = -1;
    int32_t zap_owner = 0;
    double zap_t = 0.0;
    double zap_clock = ZAP_DEFAULT_CLOCK;
    double zap_line_t = 0.0;
    int32_t zap_nuked_fleets = 0;

    // King
    int32_t king_enabled = 0;
    int32_t king_hill_idx = -1;
    int32_t king_owner = 0;
    double king_t = 0.0;
    double king_clock = KING_DEFAULT_CLOCK;
    int32_t king_nuked = 0;

    // Empires
    int32_t empires_enabled = 0;
    int32_t empires_prod_ready = 0;
    uint8_t empires_is_base[MAX_PLANETS]{};
    int32_t empires_home_team[MAX_PLANETS]{};
    double empires_base_prod[MAX_PLANETS]{};
    int32_t empires_track_owner[MAX_PLANETS]{};
    int32_t n_triangles = 0;
    int32_t tri_a[MAX_TRIANGLES]{};
    int32_t tri_b[MAX_TRIANGLES]{};
    int32_t tri_c[MAX_TRIANGLES]{};
    double tri_area[MAX_TRIANGLES]{};
    int32_t tri_team[MAX_TRIANGLES]{};
    double empires_area_scores[MAX_PLAYERS]{};

    // Divide
    int32_t divide_enabled = 0;
    double divide_clock = DIVIDE_DEFAULT_CLOCK;
    double divide_region = 0.0;

    void reset() {
        game_mode = MODE_CLASSIC;
        mode_elapsed = 0.0;
        mode_timer = 0.0;
        mode_timer_total = 0.0;
        mode_clock = 0.0;
        rng_hi = 1ULL;
        rng_lo = 1ULL ^ 0x9e3779b97f4a7c15ULL;
        standoff_enabled = 0;
        standoff_t = 0.0;
        standoff_count = 0;
        zap_enabled = 0;
        zap_hill_idx = -1;
        zap_owner = 0;
        zap_t = 0.0;
        zap_clock = ZAP_DEFAULT_CLOCK;
        zap_line_t = 0.0;
        zap_nuked_fleets = 0;
        king_enabled = 0;
        king_hill_idx = -1;
        king_owner = 0;
        king_t = 0.0;
        king_clock = KING_DEFAULT_CLOCK;
        king_nuked = 0;
        empires_enabled = 0;
        empires_prod_ready = 0;
        n_triangles = 0;
        std::memset(empires_area_scores, 0, sizeof(empires_area_scores));
        divide_enabled = 0;
        divide_clock = DIVIDE_DEFAULT_CLOCK;
        divide_region = 0.0;
    }

    inline g3_mapgen::PCG load_rng() const {
        return g3_mapgen::PCG(rng_hi, rng_lo);
    }

    inline void save_rng(const g3_mapgen::PCG& rng) {
        rng_hi = rng.hi;
        rng_lo = rng.lo;
    }

    static int32_t find_hill_index(
        int32_t mode,
        int32_t n_planets,
        const int32_t* p_owner,
        const double* p_prod,
        const double* p_radius
    ) {
        if (mode == MODE_ZAP) {
            for (int32_t i = n_planets - 1; i >= 0; --i) {
                if (p_prod[i] >= 199.0) return i;
            }
        } else if (mode == MODE_KING) {
            const double hr = g3_mapgen::g3_hill_radius();
            for (int32_t i = n_planets - 1; i >= 0; --i) {
                if (p_owner[i] == 0 && p_prod[i] <= 0.0 && std::fabs(p_radius[i] - hr) < 1e-3) {
                    return i;
                }
            }
        }
        return -1;
    }

    void standoff_snapshot(
        int32_t n_planets,
        const int32_t* p_owner,
        const double* p_ships,
        int32_t n_fleets,
        const double* fl_ships
    ) {
        if (standoff_count >= STANDOFF_BUF) {
            for (int32_t k = 1; k < standoff_count; ++k) {
                std::memcpy(shot_p_owner[k - 1], shot_p_owner[k], sizeof(shot_p_owner[0]));
                shot_total_ships[k - 1] = shot_total_ships[k];
            }
            standoff_count--;
        }
        const int32_t idx = standoff_count++;
        double tot = 0.0;
        for (int32_t i = 0; i < n_planets; ++i) {
            shot_p_owner[idx][i] = p_owner[i];
            tot += p_ships[i];
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            tot += fl_ships[f];
        }
        shot_total_ships[idx] = tot;
    }

    void init(
        int32_t mode,
        double timer_sec,
        double clock_sec,
        uint64_t seed,
        int32_t hill_idx,
        int32_t n_planets,
        int32_t* p_owner,
        const double* p_ships,
        const double* p_x,
        const double* p_y,
        double* p_prod,
        const double* p_radius,
        int32_t* p_flags,
        const int32_t* player_team,
        int32_t n_fleets,
        const double* fl_ships
    ) {
        reset();
        game_mode = mode;
        mode_timer_total = timer_sec > 0.0 ? timer_sec : 0.0;
        mode_timer = mode_timer_total > 0.0 ? mode_timer_total : 0.0;
        mode_clock = clock_sec;

        g3_mapgen::PCG rng(seed == 0 ? 1ULL : seed);
        save_rng(rng);

        if (hill_idx < 0 && (mode == MODE_ZAP || mode == MODE_KING)) {
            hill_idx = find_hill_index(mode, n_planets, p_owner, p_prod, p_radius);
        }

        if (mode == MODE_FFA || mode == MODE_KING) {
            standoff_enabled = 1;
            standoff_t = 0.0;
            standoff_snapshot(n_planets, p_owner, p_ships, n_fleets, fl_ships);
        }
        if (mode == MODE_ZAP) {
            zap_enabled = 1;
            zap_hill_idx = hill_idx;
            zap_clock = (clock_sec > 0.0) ? clock_sec : ZAP_DEFAULT_CLOCK;
            zap_owner = (hill_idx >= 0 && hill_idx < n_planets) ? p_owner[hill_idx] : 0;
            zap_t = 0.0;
            zap_line_t = 0.0;
            zap_nuked_fleets = 0;
        }
        if (mode == MODE_KING) {
            king_enabled = 1;
            king_hill_idx = hill_idx;
            king_clock = (clock_sec > 0.0) ? clock_sec : KING_DEFAULT_CLOCK;
            king_owner = (hill_idx >= 0 && hill_idx < n_planets) ? p_owner[hill_idx] : 0;
            king_t = 0.0;
            king_nuked = 0;
        }
        if (mode == MODE_EMPIRES) {
            empires_enabled = 1;
            empires_prod_ready = 0;
            std::vector<g3_mapgen::DelaunayPoint> pts;
            pts.reserve(n_planets);
            for (int32_t i = 0; i < n_planets; ++i) {
                empires_track_owner[i] = p_owner[i];
                empires_base_prod[i] = p_prod[i];
                if (p_owner[i] > 0) {
                    empires_is_base[i] = 1;
                    empires_home_team[i] = team_of_owner(p_owner[i], player_team);
                    p_flags[i] |= (FLAG_SHIELD | FLAG_NO_ENEMY_TARGET);
                } else {
                    empires_is_base[i] = 0;
                    empires_home_team[i] = 0;
                }
                pts.push_back({i + 1, p_x[i], p_y[i]});
            }
            auto mesh = g3_mapgen::g3_delaunay_triangulate(pts);
            n_triangles = std::min<int32_t>(static_cast<int32_t>(mesh.size()), MAX_TRIANGLES);
            for (int32_t t = 0; t < n_triangles; ++t) {
                const int32_t a = mesh[t].a - 1;
                const int32_t b = mesh[t].b - 1;
                const int32_t c = mesh[t].c - 1;
                tri_a[t] = a;
                tri_b[t] = b;
                tri_c[t] = c;
                tri_area[t] = std::round(
                    g3_mapgen::g3_empires_triangle_area(p_x[a], p_y[a], p_x[b], p_y[b], p_x[c], p_y[c])
                );
                tri_team[t] = 0;
            }
        }
        if (mode == MODE_DIVIDE) {
            divide_enabled = 1;
            divide_clock = (clock_sec > 0.0) ? clock_sec : DIVIDE_DEFAULT_CLOCK;
            divide_region = 0.0;
        }
    }

    void fill_view(ModeView* out) const {
        if (!out) return;
        out->game_mode = game_mode;
        out->mode_elapsed = mode_elapsed;
        out->mode_timer = mode_timer;
        out->mode_clock = mode_clock;
        if (zap_enabled) {
            out->hill_idx = zap_hill_idx;
            out->hill_owner = zap_owner;
            out->hill_timer = zap_t;
        } else if (king_enabled) {
            out->hill_idx = king_hill_idx;
            out->hill_owner = king_owner;
            out->hill_timer = king_t;
        } else {
            out->hill_idx = -1;
            out->hill_owner = 0;
            out->hill_timer = 0.0;
        }
        out->divide_enabled = divide_enabled;
        out->empires_prod_ready = empires_prod_ready;
        out->n_triangles = n_triangles;
        std::memcpy(out->empires_area_scores, empires_area_scores, sizeof(empires_area_scores));
        out->zap_nuked_fleets = zap_nuked_fleets;
        out->king_nuked = king_nuked;
        out->zap_line_t = zap_line_t;
    }

    void tick_standoff(
        double dt,
        int32_t n_planets,
        int32_t* p_owner,
        const double* p_ships,
        const double* p_prod,
        int32_t n_fleets,
        const int32_t* fl_owner,
        const double* fl_ships,
        int32_t* fl_unit_count,
        const int32_t* player_team
    ) {
        if (!standoff_enabled) return;
        const int32_t prev = static_cast<int32_t>(std::trunc(standoff_t));
        standoff_t += dt;
        const int32_t cur = static_cast<int32_t>(std::trunc(standoff_t));
        if (prev == cur) return;

        // standoffPossible: > 2 active non-neutral teams
        int32_t active_teams[MAX_PLAYERS];
        int32_t n_teams = 0;
        auto add_team = [&](int32_t tm) {
            if (tm <= 0) return;
            for (int32_t k = 0; k < n_teams; ++k) {
                if (active_teams[k] == tm) return;
            }
            if (n_teams < MAX_PLAYERS) active_teams[n_teams++] = tm;
        };
        for (int32_t i = 0; i < n_planets; ++i) {
            add_team(team_of_owner(p_owner[i], player_team));
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_unit_count[f] > 0 && fl_ships[f] > 0.0) {
                add_team(team_of_owner(fl_owner[f], player_team));
            }
        }
        if (n_teams <= 2) return;

        standoff_snapshot(n_planets, p_owner, p_ships, n_fleets, fl_ships);
        if (standoff_count <= STANDOFF_WINDOW) return;

        // Pop oldest
        for (int32_t k = 1; k < standoff_count; ++k) {
            std::memcpy(shot_p_owner[k - 1], shot_p_owner[k], sizeof(shot_p_owner[0]));
            shot_total_ships[k - 1] = shot_total_ships[k];
        }
        standoff_count--;

        const int32_t newest = standoff_count - 1;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (shot_p_owner[0][i] != shot_p_owner[newest][i]) return;
        }
        if (shot_total_ships[newest] < shot_total_ships[0]) return;

        // Find largest player by ships
        double totals[MAX_PLAYERS]{};
        for (int32_t i = 0; i < n_planets; ++i) {
            const int32_t o = p_owner[i];
            if (o > 0 && o < MAX_PLAYERS) totals[o] += p_ships[i];
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_unit_count[f] <= 0) continue;
            const int32_t o = fl_owner[f];
            if (o > 0 && o < MAX_PLAYERS) totals[o] += fl_ships[f];
        }
        int32_t best_owner = 0;
        double best_ships = 0.0;
        for (int32_t o = 1; o < MAX_PLAYERS; ++o) {
            if (totals[o] > best_ships) {
                best_ships = totals[o];
                best_owner = o;
            }
        }
        if (best_owner == 0) return;

        // Collect all planets & fleets owned by best_owner in deterministic order
        struct TargetRef {
            uint8_t is_fleet;
            int32_t idx;
        };
        std::vector<TargetRef> targets;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (p_owner[i] == best_owner) targets.push_back({0, i});
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_unit_count[f] > 0 && fl_owner[f] == best_owner) targets.push_back({1, f});
        }
        if (targets.empty()) return;

        auto rng = load_rng();
        rng.shuffle(targets);
        save_rng(rng);

        const int32_t revolt_count = (static_cast<int32_t>(targets.size()) + 1) / 2;
        for (int32_t k = 0; k < revolt_count; ++k) {
            if (targets[k].is_fleet == 0) {
                const int32_t pi = targets[k].idx;
                if (p_prod[pi] > 0.0) p_owner[pi] = 0;
            } else {
                const int32_t fi = targets[k].idx;
                fl_unit_count[fi] = 0;
            }
        }
        standoff_count = 0;
    }

    double calc_zap_clock() const {
        double shave = 1.0;
        if (mode_timer_total >= 1.0) {
            shave = mode_timer / mode_timer_total;
        }
        return std::max(ZAP_MIN_T, zap_clock * shave) - ZAP_LASER_T;
    }

    void tick_zap(
        double dt,
        int32_t n_planets,
        int32_t* p_owner,
        double* p_ships,
        int32_t n_fleets,
        const int32_t* fl_owner,
        const int32_t* fl_target_idx,
        const double* fl_ships,
        int32_t* fl_unit_count,
        const int32_t* player_team
    ) {
        if (!zap_enabled || zap_hill_idx < 0 || zap_hill_idx >= n_planets) return;
        const int32_t owner = p_owner[zap_hill_idx];
        if (zap_owner != owner) {
            zap_owner = owner;
            zap_t = 0.0;
            zap_nuked_fleets = 0;
            return;
        }
        if (zap_owner == 0) return;

        const double zc = calc_zap_clock();
        if (zap_line_t > 0.0) {
            zap_line_t -= dt;
        } else {
            zap_t += dt;
        }
        if (zap_t > zc && zap_line_t <= 0.0) {
            zap_t = 0.0;
            if (zap_owner == 0) return;
            const int32_t owner_team = team_of_owner(zap_owner, player_team);

            std::vector<int32_t> targets;
            double team_totals[MAX_PLAYERS]{};
            uint8_t team_present[MAX_PLAYERS]{};
            for (int32_t i = 0; i < n_planets; ++i) {
                if (i == zap_hill_idx) continue;
                const int32_t pt = team_of_owner(p_owner[i], player_team);
                if (pt != owner_team) {
                    targets.push_back(i);
                    if (pt >= 0 && pt < MAX_PLAYERS) {
                        team_present[pt] = 1;
                        team_totals[pt] += p_ships[i];
                    }
                }
            }
            if (targets.empty()) return;

            for (int32_t f = 0; f < n_fleets; ++f) {
                if (fl_unit_count[f] <= 0) continue;
                const int32_t ft = team_of_owner(fl_owner[f], player_team);
                if (ft >= 0 && ft < MAX_PLAYERS && team_present[ft]) {
                    team_totals[ft] += fl_ships[f];
                }
            }

            double total_weight = 0.0;
            int32_t fallback_team = -1;
            for (int32_t tm = 0; tm < MAX_PLAYERS; ++tm) {
                if (team_present[tm]) {
                    total_weight += team_totals[tm];
                    fallback_team = tm;
                }
            }

            auto rng = load_rng();
            int32_t target = targets[0];
            if (total_weight > 0.0) {
                double r = rng.float64() * total_weight;
                int32_t selected_team = fallback_team;
                for (int32_t tm = 0; tm < MAX_PLAYERS; ++tm) {
                    if (!team_present[tm]) continue;
                    r -= team_totals[tm];
                    if (r <= 0.0) {
                        selected_team = tm;
                        break;
                    }
                }
                std::vector<int32_t> team_planets;
                for (int32_t pi : targets) {
                    if (team_of_owner(p_owner[pi], player_team) == selected_team) {
                        team_planets.push_back(pi);
                    }
                }
                if (!team_planets.empty()) {
                    const int32_t idx = static_cast<int32_t>(std::trunc(rng.float64() * static_cast<double>(team_planets.size())));
                    target = team_planets[std::min<int32_t>(idx, static_cast<int32_t>(team_planets.size()) - 1)];
                }
            }
            save_rng(rng);

            zap_line_t = ZAP_LASER_T;
            const int32_t old_owner = p_owner[target];
            for (int32_t f = 0; f < n_fleets; ++f) {
                if (fl_unit_count[f] > 0 && fl_target_idx[f] == target && fl_owner[f] == old_owner) {
                    p_ships[target] += fl_ships[f];
                }
            }
            p_owner[target] = zap_owner;

            int32_t enemy_count = 0;
            for (int32_t i = 0; i < n_planets; ++i) {
                if (i == zap_hill_idx) continue;
                if (team_of_owner(p_owner[i], player_team) != owner_team) {
                    enemy_count++;
                }
            }
            if (enemy_count <= 1 && !zap_nuked_fleets) {
                zap_nuked_fleets = 1;
                for (int32_t f = 0; f < n_fleets; ++f) {
                    if (fl_unit_count[f] <= 0) continue;
                    const int32_t ft = team_of_owner(fl_owner[f], player_team);
                    if (ft != owner_team && ft != 0) {
                        fl_unit_count[f] = 0;
                    }
                }
            }
        }
    }

    double calc_king_clock() const {
        double shave = 1.0;
        if (mode_timer_total >= 1.0) {
            shave = mode_timer / mode_timer_total;
        }
        return std::max(KING_MIN_T, king_clock * shave);
    }

    void tick_king(
        double dt,
        int32_t n_planets,
        int32_t* p_owner,
        int32_t n_fleets,
        const int32_t* fl_owner,
        int32_t* fl_unit_count,
        const int32_t* player_team
    ) {
        if (!king_enabled || king_hill_idx < 0 || king_hill_idx >= n_planets) return;
        const int32_t owner = p_owner[king_hill_idx];
        if (owner != king_owner) {
            king_owner = owner;
            king_t = 0.0;
        }
        if (king_owner == 0) return;

        const double hc = calc_king_clock();
        king_t += dt;
        if (king_t > hc && !king_nuked) {
            king_nuked = 1;
            const int32_t owner_team = team_of_owner(king_owner, player_team);
            for (int32_t i = 0; i < n_planets; ++i) {
                const int32_t pt = team_of_owner(p_owner[i], player_team);
                if (pt != 0 && pt != owner_team) {
                    p_owner[i] = 0;
                }
            }
            for (int32_t f = 0; f < n_fleets; ++f) {
                if (fl_unit_count[f] > 0 && fl_owner[f] != king_owner) {
                    fl_unit_count[f] = 0;
                }
            }
        }
    }

    void tick_divide(
        double dt,
        int32_t n_planets,
        double* p_region,
        int32_t n_fleets,
        double* fl_region
    ) {
        if (!divide_enabled) return;
        divide_clock = std::max(0.0, divide_clock - dt);
        if (divide_clock > 0.0) return;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (p_region[i] != divide_region && std::fabs(base_region(p_region[i]) - divide_region) < 1e-6) {
                p_region[i] = divide_region;
            }
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_region[f] != divide_region && std::fabs(base_region(fl_region[f]) - divide_region) < 1e-6) {
                fl_region[f] = divide_region;
            }
        }
        divide_enabled = 0;
    }

    void empires_update_triangles(int32_t n_planets, const int32_t* p_owner, const int32_t* player_team) {
        std::memset(empires_area_scores, 0, sizeof(empires_area_scores));
        for (int32_t t = 0; t < n_triangles; ++t) {
            const int32_t ta = team_of_owner(p_owner[tri_a[t]], player_team);
            const int32_t tb = team_of_owner(p_owner[tri_b[t]], player_team);
            const int32_t tc = team_of_owner(p_owner[tri_c[t]], player_team);
            const int32_t tm = (ta != 0 && tb == ta && tc == ta) ? ta : 0;
            tri_team[t] = tm;
            if (tm > 0 && tm < MAX_PLAYERS) {
                empires_area_scores[tm] += tri_area[t];
            }
        }
    }

    void empires_update_production(int32_t n_planets, double* p_prod, bool force) {
        uint8_t active[MAX_PLANETS]{};
        for (int32_t t = 0; t < n_triangles; ++t) {
            if (tri_team[t] == 0) continue;
            active[tri_a[t]] = 1;
            active[tri_b[t]] = 1;
            active[tri_c[t]] = 1;
        }
        for (int32_t i = 0; i < n_planets; ++i) {
            if (empires_is_base[i]) continue;
            const double prod = active[i] ? empires_base_prod[i] : 0.0;
            if (force || p_prod[i] != prod) {
                p_prod[i] = prod;
            }
        }
    }

    int32_t empires_best_team(
        int32_t n_planets,
        const int32_t* p_owner,
        const double* p_ships,
        int32_t n_fleets,
        const int32_t* fl_owner,
        const double* fl_ships,
        const int32_t* fl_unit_count,
        const int32_t* player_team
    ) const {
        double ships[MAX_PLAYERS]{};
        for (int32_t i = 0; i < n_planets; ++i) {
            const int32_t tm = team_of_owner(p_owner[i], player_team);
            if (tm > 0 && tm < MAX_PLAYERS) ships[tm] += p_ships[i];
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_unit_count[f] <= 0) continue;
            const int32_t tm = team_of_owner(fl_owner[f], player_team);
            if (tm > 0 && tm < MAX_PLAYERS) ships[tm] += fl_ships[f];
        }
        int32_t best = 0;
        double best_score = 0.0;
        double best_ships = -1.0;
        for (int32_t tm = 1; tm < MAX_PLAYERS; ++tm) {
            const double sc = empires_area_scores[tm];
            if (sc <= 0.0) continue;
            if (best == 0 || sc > best_score ||
                (sc == best_score && ships[tm] > best_ships) ||
                (sc == best_score && ships[tm] == best_ships && tm < best)) {
                best = tm;
                best_score = sc;
                best_ships = ships[tm];
            }
        }
        if (best == 0 || best_score <= 1.0) return 0;
        return best;
    }

    // Returns true if Empires handled match termination (so standard check_terminal should not overwrite).
    bool tick_empires(
        double dt,
        int32_t tick,
        int32_t max_ticks,
        int32_t n_planets,
        const int32_t* p_owner,
        const double* p_ships,
        double* p_prod,
        int32_t* p_flags,
        int32_t n_fleets,
        const int32_t* fl_owner,
        const double* fl_ships,
        const int32_t* fl_unit_count,
        const int32_t* player_team,
        double& single_owner_seconds,
        double single_owner_end_seconds,
        int32_t& done,
        int32_t& winner
    ) {
        if (!empires_enabled) return false;

        // 1. Unlock isolated empire homes after 15.0s
        if (mode_elapsed >= EMPIRES_HOME_UNLOCK_DELAY) {
            uint8_t has_expansion[MAX_PLAYERS]{};
            for (int32_t i = 0; i < n_planets; ++i) {
                if (empires_is_base[i]) continue;
                const int32_t tm = team_of_owner(p_owner[i], player_team);
                if (tm > 0 && tm < MAX_PLAYERS) has_expansion[tm] = 1;
            }
            for (int32_t i = 0; i < n_planets; ++i) {
                if (!empires_is_base[i]) continue;
                const int32_t tm = team_of_owner(p_owner[i], player_team);
                if (tm <= 0 || tm >= MAX_PLAYERS || has_expansion[tm]) continue;
                p_flags[i] &= ~(FLAG_SHIELD | FLAG_NO_ENEMY_TARGET);
            }
        }

        // 2. Production activation after 0.25s
        if (!empires_prod_ready && mode_elapsed >= EMPIRES_PRODUCTION_DELAY) {
            empires_prod_ready = 1;
            empires_update_triangles(n_planets, p_owner, player_team);
            empires_update_production(n_planets, p_prod, true);
        }

        // 3. Detect planet ownership changes
        bool changed = false;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (empires_track_owner[i] != p_owner[i]) {
                empires_track_owner[i] = p_owner[i];
                changed = true;
            }
        }
        if (changed) {
            empires_update_triangles(n_planets, p_owner, player_team);
            if (empires_prod_ready) {
                empires_update_production(n_planets, p_prod, false);
            }
        }

        if (mode_elapsed <= 1.0 && tick < max_ticks) {
            return true;
        }

        const int32_t best = empires_best_team(
            n_planets, p_owner, p_ships, n_fleets, fl_owner, fl_ships, fl_unit_count, player_team
        );

        // 4. Timeout check (by area, fallback prod/ships handled by caller if best == 0)
        if (tick >= max_ticks || (mode_timer_total > 0.0 && mode_timer <= 0.0)) {
            if (best > 0) {
                done = 1;
                winner = best;
                return true;
            }
            return false; // Let standard prod/ships tiebreak decide
        }

        // 5. Base capture instant win
        int32_t cap_winner = 0;
        bool conflict = false;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (!empires_is_base[i]) continue;
            const int32_t ht = empires_home_team[i];
            const int32_t tm = team_of_owner(p_owner[i], player_team);
            if (ht == 0 || tm == 0 || tm == ht) continue;
            if (cap_winner != 0 && cap_winner != tm) {
                conflict = true;
            } else {
                cap_winner = tm;
            }
        }
        if (!conflict && cap_winner != 0) {
            done = 1;
            winner = cap_winner;
            return true;
        }

        // 6. Area conquest check: all non-base planets belong to <= 1 team
        int32_t nonbase_teams[MAX_PLAYERS];
        int32_t n_nb = 0;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (empires_is_base[i]) continue;
            const int32_t tm = team_of_owner(p_owner[i], player_team);
            bool seen = false;
            for (int32_t k = 0; k < n_nb; ++k) {
                if (nonbase_teams[k] == tm) {
                    seen = true;
                    break;
                }
            }
            if (!seen && n_nb < MAX_PLAYERS) {
                nonbase_teams[n_nb++] = tm;
            }
        }
        if (n_nb <= 1 && best > 0) {
            bool enemy_fleets = false;
            for (int32_t f = 0; f < n_fleets; ++f) {
                if (fl_unit_count[f] > 0 && fl_ships[f] > 0.0) {
                    if (team_of_owner(fl_owner[f], player_team) != best) {
                        enemy_fleets = true;
                        break;
                    }
                }
            }
            if (!enemy_fleets) {
                done = 1;
                winner = best;
                return true;
            }
            single_owner_seconds += dt;
            if (single_owner_seconds >= single_owner_end_seconds - 1e-9) {
                done = 1;
                winner = best;
                return true;
            }
        } else {
            single_owner_seconds = 0.0;
        }

        return true;
    }

    bool step_mode(
        double dt,
        int32_t tick,
        int32_t max_ticks,
        int32_t n_planets,
        int32_t* p_owner,
        double* p_ships,
        double* p_prod,
        int32_t* p_flags,
        double* p_region,
        int32_t n_fleets,
        const int32_t* fl_owner,
        const int32_t* fl_target_idx,
        const double* fl_ships,
        int32_t* fl_unit_count,
        double* fl_region,
        const int32_t* player_team,
        double& single_owner_seconds,
        double single_owner_end_seconds,
        int32_t& done,
        int32_t& winner
    ) {
        if (game_mode == MODE_CLASSIC) return false;
        mode_elapsed += dt;
        if (mode_timer > 0.0) {
            mode_timer = std::max(0.0, mode_timer - dt);
        }
        tick_standoff(dt, n_planets, p_owner, p_ships, p_prod, n_fleets, fl_owner, fl_ships, fl_unit_count, player_team);
        tick_divide(dt, n_planets, p_region, n_fleets, fl_region);
        tick_zap(dt, n_planets, p_owner, p_ships, n_fleets, fl_owner, fl_target_idx, fl_ships, fl_unit_count, player_team);
        tick_king(dt, n_planets, p_owner, n_fleets, fl_owner, fl_unit_count, player_team);
        return tick_empires(
            dt, tick, max_ticks, n_planets, p_owner, p_ships, p_prod, p_flags,
            n_fleets, fl_owner, fl_ships, fl_unit_count, player_team,
            single_owner_seconds, single_owner_end_seconds, done, winner
        );
    }
};

// Generate an official G3 mode map (including Zap/King center hill settle and Divide split lanes).
struct GeneratedModeMap {
    g3_mapgen::Bounds bounds;
    std::vector<g3_mapgen::PlanetSpec> planets;
    std::vector<int32_t> flags;
    std::vector<double> regions;
    std::vector<int32_t> player_teams;  // 1..K (indexed by player id)
    int32_t hill_idx = -1;
};

inline GeneratedModeMap generate_g3_mode_map(
    int32_t mode,
    uint64_t seed,
    int32_t num_players,
    int32_t num_planets,
    bool centered,
    const int32_t* player_teams_override = nullptr
) {
    const std::string mname = mode_name_from_id(mode);
    g3_mapgen::PresetConfig cfg;
    if (mode == MODE_CLASSIC) {
        cfg = g3_mapgen::g3_preset("elim", num_players > 0 ? num_players : 2);
        if (cfg.players > 2) {
            cfg.map_style = g3_mapgen::MapStyle::Asymmetric;
            cfg.philgen_category = "ffa";
        }
    } else {
        cfg = g3_mapgen::g3_preset(mname, num_players > 0 ? num_players : -1);
    }
    if (num_planets > 0) {
        cfg.planets = num_planets;
    }
    cfg.centered = true; // work in centered coords first, shift at end if !centered

    const int32_t np = cfg.players;
    std::vector<g3_mapgen::PlayerSpec> players;
    players.reserve(np);
    std::vector<int32_t> pteams(MAX_PLAYERS, 0);
    for (int32_t i = 0; i < np; ++i) {
        const int32_t pid = i + 1;
        int32_t tm = pid;
        if (player_teams_override) {
            tm = player_teams_override[i];
        } else if (cfg.teams == 2) {
            tm = (i < np / 2) ? 1 : 2;
        }
        players.push_back({pid, tm});
        if (pid < MAX_PLAYERS) pteams[pid] = tm;
    }

    auto gmap = g3_mapgen::g3_generate_map(cfg, seed, nullptr, &players);
    GeneratedModeMap out;
    out.bounds = gmap.bounds;
    out.planets = std::move(gmap.planets);
    out.player_teams = std::move(pteams);

    g3_mapgen::PCG rng(seed);

    // Zap / King central hill + padded re-settle (modes.vex lines 66-102)
    if (mode == MODE_ZAP || mode == MODE_KING) {
        g3_mapgen::PlanetSpec hill;
        hill.id = static_cast<int>(out.planets.size()) + 1;
        hill.x = out.bounds.x + out.bounds.w / 2.0;
        hill.y = out.bounds.y + out.bounds.h / 2.0;
        hill.owner = 0;
        const double real_r = g3_mapgen::g3_hill_radius();
        hill.radius = real_r * HILL_SETTLE_RADIUS_SCALE;
        if (mode == MODE_ZAP) {
            hill.production = ZAP_HILL_PROD;
            hill.ships = std::round(rng.float64() * 50.0);
        } else {
            hill.production = 0.0;
            hill.ships = 0.0;
        }
        out.hill_idx = static_cast<int32_t>(out.planets.size());
        out.planets.push_back(hill);
        if (!cfg.skip_settle) {
            g3_mapgen::g3_settle(out.planets, out.bounds, rng);
        }
        out.planets[out.hill_idx].radius = real_r;
    }

    const size_t n_pl = out.planets.size();
    out.flags.assign(n_pl, 0);
    out.regions.assign(n_pl, 0.0);

    // Empires base flags
    if (mode == MODE_EMPIRES) {
        for (size_t i = 0; i < n_pl; ++i) {
            if (out.planets[i].owner > 0) {
                out.flags[i] |= (FLAG_SHIELD | FLAG_NO_ENEMY_TARGET);
            }
        }
    }

    // Divide split lanes (divide.vex lines 47-95)
    if (mode == MODE_DIVIDE) {
        // Identify left and right owners
        int32_t owners[MAX_PLAYERS]{};
        double sum_x[MAX_PLAYERS]{};
        int32_t cnt_o[MAX_PLAYERS]{};
        int32_t n_own = 0;
        for (size_t i = 0; i < n_pl; ++i) {
            const int32_t o = out.planets[i].owner;
            if (o <= 0) continue;
            int32_t slot = -1;
            for (int32_t k = 0; k < n_own; ++k) {
                if (owners[k] == o) { slot = k; break; }
            }
            if (slot < 0 && n_own < MAX_PLAYERS) {
                slot = n_own++;
                owners[slot] = o;
            }
            if (slot >= 0) {
                sum_x[slot] += out.planets[i].x;
                cnt_o[slot]++;
            }
        }
        if (n_own == 2 && cnt_o[0] == cnt_o[1]) {
            if (owners[1] < owners[0]) {
                std::swap(owners[0], owners[1]);
                std::swap(sum_x[0], sum_x[1]);
            }
            int32_t left = owners[0], right = owners[1];
            if (sum_x[1] < sum_x[0]) {
                left = owners[1];
                right = owners[0];
            }
            const double cx = out.bounds.x + out.bounds.w / 2.0;
            const double cy = out.bounds.y + out.bounds.h / 2.0;

            struct PairCand {
                int32_t a, b;
                double cost;
            };
            std::vector<int32_t> ids(n_pl);
            for (size_t i = 0; i < n_pl; ++i) ids[i] = static_cast<int32_t>(i);
            std::sort(ids.begin(), ids.end(), [&](int32_t i, int32_t j) {
                return out.planets[i].id < out.planets[j].id;
            });

            std::vector<PairCand> cands;
            for (size_t ii = 0; ii < ids.size(); ++ii) {
                for (size_t jj = ii + 1; jj < ids.size(); ++jj) {
                    const int32_t ia = ids[ii], ib = ids[jj];
                    const int32_t oa = out.planets[ia].owner;
                    const int32_t ob = out.planets[ib].owner;
                    bool match = false;
                    if (oa == 0 || ob == 0) {
                        match = (oa == ob);
                    } else {
                        match = (oa == left && ob == right) || (oa == right && ob == left);
                    }
                    if (!match) continue;
                    const double dx = out.planets[ia].x + out.planets[ib].x - 2.0 * cx;
                    const double dy = out.planets[ia].y + out.planets[ib].y - 2.0 * cy;
                    cands.push_back({ia, ib, std::sqrt(dx * dx + dy * dy)});
                }
            }
            std::sort(cands.begin(), cands.end(), [&](const PairCand& p1, const PairCand& p2) {
                if (p1.cost != p2.cost) return p1.cost < p2.cost;
                if (out.planets[p1.a].id != out.planets[p2.a].id) return out.planets[p1.a].id < out.planets[p2.a].id;
                return out.planets[p1.b].id < out.planets[p2.b].id;
            });

            std::vector<uint8_t> used(n_pl, 0);
            std::vector<std::pair<int32_t, int32_t>> pairs;
            for (auto c : cands) {
                if (used[c.a] || used[c.b]) continue;
                used[c.a] = used[c.b] = 1;
                if (out.planets[c.b].owner == left || (out.planets[c.a].owner == 0 && out.planets[c.b].x < out.planets[c.a].x)) {
                    std::swap(c.a, c.b);
                }
                pairs.push_back({c.a, c.b});
            }
            std::vector<int32_t> prizes;
            for (int32_t i : ids) {
                if (!used[i]) prizes.push_back(i);
            }

            double gap = DIVIDE_HALF_GAP;
            for (int32_t pi : prizes) {
                gap = std::max(gap, DIVIDE_HALF_GAP + out.planets[pi].radius);
            }

            std::vector<g3_mapgen::PlanetSpec> sources;
            sources.reserve(pairs.size());
            for (const auto& pr : pairs) {
                g3_mapgen::PlanetSpec sp = out.planets[pr.first];
                if (sp.x > cx) {
                    sp.x = 2.0 * cx - sp.x;
                    sp.y = 2.0 * cy - sp.y;
                }
                sources.push_back(sp);
            }
            g3_mapgen::Bounds left_bounds{out.bounds.x - gap, out.bounds.y, out.bounds.w / 2.0, out.bounds.h};
            g3_mapgen::g3_settle(sources, left_bounds, rng);

            for (size_t k = 0; k < pairs.size(); ++k) {
                const int32_t ia = pairs[k].first;
                const int32_t ib = pairs[k].second;
                out.planets[ia].x = sources[k].x;
                out.planets[ia].y = sources[k].y;
                out.planets[ia].production = sources[k].production;
                out.planets[ia].ships = sources[k].ships;
                out.regions[ia] = DIVIDE_LANE_STRIDE;

                out.planets[ib].x = 2.0 * cx - sources[k].x;
                out.planets[ib].y = 2.0 * cy - sources[k].y;
                if (out.planets[ib].owner == 0) {
                    out.planets[ib].production = sources[k].production;
                    out.planets[ib].ships = sources[k].ships;
                    out.planets[ib].radius = sources[k].radius;
                }
                out.regions[ib] = 2.0 * DIVIDE_LANE_STRIDE;
            }
            for (int32_t pi : prizes) {
                out.planets[pi].x = cx;
                out.planets[pi].y = cy;
                out.regions[pi] = 0.0;
            }
        }
    }

    if (!centered) {
        const double ox = out.bounds.w / 2.0;
        const double oy = out.bounds.h / 2.0;
        for (auto& pl : out.planets) {
            pl.x += ox;
            pl.y += oy;
        }
        out.bounds.x = 0.0;
        out.bounds.y = 0.0;
    }

    // Ensure sequential 1..N planet IDs
    for (size_t i = 0; i < n_pl; ++i) {
        out.planets[i].id = static_cast<int>(i) + 1;
    }
    return out;
}

}  // namespace g3_modes
