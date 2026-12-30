// Auto-compiled C++17 Galcon physical-ship 20 Hz physics engine & standalone POD SimState.
// Compile:
//   g++ -O3 -march=native -ffp-contract=off -shared -fPIC -std=c++17 sim_core.cpp -lm -o sim_core.so
//
// Important:
//   - Compiled with -ffp-contract=off (no FMA contraction) and uses std::sqrt(dx*dx + dy*dy)
//     to guarantee bit-exact IEEE-754 float64 parity with GalconSim._step_physics_python().
//   - Uses static thread_local scratch buffers for <=64 planets / <=512 fleets / <=4096 units
//     and automatically falls back to std::vector scratch buffers for arbitrarily large worlds.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "g3_modes.hpp"

namespace {

constexpr double PRODUCTION_DIVISOR = 50.0;
constexpr double SINGLE_OWNER_END_SECONDS = 3.0;
constexpr double DEFAULT_SHIP_RADIUS = 6.0;
constexpr double DEFAULT_SHIP_SEP_DIST = 12.5;
constexpr double G3_SHIP_SEP_DIST = 12.0;
constexpr double G3_STUCK_JITTER_SECONDS = 0.80;
constexpr double G3_FLEET_RADIUS_BASE = 6.0;
constexpr int32_t FLAG_SHIELD = g3_modes::FLAG_SHIELD;
constexpr int32_t FLAG_NO_ENEMY_TARGET = g3_modes::FLAG_NO_ENEMY_TARGET;
constexpr double TIE_EPS = 1e-9;
constexpr double ARRIVAL_EPS = 1e-9;
constexpr double GOLDEN_ANGLE = 2.399963229728653; // pi * (3 - sqrt(5))
constexpr double SPAWN_AREA_RADIUS = 6.0;
constexpr int32_t SPAWN_SETTLE_ITERS = 0;
constexpr double SPAWN_SETTLE_TOL = 0.05;
constexpr double EPS_DIST2 = 1e-12;
constexpr double ANTIPODE_DOT_THRESHOLD = -0.995;
constexpr double PI = 3.14159265358979323846;
// Real Galcon 2 (unit_move @0x453ac0): base angular rate = (pi/32) * 40 = 3.92699 rad/s (225 deg/s);
// after >1.0s of sustained turning, escalates by +pi/32 rad per tick (= +3.92699 rad/s per sec) and never resets.
constexpr double DEFAULT_SHIP_TURN_RATE = PI * 40.0 / 32.0;
constexpr double TURN_ESCALATE_PER_SEC = PI * 40.0 / 32.0;
constexpr double DEFAULT_SHIP_TURN_MIN_SPEED_FACTOR = 1.0;
// Real Galcon 2 (unit_move @0x453ac0) stuck-unit jitter rule:
// if age > 0, |x-px|+|y-py| < travel/15, and (uid + age) % mod == 0, nudge x,y in [-travel, +travel].
// Real G2 uses 48 frames at 40 Hz (1.20s) => 24 substeps at 20 Hz.
constexpr double STUCK_DIST_DIVISOR = 15.0;
constexpr int32_t STUCK_JITTER_MOD = 24;

constexpr int32_t ITEMS_MAX = 4096;
constexpr int32_t ITEMS_RESERVED = 16;
constexpr int32_t BASE_ITEM_USERS = 3;

// Max distinct owners fighting on a single planet in one substep.
constexpr int32_t MAX_ARR_OWNERS = 16;

// Limits for fast POD SimState & thread-local scratch (~167 KB).
constexpr int32_t SIM_MAX_PLANETS = 64;
constexpr int32_t SIM_MAX_FLEETS = 512;
constexpr int32_t SIM_MAX_UNITS = 4096;

struct ArrivalBucket {
    int32_t owners[MAX_ARR_OWNERS];
    double ships[MAX_ARR_OWNERS];
    int32_t count;
};

struct PhysicsScratch {
    uint8_t u_alive[SIM_MAX_UNITS];
    int32_t fl_alive_cnt[SIM_MAX_FLEETS];
    double tmp_x[SIM_MAX_UNITS];
    double tmp_y[SIM_MAX_UNITS];
    ArrivalBucket arr_buckets[SIM_MAX_PLANETS];
    int32_t dirty_planets[SIM_MAX_PLANETS];
    int32_t near_planets[SIM_MAX_PLANETS];
    double p_min_r[SIM_MAX_PLANETS];
    double p_min_r2[SIM_MAX_PLANETS];
    double p_land_r[SIM_MAX_PLANETS];
    double p_land_r2_guard[SIM_MAX_PLANETS];
    double p_prod_sub[SIM_MAX_PLANETS];
    int32_t tgt_head[SIM_MAX_PLANETS];
    int32_t grp_head[SIM_MAX_FLEETS];
    int32_t grp_tail[SIM_MAX_FLEETS];
    int32_t grp_cnt[SIM_MAX_FLEETS];
    int32_t grp_owner[SIM_MAX_FLEETS];
    int32_t grp_next[SIM_MAX_FLEETS];
    int32_t fl_next[SIM_MAX_FLEETS];
    int32_t grp_uids[SIM_MAX_UNITS];
    double grp_x[SIM_MAX_UNITS];
    double grp_y[SIM_MAX_UNITS];
};

static inline double g3_effective_dt(double sub_dt) {
    const double x = std::max(1.0, 60.0 * sub_dt);
    const double y = 0.9402128 + (1.016817 - 0.9402128) / (1.0 + std::pow(x / 3.109748, 1.120355));
    return sub_dt * y;
}

static inline int32_t g3_team_of(int32_t owner, const int32_t* player_team) {
    if (owner <= 0) return 0;
    if (player_team && owner < g3_modes::MAX_PLAYERS) {
        return player_team[owner];
    }
    return owner;
}

static inline int32_t physical_ship_count_g3_cpp(double ships) {
    if (ships < 1.0 - TIE_EPS) return 0;
    const double cap = std::min(ships, std::sqrt(17.0 * ships));
    const double floored = std::floor(cap);
    const int32_t parts = (floored > 2000000000.0) ? 2000000000 : static_cast<int32_t>(floored);
    return parts < 1 ? 1 : parts;
}

static inline uint64_t splitmix64_cpp(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t fleet_spawn_seed_cpp(int32_t units, int32_t owner, int32_t fleet, int32_t source, int32_t target) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    const uint64_t vals[5] = {
        static_cast<uint64_t>(static_cast<uint32_t>(units)),
        static_cast<uint64_t>(static_cast<uint32_t>(owner)),
        static_cast<uint64_t>(static_cast<uint32_t>(fleet)),
        static_cast<uint64_t>(static_cast<uint32_t>(source)),
        static_cast<uint64_t>(static_cast<uint32_t>(target)),
    };
    for (uint64_t v : vals) {
        h = splitmix64_cpp(h ^ v);
    }
    return h;
}

static inline int64_t isqrt64_cpp(int64_t v) {
    if (v <= 0) return 0;
    int64_t s = static_cast<int64_t>(std::sqrt(static_cast<double>(v)));
    while (s * s > v) --s;
    while ((s + 1) * (s + 1) <= v) ++s;
    return s;
}

static inline int64_t div_away64_cpp(int64_t a, int64_t b) {
    if (a < 0) return -((-a + b - 1) / b);
    return (a + b - 1) / b;
}

static void spawn_fleet_units_g3_core_cpp(
    int32_t parts,
    int32_t owner,
    int32_t fid,
    int32_t src_id,
    int32_t dst_id,
    double sx,
    double sy,
    double sr,
    double tx,
    double ty,
    double ship_radius,
    double fleet_speed,
    int64_t* __restrict__ pos_x,
    int64_t* __restrict__ pos_y,
    int32_t* __restrict__ order,
    double* out_ux,
    double* out_uy,
    double* out_uhx,
    double* out_uhy,
    double* out_upx,
    double* out_upy,
    double& out_cx,
    double& out_cy,
    double& out_radius
) {
    constexpr int64_t fx = 256;
    constexpr double spawn_gap = 1.0;
    constexpr double spawn_lead = 5.0;
    constexpr int32_t settle_passes = 256;

    const int64_t px = static_cast<int64_t>(sx * fx);
    const int64_t py = static_cast<int64_t>(sy * fx);
    const int64_t r = static_cast<int64_t>(sr * fx);

    int64_t ux_v = fx;
    int64_t uy_v = 0;
    const int64_t dx = static_cast<int64_t>(tx * fx) - px;
    const int64_t dy = static_cast<int64_t>(ty * fx) - py;
    const int64_t d0 = isqrt64_cpp(dx * dx + dy * dy);
    if (d0 > 0) {
        ux_v = dx * fx / d0;
        uy_v = dy * fx / d0;
    }
    const int64_t lead = static_cast<int64_t>(spawn_lead * fx);

    uint64_t rng_state = fleet_spawn_seed_cpp(parts, owner, fid, src_id, dst_id);
    auto next_intn = [&](int64_t n) -> int64_t {
        rng_state = splitmix64_cpp(rng_state);
        return static_cast<int64_t>(rng_state % static_cast<uint64_t>(n));
    };

    const int64_t edge = r + lead;
    const int64_t cx_i = ux_v * edge / fx;
    const int64_t cy_i = uy_v * edge / fx;
    const int64_t blast = static_cast<int64_t>(ship_radius * std::sqrt(static_cast<double>(parts)) * fx);
    const int64_t blast2 = blast * blast;

    for (int32_t i = 0; i < parts; ++i) {
        while (true) {
            const int64_t ix = (next_intn(2000) - 1000) * blast / 1000;
            const int64_t iy = (next_intn(2000) - 1000) * blast / 1000;
            if (ix * ix + iy * iy <= blast2) {
                pos_x[i] = cx_i + ix;
                pos_y[i] = cy_i + iy;
                break;
            }
        }
        order[i] = i;
    }

    const int64_t min_d = static_cast<int64_t>((2.0 * ship_radius + spawn_gap) * fx);
    const int64_t clear = r + static_cast<int64_t>((ship_radius + spawn_gap) * fx);
    const int64_t clear2 = clear * clear;
    const int64_t clear_p2 = clear + 2;
    const int64_t slack = static_cast<int64_t>(spawn_gap * fx / 2.0);
    const int64_t near_d = min_d - slack;
    const int64_t near_d2 = near_d * near_d;
    const int64_t inside_d2 = (clear - slack) * (clear - slack);

    for (int32_t pass = 0; pass < settle_passes; ++pass) {
        bool moved = false;
        if (pass == 0 && parts > 24) {
            std::sort(order, order + parts, [&](int32_t a, int32_t b) {
                const int64_t xa = pos_x[a];
                const int64_t xb = pos_x[b];
                if (xa != xb) return xa < xb;
                return a < b;
            });
        } else {
            // 4-byte insertion sort on order[]: exploits near-sorted order on pass >= 1
            // while preserving exact strict total order (pos_x[idx], idx).
            for (int32_t a = 1; a < parts; ++a) {
                const int32_t key = order[a];
                const int64_t kx = pos_x[key];
                int32_t b = a - 1;
                while (b >= 0) {
                    const int32_t ob = order[b];
                    const int64_t xb = pos_x[ob];
                    if (xb < kx || (xb == kx && ob < key)) break;
                    order[b + 1] = ob;
                    --b;
                }
                order[b + 1] = key;
            }
        }
        for (int32_t oi = 0; oi < parts; ++oi) {
            const int32_t i = order[oi];
            int64_t xi = pos_x[i];
            int64_t yi = pos_y[i];
            for (int32_t oj = oi + 1; oj < parts; ++oj) {
                const int32_t j = order[oj];
                int64_t ddx = pos_x[j] - xi;
                if (ddx >= min_d) break;
                int64_t ddy = pos_y[j] - yi;
                const int64_t dd = ddx * ddx + ddy * ddy;
                if (dd >= near_d2) continue;
                int64_t d = isqrt64_cpp(dd);
                if (d == 0) {
                    ddx = -uy_v;
                    ddy = ux_v;
                    d = fx;
                }
                const int64_t push = (min_d - d) / 2 + 1;
                const int64_t px_d = div_away64_cpp(ddx * push, d);
                const int64_t py_d = div_away64_cpp(ddy * push, d);
                xi -= px_d;
                yi -= py_d;
                pos_x[j] += px_d;
                pos_y[j] += py_d;
                moved = true;
            }
            pos_x[i] = xi;
            pos_y[i] = yi;
        }

        for (int32_t i = 0; i < parts; ++i) {
            int64_t pxi = pos_x[i];
            int64_t pyi = pos_y[i];
            if (pxi * pxi + pyi * pyi >= inside_d2) continue;
            moved = true;
            const int64_t along = (pxi * ux_v + pyi * uy_v) / fx;
            if (along < 0) {
                int64_t side = isqrt64_cpp(clear2 - along * along);
                if (pyi * ux_v - pxi * uy_v < 0) side = -side;
                const int64_t npx = (along * ux_v - side * uy_v) / fx;
                const int64_t npy = (along * uy_v + side * ux_v) / fx;
                pxi = npx;
                pyi = npy;
            }
            int64_t d = isqrt64_cpp(pxi * pxi + pyi * pyi);
            if (d == 0) {
                pxi = ux_v;
                pyi = uy_v;
                d = fx;
            }
            pos_x[i] = pxi * clear_p2 / d;
            pos_y[i] = pyi * clear_p2 / d;
        }
        if (!moved) break;
    }

    for (int32_t i = 0; i < parts; ++i) order[i] = i;
    std::sort(order, order + parts, [&](int32_t a, int32_t b) {
        const int64_t aa = pos_x[a] * ux_v + pos_y[a] * uy_v;
        const int64_t ab = pos_x[b] * ux_v + pos_y[b] * uy_v;
        if (aa != ab) return aa > ab;
        return a < b;
    });

    const int64_t lx = px - ux_v * lead / fx;
    const int64_t ly = py - uy_v * lead / fx;
    const double pre_step = fleet_speed * (1.0 / 40.0);

    double sum_x = 0.0, sum_y = 0.0;
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
    for (int32_t k = 0; k < parts; ++k) {
        const int32_t i = order[k];
        double x = static_cast<double>(lx + pos_x[i]) / static_cast<double>(fx);
        double y = static_cast<double>(ly + pos_y[i]) / static_cast<double>(fx);
        double ppx = x, ppy = y;
        double hx = 1.0, hy = 0.0;
        for (int32_t stp = 0; stp < 6; ++stp) {
            ppx = x;
            ppy = y;
            const double hdx = tx - x;
            const double hdy = ty - y;
            const double hd2 = hdx * hdx + hdy * hdy;
            if (hd2 > EPS_DIST2) {
                const double hd = std::sqrt(hd2);
                hx = hdx / hd;
                hy = hdy / hd;
            }
            x += hx * pre_step;
            y += hy * pre_step;
        }
        out_ux[k] = x;
        out_uy[k] = y;
        out_uhx[k] = hx;
        out_uhy[k] = hy;
        out_upx[k] = ppx;
        out_upy[k] = ppy;
        sum_x += x;
        sum_y += y;
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }
    out_cx = sum_x / static_cast<double>(parts);
    out_cy = sum_y / static_cast<double>(parts);
    out_radius = G3_FLEET_RADIUS_BASE + (((max_x - min_x) + (max_y - min_y)) / 5.0);
}

#if defined(__GNUC__) || defined(__clang__)
#define SIM_NOINLINE __attribute__((noinline))
#else
#define SIM_NOINLINE
#endif

static SIM_NOINLINE void spawn_fleet_units_g3_med_cpp(
    int32_t parts,
    int32_t owner,
    int32_t fid,
    int32_t src_id,
    int32_t dst_id,
    double sx,
    double sy,
    double sr,
    double tx,
    double ty,
    double ship_radius,
    double fleet_speed,
    double* out_ux,
    double* out_uy,
    double* out_uhx,
    double* out_uhy,
    double* out_upx,
    double* out_upy,
    double& out_cx,
    double& out_cy,
    double& out_radius
) {
    constexpr int32_t kMaxStackParts = 512;
    int64_t pos_x[kMaxStackParts];
    int64_t pos_y[kMaxStackParts];
    int32_t order[kMaxStackParts];
    spawn_fleet_units_g3_core_cpp(
        parts, owner, fid, src_id, dst_id, sx, sy, sr, tx, ty, ship_radius, fleet_speed,
        pos_x, pos_y, order,
        out_ux, out_uy, out_uhx, out_uhy, out_upx, out_upy, out_cx, out_cy, out_radius
    );
}

static SIM_NOINLINE void spawn_fleet_units_g3_heap_cpp(
    int32_t parts,
    int32_t owner,
    int32_t fid,
    int32_t src_id,
    int32_t dst_id,
    double sx,
    double sy,
    double sr,
    double tx,
    double ty,
    double ship_radius,
    double fleet_speed,
    double* out_ux,
    double* out_uy,
    double* out_uhx,
    double* out_uhy,
    double* out_upx,
    double* out_upy,
    double& out_cx,
    double& out_cy,
    double& out_radius
) {
    std::vector<int64_t> pos_x(static_cast<size_t>(parts));
    std::vector<int64_t> pos_y(static_cast<size_t>(parts));
    std::vector<int32_t> order(static_cast<size_t>(parts));
    spawn_fleet_units_g3_core_cpp(
        parts, owner, fid, src_id, dst_id, sx, sy, sr, tx, ty, ship_radius, fleet_speed,
        pos_x.data(), pos_y.data(), order.data(),
        out_ux, out_uy, out_uhx, out_uhy, out_upx, out_upy, out_cx, out_cy, out_radius
    );
}

static void spawn_fleet_units_g3_cpp(
    int32_t parts,
    int32_t owner,
    int32_t fid,
    int32_t src_id,
    int32_t dst_id,
    double sx,
    double sy,
    double sr,
    double tx,
    double ty,
    double ship_radius,
    double fleet_speed,
    double* out_ux,
    double* out_uy,
    double* out_uhx,
    double* out_uhy,
    double* out_upx,
    double* out_upy,
    double& out_cx,
    double& out_cy,
    double& out_radius
) {
    if (parts <= 0) return;
    constexpr int32_t kSmallStackParts = 64;
    constexpr int32_t kMaxStackParts = 512;
    if (parts <= kSmallStackParts) {
        int64_t pos_x[kSmallStackParts];
        int64_t pos_y[kSmallStackParts];
        int32_t order[kSmallStackParts];
        spawn_fleet_units_g3_core_cpp(
            parts, owner, fid, src_id, dst_id, sx, sy, sr, tx, ty, ship_radius, fleet_speed,
            pos_x, pos_y, order,
            out_ux, out_uy, out_uhx, out_uhy, out_upx, out_upy, out_cx, out_cy, out_radius
        );
    } else if (parts <= kMaxStackParts) {
        spawn_fleet_units_g3_med_cpp(
            parts, owner, fid, src_id, dst_id, sx, sy, sr, tx, ty, ship_radius, fleet_speed,
            out_ux, out_uy, out_uhx, out_uhy, out_upx, out_upy, out_cx, out_cy, out_radius
        );
    } else {
        spawn_fleet_units_g3_heap_cpp(
            parts, owner, fid, src_id, dst_id, sx, sy, sr, tx, ty, ship_radius, fleet_speed,
            out_ux, out_uy, out_uhx, out_uhy, out_upx, out_upy, out_cx, out_cy, out_radius
        );
    }
}

#undef SIM_NOINLINE

static inline PhysicsScratch& get_physics_scratch() {
    static thread_local PhysicsScratch s;
    return s;
}

static inline double dist2d(double dx, double dy) {
    return std::sqrt(dx * dx + dy * dy);
}

static inline double spawn_hash_u01(uint32_t seed) {
    uint32_t x = seed;
    x ^= (x >> 16);
    x *= 0x7FEB352Du;
    x ^= (x >> 15);
    x *= 0x846CA68Bu;
    x ^= (x >> 16);
    return static_cast<double>(x) / 4294967296.0;
}

// Exact Galcon 2 / Galcon 3 physical_ship_count formula matching galcon/sim.py.
static inline int32_t physical_ship_count_cpp(
    double ships,
    double total_planet_ships,
    int32_t item_count,
    int32_t items_max = ITEMS_MAX,
    int32_t reserved = ITEMS_RESERVED
) {
    if (ships < 1.0 - TIE_EPS) {
        return 0;
    }
    int32_t avail = items_max - item_count - reserved;
    if (avail <= 0) {
        avail = 0;
    }
    avail /= 2;

    double parts_d = std::floor(ships);
    const double sqrt_cap = std::sqrt(17.0 * ships);
    if (sqrt_cap < parts_d) {
        parts_d = sqrt_cap;
    }
    parts_d = std::floor(parts_d);

    if (total_planet_ships > 0.0) {
        const double avail_cap = ((double)avail * ships) / total_planet_ships;
        if (avail_cap < parts_d) {
            parts_d = avail_cap;
        }
        parts_d = std::floor(parts_d);
    }

    if (parts_d > 2000000000.0) {
        parts_d = 2000000000.0;
    }
    const int32_t parts = (int32_t)parts_d;
    return parts < 1 ? 1 : parts;
}

template <bool CheckAlive, bool PairCap, bool TrackMaxOv = false>
static inline double separate_fleet_gs_core(
    int32_t start,
    int32_t end,
    double* __restrict__ ux,
    double* __restrict__ uy,
    const uint8_t* __restrict__ u_alive,
    double min_sep,
    double min_sep2,
    double half_k,
    double max_sep_push
) {
    double max_ov = 0.0;
    for (int32_t a = start; a < end; ++a) {
        if constexpr (CheckAlive) {
            if (!u_alive[a]) continue;
        }
        double ax = ux[a];
        double ay = uy[a];
        for (int32_t b = a + 1; b < end; ++b) {
            if constexpr (CheckAlive) {
                if (!u_alive[b]) continue;
            }
            const double dx = ux[b] - ax;
            const double dy = uy[b] - ay;
            const double d2 = dx * dx + dy * dy;
            if (d2 < min_sep2) {
                double nx, ny, dist;
                if (d2 > EPS_DIST2) {
                    dist = std::sqrt(d2);
                    nx = dx / dist;
                    ny = dy / dist;
                } else {
                    dist = 0.0;
                    const double ang = GOLDEN_ANGLE * (double)((a - start) * 31 + (b - start) + 1);
                    nx = std::cos(ang);
                    ny = std::sin(ang);
                }
                const double ov = min_sep - dist;
                if constexpr (TrackMaxOv) {
                    if (ov > max_ov) max_ov = ov;
                }
                double push = half_k * ov;
                if constexpr (PairCap) {
                    if (push > max_sep_push) push = max_sep_push;
                }
                const double px_d = nx * push;
                const double py_d = ny * push;
                ax -= px_d;
                ay -= py_d;
                ux[b] += px_d;
                uy[b] += py_d;
            }
        }
        ux[a] = ax;
        uy[a] = ay;
    }
    return max_ov;
}

template <bool CheckAlive, bool PairCap>
static inline void separate_fleet_gs(
    int32_t start,
    int32_t end,
    double* __restrict__ ux,
    double* __restrict__ uy,
    const uint8_t* __restrict__ u_alive,
    double min_sep,
    double min_sep2,
    double half_k,
    double max_sep_push
) {
    separate_fleet_gs_core<CheckAlive, PairCap, false>(
        start, end, ux, uy, u_alive, min_sep, min_sep2, half_k, max_sep_push
    );
}

// Bit-exact fleet-slice dynamic AABB Gauss-Seidel separation for multi-fleet target groups.
// Each fleet slice [sl_start[c], sl_end[c]) maintains a conservative enclosing AABB updated
// whenever any unit inside that slice moves. Any unit `a` whose distance to slice `cb`'s AABB
// is >= min_sep skips all units in `cb` in 4 comparisons while preserving exact (a, b) order.
template <bool PairCap>
static void separate_multi_fleet_gs(
    int32_t n_slices,
    const int32_t* __restrict__ sl_start,
    const int32_t* __restrict__ sl_end,
    double* __restrict__ sl_x0,
    double* __restrict__ sl_x1,
    double* __restrict__ sl_y0,
    double* __restrict__ sl_y1,
    double* __restrict__ ux,
    double* __restrict__ uy,
    double min_sep,
    double min_sep2,
    double half_k,
    double max_sep_push
) {
    for (int32_t ca = 0; ca < n_slices; ++ca) {
        const int32_t sa = sl_start[ca];
        const int32_t ea = sl_end[ca];
        double ax0 = sl_x0[ca], ax1 = sl_x1[ca], ay0 = sl_y0[ca], ay1 = sl_y1[ca];
        for (int32_t a = sa; a < ea; ++a) {
            double ax = ux[a];
            double ay = uy[a];
            // 1. Remainder of own fleet slice
            for (int32_t b = a + 1; b < ea; ++b) {
                const double dx = ux[b] - ax;
                const double dy = uy[b] - ay;
                const double d2 = dx * dx + dy * dy;
                if (d2 < min_sep2) {
                    double nx, ny, dist;
                    if (d2 > EPS_DIST2) {
                        dist = std::sqrt(d2);
                        nx = dx / dist;
                        ny = dy / dist;
                    } else {
                        dist = 0.0;
                        const double ang = GOLDEN_ANGLE * (double)(a * 31 + b + 1);
                        nx = std::cos(ang);
                        ny = std::sin(ang);
                    }
                    double push = half_k * (min_sep - dist);
                    if constexpr (PairCap) {
                        if (push > max_sep_push) push = max_sep_push;
                    }
                    const double px_d = nx * push;
                    const double py_d = ny * push;
                    ax -= px_d;
                    ay -= py_d;
                    const double nbx = ux[b] + px_d;
                    const double nby = uy[b] + py_d;
                    ux[b] = nbx;
                    uy[b] = nby;
                    if (nbx < ax0) ax0 = nbx;
                    if (nbx > ax1) ax1 = nbx;
                    if (nby < ay0) ay0 = nby;
                    if (nby > ay1) ay1 = nby;
                }
            }
            // 2. Subsequent fleet slices screened by dynamic AABB
            for (int32_t cb = ca + 1; cb < n_slices; ++cb) {
                if (ax + min_sep <= sl_x0[cb] || ax - min_sep >= sl_x1[cb] ||
                    ay + min_sep <= sl_y0[cb] || ay - min_sep >= sl_y1[cb]) {
                    continue;
                }
                const int32_t sb = sl_start[cb];
                const int32_t eb = sl_end[cb];
                double cx0 = sl_x0[cb], cx1 = sl_x1[cb], cy0 = sl_y0[cb], cy1 = sl_y1[cb];
                for (int32_t b = sb; b < eb; ++b) {
                    const double dx = ux[b] - ax;
                    const double dy = uy[b] - ay;
                    const double d2 = dx * dx + dy * dy;
                    if (d2 < min_sep2) {
                        double nx, ny, dist;
                        if (d2 > EPS_DIST2) {
                            dist = std::sqrt(d2);
                            nx = dx / dist;
                            ny = dy / dist;
                        } else {
                            dist = 0.0;
                            const double ang = GOLDEN_ANGLE * (double)(a * 31 + b + 1);
                            nx = std::cos(ang);
                            ny = std::sin(ang);
                        }
                        double push = half_k * (min_sep - dist);
                        if constexpr (PairCap) {
                            if (push > max_sep_push) push = max_sep_push;
                        }
                        const double px_d = nx * push;
                        const double py_d = ny * push;
                        ax -= px_d;
                        ay -= py_d;
                        const double nbx = ux[b] + px_d;
                        const double nby = uy[b] + py_d;
                        ux[b] = nbx;
                        uy[b] = nby;
                        if (nbx < cx0) cx0 = nbx;
                        if (nbx > cx1) cx1 = nbx;
                        if (nby < cy0) cy0 = nby;
                        if (nby > cy1) cy1 = nby;
                    }
                }
                sl_x0[cb] = cx0;
                sl_x1[cb] = cx1;
                sl_y0[cb] = cy0;
                sl_y1[cb] = cy1;
            }
            ux[a] = ax;
            uy[a] = ay;
        }
        sl_x0[ca] = ax0;
        sl_x1[ca] = ax1;
        sl_y0[ca] = ay0;
        sl_y1[ca] = ay1;
    }
}

static void separate_multi_fleet_jacobi(
    int32_t n_slices,
    const int32_t* __restrict__ sl_start,
    const int32_t* __restrict__ sl_end,
    const double* __restrict__ sl_x0,
    const double* __restrict__ sl_x1,
    const double* __restrict__ sl_y0,
    const double* __restrict__ sl_y1,
    const double* __restrict__ ux,
    const double* __restrict__ uy,
    double* __restrict__ tmp_x,
    double* __restrict__ tmp_y,
    double min_sep,
    double min_sep2,
    double half_k
) {
    for (int32_t ca = 0; ca < n_slices; ++ca) {
        const int32_t sa = sl_start[ca];
        const int32_t ea = sl_end[ca];
        for (int32_t a = sa; a < ea; ++a) {
            const double ax = ux[a];
            const double ay = uy[a];
            for (int32_t b = a + 1; b < ea; ++b) {
                const double dx = ux[b] - ax;
                const double dy = uy[b] - ay;
                const double d2 = dx * dx + dy * dy;
                if (d2 < min_sep2) {
                    double nx, ny, dist;
                    if (d2 > EPS_DIST2) {
                        dist = std::sqrt(d2);
                        nx = dx / dist;
                        ny = dy / dist;
                    } else {
                        dist = 0.0;
                        const double ang = GOLDEN_ANGLE * (double)(a * 31 + b + 1);
                        nx = std::cos(ang);
                        ny = std::sin(ang);
                    }
                    const double push = half_k * (min_sep - dist);
                    tmp_x[a] -= nx * push;
                    tmp_y[a] -= ny * push;
                    tmp_x[b] += nx * push;
                    tmp_y[b] += ny * push;
                }
            }
            for (int32_t cb = ca + 1; cb < n_slices; ++cb) {
                if (ax + min_sep <= sl_x0[cb] || ax - min_sep >= sl_x1[cb] ||
                    ay + min_sep <= sl_y0[cb] || ay - min_sep >= sl_y1[cb]) {
                    continue;
                }
                const int32_t sb = sl_start[cb];
                const int32_t eb = sl_end[cb];
                for (int32_t b = sb; b < eb; ++b) {
                    const double dx = ux[b] - ax;
                    const double dy = uy[b] - ay;
                    const double d2 = dx * dx + dy * dy;
                    if (d2 < min_sep2) {
                        double nx, ny, dist;
                        if (d2 > EPS_DIST2) {
                            dist = std::sqrt(d2);
                            nx = dx / dist;
                            ny = dy / dist;
                        } else {
                            dist = 0.0;
                            const double ang = GOLDEN_ANGLE * (double)(a * 31 + b + 1);
                            nx = std::cos(ang);
                            ny = std::sin(ang);
                        }
                        const double push = half_k * (min_sep - dist);
                        tmp_x[a] -= nx * push;
                        tmp_y[a] -= ny * push;
                        tmp_x[b] += nx * push;
                        tmp_y[b] += ny * push;
                    }
                }
            }
        }
    }
}

template <bool CheckAlive>
static inline void separate_fleet_jacobi_scalar(
    int32_t start,
    int32_t end,
    const double* __restrict__ ux,
    const double* __restrict__ uy,
    const uint8_t* __restrict__ u_alive,
    double* __restrict__ tmp_x,
    double* __restrict__ tmp_y,
    double min_sep,
    double min_sep2,
    double half_k
) {
    for (int32_t a = start; a < end; ++a) {
        if constexpr (CheckAlive) {
            if (!u_alive[a]) continue;
        }
        const double ax = ux[a];
        const double ay = uy[a];
        for (int32_t b = a + 1; b < end; ++b) {
            if constexpr (CheckAlive) {
                if (!u_alive[b]) continue;
            }
            const double dx = ux[b] - ax;
            const double dy = uy[b] - ay;
            const double d2 = dx * dx + dy * dy;
            if (d2 < min_sep2) {
                double nx, ny, dist;
                if (d2 > EPS_DIST2) {
                    dist = std::sqrt(d2);
                    nx = dx / dist;
                    ny = dy / dist;
                } else {
                    dist = 0.0;
                    const double ang = GOLDEN_ANGLE * (double)((a - start) * 31 + (b - start) + 1);
                    nx = std::cos(ang);
                    ny = std::sin(ang);
                }
                const double push = half_k * (min_sep - dist);
                tmp_x[a] -= nx * push;
                tmp_y[a] -= ny * push;
                tmp_x[b] += nx * push;
                tmp_y[b] += ny * push;
            }
        }
    }
}

// Core physics step operating on flat SoA arrays.
// Shared identically by both step_physics_cpp() and SimState::step_one_tick().
//
// sep_mode:
//   0 = Gauss-Seidel pairwise pushout (optional per-pair cap if max_sep_push > 0)
//   1 = Gauss-Seidel pairwise pushout + per-ship substep total displacement cap (default)
//   2 = Jacobi pairwise pushout (optional per-ship cap)
//
// obstacle_escape_eps:
//   0.0 = pure radial pushout
//   >0  = tiny deterministic tangential nudge only when a unit is near-antipodal
//         to target on an obstacle planet (dot(radial, to_target) < -0.995)
static int32_t run_physics_substeps_core(
    int32_t n_planets,
    int32_t* __restrict__ p_owner,
    double* __restrict__ p_ships,
    const double* __restrict__ p_x,
    const double* __restrict__ p_y,
    const double* __restrict__ p_prod,
    const double* __restrict__ p_radius,
    int32_t n_fleets,
    const int32_t* __restrict__ fl_owner,
    const int32_t* __restrict__ fl_target_idx,
    double* __restrict__ fl_spu,
    int32_t* __restrict__ fl_unit_start,
    int32_t* __restrict__ fl_unit_count,
    double* __restrict__ fl_out_ships,
    double* __restrict__ fl_out_cx,
    double* __restrict__ fl_out_cy,
    double* __restrict__ fl_out_radius,
    int32_t total_units,
    double* __restrict__ ux,
    double* __restrict__ uy,
    double* __restrict__ uhx,
    double* __restrict__ uhy,
    double* __restrict__ u_px,
    double* __restrict__ u_py,
    int32_t* __restrict__ u_age,
    int32_t* __restrict__ u_uid,
    double* __restrict__ u_turn_rate,
    double* __restrict__ u_turn_clock,
    double tick_dt,
    double fleet_speed,
    int32_t substeps,
    double ship_radius,
    double sep_stiffness,
    double max_sep_push,
    int32_t sep_mode,
    double prod_divisor,
    double obstacle_escape_eps,
    double turn_rate,
    double turn_min_speed_factor,
    // Scratch buffers
    uint8_t* __restrict__ u_alive,
    int32_t* __restrict__ fl_alive_cnt,
    double* __restrict__ tmp_x,
    double* __restrict__ tmp_y,
    ArrivalBucket* __restrict__ arr_buckets,
    int32_t* __restrict__ dirty_planets,
    int32_t* __restrict__ near_planets,
    double* __restrict__ p_min_r,
    double* __restrict__ p_min_r2,
    double* __restrict__ p_land_r,
    double* __restrict__ p_land_r2_guard,
    double* __restrict__ p_prod_sub,
    int32_t* __restrict__ tgt_head,
    int32_t* __restrict__ grp_head,
    int32_t* __restrict__ grp_tail,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ grp_owner,
    int32_t* __restrict__ grp_next,
    int32_t* __restrict__ fl_next,
    int32_t* __restrict__ grp_uids,
    double* __restrict__ grp_x,
    double* __restrict__ grp_y,
    int32_t n_ticks,
    bool (*on_tick_end)(void*),
    void* tick_ctx,
    int32_t* __restrict__ u_slide_planet = nullptr,
    int32_t* __restrict__ u_collide_planet = nullptr,
    const int32_t* __restrict__ p_flags = nullptr,
    const int32_t* __restrict__ player_team = nullptr,
    int32_t rules_mode = 0,
    int32_t use_tangent_slide = 0,
    double ship_sep_dist = DEFAULT_SHIP_SEP_DIST,
    double stuck_jitter_seconds = 1.20,
    int32_t tick_rate_correction = 0,
    double fleet_radius_base = 0.0
) {
    if (n_planets <= 0 || n_ticks <= 0) return 0;
    if (substeps < 1) substeps = 1;

    const double nom_sub_dt = tick_dt / (double)substeps;
    const double sub_dt = tick_rate_correction ? g3_effective_dt(nom_sub_dt) : nom_sub_dt;

    // Fast path when no fleets exist: only planet production runs across substeps.
    if (n_fleets <= 0) {
        for (int32_t p = 0; p < n_planets; ++p) {
            p_prod_sub[p] = (p_prod[p] / prod_divisor) * sub_dt;
        }
        for (int32_t t = 0; t < n_ticks; ++t) {
            for (int32_t s = 0; s < substeps; ++s) {
                for (int32_t p = 0; p < n_planets; ++p) {
                    if (p_owner[p] > 0) {
                        p_ships[p] += p_prod_sub[p];
                    }
                }
            }
            if (on_tick_end && on_tick_end(tick_ctx)) {
                break;
            }
        }
        return 0;
    }

    const double sub_step_dist = fleet_speed * sub_dt;
    const double min_sep = ship_sep_dist;
    const double min_sep2 = min_sep * min_sep;
    const double half_k = 0.5 * sep_stiffness;
    const double max_turn = turn_rate * sub_dt;
    const bool instant_turn = (turn_rate <= 0.0) || (max_turn >= PI);
    const double cos_max = instant_turn ? -2.0 : std::cos(max_turn);
    const double sin_max = instant_turn ? 0.0 : std::sin(max_turn);
    int32_t stuck_jitter_mod = STUCK_JITTER_MOD;
    if (rules_mode != 0) {
        stuck_jitter_mod = static_cast<int32_t>(std::floor(stuck_jitter_seconds / nom_sub_dt + 0.5));
        if (stuck_jitter_mod < 1) stuck_jitter_mod = 1;
    }
    bool has_shared_teams = false;
    if (player_team != nullptr) {
        for (int32_t pi = 1; pi < g3_modes::MAX_PLAYERS; ++pi) {
            if (player_team[pi] != pi && player_team[pi] != 0) {
                has_shared_teams = true;
                break;
            }
        }
    }

    double max_mr = 0.0;
    for (int32_t p = 0; p < n_planets; ++p) {
        const double mr = p_radius[p] + ship_radius;
        if (mr > max_mr) max_mr = mr;
        p_min_r[p] = mr;
        p_min_r2[p] = mr * mr;
        const double lr = mr + ARRIVAL_EPS;
        p_land_r[p] = lr;
        const double lrg = lr + 1e-6;
        p_land_r2_guard[p] = lrg * lrg;
        p_prod_sub[p] = (p_prod[p] / prod_divisor) * sub_dt;
        arr_buckets[p].count = 0;
    }

    if (total_units > 0) {
        std::memset(u_alive, 1, (size_t)total_units);
    }
    int32_t active_fleets = 0;
    for (int32_t f = 0; f < n_fleets; ++f) {
        fl_alive_cnt[f] = fl_unit_count[f];
        if (fl_unit_count[f] > 0) ++active_fleets;
    }

    // Group fleets by (owner, target planet index) preserving ascending fleet index order.
    // Real Galcon 2 (collide_do @0x43db40) keys unit separation by ((owner << 12) | target) << 8,
    // so opposing-owner fleets converging on the same planet pass through each other.
    for (int32_t p = 0; p < n_planets; ++p) {
        tgt_head[p] = -1;
    }
    int32_t n_groups = 0;
    for (int32_t f = 0; f < n_fleets; ++f) {
        fl_next[f] = -1;
        const int32_t tgt = fl_target_idx[f];
        if (tgt < 0 || tgt >= n_planets) continue;
        const int32_t own = fl_owner[f];
        int32_t g = tgt_head[tgt];
        while (g >= 0 && grp_owner[g] != own) {
            g = grp_next[g];
        }
        if (g < 0) {
            g = n_groups++;
            grp_owner[g] = own;
            grp_head[g] = f;
            grp_tail[g] = f;
            grp_cnt[g] = 1;
            grp_next[g] = tgt_head[tgt];
            tgt_head[tgt] = g;
        } else {
            fl_next[grp_tail[g]] = f;
            grp_tail[g] = f;
            grp_cnt[g] += 1;
        }
    }

    for (int32_t t = 0; t < n_ticks; ++t) {
        if (active_fleets <= 0) {
            for (int32_t s = 0; s < substeps; ++s) {
                for (int32_t p = 0; p < n_planets; ++p) {
                    if (p_owner[p] > 0) {
                        p_ships[p] += p_prod_sub[p];
                    }
                }
            }
            if (on_tick_end && on_tick_end(tick_ctx)) {
                break;
            }
            continue;
        }

        for (int32_t s = 0; s < substeps; ++s) {
        // 1. Production on owned planets
        for (int32_t p = 0; p < n_planets; ++p) {
            if (p_owner[p] > 0) {
                p_ships[p] += p_prod_sub[p];
            }
        }

        // 2. Exact Galcon 2 sys_loop (@0x442e40) order:
        //    unit_loop (move -> touch-to-land) then collide_loop (planet pushout -> ship separation).
        int32_t n_dirty = 0;

        for (int32_t f = 0; f < n_fleets; ++f) {
            const int32_t alive_c = fl_alive_cnt[f];
            if (alive_c <= 0) continue;
            const int32_t tgt = fl_target_idx[f];
            if (tgt < 0 || tgt >= n_planets) {
                fl_alive_cnt[f] = 0;
                continue;
            }
            const double tx = p_x[tgt];
            const double ty = p_y[tgt];
            const int32_t start = fl_unit_start[f];
            const int32_t cnt = fl_unit_count[f];
            const int32_t end = start + cnt;
            const bool all_alive = (alive_c == cnt);

            // Step 2a: stuck-unit jitter + move toward target with heading turn limit + tangent slide + fleet AABB
            double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
            const double stuck_thresh = sub_step_dist / STUCK_DIST_DIVISOR;
            for (int32_t u = start; u < end; ++u) {
                if (!all_alive && !u_alive[u]) continue;
                double x = ux[u];
                double y = uy[u];
                if (u_age && u_age[u] > 0) {
                    if (std::fabs(x - u_px[u]) + std::fabs(y - u_py[u]) < stuck_thresh
                        && ((u_uid[u] + u_age[u]) % stuck_jitter_mod) == 0) {
                        const uint32_t hseed = static_cast<uint32_t>(u_uid[u]) * 1000003u
                                             ^ static_cast<uint32_t>(u_age[u]) * 2654435761u;
                        x += (spawn_hash_u01(hseed + 1u) * 2.0 - 1.0) * sub_step_dist;
                        y += (spawn_hash_u01(hseed + 2u) * 2.0 - 1.0) * sub_step_dist;
                    }
                }
                if (u_px) {
                    u_px[u] = x;
                    u_py[u] = y;
                }
                if (use_tangent_slide && u_slide_planet && u_collide_planet) {
                    const int32_t cp = u_collide_planet[u];
                    if (cp >= 0) {
                        u_slide_planet[u] = cp;
                    }
                    u_collide_planet[u] = -1;
                }
                const double dx = tx - x;
                const double dy = ty - y;
                const double dist = dist2d(dx, dy);
                if (dist > 0.0) {
                    const double des_x = dx / dist;
                    const double des_y = dy / dist;
                    double hx = uhx[u];
                    double hy = uhy[u];
                    const double dot = hx * des_x + hy * des_y;
                    const double u_tr = u_turn_rate ? u_turn_rate[u] : turn_rate;
                    double u_cos = cos_max;
                    double u_sin = sin_max;
                    bool u_instant = instant_turn;
                    if (u_tr != turn_rate) {
                        const double u_max_turn = u_tr * sub_dt;
                        u_instant = (u_tr <= 0.0) || (u_max_turn >= PI);
                        if (!u_instant) {
                            u_cos = std::cos(u_max_turn);
                            u_sin = std::sin(u_max_turn);
                        }
                    }
                    const bool can_snap = (u_instant || dot >= u_cos);
                    double step = sub_step_dist;
                    if (can_snap) {
                        hx = des_x;
                        hy = des_y;
                        if (u_turn_clock) u_turn_clock[u] = 0.0;
                    } else {
                        const double cross = hx * des_y - hy * des_x;
                        const double turn_sign = (cross >= 0.0) ? 1.0 : -1.0;
                        const double s_rot = turn_sign * u_sin;
                        const double nhx = hx * u_cos - hy * s_rot;
                        const double nhy = hx * s_rot + hy * u_cos;
                        const double hn = dist2d(nhx, nhy);
                        if (hn > 0.0) {
                            hx = nhx / hn;
                            hy = nhy / hn;
                        } else {
                            hx = des_x;
                            hy = des_y;
                        }
                        if (u_turn_clock) {
                            const double tc = u_turn_clock[u] + sub_dt;
                            u_turn_clock[u] = tc;
                            if (tc > 1.0 && u_turn_rate) {
                                u_turn_rate[u] = u_tr + sub_dt * TURN_ESCALATE_PER_SEC;
                            }
                        }
                        const double align = hx * des_x + hy * des_y;
                        const double speed_scale =
                            turn_min_speed_factor + (1.0 - turn_min_speed_factor) * (align > 0.0 ? align : 0.0);
                        step = sub_step_dist * speed_scale;
                    }
                    double vx = hx;
                    double vy = hy;
                    bool sliding_active = false;
                    if (use_tangent_slide && u_slide_planet) {
                        const int32_t sp = u_slide_planet[u];
                        if (sp >= 0 && sp != tgt) {
                            const double rx = x - p_x[sp];
                            const double ry = y - p_y[sp];
                            const double d_sp = dist2d(rx, ry);
                            if (d_sp > ship_radius + p_radius[sp] + 1.0) {
                                u_slide_planet[u] = -1;
                            } else {
                                sliding_active = true;
                                if (d_sp > 1e-9 && (vx * rx + vy * ry) < 0.0) {
                                    double tx_s = -ry / d_sp;
                                    double ty_s = rx / d_sp;
                                    double along = vx * tx_s + vy * ty_s;
                                    if (along < 0.0) {
                                        tx_s = -tx_s;
                                        ty_s = -ty_s;
                                        along = -along;
                                    }
                                    const double slide_speed = (1.0 + along * along * along) * 0.5;
                                    vx = tx_s * slide_speed;
                                    vy = ty_s * slide_speed;
                                }
                            }
                        }
                    }
                    if (!sliding_active && can_snap && dist <= step) {
                        x = tx;
                        y = ty;
                    } else {
                        x += vx * step;
                        y += vy * step;
                    }
                    uhx[u] = hx;
                    uhy[u] = hy;
                    ux[u] = x;
                    uy[u] = y;
                }
                if (u_age) ++u_age[u];
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }

            // Step 2b: Touch-to-land check (before collide_loop, matching real G2 unit_loop @0x453e50)
            int32_t alive_left = alive_c;
            const double land_r = p_land_r[tgt];
            const double land_r_g = land_r + 1e-6;
            if (max_x >= tx - land_r_g && min_x <= tx + land_r_g &&
                max_y >= ty - land_r_g && min_y <= ty + land_r_g) {
                const double land_r2_g = p_land_r2_guard[tgt];
                const int32_t owner = fl_owner[f];
                const double spu = fl_spu[f];

                for (int32_t u = start; u < end; ++u) {
                    if (!all_alive && !u_alive[u]) continue;
                    const double dx = tx - ux[u];
                    const double dy = ty - uy[u];
                    const double d2 = dx * dx + dy * dy;
                    if (d2 <= land_r2_g && std::sqrt(d2) <= land_r) {
                        u_alive[u] = 0;
                        --alive_left;

                        ArrivalBucket& b = arr_buckets[tgt];
                        if (b.count == 0) {
                            dirty_planets[n_dirty++] = tgt;
                            if (p_ships[tgt] > 0.0) {
                                b.owners[0] = p_owner[tgt];
                                b.ships[0] = p_ships[tgt];
                                b.count = 1;
                            }
                        }
                        bool found = false;
                        for (int32_t k = 0; k < b.count; ++k) {
                            if (b.owners[k] == owner) {
                                b.ships[k] += spu;
                                found = true;
                                break;
                            }
                        }
                        if (!found && b.count < MAX_ARR_OWNERS) {
                            b.owners[b.count] = owner;
                            b.ships[b.count] = spu;
                            b.count++;
                        }
                    }
                }
                fl_alive_cnt[f] = alive_left;
            }
            if (alive_left <= 0) continue;
            const bool all_alive_after = (alive_left == cnt);

            // Step 3: collide_loop phase 1 - Planet collider radial pushout (exact AABB broadphase)
            bool any_exact_hit = false;
            for (int32_t p = 0; p < n_planets; ++p) {
                if (p == tgt) continue;
                const double mr = p_min_r[p];
                if (p_x[p] + mr >= min_x && p_x[p] - mr <= max_x &&
                    p_y[p] + mr >= min_y && p_y[p] - mr <= max_y) {
                    any_exact_hit = true;
                    break;
                }
            }

            if (any_exact_hit) {
                int32_t n_near = 0;
                const double pad_min_x = min_x - max_mr;
                const double pad_max_x = max_x + max_mr;
                const double pad_min_y = min_y - max_mr;
                const double pad_max_y = max_y + max_mr;
                for (int32_t p = 0; p < n_planets; ++p) {
                    if (p == tgt) continue;
                    const double mr = p_min_r[p];
                    if (p_x[p] + mr >= pad_min_x && p_x[p] - mr <= pad_max_x &&
                        p_y[p] + mr >= pad_min_y && p_y[p] - mr <= pad_max_y) {
                        near_planets[n_near++] = p;
                    }
                }
                for (int32_t u = start; u < end; ++u) {
                    if (!all_alive_after && !u_alive[u]) continue;
                    double x = ux[u];
                    double y = uy[u];
                    for (int32_t ni = 0; ni < n_near; ++ni) {
                        const int32_t p = near_planets[ni];
                        const double dx = x - p_x[p];
                        const double dy = y - p_y[p];
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < p_min_r2[p]) {
                            if (use_tangent_slide && u_collide_planet) {
                                const int32_t prev_cp = u_collide_planet[u];
                                if (prev_cp < 0 || p_radius[p] > p_radius[prev_cp]) {
                                    u_collide_planet[u] = p;
                                }
                            }
                            const double mr = p_min_r[p];
                            if (d2 > EPS_DIST2) {
                                const double dist = std::sqrt(d2);
                                double nx = dx / dist;
                                double ny = dy / dist;
                                if (obstacle_escape_eps > 0.0) {
                                    const double tdx = tx - p_x[p];
                                    const double tdy = ty - p_y[p];
                                    const double td = std::sqrt(tdx * tdx + tdy * tdy);
                                    if (td > 1e-6) {
                                        const double tnx = tdx / td;
                                        const double tny = tdy / td;
                                        const double dot = nx * tnx + ny * tny;
                                        if (dot < ANTIPODE_DOT_THRESHOLD) {
                                            const double cross = tnx * ny - tny * nx;
                                            const double sign = (std::fabs(cross) > 1e-9)
                                                ? (cross > 0.0 ? 1.0 : -1.0)
                                                : ((((u - start) & 1) == 0) ? 1.0 : -1.0);
                                            nx += (-tny) * sign * obstacle_escape_eps;
                                            ny += (tnx) * sign * obstacle_escape_eps;
                                            const double nn = std::sqrt(nx * nx + ny * ny);
                                            nx /= nn;
                                            ny /= nn;
                                        }
                                    }
                                }
                                x = p_x[p] + nx * mr;
                                y = p_y[p] + ny * mr;
                            } else {
                                const double tdx = tx - p_x[p];
                                const double tdy = ty - p_y[p];
                                const double td2 = tdx * tdx + tdy * tdy;
                                if (td2 > EPS_DIST2) {
                                    const double td = std::sqrt(td2);
                                    x = p_x[p] + (tdx / td) * mr;
                                    y = p_y[p] + (tdy / td) * mr;
                                } else {
                                    x = p_x[p] + mr;
                                    y = p_y[p];
                                }
                            }
                        }
                    }
                    ux[u] = x;
                    uy[u] = y;
                }
            }
        }

        // Step 2c: Resolve gradual combat on planets with arrivals
        for (int32_t di = 0; di < n_dirty; ++di) {
            const int32_t p = dirty_planets[di];
            ArrivalBucket& b = arr_buckets[p];
            const int32_t cnt = b.count;
            const bool shielded = (p_flags != nullptr) && ((p_flags[p] & FLAG_SHIELD) != 0);
            if (shielded) {
                const int32_t pt = g3_team_of(p_owner[p], player_team);
                if (pt > 0) {
                    double new_ships = 0.0;
                    for (int32_t k = 0; k < cnt; ++k) {
                        if (g3_team_of(b.owners[k], player_team) == pt) {
                            new_ships += b.ships[k];
                        }
                    }
                    p_ships[p] = new_ships;
                }
            } else if (has_shared_teams && cnt >= 1) {
                int32_t tm_list[MAX_ARR_OWNERS];
                double tm_ships[MAX_ARR_OWNERS];
                int32_t tm_rep[MAX_ARR_OWNERS];
                double tm_rep_ships[MAX_ARR_OWNERS];
                int32_t n_tm = 0;
                const int32_t cur_own = p_owner[p];
                const int32_t cur_tm = g3_team_of(cur_own, player_team);
                for (int32_t k = 0; k < cnt; ++k) {
                    const int32_t o = b.owners[k];
                    const double v = b.ships[k];
                    const int32_t tm = g3_team_of(o, player_team);
                    int32_t ti = -1;
                    for (int32_t m = 0; m < n_tm; ++m) {
                        if (tm_list[m] == tm) { ti = m; break; }
                    }
                    if (ti < 0 && n_tm < MAX_ARR_OWNERS) {
                        ti = n_tm++;
                        tm_list[ti] = tm;
                        tm_ships[ti] = 0.0;
                        tm_rep[ti] = o;
                        tm_rep_ships[ti] = -1.0;
                    }
                    if (ti >= 0) {
                        tm_ships[ti] += v;
                        if (o == cur_own && cur_own > 0) {
                            tm_rep[ti] = o;
                            tm_rep_ships[ti] = 1e300;
                        } else if (cur_tm == tm && cur_own > 0) {
                            tm_rep[ti] = cur_own;
                            tm_rep_ships[ti] = 1e300;
                        } else if (v > tm_rep_ships[ti] || (v == tm_rep_ships[ti] && o < tm_rep[ti])) {
                            tm_rep[ti] = o;
                            tm_rep_ships[ti] = v;
                        }
                    }
                }
                if (n_tm == 1) {
                    p_owner[p] = tm_rep[0];
                    p_ships[p] = tm_ships[0];
                } else if (n_tm >= 2) {
                    double top_v = -1.0, sec_v = -1.0;
                    int32_t top_rep = cur_own;
                    for (int32_t m = 0; m < n_tm; ++m) {
                        const double v = tm_ships[m];
                        if (v > top_v) {
                            sec_v = top_v;
                            top_v = v;
                            top_rep = tm_rep[m];
                        } else if (v > sec_v) {
                            sec_v = v;
                        }
                    }
                    if (std::fabs(top_v - sec_v) <= TIE_EPS) {
                        p_ships[p] = 0.0;
                    } else {
                        p_owner[p] = top_rep;
                        p_ships[p] = top_v - sec_v;
                    }
                }
            } else if (cnt == 1) {
                p_owner[p] = b.owners[0];
                p_ships[p] = b.ships[0];
            } else if (cnt >= 2) {
                double top_v = -1.0;
                double sec_v = -1.0;
                int32_t top_o = p_owner[p];
                for (int32_t k = 0; k < cnt; ++k) {
                    const double v = b.ships[k];
                    const int32_t o = b.owners[k];
                    if (v > top_v) {
                        sec_v = top_v;
                        top_v = v;
                        top_o = o;
                    } else if (v > sec_v) {
                        sec_v = v;
                    }
                }
                if (std::fabs(top_v - sec_v) <= TIE_EPS) {
                    p_ships[p] = 0.0;
                } else {
                    p_owner[p] = top_o;
                    p_ships[p] = top_v - sec_v;
                }
            }
            b.count = 0;
        }

        // Step 4: collide_loop phase 2 - Same-owner same-target ship-ship circle separation
        if (sep_stiffness > 0.0) {
            const bool ship_cap = (sep_mode == 1 && max_sep_push > 0.0);
            const bool pair_cap = (sep_mode == 0 && max_sep_push > 0.0);
            const double cap2 = (max_sep_push > 0.0) ? (max_sep_push * max_sep_push) : 0.0;

            for (int32_t g = 0; g < n_groups; ++g) {
                const int32_t nf_grp = grp_cnt[g];
                if (nf_grp <= 0) continue;

                if (nf_grp == 1) {
                    const int32_t f = grp_head[g];
                    const int32_t alive_c = fl_alive_cnt[f];
                    if (alive_c <= 1) continue;
                    const int32_t start = fl_unit_start[f];
                    const int32_t cnt = fl_unit_count[f];
                    const int32_t end = start + cnt;
                    const bool all_alive = (alive_c == cnt);

                    if (sep_mode == 2) {
                        for (int32_t u = start; u < end; ++u) {
                            tmp_x[u] = 0.0;
                            tmp_y[u] = 0.0;
                        }
                        if (all_alive) {
                            separate_fleet_jacobi_scalar<false>(start, end, ux, uy, u_alive, tmp_x, tmp_y, min_sep, min_sep2, half_k);
                        } else {
                            separate_fleet_jacobi_scalar<true>(start, end, ux, uy, u_alive, tmp_x, tmp_y, min_sep, min_sep2, half_k);
                        }
                        for (int32_t u = start; u < end; ++u) {
                            if (!all_alive && !u_alive[u]) continue;
                            double dx = tmp_x[u];
                            double dy = tmp_y[u];
                            if (cap2 > 0.0) {
                                const double d2 = dx * dx + dy * dy;
                                if (d2 > cap2) {
                                    const double sc = max_sep_push / std::sqrt(d2);
                                    dx *= sc;
                                    dy *= sc;
                                }
                            }
                            ux[u] += dx;
                            uy[u] += dy;
                        }
                    } else {
                        if (ship_cap) {
                            std::memcpy(tmp_x + start, ux + start, (size_t)cnt * sizeof(double));
                            std::memcpy(tmp_y + start, uy + start, (size_t)cnt * sizeof(double));
                        }

                        if (all_alive) {
                            if (pair_cap) {
                                separate_fleet_gs<false, true>(start, end, ux, uy, u_alive, min_sep, min_sep2, half_k, max_sep_push);
                            } else {
                                separate_fleet_gs<false, false>(start, end, ux, uy, u_alive, min_sep, min_sep2, half_k, max_sep_push);
                            }
                        } else {
                            if (pair_cap) {
                                separate_fleet_gs<true, true>(start, end, ux, uy, u_alive, min_sep, min_sep2, half_k, max_sep_push);
                            } else {
                                separate_fleet_gs<true, false>(start, end, ux, uy, u_alive, min_sep, min_sep2, half_k, max_sep_push);
                            }
                        }

                        if (ship_cap) {
                            for (int32_t u = start; u < end; ++u) {
                                if (!all_alive && !u_alive[u]) continue;
                                const double dx = ux[u] - tmp_x[u];
                                const double dy = uy[u] - tmp_y[u];
                                const double d2 = dx * dx + dy * dy;
                                if (d2 > cap2) {
                                    const double sc = max_sep_push / std::sqrt(d2);
                                    ux[u] = tmp_x[u] + dx * sc;
                                    uy[u] = tmp_y[u] + dy * sc;
                                }
                            }
                        }
                    }
                } else {
                    // Gather alive units per fleet slice and record each slice's enclosing AABB.
                    constexpr int32_t MAX_SLICES = 64;
                    int32_t sl_start[MAX_SLICES], sl_end[MAX_SLICES];
                    double sl_x0[MAX_SLICES], sl_x1[MAX_SLICES], sl_y0[MAX_SLICES], sl_y1[MAX_SLICES];
                    int32_t n_slices = 0;
                    int32_t m = 0;
                    for (int32_t f = grp_head[g]; f >= 0; f = fl_next[f]) {
                        const int32_t alive_c = fl_alive_cnt[f];
                        if (alive_c <= 0) continue;
                        const int32_t start = fl_unit_start[f];
                        const int32_t cnt = fl_unit_count[f];
                        const int32_t end = start + cnt;
                        const int32_t s0 = m;
                        double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
                        if (alive_c == cnt) {
                            for (int32_t u = start; u < end; ++u) {
                                const double xu = ux[u];
                                const double yu = uy[u];
                                grp_uids[m] = u;
                                grp_x[m] = xu;
                                grp_y[m] = yu;
                                if (xu < x0) x0 = xu;
                                if (xu > x1) x1 = xu;
                                if (yu < y0) y0 = yu;
                                if (yu > y1) y1 = yu;
                                ++m;
                            }
                        } else {
                            for (int32_t u = start; u < end; ++u) {
                                if (u_alive[u]) {
                                    const double xu = ux[u];
                                    const double yu = uy[u];
                                    grp_uids[m] = u;
                                    grp_x[m] = xu;
                                    grp_y[m] = yu;
                                    if (xu < x0) x0 = xu;
                                    if (xu > x1) x1 = xu;
                                    if (yu < y0) y0 = yu;
                                    if (yu > y1) y1 = yu;
                                    ++m;
                                }
                            }
                        }
                        if (n_slices < MAX_SLICES) {
                            sl_start[n_slices] = s0;
                            sl_end[n_slices] = m;
                            sl_x0[n_slices] = x0;
                            sl_x1[n_slices] = x1;
                            sl_y0[n_slices] = y0;
                            sl_y1[n_slices] = y1;
                            ++n_slices;
                        } else {
                            // Overflow: fold tail into last slice conservatively
                            const int32_t last = MAX_SLICES - 1;
                            sl_end[last] = m;
                            if (x0 < sl_x0[last]) sl_x0[last] = x0;
                            if (x1 > sl_x1[last]) sl_x1[last] = x1;
                            if (y0 < sl_y0[last]) sl_y0[last] = y0;
                            if (y1 > sl_y1[last]) sl_y1[last] = y1;
                        }
                    }
                    if (m <= 1) continue;

                    if (sep_mode == 2) {
                        for (int32_t u = 0; u < m; ++u) {
                            tmp_x[u] = 0.0;
                            tmp_y[u] = 0.0;
                        }
                        if (n_slices >= 2) {
                            separate_multi_fleet_jacobi(
                                n_slices, sl_start, sl_end, sl_x0, sl_x1, sl_y0, sl_y1,
                                grp_x, grp_y, tmp_x, tmp_y, min_sep, min_sep2, half_k
                            );
                        } else {
                            separate_fleet_jacobi_scalar<false>(0, m, grp_x, grp_y, u_alive, tmp_x, tmp_y, min_sep, min_sep2, half_k);
                        }
                        for (int32_t u = 0; u < m; ++u) {
                            double dx = tmp_x[u];
                            double dy = tmp_y[u];
                            if (cap2 > 0.0) {
                                const double d2 = dx * dx + dy * dy;
                                if (d2 > cap2) {
                                    const double sc = max_sep_push / std::sqrt(d2);
                                    dx *= sc;
                                    dy *= sc;
                                }
                            }
                            grp_x[u] += dx;
                            grp_y[u] += dy;
                        }
                    } else {
                        if (ship_cap) {
                            std::memcpy(tmp_x, grp_x, (size_t)m * sizeof(double));
                            std::memcpy(tmp_y, grp_y, (size_t)m * sizeof(double));
                        }

                        if (n_slices >= 2) {
                            if (pair_cap) {
                                separate_multi_fleet_gs<true>(
                                    n_slices, sl_start, sl_end, sl_x0, sl_x1, sl_y0, sl_y1,
                                    grp_x, grp_y, min_sep, min_sep2, half_k, max_sep_push
                                );
                            } else {
                                separate_multi_fleet_gs<false>(
                                    n_slices, sl_start, sl_end, sl_x0, sl_x1, sl_y0, sl_y1,
                                    grp_x, grp_y, min_sep, min_sep2, half_k, max_sep_push
                                );
                            }
                        } else {
                            if (pair_cap) {
                                separate_fleet_gs<false, true>(0, m, grp_x, grp_y, u_alive, min_sep, min_sep2, half_k, max_sep_push);
                            } else {
                                separate_fleet_gs<false, false>(0, m, grp_x, grp_y, u_alive, min_sep, min_sep2, half_k, max_sep_push);
                            }
                        }

                        if (ship_cap) {
                            for (int32_t u = 0; u < m; ++u) {
                                const double dx = grp_x[u] - tmp_x[u];
                                const double dy = grp_y[u] - tmp_y[u];
                                const double d2 = dx * dx + dy * dy;
                                if (d2 > cap2) {
                                    const double sc = max_sep_push / std::sqrt(d2);
                                    grp_x[u] = tmp_x[u] + dx * sc;
                                    grp_y[u] = tmp_y[u] + dy * sc;
                                }
                            }
                        }
                    }

                    for (int32_t u = 0; u < m; ++u) {
                        const int32_t uid = grp_uids[u];
                        ux[uid] = grp_x[u];
                        uy[uid] = grp_y[u];
                    }
                }
            }
        }
        } // end substeps loop

        if (n_ticks > 1) {
            int32_t next_active = 0;
            for (int32_t f = 0; f < n_fleets; ++f) {
                const int32_t alive_c = fl_alive_cnt[f];
                if (alive_c > 0) {
                    fl_out_ships[f] = (double)alive_c * fl_spu[f];
                    ++next_active;
                } else {
                    fl_out_ships[f] = 0.0;
                }
            }
            active_fleets = next_active;
            if (on_tick_end && on_tick_end(tick_ctx)) {
                break;
            }
            if (t + 1 < n_ticks && active_fleets > 0) {
                for (int32_t f = 0; f < n_fleets; ++f) {
                    const int32_t old_count = fl_unit_count[f];
                    if (old_count <= 0) continue;
                    const int32_t alive_c = fl_alive_cnt[f];
                    if (alive_c <= 0) {
                        fl_unit_count[f] = 0;
                    } else {
                        fl_spu[f] = fl_out_ships[f] / (double)(alive_c > 1 ? alive_c : 1);
                        if (alive_c < old_count) {
                            const int32_t st_u = fl_unit_start[f];
                            int32_t wp = st_u;
                            for (int32_t u = st_u; u < st_u + old_count; ++u) {
                                if (u_alive[u]) {
                                    if (wp != u) {
                                        ux[wp] = ux[u];
                                        uy[wp] = uy[u];
                                        uhx[wp] = uhx[u];
                                        uhy[wp] = uhy[u];
                                        if (u_px) {
                                            u_px[wp] = u_px[u];
                                            u_py[wp] = u_py[u];
                                            u_age[wp] = u_age[u];
                                            u_uid[wp] = u_uid[u];
                                            u_turn_rate[wp] = u_turn_rate[u];
                                            u_turn_clock[wp] = u_turn_clock[u];
                                        }
                                        if (u_slide_planet) {
                                            u_slide_planet[wp] = u_slide_planet[u];
                                            u_collide_planet[wp] = u_collide_planet[u];
                                        }
                                    }
                                    u_alive[wp] = 1;
                                    ++wp;
                                }
                            }
                            fl_unit_count[f] = alive_c;
                        }
                    }
                }
            }
        }
    } // end ticks loop

    // 6. Compact alive units in-place & compute fleet summaries (G2 fleets_loop @0x442720)
    int32_t write_pos = 0;
    for (int32_t f = 0; f < n_fleets; ++f) {
        const int32_t old_start = fl_unit_start[f];
        const int32_t old_count = fl_unit_count[f];
        const int32_t new_start = write_pos;
        double sum_x = 0.0;
        double sum_y = 0.0;
        double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
        int32_t kept = 0;

        if (fl_alive_cnt[f] == old_count && old_count > 0) {
            if (write_pos != old_start) {
                std::memmove(ux + write_pos, ux + old_start, (size_t)old_count * sizeof(double));
                std::memmove(uy + write_pos, uy + old_start, (size_t)old_count * sizeof(double));
                std::memmove(uhx + write_pos, uhx + old_start, (size_t)old_count * sizeof(double));
                std::memmove(uhy + write_pos, uhy + old_start, (size_t)old_count * sizeof(double));
                if (u_px) {
                    std::memmove(u_px + write_pos, u_px + old_start, (size_t)old_count * sizeof(double));
                    std::memmove(u_py + write_pos, u_py + old_start, (size_t)old_count * sizeof(double));
                    std::memmove(u_age + write_pos, u_age + old_start, (size_t)old_count * sizeof(int32_t));
                    std::memmove(u_uid + write_pos, u_uid + old_start, (size_t)old_count * sizeof(int32_t));
                    std::memmove(u_turn_rate + write_pos, u_turn_rate + old_start, (size_t)old_count * sizeof(double));
                    std::memmove(u_turn_clock + write_pos, u_turn_clock + old_start, (size_t)old_count * sizeof(double));
                }
                if (u_slide_planet) {
                    std::memmove(u_slide_planet + write_pos, u_slide_planet + old_start, (size_t)old_count * sizeof(int32_t));
                    std::memmove(u_collide_planet + write_pos, u_collide_planet + old_start, (size_t)old_count * sizeof(int32_t));
                }
            }
            for (int32_t u = new_start; u < new_start + old_count; ++u) {
                const double x = ux[u];
                const double y = uy[u];
                sum_x += x;
                sum_y += y;
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
            kept = old_count;
            write_pos += old_count;
        } else if (fl_alive_cnt[f] > 0) {
            for (int32_t u = old_start; u < old_start + old_count; ++u) {
                if (u_alive[u]) {
                    const double x = ux[u];
                    const double y = uy[u];
                    ux[write_pos] = x;
                    uy[write_pos] = y;
                    uhx[write_pos] = uhx[u];
                    uhy[write_pos] = uhy[u];
                    if (u_px) {
                        u_px[write_pos] = u_px[u];
                        u_py[write_pos] = u_py[u];
                        u_age[write_pos] = u_age[u];
                        u_uid[write_pos] = u_uid[u];
                        u_turn_rate[write_pos] = u_turn_rate[u];
                        u_turn_clock[write_pos] = u_turn_clock[u];
                    }
                    if (u_slide_planet) {
                        u_slide_planet[write_pos] = u_slide_planet[u];
                        u_collide_planet[write_pos] = u_collide_planet[u];
                    }
                    sum_x += x;
                    sum_y += y;
                    if (x < min_x) min_x = x;
                    if (x > max_x) max_x = x;
                    if (y < min_y) min_y = y;
                    if (y > max_y) max_y = y;
                    ++write_pos;
                    ++kept;
                }
            }
        }

        fl_unit_start[f] = new_start;
        fl_unit_count[f] = kept;
        if (kept > 0) {
            fl_out_ships[f] = (double)kept * fl_spu[f];
            fl_out_cx[f] = sum_x / (double)kept;
            fl_out_cy[f] = sum_y / (double)kept;
            fl_out_radius[f] = fleet_radius_base + ((kept > 1) ? (((max_x - min_x) + (max_y - min_y)) / 5.0) : 0.0);
        } else {
            fl_out_ships[f] = 0.0;
            fl_out_cx[f] = 0.0;
            fl_out_cy[f] = 0.0;
            fl_out_radius[f] = 0.0;
        }
    }

    return write_pos;
}

int32_t run_physics_substeps(
    int32_t n_planets,
    int32_t* __restrict__ p_owner,
    double* __restrict__ p_ships,
    const double* __restrict__ p_x,
    const double* __restrict__ p_y,
    const double* __restrict__ p_prod,
    const double* __restrict__ p_radius,
    int32_t n_fleets,
    const int32_t* __restrict__ fl_owner,
    const int32_t* __restrict__ fl_target_idx,
    const double* __restrict__ fl_spu,
    int32_t* __restrict__ fl_unit_start,
    int32_t* __restrict__ fl_unit_count,
    double* __restrict__ fl_out_ships,
    double* __restrict__ fl_out_cx,
    double* __restrict__ fl_out_cy,
    double* __restrict__ fl_out_radius,
    int32_t total_units,
    double* __restrict__ ux,
    double* __restrict__ uy,
    double* __restrict__ uhx,
    double* __restrict__ uhy,
    double* __restrict__ u_px,
    double* __restrict__ u_py,
    int32_t* __restrict__ u_age,
    int32_t* __restrict__ u_uid,
    double* __restrict__ u_turn_rate,
    double* __restrict__ u_turn_clock,
    double tick_dt,
    double fleet_speed,
    int32_t substeps,
    double ship_radius,
    double sep_stiffness,
    double max_sep_push,
    int32_t sep_mode,
    double prod_divisor,
    double obstacle_escape_eps,
    double turn_rate,
    double turn_min_speed_factor,
    // Scratch buffers
    uint8_t* __restrict__ u_alive,
    int32_t* __restrict__ fl_alive_cnt,
    double* __restrict__ tmp_x,
    double* __restrict__ tmp_y,
    ArrivalBucket* __restrict__ arr_buckets,
    int32_t* __restrict__ dirty_planets,
    int32_t* __restrict__ near_planets,
    double* __restrict__ p_min_r,
    double* __restrict__ p_min_r2,
    double* __restrict__ p_land_r,
    double* __restrict__ p_land_r2_guard,
    double* __restrict__ p_prod_sub,
    int32_t* __restrict__ tgt_head,
    int32_t* __restrict__ grp_head,
    int32_t* __restrict__ grp_tail,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ grp_owner,
    int32_t* __restrict__ grp_next,
    int32_t* __restrict__ fl_next,
    int32_t* __restrict__ grp_uids,
    double* __restrict__ grp_x,
    double* __restrict__ grp_y
) {
    return run_physics_substeps_core(
        n_planets, p_owner, p_ships, p_x, p_y, p_prod, p_radius,
        n_fleets, fl_owner, fl_target_idx, const_cast<double*>(fl_spu), fl_unit_start, fl_unit_count,
        fl_out_ships, fl_out_cx, fl_out_cy, fl_out_radius,
        total_units, ux, uy, uhx, uhy,
        u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
        tick_dt, fleet_speed, substeps, ship_radius,
        sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
        turn_rate, turn_min_speed_factor,
        u_alive, fl_alive_cnt, tmp_x, tmp_y,
        arr_buckets, dirty_planets, near_planets,
        p_min_r, p_min_r2, p_land_r, p_land_r2_guard, p_prod_sub,
        tgt_head, grp_head, grp_tail, grp_cnt, grp_owner, grp_next, fl_next, grp_uids, grp_x, grp_y,
        1,
        nullptr,
        nullptr
    );
}

} // namespace

// ============================================================================
// Standalone POD SimState (inline SoA buffers for ultra-fast clone & rollouts)
// ============================================================================

struct COrder {
    int32_t kind;    // 0 = SendOrder, 1 = RedirOrder
    int32_t player;  // player ID
    int32_t a;       // Send: src_id, Redir: fleet_id
    int32_t b;       // Send: dst_id, Redir: dst_id
    int32_t percent; // Send: 1..100
};

struct SimState {
    // Config
    double width;
    double height;
    double fleet_speed;
    double tick_dt;
    double ship_radius;
    double sep_stiffness;
    double max_sep_push;
    double prod_divisor;
    double obstacle_escape_eps;
    double turn_rate;
    double turn_min_speed_factor;
    int32_t max_ticks;
    int32_t substeps;
    int32_t sep_mode;
    int32_t allow_redirect;
    int32_t items_max;
    int32_t items_reserved;
    int32_t base_item_users;

    // G2/G3 Rules switching & teams/flags/regions
    int32_t rules_mode;
    int32_t use_tangent_slide;
    int32_t use_g3_fleet_spawn;
    int32_t exact_float_sends;
    int32_t use_item_table_cap;
    int32_t tick_rate_correction;
    double fleet_radius_base;
    double stuck_jitter_seconds;
    double ship_sep_dist;
    double single_owner_end_seconds;
    int32_t player_team[g3_modes::MAX_PLAYERS];

    // Dynamic scalar state
    int32_t tick;
    int32_t next_fleet_id;
    int32_t next_uid;
    int32_t done;
    int32_t winner;
    double single_owner_seconds;

    // Planets SoA (sorted by planet id)
    int32_t n_planets;
    int32_t p_id[SIM_MAX_PLANETS];
    int32_t p_owner[SIM_MAX_PLANETS];
    double p_ships[SIM_MAX_PLANETS];
    double p_x[SIM_MAX_PLANETS];
    double p_y[SIM_MAX_PLANETS];
    double p_prod[SIM_MAX_PLANETS];
    double p_radius[SIM_MAX_PLANETS];
    int32_t p_flags[SIM_MAX_PLANETS];
    double p_region[SIM_MAX_PLANETS];

    // Fleets SoA (insertion order, matching Python dict iteration order)
    int32_t n_fleets;
    int32_t fl_id[SIM_MAX_FLEETS];
    int32_t fl_owner[SIM_MAX_FLEETS];
    int32_t fl_source_id[SIM_MAX_FLEETS];
    int32_t fl_target_idx[SIM_MAX_FLEETS];
    double fl_spu[SIM_MAX_FLEETS];
    int32_t fl_unit_start[SIM_MAX_FLEETS];
    int32_t fl_unit_count[SIM_MAX_FLEETS];
    double fl_ships[SIM_MAX_FLEETS];
    double fl_cx[SIM_MAX_FLEETS];
    double fl_cy[SIM_MAX_FLEETS];
    double fl_radius[SIM_MAX_FLEETS];
    double fl_region[SIM_MAX_FLEETS];

    // Physical ship units SoA
    int32_t n_units;
    double ux[SIM_MAX_UNITS];
    double uy[SIM_MAX_UNITS];
    double uhx[SIM_MAX_UNITS];
    double uhy[SIM_MAX_UNITS];
    double u_px[SIM_MAX_UNITS];
    double u_py[SIM_MAX_UNITS];
    int32_t u_age[SIM_MAX_UNITS];
    int32_t u_uid[SIM_MAX_UNITS];
    double u_turn_rate[SIM_MAX_UNITS];
    double u_turn_clock[SIM_MAX_UNITS];
    int32_t u_slide_planet[SIM_MAX_UNITS];
    int32_t u_collide_planet[SIM_MAX_UNITS];

    // Official G3 mode engine POD state
    g3_modes::ModeState mode_state;

    int32_t team_of(int32_t owner) const {
        return g3_team_of(owner, player_team);
    }

    bool has_shared_teams() const {
        for (int32_t i = 1; i < g3_modes::MAX_PLAYERS; ++i) {
            if (player_team[i] != i && player_team[i] != 0) return true;
        }
        return false;
    }

    bool can_send_idx(int32_t pid, int32_t si, int32_t di) const {
        if (si < 0 || si >= n_planets || di < 0 || di >= n_planets || si == di) return false;
        if (p_owner[si] != pid) return false;
        if (p_region[si] != p_region[di]) return false;
        if ((p_flags[di] & FLAG_NO_ENEMY_TARGET) && team_of(pid) != team_of(p_owner[di])) return false;
        return true;
    }

    bool can_redirect_idx(int32_t pid, int32_t f, int32_t di) const {
        if (!allow_redirect || f < 0 || f >= n_fleets || di < 0 || di >= n_planets) return false;
        if (fl_owner[f] != pid || fl_target_idx[f] == di) return false;
        if (fl_region[f] != p_region[di]) return false;
        if ((p_flags[di] & FLAG_NO_ENEMY_TARGET) && team_of(pid) != team_of(p_owner[di])) return false;
        return true;
    }

    int32_t find_planet_idx(int32_t planet_id) const {
        for (int32_t i = 0; i < n_planets; ++i) {
            if (p_id[i] == planet_id) return i;
        }
        return -1;
    }

    int32_t item_count() const {
        return base_item_users + n_planets + n_fleets + n_units;
    }

    double total_ships(int32_t player) const {
        double s = 0.0;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (p_owner[i] == player) s += p_ships[i];
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_owner[f] == player) s += fl_ships[f];
        }
        return s;
    }

    double total_production(int32_t player) const {
        double s = 0.0;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (p_owner[i] == player) s += p_prod[i];
        }
        return s;
    }

    double total_ships_team(int32_t team) const {
        double s = 0.0;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (team_of(p_owner[i]) == team) s += p_ships[i];
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (team_of(fl_owner[f]) == team) s += fl_ships[f];
        }
        return s;
    }

    double total_production_team(int32_t team) const {
        double s = 0.0;
        for (int32_t i = 0; i < n_planets; ++i) {
            if (team_of(p_owner[i]) == team) s += p_prod[i];
        }
        return s;
    }

    int32_t score_by_prod_then_ships(const int32_t* alive_entities, int32_t n_alive, bool by_team = false) const {
        int32_t best_pid = 0;
        double best_prod = -1.0;
        double best_ships = -1.0;
        bool tie = false;
        auto round2_pos = [](double v) { return std::floor(v * 100.0 + 0.5) / 100.0; };
        for (int32_t k = 0; k < n_alive; ++k) {
            const int32_t eid = alive_entities[k];
            const double pr = round2_pos(by_team ? total_production_team(eid) : total_production(eid));
            const double sh = round2_pos(by_team ? total_ships_team(eid) : total_ships(eid));
            if (pr > best_prod || (pr == best_prod && sh > best_ships)) {
                best_pid = eid;
                best_prod = pr;
                best_ships = sh;
                tie = false;
            } else if (pr == best_prod && sh == best_ships) {
                tie = true;
            }
        }
        return tie ? 0 : best_pid;
    }

    void check_terminal() {
        const bool by_team = has_shared_teams();
        int32_t alive_owners[MAX_ARR_OWNERS];
        int32_t n_alive = 0;
        int32_t planet_owners[MAX_ARR_OWNERS];
        int32_t n_planet_owners = 0;

        auto add_unique = [](int32_t* arr, int32_t& cnt, int32_t owner) {
            if (owner <= 0) return;
            for (int32_t k = 0; k < cnt; ++k) {
                if (arr[k] == owner) return;
            }
            if (cnt < MAX_ARR_OWNERS) {
                arr[cnt++] = owner;
            }
        };

        for (int32_t i = 0; i < n_planets; ++i) {
            const int32_t o = by_team ? team_of(p_owner[i]) : p_owner[i];
            if (o > 0) {
                add_unique(alive_owners, n_alive, o);
                add_unique(planet_owners, n_planet_owners, o);
            }
        }
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_ships[f] > 0.0 && fl_owner[f] > 0) {
                const int32_t o = by_team ? team_of(fl_owner[f]) : fl_owner[f];
                add_unique(alive_owners, n_alive, o);
            }
        }

        if (n_alive == 1) {
            done = 1;
            winner = alive_owners[0];
            return;
        }
        if (n_alive == 0) {
            done = 1;
            winner = 0;
            return;
        }

        // Traditional Galcon rule (generalized to 2+ players/teams): if all planets are owned
        // by at most 1 non-neutral player/team for single_owner_end_seconds, end and score.
        if (n_planet_owners <= 1) {
            single_owner_seconds += tick_dt;
        } else {
            single_owner_seconds = 0.0;
        }
        if (single_owner_seconds >= single_owner_end_seconds - 1e-9) {
            done = 1;
            winner = score_by_prod_then_ships(alive_owners, n_alive, by_team);
            return;
        }

        // Official Galcon timeout rule (matches Galcon 2 / Galcon 3 / MiniZero):
        // highest total production wins, tiebreak: total ships (planets + in-flight fleets), else draw.
        if (tick >= max_ticks) {
            done = 1;
            winner = score_by_prod_then_ships(alive_owners, n_alive, by_team);
        }
    }

    int32_t apply_send(int32_t pid, int32_t src_id, int32_t dst_id, int32_t percent) {
        return apply_send_f(pid, src_id, dst_id, static_cast<double>(percent));
    }

    int32_t apply_send_f(int32_t pid, int32_t src_id, int32_t dst_id, double percent) {
        if (src_id == dst_id) return -1;
        const int32_t si = find_planet_idx(src_id);
        const int32_t di = find_planet_idx(dst_id);
        if (!can_send_idx(pid, si, di)) return -1;
        if (p_ships[si] < 1.0 - TIE_EPS) return -1;

        double send_ships = 0.0;
        if (exact_float_sends) {
            double pct = percent;
            if (pct <= 0.0) return -1;
            if (pct > 100.0) pct = 100.0;
            const double scaled = p_ships[si] * (pct / 100.0);
            send_ships = (scaled < p_ships[si]) ? scaled : p_ships[si];
        } else {
            const int32_t ipct = static_cast<int32_t>(percent);
            const int32_t pct = ipct < 1 ? 1 : (ipct > 100 ? 100 : ipct);
            // Exact Galcon 2 send formula (verified via send_rounding_edges + prod_and_rounding):
            // min(p_ships, floor(p_ships * pct / 100 + 0.5))
            const double rounded = std::floor(p_ships[si] * ((double)pct / 100.0) + 0.5);
            send_ships = (rounded < p_ships[si]) ? rounded : p_ships[si];
        }
        if (send_ships < 1.0 - TIE_EPS) return -1;

        int32_t parts = 0;
        if (use_item_table_cap) {
            double total_planet_ships = 0.0;
            for (int32_t i = 0; i < n_planets; ++i) {
                if (p_ships[i] > 0.0) {
                    total_planet_ships += p_ships[i];
                }
            }
            parts = physical_ship_count_cpp(
                send_ships, total_planet_ships, item_count(), items_max, items_reserved
            );
        } else {
            parts = physical_ship_count_g3_cpp(send_ships);
        }
        if (parts <= 0) return -1;
        if (n_fleets >= SIM_MAX_FLEETS || n_units + parts > SIM_MAX_UNITS) return -1;

        const double rem = p_ships[si] - send_ships;
        p_ships[si] = rem > 0.0 ? rem : 0.0;

        const int32_t f = n_fleets++;
        const int32_t fid = next_fleet_id++;
        const int32_t u_start = n_units;
        fl_id[f] = fid;
        fl_owner[f] = pid;
        fl_source_id[f] = src_id;
        fl_target_idx[f] = di;
        fl_spu[f] = send_ships / (double)parts;
        fl_unit_start[f] = u_start;
        fl_unit_count[f] = parts;
        fl_ships[f] = send_ships;
        fl_region[f] = p_region[si];

        if (use_g3_fleet_spawn) {
            spawn_fleet_units_g3_cpp(
                parts, pid, fid, src_id, dst_id,
                p_x[si], p_y[si], p_radius[si], p_x[di], p_y[di],
                ship_radius, fleet_speed,
                ux + u_start, uy + u_start,
                uhx + u_start, uhy + u_start,
                u_px + u_start, u_py + u_start,
                fl_cx[f], fl_cy[f], fl_radius[f]
            );
            for (int32_t j = 0; j < parts; ++j) {
                const int32_t ui = u_start + j;
                u_age[ui] = 0;
                u_uid[ui] = next_uid++;
                u_turn_rate[ui] = turn_rate;
                u_turn_clock[ui] = 0.0;
                u_slide_planet[ui] = -1;
                u_collide_planet[ui] = -1;
            }
            n_units += parts;
            return fid;
        }

        const double dx = p_x[di] - p_x[si];
        const double dy = p_y[di] - p_y[si];
        const double raw_d = dist2d(dx, dy);
        const double hx0 = (raw_d > 1e-6) ? (dx / raw_d) : 1.0;
        const double hy0 = (raw_d > 1e-6) ? (dy / raw_d) : 0.0;
        const double spawn_r = p_radius[si] + ship_radius;
        const double sx = p_x[si] + hx0 * spawn_r;
        const double sy = p_y[si] + hy0 * spawn_r;

        if (parts == 1) {
            ux[u_start] = sx;
            uy[u_start] = sy;
            uhx[u_start] = hx0;
            uhy[u_start] = hy0;
            u_px[u_start] = sx;
            u_py[u_start] = sy;
            u_age[u_start] = 0;
            u_uid[u_start] = next_uid++;
            u_turn_rate[u_start] = turn_rate;
            u_turn_clock[u_start] = 0.0;
            u_slide_planet[u_start] = -1;
            u_collide_planet[u_start] = -1;
            fl_cx[f] = sx;
            fl_cy[f] = sy;
            fl_radius[f] = fleet_radius_base;
        } else {
            double* const fux = ux + u_start;
            double* const fuy = uy + u_start;
            const double lx = p_x[si] + hx0 * p_radius[si];
            const double ly = p_y[si] + hy0 * p_radius[si];
            const double tx = p_x[di];
            const double ty = p_y[di];
            const double two_pi = 2.0 * PI;
            const uint32_t seed_base = static_cast<uint32_t>(fid) * 1000003u;
            const double base_ang = two_pi * spawn_hash_u01(seed_base);
            const double spawn_disc_r = SPAWN_AREA_RADIUS * std::sqrt(static_cast<double>(parts));
            const double parts_f = static_cast<double>(parts);
            for (int32_t j = 0; j < parts; ++j) {
                const double r = spawn_disc_r * std::sqrt((static_cast<double>(j) + 0.5) / parts_f);
                const double ang = base_ang + GOLDEN_ANGLE * static_cast<double>(j);
                const double px = lx + r * std::cos(ang);
                const double py = ly + r * std::sin(ang);
                const double hdx = tx - px;
                const double hdy = ty - py;
                const double hd2 = hdx * hdx + hdy * hdy;
                double chx = hx0;
                double chy = hy0;
                if (hd2 > EPS_DIST2) {
                    const double hd = std::sqrt(hd2);
                    chx = hdx / hd;
                    chy = hdy / hd;
                }
                fux[j] = px + chx * ship_radius;
                fuy[j] = py + chy * ship_radius;
            }

            const double min_sep = DEFAULT_SHIP_SEP_DIST;
            const double min_sep2 = min_sep * min_sep;
            const double half_k = 0.5 * sep_stiffness;
            const double cap2 = max_sep_push * max_sep_push;

            static thread_local double s_ox[SIM_MAX_UNITS];
            static thread_local double s_oy[SIM_MAX_UNITS];
            static thread_local double s_p_mr[SIM_MAX_PLANETS];
            static thread_local double s_p_mr2[SIM_MAX_PLANETS];
            static thread_local int32_t s_near_p[SIM_MAX_PLANETS];
            double max_mr = 0.0;
            for (int32_t pi = 0; pi < n_planets; ++pi) {
                const double mr = p_radius[pi] + ship_radius;
                if (mr > max_mr) max_mr = mr;
                s_p_mr[pi] = mr;
                s_p_mr2[pi] = mr * mr;
            }

            for (int32_t it = 0; it < SPAWN_SETTLE_ITERS; ++it) {
                double max_ov = 0.0;
                if (sep_stiffness > 0.0) {
                    if (max_sep_push > 0.0) {
                        std::memcpy(s_ox, fux, (size_t)parts * sizeof(double));
                        std::memcpy(s_oy, fuy, (size_t)parts * sizeof(double));
                    }
                    max_ov = separate_fleet_gs_core<false, false, true>(
                        0, parts, fux, fuy, nullptr, min_sep, min_sep2, half_k, max_sep_push
                    );
                    if (max_sep_push > 0.0) {
                        for (int32_t u = 0; u < parts; ++u) {
                            const double ddx = fux[u] - s_ox[u];
                            const double ddy = fuy[u] - s_oy[u];
                            const double d2 = ddx * ddx + ddy * ddy;
                            if (d2 > cap2) {
                                const double sc = max_sep_push / std::sqrt(d2);
                                fux[u] = s_ox[u] + ddx * sc;
                                fuy[u] = s_oy[u] + ddy * sc;
                            }
                        }
                    }
                }

                // Exact padded planet broadphase around spawned unit AABB
                double min_x = fux[0], max_x = fux[0], min_y = fuy[0], max_y = fuy[0];
                for (int32_t u = 1; u < parts; ++u) {
                    const double xu = fux[u];
                    const double yu = fuy[u];
                    if (xu < min_x) min_x = xu;
                    if (xu > max_x) max_x = xu;
                    if (yu < min_y) min_y = yu;
                    if (yu > max_y) max_y = yu;
                }
                bool any_exact_hit = false;
                for (int32_t pi = 0; pi < n_planets; ++pi) {
                    if (pi == di) continue;
                    const double mr = s_p_mr[pi];
                    if (p_x[pi] + mr >= min_x && p_x[pi] - mr <= max_x &&
                        p_y[pi] + mr >= min_y && p_y[pi] - mr <= max_y) {
                        any_exact_hit = true;
                        break;
                    }
                }

                double max_pp = 0.0;
                if (any_exact_hit) {
                    int32_t n_near = 0;
                    const double pad_min_x = min_x - max_mr;
                    const double pad_max_x = max_x + max_mr;
                    const double pad_min_y = min_y - max_mr;
                    const double pad_max_y = max_y + max_mr;
                    for (int32_t pi = 0; pi < n_planets; ++pi) {
                        if (pi == di) continue;
                        const double mr = s_p_mr[pi];
                        if (p_x[pi] + mr >= pad_min_x && p_x[pi] - mr <= pad_max_x &&
                            p_y[pi] + mr >= pad_min_y && p_y[pi] - mr <= pad_max_y) {
                            s_near_p[n_near++] = pi;
                        }
                    }
                    for (int32_t u = 0; u < parts; ++u) {
                        double x = fux[u];
                        double y = fuy[u];
                        for (int32_t ni = 0; ni < n_near; ++ni) {
                            const int32_t pi = s_near_p[ni];
                            const double px_i = p_x[pi];
                            const double py_i = p_y[pi];
                            const double ddx = x - px_i;
                            const double ddy = y - py_i;
                            const double d2 = ddx * ddx + ddy * ddy;
                            if (d2 < s_p_mr2[pi]) {
                                const double mr = s_p_mr[pi];
                                if (d2 > EPS_DIST2) {
                                    const double dist = std::sqrt(d2);
                                    const double pp = mr - dist;
                                    if (pp > max_pp) max_pp = pp;
                                    x = px_i + (ddx / dist) * mr;
                                    y = py_i + (ddy / dist) * mr;
                                } else {
                                    if (mr > max_pp) max_pp = mr;
                                    const double tdx = tx - px_i;
                                    const double tdy = ty - py_i;
                                    const double td2 = tdx * tdx + tdy * tdy;
                                    if (td2 > EPS_DIST2) {
                                        const double td = std::sqrt(td2);
                                        x = px_i + (tdx / td) * mr;
                                        y = py_i + (tdy / td) * mr;
                                    } else {
                                        x = px_i + mr;
                                        y = py_i;
                                    }
                                }
                            }
                        }
                        fux[u] = x;
                        fuy[u] = y;
                    }
                }

                if (max_ov <= SPAWN_SETTLE_TOL && max_pp <= SPAWN_SETTLE_TOL) {
                    break;
                }
            }

            double sum_x = 0.0;
            double sum_y = 0.0;
            double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
            for (int32_t j = 0; j < parts; ++j) {
                const double xj = fux[j];
                const double yj = fuy[j];
                sum_x += xj;
                sum_y += yj;
                if (xj < min_x) min_x = xj;
                if (xj > max_x) max_x = xj;
                if (yj < min_y) min_y = yj;
                if (yj > max_y) max_y = yj;
                const int32_t ui = u_start + j;
                u_px[ui] = xj;
                u_py[ui] = yj;
                u_age[ui] = 0;
                u_uid[ui] = next_uid++;
                u_turn_rate[ui] = turn_rate;
                u_turn_clock[ui] = 0.0;
                u_slide_planet[ui] = -1;
                u_collide_planet[ui] = -1;
                const double hdx = tx - xj;
                const double hdy = ty - yj;
                const double hd2 = hdx * hdx + hdy * hdy;
                if (hd2 > EPS_DIST2) {
                    const double hd = std::sqrt(hd2);
                    uhx[ui] = hdx / hd;
                    uhy[ui] = hdy / hd;
                } else {
                    uhx[ui] = hx0;
                    uhy[ui] = hy0;
                }
            }
            fl_cx[f] = sum_x / (double)parts;
            fl_cy[f] = sum_y / (double)parts;
            fl_radius[f] = fleet_radius_base + (((max_x - min_x) + (max_y - min_y)) / 5.0);
        }
        n_units += parts;
        return fid;
    }

    void apply_redir(int32_t pid, int32_t fleet_id, int32_t dst_id) {
        if (!allow_redirect) return;
        const int32_t di = find_planet_idx(dst_id);
        if (di < 0) return;
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_id[f] == fleet_id) {
                if (can_redirect_idx(pid, f, di)) {
                    fl_target_idx[f] = di;
                }
                return;
            }
        }
    }

    void compact_dead_fleets() {
        int32_t wf = 0;
        for (int32_t f = 0; f < n_fleets; ++f) {
            if (fl_unit_count[f] > 0) {
                if (wf != f) {
                    fl_id[wf] = fl_id[f];
                    fl_owner[wf] = fl_owner[f];
                    fl_source_id[wf] = fl_source_id[f];
                    fl_target_idx[wf] = fl_target_idx[f];
                    fl_spu[wf] = fl_spu[f];
                    fl_unit_start[wf] = fl_unit_start[f];
                    fl_unit_count[wf] = fl_unit_count[f];
                    fl_ships[wf] = fl_ships[f];
                    fl_cx[wf] = fl_cx[f];
                    fl_cy[wf] = fl_cy[f];
                    fl_radius[wf] = fl_radius[f];
                    fl_region[wf] = fl_region[f];
                }
                ++wf;
            }
        }
        n_fleets = wf;
    }

    void step_one_tick() {
        if (done) return;

        // Recompute ships_per_unit identically to Python's Fleet.ships_per_unit
        // (fl.ships / max(1, fl.num_units)) for bit-exact parity across partial landings.
        for (int32_t f = 0; f < n_fleets; ++f) {
            const int32_t c = fl_unit_count[f];
            fl_spu[f] = fl_ships[f] / (double)(c > 1 ? c : 1);
        }

        PhysicsScratch& s = get_physics_scratch();

        n_units = run_physics_substeps_core(
            n_planets,
            p_owner, p_ships, p_x, p_y, p_prod, p_radius,
            n_fleets,
            fl_owner, fl_target_idx, fl_spu, fl_unit_start, fl_unit_count,
            fl_ships, fl_cx, fl_cy, fl_radius,
            n_units, ux, uy, uhx, uhy,
            u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
            tick_dt, fleet_speed, substeps, ship_radius,
            sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
            turn_rate, turn_min_speed_factor,
            s.u_alive, s.fl_alive_cnt, s.tmp_x, s.tmp_y,
            s.arr_buckets, s.dirty_planets, s.near_planets,
            s.p_min_r, s.p_min_r2, s.p_land_r, s.p_land_r2_guard, s.p_prod_sub,
            s.tgt_head, s.grp_head, s.grp_tail, s.grp_cnt, s.grp_owner, s.grp_next, s.fl_next, s.grp_uids, s.grp_x, s.grp_y,
            1, nullptr, nullptr,
            u_slide_planet, u_collide_planet, p_flags, player_team,
            rules_mode, use_tangent_slide, ship_sep_dist, stuck_jitter_seconds,
            tick_rate_correction, fleet_radius_base
        );

        compact_dead_fleets();

        tick += 1;
        const bool mode_handled = mode_state.step_mode(
            tick_dt, tick, max_ticks,
            n_planets, p_owner, p_ships, p_prod, p_flags, p_region,
            n_fleets, fl_owner, fl_target_idx, fl_ships, fl_unit_count, fl_region,
            player_team, single_owner_seconds, single_owner_end_seconds, done, winner
        );
        if (mode_state.game_mode != g3_modes::MODE_CLASSIC) {
            compact_dead_fleets();
        }
        if (!mode_handled) {
            check_terminal();
        }
    }

    struct MultiTickCtx {
        SimState* self;
        int32_t stepped;
    };

    static bool on_multi_tick_end(void* raw_ctx) {
        MultiTickCtx* ctx = static_cast<MultiTickCtx*>(raw_ctx);
        SimState* st = ctx->self;
        st->tick += 1;
        ctx->stepped += 1;
        st->check_terminal();
        return st->done != 0;
    }

    int32_t step_n_ticks_fast(int32_t n_ticks) {
        if (done || n_ticks <= 0) return 0;
        if (n_ticks == 1) {
            step_one_tick();
            return 1;
        }
        if (mode_state.game_mode != g3_modes::MODE_CLASSIC) {
            int32_t stepped = 0;
            for (int32_t i = 0; i < n_ticks && !done; ++i) {
                step_one_tick();
                ++stepped;
            }
            return stepped;
        }

        for (int32_t f = 0; f < n_fleets; ++f) {
            const int32_t c = fl_unit_count[f];
            fl_spu[f] = fl_ships[f] / (double)(c > 1 ? c : 1);
        }

        PhysicsScratch& s = get_physics_scratch();
        MultiTickCtx ctx{this, 0};
        n_units = run_physics_substeps_core(
            n_planets,
            p_owner, p_ships, p_x, p_y, p_prod, p_radius,
            n_fleets,
            fl_owner, fl_target_idx, fl_spu, fl_unit_start, fl_unit_count,
            fl_ships, fl_cx, fl_cy, fl_radius,
            n_units, ux, uy, uhx, uhy,
            u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
            tick_dt, fleet_speed, substeps, ship_radius,
            sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
            turn_rate, turn_min_speed_factor,
            s.u_alive, s.fl_alive_cnt, s.tmp_x, s.tmp_y,
            s.arr_buckets, s.dirty_planets, s.near_planets,
            s.p_min_r, s.p_min_r2, s.p_land_r, s.p_land_r2_guard, s.p_prod_sub,
            s.tgt_head, s.grp_head, s.grp_tail, s.grp_cnt, s.grp_owner, s.grp_next, s.fl_next, s.grp_uids, s.grp_x, s.grp_y,
            n_ticks,
            &SimState::on_multi_tick_end,
            &ctx,
            u_slide_planet, u_collide_planet, p_flags, player_team,
            rules_mode, use_tangent_slide, ship_sep_dist, stuck_jitter_seconds,
            tick_rate_correction, fleet_radius_base
        );

        compact_dead_fleets();
        return ctx.stepped;
    }
};

static inline void copy_sim_state_fast(const SimState* src, SimState* dst) {
    dst->width = src->width;
    dst->height = src->height;
    dst->fleet_speed = src->fleet_speed;
    dst->tick_dt = src->tick_dt;
    dst->ship_radius = src->ship_radius;
    dst->sep_stiffness = src->sep_stiffness;
    dst->max_sep_push = src->max_sep_push;
    dst->prod_divisor = src->prod_divisor;
    dst->obstacle_escape_eps = src->obstacle_escape_eps;
    dst->turn_rate = src->turn_rate;
    dst->turn_min_speed_factor = src->turn_min_speed_factor;
    dst->max_ticks = src->max_ticks;
    dst->substeps = src->substeps;
    dst->sep_mode = src->sep_mode;
    dst->allow_redirect = src->allow_redirect;
    dst->items_max = src->items_max;
    dst->items_reserved = src->items_reserved;
    dst->base_item_users = src->base_item_users;
    dst->rules_mode = src->rules_mode;
    dst->use_tangent_slide = src->use_tangent_slide;
    dst->use_g3_fleet_spawn = src->use_g3_fleet_spawn;
    dst->exact_float_sends = src->exact_float_sends;
    dst->use_item_table_cap = src->use_item_table_cap;
    dst->tick_rate_correction = src->tick_rate_correction;
    dst->fleet_radius_base = src->fleet_radius_base;
    dst->stuck_jitter_seconds = src->stuck_jitter_seconds;
    dst->ship_sep_dist = src->ship_sep_dist;
    dst->single_owner_end_seconds = src->single_owner_end_seconds;
    std::memcpy(dst->player_team, src->player_team, sizeof(src->player_team));
    dst->tick = src->tick;
    dst->next_fleet_id = src->next_fleet_id;
    dst->next_uid = src->next_uid;
    dst->done = src->done;
    dst->winner = src->winner;
    dst->single_owner_seconds = src->single_owner_seconds;

    const int32_t np = src->n_planets;
    dst->n_planets = np;
    if (np > 0) {
        std::memcpy(dst->p_id, src->p_id, (size_t)np * sizeof(int32_t));
        std::memcpy(dst->p_owner, src->p_owner, (size_t)np * sizeof(int32_t));
        std::memcpy(dst->p_ships, src->p_ships, (size_t)np * sizeof(double));
        std::memcpy(dst->p_x, src->p_x, (size_t)np * sizeof(double));
        std::memcpy(dst->p_y, src->p_y, (size_t)np * sizeof(double));
        std::memcpy(dst->p_prod, src->p_prod, (size_t)np * sizeof(double));
        std::memcpy(dst->p_radius, src->p_radius, (size_t)np * sizeof(double));
        std::memcpy(dst->p_flags, src->p_flags, (size_t)np * sizeof(int32_t));
        std::memcpy(dst->p_region, src->p_region, (size_t)np * sizeof(double));
    }

    const int32_t nf = src->n_fleets;
    dst->n_fleets = nf;
    if (nf > 0) {
        std::memcpy(dst->fl_id, src->fl_id, (size_t)nf * sizeof(int32_t));
        std::memcpy(dst->fl_owner, src->fl_owner, (size_t)nf * sizeof(int32_t));
        std::memcpy(dst->fl_source_id, src->fl_source_id, (size_t)nf * sizeof(int32_t));
        std::memcpy(dst->fl_target_idx, src->fl_target_idx, (size_t)nf * sizeof(int32_t));
        std::memcpy(dst->fl_spu, src->fl_spu, (size_t)nf * sizeof(double));
        std::memcpy(dst->fl_unit_start, src->fl_unit_start, (size_t)nf * sizeof(int32_t));
        std::memcpy(dst->fl_unit_count, src->fl_unit_count, (size_t)nf * sizeof(int32_t));
        std::memcpy(dst->fl_ships, src->fl_ships, (size_t)nf * sizeof(double));
        std::memcpy(dst->fl_cx, src->fl_cx, (size_t)nf * sizeof(double));
        std::memcpy(dst->fl_cy, src->fl_cy, (size_t)nf * sizeof(double));
        std::memcpy(dst->fl_radius, src->fl_radius, (size_t)nf * sizeof(double));
        std::memcpy(dst->fl_region, src->fl_region, (size_t)nf * sizeof(double));
    }

    const int32_t nu = src->n_units;
    dst->n_units = nu;
    if (nu > 0) {
        std::memcpy(dst->ux, src->ux, (size_t)nu * sizeof(double));
        std::memcpy(dst->uy, src->uy, (size_t)nu * sizeof(double));
        std::memcpy(dst->uhx, src->uhx, (size_t)nu * sizeof(double));
        std::memcpy(dst->uhy, src->uhy, (size_t)nu * sizeof(double));
        std::memcpy(dst->u_px, src->u_px, (size_t)nu * sizeof(double));
        std::memcpy(dst->u_py, src->u_py, (size_t)nu * sizeof(double));
        std::memcpy(dst->u_age, src->u_age, (size_t)nu * sizeof(int32_t));
        std::memcpy(dst->u_uid, src->u_uid, (size_t)nu * sizeof(int32_t));
        std::memcpy(dst->u_turn_rate, src->u_turn_rate, (size_t)nu * sizeof(double));
        std::memcpy(dst->u_turn_clock, src->u_turn_clock, (size_t)nu * sizeof(double));
        std::memcpy(dst->u_slide_planet, src->u_slide_planet, (size_t)nu * sizeof(int32_t));
        std::memcpy(dst->u_collide_planet, src->u_collide_planet, (size_t)nu * sizeof(int32_t));
    }

    if (src->mode_state.game_mode == g3_modes::MODE_CLASSIC && dst->mode_state.game_mode == g3_modes::MODE_CLASSIC) {
        dst->mode_state.game_mode = g3_modes::MODE_CLASSIC;
    } else {
        dst->mode_state = src->mode_state;
    }
}

// ============================================================================
// Compact Active-Slice SimState Snapshot (for MCTS internal-node caching)
// ============================================================================

namespace {

constexpr uint32_t SIM_COMPACT_MAGIC = 0x53434D50u; // "SCMP"
constexpr uint8_t SIM_COMPACT_VERSION = 1u;
constexpr uint8_t SIM_COMPACT_FLAG_SLIDE_STATE = (1u << 0);
constexpr uint8_t SIM_COMPACT_FLAG_PLANET_EXTRA = (1u << 1);
constexpr uint8_t SIM_COMPACT_FLAG_MODE_TIMERS = (1u << 2);
constexpr uint8_t SIM_COMPACT_FLAG_MODE_FULL = (1u << 3);

struct SimCompactHeader {
    uint32_t magic;
    uint8_t version;
    uint8_t flags;
    uint16_t reserved;
    int32_t tick;
    int32_t next_fleet_id;
    int32_t next_uid;
    int32_t done;
    int32_t winner;
    int32_t n_planets;
    int32_t n_fleets;
    int32_t n_units;
    double single_owner_seconds;
};
static_assert(sizeof(SimCompactHeader) == 48, "SimCompactHeader must be 48 bytes");

struct SimCompactModeTimers {
    int32_t game_mode;
    int32_t reserved;
    double mode_elapsed;
    double mode_timer;
};
static_assert(sizeof(SimCompactModeTimers) == 24, "SimCompactModeTimers must be 24 bytes");

struct SimCompactModeFullHeader {
    int32_t game_mode;
    int32_t standoff_count;
    int32_t zap_owner;
    int32_t zap_nuked_fleets;
    int32_t king_owner;
    int32_t king_nuked;
    int32_t empires_prod_ready;
    int32_t divide_enabled;
    int32_t n_triangles;
    int32_t mode_subflags; // bit 0: standoff_enabled, bit 1: empires_enabled
    double mode_elapsed;
    double mode_timer;
    uint64_t rng_hi;
    uint64_t rng_lo;
    double standoff_t;
    double zap_t;
    double zap_line_t;
    double king_t;
    double divide_clock;
};
static_assert(sizeof(SimCompactModeFullHeader) == 112, "SimCompactModeFullHeader must be 112 bytes");

static inline uint8_t compute_sim_compact_flags(const SimState* st) {
    uint8_t flags = 0u;
    if (st->use_tangent_slide != 0) {
        flags |= SIM_COMPACT_FLAG_SLIDE_STATE;
    }
    const g3_modes::ModeState& ms = st->mode_state;
    if (ms.game_mode != g3_modes::MODE_CLASSIC) {
        if (ms.empires_enabled != 0 || ms.game_mode == g3_modes::MODE_DIVIDE) {
            flags |= SIM_COMPACT_FLAG_PLANET_EXTRA;
        }
        if (ms.standoff_enabled == 0 && ms.zap_enabled == 0 && ms.king_enabled == 0 &&
            ms.empires_enabled == 0 && ms.game_mode != g3_modes::MODE_DIVIDE) {
            flags |= SIM_COMPACT_FLAG_MODE_TIMERS;
        } else {
            flags |= SIM_COMPACT_FLAG_MODE_FULL;
        }
    }
    return flags;
}

static inline int32_t sim_compact_size_impl(const SimState* st, uint8_t flags) {
    if (!st) return -1;
    const int32_t np = st->n_planets;
    const int32_t nf = st->n_fleets;
    const int32_t nu = st->n_units;
    if (np < 0 || np > SIM_MAX_PLANETS || nf < 0 || nf > SIM_MAX_FLEETS || nu < 0 || nu > SIM_MAX_UNITS) {
        return -1;
    }
    size_t total = sizeof(SimCompactHeader);
    total += static_cast<size_t>(np) * (sizeof(int32_t) + sizeof(double));
    if (flags & SIM_COMPACT_FLAG_PLANET_EXTRA) {
        total += static_cast<size_t>(np) * (sizeof(double) + sizeof(int32_t) + sizeof(double));
    }
    if (nf > 0) {
        total += static_cast<size_t>(nf) * (6u * sizeof(int32_t) + 6u * sizeof(double));
    }
    if (nu > 0) {
        const size_t u_per = 8u * sizeof(double) + ((flags & SIM_COMPACT_FLAG_SLIDE_STATE) ? 4u : 2u) * sizeof(int32_t);
        total += static_cast<size_t>(nu) * u_per;
    }
    if (flags & SIM_COMPACT_FLAG_MODE_TIMERS) {
        total += sizeof(SimCompactModeTimers);
    } else if (flags & SIM_COMPACT_FLAG_MODE_FULL) {
        const g3_modes::ModeState& ms = st->mode_state;
        if (ms.standoff_count < 0 || ms.standoff_count > g3_modes::STANDOFF_BUF ||
            ms.n_triangles < 0 || ms.n_triangles > g3_modes::MAX_TRIANGLES) {
            return -1;
        }
        total += sizeof(SimCompactModeFullHeader);
        if (ms.standoff_enabled != 0 && ms.standoff_count > 0) {
            total += static_cast<size_t>(ms.standoff_count) * (static_cast<size_t>(np) * sizeof(int32_t) + sizeof(double));
        }
        if (ms.empires_enabled != 0) {
            total += static_cast<size_t>(np) * sizeof(int32_t);
            total += static_cast<size_t>(ms.n_triangles) * sizeof(int32_t);
            total += static_cast<size_t>(g3_modes::MAX_PLAYERS) * sizeof(double);
        }
    }
    return static_cast<int32_t>(total);
}

static inline void compact_write(uint8_t*& cur, const void* src, size_t nbytes) {
    if (nbytes > 0) {
        std::memcpy(cur, src, nbytes);
        cur += nbytes;
    }
}

static inline bool compact_read(const uint8_t*& cur, const uint8_t* end, void* dst, size_t nbytes) {
    if (nbytes == 0) return true;
    if (static_cast<size_t>(end - cur) < nbytes) return false;
    std::memcpy(dst, cur, nbytes);
    cur += nbytes;
    return true;
}

} // namespace

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

int32_t step_physics_cpp(
    int32_t n_planets,
    int32_t* p_owner,
    double* p_ships,
    const double* p_x,
    const double* p_y,
    const double* p_prod,
    const double* p_radius,
    int32_t n_fleets,
    const int32_t* fl_owner,
    const int32_t* fl_target_idx,
    const double* fl_spu,
    int32_t* fl_unit_start,
    int32_t* fl_unit_count,
    double* fl_out_ships,
    double* fl_out_cx,
    double* fl_out_cy,
    double* fl_out_radius,
    int32_t total_units,
    double* ux,
    double* uy,
    double* uhx,
    double* uhy,
    double* u_px,
    double* u_py,
    int32_t* u_age,
    int32_t* u_uid,
    double* u_turn_rate,
    double* u_turn_clock,
    double tick_dt,
    double fleet_speed,
    int32_t substeps,
    double ship_radius,
    double sep_stiffness,
    double max_sep_push,
    int32_t sep_mode,
    double prod_divisor,
    double obstacle_escape_eps,
    double turn_rate,
    double turn_min_speed_factor
) {
    if (n_planets <= 0) return 0;

    if (n_planets <= SIM_MAX_PLANETS && n_fleets <= SIM_MAX_FLEETS && total_units <= SIM_MAX_UNITS) {
        PhysicsScratch& s = get_physics_scratch();

        return run_physics_substeps(
            n_planets, p_owner, p_ships, p_x, p_y, p_prod, p_radius,
            n_fleets, fl_owner, fl_target_idx, fl_spu, fl_unit_start, fl_unit_count,
            fl_out_ships, fl_out_cx, fl_out_cy, fl_out_radius,
            total_units, ux, uy, uhx, uhy,
            u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
            tick_dt, fleet_speed, substeps, ship_radius,
            sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
            turn_rate, turn_min_speed_factor,
            s.u_alive, s.fl_alive_cnt, s.tmp_x, s.tmp_y,
            s.arr_buckets, s.dirty_planets, s.near_planets,
            s.p_min_r, s.p_min_r2, s.p_land_r, s.p_land_r2_guard, s.p_prod_sub,
            s.tgt_head, s.grp_head, s.grp_tail, s.grp_cnt, s.grp_owner, s.grp_next, s.fl_next, s.grp_uids, s.grp_x, s.grp_y
        );
    }

    const size_t sz_p = (size_t)n_planets;
    const size_t sz_f = (size_t)(n_fleets > 0 ? n_fleets : 0);
    const size_t sz_u = (size_t)(total_units > 0 ? total_units : 0);

    std::vector<uint8_t> u_alive(sz_u);
    std::vector<int32_t> fl_alive_cnt(sz_f);
    std::vector<double> tmp_x(sz_u);
    std::vector<double> tmp_y(sz_u);
    std::vector<ArrivalBucket> arr_buckets(sz_p);
    std::vector<int32_t> dirty_planets(sz_p);
    std::vector<int32_t> near_planets(sz_p);
    std::vector<double> p_min_r(sz_p);
    std::vector<double> p_min_r2(sz_p);
    std::vector<double> p_land_r(sz_p);
    std::vector<double> p_land_r2_guard(sz_p);
    std::vector<double> p_prod_sub(sz_p);
    std::vector<int32_t> tgt_head(sz_p);
    std::vector<int32_t> grp_head(sz_f);
    std::vector<int32_t> grp_tail(sz_f);
    std::vector<int32_t> grp_cnt(sz_f);
    std::vector<int32_t> grp_owner(sz_f);
    std::vector<int32_t> grp_next(sz_f);
    std::vector<int32_t> fl_next(sz_f);
    std::vector<int32_t> grp_uids(sz_u);
    std::vector<double> grp_x(sz_u);
    std::vector<double> grp_y(sz_u);

    return run_physics_substeps(
        n_planets, p_owner, p_ships, p_x, p_y, p_prod, p_radius,
        n_fleets, fl_owner, fl_target_idx, fl_spu, fl_unit_start, fl_unit_count,
        fl_out_ships, fl_out_cx, fl_out_cy, fl_out_radius,
        total_units, ux, uy, uhx, uhy,
        u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
        tick_dt, fleet_speed, substeps, ship_radius,
        sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
        turn_rate, turn_min_speed_factor,
        u_alive.data(), fl_alive_cnt.data(), tmp_x.data(), tmp_y.data(),
        arr_buckets.data(), dirty_planets.data(), near_planets.data(),
        p_min_r.data(), p_min_r2.data(), p_land_r.data(), p_land_r2_guard.data(), p_prod_sub.data(),
        tgt_head.data(), grp_head.data(), grp_tail.data(), grp_cnt.data(), grp_owner.data(), grp_next.data(), fl_next.data(), grp_uids.data(), grp_x.data(), grp_y.data()
    );
}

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
) {
    if (n_planets < 0 || n_planets > SIM_MAX_PLANETS) return nullptr;
    SimState* st = new SimState();
    st->width = width;
    st->height = height;
    st->fleet_speed = fleet_speed;
    st->tick_dt = tick_dt;
    st->ship_radius = ship_radius;
    st->sep_stiffness = sep_stiffness;
    st->max_sep_push = max_sep_push;
    st->prod_divisor = PRODUCTION_DIVISOR;
    st->obstacle_escape_eps = obstacle_escape_eps;
    st->turn_rate = turn_rate;
    st->turn_min_speed_factor = turn_min_speed_factor;
    st->max_ticks = max_ticks;
    st->substeps = substeps < 1 ? 1 : substeps;
    st->sep_mode = sep_mode;
    st->allow_redirect = allow_redirect;
    st->items_max = ITEMS_MAX;
    st->items_reserved = ITEMS_RESERVED;
    st->base_item_users = BASE_ITEM_USERS;
    st->rules_mode = 0;
    st->use_tangent_slide = 0;
    st->use_g3_fleet_spawn = 0;
    st->exact_float_sends = 0;
    st->use_item_table_cap = 1;
    st->tick_rate_correction = 0;
    st->fleet_radius_base = 0.0;
    st->stuck_jitter_seconds = 1.20;
    st->ship_sep_dist = DEFAULT_SHIP_SEP_DIST;
    st->single_owner_end_seconds = SINGLE_OWNER_END_SECONDS;
    st->player_team[0] = 0;
    for (int32_t i = 1; i < g3_modes::MAX_PLAYERS; ++i) {
        st->player_team[i] = i;
    }
    st->tick = 0;
    st->next_fleet_id = 1000;
    st->next_uid = 0;
    st->done = 0;
    st->winner = 0;
    st->single_owner_seconds = 0.0;

    st->n_planets = n_planets;
    for (int32_t i = 0; i < n_planets; ++i) {
        st->p_id[i] = p_id[i];
        st->p_owner[i] = p_owner[i];
        st->p_ships[i] = p_ships[i];
        st->p_x[i] = p_x[i];
        st->p_y[i] = p_y[i];
        st->p_prod[i] = p_prod[i];
        st->p_radius[i] = p_radius[i];
        st->p_flags[i] = 0;
        st->p_region[i] = 0.0;
    }
    st->n_fleets = 0;
    st->n_units = 0;
    st->mode_state.reset();
    return st;
}

void sim_set_meta(SimState* st, int32_t tick, int32_t next_fleet_id, int32_t done, int32_t winner) {
    if (!st) return;
    st->tick = tick;
    st->next_fleet_id = next_fleet_id;
    st->done = done;
    st->winner = winner;
}

void sim_set_single_owner_seconds(SimState* st, double seconds) {
    if (!st) return;
    st->single_owner_seconds = seconds > 0.0 ? seconds : 0.0;
}

double sim_get_single_owner_seconds(const SimState* st) {
    if (!st) return 0.0;
    return st->single_owner_seconds;
}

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
) {
    if (!st) return -1;
    if (n_fleets < 0 || n_fleets > SIM_MAX_FLEETS) return -1;
    if (n_units < 0 || n_units > SIM_MAX_UNITS) return -1;
    st->n_fleets = n_fleets;
    st->n_units = n_units;
    for (int32_t f = 0; f < n_fleets; ++f) {
        st->fl_id[f] = fl_id[f];
        st->fl_owner[f] = fl_owner[f];
        st->fl_source_id[f] = fl_source_id[f];
        st->fl_target_idx[f] = fl_target_idx[f];
        st->fl_ships[f] = fl_ships[f];
        st->fl_cx[f] = fl_cx[f];
        st->fl_cy[f] = fl_cy[f];
        st->fl_radius[f] = fl_radius[f];
        st->fl_unit_start[f] = fl_unit_start[f];
        const int32_t cnt = fl_unit_count[f];
        st->fl_unit_count[f] = cnt;
        st->fl_spu[f] = fl_ships[f] / (double)(cnt > 1 ? cnt : 1);
        st->fl_region[f] = 0.0;
    }
    if (n_units > 0) {
        std::memcpy(st->ux, ux, (size_t)n_units * sizeof(double));
        std::memcpy(st->uy, uy, (size_t)n_units * sizeof(double));
        if (uhx && uhy) {
            std::memcpy(st->uhx, uhx, (size_t)n_units * sizeof(double));
            std::memcpy(st->uhy, uhy, (size_t)n_units * sizeof(double));
        } else {
            for (int32_t f = 0; f < n_fleets; ++f) {
                const int32_t tgt = st->fl_target_idx[f];
                const int32_t start = st->fl_unit_start[f];
                const int32_t end = start + st->fl_unit_count[f];
                if (tgt >= 0 && tgt < st->n_planets) {
                    const double tx = st->p_x[tgt];
                    const double ty = st->p_y[tgt];
                    for (int32_t u = start; u < end; ++u) {
                        const double dx = tx - st->ux[u];
                        const double dy = ty - st->uy[u];
                        const double d2 = dx * dx + dy * dy;
                        if (d2 > EPS_DIST2) {
                            const double d = std::sqrt(d2);
                            st->uhx[u] = dx / d;
                            st->uhy[u] = dy / d;
                        } else {
                            st->uhx[u] = 1.0;
                            st->uhy[u] = 0.0;
                        }
                    }
                } else {
                    for (int32_t u = start; u < end; ++u) {
                        st->uhx[u] = 1.0;
                        st->uhy[u] = 0.0;
                    }
                }
            }
        }
        for (int32_t u = 0; u < n_units; ++u) {
            st->u_px[u] = st->ux[u];
            st->u_py[u] = st->uy[u];
            st->u_age[u] = 0;
            st->u_uid[u] = st->next_uid++;
            st->u_turn_rate[u] = st->turn_rate;
            st->u_turn_clock[u] = 0.0;
            st->u_slide_planet[u] = -1;
            st->u_collide_planet[u] = -1;
        }
    }
    return 0;
}

void sim_destroy(SimState* st) {
    delete st;
}

SimState* sim_clone(const SimState* src) {
    if (!src) return nullptr;
    SimState* dst = new SimState();
    copy_sim_state_fast(src, dst);
    return dst;
}

void sim_copy_into(const SimState* src, SimState* dst) {
    if (!src || !dst) return;
    copy_sim_state_fast(src, dst);
}

int32_t sim_compact_size(const SimState* st) {
    if (!st) return -1;
    const uint8_t flags = compute_sim_compact_flags(st);
    return sim_compact_size_impl(st, flags);
}

int32_t sim_save_compact(const SimState* st, void* dst_buf, int32_t buf_cap) {
    if (!st || !dst_buf || buf_cap <= 0) return -1;
    const uint8_t flags = compute_sim_compact_flags(st);
    const int32_t needed = sim_compact_size_impl(st, flags);
    if (needed <= 0 || buf_cap < needed) return -1;

    uint8_t* const base = static_cast<uint8_t*>(dst_buf);
    uint8_t* cur = base;

    const int32_t np = st->n_planets;
    const int32_t nf = st->n_fleets;
    const int32_t nu = st->n_units;

    SimCompactHeader hdr;
    hdr.magic = SIM_COMPACT_MAGIC;
    hdr.version = SIM_COMPACT_VERSION;
    hdr.flags = flags;
    hdr.reserved = 0u;
    hdr.tick = st->tick;
    hdr.next_fleet_id = st->next_fleet_id;
    hdr.next_uid = st->next_uid;
    hdr.done = st->done;
    hdr.winner = st->winner;
    hdr.n_planets = np;
    hdr.n_fleets = nf;
    hdr.n_units = nu;
    hdr.single_owner_seconds = st->single_owner_seconds;
    compact_write(cur, &hdr, sizeof(hdr));

    if (np > 0) {
        compact_write(cur, st->p_owner, static_cast<size_t>(np) * sizeof(int32_t));
        compact_write(cur, st->p_ships, static_cast<size_t>(np) * sizeof(double));
        if (flags & SIM_COMPACT_FLAG_PLANET_EXTRA) {
            compact_write(cur, st->p_prod, static_cast<size_t>(np) * sizeof(double));
            compact_write(cur, st->p_flags, static_cast<size_t>(np) * sizeof(int32_t));
            compact_write(cur, st->p_region, static_cast<size_t>(np) * sizeof(double));
        }
    }

    if (nf > 0) {
        const size_t nf_i = static_cast<size_t>(nf) * sizeof(int32_t);
        const size_t nf_d = static_cast<size_t>(nf) * sizeof(double);
        compact_write(cur, st->fl_id, nf_i);
        compact_write(cur, st->fl_owner, nf_i);
        compact_write(cur, st->fl_source_id, nf_i);
        compact_write(cur, st->fl_target_idx, nf_i);
        compact_write(cur, st->fl_unit_start, nf_i);
        compact_write(cur, st->fl_unit_count, nf_i);
        compact_write(cur, st->fl_spu, nf_d);
        compact_write(cur, st->fl_ships, nf_d);
        compact_write(cur, st->fl_cx, nf_d);
        compact_write(cur, st->fl_cy, nf_d);
        compact_write(cur, st->fl_radius, nf_d);
        compact_write(cur, st->fl_region, nf_d);
    }

    if (nu > 0) {
        const size_t nu_i = static_cast<size_t>(nu) * sizeof(int32_t);
        const size_t nu_d = static_cast<size_t>(nu) * sizeof(double);
        compact_write(cur, st->ux, nu_d);
        compact_write(cur, st->uy, nu_d);
        compact_write(cur, st->uhx, nu_d);
        compact_write(cur, st->uhy, nu_d);
        compact_write(cur, st->u_px, nu_d);
        compact_write(cur, st->u_py, nu_d);
        compact_write(cur, st->u_age, nu_i);
        compact_write(cur, st->u_uid, nu_i);
        compact_write(cur, st->u_turn_rate, nu_d);
        compact_write(cur, st->u_turn_clock, nu_d);
        if (flags & SIM_COMPACT_FLAG_SLIDE_STATE) {
            compact_write(cur, st->u_slide_planet, nu_i);
            compact_write(cur, st->u_collide_planet, nu_i);
        }
    }

    if (flags & SIM_COMPACT_FLAG_MODE_TIMERS) {
        SimCompactModeTimers mt;
        mt.game_mode = st->mode_state.game_mode;
        mt.reserved = 0;
        mt.mode_elapsed = st->mode_state.mode_elapsed;
        mt.mode_timer = st->mode_state.mode_timer;
        compact_write(cur, &mt, sizeof(mt));
    } else if (flags & SIM_COMPACT_FLAG_MODE_FULL) {
        const g3_modes::ModeState& ms = st->mode_state;
        SimCompactModeFullHeader mf;
        mf.game_mode = ms.game_mode;
        mf.standoff_count = ms.standoff_count;
        mf.zap_owner = ms.zap_owner;
        mf.zap_nuked_fleets = ms.zap_nuked_fleets;
        mf.king_owner = ms.king_owner;
        mf.king_nuked = ms.king_nuked;
        mf.empires_prod_ready = ms.empires_prod_ready;
        mf.divide_enabled = ms.divide_enabled;
        mf.n_triangles = ms.n_triangles;
        mf.mode_subflags = ((ms.standoff_enabled != 0) ? 1 : 0) | ((ms.empires_enabled != 0) ? 2 : 0);
        mf.mode_elapsed = ms.mode_elapsed;
        mf.mode_timer = ms.mode_timer;
        mf.rng_hi = ms.rng_hi;
        mf.rng_lo = ms.rng_lo;
        mf.standoff_t = ms.standoff_t;
        mf.zap_t = ms.zap_t;
        mf.zap_line_t = ms.zap_line_t;
        mf.king_t = ms.king_t;
        mf.divide_clock = ms.divide_clock;
        compact_write(cur, &mf, sizeof(mf));
        if (ms.standoff_enabled != 0 && ms.standoff_count > 0) {
            const size_t row_bytes = static_cast<size_t>(np) * sizeof(int32_t);
            for (int32_t k = 0; k < ms.standoff_count; ++k) {
                compact_write(cur, ms.shot_p_owner[k], row_bytes);
            }
            compact_write(cur, ms.shot_total_ships, static_cast<size_t>(ms.standoff_count) * sizeof(double));
        }
        if (ms.empires_enabled != 0) {
            compact_write(cur, ms.empires_track_owner, static_cast<size_t>(np) * sizeof(int32_t));
            compact_write(cur, ms.tri_team, static_cast<size_t>(ms.n_triangles) * sizeof(int32_t));
            compact_write(cur, ms.empires_area_scores, static_cast<size_t>(g3_modes::MAX_PLAYERS) * sizeof(double));
        }
    }

    const int32_t written = static_cast<int32_t>(cur - base);
    return (written == needed) ? written : -1;
}

int32_t sim_load_compact(SimState* dst, const void* src_buf, int32_t src_len) {
    if (!dst || !src_buf || src_len < static_cast<int32_t>(sizeof(SimCompactHeader))) return -1;
    const uint8_t* const base = static_cast<const uint8_t*>(src_buf);
    const size_t total_len = static_cast<size_t>(src_len);
    const uint8_t* const end = base + total_len;
    const uint8_t* cur = base;

    SimCompactHeader hdr;
    if (!compact_read(cur, end, &hdr, sizeof(hdr))) return -1;
    if (hdr.magic != SIM_COMPACT_MAGIC || hdr.version != SIM_COMPACT_VERSION) return -1;
    const uint8_t flags = hdr.flags;
    if (flags != compute_sim_compact_flags(dst)) return -1;
    if (hdr.n_planets != dst->n_planets) return -1;
    const int32_t np = hdr.n_planets;
    const int32_t nf = hdr.n_fleets;
    const int32_t nu = hdr.n_units;
    if (np < 0 || np > SIM_MAX_PLANETS || nf < 0 || nf > SIM_MAX_FLEETS || nu < 0 || nu > SIM_MAX_UNITS) {
        return -1;
    }

    // Atomic pre-validation: verify exact buffer length, mode header compatibility, and fleet unit
    // slice bounds before mutating a single byte of dst.
    size_t expected_len = sizeof(SimCompactHeader);
    expected_len += static_cast<size_t>(np) * (sizeof(int32_t) + sizeof(double));
    if (flags & SIM_COMPACT_FLAG_PLANET_EXTRA) {
        expected_len += static_cast<size_t>(np) * (sizeof(double) + sizeof(int32_t) + sizeof(double));
    }
    const size_t fleets_off = expected_len;
    if (nf > 0) {
        expected_len += static_cast<size_t>(nf) * (6u * sizeof(int32_t) + 6u * sizeof(double));
    }
    if (nu > 0) {
        const size_t u_per = 8u * sizeof(double) + ((flags & SIM_COMPACT_FLAG_SLIDE_STATE) ? 4u : 2u) * sizeof(int32_t);
        expected_len += static_cast<size_t>(nu) * u_per;
    }
    const size_t mode_off = expected_len;
    if (flags & SIM_COMPACT_FLAG_MODE_TIMERS) {
        if (total_len < mode_off + sizeof(SimCompactModeTimers)) return -1;
        SimCompactModeTimers mt_peek;
        std::memcpy(&mt_peek, base + mode_off, sizeof(mt_peek));
        if (mt_peek.game_mode != dst->mode_state.game_mode) return -1;
        expected_len += sizeof(SimCompactModeTimers);
    } else if (flags & SIM_COMPACT_FLAG_MODE_FULL) {
        if (total_len < mode_off + sizeof(SimCompactModeFullHeader)) return -1;
        SimCompactModeFullHeader mf_peek;
        std::memcpy(&mf_peek, base + mode_off, sizeof(mf_peek));
        const g3_modes::ModeState& ms = dst->mode_state;
        if (mf_peek.game_mode != ms.game_mode) return -1;
        if (mf_peek.n_triangles < 0 || mf_peek.n_triangles > g3_modes::MAX_TRIANGLES || mf_peek.n_triangles != ms.n_triangles) {
            return -1;
        }
        if (mf_peek.standoff_count < 0 || mf_peek.standoff_count > g3_modes::STANDOFF_BUF) return -1;
        if ((mf_peek.mode_subflags & ~3) != 0) return -1;
        const bool has_standoff = (mf_peek.mode_subflags & 1) != 0;
        const bool has_empires = (mf_peek.mode_subflags & 2) != 0;
        if (has_standoff != (ms.standoff_enabled != 0)) return -1;
        if (has_empires != (ms.empires_enabled != 0)) return -1;
        expected_len += sizeof(SimCompactModeFullHeader);
        if (has_standoff && mf_peek.standoff_count > 0) {
            expected_len += static_cast<size_t>(mf_peek.standoff_count) * (static_cast<size_t>(np) * sizeof(int32_t) + sizeof(double));
        }
        if (has_empires) {
            expected_len += static_cast<size_t>(np) * sizeof(int32_t);
            expected_len += static_cast<size_t>(ms.n_triangles) * sizeof(int32_t);
            expected_len += static_cast<size_t>(g3_modes::MAX_PLAYERS) * sizeof(double);
        }
    }
    if (total_len != expected_len) return -1;

    if (nf > 0) {
        const size_t nf_i = static_cast<size_t>(nf) * sizeof(int32_t);
        const uint8_t* const p_ustart = base + fleets_off + 4u * nf_i;
        const uint8_t* const p_ucount = base + fleets_off + 5u * nf_i;
        for (int32_t f = 0; f < nf; ++f) {
            int32_t u_start = 0;
            int32_t u_count = 0;
            std::memcpy(&u_start, p_ustart + static_cast<size_t>(f) * sizeof(int32_t), sizeof(int32_t));
            std::memcpy(&u_count, p_ucount + static_cast<size_t>(f) * sizeof(int32_t), sizeof(int32_t));
            if (u_start < 0 || u_count < 0 ||
                static_cast<int64_t>(u_start) + static_cast<int64_t>(u_count) > static_cast<int64_t>(nu)) {
                return -1;
            }
        }
    }

    dst->tick = hdr.tick;
    dst->next_fleet_id = hdr.next_fleet_id;
    dst->next_uid = hdr.next_uid;
    dst->done = hdr.done;
    dst->winner = hdr.winner;
    dst->single_owner_seconds = hdr.single_owner_seconds;

    if (np > 0) {
        if (!compact_read(cur, end, dst->p_owner, static_cast<size_t>(np) * sizeof(int32_t))) return -1;
        if (!compact_read(cur, end, dst->p_ships, static_cast<size_t>(np) * sizeof(double))) return -1;
        if (flags & SIM_COMPACT_FLAG_PLANET_EXTRA) {
            if (!compact_read(cur, end, dst->p_prod, static_cast<size_t>(np) * sizeof(double))) return -1;
            if (!compact_read(cur, end, dst->p_flags, static_cast<size_t>(np) * sizeof(int32_t))) return -1;
            if (!compact_read(cur, end, dst->p_region, static_cast<size_t>(np) * sizeof(double))) return -1;
        }
    }

    dst->n_fleets = nf;
    if (nf > 0) {
        const size_t nf_i = static_cast<size_t>(nf) * sizeof(int32_t);
        const size_t nf_d = static_cast<size_t>(nf) * sizeof(double);
        if (!compact_read(cur, end, dst->fl_id, nf_i)) return -1;
        if (!compact_read(cur, end, dst->fl_owner, nf_i)) return -1;
        if (!compact_read(cur, end, dst->fl_source_id, nf_i)) return -1;
        if (!compact_read(cur, end, dst->fl_target_idx, nf_i)) return -1;
        if (!compact_read(cur, end, dst->fl_unit_start, nf_i)) return -1;
        if (!compact_read(cur, end, dst->fl_unit_count, nf_i)) return -1;
        if (!compact_read(cur, end, dst->fl_spu, nf_d)) return -1;
        if (!compact_read(cur, end, dst->fl_ships, nf_d)) return -1;
        if (!compact_read(cur, end, dst->fl_cx, nf_d)) return -1;
        if (!compact_read(cur, end, dst->fl_cy, nf_d)) return -1;
        if (!compact_read(cur, end, dst->fl_radius, nf_d)) return -1;
        if (!compact_read(cur, end, dst->fl_region, nf_d)) return -1;
    }

    dst->n_units = nu;
    if (nu > 0) {
        const size_t nu_i = static_cast<size_t>(nu) * sizeof(int32_t);
        const size_t nu_d = static_cast<size_t>(nu) * sizeof(double);
        if (!compact_read(cur, end, dst->ux, nu_d)) return -1;
        if (!compact_read(cur, end, dst->uy, nu_d)) return -1;
        if (!compact_read(cur, end, dst->uhx, nu_d)) return -1;
        if (!compact_read(cur, end, dst->uhy, nu_d)) return -1;
        if (!compact_read(cur, end, dst->u_px, nu_d)) return -1;
        if (!compact_read(cur, end, dst->u_py, nu_d)) return -1;
        if (!compact_read(cur, end, dst->u_age, nu_i)) return -1;
        if (!compact_read(cur, end, dst->u_uid, nu_i)) return -1;
        if (!compact_read(cur, end, dst->u_turn_rate, nu_d)) return -1;
        if (!compact_read(cur, end, dst->u_turn_clock, nu_d)) return -1;
        if (flags & SIM_COMPACT_FLAG_SLIDE_STATE) {
            if (!compact_read(cur, end, dst->u_slide_planet, nu_i)) return -1;
            if (!compact_read(cur, end, dst->u_collide_planet, nu_i)) return -1;
        } else {
            std::fill_n(dst->u_slide_planet, nu, -1);
            std::fill_n(dst->u_collide_planet, nu, -1);
        }
    }

    if (flags & SIM_COMPACT_FLAG_MODE_TIMERS) {
        SimCompactModeTimers mt;
        if (!compact_read(cur, end, &mt, sizeof(mt))) return -1;
        dst->mode_state.mode_elapsed = mt.mode_elapsed;
        dst->mode_state.mode_timer = mt.mode_timer;
    } else if (flags & SIM_COMPACT_FLAG_MODE_FULL) {
        SimCompactModeFullHeader mf;
        if (!compact_read(cur, end, &mf, sizeof(mf))) return -1;
        g3_modes::ModeState& ms = dst->mode_state;
        const bool has_standoff = (mf.mode_subflags & 1) != 0;
        const bool has_empires = (mf.mode_subflags & 2) != 0;

        ms.standoff_count = mf.standoff_count;
        ms.zap_owner = mf.zap_owner;
        ms.zap_nuked_fleets = mf.zap_nuked_fleets;
        ms.king_owner = mf.king_owner;
        ms.king_nuked = mf.king_nuked;
        ms.empires_prod_ready = mf.empires_prod_ready;
        ms.divide_enabled = mf.divide_enabled;
        ms.mode_elapsed = mf.mode_elapsed;
        ms.mode_timer = mf.mode_timer;
        ms.rng_hi = mf.rng_hi;
        ms.rng_lo = mf.rng_lo;
        ms.standoff_t = mf.standoff_t;
        ms.zap_t = mf.zap_t;
        ms.zap_line_t = mf.zap_line_t;
        ms.king_t = mf.king_t;
        ms.divide_clock = mf.divide_clock;

        if (has_standoff && mf.standoff_count > 0) {
            const size_t row_bytes = static_cast<size_t>(np) * sizeof(int32_t);
            for (int32_t k = 0; k < mf.standoff_count; ++k) {
                if (!compact_read(cur, end, ms.shot_p_owner[k], row_bytes)) return -1;
            }
            if (!compact_read(cur, end, ms.shot_total_ships, static_cast<size_t>(mf.standoff_count) * sizeof(double))) return -1;
        }
        if (has_empires) {
            if (!compact_read(cur, end, ms.empires_track_owner, static_cast<size_t>(np) * sizeof(int32_t))) return -1;
            if (!compact_read(cur, end, ms.tri_team, static_cast<size_t>(ms.n_triangles) * sizeof(int32_t))) return -1;
            if (!compact_read(cur, end, ms.empires_area_scores, static_cast<size_t>(g3_modes::MAX_PLAYERS) * sizeof(double))) return -1;
        }
    }

    return (cur == end) ? src_len : -1;
}

int32_t sim_send_order(SimState* st, int32_t player, int32_t src_id, int32_t dst_id, int32_t percent) {
    if (!st || st->done) return -1;
    return st->apply_send(player, src_id, dst_id, percent);
}

void sim_redir_order(SimState* st, int32_t player, int32_t fleet_id, int32_t dst_id) {
    if (!st || st->done) return;
    st->apply_redir(player, fleet_id, dst_id);
}

void sim_step_with_orders(SimState* st, int32_t n_orders, const COrder* orders) {
    if (!st || st->done) return;
    for (int32_t i = 0; i < n_orders; ++i) {
        const COrder& o = orders[i];
        if (o.kind == 0) {
            st->apply_send(o.player, o.a, o.b, o.percent);
        } else if (o.kind == 1) {
            st->apply_redir(o.player, o.a, o.b);
        }
    }
    st->step_one_tick();
}

int32_t sim_step_ticks(SimState* st, int32_t n_ticks) {
    if (!st) return 0;
    return st->step_n_ticks_fast(n_ticks);
}

void sim_get_meta(const SimState* st, int32_t* out_meta) {
    if (!st || !out_meta) return;
    out_meta[0] = st->tick;
    out_meta[1] = st->done;
    out_meta[2] = st->winner;
    out_meta[3] = st->n_planets;
    out_meta[4] = st->n_fleets;
    out_meta[5] = st->n_units;
    out_meta[6] = st->next_fleet_id;
}

void sim_get_config(const SimState* st, double* out_f64, int32_t* out_i32) {
    if (!st) return;
    if (out_f64) {
        out_f64[0] = st->width;
        out_f64[1] = st->height;
        out_f64[2] = st->fleet_speed;
        out_f64[3] = st->tick_dt;
        out_f64[4] = st->ship_radius;
        out_f64[5] = st->sep_stiffness;
        out_f64[6] = st->max_sep_push;
        out_f64[7] = st->obstacle_escape_eps;
        out_f64[8] = st->turn_rate;
        out_f64[9] = st->turn_min_speed_factor;
    }
    if (out_i32) {
        out_i32[0] = st->max_ticks;
        out_i32[1] = st->substeps;
        out_i32[2] = st->sep_mode;
        out_i32[3] = st->allow_redirect;
    }
}

void sim_read_planets(const SimState* st, int32_t* out_owner, double* out_ships) {
    if (!st || st->n_planets <= 0) return;
    const int32_t np = st->n_planets;
    std::memcpy(out_owner, st->p_owner, (size_t)np * sizeof(int32_t));
    std::memcpy(out_ships, st->p_ships, (size_t)np * sizeof(double));
}

void sim_read_planets_full(
    const SimState* st,
    int32_t* out_id,
    int32_t* out_owner,
    double* out_ships,
    double* out_x,
    double* out_y,
    double* out_prod,
    double* out_radius
) {
    if (!st || st->n_planets <= 0) return;
    const int32_t np = st->n_planets;
    std::memcpy(out_id, st->p_id, (size_t)np * sizeof(int32_t));
    std::memcpy(out_owner, st->p_owner, (size_t)np * sizeof(int32_t));
    std::memcpy(out_ships, st->p_ships, (size_t)np * sizeof(double));
    std::memcpy(out_x, st->p_x, (size_t)np * sizeof(double));
    std::memcpy(out_y, st->p_y, (size_t)np * sizeof(double));
    std::memcpy(out_prod, st->p_prod, (size_t)np * sizeof(double));
    std::memcpy(out_radius, st->p_radius, (size_t)np * sizeof(double));
}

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
) {
    if (!st || st->n_fleets <= 0) return;
    const int32_t nf = st->n_fleets;
    std::memcpy(out_id, st->fl_id, (size_t)nf * sizeof(int32_t));
    std::memcpy(out_owner, st->fl_owner, (size_t)nf * sizeof(int32_t));
    if (out_source_id) {
        std::memcpy(out_source_id, st->fl_source_id, (size_t)nf * sizeof(int32_t));
    }
    std::memcpy(out_target_idx, st->fl_target_idx, (size_t)nf * sizeof(int32_t));
    std::memcpy(out_unit_start, st->fl_unit_start, (size_t)nf * sizeof(int32_t));
    std::memcpy(out_unit_count, st->fl_unit_count, (size_t)nf * sizeof(int32_t));
    std::memcpy(out_ships, st->fl_ships, (size_t)nf * sizeof(double));
    std::memcpy(out_cx, st->fl_cx, (size_t)nf * sizeof(double));
    std::memcpy(out_cy, st->fl_cy, (size_t)nf * sizeof(double));
    std::memcpy(out_radius, st->fl_radius, (size_t)nf * sizeof(double));
}

void sim_read_units(const SimState* st, double* out_ux, double* out_uy) {
    if (!st || st->n_units <= 0) return;
    const int32_t nu = st->n_units;
    std::memcpy(out_ux, st->ux, (size_t)nu * sizeof(double));
    std::memcpy(out_uy, st->uy, (size_t)nu * sizeof(double));
}

void sim_read_unit_headings(const SimState* st, double* out_uhx, double* out_uhy) {
    if (!st || st->n_units <= 0) return;
    const int32_t nu = st->n_units;
    std::memcpy(out_uhx, st->uhx, (size_t)nu * sizeof(double));
    std::memcpy(out_uhy, st->uhy, (size_t)nu * sizeof(double));
}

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

void sim_get_state_view(const SimState* st, SimStateView* out) {
    if (!st || !out) return;
    out->tick = st->tick;
    out->max_ticks = st->max_ticks;
    out->done = st->done;
    out->winner = st->winner;
    out->n_planets = st->n_planets;
    out->n_fleets = st->n_fleets;
    out->tick_dt = st->tick_dt;
    out->fleet_speed = st->fleet_speed;
    out->prod_divisor = st->prod_divisor;
    out->p_id = st->p_id;
    out->p_owner = st->p_owner;
    out->p_ships = st->p_ships;
    out->p_x = st->p_x;
    out->p_y = st->p_y;
    out->p_prod = st->p_prod;
    out->p_radius = st->p_radius;
    out->fl_target_idx = st->fl_target_idx;
    out->fl_owner = st->fl_owner;
    out->fl_ships = st->fl_ships;
    out->fl_cx = st->fl_cx;
    out->fl_cy = st->fl_cy;
}

double sim_eval_heuristic_from_po(const SimState* st, int32_t player, const float* po_all, int32_t horizon) {
    if (!st) return 0.0;
    if (st->done) {
        return (st->winner == player) ? 1.0 : ((st->winner == 0) ? 0.0 : -1.0);
    }
    const int32_t opp = (player == 1) ? 2 : 1;
    double my_ships = 0.0, en_ships = 0.0;
    double my_prod = 0.0, en_prod = 0.0;
    double fut_my_prod = 0.0, fut_en_prod = 0.0;
    const int32_t np = st->n_planets;
    const int32_t last_col = (horizon > 0) ? (horizon - 1) : 0;
    for (int32_t i = 0; i < np; ++i) {
        const int32_t o = st->p_owner[i];
        const double pr = st->p_prod[i];
        if (o == player) {
            my_ships += st->p_ships[i];
            my_prod += pr;
        } else if (o == opp) {
            en_ships += st->p_ships[i];
            en_prod += pr;
        }
        if (po_all && horizon > 0) {
            const float po = po_all[i * horizon + last_col];
            if (po > 0.0f) fut_my_prod += pr;
            else if (po < 0.0f) fut_en_prod += pr;
        }
    }
    const int32_t nf = st->n_fleets;
    for (int32_t f = 0; f < nf; ++f) {
        const int32_t o = st->fl_owner[f];
        if (o == player) my_ships += st->fl_ships[f];
        else if (o == opp) en_ships += st->fl_ships[f];
    }
    const double ship_denom = (my_ships + en_ships > 30.0) ? (my_ships + en_ships) : 30.0;
    const double prod_denom = (my_prod + en_prod > 40.0) ? (my_prod + en_prod) : 40.0;
    const double fut_denom = (fut_my_prod + fut_en_prod > 40.0) ? (fut_my_prod + fut_en_prod) : 40.0;
    const double ship_adv = (my_ships - en_ships) / ship_denom;
    const double prod_adv = (my_prod - en_prod) / prod_denom;
    const double fut_prod_adv = (fut_my_prod - fut_en_prod) / fut_denom;
    const double raw = 1.15 * ship_adv + 0.70 * prod_adv + 1.10 * fut_prod_adv;
    return std::tanh(raw);
}

double sim_eval_heuristic(const SimState* st, int32_t player, int32_t horizon) {
    if (!st) return 0.0;
    if (st->done) {
        return (st->winner == player) ? 1.0 : ((st->winner == 0) ? 0.0 : -1.0);
    }
    const int32_t np = st->n_planets;
    if (np <= 0) return 0.0;
    const int32_t H = (horizon > 0 && horizon <= 64) ? horizon : 24;
    const int32_t opp = (player == 1) ? 2 : 1;
    const double step_dist_raw = st->fleet_speed * st->tick_dt;
    const double step_dist = (step_dist_raw > 1e-6) ? step_dist_raw : 1e-6;

    double my_ships = 0.0, en_ships = 0.0;
    double my_prod = 0.0, en_prod = 0.0;
    for (int32_t i = 0; i < np; ++i) {
        const int32_t o = st->p_owner[i];
        if (o == player) {
            my_ships += st->p_ships[i];
            my_prod += st->p_prod[i];
        } else if (o == opp) {
            en_ships += st->p_ships[i];
            en_prod += st->p_prod[i];
        }
    }

    static thread_local float s_my_arr[SIM_MAX_PLANETS * 64];
    static thread_local float s_en_arr[SIM_MAX_PLANETS * 64];
    uint8_t has_inc[SIM_MAX_PLANETS];
    std::memset(has_inc, 0, (size_t)np);
    std::memset(s_my_arr, 0, (size_t)(np * H) * sizeof(float));
    std::memset(s_en_arr, 0, (size_t)(np * H) * sizeof(float));

    double fut_my_ships = 0.0, fut_en_ships = 0.0;
    const int32_t nf = st->n_fleets;
    for (int32_t f = 0; f < nf; ++f) {
        const int32_t fo = st->fl_owner[f];
        const double fs = st->fl_ships[f];
        if (fo == player) my_ships += fs;
        else if (fo == opp) en_ships += fs;
        const int32_t idx_p = st->fl_target_idx[f];
        if (idx_p < 0 || idx_p >= np) {
            if (fo == player) fut_my_ships += fs;
            else if (fo == opp) fut_en_ships += fs;
            continue;
        }
        const double dx = st->p_x[idx_p] - st->fl_cx[f];
        const double dy = st->p_y[idx_p] - st->fl_cy[f];
        const double raw_d = std::sqrt(dx * dx + dy * dy) - st->p_radius[idx_p] - st->ship_radius;
        const double dist = (raw_d > 0.0) ? raw_d : 0.0;
        int32_t eta = static_cast<int32_t>(std::ceil((dist - ARRIVAL_EPS) / step_dist));
        if (eta < 1) eta = 1;
        const int32_t t_i = eta - 1;
        if (t_i >= 0 && t_i < H) {
            has_inc[idx_p] = 1;
            if (fo == player) s_my_arr[idx_p * H + t_i] += static_cast<float>(fs);
            else s_en_arr[idx_p * H + t_i] += static_cast<float>(fs);
        } else {
            if (fo == player) fut_my_ships += fs;
            else if (fo == opp) fut_en_ships += fs;
        }
    }

    double fut_my_prod = 0.0, fut_en_prod = 0.0;
    for (int32_t i = 0; i < np; ++i) {
        int32_t cur_owner = (st->p_owner[i] == player) ? 1 : ((st->p_owner[i] == 0) ? 0 : -1);
        double cur_ships = st->p_ships[i];
        const double g_i = (st->p_prod[i] / st->prod_divisor) * st->tick_dt;
        if (has_inc[i]) {
            const int32_t base = i * H;
            for (int32_t t = 0; t < H; ++t) {
                if (cur_owner != 0) cur_ships += g_i;
                const double ma = static_cast<double>(s_my_arr[base + t]);
                const double ea = static_cast<double>(s_en_arr[base + t]);
                if (ma > 0.0 || ea > 0.0) {
                    const double f_my = ma + ((cur_owner == 1) ? cur_ships : 0.0);
                    const double f_en = ea + ((cur_owner == -1) ? cur_ships : 0.0);
                    const double f_nu = (cur_owner == 0) ? cur_ships : 0.0;
                    double top_v, sec_v;
                    int32_t top_o;
                    if (f_my >= f_en && f_my >= f_nu) {
                        top_v = f_my; top_o = 1;
                        sec_v = (f_en >= f_nu) ? f_en : f_nu;
                    } else if (f_en >= f_my && f_en >= f_nu) {
                        top_v = f_en; top_o = -1;
                        sec_v = (f_my >= f_nu) ? f_my : f_nu;
                    } else {
                        top_v = f_nu; top_o = 0;
                        sec_v = (f_my >= f_en) ? f_my : f_en;
                    }
                    if (std::fabs(top_v - sec_v) <= TIE_EPS) {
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
        if (cur_owner > 0) {
            fut_my_prod += st->p_prod[i];
            fut_my_ships += cur_ships;
        } else if (cur_owner < 0) {
            fut_en_prod += st->p_prod[i];
            fut_en_ships += cur_ships;
        }
    }

    const double ship_denom = (my_ships + en_ships > 30.0) ? (my_ships + en_ships) : 30.0;
    const double fut_ship_denom = (fut_my_ships + fut_en_ships > 30.0) ? (fut_my_ships + fut_en_ships) : 30.0;
    const double prod_denom = (my_prod + en_prod > 40.0) ? (my_prod + en_prod) : 40.0;
    const double fut_denom = (fut_my_prod + fut_en_prod > 40.0) ? (fut_my_prod + fut_en_prod) : 40.0;
    const double ship_adv = (my_ships - en_ships) / ship_denom;
    const double fut_ship_adv = (fut_my_ships - fut_en_ships) / fut_ship_denom;
    const double prod_adv = (my_prod - en_prod) / prod_denom;
    const double fut_prod_adv = (fut_my_prod - fut_en_prod) / fut_denom;
    const double raw = 0.45 * ship_adv + 0.90 * fut_ship_adv + 0.50 * prod_adv + 1.10 * fut_prod_adv;
    return std::tanh(raw);
}

int32_t sim_update_planets(
    SimState* st,
    int32_t n_planets,
    const int32_t* p_id,
    const int32_t* p_owner,
    const double* p_ships,
    const double* p_x,
    const double* p_y,
    const double* p_prod,
    const double* p_radius,
    double fleet_speed,
    double tick_dt,
    int32_t substeps,
    int32_t clear_fleets
) {
    if (!st || n_planets < 0 || n_planets > SIM_MAX_PLANETS) return -1;
    st->fleet_speed = fleet_speed;
    st->tick_dt = tick_dt;
    st->substeps = substeps < 1 ? 1 : substeps;
    st->n_planets = n_planets;
    for (int32_t i = 0; i < n_planets; ++i) {
        st->p_id[i] = p_id[i];
        st->p_owner[i] = p_owner[i];
        st->p_ships[i] = p_ships[i];
        st->p_x[i] = p_x[i];
        st->p_y[i] = p_y[i];
        st->p_prod[i] = p_prod[i];
        st->p_radius[i] = p_radius[i];
    }
    if (clear_fleets) {
        st->n_fleets = 0;
        st->n_units = 0;
        st->next_uid = 0;
        st->tick = 0;
        st->done = 0;
        st->winner = 0;
        st->single_owner_seconds = 0.0;
    }
    return 0;
}

int32_t sim_spawn_fleet_exact(
    SimState* st,
    int32_t owner,
    int32_t src_idx,
    int32_t dst_idx,
    double ships_to_send,
    int32_t fleet_id,
    double* out_cx,
    double* out_cy,
    double* out_radius,
    int32_t* out_num_units
) {
    if (!st) return -1;
    if (src_idx < 0 || src_idx >= st->n_planets || dst_idx < 0 || dst_idx >= st->n_planets) return -1;

    int32_t parts = 0;
    if (st->use_item_table_cap) {
        double total_planet_ships = 0.0;
        for (int32_t i = 0; i < st->n_planets; ++i) {
            if (st->p_ships[i] > 0.0) {
                total_planet_ships += st->p_ships[i];
            }
        }
        parts = physical_ship_count_cpp(
            ships_to_send, total_planet_ships, st->item_count(), st->items_max, st->items_reserved
        );
    } else {
        parts = physical_ship_count_g3_cpp(ships_to_send);
    }
    if (parts <= 0) return 1;
    if (st->n_fleets >= SIM_MAX_FLEETS || st->n_units + parts > SIM_MAX_UNITS) return -1;

    const double rem = st->p_ships[src_idx] - ships_to_send;
    st->p_ships[src_idx] = rem > 0.0 ? rem : 0.0;

    const int32_t f = st->n_fleets++;
    const int32_t u_start = st->n_units;
    st->fl_id[f] = fleet_id;
    st->fl_owner[f] = owner;
    st->fl_source_id[f] = st->p_id[src_idx];
    st->fl_target_idx[f] = dst_idx;
    st->fl_spu[f] = ships_to_send / (double)parts;
    st->fl_unit_start[f] = u_start;
    st->fl_unit_count[f] = parts;
    st->fl_ships[f] = ships_to_send;
    st->fl_region[f] = st->p_region[src_idx];

    if (st->use_g3_fleet_spawn) {
        spawn_fleet_units_g3_cpp(
            parts, owner, fleet_id, st->p_id[src_idx], st->p_id[dst_idx],
            st->p_x[src_idx], st->p_y[src_idx], st->p_radius[src_idx],
            st->p_x[dst_idx], st->p_y[dst_idx],
            st->ship_radius, st->fleet_speed,
            st->ux + u_start, st->uy + u_start,
            st->uhx + u_start, st->uhy + u_start,
            st->u_px + u_start, st->u_py + u_start,
            st->fl_cx[f], st->fl_cy[f], st->fl_radius[f]
        );
        for (int32_t j = 0; j < parts; ++j) {
            const int32_t ui = u_start + j;
            st->u_age[ui] = 0;
            st->u_uid[ui] = st->next_uid++;
            st->u_turn_rate[ui] = st->turn_rate;
            st->u_turn_clock[ui] = 0.0;
            st->u_slide_planet[ui] = -1;
            st->u_collide_planet[ui] = -1;
        }
    } else {
        const double dx = st->p_x[dst_idx] - st->p_x[src_idx];
        const double dy = st->p_y[dst_idx] - st->p_y[src_idx];
        const double raw_d = dist2d(dx, dy);
        const double hx0 = (raw_d > 1e-6) ? (dx / raw_d) : 1.0;
        const double hy0 = (raw_d > 1e-6) ? (dy / raw_d) : 0.0;
        const double spawn_r = st->p_radius[src_idx] + st->ship_radius;
        const double sx = st->p_x[src_idx] + hx0 * spawn_r;
        const double sy = st->p_y[src_idx] + hy0 * spawn_r;

        if (parts == 1) {
            st->ux[u_start] = sx;
            st->uy[u_start] = sy;
            st->uhx[u_start] = hx0;
            st->uhy[u_start] = hy0;
            st->u_px[u_start] = sx;
            st->u_py[u_start] = sy;
            st->u_age[u_start] = 0;
            st->u_uid[u_start] = st->next_uid++;
            st->u_turn_rate[u_start] = st->turn_rate;
            st->u_turn_clock[u_start] = 0.0;
            st->u_slide_planet[u_start] = -1;
            st->u_collide_planet[u_start] = -1;
            st->fl_cx[f] = sx;
            st->fl_cy[f] = sy;
            st->fl_radius[f] = st->fleet_radius_base;
        } else {
            double* const fux = st->ux + u_start;
            double* const fuy = st->uy + u_start;
            double* const fuhx = st->uhx + u_start;
            double* const fuhy = st->uhy + u_start;
            const double lx = st->p_x[src_idx] + hx0 * st->p_radius[src_idx];
            const double ly = st->p_y[src_idx] + hy0 * st->p_radius[src_idx];
            const double two_pi = 2.0 * PI;
            const uint32_t seed_base = static_cast<uint32_t>(fleet_id) * 1000003u;
            const double base_ang = two_pi * spawn_hash_u01(seed_base);
            const double spawn_disc_r = SPAWN_AREA_RADIUS * std::sqrt(static_cast<double>(parts));
            const double parts_f = static_cast<double>(parts);
            const double tx = st->p_x[dst_idx];
            const double ty = st->p_y[dst_idx];
            double sum_x = 0.0;
            double sum_y = 0.0;
            double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
            for (int32_t j = 0; j < parts; ++j) {
                const double r = spawn_disc_r * std::sqrt((static_cast<double>(j) + 0.5) / parts_f);
                const double ang = base_ang + GOLDEN_ANGLE * static_cast<double>(j);
                const double px = lx + r * std::cos(ang);
                const double py = ly + r * std::sin(ang);
                const double pdx = tx - px;
                const double pdy = ty - py;
                const double pd2 = pdx * pdx + pdy * pdy;
                double chx = hx0;
                double chy = hy0;
                if (pd2 > EPS_DIST2) {
                    const double pd = std::sqrt(pd2);
                    chx = pdx / pd;
                    chy = pdy / pd;
                }
                const double xj = px + chx * st->ship_radius;
                const double yj = py + chy * st->ship_radius;
                fux[j] = xj;
                fuy[j] = yj;
                sum_x += xj;
                sum_y += yj;
                if (xj < min_x) min_x = xj;
                if (xj > max_x) max_x = xj;
                if (yj < min_y) min_y = yj;
                if (yj > max_y) max_y = yj;
                const int32_t ui = u_start + j;
                st->u_px[ui] = xj;
                st->u_py[ui] = yj;
                st->u_age[ui] = 0;
                st->u_uid[ui] = st->next_uid++;
                st->u_turn_rate[ui] = st->turn_rate;
                st->u_turn_clock[ui] = 0.0;
                st->u_slide_planet[ui] = -1;
                st->u_collide_planet[ui] = -1;
                const double hdx = tx - xj;
                const double hdy = ty - yj;
                const double hd2 = hdx * hdx + hdy * hdy;
                if (hd2 > EPS_DIST2) {
                    const double hd = std::sqrt(hd2);
                    fuhx[j] = hdx / hd;
                    fuhy[j] = hdy / hd;
                } else {
                    fuhx[j] = hx0;
                    fuhy[j] = hy0;
                }
            }
            st->fl_cx[f] = sum_x / (double)parts;
            st->fl_cy[f] = sum_y / (double)parts;
            st->fl_radius[f] = st->fleet_radius_base + (((max_x - min_x) + (max_y - min_y)) / 5.0);
        }
    }

    st->n_units += parts;
    if (out_cx) *out_cx = st->fl_cx[f];
    if (out_cy) *out_cy = st->fl_cy[f];
    if (out_radius) *out_radius = st->fl_radius[f];
    if (out_num_units) *out_num_units = parts;
    return 0;
}

int32_t sim_set_fleet_target_by_id(SimState* st, int32_t fleet_id, int32_t dst_idx) {
    if (!st || dst_idx < 0 || dst_idx >= st->n_planets) return 0;
    for (int32_t f = 0; f < st->n_fleets; ++f) {
        if (st->fl_id[f] == fleet_id) {
            st->fl_target_idx[f] = dst_idx;
            return 1;
        }
    }
    return 0;
}

int32_t sim_step_physics_and_read(
    SimState* st,
    int32_t* out_p_owner,
    double* out_p_ships,
    int32_t* out_fl_id,
    int32_t* out_fl_cnt,
    double* out_fl_ships,
    double* out_fl_cx,
    double* out_fl_cy,
    double* out_fl_rad
) {
    if (!st || st->n_planets <= 0) return 0;

    for (int32_t f = 0; f < st->n_fleets; ++f) {
        const int32_t c = st->fl_unit_count[f];
        st->fl_spu[f] = st->fl_ships[f] / (double)(c > 1 ? c : 1);
    }

    PhysicsScratch& s = get_physics_scratch();
    st->n_units = run_physics_substeps_core(
        st->n_planets,
        st->p_owner, st->p_ships, st->p_x, st->p_y, st->p_prod, st->p_radius,
        st->n_fleets,
        st->fl_owner, st->fl_target_idx, st->fl_spu, st->fl_unit_start, st->fl_unit_count,
        st->fl_ships, st->fl_cx, st->fl_cy, st->fl_radius,
        st->n_units, st->ux, st->uy, st->uhx, st->uhy,
        st->u_px, st->u_py, st->u_age, st->u_uid, st->u_turn_rate, st->u_turn_clock,
        st->tick_dt, st->fleet_speed, st->substeps, st->ship_radius,
        st->sep_stiffness, st->max_sep_push, st->sep_mode, st->prod_divisor, st->obstacle_escape_eps,
        st->turn_rate, st->turn_min_speed_factor,
        s.u_alive, s.fl_alive_cnt, s.tmp_x, s.tmp_y,
        s.arr_buckets, s.dirty_planets, s.near_planets,
        s.p_min_r, s.p_min_r2, s.p_land_r, s.p_land_r2_guard, s.p_prod_sub,
        s.tgt_head, s.grp_head, s.grp_tail, s.grp_cnt, s.grp_owner, s.grp_next, s.fl_next, s.grp_uids, s.grp_x, s.grp_y,
        1, nullptr, nullptr,
        st->u_slide_planet, st->u_collide_planet, st->p_flags, st->player_team,
        st->rules_mode, st->use_tangent_slide, st->ship_sep_dist, st->stuck_jitter_seconds,
        st->tick_rate_correction, st->fleet_radius_base
    );

    st->compact_dead_fleets();
    const int32_t wf = st->n_fleets;

    const int32_t np = st->n_planets;
    std::memcpy(out_p_owner, st->p_owner, (size_t)np * sizeof(int32_t));
    std::memcpy(out_p_ships, st->p_ships, (size_t)np * sizeof(double));
    if (wf > 0) {
        std::memcpy(out_fl_id, st->fl_id, (size_t)wf * sizeof(int32_t));
        std::memcpy(out_fl_cnt, st->fl_unit_count, (size_t)wf * sizeof(int32_t));
        std::memcpy(out_fl_ships, st->fl_ships, (size_t)wf * sizeof(double));
        std::memcpy(out_fl_cx, st->fl_cx, (size_t)wf * sizeof(double));
        std::memcpy(out_fl_cy, st->fl_cy, (size_t)wf * sizeof(double));
        std::memcpy(out_fl_rad, st->fl_radius, (size_t)wf * sizeof(double));
    }
    return wf;
}

int32_t sim_read_fleet_units_by_id(
    const SimState* st,
    int32_t fleet_id,
    double* out_ux,
    double* out_uy,
    double* out_uhx,
    double* out_uhy,
    int32_t max_units
) {
    if (!st) return -1;
    for (int32_t f = 0; f < st->n_fleets; ++f) {
        if (st->fl_id[f] == fleet_id) {
            const int32_t cnt = st->fl_unit_count[f];
            if (cnt > max_units) return -1;
            const int32_t start = st->fl_unit_start[f];
            if (cnt > 0) {
                std::memcpy(out_ux, st->ux + start, (size_t)cnt * sizeof(double));
                std::memcpy(out_uy, st->uy + start, (size_t)cnt * sizeof(double));
                std::memcpy(out_uhx, st->uhx + start, (size_t)cnt * sizeof(double));
                std::memcpy(out_uhy, st->uhy + start, (size_t)cnt * sizeof(double));
            }
            return cnt;
        }
    }
    return -1;
}

static inline float clamp01_f32(double v) {
    if (v <= 0.0) return 0.0f;
    if (v >= 1.0) return 1.0f;
    return static_cast<float>(v);
}

int32_t sim_encode_obs_and_mask(
    const SimState* st,
    int32_t cur_player,
    int32_t grid_width,
    int32_t grid_height,
    double grid_max_x,
    double grid_max_y,
    double grid_square_size,
    int32_t fleet_top_k,
    double max_expected_ships,
    double max_expected_production,
    double max_fleet_radius,
    double max_expected_eta,
    double send_ratio,
    double min_send_ships,
    int32_t enable_fleet_redirection,
    int32_t n_buckets,
    const double* bucket_lowers,
    const double* bucket_uppers,
    float* out_obs,
    int8_t* out_mask
) {
    constexpr int32_t MAX_GRID_CELLS = 1024;
    constexpr int32_t MAX_BUCKETS = 16;
    if (!st) return -1;
    const int32_t grid_cells = grid_width * grid_height;
    if (grid_cells <= 0 || grid_cells > MAX_GRID_CELLS) return -1;
    if (n_buckets < 0 || n_buckets > MAX_BUCKETS) return -1;

    const int32_t np = st->n_planets;
    const int32_t nf = st->n_fleets;
    const int32_t pair_action_count = grid_cells * grid_cells;
    const int32_t total_actions = enable_fleet_redirection ? (2 * pair_action_count + 1) : (pair_action_count + 1);

    const int32_t fleet_slot_per_side = fleet_top_k + 1;
    const int32_t fleet_ch_cnt = 2 * fleet_slot_per_side * 5;
    const int32_t total_ch = 8 + fleet_ch_cnt + n_buckets * 4;

    if (out_obs) {
        std::memset(out_obs, 0, static_cast<size_t>(total_ch) * static_cast<size_t>(grid_cells) * sizeof(float));
    }
    if (out_mask) {
        std::memset(out_mask, 0, static_cast<size_t>(total_actions));
        out_mask[0] = 1;
    }

    const int32_t w_m1 = grid_width - 1;
    const int32_t h_m1 = grid_height - 1;
    const double span_x = 2.0 * grid_max_x;
    const double span_y = 2.0 * grid_max_y;
    const double speed = (st->fleet_speed > 1e-6) ? st->fleet_speed : 1e-6;
    const double max_rad = (max_fleet_radius > 1e-6) ? max_fleet_radius : 1e-6;

    // Per-planet grid coords & per-cell target/friendly lookup
    int32_t p_gx[SIM_MAX_PLANETS];
    int32_t p_gy[SIM_MAX_PLANETS];
    int32_t cell_tgt_id[MAX_GRID_CELLS];
    int32_t cell_fr_id[MAX_GRID_CELLS];
    uint8_t cell_can_send[MAX_GRID_CELLS];
    int32_t tgt_cells[SIM_MAX_PLANETS];
    int32_t src_cells[SIM_MAX_PLANETS];
    int32_t n_tgt = 0;
    int32_t n_src = 0;

    if (out_mask) {
        for (int32_t c = 0; c < grid_cells; ++c) {
            cell_tgt_id[c] = -1;
            cell_fr_id[c] = -1;
            cell_can_send[c] = 0;
        }
    }

    for (int32_t i = 0; i < np; ++i) {
        const double px = st->p_x[i];
        const double py = st->p_y[i];
        int32_t gx = static_cast<int32_t>(std::floor((px + grid_max_x) / grid_square_size));
        if (gx < 0) gx = 0;
        else if (gx > w_m1) gx = w_m1;
        int32_t gy = static_cast<int32_t>(std::floor((py + grid_max_y) / grid_square_size));
        if (gy < 0) gy = 0;
        else if (gy > h_m1) gy = h_m1;
        p_gx[i] = gx;
        p_gy[i] = gy;
        const int32_t cell = gy * grid_width + gx;

        if (out_obs) {
            const float lx = clamp01_f32((px - (-grid_max_x + static_cast<double>(gx) * grid_square_size)) / grid_square_size);
            const float ly = clamp01_f32((py - (-grid_max_y + static_cast<double>(gy) * grid_square_size)) / grid_square_size);
            const float sv = clamp01_f32(st->p_ships[i] / max_expected_ships);
            const float pv = clamp01_f32(st->p_prod[i] / max_expected_production);
            out_obs[0 * grid_cells + cell] = lx;
            out_obs[1 * grid_cells + cell] = ly;
            const int32_t own = st->p_owner[i];
            if (own == cur_player) {
                out_obs[2 * grid_cells + cell] = sv;
                out_obs[5 * grid_cells + cell] = pv;
            } else if (own == 0) {
                out_obs[4 * grid_cells + cell] = sv;
                out_obs[7 * grid_cells + cell] = pv;
            } else {
                out_obs[3 * grid_cells + cell] = sv;
                out_obs[6 * grid_cells + cell] = pv;
            }
        }

        if (out_mask) {
            const int32_t pid = st->p_id[i];
            if (cell_tgt_id[cell] < 0) {
                cell_tgt_id[cell] = pid;
                tgt_cells[n_tgt++] = cell;
            }
            if (st->p_owner[i] == cur_player) {
                if (cell_fr_id[cell] < 0) {
                    cell_fr_id[cell] = pid;
                }
                const double ships = st->p_ships[i];
                if (ships > 0.0) {
                    const double scaled = ships * send_ratio;
                    const double to_send = std::floor(ships < scaled ? ships : scaled);
                    if (to_send >= min_send_ships && to_send > 0.0) {
                        if (!cell_can_send[cell]) {
                            cell_can_send[cell] = 1;
                            src_cells[n_src++] = cell;
                        }
                    }
                }
            }
        }
    }

    if (out_mask) {
        for (int32_t si = 0; si < n_src; ++si) {
            const int32_t sc = src_cells[si];
            const int32_t src_id = cell_fr_id[sc];
            const int32_t row_base = sc * grid_cells + 1;
            for (int32_t ti = 0; ti < n_tgt; ++ti) {
                const int32_t tc = tgt_cells[ti];
                if (src_id != cell_tgt_id[tc]) {
                    out_mask[row_base + tc] = 1;
                }
            }
        }
    }

    if (nf <= 0) {
        return 0;
    }

    // Single pass over fleets:
    //  - compute ETA once
    //  - bucket into friendly/enemy per-cell linked lists (preserving insertion order)
    //  - accumulate redirect mask per-cell target status
    //  - accumulate landing schedule per target planet & bucket
    int32_t fr_head[MAX_GRID_CELLS];
    int32_t fr_tail[MAX_GRID_CELLS];
    int32_t en_head[MAX_GRID_CELLS];
    int32_t en_tail[MAX_GRID_CELLS];
    int32_t fr_occ_cells[SIM_MAX_FLEETS];
    int32_t en_occ_cells[SIM_MAX_FLEETS];
    int32_t n_fr_occ = 0;
    int32_t n_en_occ = 0;
    int32_t fl_next[SIM_MAX_FLEETS];
    double fl_eta[SIM_MAX_FLEETS];

    int32_t redir_cell_tgt[MAX_GRID_CELLS];
    int32_t redir_cells[SIM_MAX_FLEETS];
    int32_t n_redir_cells = 0;

    float land_fr[SIM_MAX_PLANETS * MAX_BUCKETS];
    float land_en[SIM_MAX_PLANETS * MAX_BUCKETS];
    uint8_t tgt_has_land[SIM_MAX_PLANETS];

    if (out_obs) {
        for (int32_t c = 0; c < grid_cells; ++c) {
            fr_head[c] = -1;
            en_head[c] = -1;
        }
        std::memset(tgt_has_land, 0, static_cast<size_t>(np));
    }
    if (out_mask && enable_fleet_redirection) {
        for (int32_t c = 0; c < grid_cells; ++c) {
            redir_cell_tgt[c] = -2; // sentinel: no friendly fleet in cell
        }
    }

    const bool default_3_buckets = (
        n_buckets == 3
        && bucket_lowers[0] == 0.0 && bucket_uppers[0] == 1.0
        && bucket_lowers[1] == 1.0 && bucket_uppers[1] == 2.0
        && bucket_lowers[2] == 2.0 && std::isinf(bucket_uppers[2])
    );

    for (int32_t f = 0; f < nf; ++f) {
        int32_t gx = static_cast<int32_t>(std::floor((st->fl_cx[f] + grid_max_x) / grid_square_size));
        if (gx < 0) gx = 0;
        else if (gx > w_m1) gx = w_m1;
        int32_t gy = static_cast<int32_t>(std::floor((st->fl_cy[f] + grid_max_y) / grid_square_size));
        if (gy < 0) gy = 0;
        else if (gy > h_m1) gy = h_m1;
        const int32_t cell = gy * grid_width + gx;
        const int32_t tidx = st->fl_target_idx[f];
        const bool is_fr = (st->fl_owner[f] == cur_player);

        if (out_mask && enable_fleet_redirection && is_fr && tidx >= 0 && tidx < np) {
            const int32_t tid = st->p_id[tidx];
            const int32_t prev = redir_cell_tgt[cell];
            if (prev == -2) {
                redir_cell_tgt[cell] = tid;
                redir_cells[n_redir_cells++] = cell;
            } else if (prev != -1 && prev != tid) {
                redir_cell_tgt[cell] = -1;
            }
        }

        if (out_obs) {
            double eta = 0.0;
            if (tidx >= 0 && tidx < np) {
                const double dist_edge = std::hypot(st->fl_cx[f] - st->p_x[tidx], st->fl_cy[f] - st->p_y[tidx]) - st->p_radius[tidx];
                if (dist_edge > 0.0) {
                    eta = dist_edge / speed;
                }
            }
            fl_eta[f] = eta;
            fl_next[f] = -1;

            if (is_fr) {
                if (fr_head[cell] < 0) {
                    fr_head[cell] = f;
                    fr_tail[cell] = f;
                    fr_occ_cells[n_fr_occ++] = cell;
                } else {
                    fl_next[fr_tail[cell]] = f;
                    fr_tail[cell] = f;
                }
            } else {
                if (en_head[cell] < 0) {
                    en_head[cell] = f;
                    en_tail[cell] = f;
                    en_occ_cells[n_en_occ++] = cell;
                } else {
                    fl_next[en_tail[cell]] = f;
                    en_tail[cell] = f;
                }
            }

            if (tidx >= 0 && tidx < np && n_buckets > 0) {
                if (!tgt_has_land[tidx]) {
                    tgt_has_land[tidx] = 1;
                    const int32_t base = tidx * n_buckets;
                    for (int32_t b = 0; b < n_buckets; ++b) {
                        land_fr[base + b] = 0.0f;
                        land_en[base + b] = 0.0f;
                    }
                }
                int32_t b_idx = n_buckets - 1;
                if (default_3_buckets) {
                    b_idx = (eta < 1.0) ? 0 : ((eta < 2.0) ? 1 : 2);
                } else {
                    for (int32_t b = 0; b < n_buckets; ++b) {
                        if (eta >= bucket_lowers[b] && eta < bucket_uppers[b]) {
                            b_idx = b;
                            break;
                        }
                    }
                }
                const int32_t idx_lb = tidx * n_buckets + b_idx;
                if (is_fr) {
                    land_fr[idx_lb] += static_cast<float>(st->fl_ships[f]);
                } else {
                    land_en[idx_lb] += static_cast<float>(st->fl_ships[f]);
                }
            }
        }
    }

    if (out_mask && enable_fleet_redirection && n_redir_cells > 0) {
        const int32_t redir_offset = pair_action_count + 1;
        for (int32_t ri = 0; ri < n_redir_cells; ++ri) {
            const int32_t sc = redir_cells[ri];
            const int32_t only_tgt = redir_cell_tgt[sc];
            const int32_t row_base = sc * grid_cells + redir_offset;
            if (only_tgt == -1) {
                for (int32_t ti = 0; ti < n_tgt; ++ti) {
                    out_mask[row_base + tgt_cells[ti]] = 1;
                }
            } else {
                for (int32_t ti = 0; ti < n_tgt; ++ti) {
                    const int32_t tc = tgt_cells[ti];
                    if (cell_tgt_id[tc] != only_tgt) {
                        out_mask[row_base + tc] = 1;
                    }
                }
            }
        }
    }

    if (!out_obs) {
        return 0;
    }

    auto encode_side_cells = [&](const int32_t* occ_cells, int32_t n_occ, const int32_t* heads, int32_t base_ch) {
        int32_t tmp_fl[SIM_MAX_FLEETS];
        for (int32_t ci = 0; ci < n_occ; ++ci) {
            const int32_t cell = occ_cells[ci];
            int32_t cnt = 0;
            for (int32_t f = heads[cell]; f >= 0; f = fl_next[f]) {
                tmp_fl[cnt++] = f;
            }
            // Stable descending insertion sort by fl_ships (preserves insertion order on ties)
            for (int32_t a = 1; a < cnt; ++a) {
                const int32_t key_f = tmp_fl[a];
                const double key_s = st->fl_ships[key_f];
                int32_t b = a - 1;
                while (b >= 0 && st->fl_ships[tmp_fl[b]] < key_s) {
                    tmp_fl[b + 1] = tmp_fl[b];
                    --b;
                }
                tmp_fl[b + 1] = key_f;
            }
            const int32_t n_top = (cnt > fleet_top_k) ? fleet_top_k : cnt;
            for (int32_t s = 0; s < n_top; ++s) {
                const int32_t f = tmp_fl[s];
                const int32_t tidx = st->fl_target_idx[f];
                const double tx = (tidx >= 0 && tidx < np) ? st->p_x[tidx] : 0.0;
                const double ty = (tidx >= 0 && tidx < np) ? st->p_y[tidx] : 0.0;
                const int32_t ch = base_ch + s * 5;
                out_obs[(ch + 0) * grid_cells + cell] = clamp01_f32((tx + grid_max_x) / span_x);
                out_obs[(ch + 1) * grid_cells + cell] = clamp01_f32((ty + grid_max_y) / span_y);
                out_obs[(ch + 2) * grid_cells + cell] = clamp01_f32(st->fl_radius[f] / max_rad);
                out_obs[(ch + 3) * grid_cells + cell] = clamp01_f32(st->fl_ships[f] / max_expected_ships);
                out_obs[(ch + 4) * grid_cells + cell] = clamp01_f32(fl_eta[f] / max_expected_eta);
            }
            if (cnt > fleet_top_k) {
                double tot_s = 0.0;
                for (int32_t s = fleet_top_k; s < cnt; ++s) {
                    tot_s += st->fl_ships[tmp_fl[s]];
                }
                if (tot_s > 0.0) {
                    double w_tx = 0.0, w_ty = 0.0, w_rad = 0.0, w_eta = 0.0;
                    for (int32_t s = fleet_top_k; s < cnt; ++s) {
                        const int32_t f = tmp_fl[s];
                        const int32_t tidx = st->fl_target_idx[f];
                        const double tx = (tidx >= 0 && tidx < np) ? st->p_x[tidx] : 0.0;
                        const double ty = (tidx >= 0 && tidx < np) ? st->p_y[tidx] : 0.0;
                        const double w = st->fl_ships[f] / tot_s;
                        w_tx += tx * w;
                        w_ty += ty * w;
                        w_rad += st->fl_radius[f] * w;
                        w_eta += fl_eta[f] * w;
                    }
                    const int32_t ch = base_ch + fleet_top_k * 5;
                    out_obs[(ch + 0) * grid_cells + cell] = clamp01_f32((w_tx + grid_max_x) / span_x);
                    out_obs[(ch + 1) * grid_cells + cell] = clamp01_f32((w_ty + grid_max_y) / span_y);
                    out_obs[(ch + 2) * grid_cells + cell] = clamp01_f32(w_rad / max_rad);
                    out_obs[(ch + 3) * grid_cells + cell] = clamp01_f32(tot_s / max_expected_ships);
                    out_obs[(ch + 4) * grid_cells + cell] = clamp01_f32(w_eta / max_expected_eta);
                }
            }
        }
    };

    encode_side_cells(fr_occ_cells, n_fr_occ, fr_head, 8);
    encode_side_cells(en_occ_cells, n_en_occ, en_head, 8 + fleet_slot_per_side * 5);

    const int32_t land_base_ch = 8 + fleet_ch_cnt;
    for (int32_t i = 0; i < np; ++i) {
        if (!tgt_has_land[i]) continue;
        const int32_t cell = p_gy[i] * grid_width + p_gx[i];
        const int32_t base = i * n_buckets;
        for (int32_t b = 0; b < n_buckets; ++b) {
            const double fr = static_cast<double>(land_fr[base + b]);
            const double en = static_cast<double>(land_en[base + b]);
            if (fr == 0.0 && en == 0.0) continue;
            const int32_t ch = land_base_ch + b * 4;
            if (fr > 0.0) out_obs[(ch + 0) * grid_cells + cell] = clamp01_f32(fr / max_expected_ships);
            if (en > 0.0) out_obs[(ch + 1) * grid_cells + cell] = clamp01_f32(en / max_expected_ships);
            const double diff = fr - en;
            if (diff > 0.0) {
                out_obs[(ch + 2) * grid_cells + cell] = clamp01_f32(diff / max_expected_ships);
            } else if (diff < 0.0) {
                out_obs[(ch + 3) * grid_cells + cell] = clamp01_f32((-diff) / max_expected_ships);
            }
        }
    }

    return 0;
}

// Fast native C++ action picker for GalconFixedPolicyBot (mode=0) and GalconRandomBot (mode=1).
// Returns exact legal action ID (>= 0), or -1 if fallback to Python is needed (e.g. grid > 1024 cells).
int32_t sim_pick_bot_action(
    const SimState* st,
    int32_t current_player,
    int32_t grid_width,
    int32_t grid_height,
    double grid_max_x,
    double grid_max_y,
    double grid_square_size,
    double send_ratio,
    double min_send_ships,
    int32_t enable_fleet_redirection,
    int32_t mode,
    uint64_t rng_val
) {
    if (!st) return -1;
    const int32_t grid_cells = grid_width * grid_height;
    if (grid_cells <= 0 || grid_cells > 1024) return -1;
    const int32_t np = st->n_planets;
    const int32_t nf = st->n_fleets;
    const int32_t w_m1 = grid_width - 1;
    const int32_t h_m1 = grid_height - 1;
    const int32_t pair_action_count = grid_cells * grid_cells;

    int32_t cell_tgt_id[1024];
    int32_t cell_fr_id[1024];
    uint8_t cell_fr_can[1024];
    int32_t tgt_cells[SIM_MAX_PLANETS];
    int32_t src_cells[SIM_MAX_PLANETS];
    int32_t n_tgt = 0;
    int32_t n_src = 0;

    for (int32_t c = 0; c < grid_cells; ++c) {
        cell_tgt_id[c] = -1;
        cell_fr_id[c] = -1;
        cell_fr_can[c] = 0;
    }

    auto world_to_cell = [&](double x, double y) -> int32_t {
        int32_t gx = static_cast<int32_t>(std::floor((x + grid_max_x) / grid_square_size));
        if (gx < 0) gx = 0;
        else if (gx > w_m1) gx = w_m1;
        int32_t gy = static_cast<int32_t>(std::floor((y + grid_max_y) / grid_square_size));
        if (gy < 0) gy = 0;
        else if (gy > h_m1) gy = h_m1;
        return gy * grid_width + gx;
    };

    auto cell_tuple_key = [&](int32_t cell) -> int32_t {
        const int32_t gx = cell % grid_width;
        const int32_t gy = cell / grid_width;
        return (gx << 16) | gy;
    };

    for (int32_t i = 0; i < np; ++i) {
        const int32_t cell = world_to_cell(st->p_x[i], st->p_y[i]);
        const int32_t pid = st->p_id[i];
        if (cell_tgt_id[cell] < 0) {
            cell_tgt_id[cell] = pid;
            tgt_cells[n_tgt++] = cell;
        } else if (pid < cell_tgt_id[cell]) {
            cell_tgt_id[cell] = pid;
        }
        if (st->p_owner[i] == current_player) {
            if (cell_fr_id[cell] < 0 || pid < cell_fr_id[cell]) {
                cell_fr_id[cell] = pid;
            }
            const double ships = st->p_ships[i];
            if (ships > 0.0) {
                const double scaled = ships * send_ratio;
                const double to_send = std::floor(ships < scaled ? ships : scaled);
                if (to_send >= min_send_ships && to_send > 0.0) {
                    if (!cell_fr_can[cell]) {
                        cell_fr_can[cell] = 1;
                        src_cells[n_src++] = cell;
                    }
                }
            }
        }
    }

    if (n_tgt == 0) return 0;

    // Sort helper for (gx, gy) tuple order (only needed for fixed mode)
    auto sort_cells_xy = [&](int32_t* arr, int32_t cnt) {
        for (int32_t a = 1; a < cnt; ++a) {
            const int32_t kc = arr[a];
            const int32_t kk = cell_tuple_key(kc);
            int32_t b = a - 1;
            while (b >= 0 && cell_tuple_key(arr[b]) > kk) {
                arr[b + 1] = arr[b];
                --b;
            }
            arr[b + 1] = kc;
        }
    };

    if (mode == 0) {
        // Fixed policy: exact first non-pass action in sorted (sx, sy), (tx, ty) order (sends before redirects)
        sort_cells_xy(tgt_cells, n_tgt);
        if (n_src > 0) {
            sort_cells_xy(src_cells, n_src);
            for (int32_t si = 0; si < n_src; ++si) {
                const int32_t sc = src_cells[si];
                const int32_t src_id = cell_fr_id[sc];
                for (int32_t ti = 0; ti < n_tgt; ++ti) {
                    const int32_t tc = tgt_cells[ti];
                    if (src_id != cell_tgt_id[tc]) {
                        return sc * grid_cells + tc + 1;
                    }
                }
            }
        }
        if (enable_fleet_redirection && nf > 0) {
            int32_t redir_cell_tgt[1024];
            int32_t redir_cells[SIM_MAX_FLEETS];
            int32_t n_redir = 0;
            for (int32_t c = 0; c < grid_cells; ++c) redir_cell_tgt[c] = -2;
            for (int32_t f = 0; f < nf; ++f) {
                if (st->fl_owner[f] != current_player) continue;
                const int32_t tidx = st->fl_target_idx[f];
                const int32_t ftgt_id = (tidx >= 0 && tidx < np) ? st->p_id[tidx] : -1;
                const int32_t cell = world_to_cell(st->fl_cx[f], st->fl_cy[f]);
                if (redir_cell_tgt[cell] == -2) {
                    redir_cell_tgt[cell] = ftgt_id;
                    redir_cells[n_redir++] = cell;
                } else if (redir_cell_tgt[cell] != -1 && redir_cell_tgt[cell] != ftgt_id) {
                    redir_cell_tgt[cell] = -1;
                }
            }
            if (n_redir > 0) {
                sort_cells_xy(redir_cells, n_redir);
                const int32_t redir_offset = pair_action_count + 1;
                for (int32_t ri = 0; ri < n_redir; ++ri) {
                    const int32_t sc = redir_cells[ri];
                    const int32_t only_tgt = redir_cell_tgt[sc];
                    for (int32_t ti = 0; ti < n_tgt; ++ti) {
                        const int32_t tc = tgt_cells[ti];
                        if (only_tgt == -1 || cell_tgt_id[tc] != only_tgt) {
                            return sc * grid_cells + tc + redir_offset;
                        }
                    }
                }
            }
        }
        return 0;
    }

    // mode == 1: Uniform random legal non-pass action
    int32_t redir_cell_tgt[1024];
    int32_t redir_cells[SIM_MAX_FLEETS];
    int32_t n_redir = 0;
    if (enable_fleet_redirection && nf > 0) {
        for (int32_t c = 0; c < grid_cells; ++c) redir_cell_tgt[c] = -2;
        for (int32_t f = 0; f < nf; ++f) {
            if (st->fl_owner[f] != current_player) continue;
            const int32_t tidx = st->fl_target_idx[f];
            const int32_t ftgt_id = (tidx >= 0 && tidx < np) ? st->p_id[tidx] : -1;
            const int32_t cell = world_to_cell(st->fl_cx[f], st->fl_cy[f]);
            if (redir_cell_tgt[cell] == -2) {
                redir_cell_tgt[cell] = ftgt_id;
                redir_cells[n_redir++] = cell;
            } else if (redir_cell_tgt[cell] != -1 && redir_cell_tgt[cell] != ftgt_id) {
                redir_cell_tgt[cell] = -1;
            }
        }
    }

    int32_t total = 0;
    for (int32_t si = 0; si < n_src; ++si) {
        const int32_t src_id = cell_fr_id[src_cells[si]];
        for (int32_t ti = 0; ti < n_tgt; ++ti) {
            if (src_id != cell_tgt_id[tgt_cells[ti]]) ++total;
        }
    }
    for (int32_t ri = 0; ri < n_redir; ++ri) {
        const int32_t only_tgt = redir_cell_tgt[redir_cells[ri]];
        if (only_tgt == -1) {
            total += n_tgt;
        } else {
            for (int32_t ti = 0; ti < n_tgt; ++ti) {
                if (cell_tgt_id[tgt_cells[ti]] != only_tgt) ++total;
            }
        }
    }

    if (total <= 0) return 0;

    int32_t pick = static_cast<int32_t>(rng_val % static_cast<uint64_t>(total));
    for (int32_t si = 0; si < n_src; ++si) {
        const int32_t sc = src_cells[si];
        const int32_t src_id = cell_fr_id[sc];
        for (int32_t ti = 0; ti < n_tgt; ++ti) {
            const int32_t tc = tgt_cells[ti];
            if (src_id != cell_tgt_id[tc]) {
                if (pick == 0) return sc * grid_cells + tc + 1;
                --pick;
            }
        }
    }
    const int32_t redir_offset = pair_action_count + 1;
    for (int32_t ri = 0; ri < n_redir; ++ri) {
        const int32_t sc = redir_cells[ri];
        const int32_t only_tgt = redir_cell_tgt[sc];
        for (int32_t ti = 0; ti < n_tgt; ++ti) {
            const int32_t tc = tgt_cells[ti];
            if (only_tgt == -1 || cell_tgt_id[tc] != only_tgt) {
                if (pick == 0) return sc * grid_cells + tc + redir_offset;
                --pick;
            }
        }
    }
    return 0;
}

int32_t step_physics_cpp_ex(
    int32_t n_planets,
    int32_t* p_owner,
    double* p_ships,
    const double* p_x,
    const double* p_y,
    const double* p_prod,
    const double* p_radius,
    const int32_t* p_flags,
    const int32_t* player_team,
    int32_t n_fleets,
    const int32_t* fl_owner,
    const int32_t* fl_target_idx,
    const double* fl_spu,
    int32_t* fl_unit_start,
    int32_t* fl_unit_count,
    double* fl_out_ships,
    double* fl_out_cx,
    double* fl_out_cy,
    double* fl_out_radius,
    int32_t total_units,
    double* ux,
    double* uy,
    double* uhx,
    double* uhy,
    double* u_px,
    double* u_py,
    int32_t* u_age,
    int32_t* u_uid,
    double* u_turn_rate,
    double* u_turn_clock,
    int32_t* u_slide_planet,
    int32_t* u_collide_planet,
    double tick_dt,
    double fleet_speed,
    int32_t substeps,
    double ship_radius,
    double sep_stiffness,
    double max_sep_push,
    int32_t sep_mode,
    double prod_divisor,
    double obstacle_escape_eps,
    double turn_rate,
    double turn_min_speed_factor,
    int32_t rules_mode,
    int32_t use_tangent_slide,
    double ship_sep_dist,
    double stuck_jitter_seconds,
    int32_t tick_rate_correction,
    double fleet_radius_base
) {
    if (n_planets <= 0) return 0;

    if (n_planets <= SIM_MAX_PLANETS && n_fleets <= SIM_MAX_FLEETS && total_units <= SIM_MAX_UNITS) {
        PhysicsScratch& s = get_physics_scratch();

        return run_physics_substeps_core(
            n_planets, p_owner, p_ships, p_x, p_y, p_prod, p_radius,
            n_fleets, fl_owner, fl_target_idx, const_cast<double*>(fl_spu), fl_unit_start, fl_unit_count,
            fl_out_ships, fl_out_cx, fl_out_cy, fl_out_radius,
            total_units, ux, uy, uhx, uhy,
            u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
            tick_dt, fleet_speed, substeps, ship_radius,
            sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
            turn_rate, turn_min_speed_factor,
            s.u_alive, s.fl_alive_cnt, s.tmp_x, s.tmp_y,
            s.arr_buckets, s.dirty_planets, s.near_planets,
            s.p_min_r, s.p_min_r2, s.p_land_r, s.p_land_r2_guard, s.p_prod_sub,
            s.tgt_head, s.grp_head, s.grp_tail, s.grp_cnt, s.grp_owner, s.grp_next, s.fl_next, s.grp_uids, s.grp_x, s.grp_y,
            1, nullptr, nullptr,
            u_slide_planet, u_collide_planet, p_flags, player_team,
            rules_mode, use_tangent_slide, ship_sep_dist, stuck_jitter_seconds,
            tick_rate_correction, fleet_radius_base
        );
    }

    const size_t sz_p = (size_t)n_planets;
    const size_t sz_f = (size_t)(n_fleets > 0 ? n_fleets : 0);
    const size_t sz_u = (size_t)(total_units > 0 ? total_units : 0);

    std::vector<uint8_t> u_alive(sz_u);
    std::vector<int32_t> fl_alive_cnt(sz_f);
    std::vector<double> tmp_x(sz_u);
    std::vector<double> tmp_y(sz_u);
    std::vector<ArrivalBucket> arr_buckets(sz_p);
    std::vector<int32_t> dirty_planets(sz_p);
    std::vector<int32_t> near_planets(sz_p);
    std::vector<double> p_min_r(sz_p);
    std::vector<double> p_min_r2(sz_p);
    std::vector<double> p_land_r(sz_p);
    std::vector<double> p_land_r2_guard(sz_p);
    std::vector<double> p_prod_sub(sz_p);
    std::vector<int32_t> tgt_head(sz_p);
    std::vector<int32_t> grp_head(sz_f);
    std::vector<int32_t> grp_tail(sz_f);
    std::vector<int32_t> grp_cnt(sz_f);
    std::vector<int32_t> grp_owner(sz_f);
    std::vector<int32_t> grp_next(sz_f);
    std::vector<int32_t> fl_next(sz_f);
    std::vector<int32_t> grp_uids(sz_u);
    std::vector<double> grp_x(sz_u);
    std::vector<double> grp_y(sz_u);

    return run_physics_substeps_core(
        n_planets, p_owner, p_ships, p_x, p_y, p_prod, p_radius,
        n_fleets, fl_owner, fl_target_idx, const_cast<double*>(fl_spu), fl_unit_start, fl_unit_count,
        fl_out_ships, fl_out_cx, fl_out_cy, fl_out_radius,
        total_units, ux, uy, uhx, uhy,
        u_px, u_py, u_age, u_uid, u_turn_rate, u_turn_clock,
        tick_dt, fleet_speed, substeps, ship_radius,
        sep_stiffness, max_sep_push, sep_mode, prod_divisor, obstacle_escape_eps,
        turn_rate, turn_min_speed_factor,
        u_alive.data(), fl_alive_cnt.data(), tmp_x.data(), tmp_y.data(),
        arr_buckets.data(), dirty_planets.data(), near_planets.data(),
        p_min_r.data(), p_min_r2.data(), p_land_r.data(), p_land_r2_guard.data(), p_prod_sub.data(),
        tgt_head.data(), grp_head.data(), grp_tail.data(), grp_cnt.data(), grp_owner.data(), grp_next.data(), fl_next.data(), grp_uids.data(), grp_x.data(), grp_y.data(),
        1, nullptr, nullptr,
        u_slide_planet, u_collide_planet, p_flags, player_team,
        rules_mode, use_tangent_slide, ship_sep_dist, stuck_jitter_seconds,
        tick_rate_correction, fleet_radius_base
    );
}

void sim_set_rules_mode(SimState* st, int32_t rules_mode) {
    if (!st) return;
    if (rules_mode != 0) {
        st->rules_mode = 1;
        st->use_tangent_slide = 1;
        st->use_g3_fleet_spawn = 1;
        st->exact_float_sends = 1;
        st->use_item_table_cap = 0;
        st->tick_rate_correction = 0;
        st->fleet_radius_base = G3_FLEET_RADIUS_BASE;
        st->stuck_jitter_seconds = G3_STUCK_JITTER_SECONDS;
        st->ship_sep_dist = G3_SHIP_SEP_DIST;
        st->obstacle_escape_eps = 0.0;
    } else {
        st->rules_mode = 0;
        st->use_tangent_slide = 0;
        st->use_g3_fleet_spawn = 0;
        st->exact_float_sends = 0;
        st->use_item_table_cap = 1;
        st->tick_rate_correction = 0;
        st->fleet_radius_base = 0.0;
        st->stuck_jitter_seconds = 1.20;
        st->ship_sep_dist = DEFAULT_SHIP_SEP_DIST;
    }
}

void sim_set_rules_flags(
    SimState* st,
    int32_t rules_mode,
    int32_t use_tangent_slide,
    int32_t use_g3_fleet_spawn,
    int32_t exact_float_sends,
    int32_t use_item_table_cap,
    int32_t tick_rate_correction,
    double fleet_radius_base,
    double stuck_jitter_seconds,
    double ship_sep_dist
) {
    if (!st) return;
    st->rules_mode = rules_mode;
    st->use_tangent_slide = use_tangent_slide;
    st->use_g3_fleet_spawn = use_g3_fleet_spawn;
    st->exact_float_sends = exact_float_sends;
    st->use_item_table_cap = use_item_table_cap;
    st->tick_rate_correction = tick_rate_correction;
    st->fleet_radius_base = fleet_radius_base;
    st->stuck_jitter_seconds = stuck_jitter_seconds;
    st->ship_sep_dist = ship_sep_dist;
}

void sim_set_use_g3_fleet_spawn(SimState* st, int32_t use_g3_fleet_spawn) {
    if (!st) return;
    st->use_g3_fleet_spawn = use_g3_fleet_spawn ? 1 : 0;
}

int32_t sim_get_use_g3_fleet_spawn(const SimState* st) {
    if (!st) return 0;
    return st->use_g3_fleet_spawn;
}

void sim_set_single_owner_end_seconds(SimState* st, double seconds) {
    if (!st) return;
    st->single_owner_end_seconds = (seconds > 0.0) ? seconds : 0.0;
}

double sim_get_single_owner_end_seconds(const SimState* st) {
    if (!st) return SINGLE_OWNER_END_SECONDS;
    return st->single_owner_end_seconds;
}

void sim_set_player_teams(SimState* st, const int32_t* teams, int32_t n) {
    if (!st || !teams) return;
    const int32_t lim = std::min<int32_t>(n, g3_modes::MAX_PLAYERS);
    for (int32_t i = 0; i < lim; ++i) {
        st->player_team[i] = teams[i];
    }
}

void sim_get_player_teams(const SimState* st, int32_t* out_teams, int32_t n) {
    if (!st || !out_teams) return;
    const int32_t lim = std::min<int32_t>(n, g3_modes::MAX_PLAYERS);
    for (int32_t i = 0; i < lim; ++i) {
        out_teams[i] = st->player_team[i];
    }
}

void sim_set_planet_flags(SimState* st, const int32_t* flags, int32_t n) {
    if (!st || !flags) return;
    const int32_t lim = std::min<int32_t>(n, st->n_planets);
    for (int32_t i = 0; i < lim; ++i) {
        st->p_flags[i] = flags[i];
    }
}

void sim_get_planet_flags(const SimState* st, int32_t* out_flags, int32_t n) {
    if (!st || !out_flags) return;
    const int32_t lim = std::min<int32_t>(n, st->n_planets);
    for (int32_t i = 0; i < lim; ++i) {
        out_flags[i] = st->p_flags[i];
    }
}

void sim_set_planet_region(SimState* st, const double* regions, int32_t n) {
    if (!st || !regions) return;
    const int32_t lim = std::min<int32_t>(n, st->n_planets);
    for (int32_t i = 0; i < lim; ++i) {
        st->p_region[i] = regions[i];
    }
}

void sim_get_planet_region(const SimState* st, double* out_regions, int32_t n) {
    if (!st || !out_regions) return;
    const int32_t lim = std::min<int32_t>(n, st->n_planets);
    for (int32_t i = 0; i < lim; ++i) {
        out_regions[i] = st->p_region[i];
    }
}

void sim_set_fleet_regions(SimState* st, const double* regions, int32_t n) {
    if (!st || !regions) return;
    const int32_t lim = std::min<int32_t>(n, st->n_fleets);
    for (int32_t i = 0; i < lim; ++i) {
        st->fl_region[i] = regions[i];
    }
}

void sim_get_fleet_regions(const SimState* st, double* out_regions, int32_t n) {
    if (!st || !out_regions) return;
    const int32_t lim = std::min<int32_t>(n, st->n_fleets);
    for (int32_t i = 0; i < lim; ++i) {
        out_regions[i] = st->fl_region[i];
    }
}

void sim_read_unit_slide_state(const SimState* st, int32_t* out_slide, int32_t* out_collide) {
    if (!st || st->n_units <= 0) return;
    if (out_slide) std::memcpy(out_slide, st->u_slide_planet, (size_t)st->n_units * sizeof(int32_t));
    if (out_collide) std::memcpy(out_collide, st->u_collide_planet, (size_t)st->n_units * sizeof(int32_t));
}

void sim_load_unit_slide_state(SimState* st, const int32_t* slide, const int32_t* collide, int32_t n) {
    if (!st || n <= 0) return;
    const int32_t lim = std::min<int32_t>(n, st->n_units);
    if (slide) std::memcpy(st->u_slide_planet, slide, (size_t)lim * sizeof(int32_t));
    if (collide) std::memcpy(st->u_collide_planet, collide, (size_t)lim * sizeof(int32_t));
}

int32_t sim_can_send(const SimState* st, int32_t pid, int32_t src_id, int32_t dst_id) {
    if (!st || st->done) return 0;
    const int32_t si = st->find_planet_idx(src_id);
    const int32_t di = st->find_planet_idx(dst_id);
    if (!st->can_send_idx(pid, si, di)) return 0;
    if (st->p_ships[si] < 1.0 - TIE_EPS) return 0;
    return 1;
}

int32_t sim_can_redirect(const SimState* st, int32_t pid, int32_t fleet_id, int32_t dst_id) {
    if (!st || st->done || !st->allow_redirect) return 0;
    const int32_t di = st->find_planet_idx(dst_id);
    if (di < 0) return 0;
    for (int32_t f = 0; f < st->n_fleets; ++f) {
        if (st->fl_id[f] == fleet_id) {
            return st->can_redirect_idx(pid, f, di) ? 1 : 0;
        }
    }
    return 0;
}

int32_t sim_send_order_f(SimState* st, int32_t player, int32_t src_id, int32_t dst_id, double percent) {
    if (!st || st->done) return -1;
    return st->apply_send_f(player, src_id, dst_id, percent);
}

int32_t sim_generate_g3_map(
    int32_t mode,
    uint64_t seed,
    int32_t num_players,
    int32_t num_planets,
    int32_t centered,
    const int32_t* player_teams,
    int32_t max_out_planets,
    int32_t* out_id,
    int32_t* out_owner,
    double* out_ships,
    double* out_x,
    double* out_y,
    double* out_prod,
    double* out_radius,
    int32_t* out_flags,
    double* out_region,
    double* out_bounds_xywh,
    int32_t* out_hill_idx,
    int32_t* out_player_teams
) {
    try {
        auto gmap = g3_modes::generate_g3_mode_map(
            mode, seed, num_players, num_planets, centered != 0, player_teams
        );
        const int32_t np = static_cast<int32_t>(gmap.planets.size());
        if (np > max_out_planets) return -2;
        for (int32_t i = 0; i < np; ++i) {
            const auto& pl = gmap.planets[i];
            if (out_id) out_id[i] = pl.id;
            if (out_owner) out_owner[i] = pl.owner;
            if (out_ships) out_ships[i] = pl.ships;
            if (out_x) out_x[i] = pl.x;
            if (out_y) out_y[i] = pl.y;
            if (out_prod) out_prod[i] = pl.production;
            if (out_radius) out_radius[i] = pl.radius;
            if (out_flags) out_flags[i] = gmap.flags[i];
            if (out_region) out_region[i] = gmap.regions[i];
        }
        if (out_bounds_xywh) {
            out_bounds_xywh[0] = gmap.bounds.x;
            out_bounds_xywh[1] = gmap.bounds.y;
            out_bounds_xywh[2] = gmap.bounds.w;
            out_bounds_xywh[3] = gmap.bounds.h;
        }
        if (out_hill_idx) *out_hill_idx = gmap.hill_idx;
        if (out_player_teams) {
            for (int32_t i = 0; i < g3_modes::MAX_PLAYERS; ++i) {
                out_player_teams[i] = (i < static_cast<int32_t>(gmap.player_teams.size())) ? gmap.player_teams[i] : i;
            }
        }
        return np;
    } catch (...) {
        return -1;
    }
}

void sim_set_game_mode(
    SimState* st,
    int32_t mode,
    double mode_clock,
    double mode_timer,
    uint64_t rng_seed,
    const int32_t* player_teams,
    int32_t num_players
) {
    if (!st) return;
    if (player_teams && num_players > 0) {
        const int32_t lim = std::min<int32_t>(num_players, g3_modes::MAX_PLAYERS - 1);
        for (int32_t i = 0; i < lim; ++i) {
            st->player_team[i + 1] = player_teams[i];
        }
    }
    st->mode_state.init(
        mode, mode_timer, mode_clock, rng_seed, -1,
        st->n_planets, st->p_owner, st->p_ships, st->p_x, st->p_y,
        st->p_prod, st->p_radius, st->p_flags, st->player_team,
        st->n_fleets, st->fl_ships
    );
}

void sim_get_mode_view(const SimState* st, g3_modes::ModeView* out) {
    if (!st || !out) return;
    st->mode_state.fill_view(out);
}

} // extern "C"
