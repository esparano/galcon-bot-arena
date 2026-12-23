#pragma once

// Exact C++17 port of Phil Hassey's official Galcon 3 (G3) map generation stack:
//   - Go math/rand/v2 PCG-DXSM PRNG (NewPCG(seed, seed ^ 0x9e3779b97f4a7c15))
//   - galcon.CalculateBounds, ProductionToRadius, Settle
//   - gen/philgen3.vex (asymmetric, symmetric, fair_asymmetric)
//   - gen/saand.vex (SAANDBUFF V17.3 "Wild Core Matrix", thread-safe SaandRotation)
//   - gen/classic.vex (classicMap, perimeter/team-side homes)
//   - modes/delaunay*.vex + empiresTriangleArea (Bowyer-Watson + boundary pruning)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace g3_mapgen {

constexpr double TAU = 6.283185307179586;
constexpr double PI = 3.14159265358979323846;

// Go math.Round semantics (half away from zero), identical to std::round.
inline double go_round(double x) {
    return std::round(x);
}

// ---------------------------------------------------------------------------
// Exact Go math/rand/v2 PCG-DXSM PRNG
// ---------------------------------------------------------------------------
class PCG {
public:
    uint64_t hi = 0;
    uint64_t lo = 0;

    PCG() = default;
    explicit PCG(uint64_t seed)
        : hi(seed), lo(seed ^ 0x9e3779b97f4a7c15ULL) {}
    PCG(uint64_t seed1, uint64_t seed2)
        : hi(seed1), lo(seed2) {}

    void seed(uint64_t seed1, uint64_t seed2) {
        hi = seed1;
        lo = seed2;
    }

    static inline void mul64(uint64_t a, uint64_t b, uint64_t& out_hi, uint64_t& out_lo) {
#if defined(__SIZEOF_INT128__)
        unsigned __int128 prod = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
        out_hi = static_cast<uint64_t>(prod >> 64);
        out_lo = static_cast<uint64_t>(prod);
#else
        uint64_t a_lo = a & 0xFFFFFFFFULL;
        uint64_t a_hi = a >> 32;
        uint64_t b_lo = b & 0xFFFFFFFFULL;
        uint64_t b_hi = b >> 32;

        uint64_t p00 = a_lo * b_lo;
        uint64_t p01 = a_lo * b_hi;
        uint64_t p10 = a_hi * b_lo;
        uint64_t p11 = a_hi * b_hi;

        uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        out_lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
        out_hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
    }

    static inline uint64_t add64(uint64_t a, uint64_t b, uint64_t carry_in, uint64_t& carry_out) {
        uint64_t sum = a + b;
        uint64_t c1 = (sum < a) ? 1ULL : 0ULL;
        uint64_t sum2 = sum + carry_in;
        uint64_t c2 = (sum2 < sum) ? 1ULL : 0ULL;
        carry_out = c1 + c2;
        return sum2;
    }

    inline std::pair<uint64_t, uint64_t> next() {
        constexpr uint64_t mul_hi = 2549297995355413924ULL;
        constexpr uint64_t mul_lo = 4865540595714422341ULL;
        constexpr uint64_t inc_hi = 6364136223846793005ULL;
        constexpr uint64_t inc_lo = 1442695040888963407ULL;

        uint64_t prod_hi = 0, prod_lo = 0;
        mul64(lo, mul_lo, prod_hi, prod_lo);
        prod_hi += hi * mul_lo + lo * mul_hi;

        uint64_t c = 0;
        uint64_t new_lo = add64(prod_lo, inc_lo, 0ULL, c);
        uint64_t c_unused = 0;
        uint64_t new_hi = add64(prod_hi, inc_hi, c, c_unused);

        lo = new_lo;
        hi = new_hi;
        return {hi, lo};
    }

    inline uint64_t uint64() {
        auto [h, l] = next();
        constexpr uint64_t cheap_mul = 0xda942042e4dd58b5ULL;
        h ^= h >> 32;
        h *= cheap_mul;
        h ^= h >> 48;
        h *= (l | 1ULL);
        return h;
    }

    // Matches Go math/rand/v2 (*Rand).Float64: float64(r.Uint64()<<11>>11) / (1 << 53)
    inline double float64() {
        constexpr uint64_t mask53 = (1ULL << 53) - 1ULL;
        return static_cast<double>(uint64() & mask53) / static_cast<double>(1ULL << 53);
    }

    // Matches Go math/rand/v2 (*Rand).uint64n (Lemire fast range)
    inline uint64_t uint64n(uint64_t n) {
        if (n == 0) {
            throw std::invalid_argument("uint64n: n must be > 0");
        }
        uint64_t h = 0, l = 0;
        mul64(uint64(), n, h, l);
        if (l < n) {
            uint64_t thresh = (0ULL - n) % n;
            while (l < thresh) {
                mul64(uint64(), n, h, l);
            }
        }
        return h;
    }

    inline int intn(int n) {
        if (n <= 0) {
            throw std::invalid_argument("intn: n must be > 0");
        }
        return static_cast<int>(uint64n(static_cast<uint64_t>(n)));
    }

    template <typename Container>
    inline void shuffle(Container& arr) {
        const int n = static_cast<int>(arr.size());
        for (int i = n - 1; i > 0; --i) {
            const int j = intn(i + 1);
            std::swap(arr[i], arr[j]);
        }
    }
};

// ---------------------------------------------------------------------------
// Core Geometry & Galcon Primitives
// ---------------------------------------------------------------------------
struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(Vec2 a, double s) { return {a.x * s, a.y * s}; }
inline Vec2 operator/(Vec2 a, double s) { return {a.x / s, a.y / s}; }
inline double vec_dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline double vec_length(Vec2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }
inline double vec_distance(Vec2 a, Vec2 b) { return vec_length(a - b); }

inline double clamp_val(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

struct Bounds {
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
};

struct PlanetSpec {
    int id = 0;
    double x = 0.0;
    double y = 0.0;
    double production = 0.0;
    double ships = 0.0;
    int owner = 0;  // 0 = neutral, 1..K = players (or caller-assigned IDs)
    double radius = 0.0;
    int team = 0;
};

struct PlayerSpec {
    int id = 1;
    int team = 1;
};

enum class MapStyle : int {
    Asymmetric = 0,
    Symmetric = 1,
    FairAsymmetric = 2,
    Classic = 3,
    Saand = 4,
};

struct PresetConfig {
    int players = 2;
    int teams = 0;
    int planets = 0;  // 0 = use category default
    int homes = 1;
    double home_production = 100.0;
    double home_ships = 100.0;
    double neutral_max_ships = 0.0;  // 0 = use category default
    std::string philgen_category;
    std::string mode = "elim";
    MapStyle map_style = MapStyle::Asymmetric;
    bool skip_settle = false;
    bool perimeter_homes = true;
    bool corner_homes = true;
    bool team_side_homes = false;
    double margin_radius_factor = 0.5;
    bool centered = true;
};

inline double g3_production_to_radius(double prod) {
    constexpr double least_prod = 15.0;
    constexpr double r_least = 10.0;
    constexpr double r_full = 25.0;
    static const double exp_r = std::log(r_least / r_full) / std::log(least_prod / 100.0);
    return r_full * std::pow(std::max(least_prod, prod) / 100.0, exp_r);
}

inline Bounds g3_calculate_bounds(int total_planets, bool centered = true) {
    constexpr double base_height = 320.0;
    constexpr double base_aspect = 16.0 / 9.0;
    constexpr double base_width = base_height * base_aspect;
    constexpr double base_planets = 23.0;
    const double scale = std::sqrt(static_cast<double>(total_planets) / base_planets);
    const double width = base_width * scale;
    const double height = base_height * scale;
    if (centered) {
        return {-width / 2.0, -height / 2.0, width, height};
    }
    return {0.0, 0.0, width, height};
}

inline double g3_hill_radius() {
    return 12.0 + (200.0 - 15.0) * (24.0 - 12.0) / 85.0;
}

inline int g3_preset_home_count(const PresetConfig& preset) {
    return std::max(preset.homes, 1);
}

inline std::string g3_derived_category(const PresetConfig& preset) {
    if (preset.mode == "zap" || preset.mode == "king") {
        return "zap";
    }
    if (preset.mode == "teams" || preset.teams > 0) {
        return "teams";
    }
    if (preset.mode == "elim" || preset.players <= 2) {
        return "elim";
    }
    if (preset.mode == "classic") {
        return "ffa";
    }
    return "";
}

inline std::string g3_category(const PresetConfig& preset) {
    if (!preset.philgen_category.empty()) {
        return preset.philgen_category;
    }
    return g3_derived_category(preset);
}

inline double g3_default_neutral_max_ships(const PresetConfig& preset) {
    const std::string cat = g3_category(preset);
    if (cat == "elim") return 35.0;
    if (cat == "ffa") return 50.0;
    if (cat == "zap") return 50.0;
    if (cat == "teams") return 35.0;
    if (cat == "empires") return 25.0;
    if (cat == "vacuum") return 35.0;
    return 50.0;
}

inline int g3_default_planets(const PresetConfig& preset) {
    const std::string cat = g3_category(preset);
    if (cat == "elim") return 24;
    if (cat == "ffa") return 35;
    if (cat == "zap") return 35;
    if (cat == "teams") return 24;
    if (cat == "empires") return 24;
    if (cat == "vacuum") return 24;
    return 24;
}

inline PresetConfig g3_preset(const std::string& name, int players = -1) {
    PresetConfig p;
    if (name == "ffa") {
        p.players = 4; p.teams = 0; p.planets = 0; p.homes = 1;
        p.mode = "classic"; p.philgen_category = "ffa";
        p.map_style = MapStyle::Asymmetric;
        p.perimeter_homes = true; p.corner_homes = true;
    } else if (name == "zap") {
        p.players = 4; p.teams = 0; p.planets = 0; p.homes = 1;
        p.mode = "zap"; p.philgen_category = "zap";
        p.map_style = MapStyle::Asymmetric;
        p.perimeter_homes = true; p.corner_homes = true;
    } else if (name == "king") {
        p.players = 4; p.teams = 0; p.planets = 0; p.homes = 1;
        p.mode = "king"; p.philgen_category = "zap";
        p.map_style = MapStyle::Asymmetric;
        p.perimeter_homes = true; p.corner_homes = true;
    } else if (name == "teams") {
        p.players = 4; p.teams = 2; p.planets = 0; p.homes = 1;
        p.mode = "teams"; p.philgen_category = "teams";
        p.map_style = MapStyle::FairAsymmetric;
        p.perimeter_homes = true; p.corner_homes = true; p.team_side_homes = true;
    } else if (name == "empires") {
        p.players = 4; p.teams = 2; p.planets = 0; p.homes = 1;
        p.mode = "empires"; p.philgen_category = "empires";
        p.map_style = MapStyle::Symmetric;
        p.perimeter_homes = true; p.corner_homes = true; p.team_side_homes = true;
    } else if (name == "elim") {
        p.players = 2; p.teams = 0; p.planets = 0; p.homes = 1;
        p.mode = "elim"; p.philgen_category = "elim";
        p.map_style = MapStyle::Saand;
        p.perimeter_homes = true; p.corner_homes = true;
    } else if (name == "divide") {
        p.players = 2; p.teams = 0; p.planets = 0; p.homes = 1;
        p.mode = "elim"; p.philgen_category = "vacuum";
        p.map_style = MapStyle::Symmetric;
        p.perimeter_homes = true; p.corner_homes = true;
    } else {
        throw std::invalid_argument("Unknown preset: " + name);
    }
    if (players > 0) {
        p.players = players;
    }
    return p;
}

// ---------------------------------------------------------------------------
// galcon.Settle exact port
// ---------------------------------------------------------------------------
inline void g3_settle(std::vector<PlanetSpec>& planets, const Bounds& bounds, PCG& rng) {
    const double gc_pad = 8.0 + std::sqrt(0.5);

    struct SettleItem {
        int index = -1;  // -1 for corner blockers
        double x = 0.0;
        double y = 0.0;
        double radius = 0.0;
        double weight = 0.0;
        double dx = 0.0;
        double dy = 0.0;
    };

    std::vector<SettleItem> res;
    res.reserve(4 + planets.size());
    for (int i = 0; i < 4; ++i) {
        SettleItem corner;
        corner.index = -1;
        corner.radius = 72.0;
        corner.weight = 1000.0 * 1000.0 * 1000.0;
        res.push_back(corner);
    }

    for (int i = 0; i < static_cast<int>(planets.size()); ++i) {
        PlanetSpec& o = planets[i];
        SettleItem item;
        item.index = i;
        item.x = o.x;
        item.y = o.y;
        item.radius = o.radius + gc_pad;
        item.weight = o.radius * o.radius;
        res.push_back(item);
        o.production = go_round(o.production);
        o.ships = go_round(o.ships);
    }

    const double x1 = bounds.x;
    const double y1 = bounds.y;
    const double x2 = bounds.x + bounds.w;
    const double y2 = bounds.y + bounds.h;
    const int n_res = static_cast<int>(res.size());

    for (int round_i = 0; round_i < 16; ++round_i) {
        for (int j = 0; j < n_res; ++j) {
            res[j].x = std::max(x1 + res[j].radius, res[j].x);
            res[j].x = std::min(x2 - res[j].radius, res[j].x);
            res[j].y = std::max(y1 + res[j].radius, res[j].y);
            res[j].y = std::min(y2 - res[j].radius, res[j].y);
            res[j].dx = 0.0;
            res[j].dy = 0.0;
        }
        res[0].x = x1; res[0].y = y1;
        res[1].x = x2; res[1].y = y1;
        res[2].x = x1; res[2].y = y2;
        res[3].x = x2; res[3].y = y2;

        for (int j = 0; j < n_res; ++j) {
            const SettleItem& a = res[j];
            for (int k = j + 1; k < n_res; ++k) {
                const SettleItem& b = res[k];
                double dx = b.x - a.x;
                double dy = b.y - a.y;
                const double r = a.radius + b.radius;
                const double rr = r * r;
                const double dd = dx * dx + dy * dy;
                if (dd <= rr) {
                    double d = std::sqrt(dd);
                    if (d < 0.001) {
                        d = 1.0;
                        dx = 2.0 * rng.float64() - 1.0;
                        dy = 2.0 * rng.float64() - 1.0;
                    }
                    const double wa = a.weight;
                    const double wb = b.weight;
                    const double w = wa + wb;
                    const double mx = (a.x * wa + b.x * wb) / w;
                    const double my = (a.y * wa + b.y * wb) / w;
                    res[j].dx += (mx - (r * wb * dx) / (d * w)) - a.x;
                    res[j].dy += (my - (r * wb * dy) / (d * w)) - a.y;
                    res[k].dx += (mx + (r * wa * dx) / (d * w)) - b.x;
                    res[k].dy += (my + (r * wa * dy) / (d * w)) - b.y;
                }
            }
        }

        for (int j = 0; j < n_res; ++j) {
            res[j].x = go_round(res[j].x + res[j].dx);
            res[j].y = go_round(res[j].y + res[j].dy);
            res[j].radius = go_round(res[j].radius);
        }
    }

    for (const SettleItem& e : res) {
        if (e.index < 0) continue;
        planets[e.index].x = e.x;
        planets[e.index].y = e.y;
    }
}

// ---------------------------------------------------------------------------
// Shared Generator Helpers (gen/classic.vex)
// ---------------------------------------------------------------------------
namespace detail {

struct GeneratorHome {
    int player_idx = 0;
    Vec2 position;
};

inline PlanetSpec make_neutral(double x, double y, double production, double ships) {
    PlanetSpec p;
    p.x = x;
    p.y = y;
    p.owner = 0;
    p.production = production;
    p.ships = ships;
    p.radius = g3_production_to_radius(production);
    return p;
}

inline PlanetSpec make_home_planet(const GeneratorHome& home, const PresetConfig& preset,
                                   const std::vector<PlayerSpec>& players) {
    const PlayerSpec& pl = players[home.player_idx];
    PlanetSpec p;
    p.x = home.position.x;
    p.y = home.position.y;
    p.owner = pl.id;
    p.team = pl.team;
    p.production = preset.home_production;
    p.ships = preset.home_ships;
    p.radius = g3_production_to_radius(preset.home_production);
    return p;
}

inline std::vector<GeneratorHome> generator_team_side_homes(
    double width, double height, const std::vector<PlayerSpec>& players,
    int home_count, double radius_scale, PCG& rng) {
    std::unordered_map<int, std::vector<int>> team_players;
    std::vector<int> teams;
    for (int i = 0; i < static_cast<int>(players.size()); ++i) {
        int t = players[i].team;
        if (team_players.find(t) == team_players.end()) {
            teams.push_back(t);
        }
        team_players[t].push_back(i);
    }
    if (teams.size() != 2) {
        throw std::invalid_argument("team-side generators require exactly two teams");
    }
    std::sort(teams.begin(), teams.end());
    if (rng.float64() < 0.5) {
        std::swap(teams[0], teams[1]);
    }
    std::vector<GeneratorHome> homes;
    for (int side_i = 0; side_i < 2; ++side_i) {
        std::vector<int> group = team_players[teams[side_i]];
        if (group.size() > 1) {
            rng.shuffle(group);
        }
        const int glen = static_cast<int>(group.size());
        for (int group_i = 0; group_i < glen; ++group_i) {
            double base_y = 0.0;
            if (glen > 1) {
                base_y = (-0.3 + 0.6 * static_cast<double>(group_i) / static_cast<double>(glen - 1)) * height;
            }
            for (int home = 0; home < home_count; ++home) {
                double x = (side_i == 1 ? 1.0 : -1.0) * (width / 2.0) * radius_scale;
                double y = base_y + (static_cast<double>(home) - static_cast<double>(home_count - 1) / 2.0) * height * 0.08;
                homes.push_back({group[group_i], {x, y}});
            }
        }
    }
    return homes;
}

inline std::vector<GeneratorHome> generator_perimeter_homes(
    double width, double height, const PresetConfig& preset,
    const std::vector<PlayerSpec>& players, double start_angle, double radius_scale, PCG& rng) {
    const int home_count = g3_preset_home_count(preset);
    const int n_players = static_cast<int>(players.size());
    if (home_count == 0 || n_players == 0) {
        return {};
    }
    if (preset.team_side_homes) {
        return generator_team_side_homes(width, height, players, home_count, radius_scale, rng);
    }
    std::vector<int> order(n_players);
    for (int i = 0; i < n_players; ++i) order[i] = i;
    if (n_players > 1) {
        rng.shuffle(order);
    }
    std::vector<GeneratorHome> homes;
    for (int pos_i = 0; pos_i < n_players; ++pos_i) {
        const int player_i = order[pos_i];
        for (int home = 0; home < home_count; ++home) {
            double angle = start_angle + static_cast<double>(pos_i) * TAU / static_cast<double>(n_players);
            if (home_count > 1) {
                double step = std::min(TAU / static_cast<double>(n_players) / static_cast<double>(home_count + 1), TAU / 24.0);
                angle += (static_cast<double>(home) - static_cast<double>(home_count - 1) / 2.0) * step;
            }
            double x = std::cos(angle) * width / 2.0 * radius_scale;
            double y = std::sin(angle) * height / 2.0 * radius_scale;
            if (std::abs(x) < 0.0001) x = 0.0;
            if (std::abs(y) < 0.0001) y = 0.0;
            homes.push_back({player_i, {x, y}});
        }
    }
    return homes;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Classic Generator (gen/classic.vex)
// ---------------------------------------------------------------------------
inline std::vector<PlanetSpec> g3_classic_map(
    double width, double height, int total_planets, const PresetConfig& preset,
    const std::vector<PlayerSpec>& players, PCG& rng) {
    const double start_angle = rng.float64() * TAU;
    auto homes = detail::generator_perimeter_homes(width, height, preset, players, start_angle, 1.0, rng);
    const int neutral_count = total_planets - static_cast<int>(homes.size());
    if (neutral_count < 0) {
        throw std::invalid_argument("classic maps require enough slots for every home");
    }
    const double max_ships = preset.neutral_max_ships > 0.0 ? preset.neutral_max_ships : g3_default_neutral_max_ships(preset);
    std::vector<PlanetSpec> out;
    out.reserve(total_planets);
    for (int i = 0; i < neutral_count; ++i) {
        double prod = std::floor(15.0 + rng.float64() * 86.0);
        double ships = std::floor(rng.float64() * (max_ships + 1.0));
        double x = -width / 2.0 + rng.float64() * width;
        double y = -height / 2.0 + rng.float64() * height;
        out.push_back(detail::make_neutral(x, y, prod, ships));
    }
    for (const auto& home : homes) {
        out.push_back(detail::make_home_planet(home, preset, players));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Philgen3 Generator (gen/philgen3.vex)
// ---------------------------------------------------------------------------
namespace detail {

constexpr double PHILGEN3_MIN_PROD = 20.0;
constexpr double PHILGEN3_MAX_PROD = 90.0;
constexpr double PHILGEN3_MIN_SHIPS = 0.0;
constexpr double PHILGEN3_SHIP_PROD_FACTOR = 0.15;
constexpr int PHILGEN3_FAIR_CANDIDATE_COUNT = 64;
constexpr double PHILGEN3_PROD_RATE = 0.02;
constexpr double PHILGEN3_FLEET_SPEED = 40.0;
constexpr double PHILGEN3_HOME_TARGET_SCALE = 8.0;

struct Philgen3Grid {
    double width = 0.0;
    double height = 0.0;
    int rows = 0;
    int columns = 0;
    double margin_radius_factor = 0.5;
    double min_production = PHILGEN3_MIN_PROD;
    double max_production = PHILGEN3_MAX_PROD;
    double min_ships = PHILGEN3_MIN_SHIPS;
    double max_ships = 50.0;
    double ship_production_factor = PHILGEN3_SHIP_PROD_FACTOR;

    static std::pair<int, int> grid_size(double w, double h, double planets, bool symmetric) {
        if (w <= 0.0 || h <= 0.0 || planets <= 0.0) {
            return {0, 0};
        }
        const int target = static_cast<int>(std::ceil(planets));
        int r = std::max(1, static_cast<int>(go_round(std::sqrt(static_cast<double>(target) * h / w))));
        if (symmetric && (target % 2 != 0) && (r % 2 == 0)) {
            r++;
        }
        int c = std::max(1, static_cast<int>(std::ceil(static_cast<double>(target) / static_cast<double>(r))));
        if (symmetric && (target % 2 == 0) && (c % 2 != 0)) {
            c++;
        } else if (symmetric && (target % 2 != 0) && (c % 2 == 0)) {
            c++;
        }
        return {c, r};
    }

    static Philgen3Grid create(double w, double h, int planets, bool symmetric,
                               double margin_factor, double neutral_max_ships) {
        Philgen3Grid g;
        g.width = w;
        g.height = h;
        g.margin_radius_factor = margin_factor;
        g.max_ships = neutral_max_ships;
        auto [c, r] = grid_size(w, h, static_cast<double>(planets), symmetric);
        g.columns = c;
        g.rows = r;
        return g;
    }

    std::pair<double, double> stats(double prod_n, double ships_n) const {
        prod_n = clamp_val(prod_n, 0.0, 1.0);
        ships_n = clamp_val(ships_n, 0.0, 1.0);
        double prod = prod_n * (max_production - min_production) + min_production;
        double ships_factor = ship_production_factor * prod_n + (1.0 - ship_production_factor) * ships_n;
        double ships = min_ships + (max_ships - min_ships) * ships_factor;
        return {prod, ships};
    }

    PlanetSpec neutral(double x, double y, PCG& rng) const {
        double pn = rng.float64();
        double sn = rng.float64();
        auto [prod, ships] = stats(pn, sn);
        return make_neutral(x, y, prod, ships);
    }

    PlanetSpec place(PlanetSpec planet, int row, int col, PCG& rng) const {
        const double cw = width / static_cast<double>(columns);
        const double ch = height / static_cast<double>(rows);
        const double margin = planet.radius * margin_radius_factor;
        const double inset_x = std::min(margin, cw / 2.0);
        const double inset_y = std::min(margin, ch / 2.0);
        const double left = -width / 2.0 + static_cast<double>(col) * cw;
        const double top = -height / 2.0 + static_cast<double>(row) * ch;
        planet.x = left + inset_x + rng.float64() * (cw - 2.0 * inset_x);
        planet.y = top + inset_y + rng.float64() * (ch - 2.0 * inset_y);
        return planet;
    }
};

inline PlanetSpec philgen3_mirror(PlanetSpec p) {
    p.x = -p.x;
    p.y = -p.y;
    return p;
}

inline std::vector<PlanetSpec> philgen3_raw_planets(const Philgen3Grid& gen, int total_planets, bool symmetric, PCG& rng) {
    std::vector<PlanetSpec> planets;
    planets.reserve(total_planets);
    if (!symmetric) {
        const int skip = std::min(gen.columns * gen.rows - total_planets, gen.columns);
        const int skip_start = (gen.columns - skip) / 2;
        const int last_row = gen.rows - 1;
        for (int row = 0; row < gen.rows && static_cast<int>(planets.size()) < total_planets; ++row) {
            for (int col = 0; col < gen.columns && static_cast<int>(planets.size()) < total_planets; ++col) {
                if (row == last_row && col >= skip_start && col < skip_start + skip) {
                    continue;
                }
                PlanetSpec n = gen.neutral(0.0, 0.0, rng);
                planets.push_back(gen.place(n, row, col, rng));
            }
        }
    } else {
        int pair_target = total_planets;
        if (total_planets % 2 != 0) {
            if (gen.columns % 2 == 0 || gen.rows % 2 == 0) {
                throw std::runtime_error("odd symmetric philgen3 maps require an odd-by-odd grid");
            }
            pair_target--;
        }
        const int gen_cols = gen.columns / 2;
        for (int row = 0; row < gen.rows && static_cast<int>(planets.size()) < pair_target; ++row) {
            for (int col = 0; col < gen_cols && static_cast<int>(planets.size()) < pair_target; ++col) {
                PlanetSpec n = gen.neutral(0.0, 0.0, rng);
                PlanetSpec p = gen.place(n, row, col, rng);
                planets.push_back(p);
                planets.push_back(philgen3_mirror(p));
            }
        }
        if (gen.columns % 2 != 0) {
            const int center_col = gen.columns / 2;
            for (int row = 0; row < gen.rows / 2 && static_cast<int>(planets.size()) < pair_target; ++row) {
                PlanetSpec n = gen.neutral(0.0, 0.0, rng);
                PlanetSpec p = gen.place(n, row, center_col, rng);
                planets.push_back(p);
                planets.push_back(philgen3_mirror(p));
            }
        }
        if (static_cast<int>(planets.size()) < total_planets) {
            planets.push_back(gen.neutral(0.0, 0.0, rng));
        }
    }
    return planets;
}

inline std::unordered_map<int, int> philgen3_nearest_home_slots(
    const std::vector<PlanetSpec>& planets,
    const std::vector<int>& target_players,
    const std::vector<Vec2>& target_positions) {
    std::unordered_map<int, int> home_slots;
    std::unordered_set<int> used_slots;
    for (size_t i = 0; i < target_positions.size(); ++i) {
        const Vec2& target = target_positions[i];
        int best_slot = -1;
        double best_dist = 0.0;
        for (int slot_n = 0; slot_n < static_cast<int>(planets.size()); ++slot_n) {
            if (used_slots.count(slot_n)) continue;
            const double dx = planets[slot_n].x - target.x;
            const double dy = planets[slot_n].y - target.y;
            const double d = dx * dx + dy * dy;
            if (best_slot < 0 || d < best_dist) {
                best_slot = slot_n;
                best_dist = d;
            }
        }
        if (best_slot < 0) {
            throw std::runtime_error("perimeter home selection requires an unused grid planet");
        }
        used_slots.insert(best_slot);
        home_slots[best_slot] = target_players[i];
    }
    return home_slots;
}

inline std::vector<PlanetSpec> philgen3_assign_homes(
    const std::vector<PlanetSpec>& planets,
    const std::unordered_map<int, int>& home_slots,
    const PresetConfig& preset,
    const std::vector<PlayerSpec>& players) {
    std::vector<PlanetSpec> out;
    out.reserve(planets.size());
    for (int slot_n = 0; slot_n < static_cast<int>(planets.size()); ++slot_n) {
        PlanetSpec p = planets[slot_n];
        auto it = home_slots.find(slot_n);
        if (it != home_slots.end()) {
            const PlayerSpec& pl = players[it->second];
            p.owner = pl.id;
            p.team = pl.team;
            p.production = preset.home_production;
            p.ships = preset.home_ships;
            p.radius = g3_production_to_radius(p.production);
        }
        out.push_back(p);
    }
    return out;
}

inline std::vector<std::vector<int>> philgen3_fair_groups(
    const PresetConfig& preset, const std::vector<PlayerSpec>& players) {
    std::vector<std::vector<int>> groups;
    std::vector<int> teams;
    for (const PlayerSpec& pl : players) {
        if (preset.teams <= 0) {
            groups.push_back({pl.id});
            continue;
        }
        int group_n = -1;
        for (int i = 0; i < static_cast<int>(teams.size()); ++i) {
            if (teams[i] == pl.team) {
                group_n = i;
                break;
            }
        }
        if (group_n < 0) {
            teams.push_back(pl.team);
            groups.push_back({pl.id});
        } else {
            groups[group_n].push_back(pl.id);
        }
    }
    return groups;
}

inline bool philgen3_group_has_owner(const std::vector<int>& owners, int owner) {
    for (int o : owners) {
        if (o == owner) return true;
    }
    return false;
}

inline double philgen3_travel_time(const PlanetSpec& from, const PlanetSpec& to) {
    const double gap = vec_distance({from.x, from.y}, {to.x, to.y}) - from.radius - to.radius;
    return std::max(0.0, gap) / PHILGEN3_FLEET_SPEED;
}

inline double philgen3_group_home_horizon(
    const std::vector<PlanetSpec>& planets, const std::vector<std::vector<int>>& groups) {
    double total = 0.0;
    int pairs = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        for (size_t j = i + 1; j < groups.size(); ++j) {
            double closest = 1e30;
            for (const PlanetSpec& from : planets) {
                if (!philgen3_group_has_owner(groups[i], from.owner)) continue;
                for (const PlanetSpec& to : planets) {
                    if (philgen3_group_has_owner(groups[j], to.owner)) {
                        closest = std::min(closest, philgen3_travel_time(from, to));
                    }
                }
            }
            if (closest < 1e30) {
                total += closest;
                pairs++;
            }
        }
    }
    return pairs == 0 ? 0.0 : total / static_cast<double>(pairs);
}

inline double philgen3_group_opportunity(
    const std::vector<PlanetSpec>& planets, const std::vector<int>& owners, double horizon) {
    double total = 0.0;
    for (const PlanetSpec& neutral : planets) {
        if (neutral.owner != 0) continue;
        double travel = 1e30;
        for (const PlanetSpec& home : planets) {
            if (philgen3_group_has_owner(owners, home.owner)) {
                travel = std::min(travel, philgen3_travel_time(home, neutral));
            }
        }
        if (travel < horizon) {
            double produced = neutral.production * PHILGEN3_PROD_RATE * (horizon - travel);
            total += std::max(0.0, produced - neutral.ships);
        }
    }
    return total;
}

inline std::pair<double, double> philgen3_fair_group_score(
    const std::vector<PlanetSpec>& planets, const std::vector<std::vector<int>>& groups) {
    const double horizon = philgen3_group_home_horizon(planets, groups);
    if (horizon <= 0.0) return {0.0, 0.0};
    double richness = 0.0;
    double imbalance = 0.0;
    for (double factor : {1.0, 2.0, 4.0}) {
        double min_val = 1e30, max_val = -1e30, total = 0.0;
        for (const auto& group : groups) {
            double val = philgen3_group_opportunity(planets, group, horizon * factor);
            min_val = std::min(min_val, val);
            max_val = std::max(max_val, val);
            total += val;
        }
        double mean = total / static_cast<double>(groups.size());
        richness += mean;
        imbalance = std::max(imbalance, (max_val - min_val) / std::max(1.0, mean));
    }
    return {richness, imbalance};
}

struct Philgen3Candidate {
    std::vector<PlanetSpec> planets;
    double richness = 0.0;
    double imbalance = 0.0;
};

inline int philgen3_fair_attempts(int group_count) {
    int multiplier = group_count - 1;
    if (multiplier < 1) multiplier = 1;
    if (group_count >= 4) multiplier = 4;
    return PHILGEN3_FAIR_CANDIDATE_COUNT * multiplier;
}

inline int philgen3_select_fair_candidate_index(const std::vector<Philgen3Candidate>& candidates) {
    std::vector<double> richnesses;
    richnesses.reserve(candidates.size());
    for (const auto& c : candidates) richnesses.push_back(c.richness);
    std::sort(richnesses.begin(), richnesses.end());
    const int n = static_cast<int>(richnesses.size());
    const double low = richnesses[static_cast<int>(static_cast<double>(n) * 0.2)];
    const double high = richnesses[std::min(n - 1, static_cast<int>(static_cast<double>(n) * 0.8))];
    const double median = richnesses[n / 2];
    int best = -1;
    double best_imb = 1e30;
    double best_med_dist = 1e30;
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        const auto& c = candidates[i];
        if (c.richness < low || c.richness > high) continue;
        double med_dist = std::abs(c.richness - median);
        if (best < 0 || c.imbalance < best_imb ||
            (c.imbalance == best_imb && med_dist < best_med_dist)) {
            best = i;
            best_imb = c.imbalance;
            best_med_dist = med_dist;
        }
    }
    return best;
}

}  // namespace detail

inline std::vector<PlanetSpec> g3_philgen3_map(
    double width, double height, int total_planets, const PresetConfig& preset,
    const std::vector<PlayerSpec>& players, PCG& rng) {
    const int home_count = g3_preset_home_count(preset);
    const int n_players = static_cast<int>(players.size());
    const int total_homes = n_players * home_count;
    const bool symmetric = preset.map_style == MapStyle::Symmetric;
    const bool fair_asym = preset.map_style == MapStyle::FairAsymmetric;

    if (total_planets < total_homes) {
        throw std::invalid_argument("philgen3 maps require at least one slot per home");
    }
    if (fair_asym && (n_players < 2 || home_count <= 0)) {
        throw std::invalid_argument("fair-asym philgen3 maps require at least two players with homes");
    }
    const double max_ships = preset.neutral_max_ships > 0.0
        ? preset.neutral_max_ships
        : g3_default_neutral_max_ships(preset);
    const double margin_factor = preset.margin_radius_factor > 0.0 ? preset.margin_radius_factor : 0.5;
    auto gen = detail::Philgen3Grid::create(width, height, total_planets, symmetric, margin_factor, max_ships);

    auto planets = detail::philgen3_raw_planets(gen, total_planets, symmetric, rng);

    std::vector<int> home_players(n_players);
    for (int i = 0; i < n_players; ++i) home_players[i] = i;
    if (home_count > 0 && n_players > 1 && !preset.team_side_homes) {
        rng.shuffle(home_players);
    }

    std::vector<int> target_players;
    std::vector<Vec2> target_positions;
    if (home_count > 0 && n_players > 0) {
        if (preset.team_side_homes) {
            std::unordered_map<int, std::vector<int>> team_players;
            std::vector<int> teams;
            for (int i = 0; i < n_players; ++i) {
                int t = players[i].team;
                if (team_players.find(t) == team_players.end()) teams.push_back(t);
                team_players[t].push_back(i);
            }
            if (teams.size() != 2) {
                throw std::invalid_argument("team-side homes require exactly two teams");
            }
            std::sort(teams.begin(), teams.end());
            if (rng.float64() < 0.5) {
                std::swap(teams[0], teams[1]);
            }
            for (int side_i = 0; side_i < 2; ++side_i) {
                auto group = team_players[teams[side_i]];
                if (group.size() > 1) rng.shuffle(group);
                const int glen = static_cast<int>(group.size());
                for (int group_i = 0; group_i < glen; ++group_i) {
                    double player_y = 0.0;
                    if (glen > 1) {
                        player_y = (-0.35 + 0.7 * static_cast<double>(group_i) / static_cast<double>(glen - 1)) * height;
                    }
                    for (int home = 0; home < home_count; ++home) {
                        double x = (side_i == 1 ? 1.0 : -1.0) * height * detail::PHILGEN3_HOME_TARGET_SCALE / 2.0;
                        double y = (player_y + (static_cast<double>(home) - static_cast<double>(home_count - 1) / 2.0) * height * 0.08) *
                                   width / height * detail::PHILGEN3_HOME_TARGET_SCALE;
                        target_players.push_back(group[group_i]);
                        target_positions.push_back({x, y});
                    }
                }
            }
        } else {
            double start_angle = 0.0;
            if (preset.corner_homes && n_players == 4) {
                start_angle = TAU / 8.0;
            } else if (preset.corner_homes && n_players <= 2) {
                start_angle = TAU / 8.0 + std::floor(rng.float64() * 4.0) * TAU / 4.0;
            } else if (preset.perimeter_homes) {
                start_angle = rng.float64() * TAU;
            } else {
                start_angle = TAU / 2.0;
            }
            for (int pos_i = 0; pos_i < n_players; ++pos_i) {
                int player_i = home_players[pos_i];
                for (int home = 0; home < home_count; ++home) {
                    double angle = start_angle + static_cast<double>(pos_i) * TAU / static_cast<double>(n_players);
                    if (home_count > 1) {
                        double step = std::min(TAU / static_cast<double>(n_players) / static_cast<double>(home_count + 1), TAU / 24.0);
                        angle += (static_cast<double>(home) - static_cast<double>(home_count - 1) / 2.0) * step;
                    }
                    target_players.push_back(player_i);
                    target_positions.push_back({
                        std::cos(angle) * height * detail::PHILGEN3_HOME_TARGET_SCALE / 2.0,
                        std::sin(angle) * width * detail::PHILGEN3_HOME_TARGET_SCALE / 2.0
                    });
                }
            }
        }
    }

    std::unordered_map<int, int> home_slots;
    if (!target_positions.empty()) {
        home_slots = detail::philgen3_nearest_home_slots(planets, target_players, target_positions);
    }

    auto fair_groups = detail::philgen3_fair_groups(preset, players);
    const int attempts = fair_asym ? detail::philgen3_fair_attempts(static_cast<int>(fair_groups.size())) : 1;
    std::vector<detail::Philgen3Candidate> candidates;
    candidates.reserve(attempts);

    const Bounds settle_bounds{-width / 2.0, -height / 2.0, width, height};
    for (int attempt = 0; attempt < attempts; ++attempt) {
        std::vector<PlanetSpec> cand_planets = planets;
        std::unordered_map<int, int> cand_home_slots = home_slots;
        if (fair_asym) {
            cand_planets = detail::philgen3_raw_planets(gen, total_planets, symmetric, rng);
            if (!target_positions.empty()) {
                cand_home_slots = detail::philgen3_nearest_home_slots(cand_planets, target_players, target_positions);
            }
        }
        detail::Philgen3Candidate cand;
        cand.planets = detail::philgen3_assign_homes(cand_planets, cand_home_slots, preset, players);
        if (fair_asym) {
            g3_settle(cand.planets, settle_bounds, rng);
            auto [richness, imbalance] = detail::philgen3_fair_group_score(cand.planets, fair_groups);
            cand.richness = richness;
            cand.imbalance = imbalance;
        }
        candidates.push_back(std::move(cand));
    }

    if (fair_asym) {
        int best_idx = detail::philgen3_select_fair_candidate_index(candidates);
        return std::move(candidates[best_idx].planets);
    }
    return std::move(candidates[0].planets);
}

// ---------------------------------------------------------------------------
// SAAND V17.3 "Wild Core Matrix" (gen/saand.vex)
// ---------------------------------------------------------------------------
struct SaandRotation {
    int last_core = 0;
    int core_streak = 0;
    std::array<int, 5> last_generator = {0, 0, 0, 0, 0};
    bool last_distance_change = false;
    int distance_streak = 0;
    std::array<bool, 15> wild = {};
    int slot = 0;
    bool last_wild = false;
};

inline bool saand_keeps_authored_geometry(const PresetConfig& preset, int player_count) {
    return preset.map_style == MapStyle::Saand && player_count == 2 && g3_preset_home_count(preset) == 1;
}

namespace saand_detail {

constexpr int CORE_1 = 0;
constexpr int CORE_2 = 1;
constexpr int CORE_3 = 2;
constexpr int CORE_4 = 3;
constexpr int CORE_5 = 4;

constexpr int GEN_V1 = 0;
constexpr int GEN_V3 = 1;
constexpr int GEN_V5 = 2;
constexpr int GEN_V7 = 3;
constexpr int GEN_V11 = 4;
constexpr int GEN_V12 = 5;
constexpr int GEN_V13 = 6;
constexpr int GEN_V4 = 7;
constexpr int GEN_V6 = 8;
constexpr int GEN_V8 = 9;
constexpr int GEN_V9 = 10;
constexpr int GEN_V10 = 11;
constexpr int GEN_FRACTION = 12;
constexpr int GEN_V160 = 13;
constexpr int GEN_V161 = 14;
constexpr int GEN_V167 = 15;

constexpr int CAT_NONE = -1;
constexpr int CAT_BALANCED = 0;
constexpr int CAT_PRODUCTION = 1;
constexpr int CAT_PRESSURE = 2;
constexpr int CAT_POSITION = 3;

constexpr int TOPO_V14 = 0;
constexpr int TOPO_V142 = 1;
constexpr int TOPO_V15 = 2;
constexpr int TOPO_V16_HYBRID = 3;
constexpr int TOPO_V16_FORTRESS = 4;

constexpr int LENS_RADIAL = 0;
constexpr int LENS_SPINE = 1;
constexpr int LENS_HYBRID = 2;
constexpr int LENS_FLANK = 3;
constexpr int LENS_CORE = 4;

constexpr int LAYOUT_ROOMY = 1;
constexpr int LAYOUT_PROCEDURAL = 2;

constexpr int PLACE_LAYOUT = 0;
constexpr int PLACE_RADIUS = 1;
constexpr int PLACE_LOOSE = 2;

constexpr int GAMBIT_NONE = 0;
constexpr int GAMBIT_DISCOUNT = 1;
constexpr int GAMBIT_PREMIUM = 2;

constexpr double REF_WIDTH = 1460.0;
constexpr double REF_HEIGHT = 650.0;
constexpr double COST_MIN = 0.0;
constexpr double COST_MAX = 65.0;
constexpr double EPSILON = 0.000001;
constexpr double PLACEMENT_GAP = 9.0;
constexpr int MAX_ATTEMPTS = 4096;
constexpr int LEGACY_DRAWS = 1000;
constexpr int MAP_ATTEMPTS = 24;
constexpr int PLACEMENT_RETRIES = 12;
constexpr int MAX_GAMBIT_PAIRS = 1;
constexpr int MAX_STREAK = 2;
constexpr int BLOCK_MAPS = 15;
constexpr int BLOCK_WILDS = 5;
constexpr double HIGH_PRODUCTION = 80.0;
constexpr double GAMBIT_PRODUCTION = 85.0;
constexpr double ROOMY_CHANCE = 0.50;
constexpr double GAMBIT_CHANCE = 0.12;
constexpr double DISTANCE_CHANCE = 0.50;
constexpr double WILD_DISTANCE = 0.75;
constexpr double CORE5_PROFILE = 0.40;
constexpr double CONTESTED_BALANCE = 0.35;
constexpr double NEAR_HOME = 420.0;
constexpr double FLANK_OFFSET = 100.0;
constexpr double DENSITY_RADIUS = 120.0;
constexpr double V160_REACH = 1.5;
constexpr double LEGACY_DENSITY = 0.15;
constexpr double LEGACY_NEAR_HOME = 0.45;
constexpr double HOME_ORBIT_Y = 0.4333333;
constexpr double TIER_LIMIT = -1.0;

struct SaandProfile {
    const char* name;
    int category;
    int lens;
    double weight;
    double radial_weight;
    double spine_weight;
    double density_weight;
    double tunnel_bonus;
};

struct SaandTopology {
    const char* name;
    const char* label;
    Vec2 home;
};

struct SaandDesign {
    int core = 0;
    int generator = 0;
    bool wild = false;
    bool distance_change = false;
    int category = CAT_NONE;
    int topology = 0;
    SaandProfile profile{};
    bool profiled = false;
    int layout = LAYOUT_PROCEDURAL;
};

struct SaandTierRow {
    double lo;
    double hi;
    double cost_lo;
    double cost_hi;
};

struct SaandTier {
    double prod_lo = 0.0;
    double prod_hi = 0.0;
    double cost_lo = 0.0;
    double cost_hi = 0.0;
};

struct SaandAxis {
    Vec2 a;
    Vec2 b;
};

struct SaandGeometry {
    double width = 0.0;
    double height = 0.0;
    double scale = 0.0;
    std::vector<Vec2> homes;
    std::vector<Vec2> anchors;
    Vec2 a;
    Vec2 b;
    Vec2 u;
    Vec2 n;
    double half = 0.0;
    double max_home = 0.0;
    double max_spine = 0.0;
    double max_flank = 0.0;
    double max_core = 0.0;
};

struct SaandSpatial {
    double home = 0.0;
    double spine = 0.0;
    double flank = 0.0;
    double core = 0.0;
    double density = 0.0;
};

struct SaandGambit {
    int kind = GAMBIT_NONE;
    double percent = 0.0;
    double premium = 0.0;
};

struct SaandCandidate {
    Vec2 p;
    double separation = 0.0;
};

struct SaandQuality {
    int near_options = 0;
    int contested = 0;
    int contested_high = 0;
    int high_accessible = 0;
    int flank_positive = 0;
    int flank_negative = 0;
    int windfalls = 0;
};

struct SaandResult {
    std::vector<PlanetSpec> neutrals;
    int gambits = 0;
    SaandQuality quality;
    std::string failure;
};

inline const std::vector<std::vector<int>>& core_generators() {
    static const std::vector<std::vector<int>> table = {
        {GEN_V1, GEN_V3, GEN_V5, GEN_V7},
        {GEN_V11, GEN_V12, GEN_V13, GEN_FRACTION},
        {GEN_V160, GEN_V161, GEN_V167},
        {GEN_V4, GEN_V6, GEN_V8},
        {GEN_V9, GEN_V10},
    };
    return table;
}

inline const std::vector<std::vector<SaandTierRow>>& tiers_table() {
    static const std::vector<std::vector<SaandTierRow>> table = {
        {{30, 51, 5, 10}, {51, 76, 11, 30}, {76, 90, 30, 45}, {90, TIER_LIMIT, 45, 60}},
        {{30, 46, 1, 5}, {46, 61, 5, 10}, {61, 75, 11, 29}, {75, 90, 30, 45}, {90, TIER_LIMIT, 45, 60}},
        {{20, 41, 0, 5}, {41, 61, 5, 10}, {61, 81, 20, 35}, {81, 100, 36, 55}, {100, TIER_LIMIT, 56, 65}},
        {{30, 51, 5, 10}, {51, 71, 10, 20}, {71, 81, 20, 30}, {81, 100, 30, 60}, {100, TIER_LIMIT, 40, 70}},
        {{0, 0.60, 0, 8}, {0.60, 0.90, 8, 20}, {0.90, 1.20, 20, 40}, {1.20, TIER_LIMIT, 40, 70}},
        {{15, 40, 0, 8}, {40, 60, 8, 18}, {60, 80, 20, 28}, {80, 100, 35, 45}, {100, TIER_LIMIT, 50, 60}},
        {{TIER_LIMIT, 40, 0, 8}, {40, 60, 8, 20}, {60, 80, 20, 35}, {80, TIER_LIMIT, 35, 60}},
        {{20, 40, 0, 5}, {40, 66, 6, 15}, {66, 86, 16, 40}, {86, 100, 41, 60}, {100, TIER_LIMIT, 60, 70}},
        {{20, 41, 0, 5}, {41, 66, 5, 15}, {66, 81, 12, 30}, {81, 100, 25, 60}, {100, TIER_LIMIT, 30, 70}},
        {{20, 41, 0, 5}, {41, 61, 10, 20}, {61, 81, 20, 30}, {81, TIER_LIMIT, 35, 70}},
        {{15, 41, 0, 5}, {41, 61, 5, 10}, {61, 71, 11, 20}, {71, TIER_LIMIT, 20, 40}},
        {{15, 30, 0, 3}, {30, 51, 4, 9}, {51, 71, 10, 20}, {71, 80, 20, 35}, {80, TIER_LIMIT, 30, 40}},
    };
    return table;
}

inline const std::array<SaandTopology, 5>& topologies_table() {
    static const std::array<SaandTopology, 5> t = {{
        {"V14", "Balanced Sprawl", {0.14, 0.38}},
        {"V14.2", "Outer Reach", {0.20, 0.18}},
        {"V15", "Central Spine", {0.84, 0.26}},
        {"V16-Hybrid", "Hybrid Crucible", {0.17, 0.73}},
        {"V16-Fortress", "Fortress Bastion", {0.83, 0.72}},
    }};
    return t;
}

inline const std::vector<std::vector<int>>& category_topologies() {
    static const std::vector<std::vector<int>> table = {
        {TOPO_V14, TOPO_V16_HYBRID},
        {TOPO_V14, TOPO_V142},
        {TOPO_V15, TOPO_V16_HYBRID},
        {TOPO_V142, TOPO_V16_FORTRESS, TOPO_V16_HYBRID},
    };
    return table;
}

inline const std::vector<SaandProfile>& profiles_table() {
    static const std::vector<SaandProfile> table = {
        {"Equilibrium", CAT_BALANCED, LENS_RADIAL, 0.0, 0.0, 0.0, 4.0, 0.0},
        {"Centrifugal", CAT_PRODUCTION, LENS_RADIAL, -0.20, 0.0, 0.0, 3.0, 0.0},
        {"Inward Squeeze", CAT_PRESSURE, LENS_SPINE, -0.30, 0.0, 0.0, 3.0, 0.0},
        {"Singularity", CAT_PRESSURE, LENS_CORE, -0.22, 0.0, 0.0, 3.0, 0.0},
        {"Fortress Bastion", CAT_POSITION, LENS_SPINE, 0.25, 0.0, 0.0, 5.0, 0.0},
        {"Flank Market", CAT_POSITION, LENS_FLANK, -0.24, 0.0, 0.0, 3.0, 0.0},
        {"V16-Hybrid", CAT_POSITION, LENS_HYBRID, 0.0, -0.12, -0.16, 4.0, 0.0},
    };
    return table;
}

inline const std::vector<SaandProfile>& v160_profiles_table() {
    static const std::vector<SaandProfile> table = {
        {"Equilibrium", CAT_BALANCED, LENS_RADIAL, 0.0, 0.0, 0.0, 5.0, 0.15},
        {"Centrifugal", CAT_PRODUCTION, LENS_RADIAL, 0.0, -0.25, 0.0, 3.0, 0.20},
        {"Inward Squeeze", CAT_PRESSURE, LENS_SPINE, 0.0, 0.0, -0.35, 3.0, 0.25},
        {"Hybrid Crucible", CAT_POSITION, LENS_HYBRID, 0.0, -0.15, -0.20, 4.0, 0.30},
        {"Fortress Bastion", CAT_POSITION, LENS_HYBRID, 0.0, 0.20, 0.20, 6.0, 0.35},
    };
    return table;
}

inline int saand_rand_int(int lo, int hi, PCG& rng) {
    return std::min(lo + static_cast<int>(std::floor(rng.float64() * static_cast<double>(hi - lo + 1))), hi);
}

inline double saand_uniform(double lo, double hi, PCG& rng) {
    return lo + (hi - lo) * rng.float64();
}

inline double saand_hill_radius(const PresetConfig& preset) {
    if (preset.mode == "zap" || preset.mode == "king") {
        return g3_hill_radius();
    }
    return 0.0;
}

inline std::array<bool, 15> saand_roll_wild_block(bool after_wild, PCG& rng) {
    const int first = after_wild ? 1 : 0;
    const int gap_count = BLOCK_MAPS - BLOCK_WILDS + 1 - first;
    std::vector<int> gaps(gap_count);
    for (int i = 0; i < gap_count; ++i) gaps[i] = i;
    rng.shuffle(gaps);
    std::vector<int> picks(gaps.begin(), gaps.begin() + BLOCK_WILDS);
    std::sort(picks.begin(), picks.end());
    std::array<bool, 15> block{};
    for (int i = 0; i < BLOCK_WILDS; ++i) {
        block[first + picks[i] + i] = true;
    }
    return block;
}

inline int saand_roll_category(PCG& rng) {
    constexpr std::array<int, 4> weights = {40, 20, 20, 20};
    const int total = 100;
    int roll = saand_rand_int(1, total, rng);
    int category = 0;
    while (roll > weights[category]) {
        roll -= weights[category];
        category++;
    }
    return category;
}

inline SaandProfile saand_roll_v167_profile(PCG& rng) {
    const int category = saand_roll_category(rng);
    std::vector<SaandProfile> matches;
    for (const auto& prof : profiles_table()) {
        if (prof.category == category) matches.push_back(prof);
    }
    return matches[saand_rand_int(0, static_cast<int>(matches.size()) - 1, rng)];
}

inline SaandDesign saand_roll_spatial_design(SaandDesign design, PCG& rng) {
    if (design.generator == GEN_V160) {
        const auto& v160 = v160_profiles_table();
        design.profile = v160[saand_rand_int(0, static_cast<int>(v160.size()) - 1, rng)];
    } else if (design.generator == GEN_V167) {
        design.profile = saand_roll_v167_profile(rng);
    } else {
        design.profile = profiles_table()[saand_rand_int(0, 2, rng)];
    }
    design.category = design.profile.category;
    const auto& topos = category_topologies()[design.category];
    design.topology = topos[saand_rand_int(0, static_cast<int>(topos.size()) - 1, rng)];
    if (rng.float64() < ROOMY_CHANCE) {
        design.layout = LAYOUT_ROOMY;
    }
    return design;
}

inline SaandDesign saand_roll_design(SaandRotation& history, PCG& rng) {
    if (history.slot == 0 || history.slot >= BLOCK_MAPS) {
        history.wild = saand_roll_wild_block(history.last_wild, rng);
        history.slot = 0;
    }
    const bool wild = history.wild[history.slot];
    std::vector<int> cores;
    if (wild) {
        cores = {CORE_4, CORE_5};
    } else {
        for (int core = CORE_1; core <= CORE_3; ++core) {
            if (history.core_streak < MAX_STREAK || history.last_core != core) {
                cores.push_back(core);
            }
        }
    }
    const int core = cores[saand_rand_int(0, static_cast<int>(cores.size()) - 1, rng)];
    std::vector<int> generators;
    for (int gen : core_generators()[core]) {
        if (history.core_streak == 0 || history.last_core != core ||
            history.last_generator[core] != gen) {
            generators.push_back(gen);
        }
    }
    SaandDesign design;
    design.core = core;
    design.generator = generators[saand_rand_int(0, static_cast<int>(generators.size()) - 1, rng)];
    design.wild = wild;
    design.category = CAT_NONE;
    design.layout = LAYOUT_PROCEDURAL;

    if (core == CORE_3) {
        return saand_roll_spatial_design(design, rng);
    }
    if (core == CORE_5 && rng.float64() < CORE5_PROFILE) {
        design.profile = saand_roll_v167_profile(rng);
        design.profiled = true;
        return design;
    }
    double chance = (core == CORE_4) ? WILD_DISTANCE : DISTANCE_CHANCE;
    design.distance_change = rng.float64() < chance;
    if (history.distance_streak >= MAX_STREAK &&
        history.last_distance_change == design.distance_change) {
        design.distance_change = !design.distance_change;
    }
    return design;
}

inline bool saand_distance_eligible(const SaandDesign& design) {
    return design.core != CORE_3 && !design.profiled;
}

inline void saand_advance_rotation(SaandRotation& history, const SaandDesign& design) {
    if (history.core_streak > 0 && history.last_core == design.core) {
        history.core_streak++;
    } else {
        history.last_core = design.core;
        history.core_streak = 1;
    }
    history.last_generator[design.core] = design.generator;
    if (saand_distance_eligible(design)) {
        if (history.distance_streak > 0 && history.last_distance_change == design.distance_change) {
            history.distance_streak++;
        } else {
            history.last_distance_change = design.distance_change;
            history.distance_streak = 1;
        }
    }
    history.slot++;
    history.last_wild = design.wild;
}

inline std::vector<detail::GeneratorHome> saand_homes(
    double width, double height, const PresetConfig& preset,
    const std::vector<PlayerSpec>& players, const SaandDesign& design, PCG& rng) {
    if (!saand_keeps_authored_geometry(preset, static_cast<int>(players.size()))) {
        return detail::generator_perimeter_homes(width, height, preset, players, 0.0, 0.7, rng);
    }
    Vec2 home{0.0, 0.0};
    if (design.core == CORE_3) {
        Vec2 f = topologies_table()[design.topology].home;
        home = {(f.x - 0.5) * width, (f.y - 0.5) * height};
    } else {
        double theta = static_cast<double>(saand_rand_int(0, 359, rng)) * TAU / 360.0;
        double margin = g3_production_to_radius(preset.home_production) + PLACEMENT_GAP;
        home = {
            clamp_val(width / 2.0 * std::cos(theta), -width / 2.0 + margin, width / 2.0 - margin),
            clamp_val(height * HOME_ORBIT_Y * std::sin(theta), -height / 2.0 + margin, height / 2.0 - margin),
        };
    }
    int first = (rng.float64() < 0.5) ? 1 : 0;
    return {
        {first, home},
        {1 - first, {-home.x, -home.y}},
    };
}

inline double saand_min_spacing(const SaandDesign& design, int pairs, int planets, double width, double height) {
    if (design.core != CORE_3) return 0.0;
    double spacing = (design.layout == LAYOUT_ROOMY) ? 145.0 : 105.0;
    double ref_planets = 24.0;
    if (pairs > 12) {
        spacing = (design.layout == LAYOUT_ROOMY) ? 125.0 : 95.0;
        ref_planets = 30.0;
    }
    double area = width * height / (REF_WIDTH * REF_HEIGHT);
    return spacing * std::sqrt(area * ref_planets / std::max(static_cast<double>(planets), 1.0));
}

inline double saand_nearest_anchor(const std::vector<Vec2>& anchors, Vec2 p) {
    double nearest = 1e30;
    for (const Vec2& a : anchors) {
        nearest = std::min(nearest, vec_distance(p, a));
    }
    return nearest;
}

inline double saand_max_nearest_anchor(const std::vector<Vec2>& anchors, double width, double height) {
    double maximum = 0.0;
    const std::array<Vec2, 4> corners = {{
        {-width / 2.0, -height / 2.0}, {width / 2.0, -height / 2.0},
        {-width / 2.0, height / 2.0}, {width / 2.0, height / 2.0},
    }};
    for (const Vec2& c : corners) {
        maximum = std::max(maximum, saand_nearest_anchor(anchors, c));
    }
    const int n = static_cast<int>(anchors.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            Vec2 h1 = anchors[i], h2 = anchors[j];
            double dx = h2.x - h1.x, dy = h2.y - h1.y;
            double mx = (h1.x + h2.x) / 2.0, my = (h1.y + h2.y) / 2.0;
            if (std::abs(dy) > EPSILON) {
                for (double edge_x : {-width / 2.0, width / 2.0}) {
                    double edge_y = my - (edge_x - mx) * dx / dy;
                    if (edge_y >= -height / 2.0 && edge_y <= height / 2.0) {
                        maximum = std::max(maximum, saand_nearest_anchor(anchors, {edge_x, edge_y}));
                    }
                }
            }
            if (std::abs(dx) > EPSILON) {
                for (double edge_y : {-height / 2.0, height / 2.0}) {
                    double edge_x = mx - (edge_y - my) * dy / dx;
                    if (edge_x >= -width / 2.0 && edge_x <= width / 2.0) {
                        maximum = std::max(maximum, saand_nearest_anchor(anchors, {edge_x, edge_y}));
                    }
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            for (int k = j + 1; k < n; ++k) {
                Vec2 a = anchors[i], b = anchors[j], c = anchors[k];
                double d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
                if (std::abs(d) <= EPSILON) continue;
                double aa = a.x * a.x + a.y * a.y;
                double bb = b.x * b.x + b.y * b.y;
                double cc = c.x * c.x + c.y * c.y;
                double cx = (aa * (b.y - c.y) + bb * (c.y - a.y) + cc * (a.y - b.y)) / d;
                double cy = (aa * (c.x - b.x) + bb * (a.x - c.x) + cc * (b.x - a.x)) / d;
                if (cx >= -width / 2.0 && cx <= width / 2.0 &&
                    cy >= -height / 2.0 && cy <= height / 2.0) {
                    maximum = std::max(maximum, saand_nearest_anchor(anchors, {cx, cy}));
                }
            }
        }
    }
    return maximum;
}

inline SaandAxis saand_spine_axis(const std::vector<detail::GeneratorHome>& homes, bool team_sides) {
    if (team_sides) {
        Vec2 left{0.0, 0.0}, right{0.0, 0.0};
        double left_n = 0.0, right_n = 0.0;
        for (const auto& h : homes) {
            if (h.position.x < 0.0) {
                left.x += h.position.x; left.y += h.position.y; left_n += 1.0;
            } else {
                right.x += h.position.x; right.y += h.position.y; right_n += 1.0;
            }
        }
        if (left_n > 0.0 && right_n > 0.0) {
            return {{left.x / left_n, left.y / left_n}, {right.x / right_n, right.y / right_n}};
        }
    }
    SaandAxis axis{homes[0].position, homes[1].position};
    double maximum = vec_distance(axis.a, axis.b);
    for (size_t i = 0; i < homes.size(); ++i) {
        for (size_t j = i + 1; j < homes.size(); ++j) {
            double d = vec_distance(homes[i].position, homes[j].position);
            if (d > maximum) {
                maximum = d;
                axis = {homes[i].position, homes[j].position};
            }
        }
    }
    return axis;
}

inline SaandGeometry saand_make_geometry(
    double width, double height, const std::vector<detail::GeneratorHome>& homes, bool team_sides) {
    SaandGeometry g;
    g.width = width;
    g.height = height;
    g.scale = std::min(width / REF_WIDTH, height / REF_HEIGHT);
    g.a = {width * 0.35, 0.0};
    g.b = {-width * 0.35, 0.0};
    for (const auto& h : homes) g.homes.push_back(h.position);
    if (homes.size() >= 2) {
        SaandAxis axis = saand_spine_axis(homes, team_sides);
        g.a = axis.a;
        g.b = axis.b;
    }
    g.anchors = g.homes;
    if (g.anchors.empty()) {
        g.anchors = {g.a, g.b};
    }
    g.half = vec_distance(g.a, g.b) / 2.0;
    if (g.half <= EPSILON) {
        throw std::runtime_error("saand homes cannot share one position");
    }
    g.u = (g.a - g.b) / (2.0 * g.half);
    g.n = {-g.u.y, g.u.x};
    g.max_home = saand_max_nearest_anchor(g.anchors, width, height);
    const std::array<Vec2, 4> corners = {{
        {-width / 2.0, -height / 2.0}, {width / 2.0, -height / 2.0},
        {-width / 2.0, height / 2.0}, {width / 2.0, height / 2.0},
    }};
    for (const Vec2& c : corners) {
        g.max_spine = std::max(g.max_spine, std::abs(vec_dot(c, g.u)));
        g.max_flank = std::max(g.max_flank, std::abs(vec_dot(c, g.n)));
        g.max_core = std::max(g.max_core, vec_length(c));
    }
    return g;
}

inline std::pair<double, double> saand_production_range(int generator) {
    switch (generator) {
        case GEN_V4: case GEN_V6: case GEN_V8: return {20.0, 120.0};
        case GEN_V5: return {20.0, 110.0};
        case GEN_V7: return {30.0, 120.0};
        case GEN_V9: return {15.0, 80.0};
        case GEN_V10: return {15.0, 90.0};
        case GEN_V160: case GEN_V161: case GEN_V167: return {18.0, 100.0};
        default: return {30.0, 100.0};
    }
}

inline bool saand_planets_separated(const PlanetSpec& a, const PlanetSpec& b) {
    const double minimum = a.radius + b.radius + PLACEMENT_GAP;
    return vec_distance({a.x, a.y}, {b.x, b.y}) + EPSILON >= minimum;
}

inline bool saand_can_place(const PlanetSpec& planet, const std::vector<PlanetSpec>& occupied,
                            double width, double height) {
    const double margin = planet.radius + PLACEMENT_GAP;
    if (planet.x < -width / 2.0 + margin || planet.x > width / 2.0 - margin ||
        planet.y < -height / 2.0 + margin || planet.y > height / 2.0 - margin) {
        return false;
    }
    for (const PlanetSpec& other : occupied) {
        if (!saand_planets_separated(planet, other)) return false;
    }
    return true;
}

inline PlanetSpec saand_random_neutral(double width, double height, double production,
                                       const std::vector<PlanetSpec>& occupied, PCG& rng) {
    const double radius = g3_production_to_radius(production);
    const double margin = radius + PLACEMENT_GAP;
    const double span_x = width - 2.0 * margin;
    const double span_y = height - 2.0 * margin;
    if (span_x <= 0.0 || span_y <= 0.0) {
        throw std::runtime_error("saand map bounds are too small for a neutral");
    }
    for (int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt) {
        const double nx = -width / 2.0 + margin + rng.float64() * span_x;
        const double ny = -height / 2.0 + margin + rng.float64() * span_y;
        PlanetSpec planet = detail::make_neutral(nx, ny, production, 0.0);
        if (saand_can_place(planet, occupied, width, height)) {
            return planet;
        }
    }
    throw std::runtime_error("saand could not place an unpaired neutral without overlap");
}

inline std::vector<double> saand_roll_productions(int pairs, PCG& rng) {
    const int low = static_cast<int>(std::floor(static_cast<double>(pairs) * 0.30 + 0.5));
    const int medium = static_cast<int>(std::floor(static_cast<double>(pairs) * 0.36 + 0.5));
    std::vector<double> productions(pairs);
    for (int i = 0; i < pairs; ++i) {
        if (i < low) {
            productions[i] = static_cast<double>(saand_rand_int(18, 49, rng));
        } else if (i < low + medium) {
            productions[i] = static_cast<double>(saand_rand_int(50, 79, rng));
        } else {
            productions[i] = static_cast<double>(saand_rand_int(80, 100, rng));
        }
    }
    rng.shuffle(productions);
    return productions;
}

inline std::vector<double> saand_roll_legacy_productions(int generator, int pairs, PCG& rng) {
    auto [lo, hi] = saand_production_range(generator);
    std::vector<double> productions(pairs);
    for (int i = 0; i < pairs; ++i) {
        productions[i] = static_cast<double>(saand_rand_int(static_cast<int>(lo), static_cast<int>(hi), rng));
    }
    return productions;
}

inline double saand_mean_production(const std::vector<double>& productions, const std::vector<PlanetSpec>& extras) {
    double total = 0.0;
    const double count = 2.0 * static_cast<double>(productions.size()) + static_cast<double>(extras.size());
    for (double p : productions) total += 2.0 * p;
    for (const PlanetSpec& pl : extras) total += pl.production;
    return total / std::max(count, 1.0);
}

inline double saand_tier_edge(double edge, double limit, double scale) {
    if (edge == TIER_LIMIT) return limit;
    return edge * scale;
}

inline SaandTier saand_legacy_tier(int generator, double production, double mean_production, double bias) {
    auto [lo, hi] = saand_production_range(generator);
    if (generator == GEN_FRACTION) {
        return {lo, hi, std::floor(production / 20.0), std::floor(production * 2.0 / 3.0)};
    }
    double scale = (generator == GEN_V11) ? mean_production : 1.0;
    const auto& rows = tiers_table()[generator];
    SaandTierRow row = rows.back();
    for (const auto& cand : rows) {
        if (production >= saand_tier_edge(cand.lo, lo, scale) &&
            production < saand_tier_edge(cand.hi, hi, scale)) {
            row = cand;
            break;
        }
    }
    double cost_lo = std::max(0.0, row.cost_lo + bias);
    return {
        std::max(lo, saand_tier_edge(row.lo, lo, scale)),
        saand_tier_edge(row.hi, hi, scale),
        cost_lo,
        std::max(cost_lo, row.cost_hi + bias),
    };
}

inline SaandTier saand_roll_tier(int generator, double production, double mean_production, PCG& rng) {
    double bias = 0.0;
    if (generator == GEN_V13) {
        bias = static_cast<double>(saand_rand_int(-5, 5, rng));
    }
    return saand_legacy_tier(generator, production, mean_production, bias);
}

inline double saand_ratio(double value, double maximum) {
    return clamp_val(value / std::max(maximum, EPSILON), 0.0, 1.0);
}

inline double saand_home_ratio(const SaandGeometry& g, Vec2 p) {
    return saand_ratio(saand_nearest_anchor(g.anchors, p), g.max_home);
}

inline double saand_slide_production(const SaandTier& tier, double home) {
    return std::floor(tier.prod_lo + home * (tier.prod_hi - tier.prod_lo) + 0.5);
}

inline Vec2 saand_sample_topology(int topology, PCG& rng) {
    switch (topology) {
        case TOPO_V14: {
            const double ux = saand_uniform(0.10, 1.20, rng);
            const double uy = saand_uniform(-1.18, 1.18, rng);
            return {ux, uy};
        }
        case TOPO_V142: {
            const double u = saand_uniform(0.08, 1.20, rng);
            double mag = saand_uniform(0.02, 0.60, rng);
            if (rng.float64() < 0.70) mag = saand_uniform(0.50, 1.15, rng);
            if (rng.float64() < 0.5) mag = -mag;
            return {u, mag};
        }
        case TOPO_V15: {
            double u = saand_uniform(0.68, 1.20, rng);
            if (rng.float64() < 0.70) u = saand_uniform(0.06, 0.68, rng);
            const double uy = saand_uniform(-1.17, 1.17, rng);
            return {u, uy};
        }
        case TOPO_V16_HYBRID: {
            const double lane = rng.float64();
            const double u = saand_uniform(0.06, 1.20, rng);
            if (lane < 0.30) return {u, saand_uniform(0.40, 1.12, rng)};
            if (lane < 0.60) return {u, saand_uniform(-1.12, -0.40, rng)};
            return {u, saand_uniform(-0.40, 0.40, rng)};
        }
        default: {
            const double region = rng.float64();
            if (region < 0.40) {
                const double ux = saand_uniform(0.42, 1.18, rng);
                const double uy = saand_uniform(0.16, 1.14, rng);
                return {ux, uy};
            }
            if (region < 0.80) {
                const double ux = saand_uniform(0.42, 1.18, rng);
                const double uy = saand_uniform(-1.14, -0.16, rng);
                return {ux, uy};
            }
            const double ux = saand_uniform(0.05, 0.59, rng);
            const double uy = saand_uniform(-0.70, 0.70, rng);
            return {ux, uy};
        }
    }
}

inline Vec2 saand_sample_candidate(const SaandGeometry& g, int topology, double bias, PCG& rng) {
    if (rng.float64() < bias) {
        Vec2 uv = saand_sample_topology(topology, rng);
        return g.u * (uv.x * g.half) + g.n * (uv.y * g.height * 0.48);
    }
    const double px = (rng.float64() - 0.5) * g.width;
    const double py = (rng.float64() - 0.5) * g.height;
    Vec2 p{px, py};
    if (vec_dot(p, g.u) < 0.0) {
        p = {-p.x, -p.y};
    }
    return p;
}

inline std::pair<double, bool> saand_candidate_separation(
    const SaandGeometry& g, Vec2 p, double radius,
    const std::vector<PlanetSpec>& placed, const std::vector<Vec2>& spaced, double spacing) {
    const double margin = radius + PLACEMENT_GAP;
    if (std::abs(p.x) > g.width / 2.0 - margin || std::abs(p.y) > g.height / 2.0 - margin || vec_length(p) <= margin) {
        return {0.0, false};
    }
    Vec2 q{-p.x, -p.y};
    double nearest = vec_distance(p, q);
    for (const Vec2& other : spaced) {
        nearest = std::min(nearest, std::min(vec_distance(p, other), vec_distance(q, other)));
    }
    if (nearest < spacing) {
        return {0.0, false};
    }
    for (const PlanetSpec& item : placed) {
        double gap = radius + item.radius + PLACEMENT_GAP;
        Vec2 other{item.x, item.y};
        if (vec_distance(p, other) < gap || vec_distance(q, other) < gap) {
            return {0.0, false};
        }
    }
    return {nearest, true};
}

inline std::pair<std::vector<Vec2>, bool> saand_place_pairs(
    const SaandGeometry& g, int topology, int layout, const std::vector<double>& productions,
    const std::vector<PlanetSpec>& blocked, double spacing, bool radius_only, PCG& rng) {
    int draws = 35;
    double bias = 0.75;
    int retries = PLACEMENT_RETRIES;
    if (radius_only) {
        layout = LAYOUT_PROCEDURAL;
        draws = MAX_ATTEMPTS;
        retries = 1;
    } else if (layout == LAYOUT_ROOMY) {
        draws = 120;
        bias = 0.60;
    }
    for (int retry = 0; retry < retries; ++retry) {
        std::vector<Vec2> seeds;
        std::vector<PlanetSpec> placed = blocked;
        std::vector<Vec2> spaced = g.homes;
        for (double production : productions) {
            double radius = g3_production_to_radius(production);
            std::vector<SaandCandidate> candidates;
            for (int draw = 0; draw < draws; ++draw) {
                Vec2 p = saand_sample_candidate(g, topology, bias, rng);
                auto [sep, ok] = saand_candidate_separation(g, p, radius, placed, spaced, spacing);
                if (ok) {
                    candidates.push_back({p, sep});
                    if (layout != LAYOUT_ROOMY) break;
                }
            }
            if (candidates.empty()) break;
            Vec2 pick = candidates[0].p;
            if (layout == LAYOUT_ROOMY) {
                std::stable_sort(candidates.begin(), candidates.end(),
                                 [](const SaandCandidate& a, const SaandCandidate& b) {
                                     return a.separation < b.separation;
                                 });
                int top = std::min(5, static_cast<int>(candidates.size()));
                pick = candidates[candidates.size() - 1 - saand_rand_int(0, top - 1, rng)].p;
            }
            Vec2 mirror{-pick.x, -pick.y};
            seeds.push_back(pick);
            spaced.push_back(pick);
            spaced.push_back(mirror);
            placed.push_back(detail::make_neutral(pick.x, pick.y, production, 0.0));
            placed.push_back(detail::make_neutral(mirror.x, mirror.y, production, 0.0));
        }
        if (seeds.size() == productions.size()) {
            return {seeds, true};
        }
    }
    return {{}, false};
}

inline bool saand_place_legacy(
    const SaandGeometry& g, bool distance_change, const std::vector<SaandTier>& tiers,
    const std::vector<double>& nominal, const std::vector<PlanetSpec>& blocked, int draws, bool loose,
    std::vector<Vec2>& out_seeds, std::vector<double>& out_productions, PCG& rng) {
    const int n = static_cast<int>(tiers.size());
    out_seeds.assign(n, {});
    out_productions.assign(n, 0.0);
    std::vector<PlanetSpec> placed = blocked;
    for (int i = 0; i < n; ++i) {
        bool found = false;
        for (int draw = 0; draw < draws && !found; ++draw) {
            Vec2 p = saand_sample_candidate(g, TOPO_V14, 0.0, rng);
            double production = nominal[i];
            if (distance_change) {
                production = saand_slide_production(tiers[i], saand_home_ratio(g, p));
            }
            auto [_, ok] = saand_candidate_separation(g, p, g3_production_to_radius(production), placed, {}, 0.0);
            if (ok || loose) {
                out_seeds[i] = p;
                out_productions[i] = production;
                found = true;
            }
        }
        if (!found) {
            out_seeds.clear();
            out_productions.clear();
            return false;
        }
        placed.push_back(detail::make_neutral(out_seeds[i].x, out_seeds[i].y, out_productions[i], 0.0));
        placed.push_back(detail::make_neutral(-out_seeds[i].x, -out_seeds[i].y, out_productions[i], 0.0));
    }
    return true;
}

inline std::vector<Vec2> saand_loose_pairs(const SaandGeometry& g, const std::vector<double>& productions, PCG& rng) {
    std::vector<Vec2> seeds(productions.size());
    for (size_t i = 0; i < productions.size(); ++i) {
        double margin = g3_production_to_radius(productions[i]) + PLACEMENT_GAP;
        const double px = (rng.float64() - 0.5) * (g.width - 2.0 * margin);
        const double py = (rng.float64() - 0.5) * (g.height - 2.0 * margin);
        Vec2 p{px, py};
        if (vec_dot(p, g.u) < 0.0) p = {-p.x, -p.y};
        seeds[i] = p;
    }
    return seeds;
}

inline bool saand_pairs_fit(const SaandGeometry& g, const std::vector<Vec2>& seeds,
                            const std::vector<double>& productions, const std::vector<PlanetSpec>& blocked) {
    std::vector<PlanetSpec> placed = blocked;
    for (size_t i = 0; i < seeds.size(); ++i) {
        PlanetSpec planet = detail::make_neutral(seeds[i].x, seeds[i].y, productions[i], 0.0);
        PlanetSpec mirror = detail::make_neutral(-seeds[i].x, -seeds[i].y, productions[i], 0.0);
        if (!saand_can_place(planet, placed, g.width, g.height) ||
            !saand_can_place(mirror, placed, g.width, g.height) ||
            !saand_planets_separated(planet, mirror)) {
            return false;
        }
        placed.push_back(planet);
        placed.push_back(mirror);
    }
    return true;
}

inline bool saand_try_swap(const SaandGeometry& g, const std::vector<Vec2>& seeds,
                           std::vector<double>& productions, int a, int b,
                           const std::vector<PlanetSpec>& blocked) {
    std::swap(productions[a], productions[b]);
    if (saand_pairs_fit(g, seeds, productions, blocked)) return true;
    std::swap(productions[a], productions[b]);
    return false;
}

inline double saand_balance(const SaandGeometry& g, Vec2 p) {
    return std::abs(vec_distance(p, g.a) - vec_distance(p, g.b)) / (2.0 * g.half);
}

inline void saand_tune_productions(int category, const SaandGeometry& g, const std::vector<Vec2>& seeds,
                                   std::vector<double>& productions, const std::vector<PlanetSpec>& blocked) {
    const double near_home = NEAR_HOME * g.scale;
    const int n = static_cast<int>(seeds.size());
    if (category == CAT_PRODUCTION) {
        int high_near = 0;
        for (int i = 0; i < n; ++i) {
            if (saand_nearest_anchor(g.anchors, seeds[i]) <= near_home && productions[i] >= HIGH_PRODUCTION) {
                high_near++;
            }
        }
        for (int target = 0; target < n; ++target) {
            if (high_near >= 2) break;
            if (saand_nearest_anchor(g.anchors, seeds[target]) > near_home || productions[target] >= HIGH_PRODUCTION) {
                continue;
            }
            for (int source = 0; source < n; ++source) {
                if (productions[source] >= HIGH_PRODUCTION &&
                    saand_nearest_anchor(g.anchors, seeds[source]) > near_home &&
                    saand_try_swap(g, seeds, productions, target, source, blocked)) {
                    high_near++;
                    break;
                }
            }
        }
    } else if (category == CAT_PRESSURE) {
        int target = -1;
        double best = CONTESTED_BALANCE;
        for (int i = 0; i < n; ++i) {
            double bal = saand_balance(g, seeds[i]);
            if (bal < best) {
                target = i;
                best = bal;
            }
        }
        if (target >= 0 && productions[target] < HIGH_PRODUCTION) {
            for (int source = 0; source < n; ++source) {
                if (productions[source] >= HIGH_PRODUCTION &&
                    saand_try_swap(g, seeds, productions, target, source, blocked)) {
                    break;
                }
            }
        }
    }
}

inline int saand_neighbors(Vec2 p, const std::vector<PlanetSpec>& planets, double radius) {
    int count = 0;
    for (const PlanetSpec& pl : planets) {
        double d = vec_distance(p, {pl.x, pl.y});
        if (d > EPSILON && d <= radius) count++;
    }
    return count;
}

inline double saand_local_density(Vec2 p, const std::vector<PlanetSpec>& planets, double radius) {
    return static_cast<double>(saand_neighbors(p, planets, radius)) / 4.0;
}

inline SaandSpatial saand_spatial_data(const SaandGeometry& g, Vec2 p,
                                       const std::vector<PlanetSpec>& neutrals, double radius) {
    return {
        saand_home_ratio(g, p),
        saand_ratio(std::abs(vec_dot(p, g.u)), g.max_spine),
        saand_ratio(std::abs(vec_dot(p, g.n)), g.max_flank),
        saand_ratio(vec_length(p), g.max_core),
        saand_local_density(p, neutrals, radius),
    };
}

inline SaandSpatial saand_v160_spatial(const SaandGeometry& g, Vec2 p,
                                       const std::vector<PlanetSpec>& neutrals, double radius) {
    int neighbors = saand_neighbors(p, neutrals, radius);
    for (const Vec2& home : g.homes) {
        double d = vec_distance(p, home);
        if (d > EPSILON && d <= radius) neighbors++;
    }
    SaandSpatial s;
    s.home = saand_ratio(saand_nearest_anchor(g.anchors, p), g.max_core);
    s.spine = saand_ratio(std::abs(vec_dot(p, g.u)), g.max_spine);
    s.density = static_cast<double>(neighbors) / 4.0;
    return s;
}

inline std::pair<int, int> saand_cost_band(double production, double mean_production) {
    const double ratio = production / std::max(mean_production, EPSILON);
    if (ratio < 0.60) return {0, 8};
    if (ratio < 0.90) return {6, 16};
    if (ratio < 1.15) return {15, 28};
    if (ratio < 1.40) return {26, 44};
    return {40, 65};
}

inline double saand_roll_base(double production, double mean_production, PCG& rng) {
    auto [lo, hi] = saand_cost_band(production, mean_production);
    return static_cast<double>(saand_rand_int(lo, hi, rng));
}

inline double saand_max_cost(double production) {
    return std::min(COST_MAX, std::floor(production * 4.0 / 5.0));
}

inline double saand_v160_cost(double production, const SaandProfile& profile, const SaandSpatial& spatial,
                              double base, double jitter) {
    double scale = clamp_val(
        1.0 + profile.radial_weight * (spatial.home - 0.5) * 2.0 +
        profile.spine_weight * (0.5 - spatial.spine) * 2.0,
        0.60, 1.45);
    double adjust = 0.0;
    if (spatial.density > 1.20) adjust = profile.density_weight;
    else if (spatial.density < 0.80) adjust = -profile.density_weight;
    double tunnel = 0.0;
    if (production <= 40.0 && spatial.density >= 0.75) {
        tunnel = std::floor(profile.tunnel_bonus * 16.0);
    }
    double cost = std::floor(base * scale + adjust - tunnel + jitter);
    if (cost >= 16.0 && cost <= 18.0) cost = 19.0;
    else if (cost >= 32.0 && cost <= 34.0) cost = 35.0;
    else if (cost >= 49.0 && cost <= 52.0) cost = 53.0;
    return clamp_val(cost, COST_MIN, saand_max_cost(production));
}

inline std::pair<double, double> saand_spatial_modifier(const SaandProfile& profile, const SaandSpatial& spatial) {
    double scale = 1.0;
    switch (profile.lens) {
        case LENS_RADIAL: scale = 1.0 + profile.weight * (spatial.home - 0.5) * 2.0; break;
        case LENS_SPINE:  scale = 1.0 + profile.weight * (0.5 - spatial.spine) * 2.0; break;
        case LENS_HYBRID: scale = 1.0 + profile.radial_weight * (spatial.home - 0.5) * 2.0 +
                                        profile.spine_weight * (0.5 - spatial.spine) * 2.0; break;
        case LENS_FLANK:  scale = 1.0 + profile.weight * (spatial.flank - 0.5) * 2.0; break;
        default:          scale = 1.0 + profile.weight * (0.5 - spatial.core) * 2.0; break;
    }
    double adjust = 0.0;
    if (spatial.density > 1.20) adjust = profile.density_weight;
    else if (spatial.density < 0.80) adjust = -profile.density_weight;
    return {clamp_val(scale, 0.65, 1.35), adjust};
}

inline double saand_standard_cost(double production, double base, const SaandProfile& profile,
                                  const SaandSpatial& spatial, double jitter) {
    auto [scale, adjust] = saand_spatial_modifier(profile, spatial);
    return clamp_val(std::floor(base * scale + adjust + 0.5) + jitter, COST_MIN, saand_max_cost(production));
}

inline double saand_spatial_cost(const SaandDesign& design, double production, double mean_production,
                                 const SaandSpatial& spatial, PCG& rng) {
    double base = saand_roll_base(production, mean_production, rng);
    double jitter = 0.0;
    if (design.generator == GEN_V167) {
        jitter = static_cast<double>(saand_rand_int(-2, 2, rng));
    }
    return saand_standard_cost(production, base, design.profile, spatial, jitter);
}

inline double saand_legacy_cost(const SaandDesign& design, const SaandTier& tier,
                                double production, double home, PCG& rng) {
    double cost = 0.0;
    if (design.distance_change) {
        double lo = tier.cost_lo, hi = tier.cost_hi;
        if (design.generator == GEN_FRACTION) {
            lo = std::floor(production / 20.0);
            hi = std::floor(production * 2.0 / 3.0);
        }
        cost = std::floor(hi - home * (hi - lo) + 0.5);
    } else {
        cost = static_cast<double>(saand_rand_int(static_cast<int>(tier.cost_lo), static_cast<int>(tier.cost_hi), rng));
    }
    return clamp_val(cost, COST_MIN, COST_MAX);
}

inline double saand_profiled_cost(double cost, const SaandProfile& profile, const SaandSpatial& spatial) {
    auto [scale, adjust] = saand_spatial_modifier(profile, spatial);
    return clamp_val(std::floor(cost * scale + adjust + 0.5), COST_MIN, COST_MAX);
}

inline double saand_planet_cost(const SaandGeometry& g, const SaandDesign& design, const SaandTier& tier,
                                double production, double mean_production, Vec2 p,
                                const std::vector<PlanetSpec>& neutrals, double density_radius, PCG& rng) {
    if (design.generator == GEN_V160) {
        const auto spatial = saand_v160_spatial(g, p, neutrals, density_radius * V160_REACH);
        const double base = saand_roll_base(clamp_val(production, 15.0, 100.0), mean_production, rng);
        const double jitter = static_cast<double>(saand_rand_int(-2, 2, rng));
        return saand_v160_cost(production, design.profile, spatial, base, jitter);
    }
    if (design.core == CORE_3) {
        return saand_spatial_cost(design, production, mean_production,
                                  saand_spatial_data(g, p, neutrals, density_radius), rng);
    }
    double cost = saand_legacy_cost(design, tier, production, saand_home_ratio(g, p), rng);
    if (design.profiled) {
        cost = saand_profiled_cost(cost, design.profile, saand_spatial_data(g, p, neutrals, density_radius));
    }
    return cost;
}

inline SaandGambit saand_roll_gambit(PCG& rng) {
    if (rng.float64() < 0.5) {
        return {GAMBIT_DISCOUNT, static_cast<double>(saand_rand_int(70, 85, rng)), 0.0};
    }
    return {GAMBIT_PREMIUM, 0.0, static_cast<double>(saand_rand_int(10, 18, rng))};
}

inline std::pair<double, int> saand_gambit_cost(double standard, double production, const SaandGambit& gambit) {
    double actual = standard;
    if (gambit.kind == GAMBIT_DISCOUNT) {
        actual = std::floor(standard * gambit.percent / 100.0);
    } else if (gambit.kind == GAMBIT_PREMIUM) {
        actual = standard + gambit.premium;
    }
    actual = clamp_val(actual, COST_MIN, saand_max_cost(production));
    if (actual == standard) {
        return {standard, GAMBIT_NONE};
    }
    return {actual, gambit.kind};
}

inline std::pair<SaandQuality, std::string> saand_assess_quality(
    int category, const SaandGeometry& g, const std::vector<Vec2>& seeds,
    const std::vector<double>& productions, const std::vector<double>& costs, double near_home) {
    const double flank_offset = FLANK_OFFSET * g.scale;
    SaandQuality q;
    for (size_t i = 0; i < seeds.size(); ++i) {
        Vec2 p = seeds[i];
        double prod = productions[i];
        double cost = costs[i];
        bool near = saand_nearest_anchor(g.anchors, p) <= near_home;
        if (near && prod >= 35.0 && cost <= 50.0) q.near_options++;
        if (near && prod >= HIGH_PRODUCTION) q.high_accessible++;
        if (saand_balance(g, p) <= CONTESTED_BALANCE) {
            q.contested++;
            if (prod >= HIGH_PRODUCTION) q.contested_high++;
        }
        double lateral = vec_dot(p, g.n);
        if (lateral > flank_offset) q.flank_positive++;
        else if (lateral < -flank_offset) q.flank_negative++;
        if (near && prod >= GAMBIT_PRODUCTION && cost <= std::ceil(prod * 0.16)) {
            q.windfalls++;
        }
    }
    if (q.near_options < 2) return {q, "insufficient opening options"};
    if (q.contested < 1) return {q, "no central contest"};
    if (q.windfalls > 1) return {q, "too many economic windfalls"};
    switch (category) {
        case CAT_BALANCED:
            if (q.contested < 2 || q.flank_positive < 1 || q.flank_negative < 1) {
                return {q, "core lacks balanced positional variety"};
            }
            break;
        case CAT_PRODUCTION:
            if (q.high_accessible < 2) {
                return {q, "production has too few reachable investments"};
            }
            break;
        case CAT_PRESSURE:
            if (q.contested < 3 || q.contested_high < 1) {
                return {q, "pressure lacks significant central contest"};
            }
            break;
        case CAT_POSITION:
            if (q.flank_positive < 2 || q.flank_negative < 2) {
                return {q, "position lacks distinct flank options"};
            }
            break;
        default:
            break;
    }
    return {q, ""};
}

inline std::pair<SaandResult, bool> saand_attempt(
    const SaandGeometry& g, const SaandDesign& design, int pairs,
    const std::vector<PlanetSpec>& blocked, const std::vector<PlanetSpec>& extras,
    double spacing, double density_radius, double max_ships, int placement, PCG& rng) {
    std::vector<Vec2> seeds;
    std::vector<double> productions;
    std::vector<SaandTier> tiers;
    double mean_production = 0.0;
    bool placed = true;

    if (design.core == CORE_3) {
        productions = saand_roll_productions(pairs, rng);
        seeds = saand_loose_pairs(g, productions, rng);
        if (placement != PLACE_LOOSE) {
            auto [placed_seeds, ok] = saand_place_pairs(
                g, design.topology, design.layout, productions, blocked,
                spacing, placement == PLACE_RADIUS, rng);
            seeds = std::move(placed_seeds);
            placed = ok;
        }
        if (placed) {
            saand_tune_productions(design.category, g, seeds, productions, blocked);
            mean_production = saand_mean_production(productions, extras);
        }
    } else {
        auto nominal = saand_roll_legacy_productions(design.generator, pairs, rng);
        mean_production = saand_mean_production(nominal, extras);
        tiers.reserve(nominal.size());
        for (double prod : nominal) {
            tiers.push_back(saand_roll_tier(design.generator, prod, mean_production, rng));
        }
        int draws = LEGACY_DRAWS;
        if (placement == PLACE_RADIUS) draws = MAX_ATTEMPTS;
        else if (placement == PLACE_LOOSE) draws = 1;
        placed = saand_place_legacy(g, design.distance_change, tiers, nominal, blocked, draws,
                                    placement == PLACE_LOOSE, seeds, productions, rng);
    }
    if (!placed) return {SaandResult{}, false};

    std::vector<PlanetSpec> neutrals;
    neutrals.reserve(2 * pairs + extras.size());
    for (int i = 0; i < pairs; ++i) {
        neutrals.push_back(detail::make_neutral(seeds[i].x, seeds[i].y, productions[i], 0.0));
        neutrals.push_back(detail::make_neutral(-seeds[i].x, -seeds[i].y, productions[i], 0.0));
    }
    for (const auto& ex : extras) neutrals.push_back(ex);

    SaandResult result;
    std::vector<double> costs(pairs, 0.0);
    for (int i = 0; i < pairs; ++i) {
        double prod = productions[i];
        SaandTier tier{};
        if (design.core != CORE_3) tier = tiers[i];
        double cost = saand_planet_cost(g, design, tier, prod, mean_production, seeds[i],
                                        neutrals, density_radius, rng);
        if (design.generator == GEN_V167 && prod >= GAMBIT_PRODUCTION &&
            result.gambits < MAX_GAMBIT_PAIRS && rng.float64() < GAMBIT_CHANCE) {
            auto [new_cost, kind] = saand_gambit_cost(cost, prod, saand_roll_gambit(rng));
            cost = new_cost;
            if (kind != GAMBIT_NONE) result.gambits++;
        }
        costs[i] = std::min(cost, max_ships);
        neutrals[2 * i].ships = costs[i];
        neutrals[2 * i + 1].ships = costs[i];
    }
    for (size_t i = static_cast<size_t>(2 * pairs); i < neutrals.size(); ++i) {
        PlanetSpec& planet = neutrals[i];
        SaandTier tier{};
        if (design.core != CORE_3) tier = saand_roll_tier(design.generator, planet.production, mean_production, rng);
        double cost = saand_planet_cost(g, design, tier, planet.production, mean_production,
                                        {planet.x, planet.y}, neutrals, density_radius, rng);
        planet.ships = std::min(cost, max_ships);
    }
    result.neutrals = std::move(neutrals);
    double near_home = (design.core == CORE_3) ? (NEAR_HOME * g.scale) : (LEGACY_NEAR_HOME * g.width);
    auto [qual, failure] = saand_assess_quality(design.category, g, seeds, productions, costs, near_home);
    result.quality = qual;
    result.failure = std::move(failure);
    return {result, true};
}

inline SaandResult saand_build(
    const SaandGeometry& g, const SaandDesign& design, int pairs,
    const std::vector<PlanetSpec>& reserved, const std::vector<PlanetSpec>& extras,
    double spacing, double max_ships, bool settles, PCG& rng) {
    double density_radius = (design.core == CORE_3)
        ? std::max(DENSITY_RADIUS * g.scale, spacing * 1.55)
        : (LEGACY_DENSITY * g.width);
    std::vector<PlanetSpec> blocked = reserved;
    blocked.insert(blocked.end(), extras.begin(), extras.end());

    SaandResult fallback;
    bool placed_any = false;
    for (int attempt = 1; attempt <= MAP_ATTEMPTS; ++attempt) {
        auto [result, placed] = saand_attempt(g, design, pairs, blocked, extras, spacing,
                                              density_radius, max_ships, PLACE_LAYOUT, rng);
        if (!placed) {
            spacing *= 0.9;
            continue;
        }
        if (result.failure.empty()) {
            return result;
        }
        fallback = std::move(result);
        placed_any = true;
    }
    if (placed_any) return fallback;

    auto [res2, placed2] = saand_attempt(g, design, pairs, blocked, extras, 0.0, density_radius,
                                         max_ships, PLACE_RADIUS, rng);
    if (placed2) return res2;
    if (settles) {
        auto [res3, placed3] = saand_attempt(g, design, pairs, blocked, extras, 0.0, density_radius,
                                             max_ships, PLACE_LOOSE, rng);
        if (placed3) return res3;
    }
    throw std::runtime_error("saand could not place mirrored neutral pairs without overlap");
}

}  // namespace saand_detail

inline std::vector<PlanetSpec> g3_saand_map(
    double width, double height, int total_planets, const PresetConfig& preset,
    const std::vector<PlayerSpec>& players, PCG& rng, SaandRotation& rotation,
    int* out_core = nullptr, int* out_generator = nullptr) {
    auto design = saand_detail::saand_roll_design(rotation, rng);
    if (out_core) *out_core = design.core;
    if (out_generator) *out_generator = design.generator;

    auto homes = saand_detail::saand_homes(width, height, preset, players, design, rng);
    const int neutral_count = total_planets - static_cast<int>(homes.size());
    if (neutral_count < 0) {
        throw std::invalid_argument("saand maps require enough slots for every home");
    }

    std::vector<PlanetSpec> reserved;
    const double home_radius = g3_production_to_radius(preset.home_production);
    for (const auto& home : homes) {
        PlanetSpec r;
        r.x = home.position.x;
        r.y = home.position.y;
        r.radius = home_radius;
        reserved.push_back(r);
    }
    const double hill_r = saand_detail::saand_hill_radius(preset);
    if (hill_r > 0.0) {
        PlanetSpec hr;
        hr.x = 0.0;
        hr.y = 0.0;
        hr.radius = hill_r;
        reserved.push_back(hr);
    }

    std::vector<PlanetSpec> extras;
    if (neutral_count % 2 != 0) {
        auto [lo, hi] = saand_detail::saand_production_range(design.generator);
        double prod = static_cast<double>(saand_detail::saand_rand_int(static_cast<int>(lo), static_cast<int>(hi), rng));
        PlanetSpec singleton = detail::make_neutral(0.0, 0.0, prod, 0.0);
        if (hill_r > 0.0) {
            singleton = saand_detail::saand_random_neutral(width, height, prod, reserved, rng);
        } else if (!saand_detail::saand_can_place(singleton, reserved, width, height)) {
            throw std::runtime_error("saand centered neutral overlaps a home");
        }
        extras.push_back(singleton);
    }

    const int pairs = neutral_count / 2;
    auto geometry = saand_detail::saand_make_geometry(width, height, homes, preset.team_side_homes);
    const bool settles = !preset.skip_settle && !saand_keeps_authored_geometry(preset, static_cast<int>(players.size()));
    const double max_ships_cfg = preset.neutral_max_ships > 0.0
        ? preset.neutral_max_ships
        : g3_default_neutral_max_ships(preset);

    auto result = saand_detail::saand_build(
        geometry, design, pairs, reserved, extras,
        saand_detail::saand_min_spacing(design, pairs, neutral_count + static_cast<int>(reserved.size()), width, height),
        std::min(saand_detail::COST_MAX, max_ships_cfg), settles, rng);
    saand_detail::saand_advance_rotation(rotation, design);

    std::vector<PlanetSpec> out = std::move(result.neutrals);
    out.reserve(total_planets);
    for (const auto& home : homes) {
        out.push_back(detail::make_home_planet(home, preset, players));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Unified Map Generator (matches modes.vex Start())
// ---------------------------------------------------------------------------
struct GeneratedMap {
    Bounds bounds;
    std::vector<PlanetSpec> planets;
    int saand_core = -1;
    int saand_generator = -1;
};

inline GeneratedMap g3_generate_map(
    const PresetConfig& preset_in, uint64_t seed,
    SaandRotation* rotation = nullptr,
    const std::vector<PlayerSpec>* players_override = nullptr) {
    PresetConfig preset = preset_in;
    if (preset.margin_radius_factor == 0.0) {
        preset.margin_radius_factor = 0.5;
    }
    if (preset.neutral_max_ships <= 0.0) {
        preset.neutral_max_ships = g3_default_neutral_max_ships(preset);
    }
    if (preset.planets <= 0) {
        preset.planets = g3_default_planets(preset);
    }

    std::vector<PlayerSpec> players;
    if (players_override) {
        players = *players_override;
    } else {
        players.reserve(preset.players);
        for (int i = 0; i < preset.players; ++i) {
            int team = (preset.teams > 0) ? ((i % preset.teams) + 1) : (i + 1);
            players.push_back({i + 1, team});
        }
    }

    PCG rng(seed);
    // galcon.Reset() draws and discards one random number after seeding
    (void)rng.float64();

    SaandRotation local_rotation;
    SaandRotation& rot = rotation ? *rotation : local_rotation;

    const int home_count = g3_preset_home_count(preset);
    const int total_homes = static_cast<int>(players.size()) * home_count;
    const int total_planets = std::max(preset.planets, total_homes);
    Bounds centered_bounds = g3_calculate_bounds(total_planets, true);

    GeneratedMap result;
    if (preset.map_style == MapStyle::Classic) {
        result.planets = g3_classic_map(centered_bounds.w, centered_bounds.h, total_planets, preset, players, rng);
    } else if (preset.map_style == MapStyle::Saand) {
        result.planets = g3_saand_map(centered_bounds.w, centered_bounds.h, total_planets, preset, players, rng,
                                      rot, &result.saand_core, &result.saand_generator);
    } else {
        result.planets = g3_philgen3_map(centered_bounds.w, centered_bounds.h, total_planets, preset, players, rng);
    }

    if (!preset.skip_settle && !saand_keeps_authored_geometry(preset, static_cast<int>(players.size()))) {
        g3_settle(result.planets, centered_bounds, rng);
    }

    for (size_t i = 0; i < result.planets.size(); ++i) {
        result.planets[i].id = static_cast<int>(i + 1);
    }

    if (!preset.centered) {
        const double ox = centered_bounds.w / 2.0;
        const double oy = centered_bounds.h / 2.0;
        for (auto& p : result.planets) {
            p.x += ox;
            p.y += oy;
        }
        result.bounds = {0.0, 0.0, centered_bounds.w, centered_bounds.h};
    } else {
        result.bounds = centered_bounds;
    }

    return result;
}

// ---------------------------------------------------------------------------
// Delaunay Triangulation & Boundary Pruning (modes/delaunay*.vex + empires.vex)
// ---------------------------------------------------------------------------
struct DelaunayPoint {
    int id = 0;
    double x = 0.0;
    double y = 0.0;
};

struct DelaunayTriangle {
    int a = 0;
    int b = 0;
    int c = 0;
};

namespace delaunay_detail {

constexpr double MIN_BOUNDARY_ANGLE = 0.39269908169872414;  // pi / 8

struct MeshTriangle {
    int a = 0;
    int b = 0;
    int c = 0;
};

struct MeshEdge {
    int a = 0;
    int b = 0;
    int count = 0;
};

inline MeshEdge normalized_mesh_edge(int a, int b) {
    if (a > b) std::swap(a, b);
    return {a, b, 0};
}

inline void add_mesh_edge(std::vector<MeshEdge>& edges, int a, int b) {
    MeshEdge e = normalized_mesh_edge(a, b);
    for (auto& existing : edges) {
        if (existing.a == e.a && existing.b == e.b) {
            existing.count++;
            return;
        }
    }
    e.count = 1;
    edges.push_back(e);
}

inline int mesh_edge_count(const std::vector<MeshEdge>& edges, int a, int b) {
    MeshEdge e = normalized_mesh_edge(a, b);
    for (const auto& existing : edges) {
        if (existing.a == e.a && existing.b == e.b) return existing.count;
    }
    return 0;
}

inline bool circumcircle_contains(const std::vector<DelaunayPoint>& pts, const MeshTriangle& tri, const DelaunayPoint& p) {
    const auto& a = pts[tri.a];
    const auto& b = pts[tri.b];
    const auto& c = pts[tri.c];
    const double d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
    if (std::abs(d) < 1e-9) return false;
    const double aa = a.x * a.x + a.y * a.y;
    const double bb = b.x * b.x + b.y * b.y;
    const double cc = c.x * c.x + c.y * c.y;
    const double ux = (aa * (b.y - c.y) + bb * (c.y - a.y) + cc * (a.y - b.y)) / d;
    const double uy = (aa * (c.x - b.x) + bb * (a.x - c.x) + cc * (b.x - a.x)) / d;
    const double r2 = (ux - a.x) * (ux - a.x) + (uy - a.y) * (uy - a.y);
    const double dist2 = (ux - p.x) * (ux - p.x) + (uy - p.y) * (uy - p.y);
    return dist2 <= r2 + std::max(1.0, r2) * 1e-9;
}

inline std::vector<MeshTriangle> insert_point(const std::vector<DelaunayPoint>& pts,
                                              const std::vector<MeshTriangle>& triangles, int point_n) {
    std::vector<uint8_t> bad(triangles.size(), 0);
    std::vector<MeshEdge> boundary;
    for (size_t i = 0; i < triangles.size(); ++i) {
        const auto& tri = triangles[i];
        if (!circumcircle_contains(pts, tri, pts[point_n])) continue;
        bad[i] = 1;
        add_mesh_edge(boundary, tri.a, tri.b);
        add_mesh_edge(boundary, tri.b, tri.c);
        add_mesh_edge(boundary, tri.c, tri.a);
    }
    std::vector<MeshTriangle> kept;
    kept.reserve(triangles.size() + boundary.size());
    for (size_t i = 0; i < triangles.size(); ++i) {
        if (!bad[i]) kept.push_back(triangles[i]);
    }
    for (const auto& edge : boundary) {
        if (edge.count == 1) {
            kept.push_back({edge.a, edge.b, point_n});
        }
    }
    return kept;
}

inline bool tri_contains_point(const MeshTriangle& tri, int point_n) {
    return tri.a == point_n || tri.b == point_n || tri.c == point_n;
}

inline double vertex_angle(const DelaunayPoint& a, const DelaunayPoint& b, const DelaunayPoint& c) {
    const double ax = a.x - b.x, ay = a.y - b.y;
    const double cx = c.x - b.x, cy = c.y - b.y;
    const double lengths = std::sqrt(ax * ax + ay * ay) * std::sqrt(cx * cx + cy * cy);
    if (lengths < 1e-9) return 0.0;
    return std::acos(clamp_val((ax * cx + ay * cy) / lengths, -1.0, 1.0));
}

inline double tri_min_angle(const std::vector<DelaunayPoint>& pts, const MeshTriangle& tri) {
    const auto& a = pts[tri.a];
    const auto& b = pts[tri.b];
    const auto& c = pts[tri.c];
    return std::min(vertex_angle(b, a, c), std::min(vertex_angle(a, b, c), vertex_angle(a, c, b)));
}

inline std::vector<MeshTriangle> prune_boundary(const std::vector<DelaunayPoint>& pts,
                                                std::vector<MeshTriangle> triangles) {
    const int n_pts = static_cast<int>(pts.size());
    while (true) {
        std::vector<MeshEdge> edges;
        edges.reserve(triangles.size() * 3);
        for (const auto& tri : triangles) {
            add_mesh_edge(edges, tri.a, tri.b);
            add_mesh_edge(edges, tri.b, tri.c);
            add_mesh_edge(edges, tri.c, tri.a);
        }
        const int n_tri = static_cast<int>(triangles.size());
        std::vector<uint8_t> remove(n_tri, 0);
        int remove_count = 0;
        for (int i = 0; i < n_tri; ++i) {
            const auto& tri = triangles[i];
            bool boundary = mesh_edge_count(edges, tri.a, tri.b) == 1 ||
                            mesh_edge_count(edges, tri.b, tri.c) == 1 ||
                            mesh_edge_count(edges, tri.c, tri.a) == 1;
            if (boundary && tri_min_angle(pts, tri) < MIN_BOUNDARY_ANGLE) {
                remove[i] = 1;
                remove_count++;
            }
        }
        for (int point_n = 0; point_n < n_pts; ++point_n) {
            int total = 0;
            int rem_pt = 0;
            for (int i = 0; i < n_tri; ++i) {
                if (tri_contains_point(triangles[i], point_n)) {
                    total++;
                    if (remove[i]) rem_pt++;
                }
            }
            if (total == 0 || rem_pt < total) continue;
            for (int i = 0; i < n_tri; ++i) {
                if (remove[i] && tri_contains_point(triangles[i], point_n)) {
                    remove[i] = 0;
                    remove_count--;
                    break;
                }
            }
        }
        if (remove_count == 0) return triangles;
        std::vector<MeshTriangle> kept;
        kept.reserve(n_tri - remove_count);
        for (int i = 0; i < n_tri; ++i) {
            if (!remove[i]) kept.push_back(triangles[i]);
        }
        triangles = std::move(kept);
    }
}

inline std::vector<DelaunayPoint> normalized_points(const std::vector<DelaunayPoint>& input) {
    std::vector<DelaunayPoint> ordered = input;
    std::sort(ordered.begin(), ordered.end(), [](const DelaunayPoint& a, const DelaunayPoint& b) {
        if (a.id != b.id) return a.id < b.id;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    });
    std::vector<DelaunayPoint> pts;
    pts.reserve(ordered.size());
    for (const auto& cand : ordered) {
        if (cand.id == 0) continue;
        bool dup = false;
        for (const auto& p : pts) {
            if (p.id == cand.id || (p.x == cand.x && p.y == cand.y)) {
                dup = true;
                break;
            }
        }
        if (!dup) pts.push_back(cand);
    }
    return pts;
}

inline DelaunayTriangle normalized_output_triangle(int a, int b, int c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return {a, b, c};
}

}  // namespace delaunay_detail

inline std::vector<DelaunayTriangle> g3_delaunay_triangulate(const std::vector<DelaunayPoint>& input) {
    auto points = delaunay_detail::normalized_points(input);
    const int count = static_cast<int>(points.size());
    if (count < 3) return {};

    double min_x = points[0].x, max_x = points[0].x;
    double min_y = points[0].y, max_y = points[0].y;
    for (const auto& pt : points) {
        min_x = std::min(min_x, pt.x);
        max_x = std::max(max_x, pt.x);
        min_y = std::min(min_y, pt.y);
        max_y = std::max(max_y, pt.y);
    }
    double span = std::max(max_x - min_x, max_y - min_y);
    if (span < 1.0) span = 1.0;
    const double mid_x = (min_x + max_x) / 2.0;
    const double mid_y = (min_y + max_y) / 2.0;

    std::vector<DelaunayPoint> mesh_points = points;
    mesh_points.push_back({0, mid_x - 20.0 * span, mid_y - span});
    mesh_points.push_back({0, mid_x, mid_y + 20.0 * span});
    mesh_points.push_back({0, mid_x + 20.0 * span, mid_y - span});

    std::vector<delaunay_detail::MeshTriangle> triangles = {{count, count + 1, count + 2}};
    for (int point_n = 0; point_n < count; ++point_n) {
        triangles = delaunay_detail::insert_point(mesh_points, triangles, point_n);
    }
    std::vector<delaunay_detail::MeshTriangle> finite;
    for (const auto& tri : triangles) {
        if (tri.a < count && tri.b < count && tri.c < count) {
            finite.push_back(tri);
        }
    }
    finite = delaunay_detail::prune_boundary(points, std::move(finite));

    std::vector<DelaunayTriangle> out;
    out.reserve(finite.size());
    for (const auto& tri : finite) {
        out.push_back(delaunay_detail::normalized_output_triangle(
            points[tri.a].id, points[tri.b].id, points[tri.c].id));
    }
    std::sort(out.begin(), out.end(), [](const DelaunayTriangle& a, const DelaunayTriangle& b) {
        if (a.a != b.a) return a.a < b.a;
        if (a.b != b.b) return a.b < b.b;
        return a.c < b.c;
    });
    return out;
}

inline double g3_empires_triangle_area(double ax, double ay, double bx, double by, double cx, double cy) {
    return std::abs(ax * (by - cy) + bx * (cy - ay) + cx * (ay - by)) / 2.0;
}

}  // namespace g3_mapgen
