#pragma once
// Standalone C++17 observation builder for Waffle's Galcon Transformer bots:
//   - TF=38, GF=10 (im5_ctl, im7_ctl): arrival horizons + Dijkstra fleet reach
//   - TF=73, GF=21 (av1_s5, expand1): + growCols 81-point grid + Track() lost-planet
//   - TF=73, GF=33 (ce1b, nore1b): + 12 globals (ground/inflight, bbox, dmaxP, rates, clock) + fleetsByRelevance
//
// Exact port of `galcon_nn_mod/nn/nnbot.vex` and `galcon_bot_arena/bots/wafflenn/bot.py`.
// Zero external dependencies.

#include "wafflenn_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace wafflenn {

struct PlanetInput {
    int32_t id;
    double x;
    double y;
    double ships;
    double prod;
    double radius; // <= 0 => compute from prod & model.g3r
    int32_t owner; // 0 = neutral, 1/2 = player
};

struct FleetInput {
    int32_t id;
    double x;
    double y;
    double ships;
    int32_t owner;
    int32_t target_id;
    double radius;
};

struct OrderOut {
    int32_t kind;    // 1 = SendOrder, 2 = RedirOrder
    int32_t src_id;  // planet id (kind=1) or fleet id (kind=2)
    int32_t dst_id;  // destination planet id
    int32_t percent; // 5..100 for SendOrder, 0 for RedirOrder
};

struct Observation {
    int P = 0;
    int F = 0;
    std::vector<int32_t> planet_ids;
    std::vector<int32_t> fleet_ids;
    std::vector<float> tok;
    std::vector<int32_t> ftgt;
    std::vector<uint8_t> selok;
    std::vector<float> glob;
};

class Observer {
public:
    static constexpr double kMapW = 480.0;
    static constexpr double kMapH = 320.0;
    static constexpr double kUnitR = 6.0;
    static constexpr double kShapeK = 1.75;
    static constexpr double kHop = 0.25;
    static constexpr double kPrate = 0.02;
    static constexpr int kMaxP = 200;
    static constexpr int kMaxF = 64;
    static constexpr int kNGrid = 81;

    // Persistent match state (mirror latch + lost-planet tracker)
    bool has_mirror_ = false;
    bool mirror_ = false;
    double track_t_ = -1.0;
    std::unordered_map<int32_t, int32_t> track_owner_;
    bool track_lost_ = false;

    void reset() {
        has_mirror_ = false;
        mirror_ = false;
        track_t_ = -1.0;
        track_owner_.clear();
        track_lost_ = false;
    }

    static inline double planet_radius(double prod, int g3r) {
        if (g3r == 1) return 8.0 + prod * 0.16;
        return (prod + 70.0) * 12.0 / 85.0;
    }

    static inline double landed_by(double h, double e0, double e1) {
        if (e1 - e0 < 1e-3) return (h >= e0) ? 1.0 : 0.0;
        double v = (h - e0) / (e1 - e0);
        return std::min(1.0, std::max(0.0, v));
    }

    static inline int grid_at(double d) {
        int k = static_cast<int>(std::ceil(d / 0.25 - 1e-5));
        return (k < 0) ? 0 : k;
    }

    static inline float clamp3(double v) {
        double x = v / 100.0;
        if (x < -3.0) x = -3.0;
        if (x > 3.0) x = 3.0;
        return static_cast<float>(x);
    }

    static inline double reach_add(double s, double to, double ta, double ca, double b) {
        if (to <= b) return s;
        if (ta <= b) return std::max(0.0, s - ca);
        return 0.0;
    }

    bool track_lost_planet(const std::vector<PlanetInput>& sorted_planets, int32_t player, double match_t) {
        if (match_t <= 1e-6 || track_t_ < 0.0 || match_t < track_t_ - 0.5) {
            track_owner_.clear();
            for (const auto& p : sorted_planets) {
                track_owner_[p.id] = p.owner;
            }
            track_lost_ = false;
            track_t_ = match_t;
            return false;
        }
        track_t_ = match_t;
        for (const auto& p : sorted_planets) {
            auto it = track_owner_.find(p.id);
            if (it != track_owner_.end() && it->second == player && p.owner != player) {
                track_lost_ = true;
            }
            track_owner_[p.id] = p.owner;
        }
        return track_lost_;
    }

    static std::vector<uint8_t> fleets_by_relevance(
        int P, int nf,
        const std::vector<double>& px, const std::vector<double>& py,
        const std::vector<double>& p_rad, const std::vector<int>& p_rel,
        const std::vector<double>& f_x, const std::vector<double>& f_y,
        const std::vector<double>& f_ships, const std::vector<int>& f_mine
    ) {
        std::vector<double> sc(static_cast<size_t>(nf), 0.0);
        for (int q = 0; q < nf; ++q) {
            double best = 1e9;
            int opp_rel = f_mine[q] ? 1 : 0;
            for (int i = 0; i < P; ++i) {
                if (p_rel[i] != opp_rel) continue;
                double d = std::hypot(px[i] - f_x[q], py[i] - f_y[q]) - p_rad[i];
                if (d < 0.0) d = 0.0;
                if (d < best) best = d;
            }
            if (best > 1e8) best = 0.0;
            sc[q] = f_ships[q] / (40.0 + best);
        }
        std::vector<uint8_t> keep(static_cast<size_t>(nf), 0);
        for (int k = 0; k < kMaxF; ++k) {
            int b = -1;
            for (int q = 0; q < nf; ++q) {
                if (!keep[q] && (b < 0 || sc[q] > sc[b])) b = q;
            }
            if (b < 0) break;
            keep[b] = 1;
        }
        return keep;
    }

    Observation observe(
        const Model& model,
        const PlanetInput* planets_in, int n_planets,
        const FleetInput* fleets_in, int n_fleets,
        double width, double height, double speed, double match_t,
        int32_t player, bool allow_redirect,
        int mirror_override = -1, // -1 = auto, 0 = false, 1 = true
        bool locked = false,
        int fleet_rel_override = -1, // -1 = auto (gf >= 33), 0 = false, 1 = true
        double rate_me = 1.0,
        double rate_other = 1.0,
        double clock_limit = 0.0
    ) {
        Observation obs;
        (void)height;
        std::vector<PlanetInput> pl(planets_in, planets_in + n_planets);
        std::sort(pl.begin(), pl.end(), [](const PlanetInput& a, const PlanetInput& b) { return a.id < b.id; });
        if (static_cast<int>(pl.size()) > kMaxP) pl.resize(kMaxP);
        const int P = static_cast<int>(pl.size());
        obs.P = P;
        obs.planet_ids.resize(P);

        std::unordered_map<int32_t, int> slot_of;
        slot_of.reserve(static_cast<size_t>(P) * 2);
        std::vector<double> px(P), py(P), p_ships(P), p_prod(P), p_rad(P);
        std::vector<int> p_rel(P); // 0=mine, 1=enemy, 2=neutral
        for (int i = 0; i < P; ++i) {
            obs.planet_ids[i] = pl[i].id;
            slot_of[pl[i].id] = i;
            px[i] = pl[i].x;
            py[i] = pl[i].y;
            p_ships[i] = pl[i].ships;
            p_prod[i] = pl[i].prod;
            p_rad[i] = (pl[i].radius > 0.0) ? pl[i].radius : planet_radius(pl[i].prod, model.g3r);
            if (pl[i].owner == player) p_rel[i] = 0;
            else if (pl[i].owner == 0) p_rel[i] = 2;
            else p_rel[i] = 1;
        }

        // Mirror latch (matches WaffleNNBot._get_mirror)
        bool mirror = false;
        if (mirror_override >= 0) {
            mirror = (mirror_override != 0);
        } else {
            if (match_t <= 1e-6 || !has_mirror_) {
                double best_prod = -1.0, home_x = 0.0;
                for (int i = 0; i < P; ++i) {
                    if (p_rel[i] == 0 && p_prod[i] > best_prod) {
                        best_prod = p_prod[i];
                        home_x = px[i];
                    }
                }
                mirror_ = (best_prod >= 0.0) && (home_x > 0.5 * width);
                has_mirror_ = true;
            }
            mirror = mirror_;
        }
        auto ex_x = [&](double x) -> double { return mirror ? (width - x) : x; };

        // Sort fleets by id
        std::vector<FleetInput> fl_sorted(fleets_in, fleets_in + n_fleets);
        std::sort(fl_sorted.begin(), fl_sorted.end(), [](const FleetInput& a, const FleetInput& b) { return a.id < b.id; });

        std::vector<int32_t> f_id;
        std::vector<int> f_mine, f_tgt;
        std::vector<double> f_ships, f_x, f_y, f_d, f_r;
        f_id.reserve(n_fleets);
        for (const auto& f : fl_sorted) {
            auto it = slot_of.find(f.target_id);
            if (it == slot_of.end()) continue;
            int ti = it->second;
            double d = std::hypot(px[ti] - f.x, py[ti] - f.y) - p_rad[ti] - kUnitR;
            if (d < 0.0) d = 0.0;
            f_id.push_back(f.id);
            f_mine.push_back(f.owner == player ? 1 : 0);
            f_tgt.push_back(ti);
            f_ships.push_back(f.ships);
            f_x.push_back(f.x);
            f_y.push_back(f.y);
            f_d.push_back(d);
            f_r.push_back(f.radius);
        }
        const int nf = static_cast<int>(f_id.size());

        std::vector<double> inc0(P, 0.0), inc1(P, 0.0);
        std::vector<double> eta0(P, 1e9), eta1(P, 1e9);
        std::vector<double> arr(static_cast<size_t>(P) * 6, 0.0);
        std::vector<double> f_e0(nf), f_e1(nf), f_eta(nf);
        static constexpr double kHorizons[3] = {1.0, 3.0, 8.0};

        double my_ships = 0.0, en_ships = 0.0, my_prod = 0.0, en_prod = 0.0, my_n = 0.0, en_n = 0.0;
        for (int k = 0; k < nf; ++k) {
            f_e0[k] = std::max(0.0, f_d[k] - kShapeK * f_r[k]) / speed;
            f_e1[k] = std::max(0.0, f_d[k] + kShapeK * f_r[k]) / speed;
            f_eta[k] = f_d[k] / speed;
            int ti = f_tgt[k];
            int side = f_mine[k] ? 0 : 3;
            for (int h = 0; h < 3; ++h) {
                arr[static_cast<size_t>(ti) * 6 + side + h] += f_ships[k] * landed_by(kHorizons[h], f_e0[k], f_e1[k]);
            }
            if (f_mine[k]) {
                inc0[ti] += f_ships[k];
                if (f_eta[k] < eta0[ti]) eta0[ti] = f_eta[k];
                my_ships += f_ships[k];
            } else {
                inc1[ti] += f_ships[k];
                if (f_eta[k] < eta1[ti]) eta1[ti] = f_eta[k];
                en_ships += f_ships[k];
            }
        }
        bool any_neut = false;
        double gnd0 = 0.0, gnd1 = 0.0;
        for (int i = 0; i < P; ++i) {
            if (p_rel[i] == 0) {
                my_ships += p_ships[i];
                gnd0 += p_ships[i];
                my_prod += p_prod[i];
                my_n += 1.0;
            } else if (p_rel[i] == 1) {
                en_ships += p_ships[i];
                gnd1 += p_ships[i];
                en_prod += p_prod[i];
                en_n += 1.0;
            } else {
                any_neut = true;
            }
        }

        // Fleet slots: own first, then enemy, each by item id (or top kMaxF by relevance)
        bool use_rel = (fleet_rel_override < 0) ? (model.gf >= 33) : (fleet_rel_override != 0);
        bool by_rel = use_rel && nf > kMaxF;
        std::vector<uint8_t> keep_f;
        if (by_rel) {
            keep_f = fleets_by_relevance(P, nf, px, py, p_rad, p_rel, f_x, f_y, f_ships, f_mine);
        }
        std::vector<int> pick;
        pick.reserve(kMaxF);
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < nf; ++k) {
                if ((pass == 0) != (f_mine[k] != 0)) continue;
                if (by_rel && !keep_f[k]) continue;
                if (static_cast<int>(pick.size()) < kMaxF) pick.push_back(k);
            }
        }
        const int F = static_cast<int>(pick.size());
        obs.F = F;
        obs.fleet_ids.resize(F);

        // Pairwise planet distances + nearest own/enemy + max pairwise distance
        std::vector<double> p_dist(static_cast<size_t>(P) * P, 0.0);
        std::vector<double> dmy(P, 1e9), den(P, 1e9);
        double dmax_p = 0.0;
        for (int i = 0; i < P; ++i) {
            for (int j = i + 1; j < P; ++j) {
                double d = std::hypot(px[j] - px[i], py[j] - py[i]);
                if (d > dmax_p) dmax_p = d;
                p_dist[static_cast<size_t>(i) * P + j] = d;
                p_dist[static_cast<size_t>(j) * P + i] = d;
                if (p_rel[j] == 0 && d < dmy[i]) dmy[i] = d;
                else if (p_rel[j] == 1 && d < den[i]) den[i] = d;
                if (p_rel[i] == 0 && d < dmy[j]) dmy[j] = d;
                else if (p_rel[i] == 1 && d < den[j]) den[j] = d;
            }
        }

        const int TF = model.tf;
        const int tn = P + F;
        obs.tok.assign(static_cast<size_t>(tn) * TF, 0.0f);
        obs.ftgt.assign(tn, -1);
        obs.selok.assign(tn, 0);

        for (int i = 0; i < P; ++i) {
            bool mine = (p_rel[i] == 0);
            bool enemy = (p_rel[i] == 1);
            bool neut = (p_rel[i] == 2);
            double bal = (mine ? p_ships[i] : -p_ships[i]) + inc0[i] - inc1[i];
            float* row = obs.tok.data() + static_cast<size_t>(i) * TF;
            row[0] = 1.0f;
            if (mine) row[2] = 1.0f;
            if (enemy) row[3] = 1.0f;
            if (neut) row[4] = 1.0f;
            row[5] = static_cast<float>(ex_x(px[i]) / kMapW);
            row[6] = static_cast<float>(py[i] / kMapH);
            row[7] = static_cast<float>(p_prod[i] / 100.0);
            row[8] = static_cast<float>(p_ships[i] / 100.0);
            row[9] = static_cast<float>(std::log1p(std::max(0.0, p_ships[i])) / 5.0);
            row[10] = static_cast<float>(p_rad[i] / 30.0);
            row[11] = static_cast<float>(inc0[i] / 100.0);
            row[12] = static_cast<float>(inc1[i] / 100.0);
            row[13] = static_cast<float>(std::min(eta0[i], 20.0) / 20.0);
            row[14] = static_cast<float>(std::min(eta1[i], 20.0) / 20.0);
            row[15] = static_cast<float>(bal / 100.0);
            row[16] = static_cast<float>(std::min(dmy[i], kMapW) / kMapW);
            row[17] = static_cast<float>(std::min(den[i], kMapW) / kMapW);
            if (TF >= 32) {
                for (int h = 0; h < 6; ++h) {
                    row[24 + h] = static_cast<float>(arr[static_cast<size_t>(i) * 6 + h] / 100.0);
                }
            }
            if (TF >= 73) {
                if (mine && p_ships[i] >= 1.0 && std::floor(p_ships[i] + 0.5) > 0.0) obs.selok[i] = 1;
            } else {
                if (mine && std::floor(p_ships[i] + 0.5) > 0.0) obs.selok[i] = 1;
            }
        }

        for (int k = 0; k < F; ++k) {
            int f = pick[k];
            obs.fleet_ids[k] = f_id[f];
            int ti = f_tgt[f];
            obs.ftgt[P + k] = ti;
            float* row = obs.tok.data() + static_cast<size_t>(P + k) * TF;
            row[1] = 1.0f;
            if (f_mine[f]) {
                row[2] = 1.0f;
                if (allow_redirect) obs.selok[P + k] = 1;
            } else {
                row[3] = 1.0f;
            }
            row[5] = static_cast<float>(ex_x(f_x[f]) / kMapW);
            row[6] = static_cast<float>(f_y[f] / kMapH);
            row[8] = static_cast<float>(f_ships[f] / 100.0);
            row[9] = static_cast<float>(std::log1p(std::max(0.0, f_ships[f])) / 5.0);
            row[18] = static_cast<float>(ex_x(px[ti]) / kMapW);
            row[19] = static_cast<float>(py[ti] / kMapH);
            row[20] = static_cast<float>(std::min(f_eta[f], 20.0) / 20.0);
            if (p_rel[ti] == 0) row[21] = 1.0f;
            else if (p_rel[ti] == 1) row[21] = -1.0f;
            row[22] = static_cast<float>(p_ships[ti] / 100.0);
            if (TF >= 32) {
                row[23] = static_cast<float>(f_r[f] / 30.0);
                row[30] = static_cast<float>(std::min(f_e0[f], 20.0) / 20.0);
                row[31] = static_cast<float>(std::min(f_e1[f], 20.0) / 20.0);
            }
        }

        // Gap matrices for TF >= 38 (reach) and TF >= 73 (growCols)
        std::vector<double> G, FG;
        bool need_gaps = (TF >= 38 && F > 0) || (TF >= 73);
        if (need_gaps) {
            G.assign(static_cast<size_t>(P) * P, 0.0);
            for (int a = 0; a < P; ++a) {
                for (int b = a + 1; b < P; ++b) {
                    double g = std::max(0.0, p_dist[static_cast<size_t>(a) * P + b] - p_rad[a] - p_rad[b]) / speed;
                    G[static_cast<size_t>(a) * P + b] = g;
                    G[static_cast<size_t>(b) * P + a] = g;
                }
            }
            FG.assign(static_cast<size_t>(nf) * P, 0.0);
            for (int q = 0; q < nf; ++q) {
                for (int u = 0; u < P; ++u) {
                    double d = std::hypot(px[u] - f_x[q], py[u] - f_y[q]) - p_rad[u] - kUnitR;
                    FG[static_cast<size_t>(q) * P + u] = std::max(0.0, d) / speed;
                }
            }
        }

        // Fleet reachability columns 32..37 (TF >= 38)
        if (TF >= 38 && F > 0) {
            std::vector<int> unique_tgts;
            std::vector<int> t_at(P, -1);
            for (int k = 0; k < F; ++k) {
                int j = f_tgt[pick[k]];
                if (t_at[j] < 0) {
                    t_at[j] = static_cast<int>(unique_tgts.size());
                    unique_tgts.push_back(j);
                }
            }
            const int nT = static_cast<int>(unique_tgts.size());
            std::vector<double> TO(static_cast<size_t>(2 * nT) * P);
            std::vector<double> TA(static_cast<size_t>(nT) * P);
            std::vector<double> CA(static_cast<size_t>(2 * nT) * P);
            std::vector<double> QTO(static_cast<size_t>(nT) * nf);
            std::vector<double> QTA(static_cast<size_t>(nT) * nf);
            std::vector<double> QCA(static_cast<size_t>(nT) * nf);

            for (int c = 0; c < nT; ++c) {
                int j = unique_tgts[c];
                dij_own(P, G, p_rel, j, 0, TO.data() + static_cast<size_t>(c) * P);
                dij_own(P, G, p_rel, j, 1, TO.data() + static_cast<size_t>(nT + c) * P);
                dij_any(
                    P, G, p_rel, p_ships, j,
                    TA.data() + static_cast<size_t>(c) * P,
                    CA.data() + static_cast<size_t>(c) * P,
                    CA.data() + static_cast<size_t>(nT + c) * P
                );
                for (int q = 0; q < nf; ++q) {
                    int sd = f_mine[q] ? 0 : 1;
                    const double* to_row = TO.data() + static_cast<size_t>(sd * nT + c) * P;
                    const double* ta_row = TA.data() + static_cast<size_t>(c) * P;
                    const double* ca_row = CA.data() + static_cast<size_t>(sd * nT + c) * P;
                    double to_v = 1e9, ta_v = 1e9, ca_v = 0.0;
                    for (int u = 0; u < P; ++u) {
                        double gap = FG[static_cast<size_t>(q) * P + u];
                        bool own = (p_rel[u] == sd);
                        double hop = (u == j) ? 0.0 : kHop;
                        if (u == j || own) {
                            double v = gap + hop + to_row[u];
                            if (v < to_v) to_v = v;
                        }
                        double tt = gap + hop + ta_row[u];
                        if (tt < ta_v) {
                            ta_v = tt;
                            ca_v = ca_row[u] + ((u != j && !own) ? p_ships[u] : 0.0);
                        }
                    }
                    QTO[static_cast<size_t>(c) * nf + q] = to_v;
                    QTA[static_cast<size_t>(c) * nf + q] = ta_v;
                    QCA[static_cast<size_t>(c) * nf + q] = ca_v;
                }
            }

            for (int k = 0; k < F; ++k) {
                int f = pick[k];
                int j = f_tgt[f];
                int c = t_at[j];
                double b0 = f_e0[f], b1 = f_eta[f], b2 = f_e1[f];
                float* row = obs.tok.data() + static_cast<size_t>(P + k) * TF;
                for (int sd = 0; sd < 2; ++sd) {
                    const double* to_row = TO.data() + static_cast<size_t>(sd * nT + c) * P;
                    const double* ta_row = TA.data() + static_cast<size_t>(c) * P;
                    const double* ca_row = CA.data() + static_cast<size_t>(sd * nT + c) * P;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    for (int i = 0; i < P; ++i) {
                        if (i == j || p_rel[i] != sd) continue;
                        double s = p_ships[i];
                        r0 += reach_add(s, to_row[i], ta_row[i], ca_row[i], b0);
                        r1 += reach_add(s, to_row[i], ta_row[i], ca_row[i], b1);
                        r2 += reach_add(s, to_row[i], ta_row[i], ca_row[i], b2);
                    }
                    for (int q = 0; q < nf; ++q) {
                        if (q == f) continue;
                        int qsd = f_mine[q] ? 0 : 1;
                        if (qsd != sd) continue;
                        double s = f_ships[q];
                        double qto = QTO[static_cast<size_t>(c) * nf + q];
                        double qta = QTA[static_cast<size_t>(c) * nf + q];
                        double qca = QCA[static_cast<size_t>(c) * nf + q];
                        r0 += reach_add(s, qto, qta, qca, b0);
                        r1 += reach_add(s, qto, qta, qca, b1);
                        r2 += reach_add(s, qto, qta, qca, b2);
                    }
                    row[32 + sd * 3 + 0] = static_cast<float>(r0 / 100.0);
                    row[32 + sd * 3 + 1] = static_cast<float>(r1 / 100.0);
                    row[32 + sd * 3 + 2] = static_cast<float>(r2 / 100.0);
                }
            }
        }

        // Growth / capture grid columns 47..72 + 21/33 globals (TF >= 73, av1_s5 / expand1 / ce1b / nore1b)
        if (TF >= 73) {
            bool lost_planet = track_lost_planet(pl, player, match_t);
            int ng = std::max(21, model.gf);
            obs.glob.assign(static_cast<size_t>(ng), 0.0f);
            if (ng >= 33) {
                double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
                for (int i = 0; i < P; ++i) {
                    if (px[i] < x0) x0 = px[i];
                    if (px[i] > x1) x1 = px[i];
                    if (py[i] < y0) y0 = py[i];
                    if (py[i] > y1) y1 = py[i];
                }
                obs.glob[21] = static_cast<float>(gnd0 / 500.0);
                obs.glob[22] = static_cast<float>(gnd1 / 500.0);
                obs.glob[23] = static_cast<float>((my_ships - gnd0) / (my_ships + 1.0));
                obs.glob[24] = static_cast<float>((en_ships - gnd1) / (en_ships + 1.0));
                if (P > 0) {
                    obs.glob[25] = static_cast<float>((x1 - x0) / kMapW);
                    obs.glob[26] = static_cast<float>((y1 - y0) / kMapH);
                    obs.glob[27] = static_cast<float>(dmax_p / kMapW);
                }
                obs.glob[28] = static_cast<float>(std::log2(std::max(1.0, rate_me)) / 3.0);
                obs.glob[29] = static_cast<float>(std::log2(std::max(1.0, rate_other)) / 3.0);
                if (clock_limit > 0.0) {
                    double rem = std::max(0.0, clock_limit - match_t);
                    obs.glob[30] = 1.0f;
                    obs.glob[31] = static_cast<float>(std::min(rem, 180.0) / 180.0);
                    obs.glob[32] = static_cast<float>(std::min(rem, 30.0) / 30.0);
                }
            }
            compute_grow_cols(
                P, nf, TF, G, FG, p_rel, p_ships, p_prod,
                inc0, inc1, eta0, eta1, f_ships, f_mine, f_tgt,
                obs.tok, obs.glob
            );
            float lock_v = 0.0f;
            if (any_neut) {
                if (locked) {
                    if (my_ships > en_ships) lock_v = 1.0f;
                } else if (!lost_planet) {
                    lock_v = 1.0f;
                }
            }
            obs.glob[18] = lock_v;
        } else {
            obs.glob.assign(10, 0.0f);
        }

        obs.glob[0] = static_cast<float>(match_t / 300.0);
        obs.glob[1] = static_cast<float>(my_ships / 500.0);
        obs.glob[2] = static_cast<float>(en_ships / 500.0);
        obs.glob[3] = static_cast<float>(my_prod / 500.0);
        obs.glob[4] = static_cast<float>(en_prod / 500.0);
        obs.glob[5] = static_cast<float>(my_n / 20.0);
        obs.glob[6] = static_cast<float>(en_n / 20.0);
        obs.glob[7] = static_cast<float>((my_ships + 1.0) / (my_ships + en_ships + 2.0));
        obs.glob[8] = static_cast<float>((my_prod + 1.0) / (my_prod + en_prod + 2.0));
        obs.glob[9] = static_cast<float>(static_cast<double>(F) / static_cast<double>(kMaxF));
        return obs;
    }

    std::vector<OrderOut> act(
        const Model& model,
        const PlanetInput* planets_in, int n_planets,
        const FleetInput* fleets_in, int n_fleets,
        double width, double height, double speed, double match_t,
        int32_t player, bool allow_redirect,
        bool margin_hold = true,
        bool locked = false,
        bool no_own = false
    ) {
        bool has_own = false;
        for (int i = 0; i < n_planets; ++i) {
            if (planets_in[i].owner == player) { has_own = true; break; }
        }
        if (!has_own) return {};

        Observation obs = observe(
            model, planets_in, n_planets, fleets_in, n_fleets,
            width, height, speed, match_t, player, allow_redirect, -1, locked
        );
        if (obs.P <= 0) return {};

        ForwardResult res = model.forward(
            obs.P, obs.F, obs.tok.data(), obs.ftgt.data(), obs.selok.data(), obs.glob.data(),
            margin_hold, locked, no_own
        );
        if (res.target_slot < 0) return {};

        std::unordered_map<int32_t, const PlanetInput*> pmap;
        pmap.reserve(static_cast<size_t>(n_planets) * 2);
        for (int i = 0; i < n_planets; ++i) pmap[planets_in[i].id] = &planets_in[i];
        std::unordered_map<int32_t, const FleetInput*> fmap;
        fmap.reserve(static_cast<size_t>(n_fleets) * 2 + 1);
        for (int i = 0; i < n_fleets; ++i) fmap[fleets_in[i].id] = &fleets_in[i];

        int32_t tn = obs.planet_ids[res.target_slot];
        if (no_own) {
            auto it_t = pmap.find(tn);
            if (it_t != pmap.end() && it_t->second->owner == player) return {};
        }
        int32_t pct = res.percent;
        std::vector<OrderOut> orders;

        for (int i = 0; i < obs.P; ++i) {
            if (!res.selected[i]) continue;
            int32_t pn = obs.planet_ids[i];
            if (pn == tn) continue;
            auto it = pmap.find(pn);
            if (it == pmap.end() || it->second->owner != player) continue;
            if (std::floor(it->second->ships * static_cast<double>(pct) / 100.0 + 0.5) <= 0.0) continue;
            orders.push_back({1, pn, tn, pct});
        }
        if (allow_redirect) {
            for (int k = 0; k < obs.F; ++k) {
                if (!res.selected[obs.P + k]) continue;
                int32_t fn = obs.fleet_ids[k];
                auto it = fmap.find(fn);
                if (it != fmap.end() && it->second->owner == player && it->second->target_id != tn) {
                    orders.push_back({2, fn, tn, 0});
                }
            }
        }
        return orders;
    }

private:
    static void dij_own(
        int P, const std::vector<double>& G, const std::vector<int>& rel,
        int target, int side, double* out_t
    ) {
        std::vector<uint8_t> done(P, 0);
        for (int i = 0; i < P; ++i) out_t[i] = 1e9;
        out_t[target] = 0.0;
        for (int step = 0; step < P; ++step) {
            int u = -1;
            double best = 1e8;
            for (int i = 0; i < P; ++i) {
                if (!done[i] && out_t[i] < best) { best = out_t[i]; u = i; }
            }
            if (u < 0) break;
            done[u] = 1;
            if (u != target && rel[u] != side) continue;
            double hop = (u == target) ? 0.0 : kHop;
            for (int v = 0; v < P; ++v) {
                if (done[v]) continue;
                double cand = best + hop + G[static_cast<size_t>(v) * P + u];
                if (cand < out_t[v]) out_t[v] = cand;
            }
        }
    }

    static void dij_any(
        int P, const std::vector<double>& G, const std::vector<int>& rel,
        const std::vector<double>& p_ships, int target,
        double* out_ta, double* out_c0, double* out_c1
    ) {
        std::vector<uint8_t> done(P, 0);
        for (int i = 0; i < P; ++i) {
            out_ta[i] = 1e9;
            out_c0[i] = 0.0;
            out_c1[i] = 0.0;
        }
        out_ta[target] = 0.0;
        for (int step = 0; step < P; ++step) {
            int u = -1;
            double best = 1e8;
            for (int i = 0; i < P; ++i) {
                if (!done[i] && out_ta[i] < best) { best = out_ta[i]; u = i; }
            }
            if (u < 0) break;
            done[u] = 1;
            double hop = (u == target) ? 0.0 : kHop;
            double add0 = (u != target && rel[u] != 0) ? p_ships[u] : 0.0;
            double add1 = (u != target && rel[u] != 1) ? p_ships[u] : 0.0;
            for (int v = 0; v < P; ++v) {
                if (done[v]) continue;
                double cand = best + hop + G[static_cast<size_t>(v) * P + u];
                if (cand < out_ta[v]) {
                    out_ta[v] = cand;
                    out_c0[v] = out_c0[u] + add0;
                    out_c1[v] = out_c1[u] + add1;
                }
            }
        }
    }

    // Matches nnbot.vex:gridScan / bot.py:_grid_scan exactly
    static void grid_scan(const std::vector<double>& X, int P, std::vector<double>& cnt, std::vector<double>& mx) {
        cnt.assign(P, 0.0);
        mx.assign(P, 0.0);
        for (int i = 0; i < P; ++i) {
            const double* row = X.data() + static_cast<size_t>(i) * kNGrid;
            double rm = row[0];
            double c = (rm < 0.5) ? 1.0 : 0.0;
            for (int k = 1; k < kNGrid; ++k) {
                if (row[k] > rm) rm = row[k];
                if (rm < 0.5) c += 1.0;
            }
            cnt[i] = c;
            mx[i] = rm;
        }
    }

    // Exact port of nnbot.vex:growCols / bot.py:_grow_cols (cols 47..72 + globals 13..17, 19..20)
    static void compute_grow_cols(
        int P, int nf, int TF,
        const std::vector<double>& G,
        const std::vector<double>& FG,
        const std::vector<int>& rel,
        const std::vector<double>& p_ships,
        const std::vector<double>& p_prod,
        const std::vector<double>& inc0,
        const std::vector<double>& inc1,
        const std::vector<double>& eta0,
        const std::vector<double>& eta1,
        const std::vector<double>& f_ships,
        const std::vector<int>& f_mine,
        const std::vector<int>& f_tgt,
        std::vector<float>& tok,
        std::vector<float>& glob
    ) {
        double inf0 = 0.0, inf1 = 0.0;
        for (int q = 0; q < nf; ++q) {
            if (f_mine[q]) inf0 += f_ships[q];
            else inf1 += f_ships[q];
        }

        double neut_prod = 0.0, neut_mine = 0.0, neut_theirs = 0.0;

        // --- 47 payback, 48/49 capture times, 50 race, 51/52 garrisons within 10s
        std::vector<int> idx_o;
        idx_o.reserve(P);
        for (int i = 0; i < P; ++i) {
            bool mine = (rel[i] == 0);
            bool enemy = (rel[i] == 1);
            bool neut = (rel[i] == 2);
            double vis = p_ships[i];
            float* row = tok.data() + static_cast<size_t>(i) * TF;
            if (!mine) {
                double denom = std::max(p_prod[i] * kPrate, 0.001);
                row[47] = static_cast<float>(std::min(vis / denom, 60.0) / 60.0);
            }
            double cap0 = 20.0, cap1 = 20.0, near0 = 0.0, near1 = 0.0;
            for (int sd = 0; sd < 2; ++sd) {
                bool owns = (sd == 0) ? mine : enemy;
                double inc_s = (sd == 0) ? inc0[i] : inc1[i];
                double inc_o = (sd == 0) ? inc1[i] : inc0[i];
                double eta_s = (sd == 0) ? eta0[i] : eta1[i];
                double need;
                if (owns) {
                    need = -vis + inc_o - inc_s;
                } else {
                    need = vis + 1.0 - inc_s;
                    if (!neut) need += inc_o;
                }

                idx_o.clear();
                double near = 0.0;
                for (int j = 0; j < P; ++j) {
                    if (j != i && rel[j] == sd) {
                        idx_o.push_back(j);
                        if (G[static_cast<size_t>(j) * P + i] <= 10.0) near += p_ships[j];
                    }
                }
                double cp = 20.0;
                if (need <= 0.0) {
                    cp = owns ? 0.0 : std::min(eta_s, 20.0);
                } else if (!idx_o.empty()) {
                    std::sort(idx_o.begin(), idx_o.end(), [&](int a, int b) {
                        double da = G[static_cast<size_t>(a) * P + i];
                        double db = G[static_cast<size_t>(b) * P + i];
                        if (da != db) return da < db;
                        return p_ships[a] < p_ships[b];
                    });
                    double acc = 0.0;
                    for (int j : idx_o) {
                        acc += p_ships[j];
                        if (acc >= need) {
                            cp = std::min(G[static_cast<size_t>(j) * P + i], 20.0);
                            break;
                        }
                    }
                }
                if (sd == 0) { cap0 = cp; near0 = near; }
                else { cap1 = cp; near1 = near; }
            }
            row[48] = static_cast<float>(cap0 / 20.0);
            row[49] = static_cast<float>(cap1 / 20.0);
            row[50] = static_cast<float>((cap1 - cap0) / 20.0);
            row[51] = static_cast<float>(near1 / 100.0);
            row[52] = static_cast<float>(near0 / 100.0);
            if (neut) {
                neut_prod += p_prod[i];
                if (cap0 < cap1) neut_mine += p_prod[i];
                if (cap1 < cap0) neut_theirs += p_prod[i];
            }
        }

        // --- 53..72: production-aware reinforcement over 0..20s 0.25s grid
        const size_t n81 = static_cast<size_t>(P) * kNGrid;
        std::vector<double> J0(n81, 0.0), J1(n81, 0.0);
        std::vector<double> S0(n81, 0.0), S1(n81, 0.0);
        std::vector<double> L0(n81, 0.0), L1(n81, 0.0);
        std::vector<double> lsl0(P, 0.0), lsl1(P, 0.0), Nv(P, 0.0);
        std::vector<int> kn0(P, kNGrid - 1), kn1(P, kNGrid - 1);

        std::vector<double> p_gr(P);
        for (int i = 0; i < P; ++i) {
            p_gr[i] = p_prod[i] * kPrate;
            size_t b = static_cast<size_t>(i) * kNGrid;
            if (rel[i] == 0) {
                J0[b] = p_ships[i];
                S0[b] = p_gr[i];
                L0[b] = p_ships[i];
                lsl0[i] = p_gr[i];
            } else if (rel[i] == 1) {
                J1[b] = p_ships[i];
                S1[b] = p_gr[i];
                L1[b] = p_ships[i];
                lsl1[i] = p_gr[i];
            } else {
                Nv[i] = p_ships[i];
            }
        }

        for (int i = 0; i < P; ++i) {
            double dm0 = 1e9, dm1 = 1e9;
            size_t b = static_cast<size_t>(i) * kNGrid;
            for (int j = 0; j < P; ++j) {
                if (j == i) continue;
                double d = G[static_cast<size_t>(j) * P + i];
                if (rel[j] == 0) {
                    if (d < dm0) dm0 = d;
                    int k = grid_at(d);
                    if (k < kNGrid) {
                        J0[b + k] += p_ships[j] - p_gr[j] * d;
                        S0[b + k] += p_gr[j];
                    }
                } else if (rel[j] == 1) {
                    if (d < dm1) dm1 = d;
                    int k = grid_at(d);
                    if (k < kNGrid) {
                        J1[b + k] += p_ships[j] - p_gr[j] * d;
                        S1[b + k] += p_gr[j];
                    }
                }
            }
            if (dm0 < 20.0) kn0[i] = std::min(grid_at(dm0), kNGrid - 1);
            if (dm1 < 20.0) kn1[i] = std::min(grid_at(dm1), kNGrid - 1);
        }

        for (int q = 0; q < nf; ++q) {
            double sh = f_ships[q];
            int ft = f_tgt[q];
            for (int i = 0; i < P; ++i) {
                int k = grid_at(FG[static_cast<size_t>(q) * P + i]);
                if (k < kNGrid) {
                    if (f_mine[q]) J0[static_cast<size_t>(i) * kNGrid + k] += sh;
                    else J1[static_cast<size_t>(i) * kNGrid + k] += sh;
                }
            }
            int kft = grid_at(FG[static_cast<size_t>(q) * P + ft]);
            if (kft < kNGrid) {
                if (f_mine[q]) L0[static_cast<size_t>(ft) * kNGrid + kft] += sh;
                else L1[static_cast<size_t>(ft) * kNGrid + kft] += sh;
            }
        }

        std::vector<double> AV0(n81), AV1(n81), LO0(n81), LO1(n81);
        std::vector<double> D0(n81), D1(n81), F0(n81), F1(n81);
        for (int i = 0; i < P; ++i) {
            double cj0 = 0.0, cs0 = 0.0, cj1 = 0.0, cs1 = 0.0, cl0 = 0.0, cl1 = 0.0;
            size_t b = static_cast<size_t>(i) * kNGrid;
            for (int k = 0; k < kNGrid; ++k) {
                double t = static_cast<double>(k) * 0.25;
                cj0 += J0[b + k]; cs0 += S0[b + k];
                cj1 += J1[b + k]; cs1 += S1[b + k];
                cl0 += L0[b + k]; cl1 += L1[b + k];
                double a0 = cj0 + cs0 * t;
                double a1 = cj1 + cs1 * t;
                double lo0 = cl0 + lsl0[i] * t;
                double lo1 = cl1 + lsl1[i] * t;
                AV0[b + k] = a0;
                AV1[b + k] = a1;
                LO0[b + k] = lo0;
                LO1[b + k] = lo1;
                D0[b + k] = a0 - a1 - Nv[i];
                D1[b + k] = a1 - a0 - Nv[i];
                F0[b + k] = a0 - Nv[i] - lo1;
                F1[b + k] = a1 - Nv[i] - lo0;
            }
        }

        std::vector<double> capc0, best0, capc1, best1, frec0, peak0, frec1, peak1;
        grid_scan(D0, P, capc0, best0);
        grid_scan(D1, P, capc1, best1);
        grid_scan(F0, P, frec0, peak0);
        grid_scan(F1, P, frec1, peak1);

        double thr0 = 0.0, thr1 = 0.0;
        for (int i = 0; i < P; ++i) {
            size_t b = static_cast<size_t>(i) * kNGrid;
            float* row = tok.data() + static_cast<size_t>(i) * TF;
            row[53] = static_cast<float>(AV0[b + 8] / 100.0);
            row[54] = static_cast<float>(AV0[b + 16] / 100.0);
            row[55] = static_cast<float>(AV0[b + 32] / 100.0);
            row[56] = static_cast<float>(AV0[b + 64] / 100.0);
            row[57] = static_cast<float>(AV1[b + 8] / 100.0);
            row[58] = static_cast<float>(AV1[b + 16] / 100.0);
            row[59] = static_cast<float>(AV1[b + 32] / 100.0);
            row[60] = static_cast<float>(AV1[b + 64] / 100.0);

            row[65] = static_cast<float>(AV0[b + kn0[i]] / 100.0);
            row[66] = static_cast<float>(AV1[b + kn0[i]] / 100.0);
            row[67] = static_cast<float>(AV0[b + kn1[i]] / 100.0);
            row[68] = static_cast<float>(AV1[b + kn1[i]] / 100.0);

            if (rel[i] != 0) {
                row[61] = static_cast<float>(std::min(capc0[i], static_cast<double>(kNGrid - 1)) * 0.25 / 20.0);
                row[63] = static_cast<float>(std::min(frec0[i], static_cast<double>(kNGrid - 1)) * 0.25 / 20.0);
                row[71] = clamp3(peak0[i]);
            }
            if (rel[i] != 1) {
                row[62] = static_cast<float>(std::min(capc1[i], static_cast<double>(kNGrid - 1)) * 0.25 / 20.0);
                row[64] = static_cast<float>(std::min(frec1[i], static_cast<double>(kNGrid - 1)) * 0.25 / 20.0);
                row[72] = clamp3(peak1[i]);
            }
            row[69] = clamp3(best0[i]);
            row[70] = clamp3(best1[i]);

            if (rel[i] == 1 && peak0[i] > 0.0) thr0 += std::min(peak0[i], 300.0);
            if (rel[i] == 0 && peak1[i] > 0.0) thr1 += std::min(peak1[i], 300.0);
        }

        glob[13] = static_cast<float>(inf0 / 500.0);
        glob[14] = static_cast<float>(inf1 / 500.0);
        glob[15] = static_cast<float>(neut_prod / 500.0);
        glob[16] = static_cast<float>(neut_mine / 500.0);
        glob[17] = static_cast<float>(neut_theirs / 500.0);
        glob[19] = static_cast<float>(thr0 / 500.0);
        glob[20] = static_cast<float>(thr1 / 500.0);
    }
};

} // namespace wafflenn
