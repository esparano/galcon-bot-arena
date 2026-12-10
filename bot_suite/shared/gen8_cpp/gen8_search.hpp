#pragma once
// Standalone C++17 implementation of AClaybrook's Gen 8.5 Lean v3 Search v3_clean
// (`AClaybrook/galcon@099e192`, `GalconGen8SearchAgent`).
//
// Exact port of `galcon/gen8_model.py:GalconGen8SearchAgent`:
//   - Opening-aware 1-ply lookahead (H=10 open / H=8 mid, heur_horizon=24, val_weight=0.88/0.95)
//   - Top-K AR continuations + HOLD + disjoint combo + tick-0 multi-neutral split
//   - Opponent reply modeling + high-confidence skip (0.94)
//   - Active 2-ply reactive override verification (ply2_step=3, ply2_horizon=6, margins 0.035/0.025)

#include "gen8_core.hpp"
#include "gen8_sim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gen8 {

using OrderKey = std::vector<std::tuple<int32_t, int32_t, int32_t, int32_t>>;

static inline OrderKey orders_canonical_key(const std::vector<OrderOut>& orders) {
    OrderKey key;
    key.reserve(orders.size());
    for (const auto& o : orders) {
        if (o.kind == 1) key.emplace_back(0, o.src_id, o.dst_id, o.percent);
        else if (o.kind == 2) key.emplace_back(1, o.src_id, o.dst_id, 0);
    }
    std::sort(key.begin(), key.end());
    return key;
}

static inline std::vector<OrderOut> combine_disjoint_orders(
    const std::vector<OrderOut>& primary,
    const std::vector<OrderOut>& secondary
) {
    std::unordered_set<int32_t> used_pl, used_fl;
    for (const auto& o : primary) {
        if (o.kind == 1) used_pl.insert(o.src_id);
        else if (o.kind == 2) used_fl.insert(o.src_id);
    }
    std::vector<OrderOut> out = primary;
    for (const auto& o : secondary) {
        if (o.kind == 1 && used_pl.find(o.src_id) == used_pl.end()) {
            out.push_back(o);
            used_pl.insert(o.src_id);
        } else if (o.kind == 2 && used_fl.find(o.src_id) == used_fl.end()) {
            out.push_back(o);
            used_fl.insert(o.src_id);
        }
    }
    return out;
}

static inline std::vector<OrderOut> make_tick0_split_candidate(
    const PlanetInput* planets, int n_planets,
    const FleetInput* fleets, int n_fleets,
    double speed_in, double match_t, int player
) {
    if (match_t >= 6.0) return {};
    int home_idx = -1;
    double best_ships = -1.0;
    for (int i = 0; i < n_planets; ++i) {
        if (planets[i].owner == player && planets[i].ships >= 25.0 && planets[i].ships > best_ships) {
            best_ships = planets[i].ships;
            home_idx = i;
        }
    }
    if (home_idx < 0) return {};
    const PlanetInput& home = planets[home_idx];
    double speed = std::max(1.0, speed_in);

    std::unordered_map<int32_t, double> inc_my;
    for (int i = 0; i < n_fleets; ++i) {
        if (fleets[i].owner == player) inc_my[fleets[i].target_id] += fleets[i].ships;
    }
    struct Cand { double roi; int idx; double need; };
    std::vector<Cand> cands;
    for (int i = 0; i < n_planets; ++i) {
        if (planets[i].owner != 0) continue;
        double inc = 0.0;
        auto it = inc_my.find(planets[i].id);
        if (it != inc_my.end()) inc = it->second;
        double need = planets[i].ships - inc + 2.0;
        if (need <= 0.5 || need > home.ships * 0.70) continue;
        double dist = std::hypot(planets[i].x - home.x, planets[i].y - home.y);
        double eta = std::max(0.0, dist - planets[i].radius - home.radius) / speed;
        if (eta > 8.5) continue;
        double roi = (planets[i].prod + 12.0) / (need + 5.0 * eta + 6.0);
        cands.push_back({roi, i, need});
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.roi > b.roi; });
    std::vector<OrderOut> orders;
    double rem = home.ships;
    int lim = std::min(3, static_cast<int>(cands.size()));
    for (int k = 0; k < lim; ++k) {
        double need = cands[k].need;
        if (rem < need + 8.0) continue;
        int pct = std::max(5, std::min(95, static_cast<int>(std::llround((need / std::max(1.0, rem)) * 20.0)) * 5));
        double sent = std::floor(rem * static_cast<double>(pct) / 100.0 + 0.5);
        if (sent >= need * 0.85 && rem - sent >= 4.0) {
            orders.push_back({1, home.id, planets[cands[k].idx].id, pct});
            rem -= sent;
        }
    }
    return (orders.size() >= 2) ? orders : std::vector<OrderOut>{};
}

class SearchAgent : public PureAgent {
public:
    double search_start_t = 2.0;
    int top_k = 3;
    int max_candidates = 6;
    int rollout_horizon_open = 10;
    int rollout_horizon_mid = 8;
    int heur_horizon = 24;
    double val_weight = 0.95;
    double val_weight_open = 0.88;
    float wdl_temp = 1.0f;
    double prior_weight = 0.025;
    double conf_skip_prob = 0.94;
    bool enable_opp_reply = true;
    bool enable_2ply_tiebreak = true;
    double override_margin_1ply = 0.035;
    double override_margin_2ply = 0.025;
    int ply2_step = 3;
    int ply2_horizon = 6;

    double eval_leaf(
        const Model& model,
        const RolloutSim& sim,
        int player,
        bool mx,
        bool my,
        double vw
    ) const {
        if (sim.done) {
            return (sim.winner == player) ? 2.0 : ((sim.winner == 0) ? 0.0 : -2.0);
        }
        double heur = sim.eval_heuristic(player, heur_horizon);
        std::vector<FleetInput> fl_in;
        sim.to_fleet_inputs(fl_in);
        EncodedState enc = extract_gen7_state(
            sim.planets.data(), static_cast<int>(sim.planets.size()),
            fl_in.data(), static_cast<int>(fl_in.size()),
            sim.width, sim.height, sim.fleet_speed,
            sim.tick, sim.tick_dt, sim.max_ticks,
            player, sim.allow_redirect, mx, my,
            kMaxFleets // _eval_candidates_batch uses fixed mf = GEN8_MAX_FLEETS = 64
        );
        AugmentedState aug = augment_gen8(enc);
        std::vector<float> h_cls, h_ent;
        model.encode(aug, h_cls, h_ent);
        float v = model.decode_value_only(h_cls.data(), h_ent.data(), enc.T, wdl_temp);
        return vw * static_cast<double>(v) + (1.0 - vw) * heur;
    }

    std::vector<OrderOut> act_search(
        const Model& model,
        const PlanetInput* planets, int n_planets,
        const FleetInput* fleets, int n_fleets,
        const int32_t* fl_unit_counts,
        const SimUnitInput* units_flat,
        double width, double height, double speed,
        int tick, double tick_dt, int max_ticks,
        int player, bool allow_redirect, int next_fleet_id = 0
    ) {
        double match_t = static_cast<double>(tick) * tick_dt;
        if (match_t < search_start_t) {
            return PureAgent::act(model, planets, n_planets, fleets, n_fleets,
                                  width, height, speed, tick, tick_dt, max_ticks,
                                  player, allow_redirect);
        }

        bool alive = false;
        for (int i = 0; i < n_planets; ++i) if (planets[i].owner == player) { alive = true; break; }
        if (!alive) {
            for (int i = 0; i < n_fleets; ++i) if (fleets[i].owner == player) { alive = true; break; }
        }
        if (!alive) return {};

        bool mx = false, my = false;
        get_mirror(planets, n_planets, width, height, tick, player, mx, my);
        EncodedState enc = extract_gen7_state(
            planets, n_planets, fleets, n_fleets,
            width, height, speed, tick, tick_dt, max_ticks,
            player, allow_redirect, mx, my
        );
        const int P = enc.P;
        bool any_lt = false;
        for (int i = 0; i < P; ++i) if (enc.legal_targets[i]) { any_lt = true; break; }
        if (P == 0 || !any_lt) return {};

        const int opp_player = (player == 1) ? 2 : 1;
        const int k_max = (match_t < model.opening_swap_t) ? opening_k_max : midgame_k_max;

        AugmentedState aug = augment_gen8(enc);
        std::vector<float> h_cls, h_ent;
        model.encode(aug, h_cls, h_ent);

        DecodeARResult ar_dec = decode_ar_suborders(model, enc, aug, h_cls, h_ent, k_max);
        std::vector<OrderOut> ar_orders = ar_dec.suborders.empty()
            ? std::vector<OrderOut>{}
            : decode_suborders_to_orders(enc, ar_dec.suborders, fleets, n_fleets);

        // High-confidence early skip
        if (conf_skip_prob < 1.0) {
            double p_act0 = static_cast<double>(sigmoid_f(ar_dec.first_gate_logit));
            if (ar_orders.empty() && (1.0 - p_act0) >= conf_skip_prob) {
                return {};
            }
            if (!ar_orders.empty() && match_t >= model.opening_swap_t && p_act0 >= conf_skip_prob) {
                float tmax = -1e30f;
                for (int i = 0; i < P; ++i) if (ar_dec.first_tgt_logits[i] > tmax) tmax = ar_dec.first_tgt_logits[i];
                double z = 0.0;
                for (int i = 0; i < P; ++i) z += std::exp(static_cast<double>(ar_dec.first_tgt_logits[i] - tmax));
                double top1_tp = 1.0 / z;
                if (p_act0 * top1_tp >= conf_skip_prob) return ar_orders;
            }
        }

        // Relative priors anchored at ar_orders = 0.0
        double act0_lp = static_cast<double>(logsigmoid_f(ar_dec.first_gate_logit));
        double hold_lp = static_cast<double>(logsigmoid_f(-ar_dec.first_gate_logit));
        float tmax = -1e30f;
        for (int i = 0; i < P; ++i) if (ar_dec.first_tgt_logits[i] > tmax) tmax = ar_dec.first_tgt_logits[i];
        double lse = 0.0;
        for (int i = 0; i < P; ++i) lse += std::exp(static_cast<double>(ar_dec.first_tgt_logits[i] - tmax));
        double log_z = static_cast<double>(tmax) + std::log(lse);
        std::vector<double> tgt0_logp(P);
        double max_tgt0_lp = -1e30;
        for (int i = 0; i < P; ++i) {
            tgt0_logp[i] = static_cast<double>(ar_dec.first_tgt_logits[i]) - log_z;
            if (tgt0_logp[i] > max_tgt0_lp) max_tgt0_lp = tgt0_logp[i];
        }
        int ar_tgt0 = ar_dec.suborders.empty() ? -1 : ar_dec.suborders[0].tgt_slot;
        double ar_tgt0_lp = (ar_tgt0 >= 0) ? tgt0_logp[ar_tgt0] : max_tgt0_lp;

        struct CandEntry { std::vector<OrderOut> orders; double rel_lp; };
        std::map<OrderKey, CandEntry> cands_by_key;
        auto add_cand = [&](const std::vector<OrderOut>& ords, double rel_lp) {
            OrderKey key = orders_canonical_key(ords);
            double rc = std::max(-1.5, std::min(0.0, rel_lp));
            auto it = cands_by_key.find(key);
            if (it == cands_by_key.end() || rc > it->second.rel_lp) {
                cands_by_key[key] = {ords, rc};
            }
        };

        OrderKey ar_key = orders_canonical_key(ar_orders);
        OrderKey hold_key = orders_canonical_key({});
        add_cand(ar_orders, 0.0);
        add_cand({}, ar_orders.empty() ? 0.0 : std::min(0.0, hold_lp - act0_lp));

        // Top-K alternative first targets
        std::vector<int> p_idx(P);
        std::iota(p_idx.begin(), p_idx.end(), 0);
        int top_k_n = std::min(top_k, P);
        std::partial_sort(p_idx.begin(), p_idx.begin() + top_k_n, p_idx.end(), [&](int a, int b) {
            if (ar_dec.first_tgt_logits[a] != ar_dec.first_tgt_logits[b])
                return ar_dec.first_tgt_logits[a] > ar_dec.first_tgt_logits[b];
            return a < b;
        });

        std::vector<CandEntry> alt_list;
        for (int ki = 0; ki < top_k_n; ++ki) {
            int t_idx = p_idx[ki];
            if (!enc.legal_targets[t_idx]) continue;
            DecodeARResult s_alt = decode_ar_suborders(model, enc, aug, h_cls, h_ent, k_max, t_idx);
            auto o_alt = decode_suborders_to_orders(enc, s_alt.suborders, fleets, n_fleets);
            if (!o_alt.empty()) {
                double rel_t = !ar_orders.empty()
                    ? (tgt0_logp[t_idx] - ar_tgt0_lp)
                    : ((act0_lp - hold_lp) + (tgt0_logp[t_idx] - ar_tgt0_lp));
                rel_t = std::min(-0.05, rel_t);
                add_cand(o_alt, rel_t);
                alt_list.push_back({o_alt, rel_t});
            }
        }
        if (alt_list.size() >= 2) {
            auto comp = combine_disjoint_orders(alt_list[0].orders, alt_list[1].orders);
            if (comp.size() > alt_list[0].orders.size()) {
                add_cand(comp, std::max(alt_list[0].rel_lp, alt_list[1].rel_lp) - 0.12);
            }
        }
        auto t0_split = make_tick0_split_candidate(planets, n_planets, fleets, n_fleets, speed, match_t, player);
        if (!t0_split.empty()) add_cand(t0_split, -0.20);

        // Pin ar_orders (slot 0) and HOLD, then top remaining up to max_candidates
        std::vector<CandEntry> ordered;
        ordered.push_back(cands_by_key[ar_key]);
        if (hold_key != ar_key) ordered.push_back(cands_by_key[hold_key]);
        std::vector<CandEntry> rest;
        for (const auto& kv : cands_by_key) {
            if (kv.first == ar_key || kv.first == hold_key) continue;
            rest.push_back(kv.second);
        }
        std::stable_sort(rest.begin(), rest.end(), [](const CandEntry& a, const CandEntry& b) {
            return a.rel_lp > b.rel_lp;
        });
        for (const auto& r : rest) {
            if (static_cast<int>(ordered.size()) >= max_candidates) break;
            ordered.push_back(r);
        }
        if (ordered.size() <= 1) return ar_orders;

        // Decode opponent reply at root
        std::vector<OrderOut> opp_orders;
        if (enable_opp_reply) {
            bool opp_alive = false;
            for (int i = 0; i < n_planets; ++i) if (planets[i].owner == opp_player) { opp_alive = true; break; }
            if (!opp_alive) {
                for (int i = 0; i < n_fleets; ++i) if (fleets[i].owner == opp_player) { opp_alive = true; break; }
            }
            if (opp_alive) {
                bool omx = false, omy = false;
                get_mirror(planets, n_planets, width, height, tick, opp_player, omx, omy);
                EncodedState opp_enc = extract_gen7_state(
                    planets, n_planets, fleets, n_fleets,
                    width, height, speed, tick, tick_dt, max_ticks,
                    opp_player, allow_redirect, omx, omy
                );
                bool o_lt = false;
                for (int i = 0; i < opp_enc.P; ++i) if (opp_enc.legal_targets[i]) { o_lt = true; break; }
                if (opp_enc.P > 0 && o_lt) {
                    AugmentedState opp_aug = augment_gen8(opp_enc);
                    std::vector<float> ohc, ohe;
                    model.encode(opp_aug, ohc, ohe);
                    DecodeARResult opp_dec = decode_ar_suborders(model, opp_enc, opp_aug, ohc, ohe, k_max);
                    if (!opp_dec.suborders.empty()) {
                        opp_orders = decode_suborders_to_orders(opp_enc, opp_dec.suborders, fleets, n_fleets);
                    }
                }
            }
        }

        // Build root rollout simulator
        RolloutSim root_sim;
        root_sim.init_from_inputs(
            planets, n_planets, fleets, n_fleets,
            fl_unit_counts, units_flat,
            width, height, speed, tick, tick_dt, max_ticks, allow_redirect, next_fleet_id
        );

        const int horizon = (match_t < model.opening_swap_t) ? rollout_horizon_open : rollout_horizon_mid;
        const double vw = (match_t < kOpeningSwapT) ? val_weight_open : val_weight;
        const int C = static_cast<int>(ordered.size());
        std::vector<double> val_by_ci(C, 0.0);
        std::vector<double> s_by_ci(C, 0.0);

        for (int ci = 0; ci < C; ++ci) {
            RolloutSim wsim = root_sim;
            // Apply player 1 then player 2 deterministically (matching sim_core.cpp)
            if (player == 1) {
                wsim.apply_orders(1, ordered[ci].orders);
                wsim.apply_orders(2, opp_orders);
            } else {
                wsim.apply_orders(1, opp_orders);
                wsim.apply_orders(2, ordered[ci].orders);
            }
            for (int step = 0; step < horizon && !wsim.done; ++step) {
                wsim.step_one_tick();
            }
            val_by_ci[ci] = eval_leaf(model, wsim, player, mx, my, vw);
            s_by_ci[ci] = val_by_ci[ci] + prior_weight * ordered[ci].rel_lp;
        }

        int best_ci = 0;
        double best_sc = s_by_ci[0];
        for (int ci = 1; ci < C; ++ci) {
            if (s_by_ci[ci] > best_sc) {
                best_sc = s_by_ci[ci];
                best_ci = ci;
            }
        }
        if (best_ci == 0 || (best_sc - s_by_ci[0]) < override_margin_1ply) {
            return ar_orders;
        }

        // Active 2-ply reactive override verification
        if (enable_2ply_tiebreak && match_t >= 2.0) {
            int pair_cis[2] = {0, best_ci};
            double v2[2] = {val_by_ci[0], val_by_ci[best_ci]};
            for (int pi = 0; pi < 2; ++pi) {
                int ci = pair_cis[pi];
                RolloutSim wsim = root_sim;
                if (player == 1) {
                    wsim.apply_orders(1, ordered[ci].orders);
                    wsim.apply_orders(2, opp_orders);
                } else {
                    wsim.apply_orders(1, opp_orders);
                    wsim.apply_orders(2, ordered[ci].orders);
                }
                for (int step = 0; step < ply2_step && !wsim.done; ++step) {
                    wsim.step_one_tick();
                }
                if (wsim.done) {
                    v2[pi] = (wsim.winner == player) ? 2.0 : ((wsim.winner == 0) ? 0.0 : -2.0);
                    continue;
                }

                std::vector<FleetInput> fl2;
                wsim.to_fleet_inputs(fl2);
                double t2 = static_cast<double>(wsim.tick) * wsim.tick_dt;
                int k2 = (t2 < model.opening_swap_t) ? opening_k_max : midgame_k_max;
                double vw2 = (t2 < kOpeningSwapT) ? val_weight_open : val_weight;

                auto decode_reply = [&](int pl, bool rmx, bool rmy) -> std::vector<OrderOut> {
                    bool pl_alive = false;
                    for (const auto& p : wsim.planets) if (p.owner == pl) { pl_alive = true; break; }
                    if (!pl_alive) {
                        for (const auto& fl : fl2) if (fl.owner == pl) { pl_alive = true; break; }
                    }
                    if (!pl_alive) return {};
                    EncodedState e2 = extract_gen7_state(
                        wsim.planets.data(), static_cast<int>(wsim.planets.size()),
                        fl2.data(), static_cast<int>(fl2.size()),
                        wsim.width, wsim.height, wsim.fleet_speed,
                        wsim.tick, wsim.tick_dt, wsim.max_ticks,
                        pl, wsim.allow_redirect, rmx, rmy
                    );
                    bool any_l = false;
                    for (int i = 0; i < e2.P; ++i) if (e2.legal_targets[i]) { any_l = true; break; }
                    if (e2.P == 0 || !any_l) return {};
                    AugmentedState a2 = augment_gen8(e2);
                    std::vector<float> hc2, he2;
                    model.encode(a2, hc2, he2);
                    DecodeARResult d2 = decode_ar_suborders(model, e2, a2, hc2, he2, k2);
                    if (d2.suborders.empty()) return {};
                    return decode_suborders_to_orders(e2, d2.suborders, fl2.data(), static_cast<int>(fl2.size()));
                };

                auto o_self = decode_reply(player, mx, my);
                std::vector<OrderOut> o_opp;
                if (enable_opp_reply) {
                    bool omx2 = false, omy2 = false;
                    get_mirror(wsim.planets.data(), static_cast<int>(wsim.planets.size()),
                               wsim.width, wsim.height, wsim.tick, opp_player, omx2, omy2);
                    o_opp = decode_reply(opp_player, omx2, omy2);
                }

                if (player == 1) {
                    wsim.apply_orders(1, o_self);
                    wsim.apply_orders(2, o_opp);
                } else {
                    wsim.apply_orders(1, o_opp);
                    wsim.apply_orders(2, o_self);
                }
                for (int step = 0; step < ply2_horizon && !wsim.done; ++step) {
                    wsim.step_one_tick();
                }
                v2[pi] = eval_leaf(model, wsim, player, mx, my, vw2);
            }
            double s2_ar = v2[0];
            double s2_ch = v2[1] + prior_weight * ordered[best_ci].rel_lp;
            if ((s2_ch - s2_ar) < override_margin_2ply) {
                return ar_orders;
            }
        }

        return ordered[best_ci].orders;
    }
};

} // namespace gen8
