#pragma once
// Standalone C++17 implementation of AClaybrook's Search v3 (Gen 8.5 & Gen 8.6).
//
// Exact port of `galcon/gen8_model.py:GalconGen8SearchAgent`:
//   - Gen 8.5 (`099e192`): max_candidates=6, no redirect-discipline candidates
//   - Gen 8.6 (`a93bb71`): max_candidates=8, adds c_noredir (-0.08) + c_tact_redir (-0.10)
//   - Opening-aware 1-ply lookahead (H=10 open / H=8 mid, heur_horizon=24, val_weight=0.88/0.95)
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

static inline bool orders_exact_equal(const std::vector<OrderOut>& a, const std::vector<OrderOut>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind || a[i].src_id != b[i].src_id ||
            a[i].dst_id != b[i].dst_id || a[i].percent != b[i].percent) {
            return false;
        }
    }
    return true;
}

static inline std::vector<Suborder> orders_to_suborders(
    const EncodedState& enc,
    const std::vector<OrderOut>& orders,
    int k_max = kMaxSuborders
) {
    const int P = enc.P;
    const int F = enc.F;
    const int T = P + F;
    std::unordered_map<int32_t, int> pid_to_slot, fid_to_slot;
    pid_to_slot.reserve(static_cast<size_t>(P) * 2 + 1);
    fid_to_slot.reserve(static_cast<size_t>(F) * 2 + 1);
    for (int i = 0; i < P; ++i) pid_to_slot[enc.planet_ids[i]] = i;
    for (int k = 0; k < F; ++k) fid_to_slot[enc.fleet_ids[k]] = P + k;

    struct Grp {
        std::vector<int> src_l;
        std::vector<int> pct_l;
        std::vector<int> fl_l;
    };
    std::unordered_map<int, Grp> grouped;
    std::vector<int> order_dsts;
    for (const auto& o : orders) {
        auto dit = pid_to_slot.find(o.dst_id);
        if (dit == pid_to_slot.end()) continue;
        int dst_slot = dit->second;
        if (grouped.find(dst_slot) == grouped.end()) {
            if (static_cast<int>(order_dsts.size()) >= k_max) continue;
            grouped[dst_slot] = Grp{};
            order_dsts.push_back(dst_slot);
        }
        Grp& g = grouped[dst_slot];
        if (o.kind == 1) {
            auto sit = pid_to_slot.find(o.src_id);
            if (sit != pid_to_slot.end() && sit->second != dst_slot) {
                g.src_l.push_back(sit->second);
                g.pct_l.push_back(o.percent);
            }
        } else if (o.kind == 2) {
            auto fit = fid_to_slot.find(o.src_id);
            if (fit != fid_to_slot.end()) {
                g.fl_l.push_back(fit->second);
            }
        }
    }

    std::vector<Suborder> out;
    for (int dst_slot : order_dsts) {
        const Grp& g = grouped[dst_slot];
        std::vector<uint8_t> sel(T, 0);
        bool any_sel = false;
        for (int s : g.src_l) { sel[s] = 1; any_sel = true; }
        for (int f : g.fl_l) { sel[f] = 1; any_sel = true; }
        if (!any_sel) continue;
        int pb = 9;
        if (!g.pct_l.empty()) {
            double w_sum = 0.0, wp_sum = 0.0;
            for (size_t i = 0; i < g.src_l.size(); ++i) {
                double w = std::max(1.0, static_cast<double>(enc.raw_ships[g.src_l[i]]));
                w_sum += w;
                wp_sum += w * static_cast<double>(g.pct_l[i]);
            }
            double avg_pct = wp_sum / std::max(1.0, w_sum);
            pb = std::max(0, std::min(kNumPctBuckets - 1, static_cast<int>(std::nearbyint(avg_pct / 5.0)) - 1));
        }
        Suborder sub;
        sub.tgt_slot = dst_slot;
        sub.pct_bucket = pb;
        sub.sel_bits = std::move(sel);
        out.push_back(std::move(sub));
    }
    return out;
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

static inline std::vector<OrderOut> make_tactical_redirect_candidate(
    const PlanetInput* planets, int n_planets,
    const FleetInput* fleets, int n_fleets,
    double speed_in, bool allow_redirect, int player,
    const std::vector<OrderOut>& ar_orders,
    const EncodedState& enc,
    const AugmentedState& aug
) {
    if (!allow_redirect) return {};
    const int p_cnt = enc.P;
    const int f_cnt = enc.F;
    if (p_cnt == 0 || f_cnt == 0 || aug.T <= p_cnt) return {};
    const int f_avail = std::min(f_cnt, aug.T - p_cnt);
    if (f_avail <= 0) return {};

    std::unordered_map<int32_t, int> pid_to_slot;
    std::unordered_map<int32_t, int> pid_to_in;
    for (int i = 0; i < p_cnt; ++i) pid_to_slot[enc.planet_ids[i]] = i;
    for (int i = 0; i < n_planets; ++i) pid_to_in[planets[i].id] = i;
    std::unordered_map<int32_t, int> fid_to_in;
    for (int i = 0; i < n_fleets; ++i) fid_to_in[fleets[i].id] = i;

    const double spd = std::max(1.0, speed_in);

    struct DivFleet {
        int prio;
        double ships;
        int32_t fid;
        int ct;
        int fl_idx;
    };
    std::vector<DivFleet> div_fleets;
    for (int fi = 0; fi < f_avail; ++fi) {
        int32_t fid = enc.fleet_ids[fi];
        auto it = fid_to_in.find(fid);
        if (it == fid_to_in.end()) continue;
        const FleetInput& fl = fleets[it->second];
        if (fl.owner != player || fl.ships < 3.0) continue;
        auto cit = pid_to_slot.find(fl.target_id);
        int ct = (cit != pid_to_slot.end()) ? cit->second : -1;
        const float* ft8 = aug.tok8.data() + static_cast<size_t>(p_cnt + fi) * kTok8Dim;
        bool is_surplus = ft8[41] > 0.5f;
        bool is_doomed = (ft8[45] < 0.5f) && (ct >= 0 && ct < p_cnt) &&
                         (aug.tok8[static_cast<size_t>(ct) * kTok8Dim + 28] * 100.0f < -4.0f);
        if (is_surplus || is_doomed) {
            div_fleets.push_back({2, fl.ships, fid, ct, it->second});
        } else if (fl.ships >= 4.0) {
            div_fleets.push_back({1, fl.ships, fid, ct, it->second});
        }
    }
    if (div_fleets.empty()) return {};
    std::stable_sort(div_fleets.begin(), div_fleets.end(), [](const DivFleet& a, const DivFleet& b) {
        if (a.prio != b.prio) return a.prio > b.prio;
        return a.ships > b.ships;
    });

    double best_score = -1.0;
    int32_t best_pid = -1;
    std::vector<int32_t> best_fids;

    for (int pj = 0; pj < p_cnt; ++pj) {
        if (!enc.legal_targets[pj]) continue;
        int32_t pid = enc.planet_ids[pj];
        auto pit = pid_to_in.find(pid);
        if (pit == pid_to_in.end()) continue;
        const PlanetInput& p = planets[pit->second];

        std::vector<const DivFleet*> avail_f;
        for (const auto& df : div_fleets) {
            if (df.ct != pj) avail_f.push_back(&df);
        }
        if (avail_f.empty()) continue;

        double pr8_j = static_cast<double>(aug.tok8[static_cast<size_t>(pj) * kTok8Dim + 28] * 100.0f);
        double need_j = static_cast<double>(aug.tok8[static_cast<size_t>(pj) * kTok8Dim + 34] * 100.0f);
        bool is_rescue = (p.owner == player) && (pr8_j < -1.0);
        if (!is_rescue && p.owner == player) continue;
        double target_need = is_rescue ? (-pr8_j + 2.0) : (need_j + 2.0);

        std::vector<int32_t> chosen;
        double tot_sh = 0.0;
        double eta_sum = 0.0;
        bool has_free = false;
        int lim = std::min(3, static_cast<int>(avail_f.size()));
        for (int k = 0; k < lim; ++k) {
            const DivFleet* df = avail_f[k];
            const FleetInput& fl = fleets[df->fl_idx];
            chosen.push_back(df->fid);
            tot_sh += df->ships;
            if (df->prio >= 2) has_free = true;
            double d_f = std::hypot(p.x - fl.x, p.y - fl.y);
            eta_sum += std::max(0.25, std::max(0.0, d_f - p.radius - 4.0) / spd);
            if (tot_sh >= target_need * 1.15) break;
        }
        if (chosen.empty()) continue;
        double mean_eta = eta_sum / static_cast<double>(chosen.size());
        double sc = -1.0;
        if (is_rescue) {
            if (tot_sh + pr8_j < -3.0) continue;
            sc = 100.0 + (p.prod + 15.0) / (mean_eta + 1.5);
        } else {
            double min_cov = has_free ? 0.60 : 0.85;
            if (target_need < 1.0 || tot_sh < target_need * min_cov) continue;
            sc = (p.prod + 10.0) / ((target_need + 6.0) * (mean_eta + 1.5));
            if (has_free) sc *= 1.5;
        }
        if (sc > best_score) {
            best_score = sc;
            best_pid = pid;
            best_fids = std::move(chosen);
        }
    }

    if (best_pid < 0 || best_fids.empty()) return {};

    std::unordered_set<int32_t> used_fids(best_fids.begin(), best_fids.end());
    std::vector<OrderOut> out;
    out.reserve(ar_orders.size() + best_fids.size());
    for (const auto& o : ar_orders) {
        if (o.kind == 2 && used_fids.find(o.src_id) != used_fids.end()) continue;
        out.push_back(o);
    }
    for (int32_t fid : best_fids) {
        out.push_back({2, fid, best_pid, 0});
    }
    return out;
}

struct CandEntry {
    std::vector<OrderOut> orders;
    double rel_lp = 0.0;
};

struct RootSearchCtx {
    bool early_return = false;
    std::vector<OrderOut> early_orders;
    double match_t = 0.0;
    int k_max = 2;
    bool mx = false, my = false;
    bool omx = false, omy = false;
    int opp_player = 2;
    EncodedState enc;
    AugmentedState aug;
    std::vector<OrderOut> ar_orders;
    std::vector<CandEntry> ordered;
    std::vector<OrderOut> opp_orders;
    float opp_gate0_logit = 0.0f;
    bool has_opp_ctx = false;
    EncodedState opp_enc;
    AugmentedState opp_aug;
    std::vector<float> opp_h_cls;
    std::vector<float> opp_h_ent;
    std::vector<float> opp_tgt0_logits;
};

class SearchAgent : public PureAgent {
public:
    double search_start_t = 2.0;
    int top_k = 3;
    int max_candidates = 6;
    bool enable_v3_redirect_cands = false;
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

    void configure_for_model(const Model& model) {
        midgame_k_max = model.midgame_k_max;
        if (model.pair_dim >= 10 || model.per_layer_pair_bias) {
            max_candidates = 8;
            enable_v3_redirect_cands = true;
        } else {
            max_candidates = 6;
            enable_v3_redirect_cands = false;
        }
    }

    int effective_k_max(const Model& model, double match_t) const {
        int eff_mid = (midgame_k_max > 0) ? midgame_k_max : model.midgame_k_max;
        return (match_t < model.opening_swap_t) ? opening_k_max : eff_mid;
    }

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
            kMaxFleets
        );
        AugmentedState aug = augment_gen8(enc, model.pair_dim, model.use_v2_norm);
        std::vector<float> h_cls, h_ent;
        model.encode(aug, h_cls, h_ent);
        float v = model.decode_value_only(h_cls.data(), h_ent.data(), enc.T, wdl_temp);
        return vw * static_cast<double>(v) + (1.0 - vw) * heur;
    }

    RootSearchCtx build_search_root(
        const Model& model,
        const PlanetInput* planets, int n_planets,
        const FleetInput* fleets, int n_fleets,
        double width, double height, double speed,
        int tick, double tick_dt, int max_ticks,
        int player, bool allow_redirect
    ) {
        RootSearchCtx ctx;
        ctx.match_t = static_cast<double>(tick) * tick_dt;
        if (ctx.match_t < search_start_t) {
            ctx.early_return = true;
            ctx.early_orders = PureAgent::act(
                model, planets, n_planets, fleets, n_fleets,
                width, height, speed, tick, tick_dt, max_ticks,
                player, allow_redirect
            );
            return ctx;
        }

        bool alive = false;
        for (int i = 0; i < n_planets; ++i) if (planets[i].owner == player) { alive = true; break; }
        if (!alive) {
            for (int i = 0; i < n_fleets; ++i) if (fleets[i].owner == player) { alive = true; break; }
        }
        if (!alive) {
            ctx.early_return = true;
            return ctx;
        }

        get_mirror(planets, n_planets, width, height, tick, player, ctx.mx, ctx.my);
        ctx.enc = extract_gen7_state(
            planets, n_planets, fleets, n_fleets,
            width, height, speed, tick, tick_dt, max_ticks,
            player, allow_redirect, ctx.mx, ctx.my,
            model.use_v2_norm ? kMaxFleets : 0
        );
        const int P = ctx.enc.P;
        bool any_lt = false;
        for (int i = 0; i < P; ++i) if (ctx.enc.legal_targets[i]) { any_lt = true; break; }
        if (P == 0 || !any_lt) {
            ctx.early_return = true;
            return ctx;
        }

        ctx.opp_player = (player == 1) ? 2 : 1;
        ctx.k_max = effective_k_max(model, ctx.match_t);

        ctx.aug = augment_gen8(ctx.enc, model.pair_dim, model.use_v2_norm);
        std::vector<float> h_cls, h_ent;
        model.encode(ctx.aug, h_cls, h_ent);

        DecodeARResult ar_dec = decode_ar_suborders(model, ctx.enc, ctx.aug, h_cls, h_ent, ctx.k_max);
        ctx.ar_orders = ar_dec.suborders.empty()
            ? std::vector<OrderOut>{}
            : decode_suborders_to_orders(ctx.enc, ar_dec.suborders, fleets, n_fleets);

        // High-confidence early skip
        if (conf_skip_prob < 1.0) {
            double p_act0 = static_cast<double>(sigmoid_f(ar_dec.first_gate_logit));
            if (ctx.ar_orders.empty() && (1.0 - p_act0) >= conf_skip_prob) {
                ctx.early_return = true;
                return ctx;
            }
            if (!ctx.ar_orders.empty() && ctx.match_t >= model.opening_swap_t && p_act0 >= conf_skip_prob) {
                float tmax = -1e30f;
                for (int i = 0; i < P; ++i) if (ar_dec.first_tgt_logits[i] > tmax) tmax = ar_dec.first_tgt_logits[i];
                double z = 0.0;
                for (int i = 0; i < P; ++i) z += std::exp(static_cast<double>(ar_dec.first_tgt_logits[i] - tmax));
                double top1_tp = 1.0 / z;
                if (p_act0 * top1_tp >= conf_skip_prob) {
                    ctx.early_return = true;
                    ctx.early_orders = ctx.ar_orders;
                    return ctx;
                }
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

        std::map<OrderKey, CandEntry> cands_by_key;
        auto add_cand = [&](const std::vector<OrderOut>& ords, double rel_lp) {
            OrderKey key = orders_canonical_key(ords);
            double rc = std::max(-1.5, std::min(0.0, rel_lp));
            auto it = cands_by_key.find(key);
            if (it == cands_by_key.end() || rc > it->second.rel_lp) {
                cands_by_key[key] = {ords, rc};
            }
        };
        auto add_synthetic = [&](const std::vector<OrderOut>& ords, double rel_lp) {
            if (model.use_v2_norm) {
                auto subs = orders_to_suborders(ctx.enc, ords);
                auto rt = decode_suborders_to_orders(ctx.enc, subs, fleets, n_fleets);
                if (!orders_exact_equal(rt, ords)) return;
            }
            add_cand(ords, rel_lp);
        };

        OrderKey ar_key = orders_canonical_key(ctx.ar_orders);
        OrderKey hold_key = orders_canonical_key({});
        add_cand(ctx.ar_orders, 0.0);
        add_cand({}, ctx.ar_orders.empty() ? 0.0 : std::min(0.0, hold_lp - act0_lp));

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
            if (!ctx.enc.legal_targets[t_idx]) continue;
            DecodeARResult s_alt = decode_ar_suborders(model, ctx.enc, ctx.aug, h_cls, h_ent, ctx.k_max, t_idx);
            auto o_alt = decode_suborders_to_orders(ctx.enc, s_alt.suborders, fleets, n_fleets);
            if (!o_alt.empty()) {
                double rel_t = !ctx.ar_orders.empty()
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
                add_synthetic(comp, std::max(alt_list[0].rel_lp, alt_list[1].rel_lp) - 0.12);
            }
        }
        auto t0_split = make_tick0_split_candidate(planets, n_planets, fleets, n_fleets, speed, ctx.match_t, player);
        if (!t0_split.empty()) add_synthetic(t0_split, -0.20);

        if (enable_v3_redirect_cands) {
            bool has_redir = false;
            for (const auto& o : ctx.ar_orders) {
                if (o.kind == 2) { has_redir = true; break; }
            }
            if (has_redir) {
                std::vector<OrderOut> c_noredir;
                for (const auto& o : ctx.ar_orders) {
                    if (o.kind != 2) c_noredir.push_back(o);
                }
                add_cand(c_noredir, -0.08);
            }
            auto c_tact = make_tactical_redirect_candidate(
                planets, n_planets, fleets, n_fleets, speed, allow_redirect, player,
                ctx.ar_orders, ctx.enc, ctx.aug
            );
            if (!c_tact.empty()) add_synthetic(c_tact, -0.10);
        }

        // Pin ar_orders (slot 0) and HOLD, then top remaining up to max_candidates
        ctx.ordered.push_back(cands_by_key[ar_key]);
        if (hold_key != ar_key) ctx.ordered.push_back(cands_by_key[hold_key]);
        std::vector<CandEntry> rest;
        for (const auto& kv : cands_by_key) {
            if (kv.first == ar_key || kv.first == hold_key) continue;
            rest.push_back(kv.second);
        }
        std::stable_sort(rest.begin(), rest.end(), [](const CandEntry& a, const CandEntry& b) {
            return a.rel_lp > b.rel_lp;
        });
        for (const auto& r : rest) {
            if (static_cast<int>(ctx.ordered.size()) >= max_candidates) break;
            ctx.ordered.push_back(r);
        }
        if (ctx.ordered.size() <= 1) {
            ctx.early_return = true;
            ctx.early_orders = ctx.ar_orders;
            return ctx;
        }

        // Decode opponent reply at root
        get_mirror(planets, n_planets, width, height, tick, ctx.opp_player, ctx.omx, ctx.omy);
        if (enable_opp_reply) {
            bool opp_alive = false;
            for (int i = 0; i < n_planets; ++i) if (planets[i].owner == ctx.opp_player) { opp_alive = true; break; }
            if (!opp_alive) {
                for (int i = 0; i < n_fleets; ++i) if (fleets[i].owner == ctx.opp_player) { opp_alive = true; break; }
            }
            if (opp_alive) {
                EncodedState opp_enc = extract_gen7_state(
                    planets, n_planets, fleets, n_fleets,
                    width, height, speed, tick, tick_dt, max_ticks,
                    ctx.opp_player, allow_redirect, ctx.omx, ctx.omy,
                    model.use_v2_norm ? kMaxFleets : 0
                );
                bool o_lt = false;
                for (int i = 0; i < opp_enc.P; ++i) if (opp_enc.legal_targets[i]) { o_lt = true; break; }
                if (opp_enc.P > 0 && o_lt) {
                    AugmentedState opp_aug = augment_gen8(opp_enc, model.pair_dim, model.use_v2_norm);
                    std::vector<float> ohc, ohe;
                    model.encode(opp_aug, ohc, ohe);
                    DecodeARResult opp_dec = decode_ar_suborders(model, opp_enc, opp_aug, ohc, ohe, ctx.k_max);
                    ctx.opp_gate0_logit = opp_dec.first_gate_logit;
                    ctx.opp_tgt0_logits = std::move(opp_dec.first_tgt_logits);
                    if (!opp_dec.suborders.empty()) {
                        ctx.opp_orders = decode_suborders_to_orders(opp_enc, opp_dec.suborders, fleets, n_fleets);
                    }
                    ctx.has_opp_ctx = true;
                    ctx.opp_enc = std::move(opp_enc);
                    ctx.opp_aug = std::move(opp_aug);
                    ctx.opp_h_cls = std::move(ohc);
                    ctx.opp_h_ent = std::move(ohe);
                }
            }
        }
        return ctx;
    }

    std::vector<OrderOut> act_search(
        const Model& model,
        const PlanetInput* planets, int n_planets,
        const FleetInput* fleets, int n_fleets,
        const int32_t* fl_unit_counts,
        const SimUnitInput* units_flat,
        double width, double height, double speed,
        int tick, double tick_dt, int max_ticks,
        int player, bool allow_redirect, int next_fleet_id = 0,
        double single_owner_seconds = 0.0
    ) {
        RootSearchCtx ctx = build_search_root(
            model, planets, n_planets, fleets, n_fleets,
            width, height, speed, tick, tick_dt, max_ticks,
            player, allow_redirect
        );
        if (ctx.early_return) return ctx.early_orders;

        RolloutSim root_sim;
        root_sim.init_from_inputs(
            planets, n_planets, fleets, n_fleets,
            fl_unit_counts, units_flat,
            width, height, speed, tick, tick_dt, max_ticks, allow_redirect, next_fleet_id,
            single_owner_seconds
        );

        const int horizon = (ctx.match_t < model.opening_swap_t) ? rollout_horizon_open : rollout_horizon_mid;
        const double vw = (ctx.match_t < kOpeningSwapT) ? val_weight_open : val_weight;
        const int C = static_cast<int>(ctx.ordered.size());
        std::vector<double> val_by_ci(C, 0.0);
        std::vector<double> s_by_ci(C, 0.0);

        for (int ci = 0; ci < C; ++ci) {
            RolloutSim wsim = root_sim;
            if (player == 1) {
                wsim.apply_orders(1, ctx.ordered[ci].orders);
                wsim.apply_orders(2, ctx.opp_orders);
            } else {
                wsim.apply_orders(1, ctx.opp_orders);
                wsim.apply_orders(2, ctx.ordered[ci].orders);
            }
            for (int step = 0; step < horizon && !wsim.done; ++step) {
                wsim.step_one_tick();
            }
            val_by_ci[ci] = eval_leaf(model, wsim, player, ctx.mx, ctx.my, vw);
            s_by_ci[ci] = val_by_ci[ci] + prior_weight * ctx.ordered[ci].rel_lp;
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
            return ctx.ar_orders;
        }

        // Active 2-ply reactive override verification
        if (enable_2ply_tiebreak && ctx.match_t >= 2.0) {
            int pair_cis[2] = {0, best_ci};
            double v2[2] = {val_by_ci[0], val_by_ci[best_ci]};
            for (int pi = 0; pi < 2; ++pi) {
                int ci = pair_cis[pi];
                RolloutSim wsim = root_sim;
                if (player == 1) {
                    wsim.apply_orders(1, ctx.ordered[ci].orders);
                    wsim.apply_orders(2, ctx.opp_orders);
                } else {
                    wsim.apply_orders(1, ctx.opp_orders);
                    wsim.apply_orders(2, ctx.ordered[ci].orders);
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
                int k2 = effective_k_max(model, t2);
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
                        pl, wsim.allow_redirect, rmx, rmy,
                        model.use_v2_norm ? kMaxFleets : 0
                    );
                    bool any_l = false;
                    for (int i = 0; i < e2.P; ++i) if (e2.legal_targets[i]) { any_l = true; break; }
                    if (e2.P == 0 || !any_l) return {};
                    AugmentedState a2 = augment_gen8(e2, model.pair_dim, model.use_v2_norm);
                    std::vector<float> hc2, he2;
                    model.encode(a2, hc2, he2);
                    DecodeARResult d2 = decode_ar_suborders(model, e2, a2, hc2, he2, k2);
                    if (d2.suborders.empty()) return {};
                    return decode_suborders_to_orders(e2, d2.suborders, fl2.data(), static_cast<int>(fl2.size()));
                };

                auto o_self = decode_reply(player, ctx.mx, ctx.my);
                std::vector<OrderOut> o_opp;
                if (enable_opp_reply) {
                    o_opp = decode_reply(ctx.opp_player, ctx.omx, ctx.omy);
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
                v2[pi] = eval_leaf(model, wsim, player, ctx.mx, ctx.my, vw2);
            }
            double s2_ar = v2[0];
            double s2_ch = v2[1] + prior_weight * ctx.ordered[best_ci].rel_lp;
            if ((s2_ch - s2_ar) < override_margin_2ply) {
                return ctx.ar_orders;
            }
        }

        return ctx.ordered[best_ci].orders;
    }
};

} // namespace gen8
