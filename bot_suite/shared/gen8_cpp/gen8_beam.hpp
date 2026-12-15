#pragma once
// Standalone C++17 implementation of AClaybrook's Hydra Progressive 4-Ply Reactive
// Beam Search (`GalconGen8BeamSearchAgent`, `AClaybrook/galcon@f76fa7f`):
//   - Stage 1: exact Search v3 1-ply screen over all root candidates with early-stop
//     on decided positions (`|v| > 0.92`) or clear AR dominance (`margin >= 0.25`).
//   - Top-K beam selection (`beam_k = 4`, always retaining slot 0 = raw AR policy).
//   - Symmetric opponent branching at root (`root_op_k = 2`, `min_opp_branch_prob = 0.22`),
//     reusing root's already-encoded opponent trunk and deduplicating by canonical
//     slot-level action signature.
//   - Stage 2: matched-horizon 4-ply reactive rollout (`react_steps = {2, 2, 2, 2}` +
//     `tail = board_step_ticks(...) + 2`), pruning `4 -> 2` finalists after ply 2,
//     aggregating with `mid_weight = 0.25` and `opp_worst_weight = 0.25`.
//   - Overrides AR when `best_score - score[0] >= 0.025`. Runs natively on all `<=32p` boards.

#include "gen8_mcts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace gen8 {

class BeamSearchAgent : public MCTSAgent {
public:
    int beam_k = 4;
    std::vector<int> react_steps = {2, 2, 2, 2};
    int tail_ticks = 0; // <= 0 => board_step_ticks(...) + 2
    int prune_after = 2;
    int prune_k = 2;
    int root_op_k = 2;
    double min_opp_branch_prob = 0.22;
    double opp_worst_weight = 0.25;
    double mid_weight = 0.25;
    double beam_override_margin = 0.025;
    double beam_early_stop_margin = 0.25;
    double beam_decided_value = 0.92;

private:
    using ActionPart = std::tuple<int, int, std::vector<int>>;
    using ActionSig = std::vector<ActionPart>;

    static ActionSig action_sig(
        const EncodedState& enc,
        const std::vector<OrderOut>& orders,
        int mp
    ) {
        ActionSig parts;
        if (orders.empty()) return parts;
        const int fc = std::min(kMaxFleets, enc.F);
        const int lim = std::min(enc.T, mp + fc);
        auto subs = orders_to_suborders(enc, orders, kMaxSuborders);
        const int n_sub = std::min(kMaxSuborders, static_cast<int>(subs.size()));
        for (int si = 0; si < n_sub; ++si) {
            const auto& sub = subs[si];
            if (sub.tgt_slot < 0) continue;
            std::vector<int> srcs;
            bool has_planet = false;
            const int sb_lim = std::min(lim, static_cast<int>(sub.sel_bits.size()));
            for (int s = 0; s < sb_lim; ++s) {
                if (sub.sel_bits[s]) {
                    srcs.push_back(s);
                    if (s < mp) has_planet = true;
                }
            }
            if (srcs.empty()) continue;
            parts.emplace_back(sub.tgt_slot, has_planet ? sub.pct_bucket : 9, std::move(srcs));
        }
        return parts;
    }

    void build_root_opp_actions(
        const Model& model,
        const RootSearchCtx& ctx,
        const FleetInput* fleets, int n_fleets,
        int mp,
        std::vector<std::vector<OrderOut>>& out_acts,
        std::vector<double>& out_P
    ) const {
        out_acts.clear();
        out_P.clear();
        if (!ctx.has_opp_ctx || !enable_opp_reply) {
            out_acts.push_back({});
            out_P.push_back(1.0);
            return;
        }

        const auto& opp_enc = ctx.opp_enc;
        const auto& opp_orders = ctx.opp_orders;
        ActionSig op_ar_sig = action_sig(opp_enc, opp_orders, mp);
        const bool op_is_hold = op_ar_sig.empty();
        const double g = static_cast<double>(sigmoid_f(ctx.opp_gate0_logit));

        if (root_op_k <= 1 && !opp_decoupled) {
            out_acts.push_back(opp_orders);
            out_P.push_back(1.0);
            return;
        }

        std::vector<double> tgt_p;
        if (!ctx.opp_tgt0_logits.empty()) {
            const int P = static_cast<int>(ctx.opp_tgt0_logits.size());
            float tmax = -1e30f;
            for (int i = 0; i < P; ++i) {
                if (ctx.opp_tgt0_logits[i] > tmax) tmax = ctx.opp_tgt0_logits[i];
            }
            tgt_p.resize(P, 0.0);
            double z = 0.0;
            for (int i = 0; i < P; ++i) {
                double e = std::exp(static_cast<double>(ctx.opp_tgt0_logits[i] - tmax));
                tgt_p[i] = e;
                z += e;
            }
            if (z > 0.0) {
                for (int i = 0; i < P; ++i) tgt_p[i] /= z;
            }
        }

        std::vector<std::vector<OrderOut>> raw_acts;
        std::vector<ActionSig> raw_sigs;
        std::vector<double> raw_w;

        int first_t = -1;
        if (!op_is_hold) {
            first_t = std::get<0>(op_ar_sig[0]);
            double p0 = (!tgt_p.empty() && first_t >= 0 && first_t < static_cast<int>(tgt_p.size()))
                ? tgt_p[first_t] : 1.0;
            raw_acts.push_back(opp_orders);
            raw_sigs.push_back(op_ar_sig);
            raw_w.push_back(std::max(1e-6, g * p0));
        } else {
            raw_acts.push_back({});
            raw_sigs.push_back(ActionSig{});
            raw_w.push_back(std::max(1e-6, 1.0 - g));
        }

        if (root_op_k > 1 && !tgt_p.empty() && !ctx.opp_h_cls.empty()) {
            std::vector<int> leg;
            for (int i = 0; i < opp_enc.P; ++i) {
                if (opp_enc.legal_targets[i]) leg.push_back(i);
            }
            if (!leg.empty()) {
                std::stable_sort(leg.begin(), leg.end(), [&](int a, int b) {
                    return tgt_p[a] > tgt_p[b];
                });
                const int need_alts = root_op_k - (op_is_hold ? 0 : 1);
                int added = 0;
                for (int ti : leg) {
                    if (added >= need_alts) break;
                    if (ti == first_t) continue;
                    double pt = tgt_p[ti];
                    if (pt < min_opp_branch_prob) break;
                    DecodeARResult s_alt = decode_ar_suborders(
                        model, opp_enc, ctx.opp_aug, ctx.opp_h_cls, ctx.opp_h_ent, ctx.k_max, ti
                    );
                    auto o_alt = decode_suborders_to_orders(opp_enc, s_alt.suborders, fleets, n_fleets);
                    if (!o_alt.empty()) {
                        raw_acts.push_back(o_alt);
                        raw_sigs.push_back(action_sig(opp_enc, o_alt, mp));
                        raw_w.push_back(std::max(1e-6, g * pt));
                        ++added;
                    }
                }
            }
        }

        // Deduplicate by canonical action signature, summing weights
        std::map<ActionSig, int> by_sig;
        std::vector<double> out_w;
        for (size_t i = 0; i < raw_acts.size(); ++i) {
            auto it = by_sig.find(raw_sigs[i]);
            double wf = std::max(1e-6, raw_w[i]);
            if (it == by_sig.end()) {
                by_sig[raw_sigs[i]] = static_cast<int>(out_acts.size());
                out_acts.push_back(std::move(raw_acts[i]));
                out_w.push_back(wf);
            } else {
                out_w[it->second] += wf;
            }
        }

        if (prior_temp != 1.0 && !out_w.empty()) {
            const double pt = std::max(1e-3, prior_temp);
            double max_lp = -1e30;
            std::vector<double> lp(out_w.size());
            for (size_t i = 0; i < out_w.size(); ++i) {
                lp[i] = std::log(std::max(out_w[i], 1e-12)) / pt;
                if (lp[i] > max_lp) max_lp = lp[i];
            }
            for (size_t i = 0; i < out_w.size(); ++i) {
                out_w[i] = std::exp(lp[i] - max_lp);
            }
        }

        double s = 0.0;
        for (double w : out_w) s += w;
        out_P.resize(out_acts.size());
        if (s > 0.0) {
            for (size_t i = 0; i < out_acts.size(); ++i) out_P[i] = out_w[i] / s;
        } else {
            double u = 1.0 / std::max<size_t>(1, out_acts.size());
            for (size_t i = 0; i < out_acts.size(); ++i) out_P[i] = u;
        }

        if (static_cast<int>(out_acts.size()) > root_op_k) {
            out_acts.resize(root_op_k);
            out_P.resize(root_op_k);
            double s2 = 0.0;
            for (double p : out_P) s2 += p;
            double denom = std::max(1e-12, s2);
            for (double& p : out_P) p /= denom;
        }
    }

    void eval_and_decode_beam_step(
        const Model& model,
        const RolloutSim& sim,
        double cur_t,
        int player,
        bool mx, bool my,
        bool omx, bool omy,
        bool need_actions,
        double& out_val,
        std::vector<OrderOut>& out_my,
        std::vector<OrderOut>& out_op
    ) const {
        const int opp = (player == 1) ? 2 : 1;
        const int g11_mf = model.use_v2_norm ? kMaxFleets : 0;
        std::vector<FleetInput> fl_in;
        sim.to_fleet_inputs(fl_in);
        const int n_pl = static_cast<int>(sim.planets.size());
        const int n_fl = static_cast<int>(fl_in.size());

        EncodedState my_enc = extract_gen7_state(
            sim.planets.data(), n_pl, fl_in.data(), n_fl,
            sim.width, sim.height, sim.fleet_speed,
            sim.tick, sim.tick_dt, sim.max_ticks,
            player, sim.allow_redirect, mx, my, g11_mf
        );
        AugmentedState my_aug = augment_gen8(my_enc, model.pair_dim, model.use_v2_norm);
        std::vector<float> my_hcls, my_hent;
        model.encode(my_aug, my_hcls, my_hent);
        float v_my = model.decode_value_only(my_hcls.data(), my_hent.data(), my_enc.T, wdl_temp);

        const double vw = (cur_t < kOpeningSwapT) ? val_weight_open : val_weight;
        const double heur = sim.eval_heuristic(player, heur_horizon);
        out_val = vw * static_cast<double>(v_my) + (1.0 - vw) * heur;

        if (!need_actions) {
            out_my.clear();
            out_op.clear();
            return;
        }

        const int k_max = effective_k_max(model, cur_t);

        out_my.clear();
        bool my_lt = false;
        for (int i = 0; i < my_enc.P; ++i) if (my_enc.legal_targets[i]) { my_lt = true; break; }
        if (my_enc.P > 0 && my_lt) {
            DecodeARResult dec = decode_ar_suborders(model, my_enc, my_aug, my_hcls, my_hent, k_max);
            if (!dec.suborders.empty()) {
                out_my = decode_suborders_to_orders(my_enc, dec.suborders, fl_in.data(), n_fl);
            }
        }

        out_op.clear();
        EncodedState op_enc = extract_gen7_state(
            sim.planets.data(), n_pl, fl_in.data(), n_fl,
            sim.width, sim.height, sim.fleet_speed,
            sim.tick, sim.tick_dt, sim.max_ticks,
            opp, sim.allow_redirect, omx, omy, g11_mf
        );
        bool op_lt = false;
        for (int i = 0; i < op_enc.P; ++i) if (op_enc.legal_targets[i]) { op_lt = true; break; }
        if (op_enc.P > 0 && op_lt) {
            AugmentedState op_aug = augment_gen8(op_enc, model.pair_dim, model.use_v2_norm);
            std::vector<float> op_hcls, op_hent;
            model.encode(op_aug, op_hcls, op_hent);
            DecodeARResult dec = decode_ar_suborders(model, op_enc, op_aug, op_hcls, op_hent, k_max);
            if (!dec.suborders.empty()) {
                out_op = decode_suborders_to_orders(op_enc, dec.suborders, fl_in.data(), n_fl);
            }
        }
    }

public:
    std::vector<OrderOut> act_beam(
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

        const int C = static_cast<int>(ctx.ordered.size());
        const int mp = std::max(1, ctx.enc.P);

        // Stage 1: exact Search v3 1-ply screen over all root candidates
        const int horizon1 = (ctx.match_t < model.opening_swap_t) ? rollout_horizon_open : rollout_horizon_mid;
        const double vw1 = (ctx.match_t < kOpeningSwapT) ? val_weight_open : val_weight;
        std::vector<double> v1(C, 0.0);
        std::vector<double> s1(C, 0.0);
        for (int ci = 0; ci < C; ++ci) {
            RolloutSim wsim = root_sim;
            if (player == 1) {
                wsim.apply_orders(1, ctx.ordered[ci].orders);
                wsim.apply_orders(2, ctx.opp_orders);
            } else {
                wsim.apply_orders(1, ctx.opp_orders);
                wsim.apply_orders(2, ctx.ordered[ci].orders);
            }
            wsim.step_one_tick();
            for (int st = 0; st < std::max(0, horizon1 - 1); ++st) {
                if (wsim.done || wsim.tick >= wsim.max_ticks) break;
                wsim.step_one_tick();
            }
            v1[ci] = eval_leaf(model, wsim, player, ctx.mx, ctx.my, vw1);
            s1[ci] = v1[ci] + prior_weight * ctx.ordered[ci].rel_lp;
        }

        std::vector<int> ranked(C);
        std::iota(ranked.begin(), ranked.end(), 0);
        std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return s1[a] > s1[b];
        });

        double v1_min = *std::min_element(v1.begin(), v1.end());
        double v1_max = *std::max_element(v1.begin(), v1.end());
        if (v1_min > beam_decided_value || v1_max < -beam_decided_value) {
            return ctx.ar_orders;
        }
        if (ranked[0] == 0 && C >= 2 && (s1[0] - s1[ranked[1]]) >= beam_early_stop_margin) {
            return ctx.ar_orders;
        }

        // Select top-K beam candidates (always retaining slot 0 = ar_orders)
        std::vector<int> beam_cis = {0};
        for (int ci : ranked) {
            if (std::find(beam_cis.begin(), beam_cis.end(), ci) == beam_cis.end()) {
                beam_cis.push_back(ci);
            }
            if (static_cast<int>(beam_cis.size()) >= beam_k) break;
        }

        // Build symmetric opponent root replies (1 or 2 when uncertain)
        std::vector<std::vector<OrderOut>> op_acts;
        std::vector<double> op_P;
        build_root_opp_actions(model, ctx, fleets, n_fleets, mp, op_acts, op_P);

        const int tail = (tail_ticks > 0) ? tail_ticks : (board_step_ticks(width, height, speed, tick_dt) + 2);
        std::vector<int> schedule = react_steps;
        schedule.push_back(tail);

        const int K = static_cast<int>(beam_cis.size());
        const int O = static_cast<int>(op_acts.size());
        const int B = K * O;

        std::vector<RolloutSim> sims_beam(B, root_sim);
        std::vector<std::vector<OrderOut>> cur_my(B);
        std::vector<std::vector<OrderOut>> cur_op(B);
        for (int ci_idx = 0; ci_idx < K; ++ci_idx) {
            for (int b_idx = 0; b_idx < O; ++b_idx) {
                cur_my[ci_idx * O + b_idx] = ctx.ordered[beam_cis[ci_idx]].orders;
                cur_op[ci_idx * O + b_idx] = op_acts[b_idx];
            }
        }
        std::vector<double> cur_t(B, ctx.match_t);
        std::vector<uint8_t> done_flags(B, 0);
        std::vector<double> term_vals(B, 0.0);
        std::vector<std::vector<double>> traj_vals(B);
        std::vector<int> active_cands(K);
        std::iota(active_cands.begin(), active_cands.end(), 0);

        auto cand_agg = [&](int ci_idx) -> double {
            std::vector<double> opp_vs;
            opp_vs.reserve(O);
            for (int b_idx = 0; b_idx < O; ++b_idx) {
                const auto& tr = traj_vals[ci_idx * O + b_idx];
                double v_fin = tr.back();
                double v_path = v_fin;
                if (tr.size() > 1 && mid_weight > 0.0) {
                    double mid_sum = 0.0;
                    for (size_t ti = 0; ti + 1 < tr.size(); ++ti) mid_sum += tr[ti];
                    double v_mid = mid_sum / static_cast<double>(tr.size() - 1);
                    v_path = (1.0 - mid_weight) * v_fin + mid_weight * v_mid;
                }
                opp_vs.push_back(v_path);
            }
            double v_cand = opp_vs[0];
            if (O > 1) {
                double v_exp = 0.0;
                double v_min = opp_vs[0];
                for (int b = 0; b < O; ++b) {
                    v_exp += op_P[b] * opp_vs[b];
                    if (opp_vs[b] < v_min) v_min = opp_vs[b];
                }
                v_cand = (1.0 - opp_worst_weight) * v_exp + opp_worst_weight * v_min;
            }
            return v_cand + prior_weight * ctx.ordered[beam_cis[ci_idx]].rel_lp;
        };

        for (size_t s_idx = 0; s_idx < schedule.size(); ++s_idx) {
            const bool is_last = (s_idx + 1 == schedule.size());
            const int step = schedule[s_idx];

            std::vector<int> active_beams;
            active_beams.reserve(active_cands.size() * O);
            for (int ci_idx : active_cands) {
                for (int b_idx = 0; b_idx < O; ++b_idx) {
                    active_beams.push_back(ci_idx * O + b_idx);
                }
            }

            for (int i : active_beams) {
                if (done_flags[i]) continue;
                RolloutSim& ws = sims_beam[i];
                if (player == 1) {
                    ws.apply_orders(1, cur_my[i]);
                    ws.apply_orders(2, cur_op[i]);
                } else {
                    ws.apply_orders(1, cur_op[i]);
                    ws.apply_orders(2, cur_my[i]);
                }
                ws.step_one_tick();
                for (int st = 0; st < std::max(0, step - 1); ++st) {
                    if (ws.done || ws.tick >= ws.max_ticks) break;
                    ws.step_one_tick();
                }
                cur_t[i] += static_cast<double>(step) * tick_dt;
                if (ws.done) {
                    done_flags[i] = 1;
                    term_vals[i] = (ws.winner == player) ? 2.0 : ((ws.winner == 0) ? 0.0 : -2.0);
                }
            }

            for (int i : active_beams) {
                if (done_flags[i]) {
                    traj_vals[i].push_back(term_vals[i]);
                } else {
                    double v = 0.0;
                    std::vector<OrderOut> next_my, next_op;
                    eval_and_decode_beam_step(
                        model, sims_beam[i], cur_t[i], player,
                        ctx.mx, ctx.my, ctx.omx, ctx.omy, !is_last,
                        v, next_my, next_op
                    );
                    traj_vals[i].push_back(v);
                    if (!is_last) {
                        cur_my[i] = std::move(next_my);
                        cur_op[i] = std::move(next_op);
                    }
                }
            }

            if (!is_last && prune_after > 0 &&
                static_cast<int>(s_idx + 1) == prune_after &&
                static_cast<int>(active_cands.size()) > prune_k) {
                std::vector<int> ranked_c = active_cands;
                std::vector<double> agg_cache(K, -1e30);
                for (int c_i : active_cands) agg_cache[c_i] = cand_agg(c_i);
                std::stable_sort(ranked_c.begin(), ranked_c.end(), [&](int a, int b) {
                    return agg_cache[a] > agg_cache[b];
                });
                std::vector<int> kept = {0};
                for (int c_i : ranked_c) {
                    if (std::find(kept.begin(), kept.end(), c_i) == kept.end()) {
                        kept.push_back(c_i);
                    }
                    if (static_cast<int>(kept.size()) >= prune_k) break;
                }
                active_cands = std::move(kept);
            }
        }

        std::vector<double> scores(K, -1e30);
        int best_c = active_cands[0];
        double best_sc = -1e30;
        for (int c_i : active_cands) {
            scores[c_i] = cand_agg(c_i);
            if (scores[c_i] > best_sc) {
                best_sc = scores[c_i];
                best_c = c_i;
            }
        }
        int pick_ci = 0;
        if (best_c != 0 && (scores[best_c] - scores[0]) >= beam_override_margin) {
            pick_ci = beam_cis[best_c];
        }
        return (pick_ci != 0) ? ctx.ordered[pick_ci].orders : ctx.ar_orders;
    }
};

} // namespace gen8
