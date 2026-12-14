#pragma once
// Standalone C++17 implementation of AClaybrook's Search v4 (`GalconGen8MCTSAgent`,
// `AClaybrook/galcon@b08bff6`): board-size-aware batched PUCT over Gen 8 macro actions,
// with policy continuation in the tree and Search v3 fallback above 20 planets.

#include "gen8_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gen8 {

static constexpr double kStepRefCrossTicks = 57.7;
static constexpr double kStepTicksPerExtra = 8.3;

static inline int board_step_ticks(double width, double height, double fleet_speed, double tick_dt) {
    double cross = std::hypot(width, height) / std::max(1e-6, fleet_speed * tick_dt);
    int st = static_cast<int>(std::llround(4.0 + (cross - kStepRefCrossTicks) / kStepTicksPerExtra));
    return std::min(8, std::max(3, st));
}

class MCTSAgent : public SearchAgent {
public:
    int sims = 24;
    double c_puct = 1.25;
    int leaf_batch = 8;
    int max_depth = 3; // <= 0 means unlimited depth (no leaf SimState cleanup on depth cap)
    int step_ticks = 0; // 0 = auto from board_step_ticks
    double override_margin = 0.03;
    double early_stop_margin = 0.30;
    double decided_value = 0.92;
    double virtual_loss = 0.5;
    double prior_temp = 1.0;
    bool interior_hold = false;
    bool opp_decoupled = false;
    int v3_above_planets = 20;

private:
    struct Node {
        RolloutSim sim;
        int depth = 0;
        double t = 0.0;
        bool terminal = false;
        double value = 0.0;

        std::vector<std::vector<OrderOut>> my_acts;
        std::vector<double> my_P;
        std::vector<double> my_N;
        std::vector<double> my_W;
        std::vector<double> my_pend;

        std::vector<std::vector<OrderOut>> op_acts;
        std::vector<double> op_P;
        std::vector<double> op_N;
        std::vector<double> op_W;
        std::vector<double> op_pend;

        int N = 0;
        std::map<std::pair<int, int>, std::unique_ptr<Node>> children;

        void set_actions(
            std::vector<std::vector<OrderOut>> ma,
            std::vector<double> mp,
            std::vector<std::vector<OrderOut>> oa,
            std::vector<double> op
        ) {
            my_acts = std::move(ma);
            my_P = std::move(mp);
            op_acts = std::move(oa);
            op_P = std::move(op);
            my_N.assign(my_acts.size(), 0.0);
            my_W.assign(my_acts.size(), 0.0);
            my_pend.assign(my_acts.size(), 0.0);
            op_N.assign(op_acts.size(), 0.0);
            op_W.assign(op_acts.size(), 0.0);
            op_pend.assign(op_acts.size(), 0.0);
        }

        bool expandable() const {
            return !terminal && !my_acts.empty();
        }
    };

    static std::pair<int, int> select_edge(const Node& nd, double c_puct_v, double vl) {
        double sq = std::sqrt(static_cast<double>(std::max(1, nd.N)));
        int best_a = 0;
        double best_ua = -1e30;
        for (int a = 0; a < static_cast<int>(nd.my_acts.size()); ++a) {
            double n_eff = nd.my_N[a] + nd.my_pend[a];
            double q = (n_eff > 0.0) ? ((nd.my_W[a] - vl * nd.my_pend[a]) / n_eff) : nd.value;
            double u = q + c_puct_v * nd.my_P[a] * sq / (1.0 + n_eff);
            if (u > best_ua) {
                best_ua = u;
                best_a = a;
            }
        }
        if (nd.op_acts.size() <= 1) return {best_a, 0};
        int best_b = 0;
        double best_ub = -1e30;
        for (int b = 0; b < static_cast<int>(nd.op_acts.size()); ++b) {
            double o_eff = nd.op_N[b] + nd.op_pend[b];
            double qo = (o_eff > 0.0) ? ((-nd.op_W[b] - vl * nd.op_pend[b]) / o_eff) : (-nd.value);
            double u = qo + c_puct_v * nd.op_P[b] * sq / (1.0 + o_eff);
            if (u > best_ub) {
                best_ub = u;
                best_b = b;
            }
        }
        return {best_a, best_b};
    }

    using PathStep = std::tuple<Node*, int, int>;

    static void mark_path(const std::vector<PathStep>& path, double delta) {
        for (const auto& st : path) {
            Node* nd = std::get<0>(st);
            nd->my_pend[std::get<1>(st)] += delta;
            nd->op_pend[std::get<2>(st)] += delta;
        }
    }

    static void backup_path(const std::vector<PathStep>& path, double v) {
        for (const auto& st : path) {
            Node* nd = std::get<0>(st);
            int a = std::get<1>(st);
            int b = std::get<2>(st);
            nd->N += 1;
            nd->my_N[a] += 1.0;
            nd->my_W[a] += v;
            nd->op_N[b] += 1.0;
            nd->op_W[b] += v;
        }
    }

    bool should_stop(const Node& root) const {
        std::vector<double> qs;
        for (size_t i = 0; i < root.my_N.size(); ++i) {
            if (root.my_N[i] > 0.0) qs.push_back(root.my_W[i] / root.my_N[i]);
        }
        if (qs.size() < 2) return false;
        double qmin = *std::min_element(qs.begin(), qs.end());
        double qmax = *std::max_element(qs.begin(), qs.end());
        if (qmin > decided_value || qmax < -decided_value) return true;
        std::sort(qs.begin(), qs.end(), std::greater<double>());
        return (qs[0] - qs[1]) >= early_stop_margin;
    }

    Node* new_child(Node* parent, int a, int b, int player, int step, double dt_step) const {
        auto child = std::make_unique<Node>();
        child->sim = parent->sim;
        child->depth = parent->depth + 1;
        child->t = parent->t + dt_step;
        if (player == 1) {
            child->sim.apply_orders(1, parent->my_acts[a]);
            child->sim.apply_orders(2, parent->op_acts[b]);
        } else {
            child->sim.apply_orders(1, parent->op_acts[b]);
            child->sim.apply_orders(2, parent->my_acts[a]);
        }
        for (int s = 0; s < step && !child->sim.done; ++s) {
            child->sim.step_one_tick();
        }
        Node* raw = child.get();
        parent->children[{a, b}] = std::move(child);
        return raw;
    }

    void expand_leaf(
        const Model& model,
        Node* nd,
        int player,
        bool mx, bool my,
        bool omx, bool omy
    ) const {
        if (nd->sim.done) {
            nd->terminal = true;
            nd->value = (nd->sim.winner == player) ? 2.0 : ((nd->sim.winner == 0) ? 0.0 : -2.0);
            nd->sim.release_state();
            return;
        }
        const int opp = (player == 1) ? 2 : 1;
        std::vector<FleetInput> fl_in;
        nd->sim.to_fleet_inputs(fl_in);
        const int n_pl = static_cast<int>(nd->sim.planets.size());
        const int n_fl = static_cast<int>(fl_in.size());

        // Encode our perspective -> value + greedy policy move
        EncodedState my_enc = extract_gen7_state(
            nd->sim.planets.data(), n_pl, fl_in.data(), n_fl,
            nd->sim.width, nd->sim.height, nd->sim.fleet_speed,
            nd->sim.tick, nd->sim.tick_dt, nd->sim.max_ticks,
            player, nd->sim.allow_redirect, mx, my, kMaxFleets
        );
        AugmentedState my_aug = augment_gen8(my_enc, model.pair_dim, model.use_v2_norm);
        std::vector<float> my_hcls, my_hent;
        model.encode(my_aug, my_hcls, my_hent);
        float v_my = model.decode_value_only(my_hcls.data(), my_hent.data(), my_enc.T, wdl_temp);

        double vw = (nd->t < kOpeningSwapT) ? val_weight_open : val_weight;
        double heur = nd->sim.eval_heuristic(player, heur_horizon);
        nd->value = vw * static_cast<double>(v_my) + (1.0 - vw) * heur;

        if (max_depth > 0 && nd->depth >= max_depth) {
            nd->sim.release_state();
            return;
        }

        int k_max = effective_k_max(model, static_cast<double>(nd->sim.tick) * nd->sim.tick_dt);

        // Decode our interior move
        std::vector<OrderOut> my_ar;
        double my_g = 0.0;
        bool my_lt = false;
        for (int i = 0; i < my_enc.P; ++i) if (my_enc.legal_targets[i]) { my_lt = true; break; }
        if (my_enc.P > 0 && my_lt) {
            DecodeARResult dec = decode_ar_suborders(model, my_enc, my_aug, my_hcls, my_hent, k_max);
            my_g = static_cast<double>(sigmoid_f(dec.first_gate_logit));
            if (!dec.suborders.empty()) {
                my_ar = decode_suborders_to_orders(my_enc, dec.suborders, fl_in.data(), n_fl);
            }
        }
        std::vector<std::vector<OrderOut>> my_acts;
        std::vector<double> my_P;
        if (my_ar.empty() || !interior_hold) {
            my_acts = {my_ar};
            my_P = {1.0};
        } else {
            my_acts = {my_ar, {}};
            my_P = {my_g, 1.0 - my_g};
        }

        // Decode opponent interior move
        std::vector<OrderOut> op_ar;
        double op_g = 0.0;
        EncodedState op_enc = extract_gen7_state(
            nd->sim.planets.data(), n_pl, fl_in.data(), n_fl,
            nd->sim.width, nd->sim.height, nd->sim.fleet_speed,
            nd->sim.tick, nd->sim.tick_dt, nd->sim.max_ticks,
            opp, nd->sim.allow_redirect, omx, omy, kMaxFleets
        );
        bool op_lt = false;
        for (int i = 0; i < op_enc.P; ++i) if (op_enc.legal_targets[i]) { op_lt = true; break; }
        if (op_enc.P > 0 && op_lt) {
            AugmentedState op_aug = augment_gen8(op_enc, model.pair_dim, model.use_v2_norm);
            std::vector<float> op_hcls, op_hent;
            model.encode(op_aug, op_hcls, op_hent);
            DecodeARResult dec = decode_ar_suborders(model, op_enc, op_aug, op_hcls, op_hent, k_max);
            op_g = static_cast<double>(sigmoid_f(dec.first_gate_logit));
            if (!dec.suborders.empty()) {
                op_ar = decode_suborders_to_orders(op_enc, dec.suborders, fl_in.data(), n_fl);
            }
        }
        std::vector<std::vector<OrderOut>> op_acts;
        std::vector<double> op_P;
        if (!opp_decoupled || op_ar.empty()) {
            op_acts = {op_ar};
            op_P = {1.0};
        } else {
            op_acts = {op_ar, {}};
            op_P = {op_g, 1.0 - op_g};
        }
        nd->set_actions(std::move(my_acts), std::move(my_P), std::move(op_acts), std::move(op_P));
    }

public:
    std::vector<OrderOut> act_mcts(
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
        if (v3_above_planets > 0 && n_planets > v3_above_planets) {
            return act_search(
                model, planets, n_planets, fleets, n_fleets,
                fl_unit_counts, units_flat,
                width, height, speed, tick, tick_dt, max_ticks,
                player, allow_redirect, next_fleet_id, single_owner_seconds
            );
        }

        RootSearchCtx ctx = build_search_root(
            model, planets, n_planets, fleets, n_fleets,
            width, height, speed, tick, tick_dt, max_ticks,
            player, allow_redirect
        );
        if (ctx.early_return) return ctx.early_orders;

        const int step = (step_ticks > 0) ? step_ticks : board_step_ticks(width, height, speed, tick_dt);
        const double dt_step = static_cast<double>(step) * tick_dt;
        const double pt = std::max(1e-3, prior_temp);

        std::vector<std::vector<OrderOut>> my_acts;
        std::vector<double> my_P(ctx.ordered.size(), 0.0);
        double max_rel = -1e30;
        for (const auto& c : ctx.ordered) {
            my_acts.push_back(c.orders);
            double r = c.rel_lp / pt;
            if (r > max_rel) max_rel = r;
        }
        double sum_p = 0.0;
        for (size_t i = 0; i < ctx.ordered.size(); ++i) {
            my_P[i] = std::exp(ctx.ordered[i].rel_lp / pt - max_rel);
            sum_p += my_P[i];
        }
        for (double& p : my_P) p /= sum_p;

        std::vector<std::vector<OrderOut>> op_acts;
        std::vector<double> op_P;
        if (opp_decoupled && !ctx.opp_orders.empty()) {
            double g = static_cast<double>(sigmoid_f(ctx.opp_gate0_logit));
            op_acts = {ctx.opp_orders, {}};
            op_P = {g, 1.0 - g};
        } else {
            op_acts = {ctx.opp_orders};
            op_P = {1.0};
        }

        Node root;
        root.sim.init_from_inputs(
            planets, n_planets, fleets, n_fleets,
            fl_unit_counts, units_flat,
            width, height, speed, tick, tick_dt, max_ticks, allow_redirect, next_fleet_id,
            single_owner_seconds
        );
        root.depth = 0;
        root.t = ctx.match_t;
        root.set_actions(std::move(my_acts), std::move(my_P), std::move(op_acts), std::move(op_P));

        // Batch 1: evaluate every root candidate against opponent's policy reply
        const int C = static_cast<int>(ctx.ordered.size());
        for (int a = 0; a < C; ++a) {
            Node* kid = new_child(&root, a, 0, player, step, dt_step);
            expand_leaf(model, kid, player, ctx.mx, ctx.my, ctx.omx, ctx.omy);
            backup_path({{&root, a, 0}}, kid->value);
        }
        int done = C;

        while (done < sims && !should_stop(root)) {
            std::vector<std::vector<PathStep>> paths;
            std::vector<Node*> new_leaves;
            std::vector<std::pair<std::vector<PathStep>, double>> known;
            std::unordered_set<Node*> pending;

            int batch_n = std::min(leaf_batch, sims - done);
            for (int bi = 0; bi < batch_n; ++bi) {
                std::vector<PathStep> path;
                Node* nd = &root;
                bool collided = false;
                while (true) {
                    auto ab = select_edge(*nd, c_puct, virtual_loss);
                    int a = ab.first, b = ab.second;
                    path.emplace_back(nd, a, b);
                    auto it = nd->children.find({a, b});
                    if (it == nd->children.end()) {
                        Node* child = new_child(nd, a, b, player, step, dt_step);
                        new_leaves.push_back(child);
                        pending.insert(child);
                        paths.push_back(path);
                        break;
                    }
                    Node* child = it->second.get();
                    if (pending.find(child) != pending.end()) {
                        collided = true;
                        break;
                    }
                    if (!child->expandable()) {
                        known.emplace_back(path, child->value);
                        break;
                    }
                    nd = child;
                }
                if (collided) break;
                mark_path(path, +1.0);
                ++done;
            }
            if (new_leaves.empty() && known.empty()) break;

            for (size_t i = 0; i < new_leaves.size(); ++i) {
                expand_leaf(model, new_leaves[i], player, ctx.mx, ctx.my, ctx.omx, ctx.omy);
                mark_path(paths[i], -1.0);
                backup_path(paths[i], new_leaves[i]->value);
            }
            for (const auto& kv : known) {
                mark_path(kv.first, -1.0);
                backup_path(kv.first, kv.second);
            }
        }

        // Lexsort by (my_N, q) ascending -> pick last
        std::vector<double> q(C, -1e30);
        int best = 0;
        for (int i = 0; i < C; ++i) {
            if (root.my_N[i] > 0.0) q[i] = root.my_W[i] / root.my_N[i];
            if (i > 0) {
                if (root.my_N[i] > root.my_N[best] ||
                    (root.my_N[i] == root.my_N[best] && q[i] >= q[best])) {
                    best = i;
                }
            }
        }
        int pick = (best != 0 && (q[best] - q[0]) >= override_margin) ? best : 0;
        return (pick != 0) ? ctx.ordered[pick].orders : ctx.ar_orders;
    }
};

} // namespace gen8
