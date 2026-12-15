#include "gen8_core.hpp"
#include "gen8_search.hpp"
#include "gen8_mcts.hpp"
#include "gen8_beam.hpp"
#include <cstring>

namespace {
struct Gen8Handle {
    gen8::Model model;
    gen8::BeamSearchAgent agent;
};
} // namespace

extern "C" {

void* gen8_load(const char* bin_path) {
    auto* h = new Gen8Handle();
    h->model.load_from_bin(std::string(bin_path));
    h->agent.configure_for_model(h->model);
    return static_cast<void*>(h);
}

void gen8_free(void* handle) {
    delete static_cast<Gen8Handle*>(handle);
}

void gen8_reset(void* handle) {
    static_cast<Gen8Handle*>(handle)->agent.reset();
}

void gen8_set_mcts_max_depth(void* handle, int max_depth) {
    static_cast<Gen8Handle*>(handle)->agent.max_depth = max_depth;
}

void gen8_eval_state(
    void* handle,
    int n_planets,
    const int32_t* p_id, const int32_t* p_owner, const double* p_ships,
    const double* p_x, const double* p_y, const double* p_prod, const double* p_rad,
    int n_fleets,
    const int32_t* f_id, const int32_t* f_owner, const double* f_ships,
    const double* f_x, const double* f_y, const int32_t* f_src, const int32_t* f_tgt, const double* f_rad,
    double width, double height, double speed, int tick, double tick_dt, int max_ticks,
    int player, int allow_redirect, int mx, int my,
    float* out_value, float* out_gate0, float* out_tgt0
) {
    auto* h = static_cast<Gen8Handle*>(handle);
    std::vector<gen8::PlanetInput> pl(n_planets);
    for (int i = 0; i < n_planets; ++i) {
        pl[i] = {p_id[i], p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_rad[i]};
    }
    std::vector<gen8::FleetInput> fl(n_fleets);
    for (int i = 0; i < n_fleets; ++i) {
        fl[i] = {f_id[i], f_owner[i], f_ships[i], f_x[i], f_y[i], f_src[i], f_tgt[i], f_rad[i]};
    }
    auto enc = gen8::extract_gen7_state(
        pl.data(), n_planets, fl.data(), n_fleets,
        width, height, speed, tick, tick_dt, max_ticks,
        player, allow_redirect != 0, mx != 0, my != 0,
        h->model.use_v2_norm ? gen8::kMaxFleets : 0
    );
    auto aug = gen8::augment_gen8(enc, h->model.pair_dim, h->model.use_v2_norm);
    std::vector<float> h_cls, h_ent;
    h->model.encode(aug, h_cls, h_ent);
    if (out_value) *out_value = h->model.decode_value_only(h_cls.data(), h_ent.data(), enc.T, 1.0f);
    double match_t = static_cast<double>(tick) * tick_dt;
    int k_max = h->agent.effective_k_max(h->model, match_t);
    auto dec = h->agent.decode_ar_suborders(h->model, enc, aug, h_cls, h_ent, k_max);
    if (out_gate0) *out_gate0 = dec.first_gate_logit;
    if (out_tgt0 && !dec.first_tgt_logits.empty()) {
        std::memcpy(out_tgt0, dec.first_tgt_logits.data(), dec.first_tgt_logits.size() * sizeof(float));
    }
}

int gen8_pure_act(
    void* handle,
    int n_planets,
    const int32_t* p_id, const int32_t* p_owner, const double* p_ships,
    const double* p_x, const double* p_y, const double* p_prod, const double* p_rad,
    int n_fleets,
    const int32_t* f_id, const int32_t* f_owner, const double* f_ships,
    const double* f_x, const double* f_y, const int32_t* f_src, const int32_t* f_tgt, const double* f_rad,
    double width, double height, double speed, int tick, double tick_dt, int max_ticks,
    int player, int allow_redirect,
    int max_orders,
    int32_t* out_kind, int32_t* out_src, int32_t* out_dst, int32_t* out_pct
) {
    auto* h = static_cast<Gen8Handle*>(handle);
    std::vector<gen8::PlanetInput> pl(n_planets);
    for (int i = 0; i < n_planets; ++i) {
        pl[i] = {p_id[i], p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_rad[i]};
    }
    std::vector<gen8::FleetInput> fl(n_fleets);
    for (int i = 0; i < n_fleets; ++i) {
        fl[i] = {f_id[i], f_owner[i], f_ships[i], f_x[i], f_y[i], f_src[i], f_tgt[i], f_rad[i]};
    }
    auto orders = h->agent.PureAgent::act(
        h->model, pl.data(), n_planets, fl.data(), n_fleets,
        width, height, speed, tick, tick_dt, max_ticks,
        player, allow_redirect != 0
    );
    int n = static_cast<int>(orders.size());
    if (n > max_orders) n = max_orders;
    for (int i = 0; i < n; ++i) {
        out_kind[i] = orders[i].kind;
        out_src[i] = orders[i].src_id;
        out_dst[i] = orders[i].dst_id;
        out_pct[i] = orders[i].percent;
    }
    return n;
}

int gen8_search_act(
    void* handle,
    int n_planets,
    const int32_t* p_id, const int32_t* p_owner, const double* p_ships,
    const double* p_x, const double* p_y, const double* p_prod, const double* p_rad,
    int n_fleets,
    const int32_t* f_id, const int32_t* f_owner, const double* f_ships,
    const double* f_x, const double* f_y, const int32_t* f_src, const int32_t* f_tgt, const double* f_rad,
    const int32_t* f_ucnt,
    const double* ux, const double* uy, const double* uhx, const double* uhy,
    int total_units,
    double width, double height, double speed, int tick, double tick_dt, int max_ticks,
    int player, int allow_redirect, int next_fleet_id, double single_owner_seconds,
    int max_orders,
    int32_t* out_kind, int32_t* out_src, int32_t* out_dst, int32_t* out_pct
) {
    auto* h = static_cast<Gen8Handle*>(handle);
    std::vector<gen8::PlanetInput> pl(n_planets);
    for (int i = 0; i < n_planets; ++i) {
        pl[i] = {p_id[i], p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_rad[i]};
    }
    std::vector<gen8::FleetInput> fl(n_fleets);
    for (int i = 0; i < n_fleets; ++i) {
        fl[i] = {f_id[i], f_owner[i], f_ships[i], f_x[i], f_y[i], f_src[i], f_tgt[i], f_rad[i]};
    }
    std::vector<gen8::SimUnitInput> units;
    const gen8::SimUnitInput* u_ptr = nullptr;
    if (f_ucnt && ux && uy && uhx && uhy && total_units > 0) {
        units.resize(total_units);
        for (int u = 0; u < total_units; ++u) {
            units[u] = {ux[u], uy[u], uhx[u], uhy[u]};
        }
        u_ptr = units.data();
    }
    auto orders = h->agent.act_search(
        h->model, pl.data(), n_planets, fl.data(), n_fleets,
        u_ptr ? f_ucnt : nullptr, u_ptr,
        width, height, speed, tick, tick_dt, max_ticks,
        player, allow_redirect != 0, next_fleet_id, single_owner_seconds
    );
    int n = static_cast<int>(orders.size());
    if (n > max_orders) n = max_orders;
    for (int i = 0; i < n; ++i) {
        out_kind[i] = orders[i].kind;
        out_src[i] = orders[i].src_id;
        out_dst[i] = orders[i].dst_id;
        out_pct[i] = orders[i].percent;
    }
    return n;
}

int gen8_mcts_act(
    void* handle,
    int n_planets,
    const int32_t* p_id, const int32_t* p_owner, const double* p_ships,
    const double* p_x, const double* p_y, const double* p_prod, const double* p_rad,
    int n_fleets,
    const int32_t* f_id, const int32_t* f_owner, const double* f_ships,
    const double* f_x, const double* f_y, const int32_t* f_src, const int32_t* f_tgt, const double* f_rad,
    const int32_t* f_ucnt,
    const double* ux, const double* uy, const double* uhx, const double* uhy,
    int total_units,
    double width, double height, double speed, int tick, double tick_dt, int max_ticks,
    int player, int allow_redirect, int next_fleet_id, double single_owner_seconds,
    int max_orders,
    int32_t* out_kind, int32_t* out_src, int32_t* out_dst, int32_t* out_pct
) {
    auto* h = static_cast<Gen8Handle*>(handle);
    std::vector<gen8::PlanetInput> pl(n_planets);
    for (int i = 0; i < n_planets; ++i) {
        pl[i] = {p_id[i], p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_rad[i]};
    }
    std::vector<gen8::FleetInput> fl(n_fleets);
    for (int i = 0; i < n_fleets; ++i) {
        fl[i] = {f_id[i], f_owner[i], f_ships[i], f_x[i], f_y[i], f_src[i], f_tgt[i], f_rad[i]};
    }
    std::vector<gen8::SimUnitInput> units;
    const gen8::SimUnitInput* u_ptr = nullptr;
    if (f_ucnt && ux && uy && uhx && uhy && total_units > 0) {
        units.resize(total_units);
        for (int u = 0; u < total_units; ++u) {
            units[u] = {ux[u], uy[u], uhx[u], uhy[u]};
        }
        u_ptr = units.data();
    }
    auto orders = h->agent.act_mcts(
        h->model, pl.data(), n_planets, fl.data(), n_fleets,
        u_ptr ? f_ucnt : nullptr, u_ptr,
        width, height, speed, tick, tick_dt, max_ticks,
        player, allow_redirect != 0, next_fleet_id, single_owner_seconds
    );
    int n = static_cast<int>(orders.size());
    if (n > max_orders) n = max_orders;
    for (int i = 0; i < n; ++i) {
        out_kind[i] = orders[i].kind;
        out_src[i] = orders[i].src_id;
        out_dst[i] = orders[i].dst_id;
        out_pct[i] = orders[i].percent;
    }
    return n;
}

int gen8_beam_act(
    void* handle,
    int n_planets,
    const int32_t* p_id, const int32_t* p_owner, const double* p_ships,
    const double* p_x, const double* p_y, const double* p_prod, const double* p_rad,
    int n_fleets,
    const int32_t* f_id, const int32_t* f_owner, const double* f_ships,
    const double* f_x, const double* f_y, const int32_t* f_src, const int32_t* f_tgt, const double* f_rad,
    const int32_t* f_ucnt,
    const double* ux, const double* uy, const double* uhx, const double* uhy,
    int total_units,
    double width, double height, double speed, int tick, double tick_dt, int max_ticks,
    int player, int allow_redirect, int next_fleet_id, double single_owner_seconds,
    int max_orders,
    int32_t* out_kind, int32_t* out_src, int32_t* out_dst, int32_t* out_pct
) {
    auto* h = static_cast<Gen8Handle*>(handle);
    std::vector<gen8::PlanetInput> pl(n_planets);
    for (int i = 0; i < n_planets; ++i) {
        pl[i] = {p_id[i], p_owner[i], p_ships[i], p_x[i], p_y[i], p_prod[i], p_rad[i]};
    }
    std::vector<gen8::FleetInput> fl(n_fleets);
    for (int i = 0; i < n_fleets; ++i) {
        fl[i] = {f_id[i], f_owner[i], f_ships[i], f_x[i], f_y[i], f_src[i], f_tgt[i], f_rad[i]};
    }
    std::vector<gen8::SimUnitInput> units;
    const gen8::SimUnitInput* u_ptr = nullptr;
    if (f_ucnt && ux && uy && uhx && uhy && total_units > 0) {
        units.resize(total_units);
        for (int u = 0; u < total_units; ++u) {
            units[u] = {ux[u], uy[u], uhx[u], uhy[u]};
        }
        u_ptr = units.data();
    }
    auto orders = h->agent.act_beam(
        h->model, pl.data(), n_planets, fl.data(), n_fleets,
        u_ptr ? f_ucnt : nullptr, u_ptr,
        width, height, speed, tick, tick_dt, max_ticks,
        player, allow_redirect != 0, next_fleet_id, single_owner_seconds
    );
    int n = static_cast<int>(orders.size());
    if (n > max_orders) n = max_orders;
    for (int i = 0; i < n; ++i) {
        out_kind[i] = orders[i].kind;
        out_src[i] = orders[i].src_id;
        out_dst[i] = orders[i].dst_id;
        out_pct[i] = orders[i].percent;
    }
    return n;
}

} // extern "C"
