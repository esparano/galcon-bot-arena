#include "wafflenn_core.hpp"
#include "wafflenn_obs.hpp"
#include <cstring>

namespace {
struct BotHandle {
    wafflenn::Model model;
    wafflenn::Observer observer;
};
} // namespace

extern "C" {

void* wafflenn_load(const char* nnw_path, const char* variant_path, const char* suffix) {
    auto* bh = new BotHandle();
    std::string vp = (variant_path && variant_path[0]) ? std::string(variant_path) : std::string();
    std::string sx = (suffix && suffix[0]) ? std::string(suffix) : std::string();
    bh->model.load_from_vex(std::string(nnw_path), vp, sx);
    return static_cast<void*>(bh);
}

void wafflenn_free(void* handle) {
    delete static_cast<BotHandle*>(handle);
}

void wafflenn_reset(void* handle) {
    static_cast<BotHandle*>(handle)->observer.reset();
}

void wafflenn_meta(void* handle, int* out_d, int* out_heads, int* out_layers, int* out_tf, int* out_gf) {
    auto* bh = static_cast<BotHandle*>(handle);
    if (out_d) *out_d = bh->model.d_model;
    if (out_heads) *out_heads = bh->model.heads;
    if (out_layers) *out_layers = bh->model.n_layers;
    if (out_tf) *out_tf = bh->model.tf;
    if (out_gf) *out_gf = bh->model.gf;
}

void wafflenn_forward(
    void* handle,
    int P, int F,
    const float* tok,
    const int32_t* ftgt,
    const uint8_t* selok,
    const float* glob,
    int margin_hold,
    int locked,
    int* out_target_slot,
    int* out_percent,
    uint8_t* out_selected,
    float* out_target_logits
) {
    auto* bh = static_cast<BotHandle*>(handle);
    auto res = bh->model.forward(P, F, tok, ftgt, selok, glob, margin_hold != 0, locked != 0);
    *out_target_slot = res.target_slot;
    *out_percent = res.percent;
    if (out_selected && !res.selected.empty()) {
        std::memcpy(out_selected, res.selected.data(), res.selected.size());
    }
    if (out_target_logits && !res.target_logits.empty()) {
        std::memcpy(out_target_logits, res.target_logits.data(), res.target_logits.size() * sizeof(float));
    }
}

// 100% standalone C++17 Observe + Forward + Order generation (zero Python!)
int wafflenn_act_raw(
    void* handle,
    int n_planets,
    const int32_t* p_id, const double* p_x, const double* p_y,
    const double* p_ships, const double* p_prod, const double* p_rad, const int32_t* p_owner,
    int n_fleets,
    const int32_t* f_id, const double* f_x, const double* f_y,
    const double* f_ships, const int32_t* f_owner, const int32_t* f_tgt, const double* f_rad,
    double width, double height, double speed, double match_t,
    int32_t player, int allow_redirect, int margin_hold, int locked,
    int max_orders,
    int32_t* out_kind, int32_t* out_src, int32_t* out_dst, int32_t* out_pct
) {
    auto* bh = static_cast<BotHandle*>(handle);
    std::vector<wafflenn::PlanetInput> pl(static_cast<size_t>(n_planets));
    for (int i = 0; i < n_planets; ++i) {
        pl[i] = {p_id[i], p_x[i], p_y[i], p_ships[i], p_prod[i], p_rad ? p_rad[i] : 0.0, p_owner[i]};
    }
    std::vector<wafflenn::FleetInput> fl(static_cast<size_t>(n_fleets));
    for (int i = 0; i < n_fleets; ++i) {
        fl[i] = {f_id[i], f_x[i], f_y[i], f_ships[i], f_owner[i], f_tgt[i], f_rad[i]};
    }
    auto orders = bh->observer.act(
        bh->model, pl.data(), n_planets, fl.data(), n_fleets,
        width, height, speed, match_t, player,
        allow_redirect != 0, margin_hold != 0, locked != 0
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
