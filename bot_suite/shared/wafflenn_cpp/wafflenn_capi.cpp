#include "wafflenn_core.hpp"
#include <cstring>

extern "C" {

void* wafflenn_load(const char* nnw_path, const char* variant_path, const char* suffix) {
    auto* m = new wafflenn::Model();
    std::string vp = (variant_path && variant_path[0]) ? std::string(variant_path) : std::string();
    std::string sx = (suffix && suffix[0]) ? std::string(suffix) : std::string();
    m->load_from_vex(std::string(nnw_path), vp, sx);
    return static_cast<void*>(m);
}

void wafflenn_free(void* handle) {
    delete static_cast<wafflenn::Model*>(handle);
}

void wafflenn_meta(void* handle, int* out_d, int* out_heads, int* out_layers, int* out_tf, int* out_gf) {
    auto* m = static_cast<wafflenn::Model*>(handle);
    if (out_d) *out_d = m->d_model;
    if (out_heads) *out_heads = m->heads;
    if (out_layers) *out_layers = m->n_layers;
    if (out_tf) *out_tf = m->tf;
    if (out_gf) *out_gf = m->gf;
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
    auto* m = static_cast<wafflenn::Model*>(handle);
    auto res = m->forward(P, F, tok, ftgt, selok, glob, margin_hold != 0, locked != 0);
    *out_target_slot = res.target_slot;
    *out_percent = res.percent;
    if (out_selected && !res.selected.empty()) {
        std::memcpy(out_selected, res.selected.data(), res.selected.size());
    }
    if (out_target_logits && !res.target_logits.empty()) {
        std::memcpy(out_target_logits, res.target_logits.data(), res.target_logits.size() * sizeof(float));
    }
}

} // extern "C"
