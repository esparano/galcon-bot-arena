#pragma once
// Standalone C++17 inference engine for Waffle's Galcon Transformer bots:
//   - wafflenn_im5_ctl (TF=38, GF=10, D=96, HEADS=4, LAYERS=2)
//   - wafflenn_im7_ctl (TF=38, GF=10, D=96, HEADS=4, LAYERS=2)
//   - wafflenn_av1_s5  (TF=73, GF=21, D=96, HEADS=4, LAYERS=2)
//   - wafflenn_expand1 (TF=73, GF=21, D=96, HEADS=4, LAYERS=2, locked=true)
//   - wafflenn_ce1b    (TF=73, GF=33, D=96, HEADS=4, LAYERS=2, fleet_rel=true)
//   - wafflenn_nore1b  (TF=73, GF=33, D=96, HEADS=4, LAYERS=2, fleet_rel=true, no_own=true)
//
// Zero external dependencies. Directly loads Waffle's int8-packed `nnw.vex`
// weights (and optional variant file like `nnwex.vex`) and executes the exact
// pre-norm Transformer + distance/edge biases + Target/Hold/Selection/Percent
// policy heads matching `nn.vex:Forward` and Python `WaffleNNModel.forward`.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace wafflenn {

struct ForwardResult {
    int target_slot = -1;            // 0..P-1, or -1 for hold
    int percent = 100;               // 5..100 in steps of 5 (100 on hold)
    std::vector<uint8_t> selected;   // length P + F (0 or 1)
    std::vector<float> target_logits;// length P + 1 (P planets, then hold)
};

struct LinearLayer {
    int nin = 0;
    int nout = 0;
    std::vector<float> w; // row-major [nin, nout]
    std::vector<float> b; // [nout]
};

struct TransformerLayer {
    LinearLayer qkv;  // [D, 3*D] (Q scaled by 1/sqrt(dh))
    LinearLayer out;  // [D, D]
    LinearLayer mlp0; // [D, 4*D]
    LinearLayer mlp1; // [4*D, D]
};

class Model {
public:
    int d_model = 96;
    int heads = 4;
    int n_layers = 2;
    int dh = 24;
    int tf = 38;
    int gf = 10;
    int g3r = 0;

    LinearLayer tok0, tok1, glob0, glob1;
    std::vector<TransformerLayer> layers;
    std::vector<std::vector<float>> ln_gamma, ln_beta;
    std::vector<float> w_slope, w_rel_ft, w_rel_tf;
    LinearLayer tgt0, tgt1, hold0, hold1, pct0, pct1;
    std::vector<float> w_sel_own, w_sel_tgt, w_sel_prod, w_sel_ex; // [D,D], [D,D], [D,D], [4,D]
    std::vector<float> b_sel0;
    LinearLayer sel1; // [D, 4]

    static inline float gelu_scalar(float x) {
        constexpr float kInvSqrt2 = 0.7071067811865475244f;
        return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
    }

    static void linear_add_bias(
        const float* x, int rows,
        const LinearLayer& L,
        float* y
    ) {
        const int nin = L.nin;
        const int nout = L.nout;
        const float* W = L.w.data();
        const float* B = L.b.data();
        for (int r = 0; r < rows; ++r) {
            float* yr = y + r * nout;
            std::memcpy(yr, B, sizeof(float) * static_cast<size_t>(nout));
            const float* xr = x + r * nin;
            for (int i = 0; i < nin; ++i) {
                const float xi = xr[i];
                if (xi == 0.0f) continue;
                const float* wi = W + i * nout;
                for (int o = 0; o < nout; ++o) {
                    yr[o] += xi * wi[o];
                }
            }
        }
    }

    static void matmul_accum(
        const float* x, int rows, int nin,
        const float* W, int nout,
        float* y
    ) {
        for (int r = 0; r < rows; ++r) {
            float* yr = y + r * nout;
            const float* xr = x + r * nin;
            for (int i = 0; i < nin; ++i) {
                const float xi = xr[i];
                if (xi == 0.0f) continue;
                const float* wi = W + i * nout;
                for (int o = 0; o < nout; ++o) {
                    yr[o] += xi * wi[o];
                }
            }
        }
    }

    static void layernorm(
        const float* x, int rows, int d,
        const float* gamma, const float* beta,
        float* y
    ) {
        const float inv_d = 1.0f / static_cast<float>(d);
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + r * d;
            float* yr = y + r * d;
            float mean = 0.0f;
            for (int i = 0; i < d; ++i) mean += xr[i];
            mean *= inv_d;
            float var = 0.0f;
            for (int i = 0; i < d; ++i) {
                float c = xr[i] - mean;
                var += c * c;
            }
            var *= inv_d;
            float inv_std = 1.0f / std::sqrt(var + 1e-5f);
            for (int i = 0; i < d; ++i) {
                yr[i] = (xr[i] - mean) * inv_std * gamma[i] + beta[i];
            }
        }
    }

    static int margin_target(const std::vector<float>& tl, int P) {
        if (P <= 0) return -1;
        int best = 0;
        for (int i = 1; i < P; ++i) {
            if (tl[i] > tl[best]) best = i;
        }
        double hold_l = static_cast<double>(tl[P]);
        if (static_cast<double>(tl[best]) - hold_l > 50.0) return best;
        double z = 0.0;
        for (int i = 0; i < P; ++i) {
            z += std::exp(static_cast<double>(tl[i]) - hold_l);
        }
        return (z <= 1.0) ? -1 : best;
    }

    void load_from_vex(const std::string& nnw_path, const std::string& variant_path = "", const std::string& suffix = "") {
        std::unordered_map<std::string, double> consts;
        std::unordered_map<std::string, std::vector<double>> arrs;
        parse_vex_file(nnw_path, consts, arrs);

        d_model = static_cast<int>(std::llround(consts.at("D")));
        heads = static_cast<int>(std::llround(consts.at("HEADS")));
        n_layers = static_cast<int>(std::llround(consts.at("LAYERS")));
        dh = d_model / heads;
        tf = static_cast<int>(std::llround(consts.at("TF")));
        gf = consts.count("GF") ? static_cast<int>(std::llround(consts.at("GF"))) : 10;
        g3r = consts.count("G3R") ? static_cast<int>(std::llround(consts.at("G3R"))) : 0;

        const auto& wlt_d = arrs.at("WLT");
        const auto& wso_d = arrs.at("WSO");

        std::unordered_map<std::string, double> vconsts;
        std::unordered_map<std::string, std::vector<double>> varrs;
        const auto* src_arrs = &arrs;
        std::string sfx = "";
        if (!variant_path.empty()) {
            parse_vex_file(variant_path, vconsts, varrs);
            src_arrs = &varrs;
            sfx = suffix;
        }

        const auto& wp = src_arrs->at("WP" + sfx);
        const auto& wsc = src_arrs->at("WSC" + sfx);
        const auto& wb = src_arrs->at("WB" + sfx);
        const auto& wln = src_arrs->at("WLN" + sfx);
        const auto& wslope = src_arrs->at("WSLOPE" + sfx);
        const auto& wrel = src_arrs->at("WREL" + sfx);

        const int n_linear = static_cast<int>(wlt_d.size()) / 4;
        size_t total_weights = 0;
        for (int k = 0; k < n_linear; ++k) {
            int nin = 4 * static_cast<int>(std::llround(wlt_d[k * 4]));
            int nout = 4 * static_cast<int>(std::llround(wlt_d[k * 4 + 1]));
            total_weights += static_cast<size_t>(nin) * static_cast<size_t>(nout);
        }

        // Unpack 3 bytes per 24-bit float in WP
        std::vector<uint8_t> q_flat(wp.size() * 3, 0);
        for (size_t i = 0; i < wp.size(); ++i) {
            int64_t p = static_cast<int64_t>(std::llround(wp[i]));
            q_flat[i * 3 + 0] = static_cast<uint8_t>(p & 0xFF);
            q_flat[i * 3 + 1] = static_cast<uint8_t>((p >> 8) & 0xFF);
            q_flat[i * 3 + 2] = static_cast<uint8_t>((p >> 16) & 0xFF);
        }
        if (q_flat.size() < total_weights) {
            throw std::runtime_error("WP shorter than total_weights");
        }

        std::vector<LinearLayer> lin(static_cast<size_t>(n_linear));
        for (int k = 0; k < n_linear; ++k) {
            int nin4 = static_cast<int>(std::llround(wlt_d[k * 4]));
            int nout4 = static_cast<int>(std::llround(wlt_d[k * 4 + 1]));
            size_t qo = static_cast<size_t>(std::llround(wlt_d[k * 4 + 2]));
            size_t bo = static_cast<size_t>(std::llround(wlt_d[k * 4 + 3]));
            size_t so = static_cast<size_t>(std::llround(wso_d[k]));
            int nin = 4 * nin4;
            int nout = 4 * nout4;
            lin[k].nin = nin;
            lin[k].nout = nout;
            lin[k].w.assign(static_cast<size_t>(nin) * static_cast<size_t>(nout), 0.0f);
            lin[k].b.resize(static_cast<size_t>(nout));
            for (int o = 0; o < nout; ++o) lin[k].b[o] = static_cast<float>(wb[bo + o]);

            // Exact match to nn.vex:Init & model.py:_unpack_one_net:
            // blk = ob * nin4 + ib; e = ei * 4 + eo -> row = 4*ib + ei, col = 4*ob + eo
            for (int ob = 0; ob < nout4; ++ob) {
                for (int ib = 0; ib < nin4; ++ib) {
                    size_t blk = static_cast<size_t>(ob) * nin4 + ib;
                    float sc = static_cast<float>(wsc[so + blk]);
                    size_t base_q = qo + blk * 16;
                    for (int ei = 0; ei < 4; ++ei) {
                        int row = 4 * ib + ei;
                        for (int eo = 0; eo < 4; ++eo) {
                            int col = 4 * ob + eo;
                            float qv = static_cast<float>(q_flat[base_q + ei * 4 + eo]) - 128.0f;
                            lin[k].w[static_cast<size_t>(row) * nout + col] = qv * sc;
                        }
                    }
                }
            }
        }

        tok0 = std::move(lin[0]);
        tok1 = std::move(lin[1]);
        glob0 = std::move(lin[2]);
        glob1 = std::move(lin[3]);

        float q_scale = 1.0f / std::sqrt(static_cast<float>(dh));
        layers.resize(static_cast<size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            int kq = 4 + l * 4;
            layers[l].qkv = std::move(lin[kq]);
            // Fold 1/sqrt(dh) into Q columns 0..D-1
            for (int r = 0; r < layers[l].qkv.nin; ++r) {
                float* rowp = layers[l].qkv.w.data() + static_cast<size_t>(r) * layers[l].qkv.nout;
                for (int c = 0; c < d_model; ++c) rowp[c] *= q_scale;
            }
            for (int c = 0; c < d_model; ++c) layers[l].qkv.b[c] *= q_scale;
            layers[l].out = std::move(lin[kq + 1]);
            layers[l].mlp0 = std::move(lin[kq + 2]);
            layers[l].mlp1 = std::move(lin[kq + 3]);
        }

        int n_ln = 2 * n_layers + 1;
        ln_gamma.resize(static_cast<size_t>(n_ln));
        ln_beta.resize(static_cast<size_t>(n_ln));
        for (int l = 0; l < n_ln; ++l) {
            size_t o = static_cast<size_t>(l) * 2 * d_model;
            ln_gamma[l].resize(static_cast<size_t>(d_model));
            ln_beta[l].resize(static_cast<size_t>(d_model));
            for (int i = 0; i < d_model; ++i) {
                ln_gamma[l][i] = static_cast<float>(wln[o + i]);
                ln_beta[l][i] = static_cast<float>(wln[o + d_model + i]);
            }
        }

        w_slope.resize(static_cast<size_t>(heads));
        w_rel_ft.resize(static_cast<size_t>(heads));
        w_rel_tf.resize(static_cast<size_t>(heads));
        for (int h = 0; h < heads; ++h) {
            w_slope[h] = static_cast<float>(wslope[h]);
            w_rel_ft[h] = static_cast<float>(wrel[h]);
            w_rel_tf[h] = static_cast<float>(wrel[heads + h]);
        }

        int kh = 4 + n_layers * 4;
        tgt0 = std::move(lin[kh]);
        tgt1 = std::move(lin[kh + 1]);
        hold0 = std::move(lin[kh + 2]);
        hold1 = std::move(lin[kh + 3]);
        pct0 = std::move(lin[kh + 4]);
        pct1 = std::move(lin[kh + 5]);

        int ks = kh + 6;
        const auto& ws = lin[ks].w;
        size_t dd = static_cast<size_t>(d_model) * static_cast<size_t>(d_model);
        w_sel_own.assign(ws.begin(), ws.begin() + dd);
        w_sel_tgt.assign(ws.begin() + dd, ws.begin() + 2 * dd);
        w_sel_prod.assign(ws.begin() + 2 * dd, ws.begin() + 3 * dd);
        w_sel_ex.assign(ws.begin() + 3 * dd, ws.begin() + 3 * dd + 4 * static_cast<size_t>(d_model));
        b_sel0 = std::move(lin[ks].b);
        sel1 = std::move(lin[ks + 1]);
    }

    ForwardResult forward(
        int P, int F,
        const float* tok,   // [P + F, TF]
        const int32_t* ftgt,// [P + F] (-1 for planets, target slot 0..P-1 for fleets)
        const uint8_t* selok,// [P + F]
        const float* glob,  // [GF]
        bool margin_hold = true,
        bool locked = false,
        bool no_own = false
    ) const {
        const int tn = P + F;
        const int T = 1 + tn;
        const int D = d_model;
        const int H = heads;

        // 1. Pairwise token distances (global token row/col stay 0)
        std::vector<float> tx(static_cast<size_t>(T), 0.0f);
        std::vector<float> ty(static_cast<size_t>(T), 0.0f);
        for (int i = 0; i < tn; ++i) {
            tx[1 + i] = tok[static_cast<size_t>(i) * tf + 5] * 480.0f;
            ty[1 + i] = tok[static_cast<size_t>(i) * tf + 6] * 320.0f;
        }
        std::vector<float> dist(static_cast<size_t>(T) * T, 0.0f);
        constexpr float kInv480 = 1.0f / 480.0f;
        for (int i = 1; i < T; ++i) {
            for (int j = 1; j < T; ++j) {
                float dx = tx[i] - tx[j];
                float dy = ty[i] - ty[j];
                dist[static_cast<size_t>(i) * T + j] = std::sqrt(dx * dx + dy * dy) * kInv480;
            }
        }

        // 2. Token & global embeddings -> h [T, D]
        std::vector<float> h(static_cast<size_t>(T) * D, 0.0f);
        {
            std::vector<float> x0(static_cast<size_t>(tn) * tok0.nin, 0.0f);
            for (int i = 0; i < tn; ++i) {
                std::memcpy(
                    x0.data() + static_cast<size_t>(i) * tok0.nin,
                    tok + static_cast<size_t>(i) * tf,
                    sizeof(float) * static_cast<size_t>(std::min(tf, tok0.nin))
                );
            }
            std::vector<float> e1(static_cast<size_t>(tn) * D);
            linear_add_bias(x0.data(), tn, tok0, e1.data());
            for (float& v : e1) v = gelu_scalar(v);
            linear_add_bias(e1.data(), tn, tok1, h.data() + D);

            std::vector<float> g0(static_cast<size_t>(glob0.nin), 0.0f);
            std::memcpy(g0.data(), glob, sizeof(float) * static_cast<size_t>(std::min(gf, glob0.nin)));
            std::vector<float> g1(static_cast<size_t>(D));
            linear_add_bias(g0.data(), 1, glob0, g1.data());
            for (float& v : g1) v = gelu_scalar(v);
            linear_add_bias(g1.data(), 1, glob1, h.data());
        }

        // 3. Precompute distance + fleet-target edge attention bias [H, T, T]
        std::vector<float> dist_bias(static_cast<size_t>(H) * T * T);
        for (int hh = 0; hh < H; ++hh) {
            float slope = w_slope[hh];
            float* db = dist_bias.data() + static_cast<size_t>(hh) * T * T;
            for (int i = 0; i < T * T; ++i) db[i] = dist[i] * slope;
            for (int f = 0; f < F; ++f) {
                int tgt = ftgt[P + f];
                if (tgt >= 0 && tgt < P) {
                    int fq = 1 + P + f;
                    int tq = 1 + tgt;
                    db[static_cast<size_t>(fq) * T + tq] += w_rel_ft[hh];
                    db[static_cast<size_t>(tq) * T + fq] += w_rel_tf[hh];
                }
            }
        }

        // 4. Transformer layers
        std::vector<float> hn(static_cast<size_t>(T) * D);
        std::vector<float> qkv(static_cast<size_t>(T) * 3 * D);
        std::vector<float> scores(static_cast<size_t>(T));
        std::vector<float> av(static_cast<size_t>(T) * D);
        std::vector<float> proj(static_cast<size_t>(T) * D);
        std::vector<float> mlp(static_cast<size_t>(T) * layers[0].mlp0.nout);

        for (int l = 0; l < n_layers; ++l) {
            layernorm(h.data(), T, D, ln_gamma[2 * l].data(), ln_beta[2 * l].data(), hn.data());
            linear_add_bias(hn.data(), T, layers[l].qkv, qkv.data());

            std::fill(av.begin(), av.end(), 0.0f);
            for (int hh = 0; hh < H; ++hh) {
                const float* db = dist_bias.data() + static_cast<size_t>(hh) * T * T;
                const int q_off = hh * dh;
                const int k_off = D + hh * dh;
                const int v_off = 2 * D + hh * dh;
                for (int i = 0; i < T; ++i) {
                    const float* qi = qkv.data() + static_cast<size_t>(i) * 3 * D + q_off;
                    const float* dbi = db + static_cast<size_t>(i) * T;
                    float mx = -1e30f;
                    for (int j = 0; j < T; ++j) {
                        const float* kj = qkv.data() + static_cast<size_t>(j) * 3 * D + k_off;
                        float dot = 0.0f;
                        for (int c = 0; c < dh; ++c) dot += qi[c] * kj[c];
                        float s = dot + dbi[j];
                        scores[j] = s;
                        if (s > mx) mx = s;
                    }
                    float z = 0.0f;
                    for (int j = 0; j < T; ++j) {
                        float e = std::exp(scores[j] - mx);
                        scores[j] = e;
                        z += e;
                    }
                    float inv_z = 1.0f / z;
                    float* avi = av.data() + static_cast<size_t>(i) * D + hh * dh;
                    for (int j = 0; j < T; ++j) {
                        float p = scores[j] * inv_z;
                        const float* vj = qkv.data() + static_cast<size_t>(j) * 3 * D + v_off;
                        for (int c = 0; c < dh; ++c) avi[c] += p * vj[c];
                    }
                }
            }

            linear_add_bias(av.data(), T, layers[l].out, proj.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];

            layernorm(h.data(), T, D, ln_gamma[2 * l + 1].data(), ln_beta[2 * l + 1].data(), hn.data());
            linear_add_bias(hn.data(), T, layers[l].mlp0, mlp.data());
            for (float& v : mlp) v = gelu_scalar(v);
            linear_add_bias(mlp.data(), T, layers[l].mlp1, proj.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += proj[i];
        }

        // 5. Final LayerNorm
        layernorm(h.data(), T, D, ln_gamma[2 * n_layers].data(), ln_beta[2 * n_layers].data(), hn.data());

        // 6. Target & hold heads
        std::vector<float> th(static_cast<size_t>(P) * D);
        std::vector<float> to(static_cast<size_t>(P) * tgt1.nout);
        linear_add_bias(hn.data() + D, P, tgt0, th.data());
        for (float& v : th) v = gelu_scalar(v);
        linear_add_bias(th.data(), P, tgt1, to.data());

        std::vector<float> hh_v(static_cast<size_t>(D));
        std::vector<float> ho(static_cast<size_t>(hold1.nout));
        linear_add_bias(hn.data(), 1, hold0, hh_v.data());
        for (float& v : hh_v) v = gelu_scalar(v);
        linear_add_bias(hh_v.data(), 1, hold1, ho.data());

        ForwardResult res;
        res.target_logits.resize(static_cast<size_t>(P + 1));
        res.selected.assign(static_cast<size_t>(tn), 0);
        bool apply_lock = locked && gf > 18 && glob[18] > 0.5f;
        for (int p = 0; p < P; ++p) {
            float v = to[static_cast<size_t>(p) * tgt1.nout];
            if (apply_lock && tok[static_cast<size_t>(p) * tf + 3] > 0.5f) {
                v = -1e9f;
            }
            if (no_own && tok[static_cast<size_t>(p) * tf + 2] > 0.5f) {
                v = -1e9f;
            }
            res.target_logits[p] = v;
        }
        res.target_logits[P] = ho[0];

        int best = -1;
        if (margin_hold) {
            best = margin_target(res.target_logits, P);
        } else if (P > 0) {
            int bp = 0;
            for (int p = 1; p < P; ++p) if (res.target_logits[p] > res.target_logits[bp]) bp = p;
            if (res.target_logits[bp] > res.target_logits[P]) best = bp;
        }
        if (best < 0) return res;

        // 7. Selection head conditioned on chosen target
        const int ti = 1 + best;
        const float* ht = hn.data() + static_cast<size_t>(ti) * D;
        std::vector<float> tb = b_sel0;
        matmul_accum(ht, 1, D, w_sel_tgt.data(), D, tb.data());

        std::vector<float> sh(static_cast<size_t>(tn) * D);
        for (int i = 0; i < tn; ++i) {
            std::memcpy(sh.data() + static_cast<size_t>(i) * D, tb.data(), sizeof(float) * D);
        }
        const float* he = hn.data() + D;
        matmul_accum(he, tn, D, w_sel_own.data(), D, sh.data());

        std::vector<float> pr(static_cast<size_t>(tn) * D);
        for (int i = 0; i < tn; ++i) {
            const float* hei = he + static_cast<size_t>(i) * D;
            float* pri = pr.data() + static_cast<size_t>(i) * D;
            for (int c = 0; c < D; ++c) pri[c] = hei[c] * ht[c];
        }
        matmul_accum(pr.data(), tn, D, w_sel_prod.data(), D, sh.data());

        std::vector<float> ex(static_cast<size_t>(tn) * 4, 0.0f);
        for (int i = 0; i < tn; ++i) {
            ex[static_cast<size_t>(i) * 4 + 0] = dist[static_cast<size_t>(1 + i) * T + ti];
            ex[static_cast<size_t>(i) * 4 + 1] = (ftgt[i] == best) ? 1.0f : 0.0f;
        }
        matmul_accum(ex.data(), tn, 4, w_sel_ex.data(), D, sh.data());
        for (float& v : sh) v = gelu_scalar(v);

        std::vector<float> so(static_cast<size_t>(tn) * sel1.nout);
        linear_add_bias(sh.data(), tn, sel1, so.data());

        bool any_sel = false;
        for (int i = 0; i < tn; ++i) {
            if (selok[i] != 0 && so[static_cast<size_t>(i) * sel1.nout] > 0.0f) {
                res.selected[i] = 1;
                any_sel = true;
            }
        }
        if (!any_sel) return res;

        // 8. Percent head on [global, target]
        std::vector<float> pi(static_cast<size_t>(2 * D));
        std::memcpy(pi.data(), hn.data(), sizeof(float) * D);
        std::memcpy(pi.data() + D, ht, sizeof(float) * D);
        std::vector<float> ph(static_cast<size_t>(D));
        linear_add_bias(pi.data(), 1, pct0, ph.data());
        for (float& v : ph) v = gelu_scalar(v);
        std::vector<float> po(static_cast<size_t>(pct1.nout));
        linear_add_bias(ph.data(), 1, pct1, po.data());
        int bi = 0;
        for (int i = 1; i < 20; ++i) {
            if (po[i] > po[bi]) bi = i;
        }
        res.target_slot = best;
        res.percent = (bi + 1) * 5;
        return res;
    }

private:
    static void parse_vex_file(
        const std::string& path,
        std::unordered_map<std::string, double>& consts,
        std::unordered_map<std::string, std::vector<double>>& arrs
    ) {
        std::ifstream ifs(path);
        if (!ifs) throw std::runtime_error("Failed to open VEX weights file: " + path);
        std::string line;
        while (std::getline(ifs, line)) {
            size_t pos = line.find_first_not_of(" \t\r\n");
            if (pos == std::string::npos) continue;
            if (line.compare(pos, 6, "const ") == 0) {
                size_t eq = line.find('=', pos + 6);
                if (eq == std::string::npos) continue;
                std::string name = trim(line.substr(pos + 6, eq - (pos + 6)));
                std::string val = line.substr(eq + 1);
                size_t slash = val.find("//");
                if (slash != std::string::npos) val = val.substr(0, slash);
                val = trim(val);
                if (!val.empty() && (std::isdigit(static_cast<unsigned char>(val[0])) || val[0] == '-' || val[0] == '.')) {
                    try {
                        consts[name] = std::stod(val);
                    } catch (...) {}
                }
            } else if (line.compare(pos, 4, "var ") == 0) {
                size_t eq = line.find("[]float{", pos + 4);
                if (eq == std::string::npos) continue;
                size_t eq_sign = line.find('=', pos + 4);
                if (eq_sign == std::string::npos || eq_sign > eq) continue;
                std::string name = trim(line.substr(pos + 4, eq_sign - (pos + 4)));
                std::vector<double> vals;
                std::string chunk = line.substr(eq + 8);
                bool done = false;
                while (!done) {
                    size_t close = chunk.find('}');
                    if (close != std::string::npos) {
                        chunk = chunk.substr(0, close);
                        done = true;
                    }
                    parse_csv_doubles(chunk, vals);
                    if (!done) {
                        if (!std::getline(ifs, chunk)) break;
                    }
                }
                arrs[name] = std::move(vals);
            }
        }
    }

    static std::string trim(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    }

    static void parse_csv_doubles(const std::string& s, std::vector<double>& out) {
        const char* p = s.c_str();
        const char* end = p + s.size();
        while (p < end) {
            while (p < end && (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n')) ++p;
            if (p >= end) break;
            if (*p == '/' && (p + 1 < end) && *(p + 1) == '/') break;
            char* next = nullptr;
            double v = std::strtod(p, &next);
            if (next == p) break;
            out.push_back(v);
            p = next;
        }
    }
};

} // namespace wafflenn
