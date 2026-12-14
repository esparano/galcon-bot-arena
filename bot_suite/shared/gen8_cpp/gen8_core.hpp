#pragma once
// Standalone C++17 implementation of AClaybrook's Gen 8.5 Lean v3 Transformer
// (`AClaybrook/galcon@099e192`, `GalconGen8Transformer` + `GalconGen8Agent`, 408,924 params).
//
// Exact port of:
//   - `galcon/gen7_model.py` (`extract_gen7_state`, reverse-Dijkstra fleet reach)
//   - `galcon/gen8_model.py` (`augment_gen8_batch`, `compute_gen8_sel_extra_batch`,
//     `compute_dynamic_legal_targets`, `GalconGen8Transformer`, `GalconGen8Agent`)
//
// Zero external dependencies. Exact float32 parity (< 1e-5) with PyTorch CPU.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gen8 {

static constexpr int kMaxPlanets = 32;
static constexpr int kMaxFleets = 64;
static constexpr int kTok7Dim = 40;
static constexpr int kGlob7Dim = 12;
static constexpr int kTok8Dim = 48;
static constexpr int kGlob8Dim = 16;
static constexpr int kPairDim = 8;
static constexpr int kSelExtraDim = 14;
static constexpr int kNumPctBuckets = 20;
static constexpr int kMaxSuborders = 3;
static constexpr double kProdDivisor = 50.0;
static constexpr double kShipRadius = 6.0;
static constexpr double kShapeK = 1.75;
static constexpr double kHopOverhead = 0.25;
static constexpr double kOpeningSwapT = 10.0;

struct PlanetInput {
    int32_t id;
    int32_t owner; // 0 = neutral, 1/2 = player
    double ships;
    double x;
    double y;
    double prod;
    double radius;
};

struct FleetInput {
    int32_t id;
    int32_t owner;
    double ships;
    double x;
    double y;
    int32_t source_id;
    int32_t target_id;
    double radius;
};

struct OrderOut {
    int32_t kind;    // 1 = SendOrder, 2 = RedirOrder
    int32_t src_id;  // planet id (kind=1) or fleet id (kind=2)
    int32_t dst_id;  // destination planet id
    int32_t percent; // 5..100 for SendOrder, 0 for RedirOrder
};

struct Suborder {
    int tgt_slot = -1;
    int pct_bucket = 9;
    std::vector<uint8_t> sel_bits; // length T = P + F
};

struct EncodedState {
    int player = 1;
    int P = 0;
    int F = 0;
    int T = 0;
    std::vector<int32_t> planet_ids;
    std::vector<int32_t> fleet_ids;
    std::vector<float> tok7;       // (T, 40)
    std::vector<float> coords;     // (T, 2)
    std::vector<int32_t> ftgt;     // (T,)
    std::vector<uint8_t> sel_mask; // (T,)
    std::vector<uint8_t> legal_targets; // (P,)
    float glob7[kGlob7Dim] = {};
    std::vector<float> raw_ships;  // (T,)
    std::vector<float> raw_x;      // (T,)
    std::vector<float> raw_y;      // (T,)
    std::vector<float> raw_p_rad;  // (P,)
    std::vector<float> raw_p_ships;// (P,)
    std::vector<float> raw_p_own_sign; // (P,)
    double map_diag = 1.0;
    double fleet_speed = 40.0;
    bool allow_redirect = true;
};

struct AugmentedState {
    int P = 0;
    int T = 0;
    int pair_dim = kPairDim;
    std::vector<float> tok8;      // (T, 48)
    float glob8[kGlob8Dim] = {};
    std::vector<float> pair_feat; // (T, T, pair_dim)
};

// ============================================================================
// Math Primitives
// ============================================================================

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

static inline float logsigmoid_f(float x) {
    if (x >= 0.0f) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
}

static inline float clamp_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void layernorm_rows(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ g,
    const float* __restrict__ b,
    int rows,
    int D
) {
    const float invD = 1.0f / static_cast<float>(D);
    for (int r = 0; r < rows; ++r) {
        const float* xr = in + static_cast<size_t>(r) * D;
        float* yr = out + static_cast<size_t>(r) * D;
        float mean = 0.0f;
        for (int i = 0; i < D; ++i) mean += xr[i];
        mean *= invD;
        float var = 0.0f;
        for (int i = 0; i < D; ++i) {
            float d = xr[i] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var * invD + 1e-5f);
        for (int i = 0; i < D; ++i) {
            yr[i] = (xr[i] - mean) * inv_std * g[i] + b[i];
        }
    }
}

// Compute Y[M, N] = X[M, K] @ W_rowmajor[N, K]^T + bias[N]
// 4x4 register-blocked inner loop for clean AVX2/FMA auto-vectorization.
static inline void linear_rows(
    const float* __restrict__ X,
    const float* __restrict__ W_out_in, // [N, K]
    const float* __restrict__ bias,     // [N] or nullptr
    float* __restrict__ Y,
    int M, int K, int N
) {
    int m = 0;
    for (; m + 3 < M; m += 4) {
        const float* x0 = X + static_cast<size_t>(m + 0) * K;
        const float* x1 = X + static_cast<size_t>(m + 1) * K;
        const float* x2 = X + static_cast<size_t>(m + 2) * K;
        const float* x3 = X + static_cast<size_t>(m + 3) * K;
        float* y0 = Y + static_cast<size_t>(m + 0) * N;
        float* y1 = Y + static_cast<size_t>(m + 1) * N;
        float* y2 = Y + static_cast<size_t>(m + 2) * N;
        float* y3 = Y + static_cast<size_t>(m + 3) * N;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const float* w0 = W_out_in + static_cast<size_t>(n + 0) * K;
            const float* w1 = W_out_in + static_cast<size_t>(n + 1) * K;
            const float* w2 = W_out_in + static_cast<size_t>(n + 2) * K;
            const float* w3 = W_out_in + static_cast<size_t>(n + 3) * K;
            float a00 = bias ? bias[n + 0] : 0.0f, a01 = bias ? bias[n + 1] : 0.0f, a02 = bias ? bias[n + 2] : 0.0f, a03 = bias ? bias[n + 3] : 0.0f;
            float a10 = a00, a11 = a01, a12 = a02, a13 = a03;
            float a20 = a00, a21 = a01, a22 = a02, a23 = a03;
            float a30 = a00, a31 = a01, a32 = a02, a33 = a03;
            for (int k = 0; k < K; ++k) {
                float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
                float u0 = w0[k], u1 = w1[k], u2 = w2[k], u3 = w3[k];
                a00 += v0 * u0; a01 += v0 * u1; a02 += v0 * u2; a03 += v0 * u3;
                a10 += v1 * u0; a11 += v1 * u1; a12 += v1 * u2; a13 += v1 * u3;
                a20 += v2 * u0; a21 += v2 * u1; a22 += v2 * u2; a23 += v2 * u3;
                a30 += v3 * u0; a31 += v3 * u1; a32 += v3 * u2; a33 += v3 * u3;
            }
            y0[n + 0] = a00; y0[n + 1] = a01; y0[n + 2] = a02; y0[n + 3] = a03;
            y1[n + 0] = a10; y1[n + 1] = a11; y1[n + 2] = a12; y1[n + 3] = a13;
            y2[n + 0] = a20; y2[n + 1] = a21; y2[n + 2] = a22; y2[n + 3] = a23;
            y3[n + 0] = a30; y3[n + 1] = a31; y3[n + 2] = a32; y3[n + 3] = a33;
        }
        for (; n < N; ++n) {
            const float* wn = W_out_in + static_cast<size_t>(n) * K;
            float b = bias ? bias[n] : 0.0f;
            float a0 = b, a1 = b, a2 = b, a3 = b;
            for (int k = 0; k < K; ++k) {
                float u = wn[k];
                a0 += x0[k] * u; a1 += x1[k] * u; a2 += x2[k] * u; a3 += x3[k] * u;
            }
            y0[n] = a0; y1[n] = a1; y2[n] = a2; y3[n] = a3;
        }
    }
    for (; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* wn = W_out_in + static_cast<size_t>(n) * K;
            float acc = bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) acc += xm[k] * wn[k];
            ym[n] = acc;
        }
    }
}

static inline void linear_vec(
    const float* __restrict__ x,
    const float* __restrict__ W_out_in,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int K, int N
) {
    for (int n = 0; n < N; ++n) {
        const float* wn = W_out_in + static_cast<size_t>(n) * K;
        float acc = bias ? bias[n] : 0.0f;
        for (int k = 0; k < K; ++k) acc += x[k] * wn[k];
        y[n] = acc;
    }
}

// ============================================================================
// Linear Layer Indices (exact match to export_gen8_weights.py)
// ============================================================================

enum LinIdx {
    LIN_TOK_IN_0 = 0,
    LIN_TOK_IN_3 = 1,
    LIN_GLOB_IN_0 = 2,
    LIN_GLOB_IN_3 = 3,
    LIN_PAIR_MLP_0 = 4,
    LIN_PAIR_MLP_2 = 5,
    LIN_L0_QKV = 6,
    LIN_L0_OUT = 7,
    LIN_L0_GATE_UP = 8,
    LIN_L0_DOWN = 9,
    LIN_L1_QKV = 10,
    LIN_L1_OUT = 11,
    LIN_L1_GATE_UP = 12,
    LIN_L1_DOWN = 13,
    LIN_STEP_CTX = 14,
    LIN_ACT_GATE_0 = 15,
    LIN_ACT_GATE_2 = 16,
    LIN_TGT_0 = 17,
    LIN_TGT_2 = 18,
    LIN_SEL_OWN = 19,
    LIN_SEL_TGT = 20,
    LIN_SEL_PROD = 21,
    LIN_SEL_EX = 22,
    LIN_SEL_STEP = 23,
    LIN_PRIM_1 = 24,
    LIN_PRIM_3 = 25,
    LIN_SEC_1 = 26,
    LIN_SEC_3 = 27,
    LIN_PCT_0 = 28,
    LIN_PCT_2 = 29,
    LIN_VAL_KEY = 30,
    LIN_VAL_VAL = 31,
    LIN_VAL_WDL_0 = 32,
    LIN_VAL_WDL_3 = 33,
    LIN_VAL_WDL_5 = 34,
    LIN_COUNT = 35,
};

enum LnIdx {
    LN_TOK_IN = 0,
    LN_GLOB_IN = 1,
    LN_L0_N1 = 2,
    LN_L0_N2 = 3,
    LN_L1_N1 = 4,
    LN_L1_N2 = 5,
    LN_FINAL = 6,
    LN_VAL_WDL = 7,
    LN_COUNT = 8,
};

// ============================================================================
// Gen 8.5 / Gen 8.6 Model (supports 2L/96d shared bias & 4L/128d per-layer bias)
// ============================================================================

class Model {
public:
    int d_model = 96;
    int n_heads = 4;
    int n_layers = 2;
    int dim_ff = 192;
    int token_dim = 48;
    int glob_dim = 16;
    int pair_dim = 8;
    int sel_extra_dim = 14;
    int num_pct = 20;
    int num_vq = 4;
    int max_sub = 3;
    bool per_layer_pair_bias = false;
    int midgame_k_max = 2;
    bool use_v2_norm = false;
    float opening_swap_t = 10.0f;

    // Dynamic linear / LayerNorm indices (depend on n_layers)
    int lin_post_base() const { return 6 + n_layers * 4; }
    int lin_layer_base(int l) const { return 6 + l * 4; }
    int idx_step_ctx() const { return lin_post_base() + 0; }
    int idx_act_gate_0() const { return lin_post_base() + 1; }
    int idx_act_gate_2() const { return lin_post_base() + 2; }
    int idx_tgt_0() const { return lin_post_base() + 3; }
    int idx_tgt_2() const { return lin_post_base() + 4; }
    int idx_sel_own() const { return lin_post_base() + 5; }
    int idx_sel_tgt() const { return lin_post_base() + 6; }
    int idx_sel_prod() const { return lin_post_base() + 7; }
    int idx_sel_ex() const { return lin_post_base() + 8; }
    int idx_sel_step() const { return lin_post_base() + 9; }
    int idx_prim_1() const { return lin_post_base() + 10; }
    int idx_prim_3() const { return lin_post_base() + 11; }
    int idx_sec_1() const { return lin_post_base() + 12; }
    int idx_sec_3() const { return lin_post_base() + 13; }
    int idx_pct_0() const { return lin_post_base() + 14; }
    int idx_pct_2() const { return lin_post_base() + 15; }
    int idx_val_key() const { return lin_post_base() + 16; }
    int idx_val_val() const { return lin_post_base() + 17; }
    int idx_val_wdl_0() const { return lin_post_base() + 18; }
    int idx_val_wdl_3() const { return lin_post_base() + 19; }
    int idx_val_wdl_5() const { return lin_post_base() + 20; }
    int ln_layer_n1(int l) const { return 2 + l * 2; }
    int ln_layer_n2(int l) const { return 3 + l * 2; }
    int ln_final() const { return 2 + n_layers * 2; }
    int ln_val_wdl() const { return 3 + n_layers * 2; }

    struct LinearW {
        int n_in = 0;
        int n_out = 0;
        std::vector<float> w; // stored as [n_out, n_in] for fast row dot products
        std::vector<float> b; // [n_out]
    };
    std::vector<LinearW> lin;

    struct LayerNormW {
        std::vector<float> g;
        std::vector<float> b;
    };
    std::vector<LayerNormW> ln;

    std::vector<float> cls_token;    // [D]
    std::vector<float> w_cls_to_ent; // [H] or [L * H]
    std::vector<float> w_ent_to_cls; // [H] or [L * H]
    std::vector<float> step_gate_bias; // [4]
    float sec_fleet_bias = -1.0f;
    std::vector<float> step_emb;     // [n_step, D]
    int n_step_emb = 4;
    std::vector<float> val_queries;  // [num_vq, D]

    void load_from_bin(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open Gen 8 weights: " + path);
        char magic[4];
        f.read(magic, 4);
        bool is_v3 = (std::memcmp(magic, "G8W3", 4) == 0);
        bool is_v2 = (std::memcmp(magic, "G8W2", 4) == 0);
        bool is_v1 = (std::memcmp(magic, "G8W1", 4) == 0);
        if (!is_v1 && !is_v2 && !is_v3) {
            throw std::runtime_error("Invalid Gen 8 weight magic in " + path);
        }
        int n_lin = 0;
        if (is_v3) {
            int32_t hdr[15];
            f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            f.read(reinterpret_cast<char*>(&opening_swap_t), sizeof(float));
            d_model = hdr[0];
            n_heads = hdr[1];
            n_layers = hdr[2];
            dim_ff = hdr[3];
            token_dim = hdr[4];
            glob_dim = hdr[5];
            pair_dim = hdr[6];
            sel_extra_dim = hdr[7];
            num_pct = hdr[8];
            num_vq = hdr[9];
            max_sub = hdr[10];
            n_lin = hdr[11];
            per_layer_pair_bias = (hdr[12] != 0);
            midgame_k_max = hdr[13];
            use_v2_norm = ((hdr[14] & 1) != 0);
        } else if (is_v2) {
            int32_t hdr[14];
            f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            f.read(reinterpret_cast<char*>(&opening_swap_t), sizeof(float));
            d_model = hdr[0];
            n_heads = hdr[1];
            n_layers = hdr[2];
            dim_ff = hdr[3];
            token_dim = hdr[4];
            glob_dim = hdr[5];
            pair_dim = hdr[6];
            sel_extra_dim = hdr[7];
            num_pct = hdr[8];
            num_vq = hdr[9];
            max_sub = hdr[10];
            n_lin = hdr[11];
            per_layer_pair_bias = (hdr[12] != 0);
            midgame_k_max = hdr[13];
            use_v2_norm = false;
        } else {
            int32_t hdr[12];
            f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            f.read(reinterpret_cast<char*>(&opening_swap_t), sizeof(float));
            d_model = hdr[0];
            n_heads = hdr[1];
            n_layers = hdr[2];
            dim_ff = hdr[3];
            token_dim = hdr[4];
            glob_dim = hdr[5];
            pair_dim = hdr[6];
            sel_extra_dim = hdr[7];
            num_pct = hdr[8];
            num_vq = hdr[9];
            max_sub = hdr[10];
            n_lin = hdr[11];
            per_layer_pair_bias = false;
            midgame_k_max = 2;
            use_v2_norm = false;
        }

        int32_t sz[4];
        f.read(reinterpret_cast<char*>(sz), sizeof(sz));
        int n_ln = sz[0];
        int total_w = sz[1];
        int total_b = sz[2];
        n_step_emb = sz[3];

        std::vector<int32_t> wlt(static_cast<size_t>(n_lin) * 4);
        f.read(reinterpret_cast<char*>(wlt.data()), static_cast<std::streamsize>(wlt.size() * sizeof(int32_t)));
        std::vector<float> all_w(static_cast<size_t>(total_w));
        f.read(reinterpret_cast<char*>(all_w.data()), static_cast<std::streamsize>(all_w.size() * sizeof(float)));
        std::vector<float> all_b(static_cast<size_t>(total_b));
        f.read(reinterpret_cast<char*>(all_b.data()), static_cast<std::streamsize>(all_b.size() * sizeof(float)));

        lin.resize(n_lin);
        for (int k = 0; k < n_lin; ++k) {
            int ni = wlt[k * 4 + 0];
            int no = wlt[k * 4 + 1];
            int wo = wlt[k * 4 + 2];
            int bo = wlt[k * 4 + 3];
            lin[k].n_in = ni;
            lin[k].n_out = no;
            // all_w stores [in, out]; transpose to [out, in] for cache-friendly dot products
            lin[k].w.resize(static_cast<size_t>(no) * ni);
            for (int r = 0; r < ni; ++r) {
                for (int c = 0; c < no; ++c) {
                    lin[k].w[static_cast<size_t>(c) * ni + r] = all_w[static_cast<size_t>(wo) + static_cast<size_t>(r) * no + c];
                }
            }
            lin[k].b.assign(all_b.begin() + bo, all_b.begin() + bo + no);
        }

        std::vector<float> ln_g(static_cast<size_t>(n_ln) * d_model);
        std::vector<float> ln_b(static_cast<size_t>(n_ln) * d_model);
        f.read(reinterpret_cast<char*>(ln_g.data()), static_cast<std::streamsize>(ln_g.size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(ln_b.data()), static_cast<std::streamsize>(ln_b.size() * sizeof(float)));
        ln.resize(n_ln);
        for (int k = 0; k < n_ln; ++k) {
            ln[k].g.assign(ln_g.begin() + k * d_model, ln_g.begin() + (k + 1) * d_model);
            ln[k].b.assign(ln_b.begin() + k * d_model, ln_b.begin() + (k + 1) * d_model);
        }

        const int bias_len = per_layer_pair_bias ? (n_layers * n_heads) : n_heads;
        cls_token.resize(d_model);
        w_cls_to_ent.resize(bias_len);
        w_ent_to_cls.resize(bias_len);
        step_gate_bias.resize(n_step_emb);
        step_emb.resize(static_cast<size_t>(n_step_emb) * d_model);
        val_queries.resize(static_cast<size_t>(num_vq) * d_model);

        f.read(reinterpret_cast<char*>(cls_token.data()), static_cast<std::streamsize>(cls_token.size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(w_cls_to_ent.data()), static_cast<std::streamsize>(w_cls_to_ent.size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(w_ent_to_cls.data()), static_cast<std::streamsize>(w_ent_to_cls.size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(step_gate_bias.data()), static_cast<std::streamsize>(step_gate_bias.size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(&sec_fleet_bias), sizeof(float));
        f.read(reinterpret_cast<char*>(step_emb.data()), static_cast<std::streamsize>(step_emb.size() * sizeof(float)));
        f.read(reinterpret_cast<char*>(val_queries.data()), static_cast<std::streamsize>(val_queries.size() * sizeof(float)));
        if (!f) throw std::runtime_error("Truncated Gen 8 weight file: " + path);
    }

    // Encode [CLS] + T entities -> h_cls[D], h_ent[T * D]
    void encode(
        const AugmentedState& aug,
        std::vector<float>& h_cls,
        std::vector<float>& h_ent
    ) const {
        const int T = aug.T;
        const int S = T + 1;
        const int D = d_model;
        const int H = n_heads;
        const int Dh = D / H;
        const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        std::vector<float> x(static_cast<size_t>(S) * D);
        std::vector<float> tmp1(static_cast<size_t>(S) * D);

        // 1. CLS embedding = glob_in(glob8) + cls_token
        {
            float g0[256], g1[256];
            linear_vec(aug.glob8, lin[LIN_GLOB_IN_0].w.data(), lin[LIN_GLOB_IN_0].b.data(), g0, glob_dim, D);
            layernorm_rows(g0, g1, ln[LN_GLOB_IN].g.data(), ln[LN_GLOB_IN].b.data(), 1, D);
            for (int i = 0; i < D; ++i) g1[i] = silu_f(g1[i]);
            linear_vec(g1, lin[LIN_GLOB_IN_3].w.data(), lin[LIN_GLOB_IN_3].b.data(), x.data(), D, D);
            for (int i = 0; i < D; ++i) x[i] += cls_token[i];
        }

        // 2. Entity embeddings = tok_in(tok8)
        {
            std::vector<float> t0(static_cast<size_t>(T) * D);
            std::vector<float> t1(static_cast<size_t>(T) * D);
            linear_rows(aug.tok8.data(), lin[LIN_TOK_IN_0].w.data(), lin[LIN_TOK_IN_0].b.data(), t0.data(), T, token_dim, D);
            layernorm_rows(t0.data(), t1.data(), ln[LN_TOK_IN].g.data(), ln[LN_TOK_IN].b.data(), T, D);
            for (size_t i = 0; i < t1.size(); ++i) t1[i] = silu_f(t1[i]);
            linear_rows(t1.data(), lin[LIN_TOK_IN_3].w.data(), lin[LIN_TOK_IN_3].b.data(), x.data() + D, T, D, D);
        }

        // 3. Pairwise attention bias: [1, H, S, S] (shared, Gen 8.5) or [L, H, S, S] (per-layer, Gen 8.6)
        const int n_bias_layers = per_layer_pair_bias ? n_layers : 1;
        const int pair_mlp_h = lin[LIN_PAIR_MLP_0].n_out;
        const int pair_mlp_out = lin[LIN_PAIR_MLP_2].n_out; // H or L*H
        std::vector<float> bias(static_cast<size_t>(n_bias_layers) * H * S * S, 0.0f);
        {
            const int TT = T * T;
            const float* pf_ptr = aug.pair_feat.data();
            std::vector<float> pf_sliced;
            if (aug.pair_dim != pair_dim) {
                pf_sliced.resize(static_cast<size_t>(TT) * pair_dim);
                for (int idx = 0; idx < TT; ++idx) {
                    std::memcpy(
                        pf_sliced.data() + static_cast<size_t>(idx) * pair_dim,
                        aug.pair_feat.data() + static_cast<size_t>(idx) * aug.pair_dim,
                        static_cast<size_t>(pair_dim) * sizeof(float)
                    );
                }
                pf_ptr = pf_sliced.data();
            }
            std::vector<float> p0(static_cast<size_t>(TT) * pair_mlp_h);
            std::vector<float> p1(static_cast<size_t>(TT) * pair_mlp_out);
            linear_rows(pf_ptr, lin[LIN_PAIR_MLP_0].w.data(), lin[LIN_PAIR_MLP_0].b.data(), p0.data(), TT, pair_dim, pair_mlp_h);
            for (size_t i = 0; i < p0.size(); ++i) p0[i] = silu_f(p0[i]);
            linear_rows(p0.data(), lin[LIN_PAIR_MLP_2].w.data(), lin[LIN_PAIR_MLP_2].b.data(), p1.data(), TT, pair_mlp_h, pair_mlp_out);

            for (int bl = 0; bl < n_bias_layers; ++bl) {
                for (int h = 0; h < H; ++h) {
                    float* bh = bias.data() + (static_cast<size_t>(bl) * H + h) * S * S;
                    const int lh = bl * H + h;
                    const float c2e = w_cls_to_ent[lh];
                    const float e2c = w_ent_to_cls[lh];
                    for (int j = 0; j < T; ++j) bh[1 + j] = c2e;
                    for (int i = 0; i < T; ++i) {
                        float* row = bh + static_cast<size_t>(i + 1) * S;
                        row[0] = e2c;
                        for (int j = 0; j < T; ++j) {
                            row[1 + j] = p1[(static_cast<size_t>(i) * T + j) * pair_mlp_out + lh];
                        }
                    }
                }
            }
        }

        // 4. Transformer layers
        std::vector<float> qkv(static_cast<size_t>(S) * 3 * D);
        std::vector<float> ctx(static_cast<size_t>(S) * D);
        std::vector<float> scores(static_cast<size_t>(S));
        std::vector<float> ff_gu(static_cast<size_t>(S) * 2 * dim_ff);
        std::vector<float> ff_h(static_cast<size_t>(S) * dim_ff);

        for (int l = 0; l < n_layers; ++l) {
            const int lbase = lin_layer_base(l);
            const int n1_idx = ln_layer_n1(l);
            const int n2_idx = ln_layer_n2(l);
            const int bl = per_layer_pair_bias ? l : 0;

            // Pre-norm 1 + QKV
            layernorm_rows(x.data(), tmp1.data(), ln[n1_idx].g.data(), ln[n1_idx].b.data(), S, D);
            linear_rows(tmp1.data(), lin[lbase + 0].w.data(), lin[lbase + 0].b.data(), qkv.data(), S, D, 3 * D);

            // Multi-head SDPA with additive bias
            for (int h = 0; h < H; ++h) {
                const float* bh = bias.data() + (static_cast<size_t>(bl) * H + h) * S * S;
                for (int i = 0; i < S; ++i) {
                    const float* qi = qkv.data() + static_cast<size_t>(i) * 3 * D + h * Dh;
                    const float* bi = bh + static_cast<size_t>(i) * S;
                    float mx = -1e30f;
                    for (int j = 0; j < S; ++j) {
                        const float* kj = qkv.data() + static_cast<size_t>(j) * 3 * D + D + h * Dh;
                        float dot = 0.0f;
                        for (int d = 0; d < Dh; ++d) dot += qi[d] * kj[d];
                        float sc = dot * scale + bi[j];
                        scores[j] = sc;
                        if (sc > mx) mx = sc;
                    }
                    float z = 0.0f;
                    for (int j = 0; j < S; ++j) {
                        scores[j] = std::exp(scores[j] - mx);
                        z += scores[j];
                    }
                    float inv_z = 1.0f / z;
                    float* ci = ctx.data() + static_cast<size_t>(i) * D + h * Dh;
                    for (int d = 0; d < Dh; ++d) ci[d] = 0.0f;
                    for (int j = 0; j < S; ++j) {
                        float w = scores[j] * inv_z;
                        const float* vj = qkv.data() + static_cast<size_t>(j) * 3 * D + 2 * D + h * Dh;
                        for (int d = 0; d < Dh; ++d) ci[d] += w * vj[d];
                    }
                }
            }

            // Out proj + residual
            linear_rows(ctx.data(), lin[lbase + 1].w.data(), lin[lbase + 1].b.data(), tmp1.data(), S, D, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += tmp1[i];

            // Pre-norm 2 + SwiGLU FFN + residual
            layernorm_rows(x.data(), tmp1.data(), ln[n2_idx].g.data(), ln[n2_idx].b.data(), S, D);
            linear_rows(tmp1.data(), lin[lbase + 2].w.data(), lin[lbase + 2].b.data(), ff_gu.data(), S, D, 2 * dim_ff);
            for (int i = 0; i < S; ++i) {
                const float* gu = ff_gu.data() + static_cast<size_t>(i) * 2 * dim_ff;
                float* fh = ff_h.data() + static_cast<size_t>(i) * dim_ff;
                for (int j = 0; j < dim_ff; ++j) {
                    fh[j] = silu_f(gu[j]) * gu[dim_ff + j];
                }
            }
            linear_rows(ff_h.data(), lin[lbase + 3].w.data(), lin[lbase + 3].b.data(), tmp1.data(), S, dim_ff, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += tmp1[i];
        }

        // 5. Final LayerNorm
        layernorm_rows(x.data(), tmp1.data(), ln[ln_final()].g.data(), ln[ln_final()].b.data(), S, D);
        h_cls.assign(tmp1.begin(), tmp1.begin() + D);
        h_ent.assign(tmp1.begin() + D, tmp1.end());
    }

    void make_step_cls(const float* h_cls, int step_k, const float step_sum[4], float* out_cls_k) const {
        const int D = d_model;
        int k_idx = std::min(step_k, n_step_emb - 1);
        float ctx[256];
        linear_vec(step_sum, lin[idx_step_ctx()].w.data(), lin[idx_step_ctx()].b.data(), ctx, 4, D);
        const float* se = step_emb.data() + static_cast<size_t>(k_idx) * D;
        for (int i = 0; i < D; ++i) {
            out_cls_k[i] = h_cls[i] + se[i] + ctx[i];
        }
    }

    void decode_gate_and_target(
        const float* h_cls_k,
        const float* h_ent,
        int P,
        const uint8_t* legal_tgt,
        int step_k,
        const float* committed,
        const uint8_t* used_tgt,
        float& out_gate_logit,
        std::vector<float>& out_tgt_logits
    ) const {
        const int D = d_model;
        std::vector<float> hp_max(D, -1e9f);
        std::vector<float> hp_mean(D, 0.0f);
        int cnt = 0;
        for (int p = 0; p < P; ++p) {
            if (!legal_tgt[p]) continue;
            const float* hp = h_ent + static_cast<size_t>(p) * D;
            for (int d = 0; d < D; ++d) {
                if (hp[d] > hp_max[d]) hp_max[d] = hp[d];
                hp_mean[d] += hp[d];
            }
            ++cnt;
        }
        if (cnt > 0) {
            float inv = 1.0f / static_cast<float>(cnt);
            for (int d = 0; d < D; ++d) hp_mean[d] *= inv;
        } else {
            for (int d = 0; d < D; ++d) hp_max[d] = 0.0f;
        }

        if (cnt == 0) {
            out_gate_logit = -20.0f;
        } else {
            float gate_in[768];
            std::memcpy(gate_in, h_cls_k, D * sizeof(float));
            std::memcpy(gate_in + D, hp_max.data(), D * sizeof(float));
            std::memcpy(gate_in + 2 * D, hp_mean.data(), D * sizeof(float));
            float gh[256], gl[1];
            linear_vec(gate_in, lin[idx_act_gate_0()].w.data(), lin[idx_act_gate_0()].b.data(), gh, 3 * D, D);
            for (int d = 0; d < D; ++d) gh[d] = silu_f(gh[d]);
            linear_vec(gh, lin[idx_act_gate_2()].w.data(), lin[idx_act_gate_2()].b.data(), gl, D, 1);
            int k_idx = std::min(step_k, n_step_emb - 1);
            out_gate_logit = gl[0] + step_gate_bias[k_idx];
        }

        out_tgt_logits.assign(P, -1e9f);
        float tgt_in[520], th[256], tl[1];
        for (int p = 0; p < P; ++p) {
            if (!legal_tgt[p]) continue;
            const float* hp = h_ent + static_cast<size_t>(p) * D;
            std::memcpy(tgt_in, hp, D * sizeof(float));
            std::memcpy(tgt_in + D, h_cls_k, D * sizeof(float));
            tgt_in[2 * D] = clamp_f(committed[p] / 100.0f, 0.0f, 5.0f);
            tgt_in[2 * D + 1] = used_tgt[p] ? 1.0f : 0.0f;
            linear_vec(tgt_in, lin[idx_tgt_0()].w.data(), lin[idx_tgt_0()].b.data(), th, 2 * D + 2, D);
            for (int d = 0; d < D; ++d) th[d] = silu_f(th[d]);
            linear_vec(th, lin[idx_tgt_2()].w.data(), lin[idx_tgt_2()].b.data(), tl, D, 1);
            out_tgt_logits[p] = tl[0];
        }
    }

    void decode_sources(
        const float* h_cls_k,
        const float* h_ent,
        const float* h_own, // precomputed sel_own_proj(h_ent) [T, D]
        int T,
        int P,
        int target_slot,
        const float* sel_extra, // [T, 14]
        const uint8_t* legal_sel,
        std::vector<float>& out_prim,
        std::vector<float>& out_sec
    ) const {
        const int D = d_model;
        const int Dh = D / 2;
        const float* h_tgt = h_ent + static_cast<size_t>(target_slot) * D;
        float tgt_proj[256], step_proj[256];
        linear_vec(h_tgt, lin[idx_sel_tgt()].w.data(), nullptr, tgt_proj, D, D);
        linear_vec(h_cls_k, lin[idx_sel_step()].w.data(), nullptr, step_proj, D, D);

        out_prim.assign(T, -1e9f);
        out_sec.assign(T, -20.0f);

        float prod[256], prod_p[256], ex_p[256], pair[256], h1[128], out1[1];
        for (int t = 0; t < T; ++t) {
            if (!legal_sel[t]) continue;
            const float* he = h_ent + static_cast<size_t>(t) * D;
            const float* ho = h_own + static_cast<size_t>(t) * D;
            for (int d = 0; d < D; ++d) prod[d] = he[d] * h_tgt[d];
            linear_vec(prod, lin[idx_sel_prod()].w.data(), nullptr, prod_p, D, D);
            linear_vec(sel_extra + static_cast<size_t>(t) * kSelExtraDim, lin[idx_sel_ex()].w.data(), nullptr, ex_p, kSelExtraDim, D);
            for (int d = 0; d < D; ++d) {
                pair[d] = silu_f(ho[d] + tgt_proj[d] + prod_p[d] + ex_p[d] + step_proj[d]);
            }
            linear_vec(pair, lin[idx_prim_1()].w.data(), lin[idx_prim_1()].b.data(), h1, D, Dh);
            for (int d = 0; d < Dh; ++d) h1[d] = silu_f(h1[d]);
            linear_vec(h1, lin[idx_prim_3()].w.data(), lin[idx_prim_3()].b.data(), out1, Dh, 1);
            out_prim[t] = out1[0];

            linear_vec(pair, lin[idx_sec_1()].w.data(), lin[idx_sec_1()].b.data(), h1, D, Dh);
            for (int d = 0; d < Dh; ++d) h1[d] = silu_f(h1[d]);
            linear_vec(h1, lin[idx_sec_3()].w.data(), lin[idx_sec_3()].b.data(), out1, Dh, 1);
            out_sec[t] = out1[0] + (t >= P ? sec_fleet_bias : 0.0f);
        }
    }

    void decode_pct(
        const float* h_cls_k,
        const float* h_ent,
        int target_slot,
        int prim_slot,
        const float* sel_extra,
        float out_pct_logits[kNumPctBuckets]
    ) const {
        const int D = d_model;
        float inp[800];
        std::memcpy(inp, h_ent + static_cast<size_t>(target_slot) * D, D * sizeof(float));
        std::memcpy(inp + D, h_ent + static_cast<size_t>(prim_slot) * D, D * sizeof(float));
        std::memcpy(inp + 2 * D, h_cls_k, D * sizeof(float));
        std::memcpy(inp + 3 * D, sel_extra + static_cast<size_t>(prim_slot) * kSelExtraDim, kSelExtraDim * sizeof(float));
        float h0[256];
        linear_vec(inp, lin[idx_pct_0()].w.data(), lin[idx_pct_0()].b.data(), h0, 3 * D + kSelExtraDim, D);
        for (int d = 0; d < D; ++d) h0[d] = silu_f(h0[d]);
        linear_vec(h0, lin[idx_pct_2()].w.data(), lin[idx_pct_2()].b.data(), out_pct_logits, D, num_pct);
    }

    float decode_value_only(
        const float* h_cls,
        const float* h_ent,
        int T,
        float wdl_temp = 1.0f
    ) const {
        const int D = d_model;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> K(static_cast<size_t>(T) * D);
        std::vector<float> V(static_cast<size_t>(T) * D);
        linear_rows(h_ent, lin[idx_val_key()].w.data(), nullptr, K.data(), T, D, D);
        linear_rows(h_ent, lin[idx_val_val()].w.data(), nullptr, V.data(), T, D, D);

        std::vector<float> feat(static_cast<size_t>(num_vq + 1) * D, 0.0f);
        std::vector<float> sc(T);
        for (int q = 0; q < num_vq; ++q) {
            const float* qv = val_queries.data() + static_cast<size_t>(q) * D;
            float mx = -1e30f;
            for (int t = 0; t < T; ++t) {
                const float* kt = K.data() + static_cast<size_t>(t) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qv[d] * kt[d];
                sc[t] = dot * scale;
                if (sc[t] > mx) mx = sc[t];
            }
            float z = 0.0f;
            for (int t = 0; t < T; ++t) {
                sc[t] = std::exp(sc[t] - mx);
                z += sc[t];
            }
            float inv_z = 1.0f / z;
            float* dst = feat.data() + static_cast<size_t>(q) * D;
            for (int t = 0; t < T; ++t) {
                float w = sc[t] * inv_z;
                const float* vt = V.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) dst[d] += w * vt[d];
            }
        }
        std::memcpy(feat.data() + static_cast<size_t>(num_vq) * D, h_cls, D * sizeof(float));

        float h0[256], h1[256], h2[128], wdl[3];
        linear_vec(feat.data(), lin[idx_val_wdl_0()].w.data(), lin[idx_val_wdl_0()].b.data(), h0, (num_vq + 1) * D, D);
        layernorm_rows(h0, h1, ln[ln_val_wdl()].g.data(), ln[ln_val_wdl()].b.data(), 1, D);
        for (int d = 0; d < D; ++d) h1[d] = silu_f(h1[d]);
        linear_vec(h1, lin[idx_val_wdl_3()].w.data(), lin[idx_val_wdl_3()].b.data(), h2, D, D / 2);
        for (int d = 0; d < D / 2; ++d) h2[d] = silu_f(h2[d]);
        linear_vec(h2, lin[idx_val_wdl_5()].w.data(), lin[idx_val_wdl_5()].b.data(), wdl, D / 2, 3);

        if (wdl_temp != 1.0f) {
            for (int i = 0; i < 3; ++i) wdl[i] /= wdl_temp;
        }
        float mx = std::max(wdl[0], std::max(wdl[1], wdl[2]));
        float e0 = std::exp(wdl[0] - mx);
        float e1 = std::exp(wdl[1] - mx);
        float e2 = std::exp(wdl[2] - mx);
        float z = e0 + e1 + e2;
        return clamp_f((e2 - e0) / z, -1.0f, 1.0f);
    }
};

// ============================================================================
// Feature Extraction (Gen 7 base + Gen 8 physics augmentation + sel_extra)
// ============================================================================

static inline void reach_dijkstra_gen7(
    int P,
    const double* g_mat,
    const int* p_rel,
    const double* p_ships,
    int target,
    int side,
    bool own_only,
    double* dist,
    double* cost
) {
    uint8_t vis[kMaxPlanets] = {};
    for (int i = 0; i < P; ++i) {
        dist[i] = 1e9;
        cost[i] = 0.0;
    }
    dist[target] = 0.0;
    for (int it = 0; it < P; ++it) {
        int u = -1;
        double best = 1e9;
        for (int i = 0; i < P; ++i) {
            if (!vis[i] && dist[i] < best) { best = dist[i]; u = i; }
        }
        if (u < 0 || best >= 1e8) break;
        vis[u] = 1;
        double hop = 0.0;
        double ucost = 0.0;
        if (u != target) {
            if (own_only && p_rel[u] != side) continue;
            hop = kHopOverhead;
            ucost = cost[u] + ((p_rel[u] == side) ? 0.0 : p_ships[u]);
        }
        double base_t = best + hop;
        for (int v = 0; v < P; ++v) {
            if (vis[v]) continue;
            double nt = base_t + g_mat[v * P + u];
            if (nt < dist[v]) {
                dist[v] = nt;
                cost[v] = ucost;
            }
        }
    }
}

static inline EncodedState extract_gen7_state(
    const PlanetInput* planets_in, int n_planets,
    const FleetInput* fleets_in, int n_fleets,
    double width_in, double height_in, double speed_in,
    int tick, double tick_dt, int max_ticks,
    int player, bool allow_redirect,
    bool use_mx, bool use_my,
    int glob11_max_f = 0 // 0 => min(kMaxFleets, max(1, n_fleets)) matching _extract_gen8_cpp_one; else fixed max_f
) {
    EncodedState enc;
    enc.player = player;
    enc.allow_redirect = allow_redirect;

    const double width = std::max(1.0, width_in);
    const double height = std::max(1.0, height_in);
    const double diag = std::max(1.0, std::sqrt(width * width + height * height));
    const double speed = std::max(1e-3, speed_in);
    const double match_t = static_cast<double>(tick) * tick_dt;
    const double max_t_sec = std::max(1.0, static_cast<double>(max_ticks) * tick_dt);
    enc.map_diag = diag;
    enc.fleet_speed = speed;

    std::vector<PlanetInput> pl(planets_in, planets_in + n_planets);
    std::sort(pl.begin(), pl.end(), [](const PlanetInput& a, const PlanetInput& b) { return a.id < b.id; });
    if (static_cast<int>(pl.size()) > kMaxPlanets) pl.resize(kMaxPlanets);
    const int P = static_cast<int>(pl.size());
    enc.P = P;
    enc.planet_ids.resize(P);

    std::unordered_map<int32_t, int> slot_of;
    slot_of.reserve(static_cast<size_t>(P) * 2 + 1);
    double px[kMaxPlanets], py[kMaxPlanets], p_ships[kMaxPlanets], p_prod[kMaxPlanets], p_rad[kMaxPlanets];
    int p_rel[kMaxPlanets];
    float p_own_sign[kMaxPlanets];
    double my_ships = 0.0, en_ships = 0.0, my_prod = 0.0, en_prod = 0.0;
    int my_n = 0, en_n = 0;

    for (int i = 0; i < P; ++i) {
        enc.planet_ids[i] = pl[i].id;
        slot_of[pl[i].id] = i;
        px[i] = pl[i].x;
        py[i] = pl[i].y;
        p_ships[i] = pl[i].ships;
        p_prod[i] = pl[i].prod;
        p_rad[i] = pl[i].radius;
        if (pl[i].owner == player) {
            p_rel[i] = 0;
            p_own_sign[i] = 1.0f;
            my_ships += p_ships[i];
            my_prod += p_prod[i];
            ++my_n;
        } else if (pl[i].owner == 0) {
            p_rel[i] = 2;
            p_own_sign[i] = 0.0f;
        } else {
            p_rel[i] = 1;
            p_own_sign[i] = -1.0f;
            en_ships += p_ships[i];
            en_prod += p_prod[i];
            ++en_n;
        }
    }

    // Sort active fleets ascending by id
    std::vector<FleetInput> fl_sorted(fleets_in, fleets_in + n_fleets);
    std::sort(fl_sorted.begin(), fl_sorted.end(), [](const FleetInput& a, const FleetInput& b) { return a.id < b.id; });

    std::vector<int32_t> f_id;
    std::vector<int> f_tgt;
    std::vector<uint8_t> f_mine;
    std::vector<double> f_ships, f_x, f_y, f_r, f_e0, f_eta, f_e1;
    std::vector<int> own_idx, en_idx;

    double inc0[kMaxPlanets] = {}, inc1[kMaxPlanets] = {};
    double eta0[kMaxPlanets], eta1[kMaxPlanets];
    double arr[kMaxPlanets][8] = {};
    for (int i = 0; i < P; ++i) { eta0[i] = 1e9; eta1[i] = 1e9; }
    static constexpr double kHorizons[4] = {1.0, 3.0, 8.0, 15.0};

    for (const auto& fl : fl_sorted) {
        auto it = slot_of.find(fl.target_id);
        if (it == slot_of.end()) continue;
        int ti = it->second;
        int k = static_cast<int>(f_id.size());
        double dx = px[ti] - fl.x;
        double dy = py[ti] - fl.y;
        double dist = std::sqrt(dx * dx + dy * dy) - p_rad[ti] - kShipRadius;
        if (dist < 0.0) dist = 0.0;
        double e0 = std::max(0.0, dist - kShapeK * fl.radius) / speed;
        double e1 = std::max(0.0, dist + kShapeK * fl.radius) / speed;
        double eta = dist / speed;
        uint8_t mine = (fl.owner == player) ? 1u : 0u;

        f_id.push_back(fl.id);
        f_tgt.push_back(ti);
        f_mine.push_back(mine);
        f_ships.push_back(fl.ships);
        f_x.push_back(fl.x);
        f_y.push_back(fl.y);
        f_r.push_back(fl.radius);
        f_e0.push_back(e0);
        f_eta.push_back(eta);
        f_e1.push_back(e1);

        double span = e1 - e0;
        int base_h = mine ? 0 : 4;
        for (int h = 0; h < 4; ++h) {
            double frac;
            if (span < 1e-3) {
                frac = (kHorizons[h] >= e0) ? 1.0 : 0.0;
            } else {
                frac = (kHorizons[h] - e0) / span;
                if (frac < 0.0) frac = 0.0;
                else if (frac > 1.0) frac = 1.0;
            }
            arr[ti][base_h + h] += fl.ships * frac;
        }
        if (mine) {
            inc0[ti] += fl.ships;
            if (eta < eta0[ti]) eta0[ti] = eta;
            my_ships += fl.ships;
            own_idx.push_back(k);
        } else {
            inc1[ti] += fl.ships;
            if (eta < eta1[ti]) eta1[ti] = eta;
            en_ships += fl.ships;
            en_idx.push_back(k);
        }
    }

    const int nf = static_cast<int>(f_id.size());
    std::vector<int> pick;
    if (nf > kMaxFleets) {
        std::stable_sort(own_idx.begin(), own_idx.end(), [&](int a, int b) { return f_ships[a] > f_ships[b]; });
        std::stable_sort(en_idx.begin(), en_idx.end(), [&](int a, int b) { return f_ships[a] > f_ships[b]; });
        int n_own_keep = std::min(static_cast<int>(own_idx.size()), std::max(kMaxFleets / 2, kMaxFleets - static_cast<int>(en_idx.size())));
        int n_en_keep = std::min(static_cast<int>(en_idx.size()), kMaxFleets - n_own_keep);
        for (int i = 0; i < n_own_keep; ++i) pick.push_back(own_idx[i]);
        for (int i = 0; i < n_en_keep; ++i) pick.push_back(en_idx[i]);
    } else {
        pick.insert(pick.end(), own_idx.begin(), own_idx.end());
        pick.insert(pick.end(), en_idx.begin(), en_idx.end());
    }

    const int F = static_cast<int>(pick.size());
    const int T = P + F;
    enc.F = F;
    enc.T = T;
    enc.fleet_ids.resize(F);
    enc.tok7.assign(static_cast<size_t>(T) * kTok7Dim, 0.0f);
    enc.coords.assign(static_cast<size_t>(T) * 2, 0.0f);
    enc.ftgt.assign(T, -1);
    enc.sel_mask.assign(T, 0);
    enc.legal_targets.assign(P, 0);
    enc.raw_ships.assign(T, 0.0f);
    enc.raw_x.assign(T, 0.0f);
    enc.raw_y.assign(T, 0.0f);
    enc.raw_p_rad.assign(P, 0.0f);
    enc.raw_p_ships.assign(P, 0.0f);
    enc.raw_p_own_sign.assign(P, 0.0f);

    double p_dist[kMaxPlanets * kMaxPlanets] = {};
    double g_mat[kMaxPlanets * kMaxPlanets] = {};
    for (int i = 0; i < P; ++i) {
        for (int j = i + 1; j < P; ++j) {
            double dx = px[i] - px[j];
            double dy = py[i] - py[j];
            double d = std::sqrt(dx * dx + dy * dy);
            p_dist[i * P + j] = d;
            p_dist[j * P + i] = d;
            double gap = d - p_rad[i] - p_rad[j];
            double g = (gap > 0.0) ? (gap / speed) : 0.0;
            g_mat[i * P + j] = g;
            g_mat[j * P + i] = g;
        }
    }

    double ex_px[kMaxPlanets], ex_py[kMaxPlanets];
    int n_sendable_planets = 0;
    for (int i = 0; i < P; ++i) {
        ex_px[i] = use_mx ? (width - px[i]) : px[i];
        ex_py[i] = use_my ? (height - py[i]) : py[i];
        double dmy = diag, den = diag;
        if (my_n > 0) {
            double bm = 1e9;
            for (int j = 0; j < P; ++j) {
                if (j != i && p_rel[j] == 0 && p_dist[i * P + j] < bm) bm = p_dist[i * P + j];
            }
            dmy = std::min(bm, diag);
        }
        if (en_n > 0) {
            double be = 1e9;
            for (int j = 0; j < P; ++j) {
                if (j != i && p_rel[j] == 1 && p_dist[i * P + j] < be) be = p_dist[i * P + j];
            }
            den = std::min(be, diag);
        }
        double bal = ((p_rel[i] == 0) ? p_ships[i] : -p_ships[i]) + inc0[i] - inc1[i];
        float* row = enc.tok7.data() + static_cast<size_t>(i) * kTok7Dim;
        row[0] = 1.0f;
        row[2] = (p_rel[i] == 0) ? 1.0f : 0.0f;
        row[3] = (p_rel[i] == 1) ? 1.0f : 0.0f;
        row[4] = (p_rel[i] == 2) ? 1.0f : 0.0f;
        row[5] = static_cast<float>(ex_px[i] / width);
        row[6] = static_cast<float>(ex_py[i] / height);
        row[7] = static_cast<float>(p_prod[i] / 100.0);
        row[8] = static_cast<float>(p_ships[i] / 100.0);
        row[9] = static_cast<float>(std::log1p(std::max(0.0, p_ships[i])) / 5.0);
        row[10] = static_cast<float>(p_rad[i] / 30.0);
        row[11] = static_cast<float>(inc0[i] / 100.0);
        row[12] = static_cast<float>(inc1[i] / 100.0);
        row[13] = static_cast<float>(std::min(eta0[i], 20.0) / 20.0);
        row[14] = static_cast<float>(std::min(eta1[i], 20.0) / 20.0);
        row[15] = static_cast<float>(bal / 100.0);
        row[16] = static_cast<float>(dmy / diag);
        row[17] = static_cast<float>(den / diag);
        for (int h = 0; h < 8; ++h) row[18 + h] = static_cast<float>(arr[i][h] / 100.0);

        enc.coords[i * 2 + 0] = static_cast<float>(ex_px[i] / diag);
        enc.coords[i * 2 + 1] = static_cast<float>(ex_py[i] / diag);
        enc.raw_ships[i] = static_cast<float>(p_ships[i]);
        enc.raw_x[i] = static_cast<float>(px[i]);
        enc.raw_y[i] = static_cast<float>(py[i]);
        enc.raw_p_rad[i] = static_cast<float>(p_rad[i]);
        enc.raw_p_ships[i] = static_cast<float>(p_ships[i]);
        enc.raw_p_own_sign[i] = p_own_sign[i];
        uint8_t can_send = (p_rel[i] == 0 && p_ships[i] >= 1.0 - 1e-9) ? 1u : 0u;
        enc.sel_mask[i] = can_send;
        if (can_send) ++n_sendable_planets;
    }

    int n_redir_fleets = 0;
    int own_fl_to_tgt[kMaxPlanets] = {};
    if (F > 0) {
        std::vector<double> f_gap(static_cast<size_t>(nf) * P);
        for (int q = 0; q < nf; ++q) {
            for (int u = 0; u < P; ++u) {
                double dx = px[u] - f_x[q];
                double dy = py[u] - f_y[q];
                double fg = std::sqrt(dx * dx + dy * dy) - p_rad[u] - kShipRadius;
                f_gap[static_cast<size_t>(q) * P + u] = (fg > 0.0) ? (fg / speed) : 0.0;
            }
        }
        uint8_t has_cache[kMaxPlanets] = {};
        double to_p_cache[kMaxPlanets][2][kMaxPlanets];
        double ta_p_cache[kMaxPlanets][2][kMaxPlanets];
        double ca_p_cache[kMaxPlanets][2][kMaxPlanets];

        for (int ks = 0; ks < F; ++ks) {
            int f_idx = pick[ks];
            int ti = f_tgt[f_idx];
            int r = P + ks;
            enc.fleet_ids[ks] = f_id[f_idx];

            double ex_fx = use_mx ? (width - f_x[f_idx]) : f_x[f_idx];
            double ex_fy = use_my ? (height - f_y[f_idx]) : f_y[f_idx];
            uint8_t mine = f_mine[f_idx];
            float* row = enc.tok7.data() + static_cast<size_t>(r) * kTok7Dim;
            row[1] = 1.0f;
            row[2] = mine ? 1.0f : 0.0f;
            row[3] = mine ? 0.0f : 1.0f;
            row[5] = static_cast<float>(ex_fx / width);
            row[6] = static_cast<float>(ex_fy / height);
            row[8] = static_cast<float>(f_ships[f_idx] / 100.0);
            row[9] = static_cast<float>(std::log1p(std::max(0.0, f_ships[f_idx])) / 5.0);
            row[10] = static_cast<float>(f_r[f_idx] / 30.0);
            row[26] = static_cast<float>(ex_px[ti] / width);
            row[27] = static_cast<float>(ex_py[ti] / height);
            row[28] = static_cast<float>(std::min(f_eta[f_idx], 20.0) / 20.0);
            row[29] = p_own_sign[ti];
            row[30] = static_cast<float>(p_ships[ti] / 100.0);
            row[31] = static_cast<float>(p_prod[ti] / 100.0);
            row[32] = static_cast<float>(std::min(f_e0[f_idx], 20.0) / 20.0);
            row[33] = static_cast<float>(std::min(f_e1[f_idx], 20.0) / 20.0);

            if (!has_cache[ti]) {
                double dummy_c[kMaxPlanets];
                for (int sd = 0; sd < 2; ++sd) {
                    reach_dijkstra_gen7(P, g_mat, p_rel, p_ships, ti, sd, true, to_p_cache[ti][sd], dummy_c);
                    reach_dijkstra_gen7(P, g_mat, p_rel, p_ships, ti, sd, false, ta_p_cache[ti][sd], ca_p_cache[ti][sd]);
                }
                has_cache[ti] = 1;
            }
            const double dls[3] = {f_e0[f_idx], f_eta[f_idx], f_e1[f_idx]};
            for (int sd = 0; sd < 2; ++sd) {
                const double* to_p = to_p_cache[ti][sd];
                const double* ta_p = ta_p_cache[ti][sd];
                const double* ca_p = ca_p_cache[ti][sd];
                double rv[3] = {0.0, 0.0, 0.0};
                for (int i = 0; i < P; ++i) {
                    if (i == ti || p_rel[i] != sd) continue;
                    double ps = p_ships[i];
                    double net_any = std::max(0.0, ps - ca_p[i]);
                    for (int di = 0; di < 3; ++di) {
                        double vo = (to_p[i] <= dls[di]) ? ps : 0.0;
                        double va = (ta_p[i] <= dls[di]) ? net_any : 0.0;
                        rv[di] += std::max(vo, va);
                    }
                }
                for (int q = 0; q < nf; ++q) {
                    if (q == f_idx) continue;
                    int qsd = f_mine[q] ? 0 : 1;
                    if (qsd != sd) continue;
                    double best_to = 1e9, best_ta = 1e9, best_ca = 0.0;
                    const double* fg_row = f_gap.data() + static_cast<size_t>(q) * P;
                    for (int u = 0; u < P; ++u) {
                        double fg = fg_row[u];
                        double hop_u = (u == ti) ? 0.0 : kHopOverhead;
                        if (u == ti || p_rel[u] == sd) {
                            double cto = fg + hop_u + to_p[u];
                            if (cto < best_to) best_to = cto;
                        }
                        double cta = fg + hop_u + ta_p[u];
                        if (cta < best_ta) {
                            best_ta = cta;
                            best_ca = ca_p[u] + ((u != ti && p_rel[u] != sd) ? p_ships[u] : 0.0);
                        }
                    }
                    double qs = f_ships[q];
                    double net_any = std::max(0.0, qs - best_ca);
                    for (int di = 0; di < 3; ++di) {
                        double vo = (best_to <= dls[di]) ? qs : 0.0;
                        double va = (best_ta <= dls[di]) ? net_any : 0.0;
                        rv[di] += std::max(vo, va);
                    }
                }
                for (int di = 0; di < 3; ++di) {
                    row[34 + sd * 3 + di] = static_cast<float>(rv[di] / 100.0);
                }
            }

            enc.coords[r * 2 + 0] = static_cast<float>(ex_fx / diag);
            enc.coords[r * 2 + 1] = static_cast<float>(ex_fy / diag);
            enc.ftgt[r] = ti;
            enc.raw_ships[r] = static_cast<float>(f_ships[f_idx]);
            enc.raw_x[r] = static_cast<float>(f_x[f_idx]);
            enc.raw_y[r] = static_cast<float>(f_y[f_idx]);
            uint8_t can_redir = (allow_redirect && mine) ? 1u : 0u;
            enc.sel_mask[r] = can_redir;
            if (can_redir) {
                ++n_redir_fleets;
                ++own_fl_to_tgt[ti];
            }
        }
    }

    for (int j = 0; j < P; ++j) {
        int other_p = n_sendable_planets - (enc.sel_mask[j] ? 1 : 0);
        int other_f = n_redir_fleets - own_fl_to_tgt[j];
        enc.legal_targets[j] = (other_p > 0 || other_f > 0) ? 1u : 0u;
    }

    enc.glob7[0] = static_cast<float>(std::min(1.0, match_t / max_t_sec));
    enc.glob7[1] = (match_t < kOpeningSwapT) ? 1.0f : 0.0f;
    enc.glob7[2] = allow_redirect ? 1.0f : 0.0f;
    enc.glob7[3] = static_cast<float>(my_ships / 500.0);
    enc.glob7[4] = static_cast<float>(en_ships / 500.0);
    enc.glob7[5] = static_cast<float>(my_prod / 500.0);
    enc.glob7[6] = static_cast<float>(en_prod / 500.0);
    enc.glob7[7] = static_cast<float>(static_cast<double>(my_n) / 26.0);
    enc.glob7[8] = static_cast<float>(static_cast<double>(en_n) / 26.0);
    enc.glob7[9] = static_cast<float>((my_ships + 1.0) / (my_ships + en_ships + 2.0));
    enc.glob7[10] = static_cast<float>((my_prod + 1.0) / (my_prod + en_prod + 2.0));
    int mf_norm = (glob11_max_f > 0) ? glob11_max_f : std::min(kMaxFleets, std::max(1, n_fleets));
    enc.glob7[11] = static_cast<float>(static_cast<double>(F) / static_cast<double>(mf_norm));
    return enc;
}

static inline AugmentedState augment_gen8(
    const EncodedState& enc,
    int pair_dim_out = kPairDim,
    bool fp16_surplus_cmp = false
) {
    AugmentedState aug;
    const int P = enc.P;
    const int T = enc.T;
    const int pdim = (pair_dim_out >= 10) ? 10 : kPairDim;
    aug.P = P;
    aug.T = T;
    aug.pair_dim = pdim;
    aug.tok8.assign(static_cast<size_t>(T) * kTok8Dim, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::memcpy(aug.tok8.data() + static_cast<size_t>(t) * kTok8Dim,
                    enc.tok7.data() + static_cast<size_t>(t) * kTok7Dim,
                    kTok7Dim * sizeof(float));
    }

    float tot_map_prod = 0.0f;
    float my_pl_ships = 0.0f;
    float neut_prod = 0.0f;
    for (int p = 0; p < P; ++p) {
        const float* r7 = enc.tok7.data() + static_cast<size_t>(p) * kTok7Dim;
        float prod = r7[7] * 100.0f;
        tot_map_prod += prod;
        if (r7[2] > 0.5f) my_pl_ships += enc.raw_p_ships[p];
        if (r7[4] > 0.5f) neut_prod += prod;
    }
    if (tot_map_prod < 1.0f) tot_map_prod = 1.0f;
    float my_tot_ships = std::max(1.0f, enc.glob7[3] * 500.0f);

    static constexpr float kH[4] = {1.0f, 3.0f, 8.0f, 15.0f};
    std::vector<float> proj_net(static_cast<size_t>(P) * 4, 0.0f);

    for (int p = 0; p < P; ++p) {
        const float* r7 = enc.tok7.data() + static_cast<size_t>(p) * kTok7Dim;
        float* r8 = aug.tok8.data() + static_cast<size_t>(p) * kTok8Dim;
        float p_mine = r7[2], p_enemy = r7[3], p_neut = r7[4];
        float p_prod = r7[7] * 100.0f;
        float p_sh = enc.raw_p_ships[p];
        float own_sign = enc.raw_p_own_sign[p];
        float inc0 = r7[11] * 100.0f;
        float inc1 = r7[12] * 100.0f;
        float eta0 = r7[13] * 20.0f;
        float eta1 = r7[14] * 20.0f;
        float dmy = r7[16], den = r7[17];
        float prod_rate = p_prod / static_cast<float>(kProdDivisor);
        float min_eta = std::min(eta0, eta1);

        for (int h = 0; h < 4; ++h) {
            float am = r7[18 + h] * 100.0f;
            float ae = r7[22 + h] * 100.0f;
            float pn;
            if (p_neut > 0.5f) {
                float rem_t = std::max(0.0f, kH[h] - min_eta);
                if (am > p_sh + ae) {
                    pn = (am - p_sh - ae) + prod_rate * rem_t;
                } else if (ae > p_sh + am) {
                    pn = -(ae - p_sh - am) - prod_rate * rem_t;
                } else {
                    pn = (am - ae) * 0.25f;
                }
            } else {
                pn = own_sign * p_sh + own_sign * prod_rate * kH[h] + am - ae;
            }
            proj_net[p * 4 + h] = pn;
            r8[26 + h] = clamp_f(pn / 100.0f, -5.0f, 5.0f);
            r8[30 + h] = std::tanh(pn / 12.0f);
        }

        float need_en = std::max(0.0f, p_sh + inc1 + prod_rate * 4.0f - inc0);
        float need_nu = std::max(0.0f, p_sh + 0.5f * inc1 - inc0);
        float need_my = std::max(0.0f, inc1 - (p_sh + inc0));
        float t_need = p_enemy * need_en + p_neut * need_nu + p_mine * need_my;
        float src_surplus = p_mine * std::max(0.0f, p_sh + inc0 - inc1);
        float neut_roi = p_neut * ((p_prod + 10.0f) / (p_sh + 10.0f));
        float contested = (inc0 > 0.5f && inc1 > 0.5f) ? 1.0f : 0.0f;
        float my_first = ((eta0 + 0.1f < eta1) && (inc0 > 0.5f)) ? 1.0f : 0.0f;

        r8[34] = clamp_f(t_need / 100.0f, 0.0f, 5.0f);
        r8[35] = clamp_f(src_surplus / 100.0f, 0.0f, 5.0f);
        r8[36] = clamp_f(neut_roi / 5.0f, 0.0f, 4.0f);
        r8[37] = contested;
        r8[38] = my_first;
        r8[39] = p_prod / tot_map_prod;
        r8[40] = clamp_f(p_sh / my_tot_ships, 0.0f, 2.0f);
        r8[41] = clamp_f(proj_net[p * 4 + 1] / 50.0f, -5.0f, 5.0f);
        r8[42] = clamp_f(proj_net[p * 4 + 2] / 50.0f, -5.0f, 5.0f);
        r8[43] = clamp_f(inc1 / (p_sh + inc0 + 5.0f), 0.0f, 4.0f);
        r8[44] = clamp_f(inc0 / (p_sh + inc1 + 5.0f), 0.0f, 4.0f);
        r8[45] = clamp_f(den - dmy, -1.0f, 1.0f);
        r8[46] = clamp_f(neut_roi / (dmy * 4.0f + 0.5f), 0.0f, 5.0f);
        r8[47] = (p_prod >= 95.0f) ? 1.0f : 0.0f;
    }

    // Fleets cols 40..47
    for (int t = P; t < T; ++t) {
        const float* r7 = enc.tok7.data() + static_cast<size_t>(t) * kTok7Dim;
        float* r8 = aug.tok8.data() + static_cast<size_t>(t) * kTok8Dim;
        float f_sign = 2.0f * r7[2] - 1.0f;
        float f_sh = enc.raw_ships[t];
        int ft = enc.ftgt[t];
        r8[42] = clamp_f(f_sh / my_tot_ships, 0.0f, 2.0f);
        if (ft >= 0 && ft < P) {
            float tgt_proj8 = proj_net[ft * 4 + 2];
            float tgt_bal = enc.tok7[static_cast<size_t>(ft) * kTok7Dim + 15] * 100.0f;
            float tgt_sh = enc.raw_p_ships[ft];
            float m_wo = f_sign * (tgt_proj8 - f_sign * f_sh);
            float b_wo = f_sign * (tgt_bal - f_sign * f_sh);
            r8[40] = clamp_f(m_wo / 100.0f, -5.0f, 5.0f);
            // In IEEE-754 float32, (float32_to_fp16(x) > 5.0) is bit-exact with (x > 5.001953125f)
            r8[41] = (m_wo > (fp16_surplus_cmp ? 5.001953125f : 5.0f)) ? 1.0f : 0.0f;
            r8[43] = clamp_f(f_sh / (tgt_sh + 5.0f), 0.0f, 4.0f);
            r8[44] = clamp_f(b_wo / 100.0f, -5.0f, 5.0f);
            r8[45] = (m_wo < 0.0f && (f_sign * tgt_proj8) > 0.0f) ? 1.0f : 0.0f;
            r8[46] = (m_wo > 15.0f) ? 1.0f : 0.0f;
            r8[47] = std::tanh(f_sh / (tgt_sh + 10.0f));
        }
    }

    // Enriched globals (16)
    std::memcpy(aug.glob8, enc.glob7, kGlob7Dim * sizeof(float));
    aug.glob8[1] = std::exp(-enc.glob7[0] * 6.0f);
    aug.glob8[12] = static_cast<float>(P) / 32.0f;
    aug.glob8[13] = clamp_f(static_cast<float>(enc.map_diag) / 750.0f, 0.0f, 2.0f);
    aug.glob8[14] = clamp_f((my_tot_ships - my_pl_ships) / my_tot_ships, 0.0f, 1.0f);
    aug.glob8[15] = clamp_f(neut_prod / tot_map_prod, 0.0f, 1.0f);

    // Pairwise surface-ETA edge tensor: 8 features (Gen 8.5) or 10 features (Gen 8.6)
    aug.pair_feat.assign(static_cast<size_t>(T) * T * pdim, 0.0f);
    std::vector<float> rad_all(T, static_cast<float>(kShipRadius));
    for (int p = 0; p < P; ++p) rad_all[p] = enc.raw_p_rad[p];
    const float spd = std::max(1e-3f, static_cast<float>(enc.fleet_speed));

    // Precompute earliest committed enemy fleet ETA per target j (for Gen 8.6 cols 8..9)
    std::vector<float> min_en_eta(T, 99.0f);
    if (pdim >= 10) {
        for (int i = 0; i < T; ++i) {
            const float* ri = enc.tok7.data() + static_cast<size_t>(i) * kTok7Dim;
            if (ri[1] > 0.5f && ri[3] > 0.5f) {
                int fti = enc.ftgt[i];
                if (fti >= 0 && fti < T) {
                    float cur_eta_i = ri[28] * 20.0f;
                    if (cur_eta_i < min_en_eta[fti]) min_en_eta[fti] = cur_eta_i;
                }
            }
        }
    }

    for (int i = 0; i < T; ++i) {
        const float* ri = enc.tok7.data() + static_cast<size_t>(i) * kTok7Dim;
        float xi = enc.raw_x[i], yi = enc.raw_y[i], radi = rad_all[i];
        int fti = enc.ftgt[i];
        float mine_i = ri[2], enemy_i = ri[3], is_fl_i = ri[1];
        float cur_eta_i = ri[28] * 20.0f;
        float my_fl_i = is_fl_i * mine_i;
        for (int j = 0; j < T; ++j) {
            const float* rj = enc.tok7.data() + static_cast<size_t>(j) * kTok7Dim;
            float dx = xi - enc.raw_x[j];
            float dy = yi - enc.raw_y[j];
            float dist_u = std::sqrt(std::max(1e-12f, dx * dx + dy * dy));
            float surf_d = std::max(0.0f, dist_u - radi - rad_all[j]);
            float surf_eta = surf_d / spd;
            int ftj = enc.ftgt[j];
            float is_ft = (fti == j && fti >= 0) ? 1.0f : 0.0f;
            float is_tf = (ftj == i && ftj >= 0) ? 1.0f : 0.0f;
            float same_tgt = (fti >= 0 && fti == ftj && i != j) ? 1.0f : 0.0f;
            float same_own = mine_i * rj[2] + enemy_i * rj[3];
            float opp_own = mine_i * rj[3] + enemy_i * rj[2];
            float redir_delta = is_fl_i * rj[0] * clamp_f((cur_eta_i - surf_eta) / 10.0f, -2.0f, 2.0f);

            float* pf = aug.pair_feat.data() + (static_cast<size_t>(i) * T + j) * pdim;
            pf[0] = clamp_f(surf_eta / 20.0f, 0.0f, 2.0f);
            pf[1] = clamp_f(std::log1p(surf_eta) / 3.0f, 0.0f, 2.0f);
            pf[2] = is_ft;
            pf[3] = is_tf;
            pf[4] = same_tgt;
            pf[5] = same_own;
            pf[6] = opp_own;
            pf[7] = redir_delta;
            if (pdim >= 10) {
                float has_en_threat = (min_en_eta[j] < 90.0f) ? 1.0f : 0.0f;
                float is_pl_j = rj[0];
                pf[8] = has_en_threat * is_pl_j * std::tanh((min_en_eta[j] - surf_eta) / 5.0f);
                float div_val = (has_en_threat > 0.5f)
                    ? ((surf_eta < min_en_eta[j]) ? 1.0f : 0.0f)
                    : (((surf_eta <= 6.0f) ? 1.0f : 0.0f) * (1.0f - rj[2]));
                pf[9] = my_fl_i * is_pl_j * div_val;
            }
        }
    }
    return aug;
}

static inline void compute_dynamic_legal_targets(
    const EncodedState& enc,
    const std::vector<float>& rem_ships,
    const std::vector<uint8_t>& used_tgt,
    const std::vector<uint8_t>& used_fleet,
    std::vector<uint8_t>& out_lt
) {
    const int P = enc.P;
    const int T = enc.T;
    out_lt.assign(P, 0);
    int n_pl = 0;
    uint8_t pl_avail[kMaxPlanets] = {};
    for (int i = 0; i < P; ++i) {
        if (enc.sel_mask[i] && rem_ships[i] >= 1.0f - 1e-6f) {
            pl_avail[i] = 1;
            ++n_pl;
        }
    }
    int n_fl = 0;
    int same_fl[kMaxPlanets] = {};
    for (int t = P; t < T; ++t) {
        if (enc.sel_mask[t] && !used_fleet[t]) {
            ++n_fl;
            int ft = enc.ftgt[t];
            if (ft >= 0 && ft < P) ++same_fl[ft];
        }
    }
    for (int j = 0; j < P; ++j) {
        if (used_tgt[j]) continue;
        bool has_p = (n_pl - (pl_avail[j] ? 1 : 0)) > 0;
        bool has_f = (n_fl - same_fl[j]) > 0;
        out_lt[j] = (has_p || has_f) ? 1u : 0u;
    }
}

static inline void compute_sel_extra(
    const EncodedState& enc,
    const AugmentedState& aug,
    int target_slot,
    const std::vector<float>& rem_ships,
    const std::vector<uint8_t>& used_fleet,
    const std::vector<float>& committed,
    std::vector<float>& out_ex,      // (T, 14)
    std::vector<uint8_t>& out_legal  // (T,)
) {
    const int P = enc.P;
    const int T = enc.T;
    out_ex.assign(static_cast<size_t>(T) * kSelExtraDim, 0.0f);
    out_legal.assign(T, 0);
    if (target_slot < 0 || target_slot >= P) return;

    float tx = enc.raw_x[target_slot];
    float ty = enc.raw_y[target_slot];
    float tr = enc.raw_p_rad[target_slot];
    float t_sign = enc.raw_p_own_sign[target_slot];
    float t_need = aug.tok8[static_cast<size_t>(target_slot) * kTok8Dim + 34] * 100.0f;
    float t_comm = committed[target_slot];
    float rem_need = std::max(0.0f, t_need - t_comm);
    float diag = std::max(1.0f, static_cast<float>(enc.map_diag));
    float spd = std::max(1e-3f, static_cast<float>(enc.fleet_speed));

    for (int t = 0; t < T; ++t) {
        bool is_fl = (t >= P);
        float dx = enc.raw_x[t] - tx;
        float dy = enc.raw_y[t] - ty;
        float dist = std::sqrt(std::max(0.0f, dx * dx + dy * dy));
        float surf_d = std::max(0.0f, dist - tr - static_cast<float>(kShipRadius));
        float eta = surf_d / spd;

        const float* r8 = aug.tok8.data() + static_cast<size_t>(t) * kTok8Dim;
        float cur_eta = r8[28] * 20.0f;
        float eta_delta = is_fl ? clamp_f((cur_eta - eta) / 10.0f, -2.0f, 2.0f) : 0.0f;
        int ft = enc.ftgt[t];
        float cur_tgt_sign = (is_fl && ft >= 0 && ft < P) ? enc.raw_p_own_sign[ft] : 0.0f;
        float src_surplus = is_fl ? 0.0f : r8[35];
        float cur_tgt_margin = is_fl ? r8[40] : 0.0f;
        float rem_frac = clamp_f(rem_ships[t] / std::max(1.0f, enc.raw_ships[t]), 0.0f, 1.0f);
        float is_threat = is_fl ? 0.0f : ((r8[43] > 0.5f) ? 1.0f : 0.0f);

        float* ex = out_ex.data() + static_cast<size_t>(t) * kSelExtraDim;
        ex[0] = clamp_f(dist / diag, 0.0f, 1.5f);
        ex[1] = clamp_f(eta / 20.0f, 0.0f, 2.0f);
        ex[2] = is_fl ? 1.0f : 0.0f;
        ex[3] = eta_delta;
        ex[4] = clamp_f(rem_ships[t] / 100.0f, 0.0f, 5.0f);
        ex[5] = clamp_f(rem_ships[t] / (rem_need + 5.0f), 0.0f, 4.0f);
        ex[6] = cur_tgt_sign;
        ex[7] = t_sign;
        ex[8] = clamp_f(rem_need / 100.0f, 0.0f, 5.0f);
        ex[9] = clamp_f(src_surplus, 0.0f, 5.0f);
        ex[10] = clamp_f(cur_tgt_margin, -5.0f, 5.0f);
        ex[11] = rem_frac;
        ex[12] = clamp_f(t_comm / 100.0f, 0.0f, 5.0f);
        ex[13] = is_threat;

        if (!is_fl) {
            out_legal[t] = (enc.sel_mask[t] && t != target_slot && rem_ships[t] >= 1.0f - 1e-6f) ? 1u : 0u;
        } else {
            out_legal[t] = (enc.sel_mask[t] && !used_fleet[t] && ft != target_slot) ? 1u : 0u;
        }
    }
}

// ============================================================================
// Pure Autoregressive Agent (`GalconGen8Agent`)
// ============================================================================

struct DecodeARResult {
    std::vector<Suborder> suborders;
    double tot_lp = 0.0;
    float first_gate_logit = 0.0f;
    std::vector<float> first_tgt_logits;
};

static inline std::vector<OrderOut> decode_suborders_to_orders(
    const EncodedState& enc,
    const std::vector<Suborder>& suborders,
    const FleetInput* fleets_in,
    int n_fleets
) {
    const int P = enc.P;
    const int F = enc.F;
    std::vector<double> rem_ships(P);
    for (int i = 0; i < P; ++i) rem_ships[i] = static_cast<double>(enc.raw_ships[i]);
    std::vector<uint8_t> used_f(F, 0);

    std::unordered_map<int32_t, const FleetInput*> fmap;
    if (enc.allow_redirect && n_fleets > 0) {
        fmap.reserve(static_cast<size_t>(n_fleets) * 2 + 1);
        for (int i = 0; i < n_fleets; ++i) fmap[fleets_in[i].id] = &fleets_in[i];
    }

    std::vector<OrderOut> orders;
    for (const auto& sub : suborders) {
        if (sub.tgt_slot < 0 || sub.tgt_slot >= P) continue;
        int32_t dst_id = enc.planet_ids[sub.tgt_slot];
        int pct = std::max(5, std::min(100, (sub.pct_bucket + 1) * 5));
        for (int i = 0; i < P; ++i) {
            if (i == sub.tgt_slot || !sub.sel_bits[i]) continue;
            double sent = std::floor(rem_ships[i] * static_cast<double>(pct) / 100.0 + 0.5);
            if (sent >= 1.0 - 1e-9 && rem_ships[i] >= 1.0 - 1e-9) {
                orders.push_back({1, enc.planet_ids[i], dst_id, pct});
                rem_ships[i] = std::max(0.0, rem_ships[i] - sent);
            }
        }
        if (enc.allow_redirect) {
            for (int k = 0; k < F; ++k) {
                if (used_f[k] || !sub.sel_bits[P + k]) continue;
                int32_t fid = enc.fleet_ids[k];
                auto it = fmap.find(fid);
                if (it != fmap.end() && it->second->owner == enc.player && it->second->target_id != dst_id) {
                    orders.push_back({2, fid, dst_id, 0});
                    used_f[k] = 1;
                }
            }
        }
    }
    return orders;
}

class PureAgent {
public:
    float gate_bias = 0.0f;
    float gate_threshold = 0.50f;
    float sel_threshold = 0.50f;
    float redir_threshold = 0.50f;
    int opening_k_max = 3;
    int midgame_k_max = 0; // 0 = use model.midgame_k_max (2 for Gen 8.5, 3 for Gen 8.6)

    // Mirror latch per player (1 or 2)
    bool has_mirror[3] = {};
    bool mirror_x[3] = {};
    bool mirror_y[3] = {};

    void reset() {
        for (int i = 0; i < 3; ++i) {
            has_mirror[i] = false;
            mirror_x[i] = false;
            mirror_y[i] = false;
        }
    }

    void get_mirror(
        const PlanetInput* planets, int n_planets,
        double width, double height, int tick, int player,
        bool& out_mx, bool& out_my
    ) {
        int slot = (player >= 0 && player < 3) ? player : 0;
        if (tick == 0 || !has_mirror[slot]) {
            // Sort by planet id to match Python tie-breaking
            std::vector<int> idx(n_planets);
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return planets[a].id < planets[b].id; });
            double best_prod = -1.0, bx = 0.0, by = 0.0;
            for (int i : idx) {
                if (planets[i].owner == player && planets[i].prod > best_prod) {
                    best_prod = planets[i].prod;
                    bx = planets[i].x;
                    by = planets[i].y;
                }
            }
            mirror_x[slot] = (bx > width * 0.5);
            mirror_y[slot] = (by > height * 0.5);
            has_mirror[slot] = true;
        }
        out_mx = mirror_x[slot];
        out_my = mirror_y[slot];
    }

    DecodeARResult decode_ar_suborders(
        const Model& model,
        const EncodedState& enc,
        const AugmentedState& aug,
        const std::vector<float>& h_cls,
        const std::vector<float>& h_ent,
        int k_max,
        int force_first_target = -1
    ) const {
        DecodeARResult out;
        const int P = enc.P;
        const int T = enc.T;
        const int D = model.d_model;
        out.first_tgt_logits.assign(P, -1e9f);

        std::vector<float> rem_ships = enc.raw_ships;
        float init_my_ships = 0.0f;
        for (int i = 0; i < P; ++i) {
            if (enc.raw_p_own_sign[i] > 0.5f) init_my_ships += enc.raw_ships[i];
        }
        if (init_my_ships < 1.0f) init_my_ships = 1.0f;

        std::vector<uint8_t> used_tgt(P, 0);
        std::vector<uint8_t> used_fleet(T, 0);
        std::vector<float> committed(P, 0.0f);

        std::vector<float> h_own(static_cast<size_t>(T) * D);
        linear_rows(h_ent.data(), model.lin[model.idx_sel_own()].w.data(), model.lin[model.idx_sel_own()].b.data(), h_own.data(), T, D, D);
        const float open_smooth = std::exp(-enc.glob7[0] * 6.0f);

        std::vector<uint8_t> lt_k;
        std::vector<float> tgt_l, sel_ex, prim_l, sec_l;
        std::vector<uint8_t> legal_sel;
        float h_cls_k[256];
        float pct_l[kNumPctBuckets];

        for (int k = 0; k < k_max; ++k) {
            compute_dynamic_legal_targets(enc, rem_ships, used_tgt, used_fleet, lt_k);
            int n_lt = 0;
            for (int i = 0; i < P; ++i) n_lt += lt_k[i];
            if (n_lt == 0) break;

            float rem_my = 0.0f, comm_sum = 0.0f;
            for (int i = 0; i < P; ++i) {
                if (enc.raw_p_own_sign[i] > 0.5f) rem_my += rem_ships[i];
                comm_sum += committed[i];
            }
            float step_sum[4] = {
                clamp_f(rem_my / init_my_ships, 0.0f, 1.0f),
                clamp_f(comm_sum / 100.0f, 0.0f, 5.0f),
                static_cast<float>(n_lt) / static_cast<float>(model.use_v2_norm ? kMaxPlanets : P),
                open_smooth,
            };
            model.make_step_cls(h_cls.data(), k, step_sum, h_cls_k);
            float gate_l = -20.0f;
            model.decode_gate_and_target(
                h_cls_k, h_ent.data(), P, lt_k.data(), k, committed.data(), used_tgt.data(),
                gate_l, tgt_l
            );
            if (k == 0) {
                if (gate_bias != 0.0f) gate_l += gate_bias;
                out.first_gate_logit = gate_l;
                out.first_tgt_logits = tgt_l;
            }

            // Compute log_softmax(tgt_l)
            float tmax = -1e30f;
            int argmax_t = 0;
            for (int i = 0; i < P; ++i) {
                if (tgt_l[i] > tmax) { tmax = tgt_l[i]; argmax_t = i; }
            }
            double lse = 0.0;
            for (int i = 0; i < P; ++i) lse += std::exp(static_cast<double>(tgt_l[i] - tmax));
            double log_z = static_cast<double>(tmax) + std::log(lse);

            int tgt_slot = -1;
            if (force_first_target >= 0 && k == 0) {
                tgt_slot = force_first_target;
                out.tot_lp += static_cast<double>(logsigmoid_f(gate_l));
                out.tot_lp += static_cast<double>(tgt_l[tgt_slot]) - log_z;
            } else {
                float p_act = sigmoid_f(gate_l);
                if (p_act < gate_threshold) {
                    out.tot_lp += static_cast<double>(logsigmoid_f(-gate_l));
                    break;
                }
                out.tot_lp += static_cast<double>(logsigmoid_f(gate_l));
                tgt_slot = argmax_t;
                out.tot_lp += static_cast<double>(tgt_l[tgt_slot]) - log_z;
            }

            compute_sel_extra(enc, aug, tgt_slot, rem_ships, used_fleet, committed, sel_ex, legal_sel);
            bool any_sel = false;
            for (int t = 0; t < T; ++t) if (legal_sel[t]) { any_sel = true; break; }
            if (!any_sel) break;

            model.decode_sources(h_cls_k, h_ent.data(), h_own.data(), T, P, tgt_slot, sel_ex.data(), legal_sel.data(), prim_l, sec_l);
            int prim_i = 0;
            float pmax = -1e30f;
            for (int t = 0; t < T; ++t) {
                if (prim_l[t] > pmax) { pmax = prim_l[t]; prim_i = t; }
            }
            model.decode_pct(h_cls_k, h_ent.data(), tgt_slot, prim_i, sel_ex.data(), pct_l);
            int pct_b = 0;
            float pct_max = -1e30f;
            for (int b = 0; b < kNumPctBuckets; ++b) {
                if (pct_l[b] > pct_max) { pct_max = pct_l[b]; pct_b = b; }
            }

            Suborder sub;
            sub.tgt_slot = tgt_slot;
            sub.pct_bucket = pct_b;
            sub.sel_bits.assign(T, 0);
            for (int t = 0; t < T; ++t) {
                if (!legal_sel[t]) continue;
                float thr = (t >= P) ? redir_threshold : sel_threshold;
                if (sigmoid_f(sec_l[t]) >= thr) sub.sel_bits[t] = 1;
            }
            sub.sel_bits[prim_i] = 1;
            out.suborders.push_back(sub);

            // Dynamic state update for next AR sub-order
            used_tgt[tgt_slot] = 1;
            float pct_val = static_cast<float>((pct_b + 1) * 5);
            float comm_add = 0.0f;
            for (int i = 0; i < P; ++i) {
                if (!sub.sel_bits[i]) continue;
                float sent = std::floor(rem_ships[i] * (pct_val / 100.0f) + 0.5f);
                rem_ships[i] = std::max(0.0f, rem_ships[i] - sent);
                comm_add += sent;
            }
            for (int t = P; t < T; ++t) {
                if (!sub.sel_bits[t]) continue;
                used_fleet[t] = 1;
                comm_add += rem_ships[t];
            }
            committed[tgt_slot] += comm_add;
        }
        return out;
    }

    std::vector<OrderOut> act(
        const Model& model,
        const PlanetInput* planets, int n_planets,
        const FleetInput* fleets, int n_fleets,
        double width, double height, double speed,
        int tick, double tick_dt, int max_ticks,
        int player, bool allow_redirect
    ) {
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
            player, allow_redirect, mx, my,
            model.use_v2_norm ? kMaxFleets : 0
        );
        if (enc.P == 0) return {};
        bool any_lt = false;
        for (int i = 0; i < enc.P; ++i) if (enc.legal_targets[i]) { any_lt = true; break; }
        if (!any_lt) return {};

        AugmentedState aug = augment_gen8(enc, model.pair_dim, model.use_v2_norm);
        std::vector<float> h_cls, h_ent;
        model.encode(aug, h_cls, h_ent);

        double match_t = static_cast<double>(tick) * tick_dt;
        int eff_mid_k = (midgame_k_max > 0) ? midgame_k_max : model.midgame_k_max;
        int k_max = (match_t < model.opening_swap_t) ? opening_k_max : eff_mid_k;
        DecodeARResult dec = decode_ar_suborders(model, enc, aug, h_cls, h_ent, k_max);
        if (dec.suborders.empty()) return {};
        return decode_suborders_to_orders(enc, dec.suborders, fleets, n_fleets);
    }
};

} // namespace gen8
