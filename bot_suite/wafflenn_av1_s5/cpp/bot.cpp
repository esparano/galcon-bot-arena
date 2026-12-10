// Standalone C++17 driver for wafflenn_av1_s5 (av1_s5 (mod v0.0.53-126, 5-copy model soup)).
// Loads weights directly from ../vex/nnw.vex via wafflenn_core.hpp.
#include "../../shared/wafflenn_cpp/wafflenn_core.hpp"

#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string nnw_path = (argc > 1) ? argv[1] : "../vex/nnw.vex";
    wafflenn::Model model;
    auto t0 = std::chrono::steady_clock::now();
    model.load_from_vex(nnw_path);
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[wafflenn_av1_s5] loaded " << nnw_path
              << " (D=" << model.d_model << " H=" << model.heads
              << " L=" << model.n_layers << " TF=" << model.tf
              << " GF=" << model.gf << ") in " << load_ms << " ms\n";

    // Smoke-test zero observation forward pass (P=20, F=10)
    int P = 20, F = 10;
    std::vector<float> tok(static_cast<size_t>((P + F) * model.tf), 0.0f);
    std::vector<int32_t> ftgt(static_cast<size_t>(P + F), -1);
    std::vector<uint8_t> selok(static_cast<size_t>(P + F), 1);
    std::vector<float> glob(static_cast<size_t>(model.gf), 0.0f);
    for (int f = 0; f < F; ++f) ftgt[P + f] = f % P;

    auto f0 = std::chrono::steady_clock::now();
    const int iters = 50;
    wafflenn::ForwardResult res;
    for (int i = 0; i < iters; ++i) {
        res = model.forward(P, F, tok.data(), ftgt.data(), selok.data(), glob.data(), true, false);
    }
    auto f1 = std::chrono::steady_clock::now();
    double fwd_ms = std::chrono::duration<double, std::milli>(f1 - f0).count() / iters;
    std::cout << "[wafflenn_av1_s5] smoke forward (P=20, F=10): tgt=" << res.target_slot
              << " pct=" << res.percent << " mean=" << fwd_ms << " ms/call\n";
    return 0;
}
