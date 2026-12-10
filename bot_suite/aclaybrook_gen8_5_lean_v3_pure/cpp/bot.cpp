// Standalone C++17 CLI smoke test & benchmark for AClaybrook Gen 8.5 Lean v3 Pure
// (`AClaybrook/galcon@099e192`, 408,924 params, 2L x 96d SwiGLU relational transformer).
#include "../../shared/gen8_cpp/gen8_core.hpp"

#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    std::string bin_path = "../../shared/gen8_cpp/gen8_weights.bin";
    if (argc > 1) bin_path = argv[1];

    gen8::Model model;
    model.load_from_bin(bin_path);
    gen8::PureAgent agent;

    // Minimal 4-planet sanity check
    std::vector<gen8::PlanetInput> pl = {
        {1, 1, 100.0, 80.0, 180.0, 100.0, 24.0},
        {2, 2, 100.0, 462.0, 180.0, 100.0, 24.0},
        {3, 0, 15.0, 180.0, 120.0, 80.0, 21.176},
        {4, 0, 20.0, 362.0, 240.0, 80.0, 21.176},
    };
    auto t0 = std::chrono::steady_clock::now();
    std::vector<gen8::OrderOut> orders;
    for (int it = 0; it < 20; ++it) {
        agent.reset();
        orders = agent.act(model, pl.data(), static_cast<int>(pl.size()), nullptr, 0,
                           542.0, 361.0, 40.0, 0, 0.25, 240, 1, true);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    std::cout << "aclaybrook_gen8_5_lean_v3_pure C++17 loaded: D=" << model.d_model
              << " H=" << model.n_heads << " L=" << model.n_layers
              << " orders=" << orders.size() << " avg_ms=" << ms << "\n";
    for (const auto& o : orders) {
        std::cout << "  order kind=" << o.kind << " src=" << o.src_id
                  << " dst=" << o.dst_id << " pct=" << o.percent << "\n";
    }
    return 0;
}
