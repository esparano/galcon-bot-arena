// Standalone C++17 CLI smoke test & benchmark for AClaybrook Gen 8.7d Soup3 Search v3 (Hydra Search)
// (`AClaybrook/galcon@7ceeeb0, b5+b6+b7`, 6L/128d 1.38M params + Search v3 + v2 norm & synthetic round-trip filter).
#include "../../shared/gen8_cpp/gen8_search.hpp"

#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    std::string bin_path = "../../shared/gen8_cpp/gen8_7d_soup3_weights.bin";
    if (argc > 1) bin_path = argv[1];

    gen8::Model model;
    model.load_from_bin(bin_path);
    gen8::SearchAgent agent;
    agent.configure_for_model(model);

    std::vector<gen8::PlanetInput> pl = {
        {1, 1, 90.0, 80.0, 180.0, 100.0, 24.0},
        {2, 2, 90.0, 462.0, 180.0, 100.0, 24.0},
        {3, 0, 15.0, 180.0, 120.0, 80.0, 21.176},
        {4, 0, 20.0, 362.0, 240.0, 80.0, 21.176},
    };
    auto t0 = std::chrono::steady_clock::now();
    std::vector<gen8::OrderOut> orders;
    for (int it = 0; it < 5; ++it) {
        agent.reset();
        orders = agent.act_search(
            model, pl.data(), static_cast<int>(pl.size()), nullptr, 0,
            nullptr, nullptr,
            542.0, 361.0, 40.0, 12, 0.25, 240, 1, true, 1000
        );
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;
    std::cout << "aclaybrook_gen8_7d_soup3_search_v3 C++17 loaded: D=" << model.d_model
              << " H=" << model.n_heads << " L=" << model.n_layers
              << " v2_norm=" << model.use_v2_norm
              << " max_cands=" << agent.max_candidates
              << " orders=" << orders.size() << " avg_ms=" << ms << "\n";
    return 0;
}
