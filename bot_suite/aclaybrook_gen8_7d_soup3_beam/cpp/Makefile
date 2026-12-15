CXX ?= g++
CXXFLAGS ?= -O3 -march=native -ffp-contract=off -fno-math-errno -std=c++17 -Wall -Wextra
SIM_CORE := ../../../galcon_bot_arena/sim/sim_core.cpp

all: bot libgen8.so

bot: bot.cpp ../../shared/gen8_cpp/gen8_beam.hpp ../../shared/gen8_cpp/gen8_mcts.hpp ../../shared/gen8_cpp/gen8_search.hpp ../../shared/gen8_cpp/gen8_core.hpp ../../shared/gen8_cpp/gen8_sim.hpp $(SIM_CORE)
	$(CXX) $(CXXFLAGS) -o bot bot.cpp $(SIM_CORE)

libgen8.so: ../../shared/gen8_cpp/gen8_capi.cpp ../../shared/gen8_cpp/gen8_beam.hpp ../../shared/gen8_cpp/gen8_mcts.hpp ../../shared/gen8_cpp/gen8_search.hpp ../../shared/gen8_cpp/gen8_core.hpp ../../shared/gen8_cpp/gen8_sim.hpp $(SIM_CORE)
	$(CXX) $(CXXFLAGS) -fPIC -shared -o libgen8.so ../../shared/gen8_cpp/gen8_capi.cpp $(SIM_CORE)

clean:
	rm -f bot libgen8.so

.PHONY: all clean
