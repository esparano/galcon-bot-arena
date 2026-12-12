CXX ?= g++
CXXFLAGS ?= -O3 -march=native -ffp-contract=off -fno-math-errno -std=c++17 -Wall -Wextra

all: bot libgen8.so

bot: bot.cpp ../../shared/gen8_cpp/gen8_mcts.hpp ../../shared/gen8_cpp/gen8_search.hpp ../../shared/gen8_cpp/gen8_core.hpp ../../shared/gen8_cpp/gen8_sim.hpp
	$(CXX) $(CXXFLAGS) -o bot bot.cpp

libgen8.so: ../../shared/gen8_cpp/gen8_capi.cpp ../../shared/gen8_cpp/gen8_core.hpp ../../shared/gen8_cpp/gen8_search.hpp ../../shared/gen8_cpp/gen8_mcts.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared -o libgen8.so ../../shared/gen8_cpp/gen8_capi.cpp

clean:
	rm -f bot libgen8.so

.PHONY: all clean
