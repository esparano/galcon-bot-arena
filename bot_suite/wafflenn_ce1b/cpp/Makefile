CXX ?= g++
CXXFLAGS ?= -O3 -march=native -fno-math-errno -std=c++17 -Wall -Wextra

all: bot libwafflenn.so

bot: bot.cpp ../../shared/wafflenn_cpp/wafflenn_core.hpp
	$(CXX) $(CXXFLAGS) -o bot bot.cpp

libwafflenn.so: ../../shared/wafflenn_cpp/wafflenn_capi.cpp ../../shared/wafflenn_cpp/wafflenn_core.hpp ../../shared/wafflenn_cpp/wafflenn_obs.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared -o libwafflenn.so ../../shared/wafflenn_cpp/wafflenn_capi.cpp

clean:
	rm -f bot libwafflenn.so
