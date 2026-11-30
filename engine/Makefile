CXX ?= c++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -fPIC

libpacking.so: geometry.cpp heuristics.cpp bridge.cpp packing.h settings.h features.h
	$(CXX) $(CXXFLAGS) -shared geometry.cpp heuristics.cpp bridge.cpp -o $@.$$$$.tmp && mv $@.$$$$.tmp $@
