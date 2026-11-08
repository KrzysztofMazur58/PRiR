CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -fopenmp
PYTHON ?= python3

.PHONY: all test experiment

all: build/hpo

build/hpo: src/hpo.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

test: build/hpo
	$(PYTHON) tests/test_integration.py --exe build/hpo

experiment: build/hpo
	OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE $(PYTHON) scripts/run_experiment.py
