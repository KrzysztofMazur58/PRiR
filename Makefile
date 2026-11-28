CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off
MPICXX ?= mpic++
NVCC ?= /usr/local/cuda/bin/nvcc
PYTHON ?= python3

.PHONY: all mpi cuda available test test-all experiment benchmark
all: build/hpo build/test_core
mpi: build/hpo_mpi
cuda: build/hpo_cuda
available: all
	@if command -v $(MPICXX) >/dev/null; then $(MAKE) mpi; else echo 'MPI unavailable: skipped'; fi
	@if test -x $(NVCC); then $(MAKE) cuda; else echo 'CUDA compiler unavailable: skipped'; fi
build:
	mkdir -p build
build/hpo: src/hpo.cpp src/core.hpp | build
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@
build/hpo_mpi: src/hpo_mpi.cpp src/core.hpp | build
	$(MPICXX) $(CXXFLAGS) $< -o $@
build/hpo_cuda: src/hpo_cuda.cu src/core.hpp | build
	$(NVCC) -O3 -std=c++17 --fmad=false -arch=sm_75 $< -o $@
build/test_core: tests/test_core.cpp src/core.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@
test: all
	./build/test_core
	$(PYTHON) tests/test_integration.py --exe build/hpo
test-all: available test
	$(PYTHON) tests/test_backends.py --bin-dir build
experiment: all
	OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE $(PYTHON) scripts/run_experiment.py
benchmark: available
	OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE $(PYTHON) scripts/benchmark.py --out results/benchmark_$$(date +%Y%m%d_%H%M%S)
