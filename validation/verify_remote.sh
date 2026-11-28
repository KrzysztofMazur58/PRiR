#!/usr/bin/env bash
set -euo pipefail
cd /home/inf1s-22z/mazur.krzysztof/PRIR/D10/completion_20261128
{
  date -u --iso-8601=seconds
  hostname
  uname -a
  lscpu
  uptime
  TERM=dumb about limits
  for tool in sbatch srun qsub; do command -v "$tool" || true; done
  nvidia-smi
  g++ --version
  mpiexec --version
  /usr/local/cuda/bin/nvcc --version
} > validation/environment.txt 2>&1
printf 'id,learning_rate,l2,max_epochs\n0,0.1,0,7\n1,0.03,0.01,3\n' > validation/sanitizer_configs.csv
for tool in memcheck racecheck synccheck; do
  /usr/local/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 99 \
    build/hpo_cuda --mode cuda --threads 4 --samples 200 --features 17 --budget 2 \
    --config validation/sanitizer_configs.csv --out "validation/cuda_${tool}" \
    > "validation/cuda_${tool}.log" 2>&1
  tail -5 "validation/cuda_${tool}.log"
done
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
    tests/test_core.cpp -o build/test_core_sanitized
./build/test_core_sanitized > validation/core_sanitized.log 2>&1
g++ -O1 -g -std=c++17 -fopenmp -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer \
    src/hpo.cpp -o build/hpo_sanitized
python3 tests/test_integration.py --exe build/hpo_sanitized > validation/openmp_sanitized.log 2>&1
python3 tests/test_backends.py --require-all > validation/backends_final.log 2>&1
make test > validation/openmp_final.log 2>&1
ctest --test-dir build-cmake --output-on-failure > validation/cmake_final.log 2>&1
python3 scripts/benchmark.py --report-only results/torus_20261128 > validation/report_recheck.log 2>&1
echo 'PASS: sanitizers and final test suites'
