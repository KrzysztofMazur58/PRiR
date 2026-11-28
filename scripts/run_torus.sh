#!/usr/bin/env bash
# Run in an allocated compute environment, or on Torus after checking the shared host.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-results/torus_$(date +%Y%m%d_%H%M%S)_$$}"
test ! -e "$out" || { echo "Use a new output directory: $out" >&2; exit 1; }
echo "Host and load before starting:"
hostname
uptime
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
make available
make test-all
OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
python3 scripts/benchmark.py --out "$out" --repeats 5 \
  --cpu-workers 1 2 4 8 --mpi-processes 1 2 4 5 8 --cuda-streams 1 2 4 8 \
  --mpi-extra="--bind-to core --map-by core"
echo "Reports: $out/report.html and $out/report.md"
