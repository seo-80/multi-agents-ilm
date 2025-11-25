#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
echo "Current directory after cd: $(pwd)"
ls -la src/
python src/naive_simulation.py --coupling_strength 0.01 --alpha_per_data 0.001 --flow_type bidirectional --nonzero_alpha center --N_i 25 --max_t 100 --agents_count 7