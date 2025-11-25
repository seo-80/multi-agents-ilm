#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
python src/naive_simulation.py --coupling_strength 0.01 --alpha_per_data 0.001 --flow_type bidirectional --nonzero_alpha center --N_i 25 --max_t 500 --agents_count 7 >test_output.log 2>&1