#!/bin/bash
#
# Plot state convergence for all 4 cases in parallel
#
# Usage:
#   bash scripts/plot_all_cases_convergence.sh
#

set -euo pipefail

PYTHON="${PYTHON:-$HOME/.pyenv/versions/3.11.6/envs/study-env/bin/python}"

# Parameters
M=3
COUPLING_STRENGTH=0.01
ALPHA=0.001
N_I=1
SKIP=1000

# Define case mappings
# case1: bidirectional + evenly
# case2: outward + evenly
# case3: bidirectional + center
# case4: outward + center

declare -A cases
cases[case1]="bidirectional_flow-nonzero_alpha_evenly"
cases[case2]="outward_flow-nonzero_alpha_evenly"
cases[case3]="bidirectional_flow-nonzero_alpha_center"
cases[case4]="outward_flow-nonzero_alpha_center"

echo "======================================================================"
echo "Plotting State Convergence for All Cases"
echo "======================================================================"
echo "Parameters: M=${M}, m=${COUPLING_STRENGTH}, α=${ALPHA}, N_i=${N_I}"
echo "Burn-in (skip): ${SKIP} steps"
echo ""

# Launch all cases in parallel
for case in case1 case2 case3 case4; do
  dir="data/naive_simulation/raw/${cases[$case]}_fr_${COUPLING_STRENGTH}_agents_${M}_N_i_${N_I}_alpha_${ALPHA}"

  if [[ ! -d "$dir" ]]; then
    echo "⚠  Skipping $case: Directory not found: $dir"
    continue
  fi

  echo "Starting $case (${cases[$case]})..."
  "$PYTHON" scripts/plot_state_convergence.py \
    --simulation_dir "$dir" \
    --M "$M" \
    --case "$case" \
    --m "$COUPLING_STRENGTH" \
    --alpha "$ALPHA" \
    --skip "$SKIP" &
done

# Wait for all background jobs to complete
echo ""
echo "Waiting for all cases to complete..."
wait

echo ""
echo "======================================================================"
echo "✓ All cases completed!"
echo "======================================================================"
echo ""
echo "Output locations:"
for case in case1 case2 case3 case4; do
  fig_dir="data/naive_simulation/fig/${cases[$case]}_fr_${COUPLING_STRENGTH}_agents_${M}_N_i_${N_I}_alpha_${ALPHA}"
  if [[ -d "$fig_dir" ]]; then
    echo "  $case: $fig_dir"
  fi
done
