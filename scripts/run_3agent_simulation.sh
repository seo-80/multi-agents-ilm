#!/bin/bash

# 3エージェントシミュレーションを実行するスクリプト
# Usage: ./scripts/run_3agent_simulation.sh [alpha] [m] [max_t]

ALPHA=${1:-0.1}
M=${2:-0.3}
MAX_T=${3:-100000}

# N_i = 100として、alpha_per_data = ALPHA / 100を計算
N_I=100
ALPHA_PER_DATA=$(python3 -c "print($ALPHA / $N_I)")

echo "Running 3-agent simulation with parameters:"
echo "  agents_count = 3"
echo "  N_i = $N_I"
echo "  alpha (total) = $ALPHA"
echo "  alpha_per_data = $ALPHA_PER_DATA"
echo "  coupling_strength (m) = $M"
echo "  max_t = $MAX_T"
echo ""

python src/naive_simulation.py \
    --agents_count 3 \
    --N_i $N_I \
    --alpha_per_data $ALPHA_PER_DATA \
    --nonzero_alpha center \
    --flow_type outward \
    --coupling_strength $M \
    --save_interval_min 1000 \
    --save_interval_max 2000 \
    --max_t $MAX_T \
    --seed 42

echo ""
echo "Simulation completed!"
echo "Results saved in ./data/raw/"
