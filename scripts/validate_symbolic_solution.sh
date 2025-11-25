#!/bin/bash

# 記号解を検証するための完全なワークフロー
# 1. シミュレーションを実行
# 2. 結果を比較
# 3. レポートを生成

set -e  # エラーで停止

ALPHA=${1:-0.1}
M=${2:-0.3}
MAX_T=${3:-100000}

echo "=========================================="
echo "Symbolic Solution Validation Workflow"
echo "=========================================="
echo "Parameters:"
echo "  α = $ALPHA"
echo "  m = $M"
echo "  max_t = $MAX_T"
echo ""

# Step 1: シミュレーション実行
echo "Step 1: Running simulation..."
bash scripts/run_3agent_simulation.sh $ALPHA $M $MAX_T

# Step 2: シミュレーション結果のディレクトリを見つける
echo ""
echo "Step 2: Finding simulation results..."
N_I=100
ALPHA_PER_DATA=$(python3 -c "print($ALPHA / $N_I)")

SIM_DIR="./data/raw/outward_flow-nonzero_alpha_center_fr_${M}_agents_3_N_i_${N_I}_alpha_${ALPHA_PER_DATA}"

if [ ! -d "$SIM_DIR" ]; then
    echo "Error: Simulation directory not found: $SIM_DIR"
    exit 1
fi

echo "Found simulation directory: $SIM_DIR"

# Step 3: 比較スクリプトを実行
echo ""
echo "Step 3: Comparing symbolic solution with simulation..."
python src/compare_symbolic_simulation.py "$SIM_DIR" --alpha $ALPHA --m $M

echo ""
echo "=========================================="
echo "Validation completed!"
echo "=========================================="
echo "Check the results in ./data/three_agent_symbolic/"
