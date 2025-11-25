#!/bin/bash

# --- デフォルト設定 ---
PYTHON_SCRIPT="src/naive_simulation.py"

# デフォルトのパラメータ範囲
COUPLING_STRENGTHS=(0.01)
ALPHA_PER_DATA_LIST=(0.001)
N_I_LIST=(100)
FLOW_TYPES=("outward" "bidirectional")  # 常に変化させる
NONZERO_ALPHAS=("center" "evenly")  # 常に変化させる

# 固定パラメータ
AGENTS_COUNT=15
AGENTS_COUNT=7
MAX_T=1000000

# --- ヘルプ ---
usage() {
    echo "Usage: $0 [-p param_name] [-m max_t] [-P]"
    echo "  -p param_name   変化させるパラメータ (strength, alpha, Ni) - 省略時は Ni, strength, alpha を順番に全スイープ"
    echo "  -m max_t        MAX_T の値を指定 (デフォルト: ${MAX_T})"
    echo "  -P              plotnaive_simulation.py を実行 (デフォルト: naive_simulation.py)"
    exit 1
}

# --- オプション解析 ---
PLOT_MODE=false
while getopts "p:m:P" opt; do
    case "$opt" in
        p) PARAM_TO_CHANGE="$OPTARG" ;;
        m) MAX_T="$OPTARG" ;;
        P) PYTHON_SCRIPT="src/plotnaive_simulation.py"; PLOT_MODE=true ;;
        *) usage ;;
    esac
done

## --- スイープ対象の決定（未指定なら3種類すべて実行） ---
PARAMS_TO_RUN=()
if [ -n "$PARAM_TO_CHANGE" ]; then
    PARAMS_TO_RUN=("$PARAM_TO_CHANGE")
else
    echo "パラメータ未指定: Ni, strength, alpha の順に全スイープを実行します。"
    PARAMS_TO_RUN=("Ni" "strength" "alpha")
fi

echo "===== シミュレーションを開始します ====="
echo "MAX_T = $MAX_T"

for TARGET in "${PARAMS_TO_RUN[@]}"; do
  # 各スイープ開始前に既定値へ戻す
  COUPLING_STRENGTHS=(0.01)
  ALPHA_PER_DATA_LIST=(0.001)
  N_I_LIST=(100)

  case "$TARGET" in
    strength) COUPLING_STRENGTHS=(0.0025 0.005 0.01 0.02 0.04) ;;
    alpha)    ALPHA_PER_DATA_LIST=(0.00025 0.0005 0.001 0.002 0.004) ;;
    Ni)       N_I_LIST=(10 20 50 100 200 500 1000) ;;
    *) echo "エラー: 無効なパラメータ名です。選択肢: strength, alpha, Ni" ; usage ;;
  esac

  echo "--- スイープ開始: ${TARGET} ---"

  for strength in "${COUPLING_STRENGTHS[@]}"; do
    for alpha_data in "${ALPHA_PER_DATA_LIST[@]}"; do
      for flow in "${FLOW_TYPES[@]}"; do
        for nz_alpha in "${NONZERO_ALPHAS[@]}"; do
          for ni in "${N_I_LIST[@]}"; do
          
          echo "------------------------------------------------------"
          echo "実行中: strength=${strength}, alpha=${alpha_data}, flow=${flow}, nz_alpha=${nz_alpha}, N_i=${ni}, max_t=${MAX_T}"
          echo "------------------------------------------------------"
          
          if [ "$PLOT_MODE" = true ]; then
            python3 "${PYTHON_SCRIPT}" \
              --coupling_strength "${strength}" \
              --alpha_per_data "${alpha_data}" \
              --flow_type "${flow}" \
              --nonzero_alpha "${nz_alpha}" \
              --N_i "${ni}" \
              --max_t "${MAX_T}" \
              --plot_distance \
              --skip 1000 \
              --agents_count "${AGENTS_COUNT}"
              # --plot_similarity \
              
          else
            python3 "${PYTHON_SCRIPT}" \
              --coupling_strength "${strength}" \
              --alpha_per_data "${alpha_data}" \
              --flow_type "${flow}" \
              --nonzero_alpha "${nz_alpha}" \
              --N_i "${ni}" \
              --max_t "${MAX_T}"
          fi
          
          if [ $? -ne 0 ]; then
            echo "エラーが発生したため、スクリプトを停止します。"
            exit 1
          fi

          done
        done
      done
    done
  done

  echo "--- スイープ完了: ${TARGET} ---"
done

echo "===== 全てのスイープが完了しました ====="
