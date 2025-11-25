#!/bin/bash
set -euo pipefail

# --- デフォルト設定 ---
PYTHON_SCRIPT="src/naive_simulation.py"

COUPLING_STRENGTHS=(0.01)
ALPHA_PER_DATA_LIST=(0.001)
N_I_LIST=(100)
FLOW_TYPES=("outward" "bidirectional")
NONZERO_ALPHAS=("center" "evenly")

AGENTS_COUNT=7
MAX_T=10000000

usage() {
  cat <<EOF
Usage: $0 [-p param_name] [-m max_t] [-P] [--dry-run] [--resume] [--jobs N]
  -p, --param     変化させるパラメータ (strength | alpha | Ni) — 省略時は Ni, strength, alpha の順で全スイープ
  -m, --max-t     MAX_T の値（デフォルト: $MAX_T）
  -P, --plot      plotnaive_simulation.py を実行（--plot_distance --skip 1000）
  --dry-run       投入コマンドの表示のみ
  --resume        既存CSVの最終t>=MAX_Tはスキップ（未完のみ再実行）
  --jobs N        同時実行スロット数（指定時のみ上書き）
  -h, --help
EOF
  exit 1
}

# --- オプション解析 ---
PLOT_MODE=false
DRY_RUN=false
RESUME=false
PARAM_TO_CHANGE=""
JOBS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--param)  PARAM_TO_CHANGE="$2"; shift 2 ;;
    -m|--max-t)  MAX_T="$2"; shift 2 ;;
    -P|--plot)   PYTHON_SCRIPT="src/plotnaive_simulation.py"; PLOT_MODE=true; shift ;;
    --dry-run)   DRY_RUN=true; shift ;;
    --resume)    RESUME=true; shift ;;
    --jobs)      JOBS="$2"; shift 2 ;;
    -h|--help)   usage ;;
    --) shift; break ;;
    -*) echo "Unknown option: $1" >&2; usage ;;
    *) break ;;
  esac
done

# --- sweep 設定（未指定なら3種類すべて実行） ---
PARAMS_TO_RUN=()
if [[ -n "$PARAM_TO_CHANGE" ]]; then
  PARAMS_TO_RUN=("$PARAM_TO_CHANGE")
else
  echo "パラメータ未指定: Ni, strength, alpha の順で全スイープを実行"
  PARAMS_TO_RUN=("Ni" "strength" "alpha")
fi

echo "===== シミュレーション開始 (Task Spooler) ====="
echo "MAX_T = $MAX_T"
mkdir -p results

# --- extra args (plot mode) ---
EXTRA_ARGS=()
if $PLOT_MODE; then
  # 距離に加えて年齢の可視化も実行
  EXTRA_ARGS+=(--plot_distance --skip 1000)
fi

run_param_grid() {
  # 現在の配列内容を使用してTSVを出力（tsp実行の元データ）
  for strength in "${COUPLING_STRENGTHS[@]}"; do
    for alpha_data in "${ALPHA_PER_DATA_LIST[@]}"; do
      for flow in "${FLOW_TYPES[@]}"; do
        for nz_alpha in "${NONZERO_ALPHAS[@]}"; do
          for ni in "${N_I_LIST[@]}"; do
            printf "%s\t%s\t%s\t%s\t%s\n" \
              "$strength" "$alpha_data" "$flow" "$nz_alpha" "$ni"
          done
        done
      done
    done
  done
}

# tsp スロット数設定（指定があれば上書き）
if [[ -n "${JOBS:-}" && "$JOBS" =~ ^[0-9]+$ ]]; then
  # ユーザの zshrc でデフォルト初期化されているが、指定があればセット
  tsp -S "$JOBS" >/dev/null 2>&1 || true
fi

for TARGET in "${PARAMS_TO_RUN[@]}"; do
  # 既定値へ戻してから対象のみ拡張
  COUPLING_STRENGTHS=(0.01)
  ALPHA_PER_DATA_LIST=(0.001)
  N_I_LIST=(100)

  case "$TARGET" in
    strength) COUPLING_STRENGTHS=(0.001 0.002 0.005 0.01 0.02 0.05 0.1) ;;
    alpha)    ALPHA_PER_DATA_LIST=(0.00025 0.0005 0.001 0.002 0.004) ;;
    Ni)       N_I_LIST=( 25 50 100 200 400 ) ;;
    *) echo "エラー: 無効なパラメータ名。strength | alpha | Ni" >&2; usage ;;
  esac

  echo "--- スイープ開始: ${TARGET} ---"

  # ログ/結果/スクリプトディレクトリ（tsp用に簡易ログ運用）
  RESULT_DIR="results/${TARGET}"
  LOG_DIR="${RESULT_DIR}/logs"
  SCRIPT_DIR="${RESULT_DIR}/scripts"
  mkdir -p "$LOG_DIR" "$SCRIPT_DIR"

  # 送信ジョブ数カウンタ
  ENQUEUED=0

  # TSVを読み取り、1件ずつtspに投入
  while IFS=$'\t' read -r strength alpha_data flow nz_alpha ni; do
    # Python側の保存サブディレクトリ命名に合わせて、完了/再開判定用のパスを構築
    if [[ "$flow" == "bidirectional" ]]; then
      flow_prefix="bidirectional_flow-"
    else
      flow_prefix="outward_flow-"
    fi
    subdir="${flow_prefix}nonzero_alpha_${nz_alpha}_fr_${strength}_agents_${AGENTS_COUNT}_N_i_${ni}_alpha_${alpha_data}"
    RAW_DIR="data/naive_simulation/raw/${subdir}"

    # --resume: 既存CSVの最終tを確認し、MAX_T以上ならスキップ
    if $RESUME; then
      if [[ -f "${RAW_DIR}/save_idx_t_map.csv" ]]; then
        last_t=$(awk -F, 'NR>1{t=$2} END{if (t=="") t=0; print t}' "${RAW_DIR}/save_idx_t_map.csv" 2>/dev/null || echo 0)
        if [[ "$last_t" =~ ^[0-9]+$ && "$last_t" -ge "$MAX_T" ]]; then
          echo "[SKIP] 完了済み: ${subdir} (t=${last_t} >= ${MAX_T})"
          continue
        fi
      fi
    fi

    # ログファイル
    safe_subdir=${subdir//\//_}
    LOG_FILE="$(pwd)/${LOG_DIR}/${safe_subdir}.log"

    # コマンドラインを安全にクォートしてラッパースクリプトを生成
    args=(
      "python" "$PYTHON_SCRIPT"
      "--coupling_strength" "$strength"
      "--alpha_per_data" "$alpha_data"
      "--flow_type" "$flow"
      "--nonzero_alpha" "$nz_alpha"
      "--N_i" "$ni"
      "--max_t" "$MAX_T"
      "--agents_count" "$AGENTS_COUNT"
    )
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
      args+=("${EXTRA_ARGS[@]}")
    fi
    printf -v cmd_quoted '%q ' "${args[@]}"

    SCRIPT_FILE="${SCRIPT_DIR}/${safe_subdir}.sh"
    cat >"$SCRIPT_FILE" <<SCRIPT
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "\$(dirname "\$0")/../../.."
${cmd_quoted}>"$LOG_FILE" 2>&1
SCRIPT
    chmod +x "$SCRIPT_FILE"

    if $DRY_RUN; then
      echo "tsp \"$SCRIPT_FILE\""
    else
      tsp "$SCRIPT_FILE"
    fi
    ENQUEUED=$((ENQUEUED+1))
  done < <(run_param_grid)

  echo "--- スイープ完了: ${TARGET}（投入ジョブ数: ${ENQUEUED}） ---"
done

echo "===== 全てのスイープが完了しました ====="