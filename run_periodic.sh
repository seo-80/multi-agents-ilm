#!/bin/bash

# 実行したいPythonスクリプトのパス
SCRIPT_TO_RUN="/home/hachimaruseo/projects/multiple_agents_ilm/src/main.py"

# 使用するPythonのパス
PYTHON_EXECUTABLE="/home/hachimaruseo/.pyenv/versions/3.11.6/envs/study-env/bin/python"

# 実行間隔（秒）
INTERVAL=60

# シミュレーション番号の初期値
SIMULATION_NUMBER=0

# シミュレーション番号の最大値
MAX_SIMULATION_NUMBER=10

# alpha, fr, data_sizeの値の組み合わせ（指数数的に設定）
ALPHA_VALUES=(0.001 0.004 0.016 0.064 0.256 1.024 4.096 16.384 65.536 262.144)
FR_VALUES=(1 0.5 0.25 0.125 0.0625 0.03125 0.015625 0.0078125 0.00390625 0.001953125)
DATA_SIZE_VALUES=(1 100)

echo "Using Python: $PYTHON_EXECUTABLE"

# 組み合わせのインデックス
COMBINATION_INDEX=0

while true
do
    # 組み合わせを取得
    ALPHA=${ALPHA_VALUES[$COMBINATION_INDEX]}
    FR=${FR_VALUES[$COMBINATION_INDEX]}
    DATA_SIZE=${DATA_SIZE_VALUES[$COMBINATION_INDEX]}
    
    echo "スクリプトを実行します: $SCRIPT_TO_RUN"
    echo "シミュレーション番号: $SIMULATION_NUMBER"
    echo "alpha: $ALPHA, fr: $FR, data_size: $DATA_SIZE"
    
    $PYTHON_EXECUTABLE "$SCRIPT_TO_RUN" --simulation_number $SIMULATION_NUMBER --alpha $ALPHA --fr $FR --data_size $DATA_SIZE || echo "エラーが発生しました: シミュレーション番号 $SIMULATION_NUMBER, alpha $ALPHA, fr $FR, data_size $DATA_SIZE"
    
    echo "実行完了。${INTERVAL}秒待機します..."
    sleep $INTERVAL
    
    # シミュレーション番号を増やす
    ((SIMULATION_NUMBER++))
    
    # シミュレーション番号が最大値を超えた場合、次のパラメータの組に移行
    if [ $SIMULATION_NUMBER -ge $MAX_SIMULATION_NUMBER ]; then
        SIMULATION_NUMBER=0
        COMBINATION_INDEX=$(( (COMBINATION_INDEX + 1) % 10 ))
    fi
done