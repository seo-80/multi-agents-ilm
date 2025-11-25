# Symbolic Analysis of Language Evolution Model

このディレクトリには、言語進化モデルの定常状態を代数的に解くコードが含まれています。

## モデル概要

各エージェント間の近交係数（coefficient of inbreeding）Φ_ij の時間発展を追跡します。

### 更新式

```
Φ_{ij, t+1} = Σ_p Σ_q W_{ip} W_{jq} (1-μ_p)(1-μ_q) Φ_{pq, t}
```

### パラメータ

- `N`: データ数
- `α_i`: エージェントiの事前分布パラメータ
- `μ_i = α_i/(N+α_i)`: 突然変異率
- `W_ij`: エージェントiがエージェントjから学習する確率
- `m`: ネットワークパラメータ
- `M`: エージェント数（常に奇数、デフォルト=7）

## モデルの設定

### 1. Prestige（威信）モデル

**prestige=False（対称型）**:
各エージェントは左右の隣接エージェントから学習

```
W_ij = {
    1-m/2,  if i=j and (i=1 or i=M)
    1-m,    if i=j and 1<i<M
    m/2,    if |i-j|=1
    0,      otherwise
}
```

**prestige=True（中心集権型）**:
中心エージェント c=(M+1)/2 に向かって情報が流れる

```
W_ij = {
    1,      if i=j and i=c
    1-m,    if i=j and i≠c
    m,      if j≤c and i=j-1
    m,      if j≥c and i=j+1
    0,      otherwise
}
```

### 2. Neologism Creation（新語創出）

**centralized_neologism_creation=False（分散型）**:
すべてのエージェントで α_i = α

**centralized_neologism_creation=True（中心集権型）**:
中心エージェントのみ α_c = α、それ以外は α_i = 0

## 使用方法

### 実行

```bash
cd symbolic_analysis/src
python solve_stationary.py
```

4つの設定（prestige × centralized_neologism の組み合わせ）について定常状態を計算します。

### 結果の読み込み

```python
import pickle
from pathlib import Path

# pickleファイルから読み込み
results_dir = Path('symbolic_analysis/results')
pickle_file = results_dir / 'stationary_state_prestige_False_centralized_False.pkl'

with open(pickle_file, 'rb') as f:
    result = pickle.load(f)

Phi_solution = result['Phi_solution']  # sympy.Matrix
params = result['params']              # パラメータ辞書
M = result['M']                        # エージェント数

# 特定の要素を表示
print(f"Φ_00 = {Phi_solution[0, 0]}")
print(f"Φ_03 = {Phi_solution[0, 3]}")

# 数値評価（パラメータ値を代入）
import sympy as sp
N_val = 100
alpha_val = 0.1
m_val = 0.5

Phi_numeric = Phi_solution.subs({
    params['N']: N_val,
    params['alpha']: alpha_val,
    params['m']: m_val
})
print(f"Φ_00 (numeric) = {Phi_numeric[0, 0].evalf()}")
```

## 出力ファイル

各設定について以下の3つのファイルが生成されます：

1. **`.txt`**: 人間が読める形式
   - W行列
   - α_i ベクトル
   - μ_i（突然変異率）
   - Φ_ij の記号式（全要素）

2. **`.pkl`**: Pythonで読み込み可能なpickle形式
   - `Phi_solution`: sympy.Matrix
   - `params`: パラメータ辞書
   - 設定情報

3. **`.tex`**: LaTeX形式（論文執筆用）

## ファイル構造

```
symbolic_analysis/
├── README.md
├── src/
│   └── solve_stationary.py  # メインスクリプト
└── results/
    ├── stationary_state_prestige_False_centralized_False.txt
    ├── stationary_state_prestige_False_centralized_False.pkl
    ├── stationary_state_prestige_False_centralized_False.tex
    ├── stationary_state_prestige_False_centralized_True.txt
    ├── ...
    └── (他の設定のファイル)
```

## 注意事項

- M=7（エージェント数）で固定されています
- 記号計算には時間がかかる場合があります（数分〜数十分）
- sympyのバージョンによっては結果の形式が異なる場合があります

## 依存パッケージ

- sympy
- numpy
- pickle（標準ライブラリ）
