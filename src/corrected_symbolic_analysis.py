"""
記号計算：μ = α/(N_i + α) を使用

N_i = 1の場合、μ = α/(1 + α)
境界条件をα,mで表現
"""

import numpy as np
import sympy as sp
from sympy import symbols, simplify, factor, latex
from three_agent_symbolic import (
    compute_stationary_symbolic,
    compute_expected_distance_matrix_symbolic,
    partition_to_string
)
import matplotlib.pyplot as plt
from pathlib import Path

# 出力ディレクトリ
output_dir = Path("./data/three_agent_symbolic")
output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("CORRECTED SYMBOLIC ANALYSIS")
print("Using μ = α/(N_i + α) instead of α directly")
print("=" * 70)

# N_i = 1で記号計算を実行（μ = α/(1 + α)）
N_i_val = 1
print(f"\nUsing N_i = {N_i_val}, so μ = α/(1 + α)")

states, solution, P, W, alpha, m = compute_stationary_symbolic(
    M=3, c=2, use_cache=False, N_i=N_i_val
)

if not solution:
    print("ERROR: Could not solve for stationary distribution!")
    exit(1)

# 期待距離行列を計算
print("\n" + "=" * 70)
print("Computing expected distance matrix (symbolic)...")
print("=" * 70)
E_D = compute_expected_distance_matrix_symbolic(states, solution, M=3)

print("\nE[D] (symbolic) =")
sp.pprint(E_D)

# E[d_12] - E[d_13] を計算
print("\n" + "=" * 70)
print("Analyzing E[d_12] > E[d_13]")
print("=" * 70)

E_d12 = E_D[0, 1]
E_d13 = E_D[0, 2]

print("\nE[d_12] =")
sp.pprint(simplify(E_d12))

print("\nE[d_13] =")
sp.pprint(simplify(E_d13))

# 差を計算
diff = E_d12 - E_d13
diff_simplified = simplify(diff)

print("\n" + "=" * 70)
print("E[d_12] - E[d_13] =")
print("=" * 70)
sp.pprint(diff_simplified)
print(f"\nLaTeX: {latex(diff_simplified)}")

# 分子と分母に分解
numer, denom = sp.fraction(diff_simplified)

print("\n" + "=" * 70)
print("Numerator:")
print("=" * 70)
numer_factored = factor(numer)
sp.pprint(numer_factored)
print(f"\nLaTeX: {latex(numer_factored)}")

print("\n" + "=" * 70)
print("Denominator:")
print("=" * 70)
denom_factored = factor(denom)
sp.pprint(denom_factored)
print(f"\nLaTeX: {latex(denom_factored)}")

# 数値検証
print("\n" + "=" * 70)
print("NUMERICAL VERIFICATION")
print("=" * 70)

test_cases = [
    (0.5, 0.5, "Low alpha, medium m"),
    (2.0, 0.5, "Critical alpha=2"),
    (2.5, 0.3, "Above critical, low m (expect d12 > d13?)"),
    (2.5, 0.7, "Above critical, high m (expect d12 < d13?)"),
    (3.0, 0.5, "High alpha, medium m"),
    (5.0, 0.5, "Very high alpha, medium m"),
]

for alpha_val, m_val, description in test_cases:
    # 記号式を数値化
    E_d12_val = float(E_d12.subs({alpha: alpha_val, m: m_val}))
    E_d13_val = float(E_d13.subs({alpha: alpha_val, m: m_val}))
    diff_val = E_d12_val - E_d13_val

    numer_val = float(numer.subs({alpha: alpha_val, m: m_val}))
    denom_val = float(denom.subs({alpha: alpha_val, m: m_val}))

    print(f"\n{description}")
    print(f"  α = {alpha_val}, m = {m_val}")
    print(f"  μ = α/(1+α) = {alpha_val/(1+alpha_val):.4f}")
    print(f"  E[d_12] = {E_d12_val:.6f}")
    print(f"  E[d_13] = {E_d13_val:.6f}")
    print(f"  Difference = {diff_val:+.6f}")
    print(f"  Numerator = {numer_val:+.6e}")
    print(f"  Denominator = {denom_val:+.6e}")
    print(f"  → E[d_12] {'>' if diff_val > 0 else '<'} E[d_13]")

# 境界条件の導出
print("\n" + "=" * 70)
print("BOUNDARY CONDITION DERIVATION")
print("=" * 70)

# 分母の各因子を分析
print("\nDenominator factorization analysis:")
print("Let's check if the denominator has the same form as before...")

# 分母の因子を取り出す（sympyのfactor結果から）
print("\nFactored denominator:")
sp.pprint(denom_factored)

# 境界条件を求める（分母=0の条件）
print("\n" + "=" * 70)
print("Finding boundary conditions (where denominator = 0)")
print("=" * 70)

# 分母=0をmについて解く
print("\nSolving denominator = 0 for m:")
m_boundary_solutions = sp.solve(denom, m)

if m_boundary_solutions:
    print(f"\nFound {len(m_boundary_solutions)} solution(s):")
    for i, sol in enumerate(m_boundary_solutions):
        print(f"\nSolution {i+1}:")
        sol_simplified = simplify(sol)
        sp.pprint(sol_simplified)
        print(f"LaTeX: {latex(sol_simplified)}")

        # 数値チェック：αに応じてmの値を計算
        print("\nNumerical values for different α:")
        for alpha_val in [2.0, 2.5, 3.0, 4.0, 5.0, 10.0]:
            try:
                m_val = float(sol_simplified.subs({alpha: alpha_val}))
                if 0 <= m_val <= 1:  # 有効範囲内かチェック
                    print(f"  α = {alpha_val:5.1f} → m = {m_val:.6f}")
            except:
                pass

# 結果を保存
output_file = output_dir / "corrected_symbolic_expressions.txt"
print(f"\n\nSaving symbolic expressions to {output_file}")

with open(output_file, 'w', encoding='utf-8') as f:
    f.write("# Corrected Symbolic Analysis (μ = α/(N_i + α))\n\n")
    f.write(f"N_i = {N_i_val}, so μ = α/(1 + α)\n\n")

    f.write("## E[d_12]\n")
    f.write(f"{sp.pretty(E_d12)}\n\n")
    f.write(f"LaTeX: {latex(E_d12)}\n\n")

    f.write("## E[d_13]\n")
    f.write(f"{sp.pretty(E_d13)}\n\n")
    f.write(f"LaTeX: {latex(E_d13)}\n\n")

    f.write("## E[d_12] - E[d_13]\n")
    f.write(f"{sp.pretty(diff_simplified)}\n\n")
    f.write(f"LaTeX: {latex(diff_simplified)}\n\n")

    f.write("## Numerator (factored)\n")
    f.write(f"{sp.pretty(numer_factored)}\n\n")
    f.write(f"LaTeX: {latex(numer_factored)}\n\n")

    f.write("## Denominator (factored)\n")
    f.write(f"{sp.pretty(denom_factored)}\n\n")
    f.write(f"LaTeX: {latex(denom_factored)}\n\n")

    if m_boundary_solutions:
        f.write("## Boundary conditions (m as function of α)\n")
        for i, sol in enumerate(m_boundary_solutions):
            f.write(f"\nSolution {i+1}:\n")
            f.write(f"{sp.pretty(simplify(sol))}\n\n")
            f.write(f"LaTeX: {latex(simplify(sol))}\n\n")

print(f"Saved to {output_file}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
