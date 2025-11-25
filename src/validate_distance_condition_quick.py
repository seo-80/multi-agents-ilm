"""
E[d_12] > E[d_13] の条件を数値的に検証（簡潔版）

条件: m/(1-m) < 2α(1-α)
"""

import numpy as np
import sys
from pathlib import Path

# 詳細出力を抑制
import warnings
warnings.filterwarnings('ignore')

# Import後にstdout を一時的にリダイレクトしてsymbolic読み込みを抑制
from io import StringIO

# Temporarily redirect stdout
old_stdout = sys.stdout
sys.stdout = StringIO()

try:
    from three_agent_symbolic import (
        compute_stationary_symbolic,
        compute_expected_distance_matrix
    )
    from three_agent_stationary import compute_stationary_state

    # Load symbolic states once
    states, _, _, _, _, _ = compute_stationary_symbolic(n=3, c_val=2, use_cache=True)
finally:
    sys.stdout = old_stdout


def test_condition(alpha_val, m_val):
    """αとmで条件をテスト（詳細出力なし）"""
    # 定常分布を計算（出力抑制）
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        _, pi, _, _ = compute_stationary_state(n=3, c=2, m=m_val, alpha=alpha_val, N_i=1)
    finally:
        sys.stdout = old_stdout

    # 期待距離を計算
    E_D = compute_expected_distance_matrix(states, pi, n=3)
    E_d12 = E_D[0, 1]
    E_d13 = E_D[0, 2]

    # 条件
    lhs = m_val / (1 - m_val)
    rhs = 2 * alpha_val * (1 - alpha_val)
    condition_satisfied = lhs < rhs
    actual = E_d12 > E_d13

    return {
        'alpha': alpha_val,
        'm': m_val,
        'lhs': lhs,
        'rhs': rhs,
        'cond': condition_satisfied,
        'E_d12': E_d12,
        'E_d13': E_d13,
        'actual': actual,
        'match': condition_satisfied == actual
    }


def main():
    print("Numerical Validation: E[d_12] > E[d_13]  ⟺  m/(1-m) < 2α(1-α)")
    print("="*85)
    print(f"{'α':>6} {'m':>6} {'m/(1-m)':>10} {'2α(1-α)':>10} {'Cond?':>7} "
          f"{'E[d12]':>10} {'E[d13]':>10} {'d12>d13?':>9} {'Match':>6}")
    print("-"*85)

    # テストパラメータ
    alpha_vals = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    m_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    results = []
    for alpha in alpha_vals:
        for m in m_vals:
            r = test_condition(alpha, m)
            results.append(r)

            cond_str = "TRUE " if r['cond'] else "FALSE"
            actual_str = "TRUE " if r['actual'] else "FALSE"
            match_str = "✓" if r['match'] else "✗"

            print(f"{r['alpha']:6.2f} {r['m']:6.2f} "
                  f"{r['lhs']:10.4f} {r['rhs']:10.4f} {cond_str:>7} "
                  f"{r['E_d12']:10.6f} {r['E_d13']:10.6f} {actual_str:>9} {match_str:>6}")

    print("="*85)
    total = len(results)
    matches = sum(1 for r in results if r['match'])
    print(f"\nTotal tests: {total}")
    print(f"Matches: {matches}/{total} ({100*matches/total:.1f}%)")

    if matches == total:
        print("\n✓ ALL TESTS PASSED!")
        print("The condition m/(1-m) < 2α(1-α) PERFECTLY predicts E[d_12] > E[d_13]")
    else:
        print("\n✗ Some tests failed:")
        for r in results:
            if not r['match']:
                print(f"  α={r['alpha']:.2f}, m={r['m']:.2f}: Cond={r['cond']}, Actual={r['actual']}")

    # 境界付近のケースをハイライト
    print("\n" + "="*85)
    print("Cases where E[d_12] > E[d_13] (condition satisfied):")
    print("-"*85)
    positive_cases = [r for r in results if r['actual']]
    if positive_cases:
        for r in sorted(positive_cases, key=lambda x: (x['alpha'], x['m'])):
            print(f"  α={r['alpha']:.2f}, m={r['m']:.2f}: "
                  f"m/(1-m)={r['lhs']:.4f} < 2α(1-α)={r['rhs']:.4f}")
    else:
        print("  None found in this parameter range")

    print("\n" + "="*85)
    print("Physical interpretation:")
    print("-"*85)
    print("E[d_12] > E[d_13] occurs when:")
    print("  - α is moderate to large (higher innovation rate)")
    print("  - m is small (lower flow rate)")
    print("")
    print("The boundary curve m = 2α(1-α)(1-m) separates the two regions.")
    print("Maximum of 2α(1-α) occurs at α=0.5, giving max value 0.5")


if __name__ == "__main__":
    main()
