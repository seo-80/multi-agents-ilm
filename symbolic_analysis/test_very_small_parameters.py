#!/usr/bin/env python3
"""
Test very small parameter regions to find if reversal occurs.

Focus on the parameter regime observed in M=7 simulation:
m ~ 0.01, alpha ~ 0.001
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from m_agent_stationary_symbolic import load_results_by_case
from analyze_distances import compute_distance_expectations
from sympy import symbols
import numpy as np

def test_parameter_point(case_name, m_val, alpha_val):
    """Test a specific parameter point."""
    # Load results
    results = load_results_by_case(3, case_name)
    states = results['states']
    pi = results['pi']

    # Compute expected distances
    expected_distances = compute_distance_expectations(states, pi, 3)

    expr_d12 = expected_distances[(1, 2)]
    expr_d13 = expected_distances[(1, 3)]

    # Extract actual symbols from expressions
    free_syms = expr_d12.free_symbols
    m_sym = None
    alpha_sym = None
    for sym in free_syms:
        if str(sym) == 'm':
            m_sym = sym
        elif str(sym) == 'alpha':
            alpha_sym = sym

    # Evaluate at parameter point
    d12 = float(expr_d12.subs({m_sym: m_val, alpha_sym: alpha_val}))
    d13 = float(expr_d13.subs({m_sym: m_val, alpha_sym: alpha_val}))

    return d12, d13

def main():
    print("="*80)
    print("Testing M=3 symbolic expressions at M=7 simulation parameters")
    print("="*80)
    print()

    # Test case4 (outward flow + centralized innovation)
    case_name = 'case4'

    # Parameters from M=7 simulation
    m_sim = 0.01
    alpha_sim = 0.001

    print(f"Case: {case_name}")
    print(f"Parameters matching M=7 simulation: m={m_sim}, α={alpha_sim}")
    print()

    d12, d13 = test_parameter_point(case_name, m_sim, alpha_sim)

    print(f"Results:")
    print(f"  E[d_12] = {d12:.10f}  (endpoint to center)")
    print(f"  E[d_13] = {d13:.10f}  (endpoint to endpoint)")
    print(f"  Difference: E[d_12] - E[d_13] = {d12 - d13:.10e}")
    print(f"  → d_12 < d_13: {d12 < d13}")
    print()

    if d12 < d13:
        print("✓ M=3 symbolic shows d_12 < d_13 (endpoint-center < endpoint-endpoint)")
        print("✓ This MATCHES the M=3 simulation result")
        print()
        print("BUT M=7 simulation showed:")
        print("  d_04 > d_06 (endpoint-center > endpoint-endpoint)")
        print()
        print("CONCLUSION: The reversal is M-dependent!")
        print("  - M=3: Always d_12 < d_13")
        print("  - M=7: d_04 > d_06 for small m")

    # Test a grid of very small parameters
    print("\n" + "="*80)
    print("Parameter sweep in very small m and α region")
    print("="*80)
    print()

    m_vals = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    alpha_vals = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]

    print("Testing case4 (outward flow + centralized innovation):")
    print(f"  m values: {m_vals}")
    print(f"  α values: {alpha_vals}")
    print()

    reversal_found = False
    reversal_points = []

    for m_val in m_vals:
        for alpha_val in alpha_vals:
            d12, d13 = test_parameter_point(case_name, m_val, alpha_val)
            if d12 > d13:
                reversal_found = True
                reversal_points.append((m_val, alpha_val, d12, d13))

    if reversal_found:
        print(f"FOUND {len(reversal_points)} REVERSAL POINT(S) where E[d_12] > E[d_13]:")
        print()
        for m_val, alpha_val, d12, d13 in reversal_points:
            print(f"  m={m_val:.4f}, α={alpha_val:.4f}:")
            print(f"    E[d_12] = {d12:.6f}, E[d_13] = {d13:.6f}")
            print(f"    Difference: {d12 - d13:.6e}")
    else:
        print("NO REVERSAL FOUND in tested parameter region")
        print("E[d_12] < E[d_13] for all tested points")
        print()
        print("Sample values:")
        for m_val in [0.001, 0.01, 0.1]:
            for alpha_val in [0.001, 0.01, 0.1]:
                d12, d13 = test_parameter_point(case_name, m_val, alpha_val)
                print(f"  m={m_val:.3f}, α={alpha_val:.3f}: "
                      f"d_12={d12:.6f}, d_13={d13:.6f}, "
                      f"diff={d12-d13:.2e}")

if __name__ == "__main__":
    main()
