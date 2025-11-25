"""
Debug script to check symbolic analysis parameters and results.
"""
import sys
import os
sys.path.insert(0, 'symbolic_analysis/src')

from m_agent_stationary_symbolic import load_results_by_case
from sympy import symbols
import numpy as np

def debug_symbolic_case4():
    """Debug case4 symbolic results."""
    print("="*80)
    print("Debug Symbolic Analysis Case4 (M=3)")
    print("="*80)

    # Load results
    results = load_results_by_case(3, 'case4')

    print("\n[Loaded Results]")
    print(f"Available keys: {list(results.keys())}")
    M = 3
    print(f"M: {M}")
    print(f"Number of states: {len(results['states'])}")

    # Display network matrix
    print("\n[Network Matrix W]")
    W = results['W']
    print("Symbolic W matrix:")
    for i in range(3):
        row = []
        for j in range(3):
            row.append(str(W[i, j]))
        print(f"  [{', '.join(row)}]")

    # Display alpha and mu vectors
    print("\n[Alpha and Mu vectors]")
    alpha_vec = results['alpha_vec']
    mu_vec = results['mu_vec']
    print("alpha_vec:", alpha_vec)
    print("mu_vec:", mu_vec)

    # Extract the actual symbols used in the results
    print("\n[Extracting symbols from W]")
    all_symbols = W.free_symbols
    print(f"Symbols found in W: {all_symbols}")

    # Get m and alpha from the actual symbolic expressions
    m = None
    alpha = None
    for sym in all_symbols:
        if str(sym) == 'm':
            m = sym
        elif str(sym) == 'alpha':
            alpha = sym

    if m is None or alpha is None:
        # Try to get from mu_vec or alpha_vec
        for expr in alpha_vec + mu_vec:
            if hasattr(expr, 'free_symbols'):
                for sym in expr.free_symbols:
                    if str(sym) == 'm' and m is None:
                        m = sym
                    elif str(sym) == 'alpha' and alpha is None:
                        alpha = sym

    print(f"m symbol: {m}, id: {id(m)}")
    print(f"alpha symbol: {alpha}, id: {id(alpha)}")

    # Evaluate with specific values
    m_val = 0.01
    alpha_val = 0.001

    print(f"\n[Numerical Evaluation with m={m_val}, alpha={alpha_val}]")

    # Evaluate W
    print("W matrix (numerical):")
    W_num = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            elem = W[i, j]
            print(f"  W[{i},{j}] = {elem}, type = {type(elem)}")
            try:
                elem_sub = elem.subs({m: m_val, alpha: alpha_val})
                print(f"    After subs: {elem_sub}, type = {type(elem_sub)}")
                elem_num = elem_sub.n()
                print(f"    After .n(): {elem_num}, type = {type(elem_num)}")
                W_num[i, j] = float(elem_num)
            except Exception as e:
                print(f"    Error: {e}")
                # Try direct conversion for integer 0
                if elem == 0:
                    W_num[i, j] = 0.0
                elif elem == 1:
                    W_num[i, j] = 1.0
    print(W_num)

    # Evaluate mu
    print("\nmu vector (numerical):")
    mu_num = [float(mu_i.subs({m: m_val, alpha: alpha_val}).n()) for mu_i in mu_vec]
    print(mu_num)

    # Evaluate stationary distribution
    print("\n[Stationary Distribution]")
    pi = results['pi']
    states = results['states']

    print("States and probabilities:")
    for idx, state in enumerate(states):
        state_str = str(state)
        prob_expr = pi[idx]
        prob_num = float(prob_expr.subs({m: m_val, alpha: alpha_val}).n())
        print(f"  State {idx}: {state_str}")
        print(f"    π = {prob_num:.6f}")

    # Verify probabilities sum to 1
    total_prob = sum(float(pi[i].subs({m: m_val, alpha: alpha_val}).n()) for i in range(len(states)))
    print(f"\nTotal probability: {total_prob:.10f}")

    return results, W_num, mu_num

if __name__ == "__main__":
    debug_symbolic_case4()
