"""
Compare simulation mean distance matrix with symbolic analysis results.
"""

import numpy as np
import pandas as pd
from sympy import symbols, simplify

def evaluate_symbolic_distances(m_val, alpha_val):
    """
    Evaluate symbolic expressions for expected distances.

    Parameters from simulation:
    - m = 0.01 (coupling_strength)
    - alpha = 0.001 (alpha_per_data with N_i=1)
    """
    m, alpha = symbols('m alpha')

    # Symbolic expressions from M3_case4_distances.md
    # E[d_{1,2}]
    d_12_expr = alpha * (alpha + m + 1) / (alpha**2 + alpha*m + alpha + m)

    # E[d_{1,3}]
    d_13_expr = alpha * (alpha**2*m - 2*alpha**2 + alpha*m**2 - 4*alpha + 2*m**2 - 2*m - 2) / \
                (alpha**3*m - 2*alpha**3 + alpha**2*m**2 - 4*alpha**2 + 2*alpha*m**2 - 3*alpha*m - 2*alpha + m**2 - 2*m)

    # E[d_{2,3}]
    d_23_expr = alpha * (alpha + m + 1) / (alpha**2 + alpha*m + alpha + m)

    # Substitute values
    d_12 = float(d_12_expr.subs({m: m_val, alpha: alpha_val}).n())
    d_13 = float(d_13_expr.subs({m: m_val, alpha: alpha_val}).n())
    d_23 = float(d_23_expr.subs({m: m_val, alpha: alpha_val}).n())

    # Build distance matrix (agents are 0-indexed in simulation, 1-indexed in symbolic)
    # Symbolic: agents 1, 2, 3
    # Simulation: agents 0, 1, 2
    distance_matrix = np.array([
        [0.0,  d_12, d_13],
        [d_12, 0.0,  d_23],
        [d_13, d_23, 0.0]
    ])

    return distance_matrix


def main():
    # Parameters
    m_val = 0.01
    alpha_val = 0.001

    print("="*80)
    print("Comparing Simulation and Symbolic Distance Matrices")
    print("="*80)
    print(f"\nParameters:")
    print(f"  m (coupling_strength) = {m_val}")
    print(f"  α (alpha_per_data)    = {alpha_val}")
    print(f"  N_i                   = 1")
    print(f"  M (agents_count)      = 3")
    print(f"  flow_type             = outward")
    print(f"  nonzero_alpha         = center")
    print()

    # Load simulation results
    csv_path = "data/naive_simulation/fig/outward_flow-nonzero_alpha_center_fr_0.01_agents_3_N_i_1_alpha_0.001/mean_distance_matrix.csv"
    df_sim = pd.read_csv(csv_path, index_col=0)
    sim_matrix = df_sim.values

    print("Simulation Mean Distance Matrix:")
    print(sim_matrix)
    print()

    # Compute symbolic results
    symbolic_matrix = evaluate_symbolic_distances(m_val, alpha_val)

    print("Symbolic (Theoretical) Distance Matrix:")
    print(symbolic_matrix)
    print()

    # Compute differences
    diff_matrix = sim_matrix - symbolic_matrix

    print("Difference (Simulation - Symbolic):")
    print(diff_matrix)
    print()

    # Compute relative errors
    # Only for non-diagonal elements (diagonal is always 0)
    non_diag_mask = ~np.eye(3, dtype=bool)
    sim_non_diag = sim_matrix[non_diag_mask]
    sym_non_diag = symbolic_matrix[non_diag_mask]
    rel_errors = np.abs((sim_non_diag - sym_non_diag) / sym_non_diag) * 100

    print("Relative Errors (%):")
    print(f"  d(0,1): {rel_errors[0]:.4f}%")
    print(f"  d(0,2): {rel_errors[1]:.4f}%")
    print(f"  d(1,2): {rel_errors[2]:.4f}%")
    print()

    # Statistical summary
    print("Statistical Summary:")
    print(f"  Mean absolute difference:   {np.mean(np.abs(diff_matrix[non_diag_mask])):.6f}")
    print(f"  Max absolute difference:    {np.max(np.abs(diff_matrix[non_diag_mask])):.6f}")
    print(f"  Mean relative error:        {np.mean(rel_errors):.4f}%")
    print(f"  Max relative error:         {np.max(rel_errors):.4f}%")
    print()

    # Conclusion
    max_rel_error = np.max(rel_errors)
    mean_rel_error = np.mean(rel_errors)

    if max_rel_error < 1.0:
        print("✓ PASSED: Excellent agreement! Simulation and symbolic results match within 1%.")
    elif max_rel_error < 5.0:
        print("✓ PASSED: Good agreement. Simulation and symbolic results match within 5%.")
        print("  (Small discrepancies expected due to finite sampling)")
    elif max_rel_error < 10.0 and mean_rel_error < 5.0:
        print("✓ PASSED: Acceptable agreement. Mean error < 5%, max error < 10%.")
        print("  (Discrepancies likely due to finite sampling or convergence time)")
    else:
        print("✗ FAILED: Large discrepancy. Check implementation or simulation parameters.")
    print()
    print("="*80)


if __name__ == "__main__":
    main()
