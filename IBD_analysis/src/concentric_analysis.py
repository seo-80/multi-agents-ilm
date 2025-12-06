"""
Concentric distribution analysis for IBD F-matrix.

Analyzes whether parameter combinations lead to concentric distributions
using symbolic F-matrix solutions.
"""

import numpy as np
import sys
import os

# Add paths
parent_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, parent_dir)
sys.path.insert(0, os.path.join(parent_dir, 'src'))

from sympy import symbols, lambdify
from IBD_analysis.src.f_matrix_symbolic import load_results_by_case, get_case_name
from IBD_analysis.src.distance_metrics import compute_f_distance
from ilm import networks


# Global cache for lambdified functions to improve performance in parallel processing
_LAMBDIFY_CACHE = {}


def is_concentric_distribution(distance_matrix):
    """
    Check if the distance matrix shows a concentric distribution.

    A distribution is concentric if there exists a base agent (not center)
    that is closer to an agent on the opposite side than to the center.

    Args:
        distance_matrix: (M, M) distance matrix

    Returns:
        bool: True if concentric distribution detected
    """
    center = len(distance_matrix) // 2

    for base in range(len(distance_matrix)):
        if base == center:
            continue

        for reference in range(len(distance_matrix)):
            # Check if reference is on opposite side from base
            is_opposite_side = (base - center) * (reference - center) < 0

            # If base is closer to opposite-side reference than to center
            if is_opposite_side and distance_matrix[base][reference] < distance_matrix[base][center]:
                return True

    return False


def evaluate_f_matrix_symbolic(M, case_name, N_val, m_val, alpha_val):
    """
    Evaluate symbolic F-matrix at specific parameter values.

    This function uses a cache for lambdified functions to speed up repeated
    evaluations in parallel environments.

    Args:
        M: Number of agents
        case_name: "case1", "case2", "case3", or "case4"
        N_val, m_val, alpha_val: Parameter values

    Returns:
        F_matrix: (M, M) numpy array with evaluated F values

    Raises:
        FileNotFoundError: If symbolic results for M and case_name not found
    """
    cache_key = (M, case_name)

    # Check for cached lambdified functions
    if cache_key in _LAMBDIFY_CACHE:
        f_lambda_matrix = _LAMBDIFY_CACHE[cache_key]
    else:
        # Load symbolic results from file
        results = load_results_by_case(M, case_name)
        F_symbolic = results['F_matrix']

        # Define symbolic variables
        N_sym, m_sym, alpha_sym = symbols('N m alpha')

        # Create and cache lambdified functions for the entire matrix
        f_lambda_matrix = np.empty((M, M), dtype=object)
        for i in range(M):
            for j in range(M):
                expr = F_symbolic[i, j]
                f_lambda_matrix[i, j] = lambdify((N_sym, m_sym, alpha_sym), expr, 'numpy')

        _LAMBDIFY_CACHE[cache_key] = f_lambda_matrix

    # Evaluate each element using the lambdified functions
    F_evaluated = np.zeros((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            f_lambda = f_lambda_matrix[i, j]
            F_evaluated[i, j] = float(f_lambda(N_val, m_val, alpha_val))

    return F_evaluated


def evaluate_f_matrix_symbolic_mu(M, case_name, N_val, m_val, mu_val):
    """
    Evaluate symbolic F-matrix (μ-based version) at specific parameter values.

    This function uses μ-based symbolic solutions where μ is the base symbolic
    variable. It maintains a separate cache from the α-based version.

    Args:
        M: Number of agents
        case_name: "case1", "case2", "case3", or "case4"
        N_val, m_val, mu_val: Parameter values (mutation rate μ, not α)

    Returns:
        F_matrix: (M, M) numpy array with evaluated F values

    Raises:
        FileNotFoundError: If μ-based symbolic results for M and case_name not found
    """
    from IBD_analysis.src.f_matrix_symbolic import load_results_by_case_mu

    cache_key = (M, case_name, 'mu')  # Separate cache key for μ-based

    # Check for cached lambdified functions
    if cache_key in _LAMBDIFY_CACHE:
        f_lambda_matrix = _LAMBDIFY_CACHE[cache_key]
    else:
        # Load μ-based symbolic results from file
        results = load_results_by_case_mu(M, case_name)
        F_symbolic = results['F_matrix']

        # Define symbolic variables (μ instead of α)
        N_sym, m_sym, mu_sym = symbols('N m mu')

        # Create and cache lambdified functions for the entire matrix
        f_lambda_matrix = np.empty((M, M), dtype=object)
        for i in range(M):
            for j in range(M):
                expr = F_symbolic[i, j]
                f_lambda_matrix[i, j] = lambdify((N_sym, m_sym, mu_sym), expr, 'numpy')

        _LAMBDIFY_CACHE[cache_key] = f_lambda_matrix

    # Evaluate each element using the lambdified functions
    F_evaluated = np.zeros((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            f_lambda = f_lambda_matrix[i, j]
            F_evaluated[i, j] = float(f_lambda(N_val, m_val, mu_val))

    return F_evaluated


def evaluate_f_matrix_numerical(M, case_name, N_val, m_val, alpha_val,
                                max_iter=10000, tol=1e-10):
    """
    Compute F-matrix numerically for cases where symbolic solution unavailable.

    Args:
        M: Number of agents
        case_name: "case1", "case2", "case3", or "case4"
        N_val, m_val, alpha_val: Parameter values
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        F_matrix: (M, M) numpy array
    """
    # Parse case_name to get boolean flags
    case_configs = {
        'case1': (False, False),
        'case2': (True, False),
        'case3': (False, True),
        'case4': (True, True),
    }
    center_prestige, centralized_neologism_creation = case_configs[case_name]

    # Build W matrix
    if not center_prestige:
        network_args = {"bidirectional_flow_rate": m_val}
    else:
        network_args = {"outward_flow_rate": m_val}

    W = networks.network(M, args=network_args)

    # Build alpha vector
    if not centralized_neologism_creation:
        alphas = np.ones(M) * alpha_val
    else:
        alphas = np.zeros(M)
        alphas[M // 2] = alpha_val

    # Compute mutation rates
    mu = alphas / (N_val + alphas)

    # Update function
    def update_f(f, W, mu, N):
        """F-matrix update (simplified form without drift)."""
        D = np.diag(1 - mu)
        G = W @ D @ f @ D @ W.T

        # Off-diagonal: F_ij = G_ij
        # Diagonal: F_ii = 1/N + (1-1/N)*G_ii
        f_new = G.copy()
        np.fill_diagonal(f_new, 1/N + (1 - 1/N) * np.diag(G))

        return f_new

    # Run until convergence
    f = np.eye(M)
    for _ in range(max_iter):
        f_new = update_f(f, W, mu, N_val)
        diff = np.max(np.abs(f_new - f))
        if diff < tol:
            return f_new
        f = f_new

    print(f"Warning: Did not converge within {max_iter} iterations (diff={diff:.2e})")
    return f


def analyze_concentric_for_parameters(N, m, alpha, M=3,
                                     center_prestige=False,
                                     centralized_neologism_creation=False,
                                     distance_method='nei',
                                     use_symbolic=True,
                                     use_mu_symbolic=False,
                                     verbose=False):
    """
    Analyze if parameters lead to concentric distribution.

    Args:
        N, m, alpha: Parameter values
        M: Number of agents (must be odd)
        center_prestige: Center-outward asymmetric model
        centralized_neologism_creation: Only center creates innovations
        distance_method: '1-F', 'nei', 'sqrt', '-log'
        use_symbolic: If True, use symbolic solution (requires pre-computed results).
                     If False, use numerical computation.
        use_mu_symbolic: If True, use μ-based symbolic solution (faster evaluation).
                        Takes precedence over use_symbolic if both are True.
        verbose: Print debug information

    Returns:
        dict with:
            - 'is_concentric': bool
            - 'F_matrix': (M, M) array
            - 'distance_matrix': (M, M) array
            - 'parameters': dict
            - 'method_used': 'symbolic', 'symbolic_mu', or 'numerical'
    """
    if M % 2 == 0:
        raise ValueError("M must be odd")

    case_name = get_case_name(center_prestige, centralized_neologism_creation)

    # Use μ-based symbolic, α-based symbolic, or numerical based on flags
    if use_mu_symbolic:
        # Convert alpha to mu: μ = α/(N+α)
        mu_val = alpha / (N + alpha)
        F_matrix = evaluate_f_matrix_symbolic_mu(M, case_name, N, m, mu_val)
        method_used = 'symbolic_mu'
        if verbose:
            print(f"  Used μ-based symbolic solution for M={M}, {case_name}")
    elif use_symbolic:
        F_matrix = evaluate_f_matrix_symbolic(M, case_name, N, m, alpha)
        method_used = 'symbolic'
        if verbose:
            print(f"  Used α-based symbolic solution for M={M}, {case_name}")
    else:
        F_matrix = evaluate_f_matrix_numerical(M, case_name, N, m, alpha)
        method_used = 'numerical'
        if verbose:
            print(f"  Used numerical computation for M={M}, {case_name}")

    # Compute distance
    distance_matrix = compute_f_distance(F_matrix, method=distance_method)

    # Check concentric
    is_concentric = is_concentric_distribution(distance_matrix)

    return {
        'is_concentric': is_concentric,
        'F_matrix': F_matrix,
        'distance_matrix': distance_matrix,
        'parameters': {
            'N': N,
            'm': m,
            'alpha': alpha,
            'M': M,
            'center_prestige': center_prestige,
            'centralized_neologism_creation': centralized_neologism_creation,
        },
        'distance_method': distance_method,
        'method_used': method_used,
    }


def test_single_parameter():
    """Test function for single parameter combination."""
    result = analyze_concentric_for_parameters(
        N=100, m=0.01, alpha=0.001,
        M=3,
        center_prestige=False,
        centralized_neologism_creation=False,
        distance_method='nei',
        use_symbolic=True,
        verbose=True
    )

    print("\nTest Result:")
    print(f"  Is concentric: {result['is_concentric']}")
    print(f"  Method used: {result['method_used']}")
    print(f"  F-matrix diagonal: {np.diag(result['F_matrix'])}")
    print(f"  Distance matrix:")
    print(result['distance_matrix'])

    return result


if __name__ == "__main__":
    test_single_parameter()
