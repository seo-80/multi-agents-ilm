#!/usr/bin/env python3
"""
Solve for the stationary state of the language evolution model algebraically.

The model tracks the coefficient of inbreeding Φ_ij between agents i and j.
The update equation is:
    Φ_{ij, t+1} = Σ_p Σ_q W_{ip} W_{jq} (1-μ_p)(1-μ_q) Φ_{pq, t}

where:
    - W_ij: probability that agent i learns from agent j
    - μ_i = α_i / (N + α_i): mutation rate for agent i
    - N: number of data points
    - α_i: prior distribution parameter for agent i
"""

import sympy as sp
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Tuple


def construct_W_matrix(M: int, m: sp.Symbol, prestige: bool) -> sp.Matrix:
    """
    Construct the interaction weight matrix W.

    Parameters:
    -----------
    M : int
        Number of agents (must be odd)
    m : sympy.Symbol
        Network parameter
    prestige : bool
        If True, use centralized prestige model
        If False, use symmetric neighbor interaction model

    Returns:
    --------
    W : sympy.Matrix
        M x M interaction weight matrix
    """
    if M % 2 == 0:
        raise ValueError("M must be odd")

    W = sp.zeros(M, M)

    if prestige:
        # Centralized prestige model
        c = (M + 1) // 2 - 1  # Center position (0-indexed)

        for i in range(M):
            for j in range(M):
                if i == j and i == c:
                    W[i, j] = 1
                elif i == j and i != c:
                    W[i, j] = 1 - m
                elif j <= c and i == j - 1:
                    W[i, j] = m
                elif j >= c and i == j + 1:
                    W[i, j] = m
                else:
                    W[i, j] = 0
    else:
        # Symmetric neighbor interaction model
        for i in range(M):
            for j in range(M):
                if i == j and (i == 0 or i == M - 1):
                    W[i, j] = 1 - m / 2
                elif i == j and 0 < i < M - 1:
                    W[i, j] = 1 - m
                elif abs(i - j) == 1:
                    W[i, j] = m / 2
                else:
                    W[i, j] = 0

    return W


def construct_alpha_vector(M: int, alpha: sp.Symbol,
                          centralized_neologism: bool) -> sp.Matrix:
    """
    Construct the vector of prior distribution parameters α_i.

    Parameters:
    -----------
    M : int
        Number of agents (must be odd)
    alpha : sympy.Symbol
        Prior distribution parameter
    centralized_neologism : bool
        If True, only the central agent has α_c = alpha, others are 0
        If False, all agents have α_i = alpha

    Returns:
    --------
    alpha_vec : sympy.Matrix
        M-dimensional vector of α_i values
    """
    if M % 2 == 0:
        raise ValueError("M must be odd")

    alpha_vec = sp.zeros(M, 1)

    if centralized_neologism:
        c = (M + 1) // 2 - 1  # Center position (0-indexed)
        alpha_vec[c] = alpha
    else:
        for i in range(M):
            alpha_vec[i] = alpha

    return alpha_vec


def compute_mutation_rates(alpha_vec: sp.Matrix, N: sp.Symbol) -> sp.Matrix:
    """
    Compute mutation rates μ_i = α_i / (N + α_i).

    Parameters:
    -----------
    alpha_vec : sympy.Matrix
        Vector of prior distribution parameters
    N : sympy.Symbol
        Number of data points

    Returns:
    --------
    mu_vec : sympy.Matrix
        Vector of mutation rates
    """
    M = alpha_vec.shape[0]
    mu_vec = sp.zeros(M, 1)

    for i in range(M):
        mu_vec[i] = alpha_vec[i] / (N + alpha_vec[i])

    return mu_vec


def solve_stationary_state(M: int, prestige: bool,
                          centralized_neologism: bool) -> Tuple[sp.Matrix, Dict]:
    """
    Solve for the stationary state of the inbreeding coefficient matrix.

    Parameters:
    -----------
    M : int
        Number of agents (must be odd)
    prestige : bool
        If True, use centralized prestige model
    centralized_neologism : bool
        If True, only central agent creates neologisms

    Returns:
    --------
    Phi_solution : sympy.Matrix
        M x M matrix of stationary inbreeding coefficients (symbolic expressions)
    params : dict
        Dictionary of symbolic parameters used
    """
    # Define symbolic parameters
    N = sp.Symbol('N', positive=True, real=True)
    alpha = sp.Symbol('alpha', positive=True, real=True)
    m = sp.Symbol('m', positive=True, real=True)

    # Construct W matrix
    W = construct_W_matrix(M, m, prestige)

    # Construct alpha vector and mutation rates
    alpha_vec = construct_alpha_vector(M, alpha, centralized_neologism)
    mu_vec = compute_mutation_rates(alpha_vec, N)

    # Create symbolic variables for Φ_ij (only for i <= j due to symmetry)
    Phi_vars = {}
    for i in range(M):
        for j in range(i, M):
            if i == j:
                Phi_vars[(i, j)] = sp.Symbol(f'Phi_{i}{j}', real=True)
            else:
                Phi_vars[(i, j)] = sp.Symbol(f'Phi_{i}{j}', real=True)

    # Build the stationary state equations
    equations = []

    for i in range(M):
        for j in range(i, M):
            # Right-hand side: Σ_p Σ_q W_{ip} W_{jq} (1-μ_p)(1-μ_q) Φ_{pq}
            rhs = 0
            for p in range(M):
                for q in range(M):
                    # Get Φ_{pq} (use symmetry)
                    if p <= q:
                        phi_pq = Phi_vars[(p, q)]
                    else:
                        phi_pq = Phi_vars[(q, p)]

                    rhs += W[i, p] * W[j, q] * (1 - mu_vec[p]) * (1 - mu_vec[q]) * phi_pq

            # Stationary equation: Φ_{ij} = rhs
            equations.append(Phi_vars[(i, j)] - rhs)

    # Convert to list of variables
    var_list = [Phi_vars[(i, j)] for i in range(M) for j in range(i, M)]

    print(f"Solving system of {len(equations)} equations with {len(var_list)} variables...")
    print("This may take a while for symbolic computation...")

    # Solve the linear system
    solution = sp.solve(equations, var_list, dict=True)

    if not solution:
        raise ValueError("No solution found")

    if len(solution) > 1:
        print(f"Warning: Multiple solutions found ({len(solution)}), using the first one")

    solution = solution[0]

    # Construct the full Φ matrix
    Phi_solution = sp.zeros(M, M)
    for i in range(M):
        for j in range(M):
            if i <= j:
                Phi_solution[i, j] = solution[Phi_vars[(i, j)]]
            else:
                Phi_solution[i, j] = solution[Phi_vars[(j, i)]]

    params = {
        'N': N,
        'alpha': alpha,
        'm': m,
        'W': W,
        'alpha_vec': alpha_vec,
        'mu_vec': mu_vec
    }

    return Phi_solution, params


def save_results(Phi_solution: sp.Matrix, params: Dict,
                prestige: bool, centralized_neologism: bool,
                output_dir: Path):
    """
    Save the results to text and pickle files.

    Parameters:
    -----------
    Phi_solution : sympy.Matrix
        Stationary inbreeding coefficient matrix
    params : dict
        Dictionary of symbolic parameters
    prestige : bool
        Prestige model flag
    centralized_neologism : bool
        Centralized neologism creation flag
    output_dir : Path
        Output directory
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create filename suffix
    suffix = f"prestige_{prestige}_centralized_{centralized_neologism}"

    # Save as text file (readable format)
    text_file = output_dir / f"stationary_state_{suffix}.txt"
    with open(text_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("STATIONARY STATE SOLUTION FOR LANGUAGE EVOLUTION MODEL\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Prestige model: {prestige}\n")
        f.write(f"  Centralized neologism creation: {centralized_neologism}\n")
        f.write(f"  Number of agents (M): {Phi_solution.shape[0]}\n\n")

        f.write("Parameters:\n")
        f.write("  N: number of data points\n")
        f.write("  alpha: prior distribution parameter\n")
        f.write("  m: network parameter\n\n")

        f.write("-" * 80 + "\n")
        f.write("W Matrix (Interaction weights):\n")
        f.write("-" * 80 + "\n")
        f.write(sp.pretty(params['W']) + "\n\n")

        f.write("-" * 80 + "\n")
        f.write("Alpha vector (Prior distribution parameters):\n")
        f.write("-" * 80 + "\n")
        f.write(sp.pretty(params['alpha_vec'].T) + "\n\n")

        f.write("-" * 80 + "\n")
        f.write("Mutation rates (μ_i = α_i / (N + α_i)):\n")
        f.write("-" * 80 + "\n")
        f.write(sp.pretty(params['mu_vec'].T) + "\n\n")

        f.write("=" * 80 + "\n")
        f.write("STATIONARY INBREEDING COEFFICIENT MATRIX (Φ):\n")
        f.write("=" * 80 + "\n\n")

        M = Phi_solution.shape[0]
        for i in range(M):
            for j in range(M):
                f.write(f"\nΦ_{i}{j} = \n")
                f.write(sp.pretty(Phi_solution[i, j]) + "\n")
                f.write("-" * 40 + "\n")

    print(f"Saved text output to: {text_file}")

    # Save as pickle file (for later loading)
    pickle_file = output_dir / f"stationary_state_{suffix}.pkl"
    result_dict = {
        'Phi_solution': Phi_solution,
        'params': params,
        'prestige': prestige,
        'centralized_neologism': centralized_neologism,
        'M': Phi_solution.shape[0]
    }
    with open(pickle_file, 'wb') as f:
        pickle.dump(result_dict, f)

    print(f"Saved pickle output to: {pickle_file}")

    # Save simplified LaTeX version
    latex_file = output_dir / f"stationary_state_{suffix}.tex"
    with open(latex_file, 'w') as f:
        f.write("\\documentclass{article}\n")
        f.write("\\usepackage{amsmath}\n")
        f.write("\\begin{document}\n\n")
        f.write("\\section{Stationary State Solution}\n\n")
        f.write(f"Configuration: Prestige={prestige}, Centralized Neologism={centralized_neologism}\n\n")
        f.write("\\subsection{Inbreeding Coefficient Matrix}\n\n")

        M = Phi_solution.shape[0]
        for i in range(M):
            for j in range(i, M):  # Only upper triangle
                f.write(f"\\[\n\\Phi_{{{i}{j}}} = {sp.latex(Phi_solution[i, j])}\n\\]\n\n")

        f.write("\\end{document}\n")

    print(f"Saved LaTeX output to: {latex_file}")


def load_results(pickle_file: Path) -> Dict:
    """
    Load previously saved results from a pickle file.

    Parameters:
    -----------
    pickle_file : Path
        Path to the pickle file

    Returns:
    --------
    result_dict : dict
        Dictionary containing the solution and parameters
    """
    with open(pickle_file, 'rb') as f:
        result_dict = pickle.load(f)
    return result_dict


def main():
    """
    Main function to solve all four configurations.
    """
    M = 7  # Number of agents (fixed to odd number)
    output_dir = Path(__file__).parent.parent / 'results'

    configurations = [
        (False, False),  # No prestige, distributed neologism
        (False, True),   # No prestige, centralized neologism
        (True, False),   # Prestige, distributed neologism
        (True, True),    # Prestige, centralized neologism
    ]

    for prestige, centralized_neologism in configurations:
        print("\n" + "=" * 80)
        print(f"Solving configuration: prestige={prestige}, centralized_neologism={centralized_neologism}")
        print("=" * 80)

        try:
            Phi_solution, params = solve_stationary_state(
                M=M,
                prestige=prestige,
                centralized_neologism=centralized_neologism
            )

            save_results(
                Phi_solution=Phi_solution,
                params=params,
                prestige=prestige,
                centralized_neologism=centralized_neologism,
                output_dir=output_dir
            )

            print(f"\nSuccessfully solved and saved results for this configuration!")

        except Exception as e:
            print(f"\nError solving this configuration: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("All configurations completed!")
    print("=" * 80)


if __name__ == '__main__':
    main()
