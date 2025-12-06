"""
F-Matrix Symbolic Computation for IBD Analysis

This module computes the stationary F-matrix (Identity By Descent probability)
using symbolic computation with SymPy.

F-matrix update equations (stationary state F(t+1) = F(t) = F):

For i ≠ j:
    F_ij = Σ_k Σ_l W_ik W_jl (1-μ_k)(1-μ_l) F_kl

For i = j:
    F_ii = 1/N + (1-1/N) Σ_k Σ_l W_ik W_il (1-μ_k)(1-μ_l) F_kl

In matrix form:
    D = diag(1-μ_0, 1-μ_1, ..., 1-μ_{M-1})
    G = W D F D W^T
    F_ij = G_ij (for i≠j)
    F_ii = 1/N + (1-1/N) G_ii

Symmetries of the F-matrix (always hold regardless of the model):
    1. Transpose symmetry: F_ij = F_ji
    2. Mirror symmetry around center c = M//2: F_{c-i,c-j} = F_{c+i,c+j}

These symmetries significantly reduce the number of independent variables
in the symbolic computation.

"""

import sympy
from sympy import symbols, Matrix, simplify, factor, cancel, latex, solve, Eq, logcombine
import os
import pickle
from datetime import datetime
from typing import List, Dict, Any, Tuple
import multiprocessing as mp
from tqdm import tqdm


# ============================================================================
# 1. Model Building Functions
# ============================================================================

def build_W_matrix(M: int, center_prestige: bool, m: sympy.Symbol) -> Matrix:
    """
    Build the weight matrix W as a symbolic expression.

    W[i,j] represents the weight that agent i gives to agent j's data when copying.

    Args:
        M: Number of agents (odd)
        center_prestige: If True, use center-to-periphery asymmetric interaction
        m: Symbolic parameter for coupling strength

    Returns:
        M×M symbolic matrix W

    Model definitions:

    center_prestige = False (symmetric bidirectional):
        W[i,i] = 1 - m/2  if i=1 or i=M (endpoints)
        W[i,i] = 1 - m    if 1 < i < M (internal)
        W[i,j] = m/2      if |i-j| = 1 (adjacent)
        W[i,j] = 0        otherwise

    center_prestige = True (center-outward asymmetric):
        center c = (M+1)/2
        W[i,i] = 1        if i=c (center refers only to itself)
        W[i,i] = 1-m      if i≠c (non-center self-reference)
        W[i,j] = m        if j≤c and i=j-1 (left of center: j→i=j-1)
        W[i,j] = m        if j≥c and i=j+1 (right of center: j→i=j+1)
        W[i,j] = 0        otherwise
    """
    W = sympy.zeros(M, M)

    if not center_prestige:
        # Symmetric bidirectional model
        for i in range(1, M + 1):
            for j in range(1, M + 1):
                if i == j:
                    if i == 1 or i == M:  # Endpoints
                        W[i-1, j-1] = 1 - m/2
                    else:  # Internal
                        W[i-1, j-1] = 1 - m
                elif abs(i - j) == 1:  # Adjacent
                    W[i-1, j-1] = m/2
    else:
        # Center-prestige model (center-outward asymmetric)
        c = (M + 1) // 2  # Center agent

        for i in range(1, M + 1):
            for j in range(1, M + 1):
                if i == j:
                    if i == c:
                        W[i-1, j-1] = 1  # Center only refers to itself
                    else:
                        W[i-1, j-1] = 1 - m  # Non-center self-reference
                elif j <= c and i == j - 1:
                    # Left of center: j flows to left neighbor i=j-1
                    W[i-1, j-1] = m
                elif j >= c and i == j + 1:
                    # Right of center: j flows to right neighbor i=j+1
                    W[i-1, j-1] = m

    return W


def build_alpha_vector(M: int, centralized_neologism_creation: bool,
                       alpha: sympy.Symbol) -> List:
    """
    Build the innovation parameter vector for each agent.

    Args:
        M: Number of agents (odd)
        centralized_neologism_creation: If True, only center creates innovations
        alpha: Symbolic innovation parameter

    Returns:
        List of alpha values for each agent

    Definitions:
        centralized_neologism_creation = False:
            α_i = α for all i

        centralized_neologism_creation = True:
            α_c = α  (center agent c = (M+1)/2)
            α_i = 0  for all i ≠ c
    """
    if not centralized_neologism_creation:
        return [alpha] * M
    else:
        c = (M + 1) // 2  # Center agent
        alpha_vec = [sympy.Integer(0)] * M
        alpha_vec[c - 1] = alpha  # c-1 because of 0-indexing
        return alpha_vec


def compute_mutation_rates(alpha_vec: List, N: sympy.Symbol) -> List:
    """
    Compute mutation rate for each agent from innovation parameters.

    Args:
        alpha_vec: List of innovation parameters for each agent
        N: Population size (symbolic)

    Returns:
        List of mutation rates (symbolic expressions)

    Formula:
        μ_i = α_i / (N + α_i)
    """
    return [alpha_i / (N + alpha_i) for alpha_i in alpha_vec]


def compute_mutation_rates_mu(alpha_vec: List, mu: sympy.Symbol) -> List:
    """
    Return mutation rates using symbolic μ directly (μ-based mode).

    This function is used when μ is the base symbolic variable instead of α.
    It preserves the innovation pattern (uniform vs centralized) while using
    μ directly instead of computing it from α.

    Args:
        alpha_vec: List of innovation parameters (used to determine which agents mutate)
                   - If alpha_i > 0: agent i has mutation rate μ
                   - If alpha_i = 0: agent i has mutation rate 0
        mu: Symbolic mutation rate parameter

    Returns:
        List of mutation rates (symbolic μ or 0)

    Examples:
        Uniform innovation (all α_i = α):
            alpha_vec = [α, α, α] → returns [μ, μ, μ]

        Centralized innovation (only center has α > 0):
            alpha_vec = [0, α, 0] → returns [0, μ, 0]
    """
    mu_vec = []
    for alpha_i in alpha_vec:
        if alpha_i == 0 or alpha_i == sympy.Integer(0):
            mu_vec.append(sympy.Integer(0))
        else:
            mu_vec.append(mu)
    return mu_vec


def get_case_name(center_prestige: bool, centralized_neologism_creation: bool) -> str:
    """
    Get case identifier string for the four model cases.

    Returns:
        String like "case1", "case2", "case3", "case4"
    """
    if not center_prestige and not centralized_neologism_creation:
        return "case1"
    elif center_prestige and not centralized_neologism_creation:
        return "case2"
    elif not center_prestige and centralized_neologism_creation:
        return "case3"
    else:  # center_prestige and centralized_neologism_creation
        return "case4"


# ============================================================================
# 2. Parallel Processing Helper Functions
# ============================================================================

def _simplify_G_element(args):
    """
    Worker function to compute and simplify a single G matrix element.

    This function reconstructs W, D, F_symbolic in the worker process,
    then computes and simplifies G[i,j]. This avoids transferring large
    sympy expressions between processes.

    Args:
        args: Tuple of (i, j, M, center_prestige, var_map, unique_vars, mu_vec)

    Returns:
        Tuple of (i, j, simplified_G_ij)
    """
    i, j, M, center_prestige, var_map, unique_vars, mu_vec = args

    # Define symbolic variables (recreate in worker)
    N, m, alpha = symbols('N m alpha', real=True, positive=True)

    # Rebuild W matrix
    W = build_W_matrix(M, center_prestige, m)

    # Rebuild D matrix
    D = Matrix.diag(*[1 - mu for mu in mu_vec])

    # Rebuild F_symbolic matrix
    f_vars_dict = {var_name: symbols(var_name, real=True, positive=True)
                   for var_name in unique_vars}
    F_symbolic = sympy.zeros(M, M)
    for ii in range(M):
        for jj in range(M):
            var_name = var_map[(ii, jj)]
            F_symbolic[ii, jj] = f_vars_dict[var_name]

    # Compute G = W D F D W^T
    G = W * D * F_symbolic * D * W.T

    # Simplify the specific element
    simplified = simplify(G[i, j])

    return (i, j, simplified)


def _simplify_solution_element(args):
    """
    Worker function to simplify a single F-matrix solution element.

    Args:
        args: Tuple of (i, j, var_name, solution_dict, unique_vars)

    Returns:
        Tuple of (i, j, simplified_solution)
    """
    i, j, var_name, solution_dict, unique_vars = args

    # Recreate symbolic variables
    f_vars_dict = {vname: symbols(vname, real=True, positive=True)
                   for vname in unique_vars}

    # Get the solution expression for this variable
    solution_expr = solution_dict[var_name]

    # Simplify
    simplified = simplify(solution_expr)

    return (i, j, simplified)


# ============================================================================
# 3. F-Matrix Stationary State Computation
# ============================================================================

def identify_symmetries(M: int, center_prestige: bool) -> Dict[Tuple[int, int], str]:
    """
    Identify symmetries in the F-matrix to reduce the number of variables.

    The F-matrix always has the following symmetries regardless of the model:
    1. Transpose symmetry: F_ij = F_ji
    2. Mirror symmetry around center: F_{c-i,c-j} = F_{c+i,c+j}

    These symmetries allow us to use a canonical representative for each
    equivalence class of matrix positions.

    Args:
        M: Number of agents
        center_prestige: Not used (kept for backward compatibility)

    Returns:
        Dictionary mapping (i, j) to variable name
    """
    var_map = {}
    center = M // 2

    for i in range(M):
        for j in range(M):
            # Generate all symmetric positions under the two symmetries:
            # 1. F_ij = F_ji (transpose)
            # 2. F_{c-k,c-l} = F_{c+k,c+l} (mirror around center)
            positions = [
                (i, j),
                (j, i),  # transpose symmetry
                (2*center - i, 2*center - j),  # mirror symmetry
                (2*center - j, 2*center - i),  # both symmetries
            ]

            # Keep only valid positions (within bounds [0, M))
            valid_positions = [(x, y) for x, y in positions
                             if 0 <= x < M and 0 <= y < M]

            # Use canonical form: lexicographically smallest position
            canonical = min(valid_positions)

            # Generate variable name from canonical form
            ci, cj = canonical
            if ci == cj:
                # Diagonal element: characterized by distance from center
                dist_from_center = abs(ci - center)
                var_name = f'f_diag_{dist_from_center}'
            else:
                # Off-diagonal element: use canonical (i,j) pair
                var_name = f'f_{ci}_{cj}'

            var_map[(i, j)] = var_name

    return var_map


def compute_f_matrix_stationary(M: int = 3,
                                center_prestige: bool = False,
                                centralized_neologism_creation: bool = False,
                                output_dir: str = None,
                                verbose: bool = True,
                                n_workers: int = None) -> Tuple[Matrix, Dict]:
    """
    Compute the stationary F-matrix symbolically.

    Args:
        M: Number of agents (must be odd, default: 3)
        center_prestige: Use center-prestige model (default: False)
        centralized_neologism_creation: Only center creates innovations (default: False)
        output_dir: Directory to save output files (default: IBD_analysis/results)
        verbose: Print progress messages
        n_workers: Number of parallel workers (default: CPU count, use 1 for sequential)

    Returns:
        Tuple of (F_matrix, metadata):
            - F_matrix: Stationary F-matrix (symbolic)
            - metadata: Dict with W, alpha_vec, mu_vec, etc.
    """
    # Set default output directory
    if output_dir is None:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "results")

    # Check M is odd
    if M % 2 == 0:
        raise ValueError("M must be odd")

    case_name = get_case_name(center_prestige, centralized_neologism_creation)

    # Check if final results already exist
    final_results_path = os.path.join(output_dir, f"M{M}_{case_name}.pkl")
    if os.path.exists(final_results_path):
        if verbose:
            print(f"Final results already exist: {final_results_path}")
            print(f"Loading existing results...")
        results = load_results(final_results_path)
        # Always regenerate MD file (in case format has been updated)
        write_results_to_md(M, case_name, results['F_matrix'], results['metadata'], output_dir)
        return results['F_matrix'], results['metadata']

    # Check for checkpoint to resume from
    checkpoint_data = _load_checkpoint(M, case_name)
    if checkpoint_data is not None:
        # Resume from checkpoint - skip to simplification phase
        if verbose:
            print("="*80)
            print(f"F-Matrix Stationary State - Resuming from Checkpoint")
            print("="*80)
            print(f"\nCase: {case_name.upper()}")
            print(f"Parameters: M={M}, center_prestige={center_prestige}, "
                  f"centralized_neologism_creation={centralized_neologism_creation}\n")

        # Extract checkpoint data
        solution_by_var = checkpoint_data['solution_by_var']
        F_symbolic = checkpoint_data['F_symbolic']
        var_map = checkpoint_data['var_map']
        unique_vars = checkpoint_data['unique_vars']
        metadata = checkpoint_data['metadata']

        # Determine number of workers
        if n_workers is None:
            n_workers = mp.cpu_count()

        # Jump to simplification phase
        if verbose:
            print("\n" + "="*80)
            print("PHASE 3: Simplifying solution expressions")
            print("="*80)
            print(f"Using {n_workers} worker(s)...\n")

        F_solution = sympy.zeros(M, M)

        if n_workers == 1:
            # Sequential processing with progress bar
            positions = [(i, j) for i in range(M) for j in range(M)]
            for i, j in tqdm(positions, desc="Simplifying F-matrix", unit="element"):
                var_name = var_map[(i, j)]
                F_solution[i, j] = simplify(solution_by_var[var_name])
        else:
            # Parallel processing
            f_args = [
                (i, j, var_map[(i, j)], solution_by_var, unique_vars)
                for i in range(M) for j in range(M)
            ]

            with mp.Pool(processes=n_workers) as pool:
                results = list(tqdm(pool.imap(_simplify_solution_element, f_args),
                                    total=M*M, desc="Simplifying F-matrix", unit="element"))

            for i, j, simplified_expr in results:
                F_solution[i, j] = simplified_expr

        if verbose:
            print("\nSolution simplified!\n")

        # Save results
        save_results(M, case_name, F_solution, metadata, output_dir)
        write_results_to_md(M, case_name, F_solution, metadata, output_dir)

        if verbose:
            print("="*80)
            print("Computation complete!")
            print("="*80)

        return F_solution, metadata

    # No checkpoint - start from beginning
    if verbose:
        print("="*80)
        print(f"F-Matrix Stationary State - Symbolic Computation")
        print("="*80)
        print(f"\nCase: {case_name.upper()}")
        print(f"Parameters: M={M}, center_prestige={center_prestige}, "
              f"centralized_neologism_creation={centralized_neologism_creation}\n")

    # Define symbolic variables
    N, m, alpha = symbols('N m alpha', real=True, positive=True)
    if verbose:
        print(f"Symbolic variables: N (population), m (coupling), α (innovation)\n")

    # Build W matrix
    if verbose:
        print("Building weight matrix W...")
    W = build_W_matrix(M, center_prestige, m)
    if verbose:
        print("Weight matrix W:")
        for i in range(M):
            row_str = "  ".join(str(W[i, j]) for j in range(M))
            print(f"  {row_str}")
        print()

    # Build alpha vector
    if verbose:
        print("Building innovation parameter vector...")
    alpha_vec = build_alpha_vector(M, centralized_neologism_creation, alpha)
    if verbose:
        print("Alpha vector:")
        for i, alpha_i in enumerate(alpha_vec, 1):
            print(f"  α_{i} = {alpha_i}")
        print()

    # Compute mutation rates
    if verbose:
        print("Computing mutation rates...")
    mu_vec = compute_mutation_rates(alpha_vec, N)
    if verbose:
        print("Mutation rates:")
        for i, mu_i in enumerate(mu_vec, 1):
            print(f"  μ_{i} = {mu_i}")
        print()

    # Identify symmetries
    if verbose:
        print("Identifying symmetries in F-matrix...")
        print("  Using: F_ij = F_ji (transpose) and F_{c-i,c-j} = F_{c+i,c+j} (mirror)")
    var_map = identify_symmetries(M, center_prestige)

    # Get unique variable names
    unique_vars = sorted(set(var_map.values()))
    if verbose:
        print(f"Number of unique F-matrix elements (due to symmetry): {len(unique_vars)}")
        print(f"Variables: {unique_vars}\n")

    # Create symbolic variables for F-matrix elements
    f_vars_dict = {var_name: symbols(var_name, real=True, positive=True)
                   for var_name in unique_vars}

    # Build symbolic F-matrix
    F_symbolic = sympy.zeros(M, M)
    for i in range(M):
        for j in range(M):
            var_name = var_map[(i, j)]
            F_symbolic[i, j] = f_vars_dict[var_name]

    if verbose:
        print("Building D matrix (diagonal mutation matrix)...")
    D = Matrix.diag(*[1 - mu for mu in mu_vec])

    # Determine number of workers
    if n_workers is None:
        n_workers = mp.cpu_count()

    # Simplify G (this might take time)
    if verbose:
        print("\n" + "="*80)
        print("PHASE 1: Computing and simplifying G-matrix")
        print("="*80)
        print(f"Computing G = W D F D W^T...")
        print(f"Using {n_workers} worker(s)...\n")

    G_simplified = sympy.zeros(M, M)

    if n_workers == 1:
        # Sequential processing with progress bar
        G = W * D * F_symbolic * D * W.T
        positions = [(i, j) for i in range(M) for j in range(M)]
        for i, j in tqdm(positions, desc="Simplifying G-matrix", unit="element"):
            G_simplified[i, j] = simplify(G[i, j])
    else:
        # Parallel processing - avoid computing G in parent process
        # Prepare arguments for workers
        g_args = [
            (i, j, M, center_prestige, var_map, unique_vars, mu_vec)
            for i in range(M) for j in range(M)
        ]

        # Process in parallel with progress bar
        with mp.Pool(processes=n_workers) as pool:
            results = list(tqdm(pool.imap(_simplify_G_element, g_args),
                                total=M*M, desc="Simplifying G-matrix", unit="element"))

        # Reconstruct G_simplified from results
        for i, j, simplified_expr in results:
            G_simplified[i, j] = simplified_expr

    if verbose:
        print(f"G-matrix computation complete!\n")

    # Set up equations
    if verbose:
        print("\nSetting up stationary equations F = G (modified for diagonal)...")
    equations = []

    for i in range(M):
        for j in range(M):
            if i == j:
                # Diagonal: F_ii = 1/N + (1 - 1/N) * G_ii
                lhs = F_symbolic[i, i]
                rhs = 1/N + (1 - 1/N) * G_simplified[i, i]
                equations.append(Eq(lhs, rhs))
            else:
                # Off-diagonal: F_ij = G_ij
                lhs = F_symbolic[i, j]
                rhs = G_simplified[i, j]
                equations.append(Eq(lhs, rhs))

    # Remove duplicate equations (due to symmetry)
    unique_equations = []
    seen_vars = set()
    for eq in equations:
        var_name = None
        for (i, j), name in var_map.items():
            if F_symbolic[i, j] == eq.lhs:
                var_name = name
                break
        if var_name and var_name not in seen_vars:
            unique_equations.append(eq)
            seen_vars.add(var_name)

    if verbose:
        print(f"Total equations: {len(equations)}")
        print(f"Unique equations (after removing symmetry duplicates): {len(unique_equations)}\n")

    # Solve the system
    if verbose:
        print("\n" + "="*80)
        print("PHASE 2: Solving system of equations")
        print("="*80)
        print("(This may take several minutes depending on M and model complexity...)\n")

    solution = solve(unique_equations, list(f_vars_dict.values()), dict=True)

    if not solution:
        raise ValueError("No solution found for stationary F-matrix")

    if len(solution) > 1:
        if verbose:
            print(f"Warning: Multiple solutions found ({len(solution)}), using the first one")

    solution = solution[0]

    # Convert solution dict to use variable names as keys (for easier pickling)
    solution_by_var = {var_name: solution[sym] for var_name, sym in f_vars_dict.items()}

    if verbose:
        print("System solved successfully!\n")

    # Prepare metadata for checkpoint
    metadata = {
        'M': M,
        'center_prestige': center_prestige,
        'centralized_neologism_creation': centralized_neologism_creation,
        'case_name': case_name,
        'W': W,
        'alpha_vec': alpha_vec,
        'mu_vec': mu_vec,
        'symbolic_variables': ['N', 'm', 'alpha'],
        'timestamp': datetime.now().isoformat(),
    }

    # Save checkpoint after solve completes
    if verbose:
        print("Saving checkpoint...")
    _save_checkpoint(M, case_name, solution_by_var, F_symbolic, var_map,
                     unique_vars, f_vars_dict, metadata)
    if verbose:
        print()

    # Build final F-matrix with solutions
    if verbose:
        print("\n" + "="*80)
        print("PHASE 3: Simplifying solution expressions")
        print("="*80)
        print(f"Using {n_workers} worker(s)...\n")

    F_solution = sympy.zeros(M, M)

    if n_workers == 1:
        # Sequential processing with progress bar
        positions = [(i, j) for i in range(M) for j in range(M)]
        for i, j in tqdm(positions, desc="Simplifying F-matrix", unit="element"):
            var_name = var_map[(i, j)]
            F_solution[i, j] = simplify(solution_by_var[var_name])
    else:
        # Parallel processing
        # Prepare arguments for workers
        f_args = [
            (i, j, var_map[(i, j)], solution_by_var, unique_vars)
            for i in range(M) for j in range(M)
        ]

        # Process in parallel with progress bar
        with mp.Pool(processes=n_workers) as pool:
            results = list(tqdm(pool.imap(_simplify_solution_element, f_args),
                                total=M*M, desc="Simplifying F-matrix", unit="element"))

        # Reconstruct F_solution from results
        for i, j, simplified_expr in results:
            F_solution[i, j] = simplified_expr

    if verbose:
        print("\nSolution simplified!\n")

    # Save results (metadata was already prepared before checkpoint save)
    save_results(M, case_name, F_solution, metadata, output_dir)
    write_results_to_md(M, case_name, F_solution, metadata, output_dir)

    if verbose:
        print("="*80)
        print("Computation complete!")
        print("="*80)

    return F_solution, metadata


def compute_f_matrix_stationary_mu(M: int = 3,
                                   center_prestige: bool = False,
                                   centralized_neologism_creation: bool = False,
                                   output_dir: str = None,
                                   verbose: bool = True,
                                   n_workers: int = None) -> Tuple[Matrix, Dict]:
    """
    Compute the stationary F-matrix symbolically using μ as base variable.

    This is the μ-based version where mutation rate μ is used as a symbolic
    variable directly, instead of computing it from α. This results in simpler
    symbolic expressions and faster numerical evaluation.

    Args:
        M: Number of agents (must be odd, default: 3)
        center_prestige: Use center-prestige model (default: False)
        centralized_neologism_creation: Only center creates innovations (default: False)
        output_dir: Directory to save output files (default: IBD_analysis/results)
        verbose: Print progress messages
        n_workers: Number of parallel workers (default: CPU count, use 1 for sequential)

    Returns:
        Tuple of (F_matrix, metadata):
            - F_matrix: Stationary F-matrix (symbolic)
            - metadata: Dict with W, alpha_vec, mu_vec, etc.

    Note:
        Results are saved with '_mu' suffix: M{M}_{case}_mu.pkl
        The relationship α = N×μ/(1-μ) can be used to convert between parameters.
    """
    # Set default output directory
    if output_dir is None:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "results")

    # Check M is odd
    if M % 2 == 0:
        raise ValueError("M must be odd")

    case_name = get_case_name(center_prestige, centralized_neologism_creation)

    # Check if final results already exist (with _mu suffix)
    final_results_path = os.path.join(output_dir, f"M{M}_{case_name}_mu.pkl")
    if os.path.exists(final_results_path):
        if verbose:
            print(f"Final results already exist: {final_results_path}")
            print(f"Loading existing μ-based results...")
        results = load_results(final_results_path)
        # Always regenerate MD file (in case format has been updated)
        write_results_to_md_mu(M, case_name, results['F_matrix'], results['metadata'], output_dir)
        return results['F_matrix'], results['metadata']

    # Check for checkpoint to resume from (with _mu suffix)
    checkpoint_data = _load_checkpoint_mu(M, case_name)
    if checkpoint_data is not None:
        # Resume from checkpoint - skip to simplification phase
        if verbose:
            print("="*80)
            print(f"F-Matrix Stationary State (μ-based) - Resuming from Checkpoint")
            print("="*80)
            print(f"\nCase: {case_name.upper()}")
            print(f"Parameters: M={M}, center_prestige={center_prestige}, "
                  f"centralized_neologism_creation={centralized_neologism_creation}\n")

        # Extract checkpoint data
        solution_by_var = checkpoint_data['solution_by_var']
        F_symbolic = checkpoint_data['F_symbolic']
        var_map = checkpoint_data['var_map']
        unique_vars = checkpoint_data['unique_vars']
        metadata = checkpoint_data['metadata']

        # Determine number of workers
        if n_workers is None:
            n_workers = mp.cpu_count()

        # Jump to simplification phase
        if verbose:
            print("\n" + "="*80)
            print("PHASE 3: Simplifying solution expressions")
            print("="*80)
            print(f"Using {n_workers} worker(s)...\n")

        F_solution = sympy.zeros(M, M)

        if n_workers == 1:
            # Sequential processing with progress bar
            positions = [(i, j) for i in range(M) for j in range(M)]
            for i, j in tqdm(positions, desc="Simplifying F-matrix", unit="element"):
                var_name = var_map[(i, j)]
                F_solution[i, j] = simplify(solution_by_var[var_name])
        else:
            # Parallel processing
            f_args = [
                (i, j, var_map[(i, j)], solution_by_var, unique_vars)
                for i in range(M) for j in range(M)
            ]

            with mp.Pool(processes=n_workers) as pool:
                results = list(tqdm(pool.imap(_simplify_solution_element, f_args),
                                    total=M*M, desc="Simplifying F-matrix", unit="element"))

            for i, j, simplified_expr in results:
                F_solution[i, j] = simplified_expr

        if verbose:
            print("\nSolution simplified!\n")

        # Save results (with _mu suffix)
        save_results_mu(M, case_name, F_solution, metadata, output_dir)
        write_results_to_md_mu(M, case_name, F_solution, metadata, output_dir)

        if verbose:
            print("="*80)
            print("Computation complete!")
            print("="*80)

        return F_solution, metadata

    # No checkpoint - start from beginning
    if verbose:
        print("="*80)
        print(f"F-Matrix Stationary State (μ-based) - Symbolic Computation")
        print("="*80)
        print(f"\nCase: {case_name.upper()}")
        print(f"Parameters: M={M}, center_prestige={center_prestige}, "
              f"centralized_neologism_creation={centralized_neologism_creation}\n")

    # Define symbolic variables (μ instead of α)
    N, m, mu = symbols('N m mu', real=True, positive=True)
    if verbose:
        print(f"Symbolic variables: N (population), m (coupling), μ (mutation rate)\n")

    # Build W matrix (same as α-based)
    if verbose:
        print("Building weight matrix W...")
    W = build_W_matrix(M, center_prestige, m)
    if verbose:
        print("Weight matrix W:")
        for i in range(M):
            row_str = "  ".join(str(W[i, j]) for j in range(M))
            print(f"  {row_str}")
        print()

    # Build alpha vector (still needed to determine innovation pattern)
    # We use a placeholder 'alpha' symbol just to identify which agents innovate
    alpha_placeholder = symbols('alpha', real=True, positive=True)
    if verbose:
        print("Building innovation parameter vector (to determine pattern)...")
    alpha_vec = build_alpha_vector(M, centralized_neologism_creation, alpha_placeholder)
    if verbose:
        print("Innovation pattern:")
        for i, alpha_i in enumerate(alpha_vec, 1):
            has_innovation = (alpha_i != 0 and alpha_i != sympy.Integer(0))
            print(f"  Agent {i}: {'μ' if has_innovation else '0'} (innovates)" if has_innovation
                  else f"  Agent {i}: 0 (no innovation)")
        print()

    # Compute mutation rates using μ directly
    if verbose:
        print("Computing mutation rates (μ-based)...")
    mu_vec = compute_mutation_rates_mu(alpha_vec, mu)
    if verbose:
        print("Mutation rates:")
        for i, mu_i in enumerate(mu_vec, 1):
            print(f"  μ_{i} = {mu_i}")
        print()

    # Build D matrix
    if verbose:
        print("Building D matrix: D = diag(1-μ_1, 1-μ_2, ..., 1-μ_M)...")
    D = Matrix.diag(*[1 - mu_i for mu_i in mu_vec])

    # Identify symmetries
    if verbose:
        print("Identifying symmetries in F-matrix...")
        print("  Using: F_ij = F_ji (transpose) and F_{c-i,c-j} = F_{c+i,c+j} (mirror)")
    var_map = identify_symmetries(M, center_prestige)

    # Get unique variable names
    unique_vars = sorted(set(var_map.values()))
    if verbose:
        print(f"  Number of unique variables: {len(unique_vars)} (out of {M*M} total)")
        print(f"  Unique variables: {unique_vars}\n")

    # Create symbolic variables for F-matrix elements
    f_vars_dict = {var_name: symbols(var_name, real=True, positive=True)
                   for var_name in unique_vars}

    # Build symbolic F-matrix using variable map
    F_symbolic = sympy.zeros(M, M)
    for i in range(M):
        for j in range(M):
            var_name = var_map[(i, j)]
            F_symbolic[i, j] = f_vars_dict[var_name]

    # Compute G = W D F D W^T
    if verbose:
        print("\n" + "="*80)
        print("PHASE 1: Computing G = W × D × F × D × W^T")
        print("="*80)

    # Determine number of workers
    if n_workers is None:
        n_workers = mp.cpu_count()

    if verbose:
        print(f"Using {n_workers} worker(s)...\n")

    G = sympy.zeros(M, M)

    if n_workers == 1:
        # Sequential processing with progress bar
        positions = [(i, j) for i in range(M) for j in range(M)]
        for i, j in tqdm(positions, desc="Computing G matrix", unit="element"):
            # Compute G[i,j] = sum_k sum_l W[i,k] * D[k,k] * F[k,l] * D[l,l] * W[j,l]
            g_ij = 0
            for k in range(M):
                for l in range(M):
                    g_ij += W[i, k] * D[k, k] * F_symbolic[k, l] * D[l, l] * W[j, l]
            G[i, j] = simplify(g_ij)
    else:
        # Parallel processing (using μ-based worker function)
        # Prepare arguments: need to pass mu_vec for rebuilding D in workers
        g_args = [
            (i, j, M, center_prestige, var_map, unique_vars, mu_vec)
            for i in range(M) for j in range(M)
        ]

        # Process in parallel with progress bar
        with mp.Pool(processes=n_workers) as pool:
            results = list(tqdm(pool.imap(_simplify_G_element, g_args),
                                total=M*M, desc="Computing G matrix", unit="element"))

        # Reconstruct G from results
        for i, j, simplified_g_ij in results:
            G[i, j] = simplified_g_ij

    if verbose:
        print("\nG matrix computed!\n")

    # Build equations: F_ij = G_ij (off-diagonal) or F_ii = 1/N + (1-1/N)*G_ii (diagonal)
    if verbose:
        print("\n" + "="*80)
        print("PHASE 2: Solving stationary equations")
        print("="*80)
        print("Building equations...")
        print("  Off-diagonal: F_ij = G_ij")
        print("  Diagonal: F_ii = 1/N + (1-1/N)×G_ii\n")

    equations = []
    for i in range(M):
        for j in range(M):
            if i == j:
                # Diagonal: F_ii = 1/N + (1-1/N)*G_ii
                eq = Eq(F_symbolic[i, j], 1/N + (1 - 1/N) * G[i, j])
            else:
                # Off-diagonal: F_ij = G_ij
                eq = Eq(F_symbolic[i, j], G[i, j])
            equations.append(eq)

    # Use only unique equations (due to symmetries)
    unique_equations = []
    seen_vars = set()
    for eq in equations:
        # Get the F variable on LHS
        lhs_var = eq.lhs
        var_str = str(lhs_var)
        if var_str not in seen_vars:
            unique_equations.append(eq)
            seen_vars.add(var_str)

    if verbose:
        print(f"Total equations: {len(equations)}")
        print(f"Unique equations (after symmetries): {len(unique_equations)}")
        print(f"Variables: {len(f_vars_dict)}\n")
        print("Solving system of equations...")
        print("(This may take several minutes for large M...)\n")

    # Solve the system
    solution = solve(unique_equations, list(f_vars_dict.values()), dict=True)

    if not solution:
        raise ValueError("No solution found for stationary F-matrix")

    if len(solution) > 1:
        if verbose:
            print(f"Warning: Multiple solutions found ({len(solution)}), using the first one")

    solution = solution[0]

    # Convert solution dict to use variable names as keys (for easier pickling)
    solution_by_var = {var_name: solution[sym] for var_name, sym in f_vars_dict.items()}

    if verbose:
        print("System solved successfully!\n")

    # Prepare metadata for checkpoint
    metadata = {
        'M': M,
        'center_prestige': center_prestige,
        'centralized_neologism_creation': centralized_neologism_creation,
        'case_name': case_name,
        'W': W,
        'alpha_vec': alpha_vec,  # Keep for pattern information
        'mu_vec': mu_vec,
        'symbolic_variables': ['N', 'm', 'mu'],  # Different from α-based
        'timestamp': datetime.now().isoformat(),
        'version': 'mu_based',  # Mark as μ-based version
    }

    # Save checkpoint after solve completes (with _mu suffix)
    if verbose:
        print("Saving checkpoint...")
    _save_checkpoint_mu(M, case_name, solution_by_var, F_symbolic, var_map,
                        unique_vars, f_vars_dict, metadata)
    if verbose:
        print()

    # Build final F-matrix with solutions
    if verbose:
        print("\n" + "="*80)
        print("PHASE 3: Simplifying solution expressions")
        print("="*80)
        print(f"Using {n_workers} worker(s)...\n")

    F_solution = sympy.zeros(M, M)

    if n_workers == 1:
        # Sequential processing with progress bar
        positions = [(i, j) for i in range(M) for j in range(M)]
        for i, j in tqdm(positions, desc="Simplifying F-matrix", unit="element"):
            var_name = var_map[(i, j)]
            F_solution[i, j] = simplify(solution_by_var[var_name])
    else:
        # Parallel processing
        # Prepare arguments for workers
        f_args = [
            (i, j, var_map[(i, j)], solution_by_var, unique_vars)
            for i in range(M) for j in range(M)
        ]

        # Process in parallel with progress bar
        with mp.Pool(processes=n_workers) as pool:
            results = list(tqdm(pool.imap(_simplify_solution_element, f_args),
                                total=M*M, desc="Simplifying F-matrix", unit="element"))

        # Reconstruct F_solution from results
        for i, j, simplified_expr in results:
            F_solution[i, j] = simplified_expr

    if verbose:
        print("\nSolution simplified!\n")

    # Save results (metadata was already prepared before checkpoint save)
    save_results_mu(M, case_name, F_solution, metadata, output_dir)
    write_results_to_md_mu(M, case_name, F_solution, metadata, output_dir)

    if verbose:
        print("="*80)
        print("Computation complete!")
        print("="*80)

    return F_solution, metadata


# ============================================================================
# 3. Output Functions
# ============================================================================

def _get_checkpoint_path(M: int, case_name: str) -> str:
    """
    Get the checkpoint file path for a given M and case.

    Args:
        M: Number of agents
        case_name: Case identifier

    Returns:
        Path to checkpoint file
    """
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoint_dir = os.path.join(script_dir, "checkpoints", f"M{M}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    return os.path.join(checkpoint_dir, f"{case_name}_solved.pkl")


def _save_checkpoint(M: int, case_name: str, solution_by_var: Dict,
                     F_symbolic: Matrix, var_map: Dict, unique_vars: List,
                     f_vars_dict: Dict, metadata: Dict):
    """
    Save checkpoint after solve() completes.

    This allows resumption from the simplification phase if computation is interrupted.

    Args:
        M: Number of agents
        case_name: Case identifier
        solution_by_var: Solution dictionary mapping variable names to expressions
        F_symbolic: Symbolic F-matrix with variable placeholders
        var_map: Symmetry mapping dictionary
        unique_vars: List of unique variable names
        f_vars_dict: Dictionary mapping variable names to symbols
        metadata: Metadata dictionary
    """
    checkpoint_path = _get_checkpoint_path(M, case_name)

    checkpoint_data = {
        'solution_by_var': solution_by_var,
        'F_symbolic': F_symbolic,
        'var_map': var_map,
        'unique_vars': unique_vars,
        'f_vars_dict': f_vars_dict,
        'metadata': metadata,
    }

    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)

    print(f"Checkpoint saved to: {checkpoint_path}")


def _load_checkpoint(M: int, case_name: str) -> Dict:
    """
    Load checkpoint if it exists.

    Args:
        M: Number of agents
        case_name: Case identifier

    Returns:
        Checkpoint data dictionary, or None if checkpoint doesn't exist
    """
    checkpoint_path = _get_checkpoint_path(M, case_name)

    if not os.path.exists(checkpoint_path):
        return None

    with open(checkpoint_path, 'rb') as f:
        checkpoint_data = pickle.load(f)

    print(f"Checkpoint loaded from: {checkpoint_path}")
    print(f"  Resuming from simplification phase...")

    return checkpoint_data


def save_results(M: int, case_name: str, F_matrix: Matrix,
                metadata: Dict, output_dir: str):
    """
    Save computation results to a pickle file.

    Args:
        M: Number of agents
        case_name: Case identifier
        F_matrix: Stationary F-matrix
        metadata: Metadata dictionary
        output_dir: Output directory path
    """
    filename = f"M{M}_{case_name}.pkl"
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)

    results = {
        'metadata': metadata,
        'F_matrix': F_matrix,
    }

    with open(filepath, 'wb') as f:
        pickle.dump(results, f)

    print(f"Results saved to: {filepath}")


# Global cache for loaded results to avoid redundant file I/O
_RESULTS_CACHE = {}


def load_results(filepath: str) -> Dict[str, Any]:
    """
    Load computation results from a pickle file.

    Args:
        filepath: Path to pickle file

    Returns:
        Dictionary containing metadata and F_matrix
    """
    with open(filepath, 'rb') as f:
        results = pickle.load(f)

    print(f"Results loaded from: {filepath}")
    print(f"  M = {results['metadata']['M']}")
    print(f"  Case: {results['metadata']['case_name']}")
    print(f"  Timestamp: {results['metadata']['timestamp']}")

    return results


def load_results_by_case(M: int, case_name: str, output_dir: str = None) -> Dict[str, Any]:
    """
    Load computation results by M and case name.

    Results are cached in memory to avoid redundant file I/O when the same
    file is loaded multiple times within a single process.

    Args:
        M: Number of agents
        case_name: Case identifier ("case1", "case2", "case3", or "case4")
        output_dir: Results directory path

    Returns:
        Dictionary containing computation results
    """
    # Determine output directory
    if output_dir is None:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "results")

    # Create cache key
    cache_key = (M, case_name, output_dir)

    # Check cache first
    if cache_key in _RESULTS_CACHE:
        print(f"Results loaded from cache: M={M}, case={case_name}")
        return _RESULTS_CACHE[cache_key]

    # Load from file if not cached
    filename = f"M{M}_{case_name}.pkl"
    filepath = os.path.join(output_dir, filename)
    results = load_results(filepath)

    # Store in cache
    _RESULTS_CACHE[cache_key] = results

    return results


def clear_results_cache():
    """
    Clear the results cache to free memory.

    This is useful when processing many different cases and memory usage
    becomes a concern.
    """
    global _RESULTS_CACHE
    num_cached = len(_RESULTS_CACHE)
    _RESULTS_CACHE.clear()
    print(f"Cleared {num_cached} cached result(s)")


def write_results_to_md(M: int, case_name: str, F_matrix: Matrix,
                        metadata: Dict, output_dir: str):
    """
    Write computation results to a markdown file.

    Args:
        M: Number of agents
        case_name: Case identifier
        F_matrix: Stationary F-matrix
        metadata: Metadata dictionary
        output_dir: Output directory path
    """
    filename = f"M{M}_{case_name}.md"
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)

    W = metadata['W']
    alpha_vec = metadata['alpha_vec']
    mu_vec = metadata['mu_vec']
    center_prestige = metadata['center_prestige']
    centralized_neologism_creation = metadata['centralized_neologism_creation']

    with open(filepath, 'w', encoding='utf-8') as f:
        # Header
        f.write(f"# F-Matrix Stationary Solution: M={M}, {case_name.upper()}\n\n")

        # Parameters
        f.write("## Parameters\n\n")
        f.write(f"- **Number of agents (M)**: {M}\n")
        f.write(f"- **Center prestige**: {center_prestige}\n")
        f.write(f"- **Centralized neologism creation**: {centralized_neologism_creation}\n\n")

        # Case description
        f.write("## Case Description\n\n")
        if case_name == "case1":
            f.write("**Case 1**: Symmetric bidirectional interaction + Uniform innovation\n")
            f.write("- All agents interact symmetrically with neighbors\n")
            f.write("- All agents create innovations equally (α_i = α for all i)\n\n")
        elif case_name == "case2":
            f.write("**Case 2**: Center-outward asymmetric interaction + Uniform innovation\n")
            f.write("- Information flows from center to periphery\n")
            f.write("- All agents create innovations equally (α_i = α for all i)\n\n")
        elif case_name == "case3":
            f.write("**Case 3**: Symmetric bidirectional interaction + Center-only innovation\n")
            f.write("- All agents interact symmetrically with neighbors\n")
            f.write("- Only center agent creates innovations (α_c = α, α_i = 0 for i ≠ c)\n\n")
        else:  # case4
            f.write("**Case 4**: Center-outward asymmetric interaction + Center-only innovation\n")
            f.write("- Information flows from center to periphery\n")
            f.write("- Only center agent creates innovations (α_c = α, α_i = 0 for i ≠ c)\n\n")

        # Model equations
        f.write("## Model Equations\n\n")
        f.write("F-matrix update equations (stationary state):\n\n")
        f.write("For $i \\neq j$:\n")
        f.write("$$F_{ij} = \\sum_{k}\\sum_{l}W_{ik}W_{jl}(1-\\mu_k)(1-\\mu_l)F_{kl}$$\n\n")
        f.write("For $i = j$:\n")
        f.write("$$F_{ii} = \\frac{1}{N}+\\left(1-\\frac{1}{N}\\right)\\sum_{k}\\sum_{l}W_{ik}W_{il}(1-\\mu_k)(1-\\mu_l)F_{kl}$$\n\n")

        # Symbolic variables
        f.write("## Symbolic Variables\n\n")
        f.write("- **N**: Population size (N > 0)\n")
        f.write("- **m**: Coupling strength parameter (0 ≤ m ≤ 1)\n")
        f.write("- **α** (alpha): Innovation parameter (α > 0)\n\n")

        # Weight matrix
        f.write("## Weight Matrix W\n\n")
        f.write("$$\n")
        f.write("W = \\begin{bmatrix}\n")
        for i in range(M):
            row_elements = [latex(W[i, j]) for j in range(M)]
            row_str = " & ".join(row_elements)
            if i < M - 1:
                f.write(f"{row_str} \\\\\n")
            else:
                f.write(f"{row_str}\n")
        f.write("\\end{bmatrix}\n")
        f.write("$$\n\n")

        # Alpha and mu vectors
        f.write("## Innovation Parameters\n\n")
        f.write("### Alpha vector (α_i)\n\n")
        for i, alpha_i in enumerate(alpha_vec, 1):
            f.write(f"- $\\alpha_{{{i}}} = {latex(alpha_i)}$\n")
        f.write("\n")

        f.write("### Mutation rates\n\n")
        f.write("$$\\mu_i = \\frac{\\alpha_i}{N + \\alpha_i}$$\n\n")
        for i, mu_i in enumerate(mu_vec, 1):
            f.write(f"- $\\mu_{{{i}}} = {latex(mu_i)}$\n")
        f.write("\n")

        # F-matrix solution
        f.write("## F-Matrix (Stationary Solution)\n\n")
        f.write("$$\n")
        f.write("F = \\begin{bmatrix}\n")
        for i in range(M):
            row_elements = [latex(F_matrix[i, j]) for j in range(M)]
            row_str = " & ".join(row_elements)
            if i < M - 1:
                f.write(f"{row_str} \\\\\n")
            else:
                f.write(f"{row_str}\n")
        f.write("\\end{bmatrix}\n")
        f.write("$$\n\n")

        # Individual elements
        f.write("## F-Matrix Elements\n\n")
        for i in range(M):
            for j in range(M):
                f.write(f"$$F_{{{i+1},{j+1}}} = {latex(F_matrix[i, j])}$$\n\n")

        # Nei's Standard Distance Matrix
        f.write("## Nei's Standard Distance Matrix (Symbolic)\n\n")
        f.write("Nei's standard genetic distance formula:\n\n")
        f.write("$$D_{ij} = -\\ln\\left(\\frac{F_{ij}}{\\sqrt{F_{ii} \\cdot F_{jj}}}\\right)$$\n\n")

        # Compute Nei's distance matrix
        D_matrix = sympy.zeros(M, M)
        for i in range(M):
            for j in range(M):
                if i == j:
                    D_matrix[i, j] = sympy.Integer(0)
                else:
                    # D[i,j] = -ln(F[i,j] / sqrt(F[i,i] * F[j,j]))
                    D_matrix[i, j] = -sympy.ln(F_matrix[i, j] / sympy.sqrt(F_matrix[i, i] * F_matrix[j, j]))

        # Write distance matrix in LaTeX format
        f.write("$$\n")
        f.write("D = \\begin{bmatrix}\n")
        for i in range(M):
            row_elements = [latex(D_matrix[i, j]) for j in range(M)]
            row_str = " & ".join(row_elements)
            if i < M - 1:
                f.write(f"{row_str} \\\\\n")
            else:
                f.write(f"{row_str}\n")
        f.write("\\end{bmatrix}\n")
        f.write("$$\n\n")

        # Distance Differences for Concentric Analysis
        center = M // 2
        f.write("## Distance Differences for Concentric Analysis\n\n")
        f.write(f"For concentric distribution detection, we compute the difference between:\n")
        f.write(f"- Distance from left-side agent i (i < {center}) to center agent ({center})\n")
        f.write(f"- Distance from left-side agent i to right-side agent j (j > {center})\n\n")
        f.write(f"If $D_{{i,{center}}} - D_{{i,j}} < 0$, agent i is closer to the opposite-side agent j than to the center, indicating a concentric pattern.\n\n")

        for i in range(center):
            f.write(f"### Agent {i} (left side)\n\n")
            for j in range(center + 1, M):
                diff = D_matrix[i, center] - D_matrix[i, j]
                # Combine logarithms into a single log expression
                diff = logcombine(diff, force=True)
                diff = simplify(diff)
                f.write(f"$$D_{{{i},{center}}} - D_{{{i},{j}}} = {latex(diff)}$$\n\n")

        # Distance Differences in terms of mu
        f.write("## Distance Differences (in terms of $\\mu$)\n\n")
        f.write("Substituting $\\alpha = \\frac{N\\mu}{1-\\mu}$:\n\n")
        
        # Define mu symbol
        mu_sym = sympy.symbols('mu', real=True, positive=True)
        # alpha = N * mu / (1 - mu)
        alpha_sym = sympy.symbols('alpha', real=True, positive=True)
        N_sym = sympy.symbols('N', real=True, positive=True)
        alpha_sub = N_sym * mu_sym / (1 - mu_sym)
        
        for i in range(center):
            f.write(f"### Agent {i} (left side)\n\n")
            for j in range(center + 1, M):
                diff = D_matrix[i, center] - D_matrix[i, j]
                diff = logcombine(diff, force=True)
                diff = simplify(diff)
                
                # Substitute alpha with mu expression
                diff_mu = diff.subs(alpha_sym, alpha_sub)
                diff_mu = simplify(diff_mu)
                
                f.write(f"$$D_{{{i},{center}}} - D_{{{i},{j}}} = {latex(diff_mu)}$$\n\n")

    print(f"Results written to: {filepath}")


# ============================================================================
# 3b. Output Functions for μ-based Version
# ============================================================================

def _get_checkpoint_path_mu(M: int, case_name: str) -> str:
    """
    Get the checkpoint file path for a given M and case (μ-based version).

    Args:
        M: Number of agents
        case_name: Case identifier

    Returns:
        Path to checkpoint file (with _mu suffix)
    """
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoint_dir = os.path.join(script_dir, "checkpoints", f"M{M}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    return os.path.join(checkpoint_dir, f"{case_name}_solved_mu.pkl")


def _save_checkpoint_mu(M: int, case_name: str, solution_by_var: Dict,
                        F_symbolic: Matrix, var_map: Dict, unique_vars: List,
                        f_vars_dict: Dict, metadata: Dict):
    """
    Save checkpoint after solve() completes (μ-based version).

    This allows resumption from the simplification phase if computation is interrupted.

    Args:
        M: Number of agents
        case_name: Case identifier
        solution_by_var: Solution dictionary mapping variable names to expressions
        F_symbolic: Symbolic F-matrix with variable placeholders
        var_map: Symmetry mapping dictionary
        unique_vars: List of unique variable names
        f_vars_dict: Dictionary mapping variable names to symbols
        metadata: Metadata dictionary
    """
    checkpoint_path = _get_checkpoint_path_mu(M, case_name)

    checkpoint_data = {
        'solution_by_var': solution_by_var,
        'F_symbolic': F_symbolic,
        'var_map': var_map,
        'unique_vars': unique_vars,
        'f_vars_dict': f_vars_dict,
        'metadata': metadata,
    }

    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)

    print(f"Checkpoint saved to: {checkpoint_path}")


def _load_checkpoint_mu(M: int, case_name: str) -> Dict:
    """
    Load checkpoint if it exists (μ-based version).

    Args:
        M: Number of agents
        case_name: Case identifier

    Returns:
        Checkpoint data dictionary, or None if checkpoint doesn't exist
    """
    checkpoint_path = _get_checkpoint_path_mu(M, case_name)

    if not os.path.exists(checkpoint_path):
        return None

    with open(checkpoint_path, 'rb') as f:
        checkpoint_data = pickle.load(f)

    print(f"Checkpoint loaded from: {checkpoint_path}")
    print(f"  Resuming from simplification phase...")

    return checkpoint_data


def save_results_mu(M: int, case_name: str, F_matrix: Matrix,
                    metadata: Dict, output_dir: str):
    """
    Save computation results to a pickle file (μ-based version).

    Args:
        M: Number of agents
        case_name: Case identifier
        F_matrix: Stationary F-matrix
        metadata: Metadata dictionary
        output_dir: Output directory path
    """
    filename = f"M{M}_{case_name}_mu.pkl"
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)

    results = {
        'metadata': metadata,
        'F_matrix': F_matrix,
    }

    with open(filepath, 'wb') as f:
        pickle.dump(results, f)

    print(f"Results saved to: {filepath}")


# Global cache for μ-based results (separate from α-based cache)
_RESULTS_CACHE_MU = {}


def load_results_by_case_mu(M: int, case_name: str, output_dir: str = None) -> Dict[str, Any]:
    """
    Load computation results by M and case name (μ-based version).

    Results are cached in memory (separate cache from α-based) to avoid redundant
    file I/O when the same file is loaded multiple times within a single process.

    Args:
        M: Number of agents
        case_name: Case identifier ("case1", "case2", "case3", or "case4")
        output_dir: Results directory path

    Returns:
        Dictionary containing computation results
    """
    # Determine output directory
    if output_dir is None:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "results")

    # Create cache key (separate from α-based cache)
    cache_key = (M, case_name, output_dir, 'mu')

    # Check cache first
    if cache_key in _RESULTS_CACHE_MU:
        print(f"μ-based results loaded from cache: M={M}, case={case_name}")
        return _RESULTS_CACHE_MU[cache_key]

    # Load from file if not cached
    filename = f"M{M}_{case_name}_mu.pkl"
    filepath = os.path.join(output_dir, filename)
    results = load_results(filepath)

    # Store in cache
    _RESULTS_CACHE_MU[cache_key] = results

    return results


def clear_results_cache_mu():
    """
    Clear the μ-based results cache to free memory.

    This is useful when processing many different cases and memory usage
    becomes a concern.
    """
    global _RESULTS_CACHE_MU
    num_cached = len(_RESULTS_CACHE_MU)
    _RESULTS_CACHE_MU.clear()
    print(f"Cleared {num_cached} cached μ-based result(s)")


def write_results_to_md_mu(M: int, case_name: str, F_matrix: Matrix,
                            metadata: Dict, output_dir: str):
    """
    Write computation results to a markdown file (μ-based version).

    Args:
        M: Number of agents
        case_name: Case identifier
        F_matrix: Stationary F-matrix
        metadata: Metadata dictionary
        output_dir: Output directory path
    """
    filename = f"M{M}_{case_name}_mu.md"
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)

    W = metadata['W']
    alpha_vec = metadata['alpha_vec']
    mu_vec = metadata['mu_vec']
    center_prestige = metadata['center_prestige']
    centralized_neologism_creation = metadata['centralized_neologism_creation']

    with open(filepath, 'w', encoding='utf-8') as f:
        # Header (mark as μ-based)
        f.write(f"# F-Matrix Stationary Solution (μ-based): M={M}, {case_name.upper()}\n\n")

        # Parameters
        f.write("## Parameters\n\n")
        f.write(f"- **Number of agents (M)**: {M}\n")
        f.write(f"- **Center prestige**: {center_prestige}\n")
        f.write(f"- **Centralized neologism creation**: {centralized_neologism_creation}\n")
        f.write(f"- **Computation mode**: μ-based (mutation rate as base variable)\n\n")

        # Case description
        f.write("## Case Description\n\n")
        if case_name == "case1":
            f.write("**Case 1**: Symmetric bidirectional interaction + Uniform innovation\n")
            f.write("- All agents interact symmetrically with neighbors\n")
            f.write("- All agents create innovations equally (μ_i = μ for all i)\n\n")
        elif case_name == "case2":
            f.write("**Case 2**: Center-outward asymmetric interaction + Uniform innovation\n")
            f.write("- Information flows from center to periphery\n")
            f.write("- All agents create innovations equally (μ_i = μ for all i)\n\n")
        elif case_name == "case3":
            f.write("**Case 3**: Symmetric bidirectional interaction + Center-only innovation\n")
            f.write("- All agents interact symmetrically with neighbors\n")
            f.write("- Only center agent creates innovations (μ_c = μ, μ_i = 0 for i ≠ c)\n\n")
        else:  # case4
            f.write("**Case 4**: Center-outward asymmetric interaction + Center-only innovation\n")
            f.write("- Information flows from center to periphery\n")
            f.write("- Only center agent creates innovations (μ_c = μ, μ_i = 0 for i ≠ c)\n\n")

        # Model equations
        f.write("## Model Equations\n\n")
        f.write("F-matrix update equations (stationary state):\n\n")
        f.write("For $i \\neq j$:\n")
        f.write("$$F_{ij} = \\sum_{k}\\sum_{l}W_{ik}W_{jl}(1-\\mu_k)(1-\\mu_l)F_{kl}$$\n\n")
        f.write("For $i = j$:\n")
        f.write("$$F_{ii} = \\frac{1}{N}+\\left(1-\\frac{1}{N}\\right)\\sum_{k}\\sum_{l}W_{ik}W_{il}(1-\\mu_k)(1-\\mu_l)F_{kl}$$\n\n")

        # Symbolic variables (μ instead of α)
        f.write("## Symbolic Variables\n\n")
        f.write("- $N$: Population size per agent\n")
        f.write("- $m$: Coupling strength (migration/copying weight)\n")
        f.write("- $\\mu$: Mutation rate (base symbolic variable)\n\n")

        # Parameter Relationships
        f.write("## Parameter Relationships\n\n")
        f.write("The relationship between innovation parameter $\\alpha$ and mutation rate $\\mu$ is:\n")
        f.write("$$\\mu = \\frac{\\alpha}{N + \\alpha} \\quad \\Leftrightarrow \\quad \\alpha = \\frac{N\\mu}{1-\\mu}$$\n\n")
        f.write("In this μ-based computation, μ is used directly as the symbolic variable,\n")
        f.write("resulting in simpler symbolic expressions compared to the α-based version.\n\n")

        # Weight matrix W
        f.write("## Weight Matrix W\n\n")
        f.write("$$\n")
        f.write("W = \\begin{bmatrix}\n")
        for i in range(M):
            row_elements = [latex(W[i, j]) for j in range(M)]
            row_str = " & ".join(row_elements)
            if i < M - 1:
                f.write(f"{row_str} \\\\\n")
            else:
                f.write(f"{row_str}\n")
        f.write("\\end{bmatrix}\n")
        f.write("$$\n\n")

        # Mutation rates
        f.write("## Mutation Rates\n\n")
        for i, mu_i in enumerate(mu_vec, 1):
            f.write(f"- $\\mu_{i} = {latex(mu_i)}$\n")
        f.write("\n")

        # F-matrix solution
        f.write("## F-Matrix Solution\n\n")
        f.write("$$\n")
        f.write("F = \\begin{bmatrix}\n")
        for i in range(M):
            row_elements = [latex(F_matrix[i, j]) for j in range(M)]
            row_str = " & ".join(row_elements)
            if i < M - 1:
                f.write(f"{row_str} \\\\\n")
            else:
                f.write(f"{row_str}\n")
        f.write("\\end{bmatrix}\n")
        f.write("$$\n\n")

        # Individual elements
        f.write("## F-Matrix Elements\n\n")
        for i in range(M):
            for j in range(M):
                f.write(f"$$F_{{{i+1},{j+1}}} = {latex(F_matrix[i, j])}$$\n\n")

        # Nei's Standard Distance Matrix
        f.write("## Nei's Standard Distance Matrix (Symbolic)\n\n")
        f.write("Nei's standard genetic distance formula:\n\n")
        f.write("$$D_{ij} = -\\ln\\left(\\frac{F_{ij}}{\\sqrt{F_{ii} \\cdot F_{jj}}}\\right)$$\n\n")

        # Compute Nei's distance matrix
        D_matrix = sympy.zeros(M, M)
        for i in range(M):
            for j in range(M):
                if i == j:
                    D_matrix[i, j] = sympy.Integer(0)
                else:
                    D_matrix[i, j] = -sympy.ln(F_matrix[i, j] / sympy.sqrt(F_matrix[i, i] * F_matrix[j, j]))

        # Write distance matrix in LaTeX format
        f.write("$$\n")
        f.write("D = \\begin{bmatrix}\n")
        for i in range(M):
            row_elements = [latex(D_matrix[i, j]) for j in range(M)]
            row_str = " & ".join(row_elements)
            if i < M - 1:
                f.write(f"{row_str} \\\\\n")
            else:
                f.write(f"{row_str}\n")
        f.write("\\end{bmatrix}\n")
        f.write("$$\n\n")

        # Distance Differences for Concentric Analysis
        center = M // 2
        f.write("## Distance Differences for Concentric Analysis\n\n")
        f.write(f"For concentric distribution detection, we compute the difference between:\n")
        f.write(f"- Distance from left-side agent i (i < {center}) to center agent ({center})\n")
        f.write(f"- Distance from left-side agent i to right-side agent j (j > {center})\n\n")
        f.write(f"If $D_{{i,{center}}} - D_{{i,j}} < 0$, agent i is closer to the opposite-side agent j than to the center, indicating a concentric pattern.\n\n")

        for i in range(center):
            f.write(f"### Agent {i} (left side)\n\n")
            for j in range(center + 1, M):
                diff = D_matrix[i, center] - D_matrix[i, j]
                diff = logcombine(diff, force=True)
                diff = simplify(diff)
                f.write(f"$$D_{{{i},{center}}} - D_{{{i},{j}}} = {latex(diff)}$$\n\n")

        # Metadata
        f.write("## Computation Metadata\n\n")
        f.write(f"- **Timestamp**: {metadata['timestamp']}\n")
        f.write(f"- **Version**: μ-based symbolic computation\n")
        f.write(f"- **Symbolic variables**: {', '.join(metadata['symbolic_variables'])}\n\n")

    print(f"Results written to: {filepath}")


def append_distance_diff_srepr_to_md(M: int, case_name: str, output_dir: str = None):
    """
    Compute distance differences and append them as srepr format to the .md file.

    This function loads the F-matrix, computes distance differences D[i, center] - D[i, j],
    and appends them to the existing .md file in sympy srepr format.

    Args:
        M: Number of agents
        case_name: Case identifier
        output_dir: Output directory path (default: IBD_analysis/results)
    """
    # Set default output directory
    if output_dir is None:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "results")

    # Load existing F-matrix results
    results = load_results_by_case(M, case_name, output_dir)
    F_matrix = results['F_matrix']

    print(f"\nComputing distance differences (srepr format) for M={M}, {case_name}...")

    # Compute Nei's distance matrix
    print("  Computing Nei's distance matrix D...")
    D_matrix = sympy.zeros(M, M)
    for i in range(M):
        for j in range(M):
            if i == j:
                D_matrix[i, j] = sympy.Integer(0)
            else:
                # D[i,j] = -ln(F[i,j] / sqrt(F[i,i] * F[j,j]))
                D_matrix[i, j] = -sympy.ln(F_matrix[i, j] / sympy.sqrt(F_matrix[i, i] * F_matrix[j, j]))

    # Compute distance differences for concentric analysis
    print("  Computing distance differences D[i, center] - D[i, j]...")
    center = M // 2
    distance_diff = {}
    for i in range(center):
        for j in range(center + 1, M):
            diff = D_matrix[i, center] - D_matrix[i, j]
            # Combine logarithms into a single log expression
            diff = logcombine(diff, force=True)
            diff = simplify(diff)
            distance_diff[(i, center, j)] = diff

    # Append to existing .md file
    md_filename = f"M{M}_{case_name}.md"
    md_filepath = os.path.join(output_dir, md_filename)

    if not os.path.exists(md_filepath):
        print(f"  Warning: MD file not found: {md_filepath}")
        print(f"  Skipping append.")
        return

    with open(md_filepath, 'a', encoding='utf-8') as f:
        f.write("\n## Distance Differences (Sympy srepr format)\n\n")
        f.write("The distance differences can be loaded back into sympy using `sympify(srepr_string)`.\n\n")
        f.write("```python\n")
        f.write("import sympy\n")
        f.write("from sympy import sympify\n\n")
        f.write("# Distance differences D[i, center] - D[i, j]\n")
        f.write("distance_diff = {\n")

        for (i, c, j), diff_expr in distance_diff.items():
            srepr_str = sympy.srepr(diff_expr)
            f.write(f"    ({i}, {c}, {j}): sympify('{srepr_str}'),\n")

        f.write("}\n")
        f.write("```\n\n")

        # Also write human-readable simplified form
        f.write("### Simplified forms\n\n")
        for (i, c, j), diff_expr in distance_diff.items():
            f.write(f"**D[{i},{c}] - D[{i},{j}]:**\n\n")
            f.write(f"```python\n")
            f.write(f"{str(diff_expr)}\n")
            f.write(f"```\n\n")

    print(f"  Distance differences (srepr format) appended to: {md_filepath}")


# ============================================================================
# 4. Main Function
# ============================================================================

def main():
    """
    Main function to compute F-matrix for all cases and multiple M values.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Compute F-matrix stationary solutions')
    parser.add_argument('--M', type=int, nargs='+', default=[3],
                       help='Agent counts to compute (must be odd), e.g., --M 3 5 7')
    parser.add_argument('--cases', type=str, nargs='+',
                       default=['case1', 'case2', 'case3', 'case4'],
                       help='Cases to compute, e.g., --cases case1 case2')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory (default: IBD_analysis/results)')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count, use 1 for sequential)')
    parser.add_argument('--use-mu', action='store_true',
                       help='Use μ as base symbolic variable instead of α (results in simpler expressions)')

    args = parser.parse_args()

    # Map case names to boolean flags
    case_configs = {
        'case1': (False, False),  # (center_prestige, centralized_neologism_creation)
        'case2': (True, False),
        'case3': (False, True),
        'case4': (True, True),
    }

    for M in args.M:
        if M % 2 == 0:
            print(f"Warning: M={M} is even, skipping (M must be odd)")
            continue

        for case_name in args.cases:
            if case_name not in case_configs:
                print(f"Warning: Unknown case '{case_name}', skipping")
                continue

            center_prestige, centralized_neologism_creation = case_configs[case_name]

            print(f"\n{'='*80}")
            mode_str = "(μ-based)" if args.use_mu else "(α-based)"
            print(f"Computing M={M}, {case_name} {mode_str}")
            print(f"{'='*80}\n")

            try:
                if args.use_mu:
                    # Use μ-based symbolic computation
                    compute_f_matrix_stationary_mu(
                        M=M,
                        center_prestige=center_prestige,
                        centralized_neologism_creation=centralized_neologism_creation,
                        output_dir=args.output_dir,
                        verbose=True,
                        n_workers=args.workers
                    )
                else:
                    # Use α-based symbolic computation (default)
                    compute_f_matrix_stationary(
                        M=M,
                        center_prestige=center_prestige,
                        centralized_neologism_creation=centralized_neologism_creation,
                        output_dir=args.output_dir,
                        verbose=True,
                        n_workers=args.workers
                    )
            except Exception as e:
                print(f"\nError computing M={M}, {case_name}:")
                print(f"  {type(e).__name__}: {e}")
                print("Continuing with next case...\n")
                continue


if __name__ == "__main__":
    main()
