"""
Parameter space analysis for concentric distribution.

Sweep through parameter space using exponential scales to identify
regions where concentric distributions occur.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
import sys
from itertools import product
from tqdm import tqdm
import argparse
import multiprocessing as mp
from functools import partial

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.concentric_analysis import analyze_concentric_for_parameters
from IBD_analysis.src.f_matrix_cache import FMatrixCache, f_matrix_to_columns, columns_to_f_matrix
from IBD_analysis.src.distance_metrics import compute_f_distance
from IBD_analysis.src.concentric_analysis import is_concentric_distribution


def print_f_matrix(F, N, m, alpha, M, case, label="F-matrix"):
    """
    Pretty-print F-matrix with parameter context for debugging.

    Args:
        F: F-matrix (MxM numpy array)
        N: Population size
        m: Coupling strength
        alpha: Innovation rate
        M: Number of agents
        case: Case name (e.g., 'case1')
        label: Label for the output (default: "F-matrix")
    """
    print(f"\n{'='*70}")
    print(f"{label} ({M}x{M}): {case}")
    print(f"  Parameters: N={N}, m={m:.6g}, α={alpha:.6g}")
    print(f"  Diagonal elements:   {np.diag(F)}")
    print(f"  Off-diagonal mean:   {np.mean(F[~np.eye(M, dtype=bool)]):.6f}")
    print(f"  Min/Max:             {np.min(F):.6f} / {np.max(F):.6f}")
    print(f"  Full matrix:")

    # Set print options for clean output
    with np.printoptions(precision=6, suppress=True, linewidth=100):
        for i, row in enumerate(F):
            print(f"    [{i}] {row}")

    print('='*70)


def print_distance_matrix(distance_matrix, N, m, alpha, M, case, method, is_concentric, label="Distance matrix"):
    """
    Pretty-print distance matrix with parameter context for debugging.

    Args:
        distance_matrix: Distance matrix (MxM numpy array)
        N: Population size
        m: Coupling strength
        alpha: Innovation rate
        M: Number of agents
        case: Case name (e.g., 'case1')
        method: Distance method (e.g., 'nei', 'gst', '1-F')
        is_concentric: Boolean indicating if distribution is concentric
        label: Label for the output (default: "Distance matrix")
    """
    print(f"\n{'='*70}")
    print(f"{label} ({M}x{M}): {case}, method={method}")
    print(f"  Parameters: N={N}, m={m:.6g}, α={alpha:.6g}")
    print(f"  Is concentric: {is_concentric}")
    print(f"  Diagonal elements:   {np.diag(distance_matrix)}")
    print(f"  Off-diagonal mean:   {np.mean(distance_matrix[~np.eye(M, dtype=bool)]):.6f}")
    print(f"  Min/Max:             {np.min(distance_matrix):.6f} / {np.max(distance_matrix):.6f}")
    print(f"  Full matrix:")

    # Set print options for clean output
    with np.printoptions(precision=6, suppress=True, linewidth=100):
        for i, row in enumerate(distance_matrix):
            print(f"    [{i}] {row}")

    print('='*70)


def generate_exponential_values(base, powers):
    """
    Generate values as base^power for each power.

    Args:
        base: Base value (e.g., 2)
        powers: Iterable of power values

    Returns:
        list: [base^p for p in powers]

    Examples:
        >>> generate_exponential_values(2, range(0, 5))
        [1, 2, 4, 8, 16]
        >>> generate_exponential_values(2, range(-3, 0))
        [0.125, 0.25, 0.5]
    """
    return [base ** p for p in powers]


def process_single_parameter_combination(args_tuple, cached_f_matrix=None, print_F=False, print_metrics=False, use_mu_symbolic=False):
    """
    Wrapper function for parallel processing of a single parameter combination.

    Args:
        args_tuple: (N, m, alpha, M, case, method, case_configs)
        cached_f_matrix: Pre-loaded F-matrix from cache (if available)
        print_F: Whether to print F-matrix for debugging (default: False)
        print_metrics: Whether to print distance matrix for debugging (default: False)
        use_mu_symbolic: Whether to use μ-based symbolic solutions (default: False)

    Returns:
        dict: Result dictionary with F-matrix and metrics, or None if failed
    """
    N, m, alpha, M, case, method, case_configs = args_tuple

    try:
        # Get F-matrix (from cache or compute)
        if cached_f_matrix is not None:
            F_mat = cached_f_matrix
        else:
            center_prestige, centralized_neologism_creation = case_configs[case]
            result = analyze_concentric_for_parameters(
                N, m, alpha, M,
                center_prestige, centralized_neologism_creation,
                distance_method=method,
                use_symbolic=True,  # Always use symbolic
                use_mu_symbolic=use_mu_symbolic,  # Use μ-based if requested
                verbose=False
            )
            F_mat = result['F_matrix']

        # Print F-matrix if requested (for debugging)
        if print_F:
            print_f_matrix(F_mat, N, m, alpha, M, case)

        # Compute distance and concentric judgment (always fresh)
        distance_matrix = compute_f_distance(F_mat, method=method)
        is_concentric = is_concentric_distribution(distance_matrix)

        # Print distance matrix if requested (for debugging)
        if print_metrics:
            print_distance_matrix(distance_matrix, N, m, alpha, M, case, method, is_concentric)

        # Build result with F-matrix
        result_dict = {
            'N': N,
            'm': m,
            'alpha': alpha,
            'M': M,
            'case': case,
            'distance_method': method,
            'is_concentric': is_concentric,
            # Store full F-matrix
            **f_matrix_to_columns(F_mat, M),
            # Store some F-matrix statistics
            'F_diag_mean': np.mean(np.diag(F_mat)),
            'F_offdiag_mean': np.mean(F_mat[~np.eye(M, dtype=bool)]),
            'F_min': np.min(F_mat),
            'F_max': np.max(F_mat),
        }

        return result_dict

    except Exception as e:
        print(f"Error processing N={N}, m={m}, alpha={alpha}, M={M}, {case}, {method}: {e}")
        return None


def parameter_sweep_concentric(
    # N parameters (population size)
    N_base=2**0.25,
    N_powers=range(5, 11),  # [2^5, ..., 2^10] = [32, ..., 1024]

    # m parameters (coupling strength)
    m_base=2**0.25,
    m_powers=range(-10, 0),  # [2^-10, ..., 2^-1] = [~0.001, ..., 0.5]

    # alpha parameters (innovation rate)
    alpha_base=2**0.25,
    alpha_powers=range(-15, -5),  # [2^-15, ..., 2^-6]

    # alpha_per_data parameters (alternative to alpha parameters)
    use_alpha_per_data=False,
    alpha_per_data_base=2**0.25,
    alpha_per_data_powers=None,

    # mu parameters (alternative to alpha parameters)
    use_mu=False,
    mu_base=2**0.25,
    mu_powers=None,

    # Model parameters
    M_values=[3],  # Support general M, but default to 3
    cases=['case1', 'case2', 'case3', 'case4'],
    distance_methods=['nei', '1-F'],

    # Computation settings
    precompute_symbolic=False,
    use_cache=False,
    use_mu_symbolic=False,  # Use μ-based symbolic solutions (faster evaluation)
    cache_dir='IBD_analysis/results/f_matrix_cache',
    verbose=False,
    print_F=False,
    print_metrics=False,
    n_workers=None,

    # Output
    output_dir='IBD_analysis/results/concentric_analysis'
):
    """
    Sweep parameter space with exponential scaling.

    Args:
        N_base, N_powers: N = N_base^power for power in N_powers
        m_base, m_powers: m = m_base^power for power in m_powers
        alpha_base, alpha_powers: alpha = alpha_base^power for power in alpha_powers
        use_alpha_per_data: If True, use alpha_per_data mode (alpha = alpha_per_data * N)
        alpha_per_data_base, alpha_per_data_powers: alpha_per_data = alpha_per_data_base^power (only if use_alpha_per_data=True)
        use_mu: If True, use mu mode (alpha = N * mu / (1 - mu))
        mu_base, mu_powers: mu = mu_base^power (only if use_mu=True)
        M_values: List of M values to test
        cases: List of case names
        distance_methods: List of distance metrics
        precompute_symbolic: Compute and save symbolic solutions before sweep
        use_cache: Use F-matrix cache to avoid recomputation
        cache_dir: Directory for F-matrix cache
        verbose: Print detailed progress
        print_F: Print all F-matrices for debugging (default: False)
        print_metrics: Print all distance matrices for debugging (default: False)
        n_workers: Number of parallel workers (default: CPU count)
        output_dir: Output directory for results

    Returns:
        DataFrame with results
    """
    """
    Sweep parameter space with exponential scaling.

    Args:
        N_base, N_powers: N = N_base^power for power in N_powers
        m_base, m_powers: m = m_base^power for power in m_powers
        alpha_base, alpha_powers: alpha = alpha_base^power for power in alpha_powers
        use_alpha_per_data: If True, use alpha_per_data mode (alpha = alpha_per_data * N)
        alpha_per_data_base, alpha_per_data_powers: alpha_per_data = alpha_per_data_base^power (only if use_alpha_per_data=True)
        M_values: List of M values to test
        cases: List of case names
        distance_methods: List of distance metrics
        precompute_symbolic: Compute and save symbolic solutions before sweep
        use_cache: Use F-matrix cache to avoid recomputation
        cache_dir: Directory for F-matrix cache
        verbose: Print detailed progress
        print_F: Print all F-matrices for debugging (default: False)
        print_metrics: Print all distance matrices for debugging (default: False)
        n_workers: Number of parallel workers (default: CPU count)
        output_dir: Output directory for results

    Returns:
        DataFrame with results

    Examples:
        >>> # Test small parameter space
        >>> df = parameter_sweep_concentric(
        ...     N_powers=range(5, 7),      # [32, 64]
        ...     m_powers=range(-5, -3),    # [0.03125, 0.0625]
        ...     alpha_powers=range(-10, -8), # [~0.001, ~0.002]
        ...     M_values=[3],
        ...     cases=['case1'],
        ...     use_cache=True
        ... )
    """
    # Generate parameter values
    N_values = generate_exponential_values(N_base, N_powers)
    m_values = generate_exponential_values(m_base, m_powers)

    if use_alpha_per_data:
        # Generate alpha_per_data values and store them
        # alpha will be computed as alpha = alpha_per_data * N for each (N, alpha_per_data) pair
        alpha_per_data_values = generate_exponential_values(alpha_per_data_base, alpha_per_data_powers)
        alpha_values = None  # Not directly used in this mode
        mu_values = None
    elif use_mu:
        # Generate mu values and store them
        # alpha will be computed as alpha = N * mu / (1 - mu) for each (N, mu) pair
        mu_values = generate_exponential_values(mu_base, mu_powers)
        alpha_values = None
        alpha_per_data_values = None
    else:
        alpha_values = generate_exponential_values(alpha_base, alpha_powers)
        alpha_per_data_values = None
        mu_values = None

    if verbose:
        print(f"Parameter ranges:")
        print(f"  N: {len(N_values)} values from {min(N_values):.6g} to {max(N_values):.6g}")
        print(f"  m: {len(m_values)} values from {min(m_values):.6g} to {max(m_values):.6g}")
        if use_alpha_per_data:
            print(f"  α/N (alpha_per_data): {len(alpha_per_data_values)} values from {min(alpha_per_data_values):.6g} to {max(alpha_per_data_values):.6g}")
            print(f"  α will be computed as α = (α/N) × N for each combination")
        elif use_mu:
            print(f"  μ (mutation rate): {len(mu_values)} values from {min(mu_values):.6g} to {max(mu_values):.6g}")
            print(f"  α will be computed as α = N × μ / (1 - μ) for each combination")
        else:
            print(f"  α: {len(alpha_values)} values from {min(alpha_values):.6g} to {max(alpha_values):.6g}")
        print(f"  M: {M_values}")
        print(f"  Cases: {cases}")
        print(f"  Distance methods: {distance_methods}")

    # Precompute symbolic solutions if requested
    if precompute_symbolic:
        mode_str = "(μ-based)" if use_mu_symbolic else "(α-based)"
        print("\n" + "="*60)
        print(f"Precomputing symbolic solutions {mode_str}")
        print("="*60)

        if use_mu_symbolic:
            from src.f_matrix_symbolic import compute_f_matrix_stationary_mu, save_results_mu, get_case_name
        else:
            from src.f_matrix_symbolic import compute_f_matrix_stationary, save_results, get_case_name

        # Check which symbolic solutions need to be computed
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

        for M in M_values:
            for case in cases:
                # File name depends on mode
                suffix = "_mu" if use_mu_symbolic else ""
                result_file = os.path.join(results_dir, f"M{M}_{case}{suffix}.pkl")

                if os.path.exists(result_file):
                    print(f"✓ M={M}, {case}: symbolic solution already exists")
                else:
                    print(f"⏳ M={M}, {case}: computing symbolic solution {mode_str}...")

                    # Determine case parameters
                    case_configs = {
                        'case1': (False, False),
                        'case2': (True, False),
                        'case3': (False, True),
                        'case4': (True, True),
                    }
                    center_prestige, centralized_neologism = case_configs[case]

                    # Compute symbolic solution (μ-based or α-based)
                    if use_mu_symbolic:
                        F_matrix, metadata = compute_f_matrix_stationary_mu(
                            M=M,
                            center_prestige=center_prestige,
                            centralized_neologism_creation=centralized_neologism,
                            verbose=verbose
                        )
                        # Save μ-based result
                        save_results_mu(
                            M=M,
                            case_name=case,
                            F_matrix=F_matrix,
                            metadata=metadata,
                            output_dir=results_dir
                        )
                    else:
                        F_matrix, metadata = compute_f_matrix_stationary(
                            M=M,
                            center_prestige=center_prestige,
                            centralized_neologism_creation=centralized_neologism,
                            verbose=verbose
                        )
                        # Save α-based result
                        save_results(
                            M=M,
                            case_name=case,
                            F_matrix=F_matrix,
                            metadata=metadata,
                            output_dir=results_dir
                        )

                    print(f"  ✓ Saved to {result_file}")

        print("="*60)
        print("Symbolic solution precomputation complete\n")

    # Case configurations
    case_configs = {
        'case1': (False, False),
        'case2': (True, False),
        'case3': (False, True),
        'case4': (True, True),
    }

    # Determine number of workers
    if n_workers is None:
        n_workers = mp.cpu_count()

    # All results
    results = []

    # Process each M value separately
    for M in M_values:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Processing M={M}")
            print('='*60)

        # Initialize cache for this M
        cache = FMatrixCache(cache_dir, M) if use_cache else None

        # Process each case
        for case in cases:
            if verbose:
                print(f"\nCase: {case}")

            # Generate parameter combinations for this case
            # Generate parameter combinations for this case
            if use_alpha_per_data:
                # Generate combinations of (N, m, alpha_per_data), then compute alpha = alpha_per_data * N
                param_combinations = []
                alpha_per_data_map = {}  # Map (N, alpha) -> alpha_per_data for later use
                for N, m, apd in product(N_values, m_values, alpha_per_data_values):
                    alpha = apd * N
                    param_combinations.append((N, m, alpha))
                    alpha_per_data_map[(N, alpha)] = apd
                mu_map = None
            elif use_mu:
                # Generate combinations of (N, m, mu), then compute alpha = N * mu / (1 - mu)
                param_combinations = []
                mu_map = {}  # Map (N, alpha) -> mu for later use
                for N, m, mu in product(N_values, m_values, mu_values):
                    if mu >= 1.0:
                        print(f"Warning: mu={mu} >= 1.0 is invalid. Skipping.")
                        continue
                    alpha = N * mu / (1.0 - mu)
                    param_combinations.append((N, m, alpha))
                    mu_map[(N, alpha)] = mu
                alpha_per_data_map = None
            else:
                param_combinations = list(product(N_values, m_values, alpha_values))
                alpha_per_data_map = None
                mu_map = None

            if use_cache:
                # Load cached F-matrices
                cached_df = cache.load_case(case)

                if verbose and len(cached_df) > 0:
                    print(f"  Loaded {len(cached_df)} cached F-matrices")

                # Identify missing parameters
                missing_params = cache.get_missing_params(case, param_combinations)

                if verbose:
                    print(f"  Parameters: {len(param_combinations)} total, {len(missing_params)} to compute")

                # Compute missing F-matrices
                if len(missing_params) > 0:
                    if verbose:
                        print(f"  Computing {len(missing_params)} new F-matrices...")

                    # Prepare args for missing computations (method-independent)
                    compute_args = [
                        (N, m, alpha, M, case, distance_methods[0], case_configs)  # Use any method (doesn't affect F-matrix)
                        for N, m, alpha in missing_params
                    ]

                    # Compute in parallel
                    new_results = []
                    process_func = partial(process_single_parameter_combination, print_F=print_F, print_metrics=print_metrics, use_mu_symbolic=use_mu_symbolic)
                    with mp.Pool(processes=n_workers) as pool:
                        for result in tqdm(
                            pool.imap(process_func, compute_args),
                            total=len(compute_args),
                            desc=f"  Computing F-matrices ({case})",
                            disable=not verbose
                        ):
                            if result is not None:
                                new_results.append(result)

                    # Save new F-matrices to cache
                    if len(new_results) > 0:
                        f_matrix_results = [
                            {
                                'N': r['N'],
                                'm': r['m'],
                                'alpha': r['alpha'],
                                'F_matrix': columns_to_f_matrix(r, M)
                            }
                            for r in new_results
                        ]
                        cache.append_results(case, f_matrix_results)

                        if verbose:
                            print(f"  Saved {len(f_matrix_results)} new F-matrices to cache")

                # Now reload cache and process all distance methods
                cached_df = cache.load_case(case)

                if verbose:
                    print(f"  Computing distances for {len(distance_methods)} methods...")

                # Process all parameters with all distance methods
                for method in distance_methods:
                    for idx, row in tqdm(
                        cached_df.iterrows(),
                        total=len(cached_df),
                        desc=f"  {case}, {method}",
                        disable=not verbose
                    ):
                        N, m, alpha = row['N'], row['m'], row['alpha']
                        F_mat = columns_to_f_matrix(row, M)

                        # Print F-matrix if requested (for debugging)
                        if print_F:
                            print_f_matrix(F_mat, N, m, alpha, M, case)

                        # Compute distance and concentric
                        distance_matrix = compute_f_distance(F_mat, method=method)
                        is_concentric = is_concentric_distribution(distance_matrix)

                        # Print distance matrix if requested (for debugging)
                        if print_metrics:
                            print_distance_matrix(distance_matrix, N, m, alpha, M, case, method, is_concentric)

                        result = {
                            'N': N, 'm': m, 'alpha': alpha, 'M': M,
                            'case': case, 'distance_method': method,
                            'is_concentric': is_concentric,
                            **f_matrix_to_columns(F_mat, M),
                            'F_diag_mean': np.mean(np.diag(F_mat)),
                            'F_offdiag_mean': np.mean(F_mat[~np.eye(M, dtype=bool)]),
                            'F_min': np.min(F_mat),
                            'F_max': np.max(F_mat),
                        }
                        # Add alpha_per_data if in that mode
                        if use_alpha_per_data and alpha_per_data_map is not None:
                            result['alpha_per_data'] = alpha_per_data_map.get((N, alpha), alpha / N)
                        # Add mu if in that mode
                        if use_mu and mu_map is not None:
                            result['mu'] = mu_map.get((N, alpha), alpha / (N + alpha))
                        results.append(result)

            else:
                # No cache: compute everything from scratch
                process_args = [
                    (N, m, alpha, M, case, method, case_configs)
                    for N, m, alpha in param_combinations
                    for method in distance_methods
                ]

                if verbose:
                    print(f"  Computing {len(process_args)} combinations...")

                process_func = partial(process_single_parameter_combination, print_F=print_F, print_metrics=print_metrics, use_mu_symbolic=use_mu_symbolic)
                with mp.Pool(processes=n_workers) as pool:
                    for result in tqdm(
                        pool.imap(process_func, process_args),
                        total=len(process_args),
                        desc=f"  {case}",
                        disable=not verbose
                    ):
                        if result is not None:
                            # Add alpha_per_data if in that mode
                            if use_alpha_per_data and alpha_per_data_map is not None:
                                N, alpha = result['N'], result['alpha']
                                result['alpha_per_data'] = alpha_per_data_map.get((N, alpha), alpha / N)
                            # Add mu if in that mode
                            if use_mu and mu_map is not None:
                                N, alpha = result['N'], result['alpha']
                                result['mu'] = mu_map.get((N, alpha), alpha / (N + alpha))
                            results.append(result)

    # Create DataFrame
    df = pd.DataFrame(results)

    # Add alpha_per_data column if not already present
    if 'alpha_per_data' not in df.columns:
        df['alpha_per_data'] = df['alpha'] / df['N']

    # Add log-transformed parameter columns for easier plotting
    df['log2_N'] = np.log2(df['N'])
    df['log2_m'] = np.log2(df['m'])
    df['log2_alpha'] = np.log2(df['alpha'])
    df['log2_alpha_per_data'] = np.log2(df['alpha_per_data'])
    
    # Add mu column if not present (compute from alpha and N)
    if 'mu' not in df.columns:
        df['mu'] = df['alpha'] / (df['N'] + df['alpha'])
    
    df['log2_mu'] = np.log2(df['mu'])

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    # Add suffix to filename if using alpha_per_data or mu mode
    if use_alpha_per_data:
        csv_filename = 'concentric_parameter_sweep_alpha_per_data.csv'
    elif use_mu:
        csv_filename = 'concentric_parameter_sweep_mu.csv'
    else:
        csv_filename = 'concentric_parameter_sweep.csv'
    csv_path = os.path.join(output_dir, csv_filename)
    df.to_csv(csv_path, index=False)

    if verbose:
        print(f"\nResults saved to: {csv_path}")
        print(f"Total results: {len(df)}")
        print(f"Concentric cases: {df['is_concentric'].sum()} ({100*df['is_concentric'].mean():.1f}%)")

    return df


def plot_concentric_heatmaps(df, output_dir='IBD_analysis/results/concentric_analysis', use_alpha_per_data=False, use_mu=False,
                            subplot_param='m', y_axis_param='alpha', x_axis_param='N'):
    """
    Plot heatmaps showing where concentric distribution occurs.

    Creates separate plots for each combination of:
    - M value
    - case (case1, case2, case3, case4)
    - distance_method

    Each plot contains subplots based on subplot_param, with axes determined by y_axis_param and x_axis_param.

    Args:
        df: Results DataFrame
        output_dir: Output directory
        use_alpha_per_data: If True, use alpha_per_data mode
        use_mu: If True, use mu mode
        subplot_param: Parameter for creating subplots ('m', 'alpha', 'N', 'mu')
        y_axis_param: Parameter for Y-axis ('m', 'alpha', 'N', 'mu')
        x_axis_param: Parameter for X-axis ('m', 'alpha', 'N', 'mu')
    """
    os.makedirs(output_dir, exist_ok=True)

    # Validation: ensure parameters are unique
    params = [subplot_param, y_axis_param, x_axis_param]
    if len(params) != len(set(params)):
        raise ValueError("subplot_param, y_axis_param, and x_axis_param must be different")

    # Parameter to column name mapping
    def get_column_name(param, use_alpha_per_data, use_mu):
        if param == 'alpha':
            if use_mu: return 'log2_mu'
            return 'log2_alpha_per_data' if use_alpha_per_data else 'log2_alpha'
        elif param == 'alpha_per_data':
            return 'log2_alpha_per_data'
        elif param == 'mu':
            return 'log2_mu'
        elif param == 'm':
            return 'log2_m'
        elif param == 'N':
            return 'log2_N'
        else:
            raise ValueError(f"Unknown parameter: {param}")

    # Get column names for axes
    subplot_col = get_column_name(subplot_param, use_alpha_per_data, use_mu)
    y_col = get_column_name(y_axis_param, use_alpha_per_data, use_mu)
    x_col = get_column_name(x_axis_param, use_alpha_per_data, use_mu)

    # Label mapping for axis labels
    label_map = {
        'N': 'N',
        'm': 'm',
        'alpha': 'μ' if use_mu else ('α/N' if use_alpha_per_data else 'α'),
        'alpha_per_data': 'α/N',
        'mu': 'μ'
    }

    # Get unique values
    M_values = sorted(df['M'].unique())
    cases = sorted(df['case'].unique())
    methods = sorted(df['distance_method'].unique())

    for M_val, case, method in product(M_values, cases, methods):
        # Filter data
        data = df[(df['M'] == M_val) &
                  (df['case'] == case) &
                  (df['distance_method'] == method)]

        if len(data) == 0:
            continue

        # Get unique values for subplot parameter
        subplot_raw_col = subplot_col.replace('log2_', '')
        subplot_vals = sorted(data[subplot_raw_col].unique())
        n_subplots = len(subplot_vals)

        if n_subplots == 0:
            continue

        # Create subplots (one for each subplot_param value)
        fig, axes = plt.subplots(1, n_subplots, figsize=(6*n_subplots, 5))
        if n_subplots == 1:
            axes = [axes]

        for idx, subplot_val in enumerate(subplot_vals):
            ax = axes[idx]

            # Filter data for this subplot
            subset = data[data[subplot_raw_col] == subplot_val]

            # Create pivot table with dynamic axes
            pivot = subset.pivot_table(
                values='is_concentric',
                index=y_col,      # Dynamic Y-axis
                columns=x_col,    # Dynamic X-axis
                aggfunc='max'  # Use max in case of duplicates (True takes precedence)
            )

            if pivot.empty:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                continue

            # Convert to float and handle NaN values
            pivot_values = pivot.values.astype(float)

            # Plot heatmap with discrete colormap
            # Use discrete colors: green for 0 (not concentric), red for 1 (concentric)
            cmap = ListedColormap(['#90EE90', '#FF6B6B'])  # Light green, light red
            im = ax.imshow(pivot_values, cmap=cmap, aspect='auto',
                          origin='lower', vmin=0, vmax=1, interpolation='nearest')

            # Labels
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_yticks(range(len(pivot.index)))

            # Format tick labels as powers
            ax.set_xticklabels([f'2^{int(x)}' for x in pivot.columns], rotation=45, ha='right')
            ax.set_yticklabels([f'2^{int(y)}' for y in pivot.index])

            # Set axis labels dynamically
            ax.set_xlabel(label_map[x_axis_param])
            ax.set_ylabel(label_map[y_axis_param])

            # Set subplot title dynamically
            subplot_label = label_map[subplot_param]
            if subplot_param == 'm':
                subplot_log2 = int(np.log2(subplot_val))
                ax.set_title(f'{subplot_label}=2^{subplot_log2}={subplot_val:.6f}')
            elif subplot_param == 'mu':
                # For mu, it's often small, so scientific notation or power of 2
                try:
                    subplot_log2 = int(np.log2(subplot_val))
                    if np.isclose(2**subplot_log2, subplot_val, rtol=1e-5):
                        ax.set_title(f'{subplot_label}=2^{subplot_log2}')
                    else:
                        ax.set_title(f'{subplot_label}={subplot_val:.6g}')
                except:
                    ax.set_title(f'{subplot_label}={subplot_val:.6g}')
            else:
                # For N and alpha, show log2 value if it's a power of 2
                try:
                    subplot_log2 = int(np.log2(subplot_val))
                    if 2**subplot_log2 == subplot_val:
                        ax.set_title(f'{subplot_label}=2^{subplot_log2}')
                    else:
                        ax.set_title(f'{subplot_label}={subplot_val:.6g}')
                except:
                    ax.set_title(f'{subplot_label}={subplot_val:.6g}')

            # Colorbar
            cbar = plt.colorbar(im, ax=ax, ticks=[0, 1])
            cbar.set_ticklabels(['No', 'Yes'])
            cbar.set_label('is_concentric')

        fig.suptitle(f'M={M_val}, {case}, {method} distance', fontsize=14, y=1.02)
        plt.tight_layout()

        # Save with hierarchical directory structure
        # Build plot configuration string for directory name
        # Build plot configuration string for directory name
        if use_mu:
            y_label = 'mu' if y_axis_param == 'alpha' else y_axis_param
        elif use_alpha_per_data:
            y_label = 'alpha_per_data' if y_axis_param == 'alpha' else y_axis_param
        else:
            y_label = y_axis_param
            
        plot_config = f"Y-{y_label}_X-{x_axis_param}_subplots-{subplot_param}"

        # Add suffix if using special modes
        if use_alpha_per_data and y_axis_param != 'alpha':
            plot_config += "_alpha_per_data"
        if use_mu and y_axis_param != 'alpha':
            plot_config += "_mu"

        subdir = os.path.join(output_dir, 'concentric_heatmap', plot_config, f'M{M_val}', method)
        os.makedirs(subdir, exist_ok=True)
        filename = f'{case}.png'
        filepath = os.path.join(subdir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: concentric_heatmap/{plot_config}/M{M_val}/{method}/{filename}")


def plot_case_comparison_heatmaps(df, output_dir='IBD_analysis/results/concentric_analysis',
                                 use_alpha_per_data=False, use_mu=False,
                                 subplot_param='m', y_axis_param='alpha',
                                 x_axis_param='N'):
    """
    Plot 4-state comparison heatmaps showing where case2 and/or case3 are concentric.

    Creates heatmaps with four states:
      - 0 (Neither): White/light gray - neither case2 nor case3 is concentric
      - 1 (case2 only): Red - only case2 is concentric
      - 2 (case3 only): Blue - only case3 is concentric
      - 3 (Both): Purple - both case2 and case3 are concentric

    Args:
        df: Results DataFrame with case2 and case3 data
        output_dir: Output directory
        use_alpha_per_data: If True, use alpha_per_data mode
        use_mu: If True, use mu mode
        subplot_param: Parameter for subplots ('m', 'alpha', 'N', 'mu')
        y_axis_param: Parameter for Y-axis ('m', 'alpha', 'N', 'mu')
        x_axis_param: Parameter for X-axis ('m', 'alpha', 'N', 'mu')
    """
    os.makedirs(output_dir, exist_ok=True)

    # Validation - check if case2 and case3 exist
    has_case2 = 'case2' in df['case'].values
    has_case3 = 'case3' in df['case'].values

    if not has_case2 or not has_case3:
        print(f"Warning: Skipping comparison plots. case2 present: {has_case2}, case3 present: {has_case3}")
        return

    # Validation: ensure parameters are unique
    params = [subplot_param, y_axis_param, x_axis_param]
    if len(params) != len(set(params)):
        raise ValueError("subplot_param, y_axis_param, and x_axis_param must be different")

    # Parameter to column name mapping (reuse from plot_concentric_heatmaps)
    def get_column_name(param, use_alpha_per_data, use_mu):
        if param == 'alpha':
            if use_mu: return 'log2_mu'
            return 'log2_alpha_per_data' if use_alpha_per_data else 'log2_alpha'
        elif param == 'alpha_per_data':
            return 'log2_alpha_per_data'
        elif param == 'mu':
            return 'log2_mu'
        elif param == 'm':
            return 'log2_m'
        elif param == 'N':
            return 'log2_N'
        else:
            raise ValueError(f"Unknown parameter: {param}")

    # Get column names for axes
    subplot_col = get_column_name(subplot_param, use_alpha_per_data, use_mu)
    y_col = get_column_name(y_axis_param, use_alpha_per_data, use_mu)
    x_col = get_column_name(x_axis_param, use_alpha_per_data, use_mu)

    # Label mapping for axis labels
    label_map = {
        'N': 'N',
        'm': 'm',
        'alpha': 'μ' if use_mu else ('α/N' if use_alpha_per_data else 'α'),
        'alpha_per_data': 'α/N',
        'mu': 'μ'
    }

    # Get unique values
    M_values = sorted(df['M'].unique())
    methods = sorted(df['distance_method'].unique())

    # 4-color colormap for comparison
    comparison_cmap = ListedColormap([
        '#F0F0F0',  # 0: Neither (white/light gray)
        '#FF6B6B',  # 1: case2 only (red)
        '#6B9BFF',  # 2: case3 only (blue)
        '#C77DFF'   # 3: Both (purple)
    ])

    for M_val, method in product(M_values, methods):
        # Filter case2 and case3 data
        case2_data = df[(df['M'] == M_val) & (df['case'] == 'case2') &
                        (df['distance_method'] == method)]
        case3_data = df[(df['M'] == M_val) & (df['case'] == 'case3') &
                        (df['distance_method'] == method)]

        if len(case2_data) == 0 or len(case3_data) == 0:
            continue

        # Merge on all parameter columns
        merge_cols = ['N', 'm', 'alpha', 'M', 'distance_method',
                      'log2_N', 'log2_m', 'log2_alpha',
                      'log2_alpha_per_data', 'log2_mu']

        # Select only existing columns
        merge_cols_existing = [col for col in merge_cols if col in case2_data.columns]

        merged = pd.merge(
            case2_data[merge_cols_existing + ['is_concentric']],
            case3_data[merge_cols_existing + ['is_concentric']],
            on=merge_cols_existing,
            how='outer',  # Include all parameters from both cases
            suffixes=('_case2', '_case3')
        )

        # Fill NaN with False (treat missing as not concentric)
        merged['is_concentric_case2'] = merged['is_concentric_case2'].fillna(False)
        merged['is_concentric_case3'] = merged['is_concentric_case3'].fillna(False)

        # Encode comparison state: 0=neither, 1=case2 only, 2=case3 only, 3=both
        merged['comparison_state'] = (
            merged['is_concentric_case2'].astype(int) +
            merged['is_concentric_case3'].astype(int) * 2
        )

        # Get unique values for subplot parameter
        subplot_raw_col = subplot_col.replace('log2_', '')
        subplot_vals = sorted(merged[subplot_raw_col].unique())
        n_subplots = len(subplot_vals)

        if n_subplots == 0:
            continue

        # Create subplots (one for each subplot_param value)
        fig, axes = plt.subplots(1, n_subplots, figsize=(6*n_subplots, 5))
        if n_subplots == 1:
            axes = [axes]

        for idx, subplot_val in enumerate(subplot_vals):
            ax = axes[idx]

            # Filter data for this subplot
            subset = merged[merged[subplot_raw_col] == subplot_val]

            # Create pivot table with dynamic axes
            pivot = subset.pivot_table(
                values='comparison_state',
                index=y_col,      # Dynamic Y-axis
                columns=x_col,    # Dynamic X-axis
                aggfunc='max'  # Use max in case of duplicates
            )

            if pivot.empty:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                continue

            # Convert to float and handle NaN values
            pivot_values = pivot.values.astype(float)

            # Plot heatmap with 4-state colormap
            im = ax.imshow(pivot_values, cmap=comparison_cmap, aspect='auto',
                          origin='lower', vmin=0, vmax=3, interpolation='nearest')

            # Labels
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_yticks(range(len(pivot.index)))

            # Format tick labels as powers
            ax.set_xticklabels([f'2^{int(x)}' for x in pivot.columns], rotation=45, ha='right')
            ax.set_yticklabels([f'2^{int(y)}' for y in pivot.index])

            # Set axis labels dynamically
            ax.set_xlabel(label_map[x_axis_param])
            ax.set_ylabel(label_map[y_axis_param])

            # Set subplot title dynamically
            subplot_label = label_map[subplot_param]
            if subplot_param == 'm':
                subplot_log2 = int(np.log2(subplot_val))
                ax.set_title(f'{subplot_label}=2^{subplot_log2}={subplot_val:.6f}')
            elif subplot_param == 'mu':
                # For mu, it's often small, so scientific notation or power of 2
                try:
                    subplot_log2 = int(np.log2(subplot_val))
                    if np.isclose(2**subplot_log2, subplot_val, rtol=1e-5):
                        ax.set_title(f'{subplot_label}=2^{subplot_log2}')
                    else:
                        ax.set_title(f'{subplot_label}={subplot_val:.6g}')
                except:
                    ax.set_title(f'{subplot_label}={subplot_val:.6g}')
            else:
                # For N and alpha, show log2 value if it's a power of 2
                try:
                    subplot_log2 = int(np.log2(subplot_val))
                    if 2**subplot_log2 == subplot_val:
                        ax.set_title(f'{subplot_label}=2^{subplot_log2}')
                    else:
                        ax.set_title(f'{subplot_label}={subplot_val:.6g}')
                except:
                    ax.set_title(f'{subplot_label}={subplot_val:.6g}')

            # Colorbar with 4 states
            cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
            cbar.set_ticklabels(['Neither', 'case2 only', 'case3 only', 'Both'])
            cbar.set_label('Concentric comparison')

        fig.suptitle(f'M={M_val}, case2 vs case3, {method} distance', fontsize=14, y=1.02)
        plt.tight_layout()

        # Save with hierarchical directory structure
        # Build plot configuration string for directory name
        if use_mu:
            y_label = 'mu' if y_axis_param == 'alpha' else y_axis_param
        elif use_alpha_per_data:
            y_label = 'alpha_per_data' if y_axis_param == 'alpha' else y_axis_param
        else:
            y_label = y_axis_param

        plot_config = f"Y-{y_label}_X-{x_axis_param}_subplots-{subplot_param}"

        # Add suffix if using special modes
        if use_alpha_per_data and y_axis_param != 'alpha':
            plot_config += "_alpha_per_data"
        if use_mu and y_axis_param != 'alpha':
            plot_config += "_mu"

        subdir = os.path.join(output_dir, 'concentric_heatmap_comparison', plot_config, f'M{M_val}', method)
        os.makedirs(subdir, exist_ok=True)
        filename = 'case2_vs_case3.png'
        filepath = os.path.join(subdir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: concentric_heatmap_comparison/{plot_config}/M{M_val}/{method}/{filename}")


def plot_summary_statistics(df, output_dir='IBD_analysis/results/concentric_analysis', use_alpha_per_data=False, use_mu=False):
    """
    Plot summary statistics of concentric analysis.

    Args:
        df: Results DataFrame
        output_dir: Output directory
        df: Results DataFrame
        output_dir: Output directory
        use_alpha_per_data: If True, use alpha_per_data suffix in filenames
        use_mu: If True, use mu suffix in filenames
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Concentric rate by case and distance method
    fig, ax = plt.subplots(figsize=(10, 6))

    summary = df.groupby(['case', 'distance_method'])['is_concentric'].agg(['mean', 'count'])
    summary = summary.reset_index()
    summary['percentage'] = summary['mean'] * 100

    pivot = summary.pivot(index='case', columns='distance_method', values='percentage')
    pivot.plot(kind='bar', ax=ax)

    ax.set_ylabel('Concentric rate (%)')
    ax.set_xlabel('Case')
    ax.set_title('Concentric distribution rate by case and distance method')
    ax.legend(title='Distance method')
    plt.xticks(rotation=0)
    plt.tight_layout()

    if use_mu:
        suffix = '_mu'
    elif use_alpha_per_data:
        suffix = '_alpha_per_data'
    else:
        suffix = ''
    filename = f'concentric_rate_summary{suffix}.png'
    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close()

    print(f"Saved: {filename}")

    # 2. Concentric rate vs parameters
    # Include alpha_per_data only if using alpha_per_data mode
    params = ['N', 'm', 'alpha']
    if use_alpha_per_data and 'alpha_per_data' in df.columns and df['alpha_per_data'].nunique() > 1:
        params.append('alpha_per_data')
    if use_mu and 'mu' in df.columns and df['mu'].nunique() > 1:
        params.append('mu')

    for param in params:
        fig, ax = plt.subplots(figsize=(10, 6))

        for case in df['case'].unique():
            subset = df[df['case'] == case]
            grouped = subset.groupby(param)['is_concentric'].mean()

            ax.plot(grouped.index, grouped.values, marker='o', label=case)

        # Set label with proper formatting
        xlabel_map = {
            'N': 'N',
            'm': 'm',
            'm': 'm',
            'alpha': 'α',
            'alpha_per_data': 'α/N',
            'mu': 'μ'
        }
        xlabel = xlabel_map.get(param, param)

        ax.set_xlabel(xlabel)
        ax.set_ylabel('Concentric rate')
        ax.set_xscale('log', base=2)
        ax.set_title(f'Concentric rate vs {xlabel}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        filename = f'concentric_vs_{param}{suffix}.png'
        plt.savefig(os.path.join(output_dir, filename), dpi=150)
        plt.close()

        print(f"Saved: {filename}")


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description='Analyze concentric distribution in parameter space'
    )

    # N parameters
    parser.add_argument('--N-base', type=float, default=2**0.25,
                       help='Base for N values (default: 2^0.25)')
    parser.add_argument('--N-powers', type=str, default='0:10',
                       help='Range for N powers as start:stop (default: 5:11 for 2^5 to 2^10)')

    # m parameters
    parser.add_argument('--m-base', type=float, default=2**0.25,
                       help='Base for m values (default: 2^0.25)')
    parser.add_argument('--m-powers', type=str, default='-10:0',
                       help='Range for m powers as start:stop (default: -10:0)')

    # alpha parameters
    parser.add_argument('--alpha-base', type=float, default=2**0.25,
                       help='Base for alpha values (default: 2^0.25)')
    parser.add_argument('--alpha-powers', type=str, default='-15:5',
                       help='Range for alpha powers as start:stop (default: -15:-5)')

    # alpha_per_data parameters (mutually exclusive with --alpha-powers)
    parser.add_argument('--alpha-per-data-base', type=float, default=2**0.25,
                       help='Base for alpha_per_data values (default: 2^0.25)')
    parser.add_argument('--alpha-per-data-powers', type=str, default=None,
                       help='Range for alpha_per_data powers as start:stop (e.g., -5:-2). If specified, --alpha-powers will be ignored and alpha = alpha_per_data * N')

    # mu parameters (mutually exclusive with --alpha-powers and --alpha-per-data-powers)
    parser.add_argument('--mu-base', type=float, default=2**0.25,
                       help='Base for mu values (default: 2^0.25)')
    parser.add_argument('--mu-powers', type=str, default=None,
                       help='Range for mu powers as start:stop (e.g., -15:-5). If specified, --alpha-powers will be ignored and alpha = N * mu / (1 - mu)')

    # Model parameters
    parser.add_argument('--M', type=int, nargs='+', default=[3],
                       help='M values to test (default: 3)')
    parser.add_argument('--cases', type=str, nargs='+',
                       default=['case1', 'case2', 'case3', 'case4'],
                       help='Cases to analyze')
    parser.add_argument('--methods', type=str, nargs='+',
                       default=['nei', '1-F'],
                       help='Distance methods')

    # Options
    parser.add_argument('--precompute-symbolic', action='store_true',
                       help='Precompute symbolic solutions for all M values before parameter sweep')
    parser.add_argument('--use-cache', action='store_true',
                       help='Use F-matrix cache to avoid recomputation')
    parser.add_argument('--use-mu-symbolic', action='store_true',
                       help='Use μ-based symbolic solutions (faster evaluation for large M)')
    parser.add_argument('--cache-dir', type=str,
                       default='IBD_analysis/results/f_matrix_cache',
                       help='Directory for F-matrix cache')
    parser.add_argument('--clear-cache', action='store_true',
                       help='Clear F-matrix cache and exit')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count)')
    parser.add_argument('--output-dir', type=str,
                       default='IBD_analysis/results/concentric_analysis',
                       help='Output directory')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip plotting')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    parser.add_argument('--print-F', action='store_true',
                       help='Print all F-matrices for debugging (useful for checking N=1 behavior)')
    parser.add_argument('--print-metrics', action='store_true',
                       help='Print all distance matrices for debugging')

    # Plot configuration options
    parser.add_argument('--subplot-param', type=str, default='alpha',
                       choices=['m', 'alpha', 'N'],
                       help='Parameter for subplots in heatmaps (default: alpha)')
    parser.add_argument('--y-axis-param', type=str, default='m',
                       choices=['m', 'alpha', 'N'],
                       help='Parameter for Y-axis in heatmaps (default: m)')
    parser.add_argument('--x-axis-param', type=str, default='N',
                       choices=['m', 'alpha', 'N'],
                       help='Parameter for X-axis in heatmaps (default: N)')

    args = parser.parse_args()

    # Handle cache clearing
    if args.clear_cache:
        for M in args.M:
            cache = FMatrixCache(args.cache_dir, M)
            cache.clear_cache()
        print(f"Cache cleared for M={args.M}")
        return

    # Parse power ranges
    def parse_range(s):
        start, stop = map(int, s.split(':'))
    # Determine mode
    use_alpha_per_data = args.alpha_per_data_powers is not None
    use_mu = args.mu_powers is not None
    
    if use_alpha_per_data and use_mu:
        print("Error: Cannot specify both --alpha-per-data-powers and --mu-powers")
        return

    # Parse ranges
    def parse_range(range_str):
        if range_str is None: return None
        start, stop = map(int, range_str.split(':'))
        return range(start, stop)

    N_powers = parse_range(args.N_powers)
    m_powers = parse_range(args.m_powers)
    
    if use_mu:
        mu_powers = parse_range(args.mu_powers)
        alpha_powers = None
        alpha_per_data_powers = None
        if args.verbose:
            print("Using mu mode: alpha = N * mu / (1 - mu)")
            print(f"  mu will be swept using powers: {list(mu_powers)}")
    elif use_alpha_per_data:
        alpha_per_data_powers = parse_range(args.alpha_per_data_powers)
        alpha_powers = None
        mu_powers = None
        if args.verbose:
            print("Using alpha_per_data mode: alpha = alpha_per_data * N")
            print(f"  alpha_per_data will be swept using powers: {list(alpha_per_data_powers)}")
    else:
        alpha_powers = parse_range(args.alpha_powers)
        alpha_per_data_powers = None
        mu_powers = None

    # Run parameter sweep
    df = parameter_sweep_concentric(
        N_base=args.N_base, N_powers=N_powers,
        m_base=args.m_base, m_powers=m_powers,
        alpha_base=args.alpha_base, alpha_powers=alpha_powers,
        use_alpha_per_data=use_alpha_per_data,
        alpha_per_data_base=args.alpha_per_data_base,
        alpha_per_data_powers=alpha_per_data_powers,
        use_mu=use_mu,
        mu_base=args.mu_base,
        mu_powers=mu_powers,
        M_values=args.M,
        cases=args.cases,
        distance_methods=args.methods,
        precompute_symbolic=args.precompute_symbolic,
        use_cache=args.use_cache,
        use_mu_symbolic=args.use_mu_symbolic,  # Use μ-based symbolic solutions
        cache_dir=args.cache_dir,
        verbose=args.verbose,
        print_F=args.print_F,
        print_metrics=args.print_metrics,
        n_workers=args.workers,
        output_dir=args.output_dir
    )

    # Plot results
    if not args.no_plots:
        print("\nGenerating plots...")

        # Standard plots (Y=m, X=N, subplots=alpha or equivalent)
        plot_concentric_heatmaps(
            df,
            output_dir=args.output_dir,
            use_alpha_per_data=use_alpha_per_data,
            use_mu=use_mu,
            subplot_param=args.subplot_param,
            y_axis_param=args.y_axis_param,
            x_axis_param=args.x_axis_param
        )

        # Case2 vs Case3 comparison plots
        print("\nGenerating case2 vs case3 comparison heatmaps...")
        plot_case_comparison_heatmaps(
            df,
            output_dir=args.output_dir,
            use_alpha_per_data=use_alpha_per_data,
            use_mu=use_mu,
            subplot_param=args.subplot_param,
            y_axis_param=args.y_axis_param,
            x_axis_param=args.x_axis_param
        )

        # Additional plots if using mu or alpha_per_data
        if use_mu:
            # Also plot with Y=m, X=N, subplots=mu
            plot_concentric_heatmaps(
                df, 
                output_dir=args.output_dir, 
                use_alpha_per_data=use_alpha_per_data,
                use_mu=use_mu,
                subplot_param='mu', 
                y_axis_param='m', 
                x_axis_param='N'
            )

        # Plot summary statistics
        print("Generating summary statistics...")
        plot_summary_statistics(
            df, 
            output_dir=args.output_dir, 
            use_alpha_per_data=use_alpha_per_data,
            use_mu=use_mu
        )
    print("\nAnalysis complete!")
    print(f"Results directory: {args.output_dir}")


if __name__ == "__main__":
    main()
