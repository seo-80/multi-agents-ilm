"""
Plot distance between specific agent pairs against a varying parameter.

This script reads the CSV output from `analyze_concentric_parameter_space.py` and generates
line plots showing how the distance between selected agent pairs changes as one parameter
varies while others are fixed.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import argparse
from itertools import combinations

# Add paths to import src modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from IBD_analysis.src.f_matrix_cache import columns_to_f_matrix
from IBD_analysis.src.distance_metrics import compute_f_distance


def parse_range_string(range_str):
    """Parse a range string 'start:stop' into a range object."""
    try:
        start, stop = map(int, range_str.split(':'))
        return range(start, stop)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid range format: '{range_str}'. Expected 'start:stop' (e.g., '-10:0').")


def generate_exponential_values(base, powers):
    """Generate values as base^power for each power."""
    return [base ** p for p in powers]


def get_unique_pairs(M):
    """
    Get unique pairs (i, j) where i < j, accounting for reflection symmetry.
    Symmetry assumption: (i, j) is equivalent to (M-1-i, M-1-j).
    """
    all_pairs = list(combinations(range(M), 2))
    unique_pairs = []
    seen_canonical = set()

    for p1, p2 in all_pairs:
        # Current pair
        pair = tuple(sorted((p1, p2)))
        
        # Reflection symmetric pair
        # Map i -> M-1-i
        r1, r2 = M - 1 - p1, M - 1 - p2
        reflected_pair = tuple(sorted((r1, r2)))
        
        # Canonical form is the lexicographically smaller one
        canonical = min(pair, reflected_pair)
        
        if canonical not in seen_canonical:
            seen_canonical.add(canonical)
            unique_pairs.append(pair) # Keep the one we encountered (or canonical? usually keep canonical or just one of them)
            # Let's keep the canonical one to be consistent, usually the "left" side
            # But 'pair' comes from combinations so it's already sorted.
            # If pair == canonical, we keep it.
            # If pair != canonical, it means reflected_pair was smaller.
            # But we iterate combinations in order.
            # (0, 1) -> refl (6, 5)->(5, 6). min is (0, 1). Keep (0, 1).
            # (5, 6) -> refl (1, 0)->(0, 1). min is (0, 1). Seen. Skip.
            # So we naturally keep the "left" ones.
            
    return unique_pairs


def parse_agent_pairs(pair_strings, M):
    """
    Parse agent pair strings like '0-1' into tuples (0, 1).
    If pair_strings is None or empty, returns all unique pairs for M.
    """
    if not pair_strings:
        return get_unique_pairs(M)
    
    pairs = []
    for s in pair_strings:
        try:
            p1, p2 = map(int, s.split('-'))
            if p1 >= M or p2 >= M:
                print(f"Warning: Agent index out of bounds for M={M}: {s}. Skipping.")
                continue
            pairs.append(tuple(sorted((p1, p2))))
        except ValueError:
            print(f"Warning: Invalid pair format: {s}. Expected 'i-j'. Skipping.")
    
    return sorted(list(set(pairs)))


def main():
    parser = argparse.ArgumentParser(description='Plot distance vs parameter for specific agent pairs.')
    
    # Input/Output
    parser.add_argument('--input-file', type=str, 
                        default='IBD_analysis/results/concentric_analysis/concentric_parameter_sweep.csv',
                        help='Path to the CSV file containing simulation results.')
    parser.add_argument('--output-dir', type=str, 
                        default='IBD_analysis/results/distance_plots',
                        help='Directory to save the generated plots.')
    
    # Plotting Parameters
    parser.add_argument('--x-param', type=str, required=True,
                        choices=['N', 'm', 'alpha', 'alpha_per_data', 'mu'],
                        help='The parameter to vary on the X-axis.')
    
    # Range Filtering
    parser.add_argument('--x-base', type=float, default=2.0,
                        help='Base for the X-axis parameter powers (default: 2).')
    parser.add_argument('--x-powers', type=str, default=None,
                        help='Range for X-axis powers as start:stop (e.g., "-10:0"). Filters data to base^[start:stop].')
    
    # Fixed Parameters
    parser.add_argument('--fixed-params', type=str, nargs='+', required=True,
                        choices=['N', 'm', 'alpha', 'alpha_per_data', 'mu'],
                        help='The parameters to fix (e.g., "N alpha").')
    
    # Agent Pairs
    parser.add_argument('--agent-pairs', type=str, nargs='*',
                        help='Agent pairs to plot (e.g., "0-1 0-2"). Default: All unique pairs.')
    parser.add_argument('--fixed-agent', type=int,
                        help='Fix one agent and plot pairs with all other agents. Overrides --agent-pairs.')

    # Value Filtering
    parser.add_argument('--N', type=float, nargs='+', help='Filter by specific N values.')
    parser.add_argument('--m', type=float, nargs='+', help='Filter by specific m values.')
    parser.add_argument('--alpha', type=float, nargs='+', help='Filter by specific alpha values.')
    parser.add_argument('--alpha-per-data', type=float, nargs='+', help='Filter by specific alpha_per_data values.')
    parser.add_argument('--mu', type=float, nargs='+', help='Filter by specific mu values.')
    parser.add_argument('--distance-method', type=str, nargs='+', help='Filter by specific distance methods (e.g., "nei", "1-F").')
    
    args = parser.parse_args()
    
    # 1. Load Data
    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found: {args.input_file}")
        return
    
    print(f"Loading data from {args.input_file}...")
    df = pd.read_csv(args.input_file)

    # 2. Filter Data
    # Filter by Distance Method
    if args.distance_method:
        if 'distance_method' in df.columns:
            df = df[df['distance_method'].isin(args.distance_method)]
            print(f"Filtered data to {len(df)} rows using distance_method={args.distance_method}.")
        else:
            print("Warning: 'distance_method' column not found in CSV. Skipping filter.")

    # Filter by Range (if specified)
    if args.x_powers:
        powers = parse_range_string(args.x_powers)
        target_values = generate_exponential_values(args.x_base, powers)
        
        mask = np.zeros(len(df), dtype=bool)
        for val in target_values:
            mask |= np.isclose(df[args.x_param], val, rtol=1e-5)
        
        df = df[mask]
        print(f"Filtered data to {len(df)} rows using x-powers {args.x_powers} (base {args.x_base}).")

    # Filter by specific values
    for param in ['N', 'm', 'alpha', 'alpha_per_data', 'mu']:
        arg_vals = getattr(args, param.replace('-', '_'))
        if arg_vals is not None:
            if param not in df.columns:
                print(f"Warning: Parameter '{param}' not found in CSV. Skipping filter.")
                continue
                
            mask = np.zeros(len(df), dtype=bool)
            for val in arg_vals:
                mask |= np.isclose(df[param], val, rtol=1e-5)
            
            df = df[mask]
            print(f"Filtered data to {len(df)} rows using {param}={arg_vals}.")
    
    if len(df) == 0:
        print("No data remaining after filtering.")
        return

    # 3. Group by Fixed Parameters
    # We also need to group by 'M', 'case', and 'distance_method' as they define separate contexts
    group_cols = ['M', 'case', 'distance_method'] + args.fixed_params
    
    # Check if all fixed params exist in columns
    for param in args.fixed_params:
        if param not in df.columns:
            print(f"Error: Fixed parameter '{param}' not found in CSV columns.")
            return

    grouped = df.groupby(group_cols)
    
    print(f"Found {len(grouped)} groups to plot.")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 4. Process Each Group and Plot
    for name, group in grouped:
        # Unpack group name
        # name is a tuple corresponding to group_cols
        M = name[0]
        case = name[1]
        dist_method = name[2]
        fixed_vals = dict(zip(args.fixed_params, name[3:]))
        
        # Determine agent pairs to plot
        if args.fixed_agent is not None:
            if args.fixed_agent >= M:
                print(f"Warning: Fixed agent {args.fixed_agent} is out of bounds for M={M}. Skipping.")
                continue
            # Generate pairs (fixed_agent, other)
            pairs_to_plot = []
            for i in range(M):
                if i != args.fixed_agent:
                    pairs_to_plot.append(tuple(sorted((args.fixed_agent, i))))
        else:
            pairs_to_plot = parse_agent_pairs(args.agent_pairs, M)
        
        # Prepare data for plotting
        plot_data = []
        
        for _, row in group.iterrows():
            x_val = row[args.x_param]
            
            # Reconstruct F-matrix
            F_mat = columns_to_f_matrix(row, M)
            
            # Compute Distance Matrix
            dist_mat = compute_f_distance(F_mat, method=dist_method)
            
            for p1, p2 in pairs_to_plot:
                dist = dist_mat[p1, p2]
                plot_data.append({
                    'x': x_val,
                    'distance': dist,
                    'pair': f"{p1}-{p2}",
                    'p1': p1,
                    'p2': p2
                })
        
        if not plot_data:
            continue
            
        plot_df = pd.DataFrame(plot_data)
        
        # Plotting
        plt.figure(figsize=(10, 6))
        
        # Plot each pair
        for pair_name, pair_data in plot_df.groupby('pair'):
            color = None
            label = pair_name
            
            if args.fixed_agent is not None:
                # Determine color based on position relative to center
                center = M // 2
                fixed = args.fixed_agent
                
                # Identify the "other" agent in the pair
                p1 = pair_data.iloc[0]['p1']
                p2 = pair_data.iloc[0]['p2']
                other = p2 if p1 == fixed else p1
                
                if other == center:
                    color = 'green'
                    label = f"{pair_name} (Center)"
                elif (other - center) * (fixed - center) > 0:
                    # Same side
                    color = 'blue'
                    label = f"{pair_name} (Same Side)"
                else:
                    # Opposite side
                    color = 'red'
                    label = f"{pair_name} (Opposite Side)"
            
            plt.plot(pair_data['x'], pair_data['distance'], marker='o', label=label, color=color)
            
        plt.legend()
        
        plt.xscale('log', base=args.x_base)
        plt.xlabel(args.x_param)
        plt.ylabel(f"Distance ({dist_method})")
        
        # Create title with fixed parameters
        fixed_param_str = ", ".join([f"{k}={v:.6g}" for k, v in fixed_vals.items()])
        title = f"Distance vs {args.x_param}\n{case}, M={M}, {dist_method}\nFixed: {fixed_param_str}"
        plt.title(title)
        plt.grid(True, which="both", ls="-", alpha=0.2)
        
        # Construct filename
        fixed_params_name = "-".join(args.fixed_params)
        subdir = os.path.join(args.output_dir, f"X-{args.x_param}_Fixed-{fixed_params_name}", f"M{M}", dist_method, case)
        os.makedirs(subdir, exist_ok=True)
        
        # Create a filename from the fixed values
        filename_parts = [f"{k}-{v:.6g}" for k, v in fixed_vals.items()]
        if args.fixed_agent is not None:
            filename_parts.append(f"fixed_agent-{args.fixed_agent}")
            
        filename = "_".join(filename_parts) + ".png"
        filepath = os.path.join(subdir, filename)
        
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        # print(f"Saved: {filepath}")

    print(f"Plots saved to {args.output_dir}")

if __name__ == "__main__":
    main()
