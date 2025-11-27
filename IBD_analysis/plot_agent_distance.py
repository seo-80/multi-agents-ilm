"""
Plot distance from a fixed agent to other agents, with parameter sweep shown as lines.

This script reads the CSV output from `analyze_concentric_parameter_space.py` and generates
plots showing how the distance from a fixed agent to other agents changes across the agent
axis, with different lines representing different values of a swept parameter.

Example:
    X-axis: Agent indices [1, 2, 3, 4, 5, 6] (excluding fixed agent 0)
    Y-axis: Distance from agent 0
    Lines: Different m values (m=2^-12, 2^-11, ..., 2^0)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import argparse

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


def main():
    parser = argparse.ArgumentParser(description='Plot distance from fixed agent to others, with parameter sweep as lines.')

    # Input/Output
    parser.add_argument('--input-file', type=str,
                        default='IBD_analysis/results/concentric_analysis/concentric_parameter_sweep.csv',
                        help='Path to the CSV file containing simulation results.')
    parser.add_argument('--output-dir', type=str,
                        default='IBD_analysis/results/distance_plots/agent_axis',
                        help='Directory to save the generated plots.')

    # Plotting Parameters
    parser.add_argument('--swept-param', type=str, required=True,
                        choices=['N', 'm', 'alpha', 'alpha_per_data', 'mu'],
                        help='The parameter to sweep (shown as different lines).')

    # Range Filtering
    parser.add_argument('--swept-base', type=float, default=2.0,
                        help='Base for the swept parameter powers (default: 2).')
    parser.add_argument('--swept-powers', type=str, default=None,
                        help='Range for swept parameter powers as start:stop (e.g., "-12:0"). Filters data to base^[start:stop].')

    # Fixed Parameters
    parser.add_argument('--fixed-params', type=str, nargs='+', required=True,
                        choices=['N', 'm', 'alpha', 'alpha_per_data', 'mu'],
                        help='The parameters to fix (e.g., "N alpha").')

    # Fixed Agent (required for this plot type)
    parser.add_argument('--fixed-agent', type=int, required=True,
                        help='The agent index to fix (distances will be computed from this agent to all others).')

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

    # Filter by Range (if specified for swept parameter)
    if args.swept_powers:
        powers = parse_range_string(args.swept_powers)
        target_values = generate_exponential_values(args.swept_base, powers)

        mask = np.zeros(len(df), dtype=bool)
        for val in target_values:
            mask |= np.isclose(df[args.swept_param], val, rtol=1e-5)

        df = df[mask]
        print(f"Filtered data to {len(df)} rows using swept-powers {args.swept_powers} (base {args.swept_base}).")

    # Filter by specific values for fixed parameters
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

        # Validate fixed_agent
        if args.fixed_agent >= M or args.fixed_agent < 0:
            print(f"Warning: Fixed agent {args.fixed_agent} is out of bounds for M={M}. Skipping.")
            continue

        # Get unique values of swept parameter
        swept_values = sorted(group[args.swept_param].unique())

        if len(swept_values) == 0:
            print(f"Warning: No swept parameter values found for group {name}. Skipping.")
            continue

        # Get all agent indices (including fixed agent for reference)
        all_agents = list(range(M))

        # Prepare data for plotting
        # Structure: {swept_value: {agent_idx: distance}}
        plot_data = {val: {} for val in swept_values}

        for _, row in group.iterrows():
            swept_val = row[args.swept_param]

            # Reconstruct F-matrix
            F_mat = columns_to_f_matrix(row, M)

            # Compute Distance Matrix
            dist_mat = compute_f_distance(F_mat, method=dist_method)

            # Extract distances from fixed_agent to all agents (including itself)
            for agent in all_agents:
                dist = dist_mat[args.fixed_agent, agent]
                plot_data[swept_val][agent] = dist

        # Check if we have data
        if not any(plot_data.values()):
            continue

        # Plotting
        plt.figure(figsize=(10, 6))

        # Determine center agent for color coding
        center = M // 2

        # Plot each swept parameter value as a line
        for swept_val in swept_values:
            if not plot_data[swept_val]:
                continue

            # Sort by agent index for proper line plotting
            agents_sorted = sorted(plot_data[swept_val].keys())
            distances = [plot_data[swept_val][agent] for agent in agents_sorted]

            label = f"{args.swept_param}={swept_val:.6g}"
            plt.plot(agents_sorted, distances, marker='o', label=label)

        # Add vertical line at fixed agent
        plt.axvline(x=args.fixed_agent, color='red', linestyle='--', alpha=0.7, linewidth=2, label=f'Fixed Agent {args.fixed_agent}')

        # Add vertical line at center agent if it's not the fixed agent
        if center != args.fixed_agent:
            plt.axvline(x=center, color='gray', linestyle='--', alpha=0.5, label=f'Center (Agent {center})')

        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.xlabel('Agent Index')
        plt.ylabel(f"Distance from Agent {args.fixed_agent} ({dist_method})")

        # Set x-axis ticks to integer agent indices
        plt.xticks(all_agents)

        # Create title with fixed parameters
        fixed_param_str = ", ".join([f"{k}={v:.6g}" for k, v in fixed_vals.items()])
        title = f"Distance from Agent {args.fixed_agent} vs Agent Index\n{case}, M={M}, {dist_method}\nFixed: {fixed_param_str}"
        plt.title(title)
        plt.grid(True, which="both", ls="-", alpha=0.2)

        # Construct filename
        fixed_params_name = "-".join(args.fixed_params)
        subdir = os.path.join(args.output_dir, f"Swept-{args.swept_param}_Fixed-{fixed_params_name}", f"M{M}", dist_method, case)
        os.makedirs(subdir, exist_ok=True)

        # Create a filename from the fixed values
        filename_parts = [f"{k}-{v:.6g}" for k, v in fixed_vals.items()]
        filename_parts.append(f"fixed_agent-{args.fixed_agent}")

        filename = "_".join(filename_parts) + ".png"
        filepath = os.path.join(subdir, filename)

        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        # print(f"Saved: {filepath}")

    print(f"Plots saved to {args.output_dir}")

if __name__ == "__main__":
    main()
