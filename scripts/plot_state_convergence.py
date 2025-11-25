"""
Plot cumulative average of state frequencies to check convergence.

This script visualizes how the empirical state distribution converges
to the theoretical stationary distribution over time.
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import glob
from collections import Counter
from typing import FrozenSet, Dict, List
import argparse

# Add symbolic_analysis/src to path
sys.path.insert(0, 'symbolic_analysis/src')
from m_agent_stationary_symbolic import load_results_by_case


def state_to_partition(state: np.ndarray) -> FrozenSet[FrozenSet[int]]:
    """
    Convert simulation state to set partition.

    Args:
        state: numpy array of shape (agents_count, N_i, 3)

    Returns:
        Set partition as frozenset of frozensets (1-indexed)
    """
    agents_count = state.shape[0]

    # Convert each agent's data to a hashable representation
    agent_data = []
    for i in range(agents_count):
        data_points = [tuple(point) for point in state[i]]
        data_signature = tuple(sorted(data_points))
        agent_data.append(data_signature)

    # Group agents with identical data
    data_to_agents = {}
    for agent_idx, data_sig in enumerate(agent_data):
        if data_sig not in data_to_agents:
            data_to_agents[data_sig] = []
        data_to_agents[data_sig].append(agent_idx + 1)  # 1-indexed

    # Create partition
    blocks = [frozenset(agents) for agents in data_to_agents.values()]
    partition = frozenset(blocks)

    return partition


def partition_to_string(partition: FrozenSet[FrozenSet[int]]) -> str:
    """Convert partition to readable string."""
    sorted_blocks = sorted([sorted(list(block)) for block in partition])
    block_strs = ['{' + ','.join(map(str, block)) + '}' for block in sorted_blocks]
    return '|'.join(block_strs)


def plot_convergence(
    simulation_dir: str,
    M: int,
    case_name: str,
    m_val: float,
    alpha_val: float,
    skip: int = 0,
    output_dir: str = None
):
    """
    Plot cumulative average of state frequencies.

    Args:
        simulation_dir: Directory containing state_*.npy files
        M: Number of agents
        case_name: Case identifier
        m_val: Coupling strength value
        alpha_val: Innovation parameter value
        skip: Number of initial files to skip
        output_dir: Output directory for plots
    """
    print("="*80)
    print("State Convergence Analysis")
    print("="*80)
    print(f"\nSimulation directory: {simulation_dir}")
    print(f"Parameters: M={M}, m={m_val}, α={alpha_val}")
    print(f"Burn-in (skip): {skip} steps")

    # Set output directory
    if output_dir is None:
        output_dir = simulation_dir.replace('/raw/', '/fig/')
    os.makedirs(output_dir, exist_ok=True)

    # Load state files
    state_files = sorted(
        glob.glob(os.path.join(simulation_dir, "state_*.npy")),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split('_')[1])
    )

    if not state_files:
        raise FileNotFoundError(f"No state files found in {simulation_dir}")

    print(f"\nTotal state files before skip: {len(state_files)}")

    # Apply skip
    state_files = state_files[skip:]
    print(f"State files after skip: {len(state_files)}")

    # Load symbolic results
    print(f"\n[Loading Symbolic Analysis Results]")
    results = load_results_by_case(M, case_name)
    symbolic_states = results['states']
    pi_symbolic = results['pi']

    # Get symbols
    W = results['W']
    all_symbols = W.free_symbols
    m_sym = None
    alpha_sym = None
    for sym in all_symbols:
        if str(sym) == 'm':
            m_sym = sym
        elif str(sym) == 'alpha':
            alpha_sym = sym

    if m_sym is None or alpha_sym is None:
        for expr in pi_symbolic:
            if hasattr(expr, 'free_symbols'):
                for sym in expr.free_symbols:
                    if str(sym) == 'm' and m_sym is None:
                        m_sym = sym
                    elif str(sym) == 'alpha' and alpha_sym is None:
                        alpha_sym = sym

    # Evaluate theoretical π
    theoretical_pi = {}
    state_to_name = {}
    for idx, state in enumerate(symbolic_states):
        prob_expr = pi_symbolic[idx]
        prob_val = float(prob_expr.subs({m_sym: m_val, alpha_sym: alpha_val}).n())
        theoretical_pi[state] = prob_val
        state_to_name[state] = partition_to_string(state)

    print(f"\nTheoretical state probabilities:")
    for state in symbolic_states:
        print(f"  {state_to_name[state]}: {theoretical_pi[state]:.6f}")

    # Process states and compute cumulative average
    print(f"\n[Computing Cumulative Averages]")

    # Initialize counters for each state
    state_counts = {state: [] for state in symbolic_states}
    cumulative_freqs = {state: [] for state in symbolic_states}

    total_count = 0

    print("Processing state files...")
    for i, state_file in enumerate(state_files):
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{len(state_files)} files...")

        state = np.load(state_file)
        partition = state_to_partition(state)

        total_count += 1

        # Update counts
        for s in symbolic_states:
            if s == partition:
                state_counts[s].append(state_counts[s][-1] + 1 if state_counts[s] else 1)
            else:
                state_counts[s].append(state_counts[s][-1] if state_counts[s] else 0)

        # Compute cumulative frequencies
        for s in symbolic_states:
            freq = state_counts[s][-1] / total_count
            cumulative_freqs[s].append(freq)

    print(f"Total states processed: {total_count}")

    # Create plots
    print(f"\n[Creating Plots]")

    # Time steps (x-axis)
    time_steps = np.arange(1, len(state_files) + 1) + skip

    # Plot 1: All states together
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, len(symbolic_states)))

    for idx, state in enumerate(symbolic_states):
        state_name = state_to_name[state]
        theo_prob = theoretical_pi[state]
        cum_freq = cumulative_freqs[state]

        # Plot cumulative frequency
        ax.plot(time_steps, cum_freq,
                label=f'{state_name} (sim)',
                color=colors[idx], linewidth=1.5, alpha=0.8)

        # Plot theoretical value as horizontal line
        ax.axhline(y=theo_prob,
                   color=colors[idx], linestyle='--', linewidth=1.5,
                   label=f'{state_name} (theory)', alpha=0.8)

    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('Cumulative Average Frequency', fontsize=12)
    ax.set_title(f'State Distribution Convergence (M={M}, m={m_val}, α={alpha_val})',
                 fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'state_convergence_all.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()

    # Plot 2: Individual plots for each state (to see details)
    n_states = len(symbolic_states)
    fig, axes = plt.subplots(n_states, 1, figsize=(12, 3*n_states))

    if n_states == 1:
        axes = [axes]

    for idx, state in enumerate(symbolic_states):
        ax = axes[idx]
        state_name = state_to_name[state]
        theo_prob = theoretical_pi[state]
        cum_freq = cumulative_freqs[state]

        # Plot cumulative frequency
        ax.plot(time_steps, cum_freq,
                label='Simulation',
                color='blue', linewidth=1.5)

        # Plot theoretical value
        ax.axhline(y=theo_prob,
                   color='red', linestyle='--', linewidth=1.5,
                   label='Theory', alpha=0.8)

        # Calculate final error
        final_freq = cum_freq[-1]
        final_error = abs(final_freq - theo_prob) / theo_prob * 100

        ax.set_xlabel('Time Step', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title(f'State {state_name}: π={theo_prob:.6f}, '
                     f'Final={final_freq:.6f}, Error={final_error:.2f}%',
                     fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'state_convergence_individual.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()

    # Plot 3: Relative error over time
    fig, ax = plt.subplots(figsize=(12, 8))

    for idx, state in enumerate(symbolic_states):
        state_name = state_to_name[state]
        theo_prob = theoretical_pi[state]
        cum_freq = cumulative_freqs[state]

        # Calculate relative error
        rel_errors = [abs(f - theo_prob) / theo_prob * 100 for f in cum_freq]

        ax.plot(time_steps, rel_errors,
                label=state_name,
                color=colors[idx], linewidth=1.5, alpha=0.8)

    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('Relative Error (%)', fontsize=12)
    ax.set_title(f'Convergence Error over Time (M={M}, m={m_val}, α={alpha_val})',
                 fontsize=14)
    ax.set_yscale('log')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'state_convergence_error.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close()

    # Print final statistics
    print(f"\n{'='*80}")
    print("Final Statistics")
    print("="*80)
    print(f"{'State':<20} {'Theory':<12} {'Simulation':<12} {'Error (%)':<12}")
    print("-"*80)

    for state in symbolic_states:
        state_name = state_to_name[state]
        theo_prob = theoretical_pi[state]
        final_freq = cumulative_freqs[state][-1]
        error = abs(final_freq - theo_prob) / theo_prob * 100

        print(f"{state_name:<20} {theo_prob:<12.6f} {final_freq:<12.6f} {error:<12.2f}")

    print("="*80)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Plot state distribution convergence'
    )
    parser.add_argument('--simulation_dir', type=str, required=True,
                       help='Directory containing state_*.npy files')
    parser.add_argument('--M', type=int, default=3,
                       help='Number of agents (default: 3)')
    parser.add_argument('--case', type=str, default='case4',
                       choices=['case1', 'case2', 'case3', 'case4'],
                       help='Case name (default: case4)')
    parser.add_argument('--m', type=float, default=0.01,
                       help='Coupling strength (default: 0.01)')
    parser.add_argument('--alpha', type=float, default=0.001,
                       help='Innovation parameter (default: 0.001)')
    parser.add_argument('--skip', type=int, default=1000,
                       help='Number of initial files to skip (default: 1000)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for plots')

    args = parser.parse_args()

    plot_convergence(
        simulation_dir=args.simulation_dir,
        M=args.M,
        case_name=args.case,
        m_val=args.m,
        alpha_val=args.alpha,
        skip=args.skip,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
