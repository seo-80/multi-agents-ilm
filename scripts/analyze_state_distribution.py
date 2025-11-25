"""
Analyze state distribution from simulation and compare with theoretical values.

This script:
1. Reads state_*.npy files from simulation
2. Converts each state to a set partition (same format as symbolic analysis)
3. Counts frequency of each partition in simulation
4. Compares with theoretical stationary distribution π from symbolic analysis
"""

import sys
import os
import numpy as np
import glob
from collections import Counter
from typing import FrozenSet, Dict, Tuple
import argparse

# Add symbolic_analysis/src to path
sys.path.insert(0, 'symbolic_analysis/src')
from m_agent_stationary_symbolic import load_results_by_case


def state_to_partition(state: np.ndarray) -> FrozenSet[FrozenSet[int]]:
    """
    Convert simulation state to set partition.

    Args:
        state: numpy array of shape (agents_count, N_i, 3)
               Each agent has N_i data points, each with (x, y, z) coordinates

    Returns:
        Set partition as frozenset of frozensets
        Agent indices are 1-indexed (to match symbolic analysis)

    Example:
        If agents 0 and 1 have identical data, and agent 2 has different data:
        Returns: frozenset({frozenset({1, 2}), frozenset({3})})
    """
    agents_count = state.shape[0]

    # Convert each agent's data to a hashable representation (sorted tuple of tuples)
    agent_data = []
    for i in range(agents_count):
        # Get all data points for this agent
        data_points = [tuple(point) for point in state[i]]
        # Sort to ensure consistent representation
        data_signature = tuple(sorted(data_points))
        agent_data.append(data_signature)

    # Group agents with identical data
    data_to_agents = {}
    for agent_idx, data_sig in enumerate(agent_data):
        if data_sig not in data_to_agents:
            data_to_agents[data_sig] = []
        data_to_agents[data_sig].append(agent_idx + 1)  # 1-indexed

    # Create partition (frozenset of frozensets)
    blocks = [frozenset(agents) for agents in data_to_agents.values()]
    partition = frozenset(blocks)

    return partition


def partition_to_string(partition: FrozenSet[FrozenSet[int]]) -> str:
    """
    Convert partition to readable string.

    Example: frozenset({frozenset({1, 2}), frozenset({3})}) -> "{1,2}|{3}"
    """
    sorted_blocks = sorted([sorted(list(block)) for block in partition])
    block_strs = ['{' + ','.join(map(str, block)) + '}' for block in sorted_blocks]
    return '|'.join(block_strs)


def analyze_state_distribution(
    simulation_dir: str,
    M: int,
    case_name: str,
    m_val: float,
    alpha_val: float,
    skip: int = 0
) -> Dict:
    """
    Analyze state distribution from simulation and compare with theory.

    Args:
        simulation_dir: Directory containing state_*.npy files
        M: Number of agents
        case_name: Case identifier (e.g., "case4")
        m_val: Coupling strength value
        alpha_val: Innovation parameter value
        skip: Number of initial files to skip (burn-in)

    Returns:
        Dictionary with analysis results
    """
    print("="*80)
    print("State Distribution Analysis")
    print("="*80)
    print(f"\nSimulation directory: {simulation_dir}")
    print(f"Parameters: M={M}, m={m_val}, α={alpha_val}")
    print(f"Burn-in (skip): {skip} steps")

    # Load state files
    state_files = sorted(
        glob.glob(os.path.join(simulation_dir, "state_*.npy")),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split('_')[1])
    )

    if not state_files:
        raise FileNotFoundError(f"No state files found in {simulation_dir}")

    # Apply skip
    state_files = state_files[skip:]
    print(f"\nTotal state files: {len(state_files)}")

    # Load symbolic results
    print(f"\n[Loading Symbolic Analysis Results]")
    results = load_results_by_case(M, case_name)
    symbolic_states = results['states']
    pi_symbolic = results['pi']

    print(f"Number of theoretical states: {len(symbolic_states)}")

    # Get actual symbol objects for substitution
    W = results['W']
    all_symbols = W.free_symbols
    m_sym = None
    alpha_sym = None
    for sym in all_symbols:
        if str(sym) == 'm':
            m_sym = sym
        elif str(sym) == 'alpha':
            alpha_sym = sym

    # Also check in pi
    if m_sym is None or alpha_sym is None:
        for expr in pi_symbolic:
            if hasattr(expr, 'free_symbols'):
                for sym in expr.free_symbols:
                    if str(sym) == 'm' and m_sym is None:
                        m_sym = sym
                    elif str(sym) == 'alpha' and alpha_sym is None:
                        alpha_sym = sym

    # Evaluate theoretical π
    print(f"\n[Theoretical Stationary Distribution]")
    theoretical_pi = {}
    for idx, state in enumerate(symbolic_states):
        prob_expr = pi_symbolic[idx]
        prob_val = float(prob_expr.subs({m_sym: m_val, alpha_sym: alpha_val}).n())
        theoretical_pi[state] = prob_val
        print(f"  π_{idx} ({partition_to_string(state)}): {prob_val:.6f}")

    # Count states in simulation
    print(f"\n[Analyzing Simulation States]")
    state_counter = Counter()

    print("Processing state files...")
    for i, state_file in enumerate(state_files):
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{len(state_files)} files...")

        state = np.load(state_file)
        partition = state_to_partition(state)
        state_counter[partition] += 1

    total_count = sum(state_counter.values())
    print(f"\nTotal states analyzed: {total_count}")

    # Calculate empirical frequencies
    print(f"\n[Empirical State Frequencies]")
    empirical_pi = {}
    for state, count in state_counter.items():
        freq = count / total_count
        empirical_pi[state] = freq
        state_str = partition_to_string(state)
        print(f"  {state_str}: {freq:.6f} (count: {count})")

    # Compare with theory
    print(f"\n{'='*80}")
    print("Comparison: Simulation vs Theory")
    print("="*80)
    print(f"{'State':<20} {'Simulation':<15} {'Theory':<15} {'Abs Error':<15} {'Rel Error (%)':<15}")
    print("-"*80)

    results_comparison = []
    for state in symbolic_states:
        state_str = partition_to_string(state)
        sim_freq = empirical_pi.get(state, 0.0)
        theo_freq = theoretical_pi[state]
        abs_error = abs(sim_freq - theo_freq)
        rel_error = abs_error / theo_freq * 100 if theo_freq > 0 else float('inf')

        print(f"{state_str:<20} {sim_freq:<15.6f} {theo_freq:<15.6f} {abs_error:<15.6f} {rel_error:<15.2f}")

        results_comparison.append({
            'state': state,
            'state_str': state_str,
            'simulation': sim_freq,
            'theory': theo_freq,
            'abs_error': abs_error,
            'rel_error': rel_error
        })

    # Check for unexpected states
    unexpected_states = set(empirical_pi.keys()) - set(symbolic_states)
    if unexpected_states:
        print(f"\n⚠ WARNING: Found {len(unexpected_states)} unexpected states:")
        for state in unexpected_states:
            state_str = partition_to_string(state)
            freq = empirical_pi[state]
            print(f"  {state_str}: {freq:.6f}")

    # Summary statistics
    print(f"\n{'='*80}")
    print("Summary Statistics")
    print("="*80)

    abs_errors = [r['abs_error'] for r in results_comparison]
    rel_errors = [r['rel_error'] for r in results_comparison if r['rel_error'] != float('inf')]

    print(f"Mean absolute error: {np.mean(abs_errors):.6f}")
    print(f"Max absolute error:  {np.max(abs_errors):.6f}")
    print(f"Mean relative error: {np.mean(rel_errors):.2f}%")
    print(f"Max relative error:  {np.max(rel_errors):.2f}%")

    # Check if sum of probabilities equals 1
    sim_total = sum(empirical_pi.values())
    theo_total = sum(theoretical_pi.values())
    print(f"\nSum of simulation probabilities: {sim_total:.10f}")
    print(f"Sum of theoretical probabilities: {theo_total:.10f}")

    # Conclusion
    print(f"\n{'='*80}")
    max_rel_error = np.max(rel_errors)
    mean_rel_error = np.mean(rel_errors)

    if max_rel_error < 1.0:
        print("✓ EXCELLENT: Simulation matches theory within 1%")
    elif max_rel_error < 5.0:
        print("✓ GOOD: Simulation matches theory within 5%")
    elif max_rel_error < 10.0 and mean_rel_error < 5.0:
        print("✓ ACCEPTABLE: Mean error < 5%, max error < 10%")
    else:
        print("✗ POOR AGREEMENT: Large discrepancy detected")
        print("  → Check convergence time or implementation")

    print("="*80)

    return {
        'empirical_pi': empirical_pi,
        'theoretical_pi': theoretical_pi,
        'comparison': results_comparison,
        'total_count': total_count,
        'unexpected_states': unexpected_states
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Analyze state distribution from simulation'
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
                       help='Number of initial files to skip for burn-in (default: 1000)')

    args = parser.parse_args()

    analyze_state_distribution(
        simulation_dir=args.simulation_dir,
        M=args.M,
        case_name=args.case,
        m_val=args.m,
        alpha_val=args.alpha,
        skip=args.skip
    )


if __name__ == "__main__":
    main()
