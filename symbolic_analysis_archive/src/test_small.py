#!/usr/bin/env python3
"""
Test the symbolic solver with a small case (M=3) to verify correctness
and estimate computation time.
"""

from solve_stationary import (
    solve_stationary_state,
    save_results
)
from pathlib import Path
import time


def main():
    """
    Test with M=3 agents.
    """
    M = 3  # Small case for testing
    output_dir = Path(__file__).parent.parent / 'results' / 'test'

    # Test one configuration
    prestige = False
    centralized_neologism = False

    print("=" * 80)
    print(f"Testing with M={M} agents")
    print(f"Configuration: prestige={prestige}, centralized_neologism={centralized_neologism}")
    print("=" * 80)

    start_time = time.time()

    try:
        Phi_solution, params = solve_stationary_state(
            M=M,
            prestige=prestige,
            centralized_neologism=centralized_neologism
        )

        elapsed_time = time.time() - start_time
        print(f"\nSolved in {elapsed_time:.2f} seconds")

        save_results(
            Phi_solution=Phi_solution,
            params=params,
            prestige=prestige,
            centralized_neologism=centralized_neologism,
            output_dir=output_dir
        )

        print("\nSample solution elements:")
        print(f"Φ_00 = {Phi_solution[0, 0]}")
        print(f"Φ_01 = {Phi_solution[0, 1]}")
        print(f"Φ_11 = {Phi_solution[1, 1]}")

        # Estimate time for M=7
        # M=7 has 28 variables (7*8/2), M=3 has 6 variables (3*4/2)
        # Complexity is roughly O(n^3) for linear systems
        ratio = (28 / 6) ** 3
        estimated_time_M7 = elapsed_time * ratio
        print(f"\nEstimated time for M=7: {estimated_time_M7:.2f} seconds ({estimated_time_M7/60:.2f} minutes)")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
