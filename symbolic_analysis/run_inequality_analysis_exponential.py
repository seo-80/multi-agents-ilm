#!/usr/bin/env python3
"""
Run distance inequality analysis for all cases using exponential grid.

This script analyzes E[d_12] > E[d_13] for all 4 cases using an exponential
grid that focuses on small m and alpha around 1.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from solve_distance_inequality import analyze_distance_inequality

def main():
    """Run inequality analysis for all cases."""

    # Configuration
    M = 3
    pair1 = (1, 2)  # d_12: endpoint to center
    pair2 = (1, 3)  # d_13: endpoint to endpoint

    cases = ['case1', 'case2', 'case3', 'case4']

    print("="*80)
    print("Distance Inequality Analysis with Exponential Grid")
    print("="*80)
    print(f"\nAnalyzing: E[d_{{{pair1[0]},{pair1[1]}}}] > E[d_{{{pair2[0]},{pair2[1]}}}]")
    print(f"Agent pairs: d_12 (endpoint-center) vs d_13 (endpoint-endpoint)")
    print(f"\nGrid configuration:")
    print(f"  α values: 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16 (exponential around 1)")
    print(f"  m values: 1, 1/2, 1/4, 1/8, 1/16, 1/32 (exponential, small values)")
    print(f"  Total: 6 × 9 = 54 grid points")
    print()

    for case_name in cases:
        print("\n" + "="*80)
        print(f"Processing {case_name.upper()}")
        print("="*80)

        try:
            result = analyze_distance_inequality(
                M=M,
                case_name=case_name,
                pair1=pair1,
                pair2=pair2
            )

            # Print summary
            mask = result['numerical_analysis']['mask']
            total = mask.size
            positive = int(mask.sum())

            print(f"\nSummary for {case_name}:")
            print(f"  Grid points where E[d_12] > E[d_13]: {positive}/{total} ({100*positive/total:.1f}%)")
            print(f"  Grid points where E[d_12] ≤ E[d_13]: {total-positive}/{total} ({100*(total-positive)/total:.1f}%)")

        except Exception as e:
            print(f"\nERROR processing {case_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*80)
    print("All cases completed!")
    print("="*80)
    print("\nResults saved to: symbolic_analysis/results/")
    print("  - Markdown files: M3_<case>_inequality_d12_vs_d13.md")
    print("  - Plots: M3_<case>_inequality_d12_vs_d13.png")

if __name__ == "__main__":
    main()
