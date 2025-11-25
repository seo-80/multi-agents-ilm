"""
Manually calculate expected distances from stationary distribution.
"""

# From symbolic analysis debug output:
states_description = [
    "frozenset({frozenset({1, 2, 3})})",  # All same
    "frozenset({frozenset({1}), frozenset({2, 3})})",  # 1 alone
    "frozenset({frozenset({2}), frozenset({1, 3})})",  # 2 alone
    "frozenset({frozenset({3}), frozenset({1, 2})})",  # 3 alone
    "frozenset({frozenset({3}), frozenset({2}), frozenset({1})})"  # All different
]

pi = [0.864299, 0.043883, 0.043432, 0.043883, 0.004502]

print("="*80)
print("Manual Distance Calculation from Stationary Distribution")
print("="*80)

# For each pair, calculate E[d_ij]
pairs = [(1,2), (1,3), (2,3)]

for i, j in pairs:
    print(f"\n[E[d_{{{i},{j}}}]]")
    expected_dist = 0.0

    for state_idx, state_desc in enumerate(states_description):
        # Parse state to determine if i and j are in same block
        same_block = False

        if state_idx == 0:  # All same
            same_block = True
            d_ij = 0
        elif state_idx == 1:  # {1}, {2,3}
            if i == 1 or j == 1:
                if (i == 1 and j == 1):
                    same_block = True
                    d_ij = 0
                else:
                    same_block = False
                    d_ij = 1
            else:  # both in {2,3}
                same_block = True
                d_ij = 0
        elif state_idx == 2:  # {2}, {1,3}
            if i == 2 or j == 2:
                if (i == 2 and j == 2):
                    same_block = True
                    d_ij = 0
                else:
                    same_block = False
                    d_ij = 1
            else:  # both in {1,3}
                same_block = True
                d_ij = 0
        elif state_idx == 3:  # {3}, {1,2}
            if i == 3 or j == 3:
                if (i == 3 and j == 3):
                    same_block = True
                    d_ij = 0
                else:
                    same_block = False
                    d_ij = 1
            else:  # both in {1,2}
                same_block = True
                d_ij = 0
        elif state_idx == 4:  # All different
            same_block = False
            d_ij = 1

        contribution = pi[state_idx] * d_ij
        expected_dist += contribution

        status = "same block" if same_block else "different blocks"
        print(f"  State {state_idx}: {status}, d={d_ij}, π={pi[state_idx]:.6f}, contrib={contribution:.6f}")

    print(f"  → E[d_{{{i},{j}}}] = {expected_dist:.8f}")

# Compare with symbolic predictions
print("\n" + "="*80)
print("Comparison with Symbolic Predictions")
print("="*80)
print("From symbolic formulas (m=0.01, alpha=0.001):")
print("  E[d_{1,2}] = 0.09181727")
print("  E[d_{1,3}] = 0.09226863")
print("  E[d_{2,3}] = 0.09181727")
