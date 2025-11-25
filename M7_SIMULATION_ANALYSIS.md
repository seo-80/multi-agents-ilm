# M=7 Simulation vs M=3 Symbolic Analysis: Distance Discrepancy

## Summary

The M=7 numerical simulation shows **OPPOSITE distance ordering** compared to M=3 symbolic analysis for case4 (outward flow + centralized innovation).

## Key Findings

### 1. Distance Metrics are Equivalent

- **Symbolic**: d_ij = 0 (same variant) or 1 (different variants)
- **Simulation (N_i=1)**: Manhattan distance = 0 (same) or 2 (different)
- **Normalization**: Divide simulation distances by 2 to match symbolic metric ✓

### 2. Topology Confirmation

**M=7 Linear Chain:**
```
Agent: 0 --- 1 --- 2 --- 3 --- 4 --- 5 --- 6
                         (center)
```

Distance from center (agent 3) to others:
- Agent 0: 0.2488 (3 hops away)
- Agent 1: 0.1755 (2 hops away)
- Agent 2: 0.0907 (1 hop away, adjacent)
- Agent 4: 0.0899 (1 hop away, adjacent)
- Agent 5: 0.1745 (2 hops away)
- Agent 6: 0.2497 (3 hops away)

Perfect symmetry confirmed ✓

### 3. MAJOR DISCREPANCY: Opposite Distance Ordering

#### M=3 Symbolic Result (from DISTANCE_INEQUALITY_ANALYSIS_CORRECTED.md)

For case4 (outward flow + centralized innovation):
```
E[d_12] < E[d_13]  (ALWAYS, for all α > 0, 0 < m < 1)
```

Where:
- d_12 = endpoint (agent 1) to center (agent 2)
- d_13 = endpoint (agent 1) to endpoint (agent 3)

**Interpretation**: Endpoints are MORE synchronized with center than with each other.

#### M=7 Simulation Result

Parameters: m=0.01, α_per_data=0.001, N_i=1

**Endpoint comparison:**
```
E[d_04] = 0.249  (endpoint to center)
E[d_06] = 0.165  (endpoint to endpoint)

→ d_04 > d_06  (OPPOSITE to symbolic!)
```

**Interpretation**: Endpoints are MORE synchronized with each other than with center!

**Adjacent-to-center comparison:**
```
E[d_23] = 0.091  (adjacent to center)
E[d_24] = 0.089  (adjacent to adjacent, across center)

→ d_23 > d_24  (2% difference)
```

**Interpretation**: Agents adjacent to center are MORE synchronized with each other than with center itself.

### 4. Distance Matrix (M=7 Simulation)

```
       0      1      2      3      4      5      6
0  0.000  0.084  0.169  0.249  0.193  0.166  0.165
1  0.084  0.000  0.090  0.176  0.134  0.137  0.165
2  0.169  0.090  0.000  0.091  0.089  0.135  0.193
3  0.249  0.176  0.091  0.000  0.090  0.175  0.250
4  0.193  0.134  0.089  0.090  0.000  0.090  0.171
5  0.166  0.137  0.135  0.175  0.090  0.000  0.086
6  0.165  0.165  0.193  0.250  0.171  0.086  0.000
```

### 5. Pattern Analysis

**Distance increases with network hops:**
- Adjacent pairs (1 hop): ~0.085-0.091
- 2-hop pairs: ~0.134-0.176
- 3-hop pairs (endpoints): ~0.165-0.250

**BUT: Cross-center distances are SMALLER than expected:**
- d_24 = 0.089 (2 hops, crossing center)
- d_13 = 0.176 (2 hops, not crossing center)
- d_06 = 0.165 (6 hops, endpoints)
- d_04 = 0.249 (3 hops, endpoint to center)

**Key insight**: Agents equidistant from center are highly synchronized!

### 6. Possible Explanations for Discrepancy

#### Hypothesis 1: M Dependence
- M=3 only has endpoints and center (no intermediate agents)
- M=7 has rich topology with multiple "levels" from center
- The distance ordering might depend on M

#### Hypothesis 2: Parameter Regime
- Simulation uses m=0.01, α=0.001 (very weak coupling, very rare innovation)
- Symbolic analysis claimed the inequality holds for ALL α > 0, 0 < m < 1
- Perhaps the result is different in the m→0, α→0 limit?

#### Hypothesis 3: Stationary Distribution Not Reached
- Simulation uses 26,682 snapshots
- Perhaps more time steps needed?
- But symmetry is perfect, suggesting equilibrium...

#### Hypothesis 4: Bug in Symbolic Calculation
- The transition probability calculation was recently fixed
- Should verify M=3 symbolic results with simulation

#### Hypothesis 5: Bug in Simulation
- Distance calculation might have issues
- Should verify with manual inspection

## Recommendations

1. **Run M=3 simulation** with same parameters to compare with symbolic
2. **Run M=5 symbolic** (52 states, feasible) to see if pattern changes
3. **Verify M=3 symbolic** results numerically
4. **Check convergence** of M=7 simulation (plot distances vs time)
5. **Test different parameter regimes** (larger m, larger α)

## Data Sources

- **M=7 Simulation**: `data/naive_simulation/raw/outward_flow-nonzero_alpha_center_fr_0.01_agents_7_N_i_1_alpha_0.001/`
  - 26,682 distance matrix snapshots
  - Parameters: m=0.01, alpha_per_data=0.001, N_i=1

- **M=3 Symbolic**: `symbolic_analysis/results/M3_case4.pkl`
  - Analytical stationary distribution
  - Case4: outward flow + centralized innovation

## Status

- ✓ Distance metrics verified as equivalent (with normalization)
- ✓ Topology confirmed
- ✓ Symmetry verified
- ⚠️ **MAJOR DISCREPANCY IDENTIFIED: Opposite distance ordering between M=7 simulation and M=3 symbolic**
- ❌ Root cause not yet determined

---

**Date**: 2025-11-05
**Analysis**: Full M=7 simulation distance matrix with 26,682 snapshots
