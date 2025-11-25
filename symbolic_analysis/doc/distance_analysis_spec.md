# Distance Analysis Specification

## Overview

This document specifies the behavior and usage of two test scripts for analyzing expected distances between agents in the multi-agent infinite alleles model:

- `test_distance_analysis.py`: Computes pairwise expected distances for all agents
- `test_inequality.py`: Analyzes inequalities between expected distances of different agent pairs

## test_distance_analysis.py

### Purpose

Computes symbolic expressions for expected distances E[d_ij] between all agent pairs (i,j) under the stationary distribution, for each of the four model cases.

### Dependencies

- **Module**: `symbolic_analysis/src/analyze_distances.py`
- **Function**: `analyze_distances_from_results(M, case_name)`
- **Prerequisite**: Stationary distribution results from `test_m_agent_stationary.py`

### Command Line Interface

```bash
# Analyze all cases for M=3 agents
python symbolic_analysis/test_distance_analysis.py

# Analyze single case for M=3
python symbolic_analysis/test_distance_analysis.py <case>

# Analyze all cases for M=3 (explicit)
python symbolic_analysis/test_distance_analysis.py all

# Analyze with custom M and specific case
python symbolic_analysis/test_distance_analysis.py <M> <case>

# Analyze all cases with custom M
python symbolic_analysis/test_distance_analysis.py <M> all
```

**Valid case names**: `case1`, `case2`, `case3`, `case4`, `all`

### Examples

```bash
# Default: all cases, M=3
python symbolic_analysis/test_distance_analysis.py

# Single case analysis
python symbolic_analysis/test_distance_analysis.py case1

# Custom M with all cases
python symbolic_analysis/test_distance_analysis.py 3 all

# Custom M with specific case
python symbolic_analysis/test_distance_analysis.py 5 case2
```

### Output

For each analyzed case, generates:

**File**: `symbolic_analysis/results/M{M}_{case}_distances.md`

**Contents**:
- Symbolic expressions for all pairwise expected distances E[d_ij]
- Average expected distance across all pairs
- Expressions in terms of parameters m (coupling strength) and α (innovation rate)

### Functions

#### `test_all_cases(M: int = 3)`

Analyzes distances for all four cases (case1 through case4).

**Parameters**:
- `M` (int): Number of agents (default: 3)

**Behavior**:
1. Iterates through all four cases
2. Calls `analyze_distances_from_results()` for each case
3. Handles errors gracefully (missing results files, computation errors)
4. Prints summary of successful/failed analyses

**Error Handling**:
- `FileNotFoundError`: Prompts user to run `test_m_agent_stationary.py` first
- Other exceptions: Prints traceback for debugging

#### `test_single_case(M: int, case_name: str)`

Analyzes distances for a single specified case.

**Parameters**:
- `M` (int): Number of agents
- `case_name` (str): Case identifier ("case1", "case2", "case3", or "case4")

**Behavior**:
1. Calls `analyze_distances_from_results()` for the specified case
2. Reports output file location
3. Displays summary of symbolic expressions computed

**Error Handling**:
- `FileNotFoundError`: Exits with error message and instructions
- Other exceptions: Prints traceback and exits with status 1

### Expected Workflow

1. Compute stationary distributions:
   ```bash
   python symbolic_analysis/test_m_agent_stationary.py
   ```

2. Analyze distances:
   ```bash
   python symbolic_analysis/test_distance_analysis.py
   ```

3. View results:
   ```bash
   cat symbolic_analysis/results/M3_case1_distances.md
   ```

## test_inequality.py

### Purpose

Analyzes inequalities E[d_ij] > E[d_kl] between expected distances of different agent pairs. Determines parameter conditions under which one pair has greater expected distance than another, and visualizes these conditions.

### Dependencies

- **Module**: `symbolic_analysis/src/solve_distance_inequality.py`
- **Function**: `analyze_distance_inequality(M, case_name, pair1, pair2)`
- **Prerequisite**: Distance analysis results from `test_distance_analysis.py`

### Command Line Interface

```bash
# Test all cases for E[d_12] > E[d_13]
python symbolic_analysis/test_inequality.py

# Test single case for E[d_12] > E[d_13]
python symbolic_analysis/test_inequality.py <case>

# Test all cases (explicit)
python symbolic_analysis/test_inequality.py all

# Custom inequality E[d_ij] > E[d_kl]
python symbolic_analysis/test_inequality.py <case> <i> <j> <k> <l>
```

**Valid case names**: `case1`, `case2`, `case3`, `case4`, `all`

### Examples

```bash
# Default: all cases for d_12 vs d_13
python symbolic_analysis/test_inequality.py

# Single case
python symbolic_analysis/test_inequality.py case1

# Custom inequality: E[d_12] > E[d_23] in case2
python symbolic_analysis/test_inequality.py case2 1 2 2 3

# Custom inequality: E[d_13] > E[d_12] in case4
python symbolic_analysis/test_inequality.py case4 1 3 1 2
```

### Output

For each analyzed inequality, generates:

**Files**:
1. `symbolic_analysis/results/M{M}_{case}_inequality_d{i}{j}_vs_d{k}{l}.md`
   - Symbolic analysis of the inequality
   - Simplification of E[d_ij] - E[d_kl]
   - Parameter conditions for inequality to hold

2. `symbolic_analysis/results/M{M}_{case}_inequality_d{i}{j}_vs_d{k}{l}.png`
   - Visualization of parameter regions where inequality holds
   - 2D plot in (m, α) parameter space
   - Color-coded regions (satisfied/not satisfied)

### Functions

#### `test_case1_d12_vs_d13()`, `test_case2_d12_vs_d13()`, `test_case3_d12_vs_d13()`, `test_case4_d12_vs_d13()`

Pre-defined test functions for the default inequality E[d_12] > E[d_13] in each case.

**Returns**: Analysis result dictionary from `analyze_distance_inequality()`

**Case Descriptions**:
- **Case 1**: Symmetric bidirectional + uniform innovation
  - Compares neighbor distance (1-2) vs non-neighbor distance (1-3)

- **Case 2**: Center-prestige (outward) + uniform innovation
  - Agent 2 is center
  - Compares edge-center (1-2) vs edge-edge (1-3)

- **Case 3**: Symmetric bidirectional + center-only innovation
  - Only agent 2 creates innovations
  - Neighbor vs non-neighbor with centralized innovation

- **Case 4**: Center-prestige + center-only innovation
  - Agent 2 is both prestige center and sole innovator
  - Combined effect of network structure and innovation pattern

#### `test_all_cases()`

Tests all four cases for the inequality E[d_12] > E[d_13].

**Returns**: Dictionary of results keyed by case name

**Behavior**:
1. Calls each case-specific test function
2. Collects results and handles errors
3. Prints summary of analyses
4. Lists output files generated

#### `test_custom_inequality(case: str, i: int, j: int, k: int, l: int)`

Tests arbitrary inequality E[d_ij] > E[d_kl] for a specified case.

**Parameters**:
- `case` (str): Case name (case1, case2, case3, or case4)
- `i, j` (int): First agent pair
- `k, l` (int): Second agent pair

**Behavior**:
- Ensures pairs are in canonical form (min, max)
- Calls `analyze_distance_inequality()` with specified parameters

**Returns**: Analysis result dictionary

### Interpretation of Results

#### Inequality Satisfaction

The analysis determines when E[d_ij] > E[d_kl] by:
1. Computing difference: Δ = E[d_ij] - E[d_kl]
2. Simplifying symbolic expression
3. Solving Δ > 0 for parameters (m, α)

#### Visualization

Generated plots show parameter space regions:
- **Satisfied region**: E[d_ij] > E[d_kl] holds
- **Not satisfied region**: E[d_ij] ≤ E[d_kl]
- **Boundary**: E[d_ij] = E[d_kl]

Typical parameter ranges:
- m (coupling strength): [0, 1]
- α (innovation rate): [0, 1]

### Expected Workflow

1. Compute stationary distributions:
   ```bash
   python symbolic_analysis/test_m_agent_stationary.py
   ```

2. Analyze distances:
   ```bash
   python symbolic_analysis/test_distance_analysis.py
   ```

3. Analyze inequalities:
   ```bash
   python symbolic_analysis/test_inequality.py
   ```

4. View results:
   ```bash
   cat symbolic_analysis/results/M3_case1_inequality_d12_vs_d13.md
   open symbolic_analysis/results/M3_case1_inequality_d12_vs_d13.png
   ```

## Common Concepts

### The Four Cases

All test scripts operate on four model variants:

| Case | Network | Innovation | Description |
|------|---------|------------|-------------|
| case1 | Symmetric bidirectional | Uniform | All agents interact symmetrically, all innovate equally |
| case2 | Center prestige (outward) | Uniform | Center influences edges, all innovate equally |
| case3 | Symmetric bidirectional | Centralized | Symmetric interaction, only center innovates |
| case4 | Center prestige | Centralized | Center prestige + center-only innovation |

### Agent Configuration for M=3

In the 3-agent system:
- **Agent 1**: Left edge agent
- **Agent 2**: Center agent
- **Agent 3**: Right edge agent

**Network structure**:
- Case 1, 3 (symmetric): 1 ↔ 2 ↔ 3 (bidirectional)
- Case 2, 4 (outward): 2 → 1, 2 → 3 (center to edges)

### Expected Distance

**Definition**: E[d_ij] = probability that agents i and j are in different blocks under the stationary distribution.

**Interpretation**:
- E[d_ij] = 0: Agents always in same state
- E[d_ij] = 1: Agents always in different states
- 0 < E[d_ij] < 1: Probabilistic coupling

Higher coupling strength (m) and lower innovation (α) typically decrease distances.

## Error Handling

### Missing Results Files

If results files are not found, scripts provide clear instructions:
```
✗ CASE1 failed: Results file not found
  Please run: python test_m_agent_stationary.py
```

**Solution**: Run prerequisite scripts in order:
1. `test_m_agent_stationary.py` → stationary distributions
2. `test_distance_analysis.py` → expected distances
3. `test_inequality.py` → inequality analysis

### Invalid Arguments

Scripts validate command-line arguments and print usage information on errors.

### Computation Errors

Unexpected errors print full traceback for debugging while allowing other cases to complete.

## Performance Considerations

### Computational Complexity

- **State space size**: Bell number B_M
  - M=3: 5 states
  - M=4: 15 states
  - M=5: 52 states
  - M=7: 877 states

- **Distance analysis**: O(B_M²) - all pairwise distances
- **Inequality analysis**: Symbolic solving (varies by expression complexity)

### Recommended Usage

- For M ≤ 5: All analyses feasible
- For M > 5: Symbolic computation may become very slow or intractable
- Consider numerical approaches for large M

## Output File Organization

```
symbolic_analysis/results/
├── M3_case1.pkl                           # Stationary distribution (pickle)
├── M3_case1.md                            # Stationary distribution (human-readable)
├── M3_case1_distances.md                  # Expected distances
├── M3_case1_inequality_d12_vs_d13.md      # Inequality analysis
├── M3_case1_inequality_d12_vs_d13.png     # Inequality visualization
├── M3_case2.pkl
├── M3_case2.md
├── M3_case2_distances.md
├── M3_case2_inequality_d12_vs_d13.md
├── M3_case2_inequality_d12_vs_d13.png
└── ...
```

## References

See `CLAUDE.md` for overall project architecture and `symbolic_analysis/README.md` for module documentation.
