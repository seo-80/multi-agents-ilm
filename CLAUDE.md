# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent infinite alleles model (ILM) for studying language evolution dynamics. The codebase implements both numerical simulations and symbolic (analytical) calculations for studying how linguistic variants spread through agent networks under different interaction patterns and innovation mechanisms.

## Core Architecture

### Three Main Components

1. **Numerical Simulations** (`src/` directory)
   - Agent-based simulations with finite/infinite variant models
   - Markov chain state evolution tracking
   - Network-based data flow between agents
   - Uses Bayesian agents with data pools (N_i items per agent)

2. **Symbolic Analysis - Stationary Distributions** (`symbolic_analysis/` directory)
   - Analytical computation of stationary distributions
   - State space enumeration as set partitions
   - Parent-side mutation model implementation
   - Solves for equilibrium probability π over partition states

3. **IBD Analysis - F-Matrix Symbolic** (`IBD_analysis/` directory)
   - Identity By Descent (IBD) F-matrix symbolic computation
   - Computes equilibrium pairwise genetic/linguistic similarity F[i,j]
   - Analyzes concentric distance patterns
   - Provides both symbolic solutions and numerical verification

### Key Concepts

**State Representation:** Agent states are represented as set partitions where each block contains agents sharing the same linguistic variant.

**Parent-Side Mutation:** Mutations occur at the source during copying. When agent i copies from agent j, mutation happens with probability μ_j (not μ_i). This means:
- Copy probability: `P(i → block) = Σ_j W_ij × (1 - μ_j)` for j in block
- Mutation reception: `P(i receives mutation from j) = W_ij × μ_j`

**Four Model Cases:**
- case1: Symmetric bidirectional + Uniform innovation (all agents innovate equally)
- case2: Center prestige + Uniform innovation (outward flow from center)
- case3: Symmetric bidirectional + Centralized innovation (only center innovates)
- case4: Center prestige + Centralized innovation

## Common Commands

### Symbolic Analysis

```bash
# Run all 4 model cases for M=3 agents
python symbolic_analysis/test_m_agent_stationary.py

# Run specific case (1-4)
python symbolic_analysis/test_m_agent_stationary.py 1

# Run with custom parameters (M, center_prestige, centralized_neologism)
python symbolic_analysis/test_m_agent_stationary.py 5 true false

# Test transition probability calculations
python symbolic_analysis/src/test_transition_probability.py
```

### Numerical Simulations

```bash
# Run parameter sweep simulations (uses GNU parallel)
./run_naive_simulations_parallel.sh --param strength  # Sweep coupling strength
./run_naive_simulations_parallel.sh --param alpha     # Sweep innovation rate
./run_naive_simulations_parallel.sh --param Ni        # Sweep data pool size

# Generate plots after simulation
./run_naive_simulations_parallel.sh --plot

# Resume incomplete simulations
./run_naive_simulations_parallel.sh --resume

# Single simulation with specific parameters
python src/naive_simulation.py \
  --agents_count 7 \
  --N_i 99 \
  --alpha_per_data 0.001 \
  --coupling_strength 0.01 \
  --flow_type outward \
  --nonzero_alpha center \
  --max_t 10000000
```

### IBD Analysis (F-Matrix)

```bash
# Compute symbolic F-matrix for M=3, all 4 cases
python -m IBD_analysis.src.f_matrix_symbolic --M 3 --cases case1 case2 case3 case4

# Compute specific case only
python -m IBD_analysis.src.f_matrix_symbolic --M 3 --cases case1

# Verify symbolic solution numerically
python IBD_analysis/verify_f_matrix_numerically.py --M 3 --cases case1 case2 case3 case4

# Analyze concentric parameter space
python IBD_analysis/analyze_concentric_parameter_space.py \
  --M 5 --cases case1 case2 case3 case4 --precompute-symbolic

# Plot agent distance from center
python IBD_analysis/plot_agent_distance.py

# Plot concentric distance patterns
python IBD_analysis/plot_concentric_distance.py
```

### Plotting and Visualization

```bash
# Plot simulation results
python src/plotnaive_simulation.py --plot_distance --skip 1000

# Create animations
python src/make_animation.py --start_idx 900 --end_idx 1000

# Compare symbolic and simulation results (IBD)
python compare_symbolic_simulation.py --M 5 --cases case1 case2 case3 case4

# Analyze parameter sweep results
python src/analyze_parameter_sweep.py
```

## Key Implementation Details

### Transition Probability Calculation

The critical function `transition_probability()` in `symbolic_analysis/src/m_agent_stationary_symbolic.py` implements the mapping enumeration algorithm:

1. Separate S' blocks into non-singletons (size ≥ 2) and singletons (size = 1)
2. Map non-singletons to S blocks (injective mapping)
3. For remaining unused S blocks, map singletons to (unused blocks ∪ {mutation})
4. Constraints:
   - Non-singletons can only come from copying S blocks (not from mutation)
   - No S block can receive more than one mapping (injectivity)
   - Only singletons can come from mutation
   - Enumerate all valid mappings and sum probabilities

The helper function `enumerate_valid_mappings()` generates all valid mapping combinations as an iterator.

### Network Flow Models

**Outward Flow (center prestige):**
```python
W[i,i] = 1      if i == center
W[i,i] = 1-m    if i != center
W[i,j] = m      if j≤center and i=j-1, or j≥center and i=j+1
```

**Bidirectional (symmetric):**
```python
W[i,i] = 1-m/2  if i is endpoint
W[i,i] = 1-m    if i is internal
W[i,j] = m/2    if |i-j| = 1
```

### F-Matrix Calculation (IBD Analysis)

The F-matrix represents pairwise similarity (Identity By Descent) between agents. The update equation at equilibrium:

**Non-diagonal elements** (i ≠ j):
```
F[i,j] = Σ_k Σ_l W[i,k] W[j,l] (1-μ_k) (1-μ_l) F[k,l]
```

**Diagonal elements** (i = i):
```
F[i,i] = 1/N + (1 - 1/N) Σ_k Σ_l W[i,k] W[i,l] (1-μ_k) (1-μ_l) F[k,l]
```

Where:
- `N`: Population size per agent (N_i in simulations)
- `μ_i = α_i / (N + α_i)`: Mutation rate
- `W[i,j]`: Network flow matrix (copying probability from j to i)

Implementation in `IBD_analysis/src/f_matrix_symbolic.py` solves this system symbolically for F.

**Concentric Distribution**: A distance pattern where `d(center, i) < d(center, j)` implies `d(i, k) < d(j, k)` for all k, where distance is derived from F-matrix (e.g., Fst, Nei's G_ST).

### Data Storage Structure

**Symbolic results** (`symbolic_analysis/results/`):
- `.pkl` files: Full symbolic expressions for stationary distribution π (Python pickle format)
- `.md` files: Human-readable LaTeX/Markdown format
- Load with: `load_results_by_case(M, case_name, output_dir)`

**IBD results** (`IBD_analysis/results/`):
- `M{M}_{case}.pkl`: Symbolic F-matrix and metadata
- `M{M}_{case}.md`: Human-readable F-matrix format
- Load with: `from IBD_analysis.src.f_matrix_symbolic import load_results_by_case`
- Caching enabled via `FMatrixCache` for efficient parameter sweeps

**Simulation results** (`data/naive_simulation/`):
- `raw/`: CSV time series of agent states
- `fig/`: Generated plots and visualizations
- `distance/`: Computed distance matrices between agents
- `mean_f_matrix.npy`: Time-averaged F-matrix from simulations (for comparison with symbolic)

### Configuration

`config.yaml` defines output directories. Load in Python with:
```python
from config import get_data_raw_dir, get_data_fig_dir, get_data_distance_dir
```

For shell scripts, load configuration with:
```bash
eval "$(python scripts/load_config.py)"
# Now $DATA_RAW_DIR, $DATA_FIG_DIR, $DATA_DISTANCE_DIR are available
```

## Testing and Verification

### Symbolic Analysis Tests

```bash
# Test transition probability calculations
python symbolic_analysis/src/test_transition_probability.py

# Run all 4 cases for M=3
python symbolic_analysis/test_m_agent_stationary.py
```

Verifies:
- Transition probability sums equal 1 for each state
- Specific transition calculations match manual computation
- Numerical values are valid probabilities (0 ≤ p ≤ 1)
- Mapping enumeration is correct and exhaustive

### IBD F-Matrix Tests

```bash
# Verify symbolic F-matrix matches numerical solution
python IBD_analysis/verify_f_matrix_numerically.py --M 3 --cases case1 case2 case3 case4

# Expected: max diff < 1e-6 (typically 1e-8)
```

### Compare Symbolic vs Simulation

```bash
# Compare IBD symbolic solution with Monte Carlo simulations
python compare_symbolic_simulation.py --M 5 --cases case1 case2 --verbose

# Expected: correlation > 0.99, mean relative error < 5%
```

## Python Environment

Uses pyenv with Python 3.11.6 in `study-env` virtual environment:
```bash
/home/hachimaruseo/.pyenv/versions/3.11.6/envs/study-env/bin/python
```

Main dependencies: numpy, sympy, matplotlib, tqdm, scipy, pandas, pyyaml

## Working with Results

### Loading Symbolic Results

```python
# Load stationary distribution (partition probabilities)
from symbolic_analysis.src.m_agent_stationary_symbolic import load_results_by_case
results = load_results_by_case(M=3, case_name='case1')
pi = results['pi']  # Stationary distribution vector
P = results['P']    # Transition probability matrix
states = results['states']  # List of partition states

# Load F-matrix (pairwise similarity)
from IBD_analysis.src.f_matrix_symbolic import load_results_by_case
results = load_results_by_case(M=3, case_name='case1')
F = results['F_matrix']  # Symbolic F-matrix
metadata = results['metadata']

# Evaluate symbolic expressions with concrete parameter values
from sympy import symbols, lambdify
N, m, alpha = symbols('N m alpha')
f_01_expr = F[0, 1]
f_01_func = lambdify((N, m, alpha), f_01_expr, 'numpy')
f_01_value = f_01_func(100, 0.01, 0.001)  # Evaluate at N=100, m=0.01, α=0.001
```

### Efficient Parameter Sweeps with Caching

```python
from IBD_analysis.src.f_matrix_cache import FMatrixCache

# Initialize cache (loads symbolic solution once)
cache = FMatrixCache(M=3, case_name='case1')

# Parameter sweep (no file I/O after first load)
for N_val in [10, 50, 100, 200, 500]:
    for m_val in [0.01, 0.05, 0.1]:
        F_numeric = cache.get_f_matrix(N=N_val, m=m_val, alpha=0.001)
        # Analyze F_numeric...
```

## Critical Caveats

1. **Computational Complexity:** State count grows as Bell number B_M (M=3: 5 states, M=5: 52 states, M=7: 877 states). Symbolic computation becomes intractable for M > 5.

2. **Parent-Side vs Child-Side Mutation:** The codebase implements parent-side mutation. Older code in `src/three_agent_symbolic.py` uses a simplified formula that only works for uniform innovation (all agents have same α). For centralized innovation (α_i ≠ α_j), must use the full formula in `symbolic_analysis/`.

3. **Comparison Between Implementations:**
   - `src/three_agent_symbolic.py`: Older implementation, uniform innovation only
   - `symbolic_analysis/src/m_agent_stationary_symbolic.py`: Current implementation for stationary distributions, handles all 4 cases
   - `IBD_analysis/src/f_matrix_symbolic.py`: Current implementation for F-matrices (pairwise similarity)

4. **Index Conventions:** Agent numbering is 1-indexed in mathematical formulas but 0-indexed in Python arrays. The `prob_copy_block()` function handles this conversion with `i = agent_id - 1`.

5. **Two Different Symbolic Approaches:**
   - **Stationary Distribution** (`symbolic_analysis/`): Computes probability π[S] for each partition state S
   - **F-Matrix** (`IBD_analysis/`): Computes pairwise similarity F[i,j] between agents
   - These are complementary: stationary distribution describes global state probabilities, F-matrix describes pairwise relationships

6. **Distance Metrics:** Multiple distance metrics available in `IBD_analysis/src/distance_metrics.py`:
   - `Fst`: Wright's Fst statistic
   - `Nei_Gst`: Nei's standardized genetic distance G_ST (preferred for concentric analysis)
   - Both derived from F-matrix but with different normalization

## Directory Structure

```
multiple_agents_ilm/
├── src/                          # Numerical simulations
│   ├── ilm/                      # Core simulation package
│   │   ├── agents.py             # Bayesian agent implementations
│   │   ├── networks.py           # Network flow matrices (W)
│   │   ├── markov_chain.py       # Markov chain evolution
│   │   └── recorders.py          # Data recording utilities
│   ├── naive_simulation.py       # Main simulation script
│   ├── plotnaive_simulation.py   # Plotting simulation results
│   ├── make_animation.py         # Animation generation
│   ├── analyze_parameter_sweep.py # Parameter sweep analysis
│   └── config.py                 # Configuration loader
├── symbolic_analysis/            # Stationary distribution (partition probabilities)
│   ├── src/
│   │   └── m_agent_stationary_symbolic.py  # Main symbolic computation
│   ├── results/                  # Computed symbolic results (π, P)
│   └── test_m_agent_stationary.py # Test script for all 4 cases
├── IBD_analysis/                 # F-matrix (pairwise similarity)
│   ├── src/
│   │   ├── f_matrix_symbolic.py  # F-matrix symbolic solver
│   │   ├── f_matrix_cache.py     # Efficient caching for sweeps
│   │   ├── concentric_analysis.py # Concentric distribution analysis
│   │   └── distance_metrics.py   # Fst, Nei's G_ST, etc.
│   ├── results/                  # Computed F-matrices
│   ├── analyze_concentric_parameter_space.py # Parameter space exploration
│   ├── compare_ibd_with_simulation.py        # IBD vs simulation comparison
│   └── verify_f_matrix_numerically.py        # Numerical verification
├── scripts/                      # Helper scripts
│   ├── load_config.py            # Config loader for shell scripts
│   └── plot_state_convergence.py # State convergence plotting
├── data/naive_simulation/        # Simulation output
│   ├── raw/                      # Raw CSV time series
│   ├── fig/                      # Generated figures
│   └── distance/                 # Distance matrices
├── config.yaml                   # Configuration file
├── run_naive_simulations_parallel.sh # Parallel simulation runner
└── compare_symbolic_simulation.py    # Compare symbolic vs simulation (IBD)
```

## Quick Reference

### Parameter Naming Conventions

| Symbol | Code Variable | Description |
|--------|---------------|-------------|
| M | `agents_count`, `M` | Number of agents (odd number) |
| N | `N_i` | Data pool size per agent |
| m | `coupling_strength` | Migration/copying strength (0 to 1) |
| α | `alpha_per_data` | Innovation rate per data item |
| μ | `mu` | Mutation rate = α/(N+α) |
| W | `W` | Network flow matrix |
| π | `pi` | Stationary distribution over states |
| F | `F`, `F_matrix` | Pairwise similarity matrix (IBD) |

### Case-to-Parameter Mapping

When comparing symbolic and simulation results, case names map to simulation parameters:

| Case | flow_type | nonzero_alpha | center_prestige | centralized_neologism |
|------|-----------|---------------|-----------------|----------------------|
| case1 | outward | center | True | True |
| case2 | outward | evenly | True | False |
| case3 | bidirectional | center | False | True |
| case4 | bidirectional | evenly | False | False |

### Typical Workflow

1. **Run symbolic computation** (one-time, slow):
   ```bash
   python symbolic_analysis/test_m_agent_stationary.py  # For π
   python -m IBD_analysis.src.f_matrix_symbolic --M 3 --cases case1 case2 case3 case4  # For F
   ```

2. **Run simulations** (can be parallelized):
   ```bash
   ./run_naive_simulations_parallel.sh -p strength  # Parameter sweep
   ./run_naive_simulations_parallel.sh -P           # Generate plots and mean F-matrix
   ```

3. **Compare and analyze**:
   ```bash
   python compare_symbolic_simulation.py --M 3 --cases case1  # IBD comparison
   ```
