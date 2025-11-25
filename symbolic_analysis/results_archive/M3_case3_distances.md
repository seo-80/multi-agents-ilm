# Agent Distance Analysis: M=3, CASE3

## Expected Distances Between Agents

Distance is defined as:
- $d_{ij} = 0$ if agents $i$ and $j$ share the same data (same block)
- $d_{ij} = 1$ if agents $i$ and $j$ have different data (different blocks)

The expected distance is computed using the stationary distribution:

$$E[d_{ij}] = \sum_s \pi_s \times d_{ij}(s)$$

## Pairwise Expected Distances

| Agent Pair $(i,j)$ | Expected Distance $E[d_{ij}]$ |
|-------------------|-------------------------------|
| $(1,2)$ | $\frac{\alpha \left(- \alpha m^{3} + 6 \alpha m^{2} - 12 \alpha m + 16 \alpha - 2 m^{2} - 4 m + 16\right)}{2 \left(- 2 \alpha^{2} m + 8 \alpha^{2} + \alpha m^{3} - 7 \alpha m^{2} + 6 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$ |
| $(1,3)$ | $\frac{\alpha \left(- 2 \alpha^{2} m + 8 \alpha^{2} - 3 \alpha m^{2} + 16 \alpha - 6 m^{2} + 4 m + 8\right)}{- 2 \alpha^{3} m + 8 \alpha^{3} + \alpha^{2} m^{3} - 7 \alpha^{2} m^{2} + 4 \alpha^{2} m + 16 \alpha^{2} + 2 \alpha m^{3} - 14 \alpha m^{2} + 14 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m}$ |
| $(2,3)$ | $\frac{\alpha \left(- \alpha m^{3} + 6 \alpha m^{2} - 12 \alpha m + 16 \alpha - 2 m^{2} - 4 m + 16\right)}{2 \left(- 2 \alpha^{2} m + 8 \alpha^{2} + \alpha m^{3} - 7 \alpha m^{2} + 6 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$ |

## Average Expected Distance

Average over all agent pairs:

$$\bar{d} = \frac{\alpha \left(- \alpha^{2} m^{3} + 6 \alpha^{2} m^{2} - 14 \alpha^{2} m + 24 \alpha^{2} - \alpha m^{3} + \alpha m^{2} - 16 \alpha m + 48 \alpha - 8 m^{2} + 24\right)}{3 \left(- 2 \alpha^{3} m + 8 \alpha^{3} + \alpha^{2} m^{3} - 7 \alpha^{2} m^{2} + 4 \alpha^{2} m + 16 \alpha^{2} + 2 \alpha m^{3} - 14 \alpha m^{2} + 14 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$$

## Numerical Evaluation

To evaluate numerically, substitute values for $m$ and $\alpha$ into the expressions above.

For example, using Python with SymPy:

```python
from sympy import symbols
m, alpha = symbols('m alpha')
# Load results
results = load_results_by_case(3, 'case1')
# Substitute values
m_val, alpha_val = 0.3, 0.1
for (i, j), expr in expected_distances.items():
    val = float(expr.subs({m: m_val, alpha: alpha_val}).n())
    print(f'E[d_{{{i},{j}}}] = {val:.6f}')
```

## Interpretation

- **$E[d_{ij}] = 0$**: Agents $i$ and $j$ always share the same data
- **$E[d_{ij}] = 1$**: Agents $i$ and $j$ always have different data
- **$0 < E[d_{ij}] < 1$**: Agents sometimes share, sometimes differ

The average expected distance $\bar{d}$ measures overall diversity:
- **$\bar{d} \approx 0$**: High synchronization (agents tend to share data)
- **$\bar{d} \approx 1$**: High diversity (agents tend to have different data)

