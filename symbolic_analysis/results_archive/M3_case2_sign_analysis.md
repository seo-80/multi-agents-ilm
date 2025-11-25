# Sign Analysis: M=3, CASE2

Analysis of the inequality $E[d_{1,2}] > E[d_{1,3}]$

**Generated**: 2025-11-04 06:01:28

## Overview

We analyze the sign of:

$$E[d_{1,2}] - E[d_{1,3}] = \frac{\text{Numerator}}{\text{Denominator}}$$

## Factored Form

The numerator can be written as:

$$\text{Numerator} = c \cdot \alpha \cdot m \cdot P(m, \alpha)$$

where $c$ is a constant factor.

## Numerator Analysis: P(m, α)

### Polynomial Expression

$$P(m, \alpha) = \alpha^{6} m - \alpha^{6} + 8 \alpha^{5} m - 7 \alpha^{5} + 26 \alpha^{4} m - 20 \alpha^{4} - 2 \alpha^{3} m^{3} + 3 \alpha^{3} m^{2} + 41 \alpha^{3} m - 29 \alpha^{3} - 8 \alpha^{2} m^{3} + 14 \alpha^{2} m^{2} + 28 \alpha^{2} m - 21 \alpha^{2} - 11 \alpha m^{3} + 21 \alpha m^{2} + 2 \alpha m - 6 \alpha - 6 m^{3} + 11 m^{2} - 4 m$$

### Sign Analysis

Testing at sample points in the domain $(0 < m < 1, \alpha > 0)$:

| m | α | P(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | -1.063455e+00 | - |
| 0.1 | 1.0 | -7.333700e+01 | - |
| 0.1 | 5.0 | -4.790150e+04 | - |
| 0.5 | 0.1 | -1.662305e-01 | - |
| 0.5 | 1.0 | -2.412500e+01 | - |
| 0.5 | 5.0 | -2.268062e+04 | - |
| 0.9 | 0.1 | 1.521394e+00 | + |
| 0.9 | 1.0 | 2.780700e+01 | + |
| 0.9 | 5.0 | 2.564091e+03 | + |

### Conclusion

✗ **$P(m, \alpha)$ changes sign**

The polynomial $P(m, \alpha)$ has different signs depending on parameters.

## Denominator Analysis: Q(m, α)

### Expression

$$Q(m, \alpha) = \alpha^{9} + 9 \alpha^{8} - \alpha^{7} m^{2} + 3 \alpha^{7} m + 34 \alpha^{7} - 8 \alpha^{6} m^{2} + 23 \alpha^{6} m + 69 \alpha^{6} - \alpha^{5} m^{3} - 24 \alpha^{5} m^{2} + 72 \alpha^{5} m + 79 \alpha^{5} + 3 \alpha^{4} m^{4} - 14 \alpha^{4} m^{3} - 24 \alpha^{4} m^{2} + 113 \alpha^{4} m + 48 \alpha^{4} + 12 \alpha^{3} m^{4} - 44 \alpha^{3} m^{3} + 17 \alpha^{3} m^{2} + 87 \alpha^{3} m + 12 \alpha^{3} + \alpha^{2} m^{5} + 13 \alpha^{2} m^{4} - 48 \alpha^{2} m^{3} + 44 \alpha^{2} m^{2} + 26 \alpha^{2} m + 2 \alpha m^{5} + 2 \alpha m^{4} - 15 \alpha m^{3} + 20 \alpha m^{2} + 3 m^{5} - 6 m^{4} + 4 m^{3}$$

### Sign Analysis

Testing at sample points:

| m | α | Q(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | 7.955126e-02 | + |
| 0.1 | 1.0 | 2.845245e+02 | + |
| 0.1 | 5.0 | 9.568674e+06 | + |
| 0.5 | 0.1 | 8.043021e-01 | + |
| 0.5 | 1.0 | 4.069375e+02 | + |
| 0.5 | 5.0 | 9.857402e+06 | + |
| 0.9 | 0.1 | 1.951759e+00 | + |
| 0.9 | 1.0 | 4.963073e+02 | + |
| 0.9 | 5.0 | 1.004643e+07 | + |

### Conclusion

✓ **$Q(m, \alpha) > 0$ for all sampled points**

The denominator is consistently positive.

## Combined Analysis: E[d₁₂] - E[d₁₃]

The sign of $E[d_{1,2}] - E[d_{1,3}]$ depends on both numerator and denominator:

| m | α | Numerator | Denominator | E[d₁₂] - E[d₁₃] | Sign |
|---|---|-----------|-------------|-----------------|------|
| 0.1 | 0.1 | - | + | -1.336817e-01 | - |
| 0.1 | 1.0 | - | + | -2.577529e-02 | - |
| 0.1 | 5.0 | - | + | -2.503038e-03 | - |
| 0.5 | 0.1 | - | + | -1.033383e-02 | - |
| 0.5 | 1.0 | - | + | -2.964214e-02 | - |
| 0.5 | 5.0 | - | + | -5.752181e-03 | - |
| 0.9 | 0.1 | + | + | 7.015491e-02 | + |
| 0.9 | 1.0 | + | + | 5.042500e-02 | + |
| 0.9 | 5.0 | + | + | 1.148508e-03 | + |

## Final Conclusion

### ✗ E[d₁₂] vs E[d₁₃] DEPENDS ON PARAMETERS

**Result**: The sign of $E[d_{1,2}] - E[d_{1,3}]$ changes depending on $(m, \alpha)$ values.

**Interpretation**: The relationship between neighbor and non-neighbor distances is parameter-dependent:

**Observed patterns**:
- At $m=0.1$, $\alpha=0.1$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.1$, $\alpha=1.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.1$, $\alpha=5.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.5$, $\alpha=0.1$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.5$, $\alpha=1.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.5$, $\alpha=5.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.9$, $\alpha=0.1$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.9$, $\alpha=1.0$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.9$, $\alpha=5.0$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)

## Parameter Constraints

This analysis assumes:
- $0 < m < 1$ (coupling strength between 0 and 1)
- $\alpha > 0$ (positive innovation rate)

