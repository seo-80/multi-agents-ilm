# Sign Analysis: M=3, CASE4

Analysis of the inequality $E[d_{1,2}] > E[d_{1,3}]$

**Generated**: 2025-11-04 06:01:52

## Overview

We analyze the sign of:

$$E[d_{1,2}] - E[d_{1,3}] = \frac{\text{Numerator}}{\text{Denominator}}$$

## Factored Form

The numerator can be written as:

$$\text{Numerator} = c \cdot \alpha \cdot m \cdot P(m, \alpha)$$

where $c$ is a constant factor.

## Numerator Analysis: P(m, α)

### Polynomial Expression

$$P(m, \alpha) = - \alpha^{5} m + \alpha^{5} + \alpha^{4} m^{3} - 3 \alpha^{4} m^{2} - 2 \alpha^{4} m + 3 \alpha^{4} + 4 \alpha^{3} m^{3} - 10 \alpha^{3} m^{2} - 2 \alpha^{3} m + 3 \alpha^{3} + 7 \alpha^{2} m^{3} - 13 \alpha^{2} m^{2} - 3 \alpha^{2} m + \alpha^{2} - \alpha m^{4} + 8 \alpha m^{3} - 9 \alpha m^{2} - 3 \alpha m + 3 m^{3} - 3 m^{2} - m$$

### Sign Analysis

Testing at sample points in the domain $(0 < m < 1, \alpha > 0)$:

| m | α | P(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | -1.564499e-01 | - |
| 0.1 | 1.0 | 6.442900e+00 | + |
| 0.1 | 5.0 | 4.894762e+03 | + |
| 0.5 | 0.1 | -1.184858e+00 | - |
| 0.5 | 1.0 | -4.687500e+00 | - |
| 0.5 | 5.0 | 2.335062e+03 | + |
| 0.9 | 0.1 | -1.699713e+00 | - |
| 0.9 | 1.0 | -1.746910e+01 | - |
| 0.9 | 5.0 | -7.020135e+02 | - |

### Conclusion

✗ **$P(m, \alpha)$ changes sign**

The polynomial $P(m, \alpha)$ has different signs depending on parameters.

## Denominator Analysis: Q(m, α)

### Expression

$$Q(m, \alpha) = \left(\alpha + 1\right) \left(\alpha^{7} m - 2 \alpha^{7} - \alpha^{6} m^{3} + 5 \alpha^{6} m^{2} - \alpha^{6} m - 10 \alpha^{6} - \alpha^{5} m^{4} - \alpha^{5} m^{3} + 21 \alpha^{5} m^{2} - 20 \alpha^{5} m - 20 \alpha^{5} - 5 \alpha^{4} m^{4} + 8 \alpha^{4} m^{3} + 34 \alpha^{4} m^{2} - 52 \alpha^{4} m - 20 \alpha^{4} - 10 \alpha^{3} m^{4} + 24 \alpha^{3} m^{3} + 22 \alpha^{3} m^{2} - 61 \alpha^{3} m - 10 \alpha^{3} - 10 \alpha^{2} m^{4} + 27 \alpha^{2} m^{3} - \alpha^{2} m^{2} - 35 \alpha^{2} m - 2 \alpha^{2} + 2 \alpha m^{5} - 11 \alpha m^{4} + 19 \alpha m^{3} - 9 \alpha m^{2} - 8 \alpha m - 3 m^{4} + 6 m^{3} - 4 m^{2}\right)$$

### Sign Analysis

Testing at sample points:

| m | α | Q(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | -2.144102e-01 | - |
| 0.1 | 1.0 | -1.616840e+02 | - |
| 0.1 | 5.0 | -2.347428e+06 | - |
| 0.5 | 0.1 | -1.203472e+00 | - |
| 0.5 | 1.0 | -2.543750e+02 | - |
| 0.5 | 5.0 | -2.214813e+06 | - |
| 0.9 | 0.1 | -1.929113e+00 | - |
| 0.9 | 1.0 | -2.652100e+02 | - |
| 0.9 | 5.0 | -1.813838e+06 | - |

### Conclusion

✓ **$Q(m, \alpha) < 0$ for all sampled points**

The denominator is consistently negative.

## Combined Analysis: E[d₁₂] - E[d₁₃]

The sign of $E[d_{1,2}] - E[d_{1,3}]$ depends on both numerator and denominator:

| m | α | Numerator | Denominator | E[d₁₂] - E[d₁₃] | Sign |
|---|---|-----------|-------------|-----------------|------|
| 0.1 | 0.1 | - | - | 7.296755e-03 | + |
| 0.1 | 1.0 | + | - | -3.984873e-03 | - |
| 0.1 | 5.0 | + | - | -1.042580e-03 | - |
| 0.5 | 0.1 | - | - | 4.922665e-02 | + |
| 0.5 | 1.0 | - | - | 9.213759e-03 | + |
| 0.5 | 5.0 | + | - | -2.635734e-03 | - |
| 0.9 | 0.1 | - | - | 7.929767e-02 | + |
| 0.9 | 1.0 | - | - | 5.928203e-02 | + |
| 0.9 | 5.0 | - | - | 1.741644e-03 | + |

## Final Conclusion

### ✗ E[d₁₂] vs E[d₁₃] DEPENDS ON PARAMETERS

**Result**: The sign of $E[d_{1,2}] - E[d_{1,3}]$ changes depending on $(m, \alpha)$ values.

**Interpretation**: The relationship between neighbor and non-neighbor distances is parameter-dependent:

**Observed patterns**:
- At $m=0.1$, $\alpha=0.1$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.1$, $\alpha=1.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.1$, $\alpha=5.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.5$, $\alpha=0.1$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.5$, $\alpha=1.0$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.5$, $\alpha=5.0$: $E[d_{1,2}] < E[d_{1,3}]$ (neighbors closer)
- At $m=0.9$, $\alpha=0.1$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.9$, $\alpha=1.0$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)
- At $m=0.9$, $\alpha=5.0$: $E[d_{1,2}] > E[d_{1,3}]$ (neighbors more distant)

## Parameter Constraints

This analysis assumes:
- $0 < m < 1$ (coupling strength between 0 and 1)
- $\alpha > 0$ (positive innovation rate)

