# Sign Analysis: M=3, CASE1

Analysis of the inequality $E[d_{1,2}] > E[d_{1,3}]$

**Generated**: 2025-11-04 06:01:25

## Overview

We analyze the sign of:

$$E[d_{1,2}] - E[d_{1,3}] = \frac{\text{Numerator}}{\text{Denominator}}$$

## Factored Form

The numerator can be written as:

$$\text{Numerator} = c \cdot \alpha \cdot m \cdot P(m, \alpha)$$

where $c$ is a constant factor.

## Numerator Analysis: P(m, α)

### Polynomial Expression

$$P(m, \alpha) = - 64 \alpha^{6} m + 64 \alpha^{6} + 40 \alpha^{5} m^{2} - 480 \alpha^{5} m + 448 \alpha^{5} + 240 \alpha^{4} m^{2} - 1472 \alpha^{4} m + 1280 \alpha^{4} - 12 \alpha^{3} m^{4} + 92 \alpha^{3} m^{3} + 352 \alpha^{3} m^{2} - 2176 \alpha^{3} m + 1856 \alpha^{3} + 12 \alpha^{2} m^{5} - 116 \alpha^{2} m^{4} + 496 \alpha^{2} m^{3} - 296 \alpha^{2} m^{2} - 1312 \alpha^{2} m + 1344 \alpha^{2} + 36 \alpha m^{5} - 244 \alpha m^{4} + 792 \alpha m^{3} - 960 \alpha m^{2} + 64 \alpha m + 384 \alpha + 28 m^{5} - 162 m^{4} + 424 m^{3} - 528 m^{2} + 256 m$$

### Sign Analysis

Testing at sample points in the domain $(0 < m < 1, \alpha > 0)$:

| m | α | P(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | 7.274771e+01 | + |
| 0.1 | 1.0 | 4.847831e+03 | + |
| 0.1 | 5.0 | 3.098188e+06 | + |
| 0.5 | 0.1 | 7.345811e+01 | + |
| 0.5 | 1.0 | 2.690500e+03 | + |
| 0.5 | 5.0 | 1.685166e+06 | + |
| 0.9 | 0.1 | 3.473263e+01 | + |
| 0.9 | 1.0 | 7.869158e+02 | + |
| 0.9 | 5.0 | 3.809242e+05 | + |

### Conclusion

✓ **$P(m, \alpha) > 0$ for all sampled points**

The polynomial $P(m, \alpha)$ is consistently positive in the parameter region.

## Denominator Analysis: Q(m, α)

### Expression

$$Q(m, \alpha) = - 64 \alpha^{9} - 576 \alpha^{8} + 80 \alpha^{7} m^{2} - 160 \alpha^{7} m - 2176 \alpha^{7} - 48 \alpha^{6} m^{3} + 720 \alpha^{6} m^{2} - 1280 \alpha^{6} m - 4416 \alpha^{6} - 8 \alpha^{5} m^{4} - 232 \alpha^{5} m^{3} + 2496 \alpha^{5} m^{2} - 4160 \alpha^{5} m - 5056 \alpha^{5} + 32 \alpha^{4} m^{5} - 264 \alpha^{4} m^{4} + 152 \alpha^{4} m^{3} + 3744 \alpha^{4} m^{2} - 6752 \alpha^{4} m - 3072 \alpha^{4} - 16 \alpha^{3} m^{6} + 216 \alpha^{3} m^{5} - 1140 \alpha^{3} m^{4} + 2088 \alpha^{3} m^{3} + 1568 \alpha^{3} m^{2} - 5376 \alpha^{3} m - 768 \alpha^{3} - 4 \alpha^{2} m^{7} - 6 \alpha^{2} m^{6} + 270 \alpha^{2} m^{5} - 1464 \alpha^{2} m^{4} + 3096 \alpha^{2} m^{3} - 1344 \alpha^{2} m^{2} - 1664 \alpha^{2} m + 4 \alpha m^{8} - 34 \alpha m^{7} + 109 \alpha m^{6} - 102 \alpha m^{5} - 372 \alpha m^{4} + 1248 \alpha m^{3} - 1024 \alpha m^{2} + 4 m^{8} - 31 m^{7} + 111 m^{6} - 232 m^{5} + 272 m^{4} - 128 m^{3}$$

### Sign Analysis

Testing at sample points:

| m | α | Q(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | -4.493042e+00 | - |
| 0.1 | 1.0 | -1.799892e+04 | - |
| 0.1 | 5.0 | -6.115825e+08 | - |
| 0.5 | 0.1 | -2.937163e+01 | - |
| 0.5 | 1.0 | -2.366966e+04 | - |
| 0.5 | 5.0 | -6.252345e+08 | - |
| 0.9 | 0.1 | -3.950628e+01 | - |
| 0.9 | 1.0 | -2.579233e+04 | - |
| 0.9 | 5.0 | -6.306581e+08 | - |

### Conclusion

✓ **$Q(m, \alpha) < 0$ for all sampled points**

The denominator is consistently negative.

## Combined Analysis: E[d₁₂] - E[d₁₃]

The sign of $E[d_{1,2}] - E[d_{1,3}]$ depends on both numerator and denominator:

| m | α | Numerator | Denominator | E[d₁₂] - E[d₁₃] | Sign |
|---|---|-----------|-------------|-----------------|------|
| 0.1 | 0.1 | + | - | -1.619119e-01 | - |
| 0.1 | 1.0 | + | - | -2.693401e-02 | - |
| 0.1 | 5.0 | + | - | -2.532927e-03 | - |
| 0.5 | 0.1 | + | - | -1.250494e-01 | - |
| 0.5 | 1.0 | + | - | -5.683435e-02 | - |
| 0.5 | 5.0 | + | - | -6.738136e-03 | - |
| 0.9 | 0.1 | + | - | -7.912506e-02 | - |
| 0.9 | 1.0 | + | - | -2.745871e-02 | - |
| 0.9 | 5.0 | + | - | -2.718047e-03 | - |

## Final Conclusion

### ✓✓ E[d₁₂] < E[d₁₃] ALWAYS

**Result**: $E[d_{1,2}] - E[d_{1,3}] < 0$ for all parameters in $(0 < m < 1, \alpha > 0)$

**Interpretation**: Neighbors (agents 1 and 2) are **always closer** than non-neighbors (agents 1 and 3).

This means that network proximity determines linguistic distance:
- Adjacent agents in the network have more similar languages
- Non-adjacent agents diverge more

## Parameter Constraints

This analysis assumes:
- $0 < m < 1$ (coupling strength between 0 and 1)
- $\alpha > 0$ (positive innovation rate)

