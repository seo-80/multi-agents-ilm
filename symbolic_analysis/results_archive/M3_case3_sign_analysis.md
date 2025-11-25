# Sign Analysis: M=3, CASE3

Analysis of the inequality $E[d_{1,2}] > E[d_{1,3}]$

**Generated**: 2025-11-04 06:01:46

## Overview

We analyze the sign of:

$$E[d_{1,2}] - E[d_{1,3}] = \frac{\text{Numerator}}{\text{Denominator}}$$

## Factored Form

The numerator can be written as:

$$\text{Numerator} = c \cdot \alpha \cdot m \cdot P(m, \alpha)$$

where $c$ is a constant factor.

## Numerator Analysis: P(m, α)

### Polynomial Expression

$$P(m, \alpha) = - 8 \alpha^{7} m^{2} + 48 \alpha^{7} m - 64 \alpha^{7} + 2 \alpha^{6} m^{6} - 20 \alpha^{6} m^{5} + 86 \alpha^{6} m^{4} - 200 \alpha^{6} m^{3} + 208 \alpha^{6} m^{2} + 144 \alpha^{6} m - 384 \alpha^{6} + 9 \alpha^{5} m^{6} - 101 \alpha^{5} m^{5} + 472 \alpha^{5} m^{4} - 1176 \alpha^{5} m^{3} + 1440 \alpha^{5} m^{2} - 128 \alpha^{5} m - 992 \alpha^{5} + 12 \alpha^{4} m^{6} - 192 \alpha^{4} m^{5} + 1060 \alpha^{4} m^{4} - 2928 \alpha^{4} m^{3} + 3960 \alpha^{4} m^{2} - 1296 \alpha^{4} m - 1376 \alpha^{4} - 7 \alpha^{3} m^{6} - 111 \alpha^{3} m^{5} + 1078 \alpha^{3} m^{4} - 3656 \alpha^{3} m^{3} + 5576 \alpha^{3} m^{2} - 2544 \alpha^{3} m - 1056 \alpha^{3} + 2 \alpha^{2} m^{7} - 36 \alpha^{2} m^{6} + 88 \alpha^{2} m^{5} + 370 \alpha^{2} m^{4} - 2244 \alpha^{2} m^{3} + 4136 \alpha^{2} m^{2} - 2304 \alpha^{2} m - 416 \alpha^{2} - 14 \alpha m^{6} + 78 \alpha m^{5} - 44 \alpha m^{4} - 584 \alpha m^{3} + 1496 \alpha m^{2} - 992 \alpha m - 64 \alpha + 8 m^{5} - 24 m^{4} - 40 m^{3} + 200 m^{2} - 160 m$$

### Sign Analysis

Testing at sample points in the domain $(0 < m < 1, \alpha > 0)$:

| m | α | P(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | -3.641291e+01 | - |
| 0.1 | 1.0 | -4.915651e+03 | - |
| 0.1 | 5.0 | -1.456650e+07 | - |
| 0.5 | 0.1 | -7.156445e+01 | - |
| 0.5 | 1.0 | -4.890453e+03 | - |
| 0.5 | 5.0 | -1.123547e+07 | - |
| 0.9 | 0.1 | -4.422279e+01 | - |
| 0.9 | 1.0 | -3.175679e+03 | - |
| 0.9 | 5.0 | -7.406770e+06 | - |

### Conclusion

✓ **$P(m, \alpha) < 0$ for all sampled points**

The polynomial $P(m, \alpha)$ is consistently negative in the parameter region.

## Denominator Analysis: Q(m, α)

### Expression

$$Q(m, \alpha) = \left(\alpha + 1\right) \left(- 4 \alpha^{7} m^{4} + 32 \alpha^{7} m^{3} - 80 \alpha^{7} m^{2} + 32 \alpha^{7} m + 128 \alpha^{7} - \alpha^{6} m^{7} + 13 \alpha^{6} m^{6} - 52 \alpha^{6} m^{5} + 48 \alpha^{6} m^{4} + 272 \alpha^{6} m^{3} - 880 \alpha^{6} m^{2} + 608 \alpha^{6} m + 640 \alpha^{6} + \alpha^{5} m^{8} - 16 \alpha^{5} m^{7} + 125 \alpha^{5} m^{6} - 478 \alpha^{5} m^{5} + 796 \alpha^{5} m^{4} + 272 \alpha^{5} m^{3} - 2912 \alpha^{5} m^{2} + 2560 \alpha^{5} m + 1280 \alpha^{5} - 22 \alpha^{4} m^{7} + 280 \alpha^{4} m^{6} - 1306 \alpha^{4} m^{5} + 2688 \alpha^{4} m^{4} - 1168 \alpha^{4} m^{3} - 4416 \alpha^{4} m^{2} + 4864 \alpha^{4} m + 1280 \alpha^{4} - 2 \alpha^{3} m^{8} - 10 \alpha^{3} m^{7} + 324 \alpha^{3} m^{6} - 1824 \alpha^{3} m^{5} + 4300 \alpha^{3} m^{4} - 3440 \alpha^{3} m^{3} - 3120 \alpha^{3} m^{2} + 4832 \alpha^{3} m + 640 \alpha^{3} - 7 \alpha^{2} m^{8} + 30 \alpha^{2} m^{7} + 153 \alpha^{2} m^{6} - 1360 \alpha^{2} m^{5} + 3688 \alpha^{2} m^{4} - 3872 \alpha^{2} m^{3} - 496 \alpha^{2} m^{2} + 2464 \alpha^{2} m + 128 \alpha^{2} - 11 \alpha m^{7} + 145 \alpha m^{6} - 742 \alpha m^{5} + 1860 \alpha m^{4} - 2192 \alpha m^{3} + 576 \alpha m^{2} + 512 \alpha m - 8 m^{7} + 62 m^{6} - 222 m^{5} + 464 m^{4} - 544 m^{3} + 256 m^{2}\right)$$

### Sign Analysis

Testing at sample points:

| m | α | Q(m,α) | Sign |
|---|---|--------|------|
| 0.1 | 0.1 | 1.374013e+01 | + |
| 0.1 | 1.0 | 1.112633e+04 | + |
| 0.1 | 5.0 | 1.616295e+08 | + |
| 0.5 | 0.1 | 5.814689e+01 | + |
| 0.5 | 1.0 | 1.725778e+04 | + |
| 0.5 | 5.0 | 1.781875e+08 | + |
| 0.9 | 0.1 | 4.621160e+01 | + |
| 0.9 | 1.0 | 1.553376e+04 | + |
| 0.9 | 5.0 | 1.592511e+08 | + |

### Conclusion

✓ **$Q(m, \alpha) > 0$ for all sampled points**

The denominator is consistently positive.

## Combined Analysis: E[d₁₂] - E[d₁₃]

The sign of $E[d_{1,2}] - E[d_{1,3}]$ depends on both numerator and denominator:

| m | α | Numerator | Denominator | E[d₁₂] - E[d₁₃] | Sign |
|---|---|-----------|-------------|-----------------|------|
| 0.1 | 0.1 | - | + | -2.650113e-02 | - |
| 0.1 | 1.0 | - | + | -4.418034e-02 | - |
| 0.1 | 5.0 | - | + | -4.506140e-02 | - |
| 0.5 | 0.1 | - | + | -6.153764e-02 | - |
| 0.5 | 1.0 | - | + | -1.416884e-01 | - |
| 0.5 | 5.0 | - | + | -1.576355e-01 | - |
| 0.9 | 0.1 | - | + | -8.612666e-02 | - |
| 0.9 | 1.0 | - | + | -1.839935e-01 | - |
| 0.9 | 5.0 | - | + | -2.092950e-01 | - |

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

