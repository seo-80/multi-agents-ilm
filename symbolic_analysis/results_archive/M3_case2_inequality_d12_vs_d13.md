# Distance Inequality Analysis: M=3, CASE2

## Inequality: $E[d_{1,2}] > E[d_{1,3}]$

## Symbolic Expressions

### $E[d_{1,2}]$

$$\frac{\alpha \left(\alpha + 2\right)}{\alpha^{2} + 2 \alpha + m}$$

### $E[d_{1,3}]$

$$\frac{\alpha \left(- \alpha^{3} - 4 \alpha^{2} + 2 \alpha m^{2} - 3 \alpha m - 4 \alpha + 4 m^{2} - 6 m\right)}{- \alpha^{4} - 4 \alpha^{3} + \alpha^{2} m^{2} - 3 \alpha^{2} m - 4 \alpha^{2} + 2 \alpha m^{2} - 6 \alpha m + m^{3} - 2 m^{2}}$$

### Difference

$$E[d_{1,2}] - E[d_{1,3}] = \frac{\alpha m \left(- \alpha m + \alpha - 2 m + 2\right)}{- \alpha^{4} - 4 \alpha^{3} + \alpha^{2} m^{2} - 3 \alpha^{2} m - 4 \alpha^{2} + 2 \alpha m^{2} - 6 \alpha m + m^{3} - 2 m^{2}}$$

## Numerical Analysis

We seek parameter regions where $E[d_{1,2}] > E[d_{1,3}]$.

**Fraction of parameter space where inequality holds**: 2/176 (0.011)

![Parameter Space](M3_case2_inequality_d12_vs_d13.png)

## Interpretation

- **Blue region**: $E[d_{1,2}] > E[d_{1,3}]$ (agents 1 and 2 are more distant than agents 1 and 3)
- **Red region**: $E[d_{1,2}] \leq E[d_{1,3}]$ (agents 1 and 2 are less distant or equally distant)
- **Black line**: Boundary where both distances are equal

