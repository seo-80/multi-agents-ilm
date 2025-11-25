# Distance Inequality Analysis: M=3, CASE4

## Inequality: $E[d_{1,2}] > E[d_{1,3}]$

## Symbolic Expressions

### $E[d_{1,2}]$

$$\frac{\alpha \left(\alpha + m + 1\right)}{\alpha^{2} + \alpha m + \alpha + m}$$

### $E[d_{1,3}]$

$$\frac{\alpha \left(\alpha^{2} m - 2 \alpha^{2} + \alpha m^{2} - 4 \alpha + 2 m^{2} - 2 m - 2\right)}{\alpha^{3} m - 2 \alpha^{3} + \alpha^{2} m^{2} - 4 \alpha^{2} + 2 \alpha m^{2} - 3 \alpha m - 2 \alpha + m^{2} - 2 m}$$

### Difference

$$E[d_{1,2}] - E[d_{1,3}] = \frac{\alpha m \left(1 - m\right)}{\alpha^{3} m - 2 \alpha^{3} + \alpha^{2} m^{2} - 4 \alpha^{2} + 2 \alpha m^{2} - 3 \alpha m - 2 \alpha + m^{2} - 2 m}$$

## Numerical Analysis

We seek parameter regions where $E[d_{1,2}] > E[d_{1,3}]$.

**Fraction of parameter space where inequality holds**: 1/176 (0.006)

![Parameter Space](M3_case4_inequality_d12_vs_d13.png)

## Interpretation

- **Blue region**: $E[d_{1,2}] > E[d_{1,3}]$ (agents 1 and 2 are more distant than agents 1 and 3)
- **Red region**: $E[d_{1,2}] \leq E[d_{1,3}]$ (agents 1 and 2 are less distant or equally distant)
- **Black line**: Boundary where both distances are equal

