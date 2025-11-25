# Distance Inequality Analysis: M=3, CASE1

## Inequality: $E[d_{1,2}] > E[d_{1,3}]$

## Symbolic Expressions

### $E[d_{1,2}]$

$$\frac{4 \alpha \left(2 \alpha^{3} + 8 \alpha^{2} - \alpha m^{2} + 3 \alpha m + 8 \alpha - 2 m^{2} + 6 m\right)}{8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}}$$

### $E[d_{1,3}]$

$$\frac{4 \alpha \left(2 \alpha^{3} + 8 \alpha^{2} - 3 \alpha m^{2} + 5 \alpha m + 8 \alpha - 6 m^{2} + 10 m\right)}{8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}}$$

### Difference

$$E[d_{1,2}] - E[d_{1,3}] = \frac{8 \alpha m \left(\alpha m - \alpha + 2 m - 2\right)}{8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}}$$

## Numerical Analysis

We seek parameter regions where $E[d_{1,2}] > E[d_{1,3}]$.

**Fraction of parameter space where inequality holds**: 0/176 (0.000)

![Parameter Space](M3_case1_inequality_d12_vs_d13.png)

## Interpretation

- **Blue region**: $E[d_{1,2}] > E[d_{1,3}]$ (agents 1 and 2 are more distant than agents 1 and 3)
- **Red region**: $E[d_{1,2}] \leq E[d_{1,3}]$ (agents 1 and 2 are less distant or equally distant)
- **Black line**: Boundary where both distances are equal

