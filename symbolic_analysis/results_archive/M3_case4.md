# M-Agent Stationary State Analysis: M=3, CASE4

## Parameters

- **Number of agents (M)**: 3
- **Center prestige**: True
- **Centralized neologism creation**: True

## Case Description

**Case 4**: Center-outward asymmetric interaction + Center-only innovation
- Information flows from center to periphery
- Only center agent creates innovations (α_c = α, α_i = 0 for i ≠ c)

## Symbolic Variables

- **m**: Coupling strength parameter (0 ≤ m ≤ 1)
- **α** (alpha): Innovation parameter (α > 0)

## Weight Matrix W

$$
W = \begin{bmatrix}
1 - m & m & 0 \\
0 & 1 & 0 \\
0 & m & 1 - m
\end{bmatrix}
$$

## Innovation Parameters

### Alpha vector (α_i)

- $\alpha_{1} = 0$
- $\alpha_{2} = \alpha$
- $\alpha_{3} = 0$

### Mutation rates (μ_i = α_i / (1 + α_i))

- $\mu_{1} = 0$
- $\mu_{2} = \frac{\alpha}{\alpha + 1}$
- $\mu_{3} = 0$

## State Space

**Total number of states**: 5

1. {{1,2,3}}
2. {{2,3}, {1}}
3. {{1,3}, {2}}
4. {{1,2}, {3}}
5. {{1}, {2}, {3}}

## Transition Probability Matrix P

Matrix size: 5×5

$P[i,j] = P(\text{state}_j | \text{state}_i)$

$$
P = \begin{bmatrix}
\frac{\left(\alpha m - \alpha - 1\right)^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha \left(\alpha m - \alpha - 1\right)^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha^{2} m \left(\alpha m - 2 \alpha - m - 2\right)}{\left(\alpha + 1\right)^{3}} \\
- \frac{m \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\left(- \alpha + m - 1\right) \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m^{2}}{\left(\alpha + 1\right)^{3}} & \frac{\alpha \left(\alpha^{2} + \alpha m^{2} + 2 \alpha - m^{2} + 1\right)}{\left(\alpha + 1\right)^{3}} \\
\frac{m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha^{3} m^{2} - 2 \alpha^{3} m + \alpha^{3} + 3 \alpha^{2} m^{2} - 6 \alpha^{2} m + 3 \alpha^{2} + 4 \alpha m^{2} - 6 \alpha m + 3 \alpha + m^{2} - 2 m + 1}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha^{2} m - 2 \alpha^{2} + 3 \alpha m - 6 \alpha + 4 m - 4\right)}{\left(\alpha + 1\right)^{3}} \\
- \frac{m \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\left(- \alpha + m - 1\right) \left(\alpha m - \alpha - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha \left(\alpha^{2} + \alpha m^{2} + 2 \alpha - m^{2} + 1\right)}{\left(\alpha + 1\right)^{3}} \\
\frac{m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & - \frac{\left(- \alpha + m - 1\right) \left(\alpha^{2} + \alpha m + 2 \alpha - m + 1\right)}{\left(\alpha + 1\right)^{3}}
\end{bmatrix}
$$

## Stationary Distribution π

The long-term probability of being in each state:

**State 1**: {{1,2,3}}

$$\pi_{1} = \frac{m^{2} \left(- \alpha + m - 2\right)}{\left(\alpha + 1\right)^{2} \left(\alpha + m\right) \left(- \alpha + m^{2} - 2 m\right)}$$

**State 2**: {{2,3}, {1}}

$$\pi_{2} = \frac{\alpha m \left(- \alpha + m^{2} - m - 1\right)}{\left(\alpha + 1\right)^{2} \left(\alpha + m\right) \left(- \alpha + m^{2} - 2 m\right)}$$

**State 3**: {{1,3}, {2}}

$$\pi_{3} = - \frac{\alpha m \left(- \alpha + m - 2\right)}{\left(\alpha + 1\right)^{2} \left(\alpha + m\right) \left(m - 2\right) \left(- \alpha + m^{2} - 2 m\right)}$$

**State 4**: {{1,2}, {3}}

$$\pi_{4} = \frac{\alpha m \left(- \alpha + m^{2} - m - 1\right)}{\left(\alpha + 1\right)^{2} \left(\alpha + m\right) \left(- \alpha + m^{2} - 2 m\right)}$$

**State 5**: {{1}, {2}, {3}}

$$\pi_{5} = \frac{\alpha^{2} \left(- \alpha^{2} m + 2 \alpha^{2} + \alpha m^{3} - 5 \alpha m^{2} + 4 \alpha m + 4 \alpha + m^{4} - 2 m^{3} - 4 m^{2} + 6 m + 2\right)}{\left(\alpha + 1\right)^{2} \left(\alpha + m\right) \left(m - 2\right) \left(- \alpha + m^{2} - 2 m\right)}$$

## Verification

Sum of stationary probabilities:

$$\sum_i \pi_i = 1$$

(Should equal 1)

