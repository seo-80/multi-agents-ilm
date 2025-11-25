# M-Agent Stationary State Analysis: M=3, CASE2

## Parameters

- **Number of agents (M)**: 3
- **Center prestige**: True
- **Centralized neologism creation**: False

## Case Description

**Case 2**: Center-outward asymmetric interaction + Uniform innovation
- Information flows from center to periphery
- All agents create innovations equally (α_i = α for all i)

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

- $\alpha_{1} = \alpha$
- $\alpha_{2} = \alpha$
- $\alpha_{3} = \alpha$

### Mutation rates (μ_i = α_i / (1 + α_i))

- $\mu_{1} = \frac{\alpha}{\alpha + 1}$
- $\mu_{2} = \frac{\alpha}{\alpha + 1}$
- $\mu_{3} = \frac{\alpha}{\alpha + 1}$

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
\frac{1}{\left(\alpha + 1\right)^{3}} & \frac{\alpha}{\left(\alpha + 1\right)^{3}} & \frac{\alpha}{\left(\alpha + 1\right)^{3}} & \frac{\alpha}{\left(\alpha + 1\right)^{3}} & \frac{\alpha^{2} \left(\alpha + 3\right)}{\left(\alpha + 1\right)^{3}} \\
\frac{m}{\left(\alpha + 1\right)^{3}} & - \frac{- \alpha + m - 1}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha \left(- \alpha^{2} - 3 \alpha + 2 m - 2\right)}{\left(\alpha + 1\right)^{3}} \\
\frac{m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{2 \alpha m^{2} - 2 \alpha m + \alpha + m^{2} - 2 m + 1}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha \left(- \alpha^{2} - 3 \alpha + 2 m^{2} - 2\right)}{\left(\alpha + 1\right)^{3}} \\
\frac{m}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m}{\left(\alpha + 1\right)^{3}} & - \frac{- \alpha + m - 1}{\left(\alpha + 1\right)^{3}} & - \frac{\alpha \left(- \alpha^{2} - 3 \alpha + 2 m - 2\right)}{\left(\alpha + 1\right)^{3}} \\
\frac{m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & \frac{\alpha m^{2}}{\left(\alpha + 1\right)^{3}} & - \frac{m \left(- \alpha + m - 1\right)}{\left(\alpha + 1\right)^{3}} & - \frac{\left(- \alpha + m - 1\right) \left(\alpha^{2} + \alpha m + 2 \alpha - m + 1\right)}{\left(\alpha + 1\right)^{3}}
\end{bmatrix}
$$

## Stationary Distribution π

The long-term probability of being in each state:

**State 1**: {{1,2,3}}

$$\pi_{1} = \frac{m^{2} \left(- \alpha^{2} - 2 \alpha + m - 2\right)}{\left(\alpha^{2} + 2 \alpha + m\right) \left(- \alpha^{3} - 3 \alpha^{2} - 3 \alpha + m^{2} - 2 m\right)}$$

**State 2**: {{2,3}, {1}}

$$\pi_{2} = \frac{\alpha m \left(- \alpha^{2} + \alpha m - 3 \alpha + 2 m - 3\right)}{\left(\alpha^{2} + 2 \alpha + m\right) \left(- \alpha^{3} - 3 \alpha^{2} - 3 \alpha + m^{2} - 2 m\right)}$$

**State 3**: {{1,3}, {2}}

$$\pi_{3} = - \frac{\alpha m^{2} \left(\alpha + 1\right)^{2} \left(- \alpha^{2} - 2 \alpha + m - 2\right)}{\left(\alpha + m\right) \left(- \alpha + m - 2\right) \left(\alpha^{2} + 2 \alpha + m\right) \left(- \alpha^{3} - 3 \alpha^{2} - 3 \alpha + m^{2} - 2 m\right)}$$

**State 4**: {{1,2}, {3}}

$$\pi_{4} = \frac{\alpha m \left(- \alpha^{2} + \alpha m - 3 \alpha + 2 m - 3\right)}{\left(\alpha^{2} + 2 \alpha + m\right) \left(- \alpha^{3} - 3 \alpha^{2} - 3 \alpha + m^{2} - 2 m\right)}$$

**State 5**: {{1}, {2}, {3}}

$$\pi_{5} = \frac{\alpha^{2} \left(\alpha^{5} + 7 \alpha^{4} - 2 \alpha^{3} m^{2} + \alpha^{3} m + 19 \alpha^{3} - 9 \alpha^{2} m^{2} + 7 \alpha^{2} m + 24 \alpha^{2} + 2 \alpha m^{3} - 18 \alpha m^{2} + 17 \alpha m + 12 \alpha + 3 m^{3} - 14 m^{2} + 14 m\right)}{\left(\alpha + m\right) \left(- \alpha + m - 2\right) \left(\alpha^{2} + 2 \alpha + m\right) \left(- \alpha^{3} - 3 \alpha^{2} - 3 \alpha + m^{2} - 2 m\right)}$$

## Verification

Sum of stationary probabilities:

$$\sum_i \pi_i = 1$$

(Should equal 1)

