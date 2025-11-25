# M-Agent Stationary State Analysis: M=3, CASE3

## Parameters

- **Number of agents (M)**: 3
- **Center prestige**: False
- **Centralized neologism creation**: True

## Case Description

**Case 3**: Symmetric bidirectional interaction + Center-only innovation
- All agents interact symmetrically with neighbors
- Only center agent creates innovations (α_c = α, α_i = 0 for i ≠ c)

## Symbolic Variables

- **m**: Coupling strength parameter (0 ≤ m ≤ 1)
- **α** (alpha): Innovation parameter (α > 0)

## Weight Matrix W

$$
W = \begin{bmatrix}
- \frac{m - 2}{2} & \frac{m}{2} & 0 \\
\frac{m}{2} & 1 - m & \frac{m}{2} \\
0 & \frac{m}{2} & - \frac{m - 2}{2}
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
\frac{\left(\alpha m + 1\right) \left(\alpha m - 2 \alpha - 2\right)^{2}}{4 \left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha m + 1\right) \left(\alpha m - 2 \alpha - 2\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{\alpha \left(m - 1\right) \left(\alpha m - 2 \alpha - 2\right)^{2}}{4 \left(\alpha + 1\right)^{3}} & - \frac{\alpha m \left(\alpha m + 1\right) \left(\alpha m - 2 \alpha - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\alpha^{2} m \left(2 \alpha m^{2} - 5 \alpha m + 4 \alpha - 3 m + 4\right)}{4 \left(\alpha + 1\right)^{3}} \\
- \frac{m \left(\alpha m - 2 \alpha - 2\right) \left(\alpha m - m + 2\right)}{8 \left(\alpha + 1\right)^{3}} & \frac{\left(- 2 \alpha + m - 2\right) \left(\alpha m - 2 \alpha - 2\right) \left(\alpha m - m + 2\right)}{8 \left(\alpha + 1\right)^{3}} & \frac{m \left(\alpha m - 2 \alpha - 2\right) \left(\alpha m - 2 \alpha - m\right)}{8 \left(\alpha + 1\right)^{3}} & \frac{m \left(- 2 \alpha^{3} m + 4 \alpha^{3} + \alpha^{2} m^{2} - 6 \alpha^{2} m + 12 \alpha^{2} - \alpha m^{2} - 4 \alpha m + 12 \alpha - 2 m + 4\right)}{8 \left(\alpha + 1\right)^{3}} & - \frac{\alpha \left(- 2 \alpha^{2} m^{2} + 4 \alpha^{2} m - 4 \alpha^{2} + \alpha m^{3} - 5 \alpha m^{2} + 8 \alpha m - 8 \alpha - m^{3} - m^{2} + 4 m - 4\right)}{4 \left(\alpha + 1\right)^{3}} \\
\frac{m \left(\alpha^{3} m^{2} - 4 \alpha^{3} m + 4 \alpha^{3} + 3 \alpha^{2} m^{2} - 12 \alpha^{2} m + 12 \alpha^{2} + 3 \alpha m^{2} - 12 \alpha m + 12 \alpha - 3 m + 4\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{m \left(\alpha^{3} m^{2} - 2 \alpha^{3} m + 3 \alpha^{2} m^{2} - 6 \alpha^{2} m + 3 \alpha m^{2} - 4 \alpha m - 2 \alpha + m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{\alpha^{3} m^{3} - 5 \alpha^{3} m^{2} + 8 \alpha^{3} m - 4 \alpha^{3} + 3 \alpha^{2} m^{3} - 15 \alpha^{2} m^{2} + 24 \alpha^{2} m - 12 \alpha^{2} + 3 \alpha m^{3} - 16 \alpha m^{2} + 24 \alpha m - 12 \alpha - 5 m^{2} + 8 m - 4}{4 \left(\alpha + 1\right)^{3}} & - \frac{m \left(\alpha^{3} m^{2} - 2 \alpha^{3} m + 3 \alpha^{2} m^{2} - 6 \alpha^{2} m + 3 \alpha m^{2} - 4 \alpha m - 2 \alpha + m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\alpha m \left(2 \alpha^{2} m^{2} - 5 \alpha^{2} m + 4 \alpha^{2} + 6 \alpha m^{2} - 15 \alpha m + 12 \alpha + 6 m^{2} - 12 m + 8\right)}{4 \left(\alpha + 1\right)^{3}} \\
- \frac{m \left(\alpha m - 2 \alpha - 2\right) \left(\alpha m - m + 2\right)}{8 \left(\alpha + 1\right)^{3}} & \frac{m \left(- 2 \alpha^{3} m + 4 \alpha^{3} + \alpha^{2} m^{2} - 6 \alpha^{2} m + 12 \alpha^{2} - \alpha m^{2} - 4 \alpha m + 12 \alpha - 2 m + 4\right)}{8 \left(\alpha + 1\right)^{3}} & \frac{m \left(\alpha m - 2 \alpha - 2\right) \left(\alpha m - 2 \alpha - m\right)}{8 \left(\alpha + 1\right)^{3}} & \frac{\left(- 2 \alpha + m - 2\right) \left(\alpha m - 2 \alpha - 2\right) \left(\alpha m - m + 2\right)}{8 \left(\alpha + 1\right)^{3}} & - \frac{\alpha \left(- 2 \alpha^{2} m^{2} + 4 \alpha^{2} m - 4 \alpha^{2} + \alpha m^{3} - 5 \alpha m^{2} + 8 \alpha m - 8 \alpha - m^{3} - m^{2} + 4 m - 4\right)}{4 \left(\alpha + 1\right)^{3}} \\
- \frac{m^{2} \left(m - 1\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m \left(- \alpha^{3} m + 2 \alpha^{3} - 3 \alpha^{2} m + 6 \alpha^{2} - 5 \alpha m + 8 \alpha + m^{2} - 4 m + 4\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m^{2} \left(\alpha + m\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m \left(- \alpha^{3} m + 2 \alpha^{3} - 3 \alpha^{2} m + 6 \alpha^{2} - 5 \alpha m + 8 \alpha + m^{2} - 4 m + 4\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{- 2 \alpha^{3} m^{2} + 4 \alpha^{3} m - 4 \alpha^{3} - 6 \alpha^{2} m^{2} + 12 \alpha^{2} m - 12 \alpha^{2} - 9 \alpha m^{2} + 16 \alpha m - 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m - 4}{4 \left(\alpha + 1\right)^{3}}
\end{bmatrix}
$$

## Stationary Distribution π

The long-term probability of being in each state:

**State 1**: {{1,2,3}}

$$\pi_{1} = \frac{m^{2} \left(\alpha^{3} m^{4} - 8 \alpha^{3} m^{3} + 28 \alpha^{3} m^{2} - 48 \alpha^{3} m + 32 \alpha^{3} + 6 \alpha^{2} m^{4} - 48 \alpha^{2} m^{3} + 152 \alpha^{2} m^{2} - 232 \alpha^{2} m + 144 \alpha^{2} + 8 \alpha m^{4} - 68 \alpha m^{3} + 228 \alpha m^{2} - 364 \alpha m + 224 \alpha + 4 m^{4} - 42 m^{3} + 146 m^{2} - 224 m + 128\right)}{2 \left(\alpha + 1\right)^{2} \cdot \left(4 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(- 2 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$$

**State 2**: {{2,3}, {1}}

$$\pi_{2} = \frac{\alpha m \left(4 \alpha^{3} m^{2} - 24 \alpha^{3} m + 32 \alpha^{3} + \alpha^{2} m^{5} - 11 \alpha^{2} m^{4} + 38 \alpha^{2} m^{3} - 44 \alpha^{2} m^{2} - 40 \alpha^{2} m + 96 \alpha^{2} - 9 \alpha m^{4} + 46 \alpha m^{3} - 64 \alpha m^{2} - 56 \alpha m + 128 \alpha - 12 m^{4} + 50 m^{3} - 60 m^{2} - 24 m + 64\right)}{2 \left(\alpha + 1\right)^{2} \cdot \left(4 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(- 2 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$$

**State 3**: {{1,3}, {2}}

$$\pi_{3} = - \frac{\alpha m \left(\alpha^{2} m^{5} - 8 \alpha^{2} m^{4} + 28 \alpha^{2} m^{3} - 56 \alpha^{2} m^{2} + 64 \alpha^{2} m - 32 \alpha^{2} + 2 \alpha m^{5} - 18 \alpha m^{4} + 64 \alpha m^{3} - 128 \alpha m^{2} + 144 \alpha m - 80 \alpha - 8 m^{4} + 44 m^{3} - 104 m^{2} + 120 m - 64\right)}{2 \left(\alpha + 1\right)^{2} \cdot \left(4 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(- 2 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$$

**State 4**: {{1,2}, {3}}

$$\pi_{4} = \frac{\alpha m \left(4 \alpha^{3} m^{2} - 24 \alpha^{3} m + 32 \alpha^{3} + \alpha^{2} m^{5} - 11 \alpha^{2} m^{4} + 38 \alpha^{2} m^{3} - 44 \alpha^{2} m^{2} - 40 \alpha^{2} m + 96 \alpha^{2} - 9 \alpha m^{4} + 46 \alpha m^{3} - 64 \alpha m^{2} - 56 \alpha m + 128 \alpha - 12 m^{4} + 50 m^{3} - 60 m^{2} - 24 m + 64\right)}{2 \left(\alpha + 1\right)^{2} \cdot \left(4 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(- 2 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$$

**State 5**: {{1}, {2}, {3}}

$$\pi_{5} = - \frac{\alpha^{2} \cdot \left(4 \alpha^{2} m^{3} - 24 \alpha^{2} m^{2} + 40 \alpha^{2} m - 32 \alpha^{2} + \alpha m^{6} - 11 \alpha m^{5} + 42 \alpha m^{4} - 74 \alpha m^{3} + 44 \alpha m^{2} + 32 \alpha m - 64 \alpha - 3 m^{5} + 25 m^{4} - 72 m^{3} + 80 m^{2} - 16 m - 32\right)}{\left(\alpha + 1\right)^{2} \cdot \left(4 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(- 2 \alpha m + 8 \alpha + m^{3} - 7 m^{2} + 8 m\right)}$$

## Verification

Sum of stationary probabilities:

$$\sum_i \pi_i = 1$$

(Should equal 1)

