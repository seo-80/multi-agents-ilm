# M-Agent Stationary State Analysis: M=3, CASE1

## Parameters

- **Number of agents (M)**: 3
- **Center prestige**: False
- **Centralized neologism creation**: False

## Case Description

**Case 1**: Symmetric bidirectional interaction + Uniform innovation
- All agents interact symmetrically with neighbors
- All agents create innovations equally (α_i = α for all i)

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
- \frac{m \left(m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\left(m - 2\right) \left(- 2 \alpha + m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m \left(2 \alpha + m\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{m \left(2 \alpha + 1\right) \left(m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\alpha \left(2 \alpha^{2} + 6 \alpha + m^{2} - 2 m + 4\right)}{2 \left(\alpha + 1\right)^{3}} \\
- \frac{m \left(3 m - 4\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{m \left(4 \alpha m - 6 \alpha + m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{2 \alpha m^{2} - 4 \alpha m + 4 \alpha + 5 m^{2} - 8 m + 4}{4 \left(\alpha + 1\right)^{3}} & - \frac{m \left(4 \alpha m - 6 \alpha + m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\alpha \left(2 \alpha^{2} + 6 \alpha + 3 m^{2} - 4 m + 4\right)}{2 \left(\alpha + 1\right)^{3}} \\
- \frac{m \left(m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{m \left(2 \alpha + 1\right) \left(m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m \left(2 \alpha + m\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\left(m - 2\right) \left(- 2 \alpha + m - 2\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{\alpha \left(2 \alpha^{2} + 6 \alpha + m^{2} - 2 m + 4\right)}{2 \left(\alpha + 1\right)^{3}} \\
- \frac{m^{2} \left(m - 1\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m \left(- 3 \alpha m + 4 \alpha + m^{2} - 4 m + 4\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m^{2} \left(\alpha + m\right)}{4 \left(\alpha + 1\right)^{3}} & \frac{m \left(- 3 \alpha m + 4 \alpha + m^{2} - 4 m + 4\right)}{4 \left(\alpha + 1\right)^{3}} & - \frac{- 4 \alpha^{3} - 12 \alpha^{2} - 5 \alpha m^{2} + 8 \alpha m - 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m - 4}{4 \left(\alpha + 1\right)^{3}}
\end{bmatrix}
$$

## Stationary Distribution π

The long-term probability of being in each state:

**State 1**: {{1,2,3}}

$$\pi_{1} = \frac{m^{2} \left(- 8 \alpha^{4} m + 8 \alpha^{4} - 32 \alpha^{3} m + 32 \alpha^{3} + 2 \alpha^{2} m^{2} - 60 \alpha^{2} m + 64 \alpha^{2} + 4 \alpha m^{2} - 56 \alpha m + 64 \alpha + 2 m^{5} - 21 m^{4} + 73 m^{3} - 112 m^{2} + 64 m\right)}{\left(4 \alpha^{3} + 12 \alpha^{2} + 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}\right)}$$

**State 2**: {{2,3}, {1}}

$$\pi_{2} = - \frac{4 \alpha m \left(6 \alpha^{4} m - 8 \alpha^{4} - 2 \alpha^{3} m^{2} + 32 \alpha^{3} m - 40 \alpha^{3} - \alpha^{2} m^{3} - \alpha^{2} m^{2} + 54 \alpha^{2} m - 72 \alpha^{2} + 3 \alpha m^{4} - 17 \alpha m^{3} + 32 \alpha m^{2} + 12 \alpha m - 48 \alpha + 6 m^{4} - 31 m^{3} + 59 m^{2} - 40 m\right)}{\left(4 \alpha^{3} + 12 \alpha^{2} + 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}\right)}$$

**State 3**: {{1,3}, {2}}

$$\pi_{3} = \frac{4 \alpha m^{2} \cdot \left(2 \alpha^{4} + 2 \alpha^{3} m + 8 \alpha^{3} + \alpha^{2} m^{2} + \alpha^{2} m + 18 \alpha^{2} + \alpha m^{3} - \alpha m^{2} - 2 \alpha m + 20 \alpha + 2 m^{3} - 5 m^{2} + m + 8\right)}{\left(4 \alpha^{3} + 12 \alpha^{2} + 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}\right)}$$

**State 4**: {{1,2}, {3}}

$$\pi_{4} = - \frac{4 \alpha m \left(6 \alpha^{4} m - 8 \alpha^{4} - 2 \alpha^{3} m^{2} + 32 \alpha^{3} m - 40 \alpha^{3} - \alpha^{2} m^{3} - \alpha^{2} m^{2} + 54 \alpha^{2} m - 72 \alpha^{2} + 3 \alpha m^{4} - 17 \alpha m^{3} + 32 \alpha m^{2} + 12 \alpha m - 48 \alpha + 6 m^{4} - 31 m^{3} + 59 m^{2} - 40 m\right)}{\left(4 \alpha^{3} + 12 \alpha^{2} + 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}\right)}$$

**State 5**: {{1}, {2}, {3}}

$$\pi_{5} = - \frac{4 \alpha^{2} \left(- 8 \alpha^{5} - 56 \alpha^{4} - 4 \alpha^{3} m - 152 \alpha^{3} + 10 \alpha^{2} m^{2} - 36 \alpha^{2} m - 192 \alpha^{2} + 2 \alpha m^{4} - 14 \alpha m^{3} + 56 \alpha m^{2} - 100 \alpha m - 96 \alpha + 3 m^{4} - 21 m^{3} + 64 m^{2} - 88 m\right)}{\left(4 \alpha^{3} + 12 \alpha^{2} + 12 \alpha + 2 m^{3} - 7 m^{2} + 8 m\right) \left(8 \alpha^{4} + 32 \alpha^{3} - 10 \alpha^{2} m^{2} + 20 \alpha^{2} m + 32 \alpha^{2} - 20 \alpha m^{2} + 40 \alpha m + m^{4} - 7 m^{3} + 8 m^{2}\right)}$$

## Verification

Sum of stationary probabilities:

$$\sum_i \pi_i = 1$$

(Should equal 1)

