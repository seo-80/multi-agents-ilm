# Distance Ordering in case4: Parameter and M Dependence

## Summary

The distance ordering between "adjacent-to-center" and "across-center" agents depends on both M (number of agents) and parameters (m, α).

## Results Comparison

### M=3, case4 (outward flow + centralized innovation)

**Symbolic Analysis (all α > 0, 0 < m < 1):**
```
E[d_12] < E[d_13]  ALWAYS
```
- d_12: endpoint to center
- d_13: endpoint to endpoint

**Numerical Simulation (m=0.3, α=0.1, N_i=1, 677 snapshots):**
```
E[d_01] = 0.323  (endpoint to center)
E[d_02] = 0.356  (endpoint to endpoint)
→ d_01 < d_02  ✓ Matches symbolic
```

**Conclusion**: M=3 symbolic and simulation agree.

### M=7, case4 (outward flow + centralized innovation)

**Numerical Simulation (m=0.01, α=0.001, N_i=1, 26,682 snapshots):**

#### Endpoint distances (3 hops from center):
```
E[d_04] = 0.249  (endpoint to center)
E[d_06] = 0.165  (endpoint to endpoint, 6 hops)
→ d_04 > d_06  ✗ OPPOSITE to M=3!
```

#### Adjacent-to-center distances (1 hop from center):
```
E[d_23] = 0.091  (adjacent to center)
E[d_24] = 0.089  (adjacent to adjacent, 2 hops crossing center)
→ d_23 > d_24  ✗ Same reversal pattern
```

**Conclusion**: M=7 with small m shows opposite ordering.

## Key Observations

### 1. Symmetry Through Center

In M=7, agents equidistant from center are highly synchronized:

| Pair | Network Hops | Crosses Center? | Expected Distance |
|------|--------------|-----------------|-------------------|
| (2,4) | 2 | Yes | 0.089 |
| (1,5) | 4 | Yes | 0.137 |
| (0,6) | 6 | Yes | 0.165 |
| (1,2) | 1 | No | 0.090 |
| (0,1) | 1 | No | 0.084 |

**Pattern**: Crossing the center synchronizes agents!

### 2. Distance vs Network Hops

For M=7, m=0.01, α=0.001:

- **1 hop**: 0.084-0.091 (very similar)
- **2 hops**:
  - Crossing center: 0.089 ⭐
  - Not crossing: 0.169 (almost 2x larger!)
- **3 hops**: 0.171-0.250
- **6 hops** (endpoints): 0.165 ⭐ (smaller than 3 hops!)

**Anomaly**: Crossing the center reduces expected distance below what pure hop count would predict.

### 3. Parameter Dependence

| M | m | α | Pattern | Match Symbolic? |
|---|---|---|---------|-----------------|
| 3 | 0.3 | 0.1 | d_endpoint-center < d_endpoint-endpoint | ✓ Yes |
| 7 | 0.01 | 0.001 | d_endpoint-center > d_endpoint-endpoint | ✗ No (opposite) |

## Hypotheses

### Hypothesis A: M Dependence (Topology Effect)

**For M=3**: Only endpoints and center exist. No intermediate agents.

**For M≥5**: Intermediate agents create "layers" from center.
- Agents in the same layer synchronize through the center
- This creates different distance patterns

**Prediction**: M=5 should show intermediate behavior.

**Test**: Run M=5 symbolic analysis (52 states, feasible).

### Hypothesis B: Parameter Regime (Small m Limit)

**For large m** (e.g., m=0.3): Strong coupling dominates.
- Information propagates quickly
- Local neighbors strongly synchronized
- Pattern: neighbor-to-center < neighbor-to-far

**For small m** (e.g., m=0.01): Weak coupling, rare updates.
- Information propagates slowly through chain
- Center acts as "hub" synchronizing distant agents
- Pattern: symmetric-through-center < local-to-center

**Prediction**: M=7 with m=0.3 should show same pattern as M=3.

**Test**: Check if M=7 simulation exists with larger m and N_i=1.

### Hypothesis C: Time Scale Separation

With m=0.01 and α=0.001:
- Innovation time scale: ~1000 steps
- Propagation time scale: ~100 steps per hop
- For M=7 endpoints: ~700 steps to propagate from center

**Possible mechanism:**
1. Center innovates (rare event)
2. Innovation propagates slowly outward
3. Meanwhile, center might innovate again
4. Endpoints often "miss" intermediate variants
5. But agents 2 and 4 (adjacent to center) see correlated variants
6. Result: Cross-center agents more synchronized than expected

**Prediction**: Larger m should reduce this effect.

## Implications for Symbolic Analysis

The symbolic analysis for M=3 proved:
```
E[d_12] - E[d_13] < 0  for all α > 0, 0 < m < 1
```

But M=7 simulation shows this can be violated for:
- Different M (topology)
- Small m regime

**Questions:**
1. Does the symbolic M=3 result hold in the m→0 limit?
2. If we computed symbolic M=7, would it match simulation?
3. Is there a critical M* where the pattern flips?
4. Is there a critical m* below which the pattern flips?

## Next Steps

1. **Verify M=3 in small m regime**
   - Run M=3 simulation with m=0.01, α=0.001
   - Check if pattern matches symbolic or flips

2. **Compute M=5 symbolic** (52 states, feasible)
   - Compare d_23 (adjacent to center 3) with d_24 (adjacent pair 2-4)
   - See if reversal occurs

3. **Parameter sweep on M=7**
   - Find critical m* where pattern flips
   - Test hypothesis B

4. **Analytical investigation**
   - Examine symbolic expressions for M=3 in small m limit
   - Understand why small m might cause reversal

5. **Check simulation convergence**
   - Plot d_04 and d_06 vs time for M=7
   - Verify steady state reached

## Technical Notes

- **Distance metric**: With N_i=1, normalized Manhattan distance = {0, 1}
- **Symmetry**: All distance matrices are symmetric (verified)
- **Topology**: Linear chain with center in middle
- **Flow**: Outward from center (case4)
- **Innovation**: Only center innovates (case4)

---

**Date**: 2025-11-05
**Key Finding**: Distance ordering depends on both M and parameters; M=7 small-m regime shows opposite pattern from M=3.
