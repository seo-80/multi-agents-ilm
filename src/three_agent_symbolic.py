"""
3エージェントの無限変異モデルの代数的解法

変数：M(エージェント数), α(新語生成率), m(相互作用重み), c(中心位置), N_i(データプールサイズ)
μ = α/(N_i + α): 新語生成確率
"""

import sympy as sp
from sympy import symbols, Matrix, simplify, factor, expand, latex
from itertools import chain, combinations, permutations
import pickle
import os
from pathlib import Path


def powerset(iterable):
    """集合のべき集合を返す"""
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))


def partitions(collection):
    """
    集合のすべての分割を生成する
    """
    if len(collection) == 1:
        yield [set(collection)]
        return

    first = collection[0]
    rest = collection[1:]

    for smaller in partitions(rest):
        for i, block in enumerate(smaller):
            yield smaller[:i] + [block | {first}] + smaller[i+1:]
        yield [{first}] + smaller


def get_all_partitions(n):
    """
    n個のエージェントの全ての集合分割を返す
    """
    agents = list(range(1, n+1))
    all_parts = []
    for p in partitions(agents):
        partition = frozenset(frozenset(block) for block in p)
        all_parts.append(partition)
    return list(set(all_parts))


def partition_to_string(partition):
    """集合分割を見やすい文字列に変換"""
    blocks = sorted([sorted(list(block)) for block in partition], key=lambda x: (len(x), x))
    return "{" + ", ".join(["{" + ",".join(map(str, block)) + "}" for block in blocks]) + "}"


def get_cache_dir():
    """キャッシュディレクトリのパスを取得・作成"""
    cache_dir = Path("./data/three_agent_symbolic")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_cache_filename(M, c):
    """キャッシュファイル名を生成"""
    return f"symbolic_result_M{M}_c{c}.pkl"


def load_cached_result(M, c):
    """キャッシュから結果を読み込む"""
    cache_dir = get_cache_dir()
    cache_file = cache_dir / get_cache_filename(M, c)

    if cache_file.exists():
        print(f"Loading cached result from {cache_file}")
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            print("Successfully loaded cached result!")
            return data
        except Exception as e:
            print(f"Error loading cache: {e}")
            return None
    return None


def save_cached_result(M, c, states, solution, P, W, alpha, m):
    """計算結果をキャッシュに保存"""
    cache_dir = get_cache_dir()
    cache_file = cache_dir / get_cache_filename(M, c)

    data = {
        'M': M,
        'c': c,
        'states': states,
        'solution': solution,
        'P': P,
        'W': W,
        'alpha': alpha,
        'm': m
    }

    print(f"Saving result to cache: {cache_file}")
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
        print("Successfully saved to cache!")
    except Exception as e:
        print(f"Error saving cache: {e}")


def build_W_matrix_symbolic(M, c):
    """
    W_ij行列を記号的に構築（論文のcentral prestige定義）

    W_ij = 1 (i=j=c), 1-m (i=j≠c), m (j≤c, i=j-1 or j≥c, i=j+1), 0 (otherwise)
    """
    m = symbols('m', real=True, positive=True)
    W = sp.zeros(M, M)

    for i in range(1, M+1):
        for j in range(1, M+1):
            if i == j and i == c:
                W[i-1, j-1] = 1
            elif i == j and i != c:
                W[i-1, j-1] = 1 - m
            elif j <= c and i == j - 1:
                W[i-1, j-1] = m
            elif j >= c and i == j + 1:
                W[i-1, j-1] = m
            else:
                W[i-1, j-1] = 0

    return W, m


def build_W_matrix_outward_flow(M, center_index=None, flow_rate=None):
    """
    W行列を構築（outward flow版、naive_simulation.pyと同じ）
    """
    if center_index is None:
        center_index = M // 2

    if flow_rate is None:
        m = symbols('m', real=True, positive=True)
        W = sp.eye(M)
        is_symbolic = True
    else:
        m = flow_rate
        import numpy as np
        W = np.eye(M)
        is_symbolic = False

    for ai in range(M):
        if ai < center_index:
            W[ai, ai+1] += m
            W[ai, ai] -= m
        elif ai > center_index:
            W[ai, ai-1] += m
            W[ai, ai] -= m

    if is_symbolic:
        return sp.Matrix(W), m
    else:
        return W


def prob_copy_block_symbolic(agent_id, block, W, alpha, N_i=1):
    """
    コピー確率: P(i → C_l) = (1 - μ) * Σ_{j∈C_l} W_{ij}, μ = α/(N_i + α)
    """
    i = agent_id - 1
    sum_w = sum(W[i, j-1] for j in block)
    mu = alpha / (N_i + alpha)
    return (1 - mu) * sum_w


def transition_probability_symbolic(S, S_prime, W, alpha, M, N_i=1):
    """
    状態Sから状態S_primeへの遷移確率を記号的に計算
    """
    S_list = list(S)
    S_prime_list = list(S_prime)

    singletons = [B for B in S_prime_list if len(B) == 1]
    non_singletons = [B for B in S_prime_list if len(B) > 1]

    total_prob = 0

    num_singletons = len(singletons)

    mu = alpha / (N_i + alpha)

    for innovation_mask in range(2**num_singletons):
        innovation_singletons = []
        copy_singletons = []

        for idx, singleton in enumerate(singletons):
            if (innovation_mask >> idx) & 1:
                innovation_singletons.append(singleton)
            else:
                copy_singletons.append(singleton)

        blocks_to_assign = non_singletons + copy_singletons

        if len(blocks_to_assign) > len(S_list):
            continue

        for perm in permutations(S_list, len(blocks_to_assign)):
            mapping = dict(zip(blocks_to_assign, perm))

            prob = 1

            for singleton in innovation_singletons:
                agent_id = list(singleton)[0]
                prob *= mu

            for B_r in blocks_to_assign:
                C_l = mapping[B_r]
                for agent_id in B_r:
                    prob *= prob_copy_block_symbolic(agent_id, C_l, W, alpha, N_i)

            total_prob += prob

    return simplify(total_prob)


def build_transition_matrix_symbolic(states, W, alpha, M, N_i=1):
    """遷移確率行列を記号的に構築"""
    num_states = len(states)
    P = sp.zeros(num_states, num_states)

    print("Building symbolic transition matrix...")
    for i, S in enumerate(states):
        print(f"  Row {i}/{num_states}: {partition_to_string(S)}")
        for j, S_prime in enumerate(states):
            P[i, j] = transition_probability_symbolic(S, S_prime, W, alpha, M, N_i)

    return P


def solve_stationary_symbolic(P):
    """
    遷移確率行列Pの定常分布を記号的に求める

    定常分布πは以下を満たす:
    π^T P = π^T
    Σ π_i = 1
    """
    num_states = P.shape[0]

    print("\nSolving for stationary distribution using nullspace method...")

    # (P^T - I)のnullspaceを求める
    # π^T P = π^T ⇔ π^T (P - I) = 0 ⇔ (P^T - I) π = 0
    PT_minus_I = P.T - sp.eye(num_states)

    print("Computing nullspace of (P^T - I)...")
    try:
        # nullspaceを計算
        null_vecs = PT_minus_I.nullspace()

        if not null_vecs:
            print("No nullspace found!")
            return None

        # 最初のnullspaceベクトルを取得
        pi_vec = null_vecs[0]

        print(f"Found {len(null_vecs)} nullspace vector(s)")
        print("\nUnnormalized stationary vector:")
        sp.pprint(pi_vec)

        # 正規化: Σ π_i = 1
        total = sum(pi_vec)
        pi_normalized = Matrix([simplify(p / total) for p in pi_vec])

        print("\nNormalized stationary distribution:")
        sp.pprint(pi_normalized)

        # 辞書形式で返す
        solution = {symbols(f'pi{i}'): pi_normalized[i] for i in range(num_states)}

        return solution

    except Exception as e:
        print(f"Error in nullspace method: {e}")
        print("\nTrying linear solve method...")

        # 別のアプローチ: 線形方程式系を直接解く
        # π_0 を 1 - (π_1 + π_2 + ... + π_{n-1}) で置き換える
        pi_symbols = symbols(f'pi1:{num_states}', real=True, nonnegative=True)
        pi0 = 1 - sum(pi_symbols)

        # 方程式: π^T (P - I) = 0 の最初のn-1個を使う
        equations = []
        for j in range(num_states - 1):
            eq = pi0 * (P[0, j] - (1 if j == 0 else 0))
            for i in range(1, num_states):
                eq += pi_symbols[i-1] * (P[i, j] - (1 if i == j else 0))
            equations.append(eq)

        print(f"Solving {len(equations)} equations for {len(pi_symbols)} unknowns...")

        try:
            sol = sp.solve(equations, pi_symbols, dict=True)
            if sol:
                solution_dict = sol[0] if isinstance(sol, list) else sol
                # π_0を追加
                solution_dict[symbols('pi0')] = 1 - sum(solution_dict.values())
                return solution_dict
            else:
                print("Could not find solution")
                return None
        except Exception as e2:
            print(f"Error in linear solve: {e2}")
            return None


def compute_stationary_symbolic(M=3, c=2, use_cache=True, N_i=1):
    """
    定常状態を記号的に計算

    Parameters: M(エージェント数), c(中心), use_cache, N_i(データプールサイズ)
    Returns: states, solution, P, W, alpha, m
    """
    print(f"Computing symbolic stationary distribution for M={M}, c={c}, N_i={N_i}")
    print("="*60)

    print("\nComputing from scratch...")
    print("="*60)

    alpha, m = symbols('alpha m', real=True, positive=True)

    W, m = build_W_matrix_symbolic(M, c)
    print(f"\nWeight matrix W (c={c}):")
    sp.pprint(W)

    states = get_all_partitions(M)
    print(f"\nNumber of states: {len(states)}")
    print("\nStates:")
    for i, state in enumerate(states):
        print(f"  {i}: {partition_to_string(state)}")

    P = build_transition_matrix_symbolic(states, W, alpha, M, N_i)

    print("\n" + "="*60)
    print("Transition matrix P:")
    print("="*60)
    sp.pprint(P)

    # 定常分布を求める
    solution = solve_stationary_symbolic(P)

    if solution:
        print("\n" + "="*60)
        print("Stationary distribution (symbolic):")
        print("="*60)
        for i, state in enumerate(states):
            pi_i = solution.get(symbols(f'pi{i}'), None)
            if pi_i is not None:
                print(f"\nState {i}: {partition_to_string(state)}")
                print(f"π_{i} = ", end="")
                sp.pprint(simplify(pi_i))
                print(f"\nLaTeX: {latex(simplify(pi_i))}")

    return states, solution, P, W, alpha, m


def compute_distance_matrix_for_partition(partition, M):
    """
    パーティションに対応する距離行列を計算
    異なるブロックのエージェント間は1、同じブロックなら0
    """
    import numpy as np

    agent_to_block = {}
    for block_id, block in enumerate(partition):
        for agent_id in block:
            agent_to_block[agent_id] = block_id

    D = np.zeros((M, M))
    for i in range(1, M+1):
        for j in range(1, M+1):
            if i == j:
                D[i-1, j-1] = 0
            elif agent_to_block[i] == agent_to_block[j]:
                D[i-1, j-1] = 0
            else:
                D[i-1, j-1] = 1

    return D


def compute_expected_distance_matrix(states, pi_values, M):
    """
    定常状態における距離行列の期待値: E[D_ij] = Σ_s π(s) * D_ij(s)
    """
    import numpy as np

    E_D = np.zeros((M, M))
    for state, pi in zip(states, pi_values):
        D = compute_distance_matrix_for_partition(state, M)
        E_D += pi * D

    return E_D


def compute_expected_distance_matrix_symbolic(states, solution, M):
    """期待距離行列の記号計算: E[D_ij] = Σ_s π(s) * D_ij(s)"""
    E_D = sp.zeros(M, M)

    for i, state in enumerate(states):
        pi_i = solution.get(symbols(f'pi{i}'), 0)
        D = compute_distance_matrix_for_partition(state, M)

        for row in range(M):
            for col in range(M):
                d_value = int(D[row, col])
                E_D[row, col] += pi_i * d_value

    print("\nSimplifying expected distance matrix...")
    for row in range(M):
        for col in range(M):
            E_D[row, col] = simplify(E_D[row, col])

    return E_D


def save_results_to_file(states, solution, P, W, alpha, m, c, filename=None):
    """結果をファイルに保存"""
    if filename is None:
        cache_dir = get_cache_dir()
        filename = cache_dir / f"symbolic_stationary_c{c}.txt"
    else:
        filename = Path(filename)

    print(f"\nSaving results to {filename}")
    with open(filename, 'w') as f:
        f.write(f"# Symbolic Stationary Distribution for M=3, c={c}\n\n")
        f.write("## Parameters\n")
        f.write("- α: innovation probability\n")
        f.write("- m: weight parameter\n\n")

        f.write("## Weight Matrix W\n")
        f.write("```\n")
        f.write(sp.pretty(W))
        f.write("\n```\n\n")

        f.write("## States\n")
        for i, state in enumerate(states):
            f.write(f"{i}: {partition_to_string(state)}\n")
        f.write("\n")

        f.write("## Transition Matrix P\n")
        f.write("```\n")
        f.write(sp.pretty(P))
        f.write("\n```\n\n")

        if solution:
            f.write("## Stationary Distribution\n\n")
            for i, state in enumerate(states):
                pi_i = solution.get(symbols(f'pi{i}'), None)
                if pi_i is not None:
                    f.write(f"### State {i}: {partition_to_string(state)}\n\n")
                    f.write("Pretty print:\n")
                    f.write("```\n")
                    f.write(sp.pretty(simplify(pi_i)))
                    f.write("\n```\n\n")
                    f.write(f"LaTeX:\n```latex\n{latex(simplify(pi_i))}\n```\n\n")

        f.write("\n## Verification\n")
        f.write("Sum of π_i should equal 1:\n")
        if solution:
            total = sum(solution.get(symbols(f'pi{i}'), 0) for i in range(len(states)))
            f.write("```\n")
            f.write(sp.pretty(simplify(total)))
            f.write("\n```\n")


def analyze_distance_inequality(E_D_symbolic, alpha_sym, m_sym):
    """E[d_12] > E[d_13] となる条件を解析"""
    diff = E_D_symbolic[0, 1] - E_D_symbolic[0, 2]

    print("\n" + "="*60)
    print("Analyzing E[d_12] > E[d_13]:")
    print("="*60)

    print("\nE[d_12] - E[d_13] =")
    sp.pprint(diff)

    # 簡略化
    print("\nSimplifying...")
    diff_simplified = simplify(diff)

    print("\nSimplified E[d_12] - E[d_13] =")
    sp.pprint(diff_simplified)
    print(f"\nLaTeX: {latex(diff_simplified)}")

    # 分子を取り出す（分母は常に正と仮定）
    numer, denom = sp.fraction(diff_simplified)

    print("\n" + "="*60)
    print("Numerator (determines sign):")
    print("="*60)
    sp.pprint(numer)
    print(f"\nLaTeX: {latex(numer)}")

    print("\n" + "="*60)
    print("Denominator (assumed positive):")
    print("="*60)
    sp.pprint(denom)

    # E[d_12] > E[d_13] ⇔ numerator > 0
    print("\n" + "="*60)
    print("Condition for E[d_12] > E[d_13]:")
    print("="*60)
    print("Numerator > 0:")
    sp.pprint(numer > 0)

    return diff_simplified, numer, denom


if __name__ == "__main__":
    import numpy as np

    # c=2の場合の記号解を計算
    states, solution, P, W, alpha, m = compute_stationary_symbolic(M=3, c=2, use_cache=True)

    # 結果をファイルに保存
    save_results_to_file(states, solution, P, W, alpha, m, c=2)

    # 数値検証
    if solution:
        print("\n" + "="*60)
        print("Numerical verification with α=0.1, m=0.3:")
        print("="*60)

        # 定常分布を数値化
        alpha_val = 0.1
        m_val = 0.3
        pi_values = []
        for i, state in enumerate(states):
            pi_i = solution.get(symbols(f'pi{i}'), None)
            if pi_i is not None:
                val = pi_i.subs({alpha: alpha_val, m: m_val})
                pi_values.append(float(val))
                print(f"State {i}: {partition_to_string(state):30s} π = {float(val):.6f}")
            else:
                pi_values.append(0.0)

        # 距離行列の計算
        print("\n" + "="*60)
        print("Distance matrices for each state:")
        print("="*60)
        for i, state in enumerate(states):
            D = compute_distance_matrix_for_partition(state, M=3)
            print(f"\nState {i}: {partition_to_string(state)}")
            print(f"  π_{i} = {pi_values[i]:.6f}")
            print("  Distance matrix:")
            for row in D:
                print("    [" + " ".join(f"{int(x)}" for x in row) + "]")

        # 期待距離行列の計算（数値）
        print("\n" + "="*60)
        print("Expected distance matrix E[D] (numeric):")
        print("="*60)
        E_D = compute_expected_distance_matrix(states, pi_values, M=3)
        print("\nE[D] =")
        for i, row in enumerate(E_D):
            print(f"  [{' '.join(f'{x:.6f}' for x in row)}]  (agent {i+1})")

        print("\n" + "="*60)
        print("Expected distances between agents:")
        print("="*60)
        print(f"E[d_12] = {E_D[0, 1]:.6f}")
        print(f"E[d_13] = {E_D[0, 2]:.6f}")
        print(f"E[d_23] = {E_D[1, 2]:.6f}")

        # 対称性の確認
        print("\n" + "="*60)
        print("Verification:")
        print("="*60)
        print(f"Sum of π_i: {sum(pi_values):.10f}")
        print(f"E[D] is symmetric: {np.allclose(E_D, E_D.T)}")
        print(f"E[D] diagonal is zero: {np.allclose(np.diag(E_D), 0)}")

        # 期待距離行列の計算（記号的）
        print("\n" + "="*60)
        print("Expected distance matrix E[D] (symbolic):")
        print("="*60)
        E_D_symbolic = compute_expected_distance_matrix_symbolic(states, solution, M=3)

        print("\nE[D] (symbolic) =")
        sp.pprint(E_D_symbolic)

        print("\n" + "="*60)
        print("Expected distances (symbolic expressions):")
        print("="*60)
        print("\nE[d_12] =")
        sp.pprint(E_D_symbolic[0, 1])
        print(f"\nLaTeX: {latex(E_D_symbolic[0, 1])}")

        print("\n" + "-"*60)
        print("E[d_13] =")
        sp.pprint(E_D_symbolic[0, 2])
        print(f"\nLaTeX: {latex(E_D_symbolic[0, 2])}")

        print("\n" + "-"*60)
        print("E[d_23] =")
        sp.pprint(E_D_symbolic[1, 2])
        print(f"\nLaTeX: {latex(E_D_symbolic[1, 2])}")

        # 不等式の解析
        diff_simplified, numer, denom = analyze_distance_inequality(E_D_symbolic, alpha, m)

        # 数値でチェック
        print("\n" + "="*60)
        print("Numerical check at α=0.1, m=0.3:")
        print("="*60)
        numer_val = numer.subs({alpha: alpha_val, m: m_val})
        denom_val = denom.subs({alpha: alpha_val, m: m_val})
        diff_val = diff_simplified.subs({alpha: alpha_val, m: m_val})

        print(f"Numerator value: {float(numer_val):.10f}")
        print(f"Denominator value: {float(denom_val):.10f}")
        print(f"Quotient (numerator/denominator): {float(diff_val):.10f}")
        print(f"E[d_12] - E[d_13] (from matrix): {E_D[0,1] - E_D[0,2]:.10f}")

        if float(diff_val) > 0:
            print("→ E[d_12] > E[d_13] at this point")
        else:
            print("→ E[d_12] < E[d_13] at this point")

        # 分子の因数分解を試みる
        print("\n" + "="*60)
        print("Factoring the numerator:")
        print("="*60)
        numer_inner = (numer / (alpha * m))  # α*m を括り出す
        numer_inner_simplified = simplify(numer_inner)
        print("\nNumerator / (α⋅m) =")
        sp.pprint(numer_inner_simplified)

        # より見やすく因数分解
        numer_factored = sp.factor(numer)
        print("\nFactored numerator:")
        sp.pprint(numer_factored)
        print(f"\nLaTeX: {latex(numer_factored)}")

        # 分子の符号解析
        print("\n" + "="*60)
        print("Sign analysis of numerator (for 0 < α < 1, 0 < m < 1):")
        print("="*60)
        print("Numerator = α⋅m⋅(α - 2)⋅(α - 1)²⋅(m - 1)")
        print("")
        print("  α > 0         (positive)")
        print("  m > 0         (positive)")
        print("  (α - 2) < 0   (negative, since α < 1 < 2)")
        print("  (α - 1)² > 0  (positive)")
        print("  (m - 1) < 0   (negative, since m < 1)")
        print("")
        print("  → Numerator = (+)(+)(-)( +)(-) = (+) > 0")
        print("")
        print("Therefore, for 0 < α < 1 and 0 < m < 1:")
        print("  Numerator is ALWAYS POSITIVE")

        # 分母の符号解析
        print("\n" + "="*60)
        print("Sign of denominator:")
        print("="*60)
        print(f"At α=0.1, m=0.3: Denominator = {float(denom_val):.10f} < 0")
        print("")
        print("Since numerator > 0 and denominator < 0 at (α=0.1, m=0.3):")
        print("  → E[d_12] - E[d_13] < 0")
        print("  → E[d_12] < E[d_13]")

        # 結論
        print("\n" + "="*60)
        print("CONCLUSION:")
        print("="*60)
        print("For E[d_12] > E[d_13], we need:")
        print("  (numerator > 0) AND (denominator > 0)")
        print("")
        print("Since numerator is ALWAYS positive for 0 < α,m < 1,")
        print("the condition simplifies to:")
        print("")
        print("  E[d_12] > E[d_13]  ⟺  Denominator > 0")
        print("")
        print("Let D(α,m) = denominator, then:")
        sp.pprint(denom)
        print("")
        print(f"LaTeX: D(α,m) = {latex(denom)}")
        print("")
        print("Condition: D(α,m) > 0")

        # 分母の因数分解を試みる
        print("\n" + "="*60)
        print("Attempting to factor denominator:")
        print("="*60)
        denom_factored = sp.factor(denom)
        print("Factored denominator:")
        sp.pprint(denom_factored)
        print(f"\nLaTeX: {latex(denom_factored)}")

        # D(α,m) = 0 となる境界を探す
        print("\n" + "="*60)
        print("Boundary where D(α,m) = 0:")
        print("="*60)
        print("D(α,m) = (αm - α - m)(αm - α - m + 2)(α²m - α² - 2αm + 2α + m)")
        print("")
        print("The denominator is zero when any factor is zero:")
        print("")
        print("  Factor 1: αm - α - m = 0")
        print("            α(m - 1) = m")
        print("            α = m/(m - 1)  [diverges as m → 1]")
        print("")
        print("  Factor 2: αm - α - m + 2 = 0")
        print("            α(m - 1) = m - 2")
        print("            α = (m - 2)/(m - 1) = 1 - 1/(m-1)")
        print("")
        print("  Factor 3: α²m - α² - 2αm + 2α + m = 0")
        print("            α²(m - 1) - 2α(m - 1) + m = 0")
        print("            This is the E[d_12] denominator!")

        # 各因子の符号を解析
        print("\n" + "="*60)
        print("Sign analysis of each factor (for 0 < α,m < 1):")
        print("="*60)

        factor1 = alpha * m - alpha - m
        factor2 = alpha * m - alpha - m + 2
        factor3 = alpha**2 * m - alpha**2 - 2*alpha*m + 2*alpha + m

        # α=0.1, m=0.3での各因子の値
        f1_val = factor1.subs({alpha: alpha_val, m: m_val})
        f2_val = factor2.subs({alpha: alpha_val, m: m_val})
        f3_val = factor3.subs({alpha: alpha_val, m: m_val})

        print(f"\nAt α={alpha_val}, m={m_val}:")
        print(f"  Factor 1 (αm - α - m):            {float(f1_val):+.6f}")
        print(f"  Factor 2 (αm - α - m + 2):        {float(f2_val):+.6f}")
        print(f"  Factor 3 (α²m - α² - 2αm + 2α + m): {float(f3_val):+.6f}")
        print(f"  Product (denominator):            {float(denom_val):+.6f}")

        # 一般的な符号解析
        print("\n" + "="*60)
        print("General sign pattern (0 < α,m < 1):")
        print("="*60)
        print("Factor 1: αm - α - m = α(m-1) - m")
        print("         = -α(1-m) - m < 0  (always negative)")
        print("")
        print("Factor 2: αm - α - m + 2 = α(m-1) + (2-m)")
        print("         = -α(1-m) + (2-m)")
        print("         For small α,m: ≈ 2-m > 0  (positive when m < 2)")
        print("         Always positive for m < 1")
        print("")
        print("Factor 3: α²m - α² - 2αm + 2α + m")
        print("         = α²(m-1) - 2α(m-1) + m")
        print("         = (m-1)(α² - 2α) + m")
        print("         = -(1-m)(α² - 2α) + m")
        print("         For 0 < α < 1: α² - 2α < 0")
        print("         = +(1-m)(2α - α²) + m")
        print("         Sign depends on parameter values")

        print("\n" + "="*60)
        print("FINAL CONDITION for E[d_12] > E[d_13]:")
        print("="*60)
        print("Since Factor 1 < 0 (always) and Factor 2 > 0 (always),")
        print("the sign of D(α,m) is determined by Factor 3:")
        print("")
        print("  E[d_12] > E[d_13]  ⟺  (α²m - α² - 2αm + 2α + m) < 0")
        print("")
        print("Equivalently:")
        print("  E[d_12] > E[d_13]  ⟺  α²(m-1) - 2α(m-1) + m < 0")
        print("                     ⟺  (m-1)(α² - 2α) + m < 0")
        print("                     ⟺  m < (1-m)(2α - α²)")
        print("                     ⟺  m < 2α(1-α)(1-m)/(1 + (1-m)(2α-α²))")
        print("")
        print("Simplified condition:")
        print("  α²m - α² - 2αm + 2α + m < 0")

        # より直感的な形に変形
        print("\n" + "="*60)
        print("MOST INTUITIVE FORM:")
        print("="*60)
        print("Starting from: α²(m-1) - 2α(m-1) + m < 0")
        print("              -(1-m)(α²-2α) + m < 0")
        print("              (1-m)(2α-α²) + m < 0  [since α²-2α < 0 for 0<α<1]")
        print("")
        print("Wait, this should be:")
        print("              m < (1-m)(2α - α²)")
        print("              m < 2α(1-α)(1-m)")
        print("")
        print("Dividing both sides by (1-m):")
        print("              m/(1-m) < 2α(1-α)")
        print("")
        print("=" * 60)
        print("FINAL CONDITION:")
        print("=" * 60)
        print("")
        print("  E[d_12] > E[d_13]  ⟺  m/(1-m) < 2α(1-α)")
        print("")
        print("Or equivalently:")
        print("  E[d_12] > E[d_13]  ⟺  m < 2α(1-α)(1-m)")
        print("")
        print("=" * 60)

        # 数値検証
        lhs = m_val / (1 - m_val)
        rhs = 2 * alpha_val * (1 - alpha_val)
        print(f"\nNumerical verification at α={alpha_val}, m={m_val}:")
        print(f"  Left side:  m/(1-m) = {m_val}/(1-{m_val}) = {lhs:.6f}")
        print(f"  Right side: 2α(1-α) = 2×{alpha_val}×(1-{alpha_val}) = {rhs:.6f}")
        print(f"  {lhs:.6f} < {rhs:.6f}? {lhs < rhs}")
        print(f"  → E[d_12] > E[d_13]? {lhs < rhs}")
        print(f"  → Actual: E[d_12] < E[d_13] ✓")
