"""
3エージェントの無限変異モデルにおける定常状態の計算

エージェント数N=3で、全てのα_i = αが同じ値の場合の定常分布を計算する。
"""

import numpy as np
from itertools import chain, combinations
from typing import List, Set, Tuple, Dict
import matplotlib.pyplot as plt


def powerset(iterable):
    """集合のべき集合を返す"""
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))


def partitions(collection):
    """
    集合のすべての分割を生成する
    例: {1,2,3} -> [{{1,2,3}}, {{1,2},{3}}, {{1,3},{2}}, {{1},{2,3}}, {{1},{2},{3}}]
    """
    if len(collection) == 1:
        yield [set(collection)]
        return

    first = collection[0]
    rest = collection[1:]

    for smaller in partitions(rest):
        # firstを既存のブロックに追加
        for i, block in enumerate(smaller):
            yield smaller[:i] + [block | {first}] + smaller[i+1:]
        # firstを新しいブロックとして追加
        yield [{first}] + smaller


def get_all_partitions(n):
    """
    n個のエージェント（1からn）の全ての集合分割を返す
    各分割は frozenset of frozensets として表現
    """
    agents = list(range(1, n+1))
    all_parts = []
    for p in partitions(agents):
        # リストをfrozensetに変換（順序を無視するため）
        partition = frozenset(frozenset(block) for block in p)
        all_parts.append(partition)
    return list(set(all_parts))  # 重複を除去


def build_W_matrix(n, c, m):
    """
    W_ij行列を構築する

    W_ij = {
        1,      if i=j and i=c
        1-m,    if i=j and i≠c
        m,      if j≤c and i=j-1
        m,      if j≥c and i=j+1
        0,      otherwise
    }

    Parameters:
    -----------
    n : int
        エージェント数
    c : int
        中心エージェント（1からn）
    m : float
        パラメータ（0 ≤ m ≤ 1）

    Returns:
    --------
    W : np.ndarray
        n×n の重み行列
    """
    W = np.zeros((n, n))

    for i in range(1, n+1):
        for j in range(1, n+1):
            if i == j and i == c:
                W[i-1, j-1] = 1.0
            elif i == j and i != c:
                W[i-1, j-1] = 1.0 - m
            elif j <= c and i == j - 1:
                W[i-1, j-1] = m
            elif j >= c and i == j + 1:
                W[i-1, j-1] = m
            else:
                W[i-1, j-1] = 0.0

    return W


def prob_copy_block(agent_id, block, W, alpha, N_i=1):
    """
    エージェントagent_idがblockからコピーする確率を計算

    P(i -> C_l) = (1 - μ_i) * Σ_{j∈C_l} W_{ij}
    where μ_i = alpha / (N_i + alpha)

    Parameters:
    -----------
    agent_id : int
        エージェントのID（1から始まる）
    block : frozenset
        ブロック（エージェントIDの集合）
    W : np.ndarray
        重み行列
    alpha : float
        革新パラメータ
    N_i : int
        各エージェントのデータ数（デフォルト: 1）

    Returns:
    --------
    prob : float
        コピー確率
    """
    i = agent_id - 1  # 0-indexedに変換
    sum_w = sum(W[i, j-1] for j in block)
    mu = alpha / (N_i + alpha)  # シミュレーションと同じ変異率
    return (1 - mu) * sum_w


def transition_probability(S, S_prime, W, alpha, n, N_i=1):
    """
    状態Sから状態S_primeへの遷移確率P(S'|S)を計算

    Parameters:
    -----------
    S : frozenset of frozensets
        現在の状態（集合分割）
    S_prime : frozenset of frozensets
        次の状態（集合分割）
    W : np.ndarray
        重み行列
    alpha : float
        革新パラメータ
    n : int
        エージェント数
    N_i : int
        各エージェントのデータ数（デフォルト: 1）

    Returns:
    --------
    prob : float
        遷移確率
    """
    mu = alpha / (N_i + alpha)  # シミュレーションと同じ変異率
    S_list = list(S)
    S_prime_list = list(S_prime)

    # 単集合（singleton）ブロックと非単集合ブロックを分離
    singletons = [B for B in S_prime_list if len(B) == 1]
    non_singletons = [B for B in S_prime_list if len(B) > 1]

    # 可能な割り当て（mapping）を列挙
    # 非単集合ブロックはSのブロックからコピーする必要がある
    # 単集合ブロックはSのブロックからコピーするか、革新する

    total_prob = 0.0

    # 単集合ブロックの各々について、革新かコピーかを選択
    # 2^(単集合の数) 通りの組み合わせ
    num_singletons = len(singletons)

    for innovation_mask in range(2**num_singletons):
        # innovation_maskのビットで、各単集合が革新かどうかを判定
        innovation_singletons = []
        copy_singletons = []

        for idx, singleton in enumerate(singletons):
            if (innovation_mask >> idx) & 1:
                innovation_singletons.append(singleton)
            else:
                copy_singletons.append(singleton)

        # 全てのブロック（コピーするもの）をSのブロックに割り当てる
        # これは非単集合 + コピーする単集合
        blocks_to_assign = non_singletons + copy_singletons

        if len(blocks_to_assign) > len(S_list):
            # Sのブロック数より多くのブロックを割り当てることはできない（単射の制約）
            continue

        # blocks_to_assignをSのブロックに割り当てる全ての単射を列挙
        from itertools import permutations

        for perm in permutations(S_list, len(blocks_to_assign)):
            # permはblocks_to_assignの各ブロックをSのどのブロックに割り当てるかを示す
            mapping = dict(zip(blocks_to_assign, perm))

            # この割り当てが実現する確率を計算
            prob = 1.0

            # 革新する単集合の確率
            for singleton in innovation_singletons:
                agent_id = list(singleton)[0]
                prob *= mu

            # コピーするブロック（非単集合 + コピーする単集合）の確率
            for B_r in blocks_to_assign:
                C_l = mapping[B_r]
                # B_rの全エージェントがC_lからコピーする確率
                for agent_id in B_r:
                    prob *= prob_copy_block(agent_id, C_l, W, alpha, N_i)

            total_prob += prob

    return total_prob


def build_transition_matrix(states, W, alpha, n, N_i=1):
    """
    遷移確率行列を構築

    Parameters:
    -----------
    states : list
        状態のリスト（各状態は frozenset of frozensets）
    W : np.ndarray
        重み行列
    alpha : float
        革新パラメータ
    n : int
        エージェント数
    N_i : int
        各エージェントのデータ数（デフォルト: 1）

    Returns:
    --------
    P : np.ndarray
        遷移確率行列
    """
    num_states = len(states)
    P = np.zeros((num_states, num_states))

    for i, S in enumerate(states):
        for j, S_prime in enumerate(states):
            P[i, j] = transition_probability(S, S_prime, W, alpha, n, N_i)

    return P


def find_stationary_distribution(P):
    """
    遷移確率行列Pの定常分布を求める

    Parameters:
    -----------
    P : np.ndarray
        遷移確率行列（行確率行列）

    Returns:
    --------
    pi : np.ndarray
        定常分布
    """
    # 固有値問題を解く: P^T * pi = pi
    # つまり (P^T - I) * pi = 0
    eigenvalues, eigenvectors = np.linalg.eig(P.T)

    # 固有値1に対応する固有ベクトルを探す
    idx = np.argmin(np.abs(eigenvalues - 1.0))
    pi = np.real(eigenvectors[:, idx])

    # 正規化（確率分布にする）
    pi = pi / np.sum(pi)

    # 負の値を0にする（数値誤差対策）
    pi = np.maximum(pi, 0)
    pi = pi / np.sum(pi)

    return pi


def partition_to_string(partition):
    """
    集合分割を見やすい文字列に変換
    """
    blocks = sorted([sorted(list(block)) for block in partition], key=lambda x: (len(x), x))
    return "{" + ", ".join(["{" + ",".join(map(str, block)) + "}" for block in blocks]) + "}"


def compute_stationary_state(n=3, c=2, m=0.3, alpha=0.1, N_i=1):
    """
    定常状態を計算するメイン関数

    Parameters:
    -----------
    n : int
        エージェント数（デフォルト: 3）
    c : int
        中心エージェント（デフォルト: 2）
    m : float
        Wのパラメータ（デフォルト: 0.3）
    alpha : float
        革新パラメータ（デフォルト: 0.1）
    N_i : int
        各エージェントのデータ数（デフォルト: 1）

    Returns:
    --------
    states : list
        状態のリスト
    pi : np.ndarray
        定常分布
    P : np.ndarray
        遷移確率行列
    """
    mu = alpha / (N_i + alpha)
    print(f"Parameters: N={n}, c={c}, m={m}, α={alpha}, N_i={N_i}, μ={mu:.6f}")
    print("="*60)

    # W行列を構築
    W = build_W_matrix(n, c, m)
    print("\nWeight matrix W:")
    print(W)
    print("\nRow sums of W (should be 1):")
    print(W.sum(axis=1))

    # 全ての状態（集合分割）を列挙
    states = get_all_partitions(n)
    print(f"\nNumber of states: {len(states)}")
    print("\nStates:")
    for i, state in enumerate(states):
        print(f"  {i}: {partition_to_string(state)}")

    # 遷移確率行列を構築
    print("\nBuilding transition matrix...")
    P = build_transition_matrix(states, W, alpha, n, N_i)

    print("\nTransition matrix P:")
    print(P)
    print("\nRow sums of P (should be 1):")
    print(P.sum(axis=1))

    # 定常分布を求める
    print("\nComputing stationary distribution...")
    pi = find_stationary_distribution(P)

    print("\nStationary distribution:")
    print("="*60)
    for i, (state, prob) in enumerate(zip(states, pi)):
        print(f"State {i}: {partition_to_string(state):30s} π = {prob:.6f}")
    print("="*60)
    print(f"Sum of π: {pi.sum():.6f}")

    return states, pi, P, W


def visualize_stationary_distribution(states, pi):
    """
    定常分布を可視化
    """
    labels = [partition_to_string(state) for state in states]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(states)), pi)
    plt.xlabel('State')
    plt.ylabel('Probability')
    plt.title('Stationary Distribution')
    plt.xticks(range(len(states)), labels, rotation=45, ha='right')
    plt.tight_layout()
    plt.grid(axis='y', alpha=0.3)

    return plt.gcf()


if __name__ == "__main__":
    # デフォルトパラメータで計算
    states, pi, P, W = compute_stationary_state(n=3, c=2, m=0.3, alpha=0.1)

    # 可視化
    fig = visualize_stationary_distribution(states, pi)
    plt.savefig('stationary_distribution_n3.png', dpi=150, bbox_inches='tight')
    print("\nFigure saved as 'stationary_distribution_n3.png'")
    plt.close()

    # 異なるパラメータでも試す
    print("\n\n" + "="*60)
    print("Testing with different parameters...")
    print("="*60)

    states, pi, P, W = compute_stationary_state(n=3, c=2, m=0.5, alpha=0.05)
