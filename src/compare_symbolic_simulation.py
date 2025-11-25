"""
記号解とシミュレーション結果の比較

3エージェントのシミュレーション結果を読み込み、
各時刻での状態（集合分割）を判定し、記号解の定常分布と比較する。
"""

import numpy as np
import collections
from pathlib import Path
import pickle
from three_agent_symbolic import (
    compute_stationary_symbolic,
    get_all_partitions,
    partition_to_string
)
# Import numeric calculation as backup
import sys
sys.path.insert(0, './src')
from three_agent_stationary import compute_stationary_state as compute_numeric
from sympy import symbols
import matplotlib.pyplot as plt


def detect_partition_from_state(state):
    """
    シミュレーション状態から集合分割を判定

    Parameters:
    -----------
    state : np.ndarray
        shape (agents_count, N_i, 3) のシミュレーション状態
        state[i, j] = [timestamp, origin_agent, index]

    Returns:
    --------
    partition : frozenset of frozensets
        検出された集合分割
    """
    agents_count = state.shape[0]

    # 各エージェントのアレル（ミーム）の多重集合を作成
    agent_memes = []
    for i in range(agents_count):
        # エージェントiが持つすべてのミームを多重集合化
        memes = collections.Counter([tuple(row) for row in state[i]])
        agent_memes.append(memes)

    # エージェント間で同じミーム集合を持つかチェック
    # 同じミーム集合 = 同じブロックに属する
    partition_dict = {}  # {agent_id: block_id}
    block_id = 0

    for i in range(agents_count):
        if i in partition_dict:
            continue

        # エージェントiと同じミーム集合を持つエージェントを探す
        same_block = [i]
        for j in range(i + 1, agents_count):
            if agent_memes[i] == agent_memes[j]:
                same_block.append(j)

        # ブロックIDを割り当て
        for agent_id in same_block:
            partition_dict[agent_id] = block_id
        block_id += 1

    # 集合分割を構築（0-indexedから1-indexedに変換）
    blocks = collections.defaultdict(set)
    for agent_id, blk_id in partition_dict.items():
        blocks[blk_id].add(agent_id + 1)  # 1-indexed

    partition = frozenset(frozenset(block) for block in blocks.values())
    return partition


def analyze_simulation_states(state_files, max_states=None):
    """
    複数のシミュレーション状態ファイルを解析し、状態分布を計算

    Parameters:
    -----------
    state_files : list of Path
        状態ファイルのリスト
    max_states : int or None
        解析する最大状態数

    Returns:
    --------
    state_counts : dict
        {partition: count} の辞書
    total_count : int
        総観測数
    """
    state_counts = collections.Counter()

    files_to_process = state_files[:max_states] if max_states else state_files

    print(f"Analyzing {len(files_to_process)} state files...")

    for i, state_file in enumerate(files_to_process):
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(files_to_process)} files")

        state = np.load(state_file)
        partition = detect_partition_from_state(state)
        state_counts[partition] += 1

    total_count = sum(state_counts.values())
    return state_counts, total_count


def compare_with_symbolic(state_counts, total_count, alpha_val, m_val, states_list, solution=None):
    """
    シミュレーション結果と理論解を比較

    Parameters:
    -----------
    state_counts : dict
        シミュレーションで観測された状態のカウント
    total_count : int
        総観測数
    alpha_val : float
        革新確率の値
    m_val : float
        フロー率の値
    states_list : list
        全ての可能な状態のリスト
    solution : dict or None
        記号解の定常分布（未使用、数値計算を直接使う）

    Returns:
    --------
    comparison : dict
        比較結果
    """
    # 数値計算で定常分布を直接求める（N_i=1でシミュレーションと揃える）
    print(f"  Computing theoretical distribution numerically (N_i=1)...")
    _, pi_numeric, _, _ = compute_numeric(n=3, c=2, m=m_val, alpha=alpha_val, N_i=1)

    # 理論解を辞書形式に変換
    symbolic_probs = {}
    for i, state in enumerate(states_list):
        symbolic_probs[state] = pi_numeric[i]

    # シミュレーション結果を正規化
    simulation_probs = {
        state: count / total_count
        for state, count in state_counts.items()
    }

    # 比較結果を作成
    comparison = {}
    for state in states_list:
        symbolic_prob = symbolic_probs.get(state, 0.0)
        simulation_prob = simulation_probs.get(state, 0.0)

        comparison[state] = {
            'symbolic': symbolic_prob,
            'simulation': simulation_prob,
            'difference': abs(symbolic_prob - simulation_prob),
            'relative_error': abs(symbolic_prob - simulation_prob) / symbolic_prob if symbolic_prob > 0 else 0.0
        }

    return comparison


def print_comparison(comparison):
    """比較結果を表示"""
    print("\n" + "="*80)
    print("Comparison: Symbolic vs Simulation")
    print("="*80)
    print(f"{'State':30s} {'Symbolic':>12s} {'Simulation':>12s} {'Diff':>12s} {'Rel.Err':>12s}")
    print("-"*80)

    for state, results in comparison.items():
        state_str = partition_to_string(state)
        print(f"{state_str:30s} "
              f"{results['symbolic']:12.6f} "
              f"{results['simulation']:12.6f} "
              f"{results['difference']:12.6f} "
              f"{results['relative_error']:12.2%}")

    print("="*80)

    # 総誤差
    total_diff = sum(r['difference'] for r in comparison.values())
    avg_rel_error = np.mean([r['relative_error'] for r in comparison.values()])

    print(f"\nTotal absolute difference: {total_diff:.6f}")
    print(f"Average relative error: {avg_rel_error:.2%}")


def plot_comparison(comparison, output_file=None):
    """比較結果をプロット"""
    states = list(comparison.keys())
    state_labels = [partition_to_string(s) for s in states]
    symbolic_probs = [comparison[s]['symbolic'] for s in states]
    simulation_probs = [comparison[s]['simulation'] for s in states]

    x = np.arange(len(states))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, symbolic_probs, width, label='Symbolic (Theory)', alpha=0.8)
    rects2 = ax.bar(x + width/2, simulation_probs, width, label='Simulation', alpha=0.8)

    ax.set_xlabel('State')
    ax.set_ylabel('Probability')
    ax.set_title('Comparison: Symbolic Solution vs Simulation')
    ax.set_xticks(x)
    ax.set_xticklabels(state_labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to {output_file}")

    return fig


def main(simulation_dir, alpha_val, m_val, max_states=None):
    """
    メイン処理

    Parameters:
    -----------
    simulation_dir : str or Path
        シミュレーション結果が保存されているディレクトリ
    alpha_val : float
        革新確率
    m_val : float
        フロー率
    max_states : int or None
        解析する最大状態数
    """
    simulation_dir = Path(simulation_dir)

    # 1. 記号解を読み込み
    print("Loading symbolic solution...")
    states_list, solution, P, W, alpha, m = compute_stationary_symbolic(n=3, c_val=2, use_cache=True)

    # 2. シミュレーション結果を読み込み
    print(f"\nLoading simulation results from {simulation_dir}")
    state_files = sorted(simulation_dir.glob("state_*.npy"),
                        key=lambda x: int(x.stem.split('_')[1]))

    if not state_files:
        raise FileNotFoundError(f"No state files found in {simulation_dir}")

    print(f"Found {len(state_files)} state files")

    # 3. 状態分布を解析
    state_counts, total_count = analyze_simulation_states(state_files, max_states)

    print(f"\nTotal observations: {total_count}")
    print(f"Unique states observed: {len(state_counts)}")

    # 4. 比較
    print(f"\nComparing with symbolic solution (α={alpha_val}, m={m_val})...")
    comparison = compare_with_symbolic(state_counts, total_count, alpha_val, m_val,
                                      states_list, solution)

    # 5. 結果表示
    print_comparison(comparison)

    # 6. プロット
    output_dir = Path("./data/three_agent_symbolic")
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_file = output_dir / f"comparison_alpha{alpha_val}_m{m_val}.png"
    plot_comparison(comparison, output_file=plot_file)

    # 7. 結果をpickleで保存
    result_file = output_dir / f"comparison_result_alpha{alpha_val}_m{m_val}.pkl"
    with open(result_file, 'wb') as f:
        pickle.dump({
            'comparison': comparison,
            'state_counts': state_counts,
            'total_count': total_count,
            'alpha': alpha_val,
            'm': m_val,
            'simulation_dir': str(simulation_dir)
        }, f)
    print(f"\nResults saved to {result_file}")

    return comparison


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Compare symbolic solution with simulation')
    parser.add_argument('simulation_dir', type=str, help='Directory containing simulation results')
    parser.add_argument('--alpha', type=float, required=True, help='Innovation probability')
    parser.add_argument('--m', type=float, required=True, help='Flow rate')
    parser.add_argument('--max_states', type=int, default=None,
                       help='Maximum number of states to analyze')

    args = parser.parse_args()

    main(args.simulation_dir, args.alpha, args.m, args.max_states)
