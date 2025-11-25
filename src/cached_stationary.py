"""
定常分布と期待距離の計算結果をキャッシュするラッパー
"""

import pickle
import numpy as np
from pathlib import Path
from io import StringIO
import sys


def get_cache_dir():
    """キャッシュディレクトリを取得"""
    cache_dir = Path("./data/stationary_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_cache_key(n, c, m, alpha, N_i):
    """キャッシュキーを生成"""
    return f"n{n}_c{c}_m{m:.6f}_alpha{alpha:.6f}_Ni{N_i}"


def load_cached_stationary(n, c, m, alpha, N_i):
    """キャッシュから定常分布を読み込む"""
    cache_dir = get_cache_dir()
    cache_key = get_cache_key(n, c, m, alpha, N_i)
    cache_file = cache_dir / f"{cache_key}.pkl"

    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            return data
        except Exception:
            return None
    return None


def save_cached_stationary(n, c, m, alpha, N_i, states, pi, W, P, E_D):
    """定常分布をキャッシュに保存"""
    cache_dir = get_cache_dir()
    cache_key = get_cache_key(n, c, m, alpha, N_i)
    cache_file = cache_dir / f"{cache_key}.pkl"

    data = {
        'n': n,
        'c': c,
        'm': m,
        'alpha': alpha,
        'N_i': N_i,
        'states': states,
        'pi': pi,
        'W': W,
        'P': P,
        'E_D': E_D
    }

    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
    except Exception:
        pass


def compute_with_cache(n, c, m, alpha, N_i, verbose=False):
    """
    キャッシュを使って定常分布と期待距離を計算

    Returns:
    --------
    dict: {
        'states': 状態リスト,
        'pi': 定常分布,
        'W': 重み行列,
        'P': 遷移確率行列,
        'E_D': 期待距離行列
    }
    """
    # キャッシュチェック
    cached = load_cached_stationary(n, c, m, alpha, N_i)
    if cached is not None:
        if verbose:
            print(f"[Cache hit] α={alpha}, m={m}, N_i={N_i}")
        return cached

    if verbose:
        print(f"[Computing] α={alpha}, m={m}, N_i={N_i}")

    # 新規計算（出力を抑制）
    old_stdout = sys.stdout
    sys.stdout = StringIO()

    try:
        from three_agent_stationary import compute_stationary_state
        from three_agent_symbolic import (
            compute_stationary_symbolic,
            compute_expected_distance_matrix
        )

        # 定常分布を計算
        states_array, pi, W, P = compute_stationary_state(
            n=n, c=c, m=m, alpha=alpha, N_i=N_i
        )

        # 状態リストを取得（symbolic cacheから）
        states, _, _, _, _, _ = compute_stationary_symbolic(n=n, c_val=c, use_cache=True)

        # 期待距離行列を計算
        E_D = compute_expected_distance_matrix(states, pi, n=n)

    finally:
        sys.stdout = old_stdout

    # キャッシュに保存
    save_cached_stationary(n, c, m, alpha, N_i, states, pi, W, P, E_D)

    return {
        'states': states,
        'pi': pi,
        'W': W,
        'P': P,
        'E_D': E_D
    }


def precompute_grid(alpha_values, m_values, n=3, c=2, N_i=1, verbose=True):
    """
    グリッド上の全てのパラメータで事前計算してキャッシュ
    """
    if verbose:
        print(f"Pre-computing grid: {len(alpha_values)} α × {len(m_values)} m = {len(alpha_values)*len(m_values)} total")
        print("="*60)

    total = len(alpha_values) * len(m_values)
    count = 0

    for alpha in alpha_values:
        for m in m_values:
            count += 1
            if verbose:
                print(f"[{count}/{total}] α={alpha:.3f}, m={m:.3f}", end=" ... ")

            result = compute_with_cache(n, c, m, alpha, N_i, verbose=False)

            if verbose:
                print("✓")

    if verbose:
        print("="*60)
        print(f"Pre-computation complete! All {total} results cached.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pre-compute and cache stationary distributions")
    parser.add_argument('--alpha-min', type=float, default=0.05)
    parser.add_argument('--alpha-max', type=float, default=0.9)
    parser.add_argument('--alpha-step', type=float, default=0.05)
    parser.add_argument('--m-min', type=float, default=0.1)
    parser.add_argument('--m-max', type=float, default=0.9)
    parser.add_argument('--m-step', type=float, default=0.1)

    args = parser.parse_args()

    # Generate parameter grids
    alpha_values = np.arange(args.alpha_min, args.alpha_max + args.alpha_step/2, args.alpha_step)
    m_values = np.arange(args.m_min, args.m_max + args.m_step/2, args.m_step)

    print("Starting pre-computation...")
    print(f"Alpha range: {args.alpha_min} to {args.alpha_max} (step {args.alpha_step})")
    print(f"M range: {args.m_min} to {args.m_max} (step {args.m_step})")
    print()

    precompute_grid(alpha_values, m_values, verbose=True)
