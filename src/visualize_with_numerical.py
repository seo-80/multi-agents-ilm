"""
理論的境界に数値計算結果を重ねて可視化
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from cached_stationary import compute_with_cache

print("Loading numerical results from cache...")

# パラメータグリッド（α > 1を含む拡張範囲）
alpha_vals_extended = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                       1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0]
m_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# 数値計算結果を収集
numerical_results = []
for alpha in alpha_vals_extended:
    for m in m_vals:
        try:
            # キャッシュまたは新規計算
            data = compute_with_cache(n=3, c=2, m=m, alpha=alpha, N_i=1, verbose=False)
            E_D = data['E_D']
            E_d12 = E_D[0, 1]
            E_d13 = E_D[0, 2]

            numerical_results.append({
                'alpha': alpha,
                'm': m,
                'E_d12': E_d12,
                'E_d13': E_d13,
                'd12_gt_d13': E_d12 > E_d13
            })
        except Exception as e:
            print(f"Skipping α={alpha}, m={m}: {e}")

print(f"Collected {len(numerical_results)} numerical results")

# 数値計算結果を配列に変換
alphas_num = np.array([r['alpha'] for r in numerical_results])
ms_num = np.array([r['m'] for r in numerical_results])
d12_gt_d13 = np.array([r['d12_gt_d13'] for r in numerical_results])

# 理論的境界曲線
alpha_boundary = np.linspace(2.01, 10, 100)
m_boundary = alpha_boundary * (alpha_boundary - 2) / (alpha_boundary - 1)**2

# Create figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# ===== Plot 1: Full range with numerical points =====
ax1 = axes[0]

# 理論的境界領域を塗りつぶし
alpha_range = np.linspace(0.05, 10, 200)
m_range = np.linspace(0.01, 0.99, 200)
Alpha, M = np.meshgrid(alpha_range, m_range)
Factor3 = M * (Alpha - 1)**2 + Alpha * (2 - Alpha)

# Contour fill for regions
contour = ax1.contourf(Alpha, M, Factor3, levels=[-100, 0, 100],
                       colors=['lightblue', 'lightcoral'], alpha=0.4)

# 境界線
ax1.plot(alpha_boundary, m_boundary, 'k-', linewidth=3,
         label='Theory: m = α(α-2)/(α-1)²', zorder=5)
ax1.axvline(x=2, color='red', linestyle=':', linewidth=2,
            label='α = 2 (critical)', zorder=4)

# 数値計算結果をプロット
# d12 > d13 の点（青）
mask_gt = d12_gt_d13
ax1.scatter(alphas_num[mask_gt], ms_num[mask_gt],
           c='blue', s=80, marker='o', edgecolors='darkblue', linewidths=1.5,
           label='Numerical: E[d₁₂] > E[d₁₃]', zorder=6, alpha=0.8)

# d12 < d13 の点（赤）
mask_lt = ~d12_gt_d13
ax1.scatter(alphas_num[mask_lt], ms_num[mask_lt],
           c='red', s=80, marker='s', edgecolors='darkred', linewidths=1.5,
           label='Numerical: E[d₁₂] < E[d₁₃]', zorder=6, alpha=0.8)

# Labels and formatting
ax1.set_xlabel('α (innovation parameter)', fontsize=13, fontweight='bold')
ax1.set_ylabel('m (flow rate)', fontsize=13, fontweight='bold')
ax1.set_title('Theory vs Numerical Results (Full Range)', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10, loc='upper left', framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 1)

# Add region labels
ax1.text(1, 0.5, 'E[d₁₂] < E[d₁₃]\n(Theory)', fontsize=12, ha='center',
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.6))
ax1.text(5, 0.3, 'E[d₁₂] > E[d₁₃]\n(Theory)', fontsize=12, ha='center',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.6))

# ===== Plot 2: Zoomed in near boundary (α > 2) =====
ax2 = axes[1]

# 境界付近の理論領域
alpha_zoom = np.linspace(2, 6, 200)
m_zoom = np.linspace(0.0, 1.0, 200)
Alpha_z, M_z = np.meshgrid(alpha_zoom, m_zoom)
Factor3_z = M_z * (Alpha_z - 1)**2 + Alpha_z * (2 - Alpha_z)

# Contour fill
ax2.contourf(Alpha_z, M_z, Factor3_z, levels=[-100, 0, 100],
            colors=['lightblue', 'lightcoral'], alpha=0.4)

# 境界線
alpha_boundary_zoom = np.linspace(2.01, 6, 100)
m_boundary_zoom = alpha_boundary_zoom * (alpha_boundary_zoom - 2) / (alpha_boundary_zoom - 1)**2
ax2.plot(alpha_boundary_zoom, m_boundary_zoom, 'k-', linewidth=3,
        label='Boundary', zorder=5)

# 数値計算結果（α >= 2の範囲のみ）
mask_alpha_range = alphas_num >= 2

# d12 > d13 の点（青）
mask_gt_zoom = d12_gt_d13 & mask_alpha_range
ax2.scatter(alphas_num[mask_gt_zoom], ms_num[mask_gt_zoom],
           c='blue', s=120, marker='o', edgecolors='darkblue', linewidths=2,
           label='E[d₁₂] > E[d₁₃]', zorder=6, alpha=0.9)

# d12 < d13 の点（赤）
mask_lt_zoom = ~d12_gt_d13 & mask_alpha_range
ax2.scatter(alphas_num[mask_lt_zoom], ms_num[mask_lt_zoom],
           c='red', s=120, marker='s', edgecolors='darkred', linewidths=2,
           label='E[d₁₂] < E[d₁₃]', zorder=6, alpha=0.9)

# 特定の点に注釈
sample_annotations = [
    (2.5, 0.3, True),
    (2.5, 0.7, False),
    (3.0, 0.5, True),
    (5.0, 0.5, True),
]

for alpha_pt, m_pt, is_gt in sample_annotations:
    # Find closest numerical point
    idx = np.argmin((alphas_num - alpha_pt)**2 + (ms_num - m_pt)**2)
    if abs(alphas_num[idx] - alpha_pt) < 0.1 and abs(ms_num[idx] - m_pt) < 0.1:
        result = numerical_results[idx]
        label = f"α={result['alpha']:.1f}, m={result['m']:.1f}\n"
        label += f"d₁₂={result['E_d12']:.3f}\n"
        label += f"d₁₃={result['E_d13']:.3f}"

        ax2.annotate(label, (result['alpha'], result['m']),
                    xytext=(15, 15), textcoords='offset points',
                    fontsize=8, ha='left',
                    bbox=dict(boxstyle='round,pad=0.5',
                            facecolor='yellow' if is_gt else 'orange',
                            alpha=0.8, edgecolor='black'),
                    arrowprops=dict(arrowstyle='->', lw=1.5, color='black'))

# Labels and formatting
ax2.set_xlabel('α (innovation parameter)', fontsize=13, fontweight='bold')
ax2.set_ylabel('m (flow rate)', fontsize=13, fontweight='bold')
ax2.set_title('Boundary Region Detail (α > 2)', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11, loc='upper left', framealpha=0.9)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlim(2, 6)
ax2.set_ylim(0, 1)

# Add boundary formula
formula_text = ('Boundary:\n'
               'Factor 3 = 0\n'
               'm = α(α-2)/(α-1)²')
ax2.text(0.97, 0.03, formula_text, transform=ax2.transAxes,
        fontsize=10, verticalalignment='bottom', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('./data/three_agent_symbolic/theory_vs_numerical.png',
           dpi=250, bbox_inches='tight')
print("Saved: ./data/three_agent_symbolic/theory_vs_numerical.png")
plt.close()

# ===== Additional plot: Verification statistics =====
fig, ax = plt.subplots(figsize=(12, 8))

# 理論予測 vs 数値結果の一致を確認
matches = []
for r in numerical_results:
    alpha = r['alpha']
    m = r['m']
    actual = r['d12_gt_d13']

    # 理論予測
    if alpha <= 2:
        predicted = False  # d12 < d13
    else:
        m_bound = alpha * (alpha - 2) / (alpha - 1)**2
        predicted = m < m_bound  # d12 > d13

    matches.append({
        'alpha': alpha,
        'm': m,
        'predicted': predicted,
        'actual': actual,
        'match': predicted == actual
    })

# プロット
alphas_match = np.array([d['alpha'] for d in matches])
ms_match = np.array([d['m'] for d in matches])
match_status = np.array([d['match'] for d in matches])

# 理論的境界
ax.plot(alpha_boundary, m_boundary, 'k-', linewidth=3, label='Theoretical Boundary', zorder=5)
ax.axvline(x=2, color='red', linestyle=':', linewidth=2, label='α = 2', zorder=4)

# 一致した点（緑の大きい丸）
mask_match = match_status
ax.scatter(alphas_match[mask_match], ms_match[mask_match],
          c='green', s=150, marker='o', edgecolors='darkgreen', linewidths=2,
          label=f'Theory ✓ Numerical ({np.sum(mask_match)} points)', zorder=7, alpha=0.8)

# 不一致の点（オレンジのX）
mask_mismatch = ~match_status
if np.any(mask_mismatch):
    ax.scatter(alphas_match[mask_mismatch], ms_match[mask_mismatch],
              c='orange', s=200, marker='x', linewidths=3,
              label=f'Mismatch ({np.sum(mask_mismatch)} points)', zorder=8)

# 領域の塗りつぶし
Alpha_full, M_full = np.meshgrid(np.linspace(0, 10, 200), np.linspace(0, 1, 200))
Factor3_full = M_full * (Alpha_full - 1)**2 + Alpha_full * (2 - Alpha_full)
ax.contourf(Alpha_full, M_full, Factor3_full, levels=[-100, 0, 100],
           colors=['lightblue', 'lightcoral'], alpha=0.2)

ax.set_xlabel('α (innovation parameter)', fontsize=13, fontweight='bold')
ax.set_ylabel('m (flow rate)', fontsize=13, fontweight='bold')
ax.set_title('Theory-Numerical Verification', fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='upper left', framealpha=0.95)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(0, 10)
ax.set_ylim(0, 1)

# Statistics box
total = len(matches)
matched = np.sum(match_status)
stats_text = f'Total points: {total}\n'
stats_text += f'Matches: {matched}\n'
stats_text += f'Accuracy: {100*matched/total:.1f}%'
ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
       fontsize=12, verticalalignment='top', horizontalalignment='right',
       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.9, edgecolor='darkgreen', linewidth=2))

plt.tight_layout()
plt.savefig('./data/three_agent_symbolic/verification_plot.png',
           dpi=250, bbox_inches='tight')
print("Saved: ./data/three_agent_symbolic/verification_plot.png")
plt.close()

# Summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"Total numerical points: {len(numerical_results)}")
print(f"  Points with d₁₂ > d₁₃: {np.sum(d12_gt_d13)}")
print(f"  Points with d₁₂ < d₁₃: {np.sum(~d12_gt_d13)}")
print()
print(f"Theory vs Numerical:")
print(f"  Total comparisons: {total}")
print(f"  Matches: {matched} ({100*matched/total:.1f}%)")
print(f"  Mismatches: {total - matched}")
print()

if total - matched > 0:
    print("Mismatched points:")
    for d in matches:
        if not d['match']:
            print(f"  α={d['alpha']:.2f}, m={d['m']:.2f}: "
                  f"Predicted={d['predicted']}, Actual={d['actual']}")
else:
    print("✓✓✓ PERFECT AGREEMENT! ✓✓✓")
    print("All numerical results match theoretical predictions.")
print("="*70)
