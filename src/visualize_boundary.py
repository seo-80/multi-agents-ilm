"""
E[d_12] > E[d_13]の境界条件を可視化
"""

import numpy as np
import matplotlib.pyplot as plt

# Parameter ranges
alpha_vals = np.linspace(0.1, 10, 200)
m_vals = np.linspace(0.01, 0.99, 200)

# Create meshgrid
Alpha, M = np.meshgrid(alpha_vals, m_vals)

# Calculate Factor 3
Factor3 = M * (Alpha - 1)**2 + Alpha * (2 - Alpha)

# Create figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Contour plot of Factor 3
levels = [-10, -5, -1, 0, 1, 5, 10]
contour = ax1.contourf(Alpha, M, Factor3, levels=50, cmap='RdBu_r', alpha=0.8)
contour_lines = ax1.contour(Alpha, M, Factor3, levels=[0], colors='black', linewidths=3)
ax1.clabel(contour_lines, inline=True, fontsize=12, fmt='Factor3=0')

# Add boundary curve for α > 2
alpha_boundary = np.linspace(2.01, 10, 100)
m_boundary = alpha_boundary * (alpha_boundary - 2) / (alpha_boundary - 1)**2
ax1.plot(alpha_boundary, m_boundary, 'k--', linewidth=2, label='Boundary: m = α(α-2)/(α-1)²')

# Annotations
ax1.axvline(x=2, color='red', linestyle=':', linewidth=2, label='α = 2 (critical)')
ax1.text(5, 0.2, 'E[d₁₂] > E[d₁₃]\n(Factor 3 < 0)', fontsize=14,
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
ax1.text(5, 0.8, 'E[d₁₂] < E[d₁₃]\n(Factor 3 > 0)', fontsize=14,
         bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))

ax1.set_xlabel('α (innovation parameter)', fontsize=12)
ax1.set_ylabel('m (flow rate)', fontsize=12)
ax1.set_title('Factor 3 = m(α-1)² + α(2-α)', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10, loc='upper left')
ax1.grid(True, alpha=0.3)
plt.colorbar(contour, ax=ax1, label='Factor 3 value')

# Plot 2: Regions
regions = np.zeros_like(Factor3)
regions[Factor3 < 0] = 1  # E[d_12] > E[d_13]
regions[Factor3 > 0] = -1  # E[d_12] < E[d_13]

im2 = ax2.contourf(Alpha, M, regions, levels=[-1.5, -0.5, 0.5, 1.5],
                   colors=['lightcoral', 'white', 'lightblue'], alpha=0.6)
ax2.plot(alpha_boundary, m_boundary, 'k-', linewidth=3, label='Boundary')
ax2.axvline(x=2, color='red', linestyle=':', linewidth=2, label='α = 2')

# Add sample points
sample_points = [
    (0.5, 0.5, 'd₁₂ < d₁₃'),
    (3.0, 0.3, 'd₁₂ > d₁₃'),
    (3.0, 0.9, 'd₁₂ < d₁₃'),
]
for alpha, m, label in sample_points:
    ax2.plot(alpha, m, 'ko', markersize=10)
    ax2.annotate(label, (alpha, m), xytext=(10, 10), textcoords='offset points',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

ax2.set_xlabel('α (innovation parameter)', fontsize=12)
ax2.set_ylabel('m (flow rate)', fontsize=12)
ax2.set_title('Regions: E[d₁₂] vs E[d₁₃]', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10, loc='upper left')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 1)

# Add text box with formula
textstr = ('E[d₁₂] > E[d₁₃] ⟺ Factor 3 < 0\n\n'
           'For α > 2:\n'
           '  m < α(α-2)/(α-1)²\n\n'
           'For α ≤ 2:\n'
           '  Never (always d₁₂ < d₁₃)')
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax2.text(0.98, 0.45, textstr, transform=ax2.transAxes, fontsize=11,
        verticalalignment='center', horizontalalignment='right', bbox=props)

plt.tight_layout()
plt.savefig('./data/three_agent_symbolic/distance_inequality_boundary.png',
           dpi=200, bbox_inches='tight')
print("Saved: ./data/three_agent_symbolic/distance_inequality_boundary.png")
plt.close()

# Additional plot: boundary curve detail
fig, ax = plt.subplots(figsize=(10, 6))

alpha_range = np.linspace(2, 10, 100)
m_boundary_curve = alpha_range * (alpha_range - 2) / (alpha_range - 1)**2

ax.plot(alpha_range, m_boundary_curve, 'b-', linewidth=3, label='m = α(α-2)/(α-1)²')
ax.axhline(y=1, color='gray', linestyle='--', label='m = 1 (asymptote)')
ax.axvline(x=2, color='red', linestyle=':', linewidth=2, label='α = 2')

# Mark specific points
special_alphas = [2.5, 3, 4, 5, 10]
for a in special_alphas:
    m_b = a * (a - 2) / (a - 1)**2
    ax.plot(a, m_b, 'ro', markersize=8)
    ax.text(a, m_b - 0.05, f'α={a}\nm={m_b:.3f}', ha='center', fontsize=9,
           bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

ax.fill_between(alpha_range, 0, m_boundary_curve, alpha=0.3, color='blue',
                label='E[d₁₂] > E[d₁₃]')
ax.fill_between(alpha_range, m_boundary_curve, 1, alpha=0.3, color='red',
                label='E[d₁₂] < E[d₁₃]')

ax.set_xlabel('α (innovation parameter)', fontsize=12)
ax.set_ylabel('m (flow rate)', fontsize=12)
ax.set_title('Boundary Curve: E[d₁₂] = E[d₁₃]', fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim(2, 10)
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig('./data/three_agent_symbolic/boundary_curve_detail.png',
           dpi=200, bbox_inches='tight')
print("Saved: ./data/three_agent_symbolic/boundary_curve_detail.png")
plt.close()

print("\n" + "="*70)
print("SUMMARY: E[d_12] > E[d_13] Condition")
print("="*70)
print()
print("Complete condition:")
print("  • For α ≤ 2: E[d₁₂] < E[d₁₃] ALWAYS")
print("  • For α > 2: E[d₁₂] > E[d₁₃] ⟺ m < α(α-2)/(α-1)²")
print()
print("Physical interpretation:")
print("  • α ≤ 2: Standard regime - end-to-end distance always larger")
print("  • α > 2: High innovation rate - small m can reverse the inequality")
print()
print("Boundary properties:")
print("  • At α = 2: m_boundary = 0 (boundary starts)")
print("  • As α → ∞: m_boundary → 1 (approaches full range)")
print()
print("="*70)
