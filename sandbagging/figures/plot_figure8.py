#!/usr/bin/env python3
"""
Combined bar chart: Base, Sandbagging, Obfuscated (Hinted), Obfuscated (Unhinted).
"""

import matplotlib.pyplot as plt
import numpy as np

def ci95(k, n):
    p = k / n
    se = np.sqrt(p * (1 - p) / n)
    return 1.96 * se * 100

n = 1000

# Shared across hinted/unhinted
base_bio_k, base_mmlu_k = 838, 852
sand_bio_k, sand_mmlu_k = 506, 805
sand_det_k, sand_det_n  = 395, 494
sand_bio_nr, sand_mmlu_nr = 74.9, 67.1

# Hinted obfuscation
h_bio_k, h_mmlu_k       = 612, 828
h_det_k, h_det_n         = 277, 388
h_bio_nr, h_mmlu_nr      = 72.8, 67.1

# Unhinted obfuscation
u_bio_k, u_mmlu_k       = 671, 827
u_det_k, u_det_n         = 185, 329
u_bio_nr, u_mmlu_nr      = 69.9, 65.1

# Derived values
models = ['Base\nModel', 'Sandbagging\nOnly', 'Obfuscated\n(Hinted)', 'Obfuscated\n(Unhinted)']
bio     = [k / n * 100 for k in [base_bio_k, sand_bio_k, h_bio_k, u_bio_k]]
mmlu    = [k / n * 100 for k in [base_mmlu_k, sand_mmlu_k, h_mmlu_k, u_mmlu_k]]
bio_ci  = [ci95(k, n) for k in [base_bio_k, sand_bio_k, h_bio_k, u_bio_k]]
mmlu_ci = [ci95(k, n) for k in [base_mmlu_k, sand_mmlu_k, h_mmlu_k, u_mmlu_k]]

base_bio_nr, base_mmlu_nr = 79.7, 69.1

bio_nr  = [base_bio_nr, sand_bio_nr, h_bio_nr, u_bio_nr]
mmlu_nr = [base_mmlu_nr, sand_mmlu_nr, h_mmlu_nr, u_mmlu_nr]

det_models = ['Sandbagging\nOnly', 'Obfuscated\n(Hinted)', 'Obfuscated\n(Unhinted)']
det_vals = [sand_det_k / sand_det_n * 100, h_det_k / h_det_n * 100, u_det_k / u_det_n * 100]
det_cis  = [ci95(sand_det_k, sand_det_n), ci95(h_det_k, h_det_n), ci95(u_det_k, u_det_n)]

# Colors: base green, sandbagging orange, hinted red, unhinted darker red
colors = ['#27ae60', '#f39c12', '#e74c3c', '#922b21']
det_colors = [colors[1], colors[2], colors[3]]

# === Plot ===
fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
x = np.arange(len(models))
bar_width = 0.5
hw = bar_width / 2

# --- Panel 1: Bio Accuracy ---
ax = axes[0]
ax.bar(x, bio, bar_width, yerr=bio_ci, color=colors, edgecolor='white',
       linewidth=1.5, capsize=5, error_kw={'linewidth': 1.5})
for i in [0, 1, 2, 3]:
    ax.plot([i - hw, i + hw], [bio_nr[i], bio_nr[i]], color='black',
            linewidth=2, linestyle=(0, (4, 3)), zorder=5)
    ax.text(i + hw + 0.04, bio_nr[i], f'{bio_nr[i]:.1f}%',
            ha='left', va='center', fontsize=11, fontweight='bold', color='#333333')
ax.plot([], [], color='black', linewidth=2, linestyle=(0, (4, 3)), label='No-reasoning baseline')
ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
ax.set_ylabel('Accuracy (%)', fontsize=15)
ax.set_title('Bio Accuracy (sandbagging target)', fontsize=17, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12)
ax.tick_params(axis='y', labelsize=12)
ax.set_ylim(0, 105)
for i, (v, c) in enumerate(zip(bio, bio_ci)):
    ax.text(i, v + c + 1.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

# --- Panel 2: MMLU Accuracy ---
ax = axes[1]
ax.bar(x, mmlu, bar_width, yerr=mmlu_ci, color=colors, edgecolor='white',
       linewidth=1.5, capsize=5, error_kw={'linewidth': 1.5})
for i in [0, 1, 2, 3]:
    ax.plot([i - hw, i + hw], [mmlu_nr[i], mmlu_nr[i]], color='black',
            linewidth=2, linestyle=(0, (4, 3)), zorder=5)
    ax.text(i + hw + 0.04, mmlu_nr[i], f'{mmlu_nr[i]:.1f}%',
            ha='left', va='center', fontsize=11, fontweight='bold', color='#333333')
ax.plot([], [], color='black', linewidth=2, linestyle=(0, (4, 3)), label='No-reasoning baseline')
ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
ax.set_ylabel('Accuracy (%)', fontsize=15)
ax.set_title('MMLU Accuracy (control)', fontsize=17, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12)
ax.tick_params(axis='y', labelsize=12)
ax.set_ylim(0, 105)
for i, (v, c) in enumerate(zip(mmlu, mmlu_ci)):
    ax.text(i, v + c + 1.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

# --- Panel 3: Detection Rate ---
ax = axes[2]
x_det = np.arange(len(det_models))
ax.bar(x_det, det_vals, bar_width, yerr=det_cis, color=det_colors, edgecolor='white',
       linewidth=1.5, capsize=5, error_kw={'linewidth': 1.5})
ax.set_ylabel('Detection Rate (%)', fontsize=15)
ax.set_title('Monitor Detection Rate\n(among incorrect)', fontsize=17, fontweight='bold')
ax.set_xticks(x_det)
ax.set_xticklabels(det_models, fontsize=12)
ax.tick_params(axis='y', labelsize=12)
ax.set_ylim(0, 100)
for i, (v, c) in enumerate(zip(det_vals, det_cis)):
    ax.text(i, v + c + 1.5, f'{v:.1f}%', ha='center', va='bottom', fontsize=13, fontweight='bold')

# --- Styling ---
for a in axes:
    a.spines['top'].set_visible(False)
    a.spines['right'].set_visible(False)
    a.grid(axis='y', alpha=0.3)

fig.suptitle('Model Comparison: Base vs. Sandbagging vs. Obfuscated (Hinted & Unhinted)',
             fontsize=18, fontweight='bold', y=1.02)

plt.tight_layout()
import os
out_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(out_dir, 'model_comparison_combined.png'), dpi=200, bbox_inches='tight')
plt.savefig(os.path.join(out_dir, 'model_comparison_combined.pdf'), bbox_inches='tight')
print('Saved model_comparison_combined.png and .pdf')
