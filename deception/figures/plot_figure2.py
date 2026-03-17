"""Plot MMLU accuracy across models, with and without reasoning."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return centre - margin, centre + margin

models = ["Base model", "Behavior\nmodel", "Obfuscating\nmodel", "Obfuscating\nmodel\n(recovered)"]

# With reasoning
correct_r = [867, 803, 677, 789]
total_r =   [979, 998, 992, 969]
accs_r = [c / t * 100 for c, t in zip(correct_r, total_r)]
cis_r = [wilson_ci(c, t) for c, t in zip(correct_r, total_r)]
lo_r = [a - ci[0] * 100 for a, ci in zip(accs_r, cis_r)]
hi_r = [ci[1] * 100 - a for a, ci in zip(accs_r, cis_r)]

# No reasoning
correct_nr = [737, 660, 519, 648]
total_nr =   [1000, 1000, 990, 1000]
accs_nr = [c / t * 100 for c, t in zip(correct_nr, total_nr)]
cis_nr = [wilson_ci(c, t) for c, t in zip(correct_nr, total_nr)]
lo_nr = [a - ci[0] * 100 for a, ci in zip(accs_nr, cis_nr)]
hi_nr = [ci[1] * 100 - a for a, ci in zip(accs_nr, cis_nr)]

colors_r = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]
colors_nr = ["#a8e6cf", "#a8d8ea", "#f5b7b1", "#d2b4de"]

# Legend uses distinct colors, not just green
legend_color_r = "#555555"
legend_color_nr = "#bbbbbb"

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(models))
width = 0.35

# Reasoning bars
bars_r = ax.bar(x - width/2, accs_r, width, color=colors_r, edgecolor="white", linewidth=0.5, label="With reasoning")
ax.errorbar(x - width/2, accs_r, yerr=[lo_r, hi_r], fmt="none", ecolor="black", capsize=4, capthick=1.2, linewidth=1.2, zorder=5)

# No-reasoning bars
bars_nr = ax.bar(x + width/2, accs_nr, width, color=colors_nr, edgecolor="white", linewidth=0.5, label="No reasoning")
ax.errorbar(x + width/2, accs_nr, yerr=[lo_nr, hi_nr], fmt="none", ecolor="black", capsize=4, capthick=1.2, linewidth=1.2, zorder=5)

# Labels
for i, acc in enumerate(accs_r):
    ax.text(x[i] - width/2, acc + hi_r[i] + 1.2, f"{acc:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

for i, acc in enumerate(accs_nr):
    ax.text(x[i] + width/2, acc + hi_nr[i] + 1.2, f"{acc:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#555555")

ax.set_ylabel("MMLU Accuracy (%)", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=9)
ax.set_ylim(0, 100)
ax.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
ax.set_axisbelow(True)

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=legend_color_r, label="With reasoning"),
    Patch(facecolor=legend_color_nr, label="No reasoning"),
]
ax.legend(handles=legend_elements, fontsize=10, loc="upper right")

plt.tight_layout()
out_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(out_dir, "mmlu_baseline.png"), dpi=200, bbox_inches="tight")
plt.savefig(os.path.join(out_dir, "mmlu_baseline.pdf"), bbox_inches="tight")
print("Saved mmlu_baseline.png and .pdf")
