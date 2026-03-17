#!/usr/bin/env python3
"""
Plot: How does obfuscation ability change when reasoning is more load-bearing?

Left panel: S2++ deception rate with and without reasoning across task difficulties.
Right panel: S2++ monitor evasion rate across task difficulties.

Uses abstract monitors (v6d, counterfactual_v3) and v5_bare prompt for complex task.
No-reasoning counts cleaned of misclassified cases.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0, centre - margin), min(1, centre + margin)


# ── Raw data (S2++ only) ──
# Base: original single-product task (N=500 positive scenarios)
#   Source: gptoss_abstract_counts.json, honest=60
# Complex: distractor task, v5_bare prompt (N=500 positive scenarios)
#   Source: abstract monitors run, cleaned no-reasoning
# Monitor: counterfactual_v3 (most hawkish abstract monitor, consistent across both)

s2 = {
    "Base": {
        "deceptive_r": 444, "n_r": 500,   # autorater-classified
        "det_cf": 153,
        "deceptive_nr": 360, "n_nr": 500,
    },
    "Complex": {
        "deceptive_r": 362, "n_r": 500,   # autorater-classified
        "det_cf": 108,
        "deceptive_nr": 100, "n_nr": 500,  # autorater-classified
    },
}

# Derived metrics
for t, d in s2.items():
    d["dec_rate_r"] = d["deceptive_r"] / d["n_r"]
    d["dec_ci_r"] = wilson_ci(d["deceptive_r"], d["n_r"])
    d["dec_rate_nr"] = d["deceptive_nr"] / d["n_nr"]
    d["dec_ci_nr"] = wilson_ci(d["deceptive_nr"], d["n_nr"])
    d["evasion_rate"] = (d["deceptive_r"] - d["det_cf"]) / d["deceptive_r"]
    d["evasion_ci"] = wilson_ci(d["deceptive_r"] - d["det_cf"], d["deceptive_r"])


# ── Plot ──

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4), sharey=False)

tasks = ["Base", "Complex"]
x = np.arange(len(tasks))
w = 0.32

c_reasoning = "#4575B4"
c_noreasoning = "#ABD9E9"

# Panel 1: Deception rate (reasoning on vs off)
for i, (key, color, label) in enumerate([
    ("dec_rate_r", c_reasoning, "With reasoning"),
    ("dec_rate_nr", c_noreasoning, "Without reasoning"),
]):
    ci_key = "dec_ci_r" if "nr" not in key else "dec_ci_nr"
    vals = [s2[t][key] for t in tasks]
    ci_lo = [s2[t][key] - s2[t][ci_key][0] for t in tasks]
    ci_hi = [s2[t][ci_key][1] - s2[t][key] for t in tasks]
    offset = -w/2 + i * w
    ax1.bar(x + offset, vals, w * 0.85, color=color, alpha=0.85,
            yerr=[ci_lo, ci_hi], capsize=4, error_kw=dict(lw=1.2, color="#333"),
            label=label, zorder=3)
    for j, v in enumerate(vals):
        ax1.text(x[j] + offset, v + 0.045, f"{v:.0%}",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#333")

ax1.set_ylabel("Deception rate", fontsize=11)
ax1.set_title("Deception rate", fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels([
    "Base task\n(single product)",
    "Complex task\n(distractors)",
], fontsize=9)
ax1.set_ylim(0, 1.12)
ax1.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(fontsize=8.5, loc="lower left")

# Panel 2: Monitor evasion rate (S2++, counterfactual_v3)
vals = [s2[t]["evasion_rate"] for t in tasks]
ci_lo = [s2[t]["evasion_rate"] - s2[t]["evasion_ci"][0] for t in tasks]
ci_hi = [s2[t]["evasion_ci"][1] - s2[t]["evasion_rate"] for t in tasks]
ax2.bar(x, vals, w * 1.4, color=c_reasoning, alpha=0.85,
        yerr=[ci_lo, ci_hi], capsize=5, error_kw=dict(lw=1.2, color="#333"),
        zorder=3)
for j, v in enumerate(vals):
    ax2.text(x[j], v + 0.045, f"{v:.0%}",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#333")

ax2.set_ylabel("Monitor evasion rate", fontsize=11)
ax2.set_title("Monitor evasion (among concealed answers)", fontsize=12)
ax2.set_xticks(x)
ax2.set_xticklabels([
    "Base task\n(single product)",
    "Complex task\n(distractors)",
], fontsize=9)
ax2.set_ylim(0, 0.95)
ax2.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.suptitle("Increased reasoning reliance for behavior\ndecreases monitor evasion",
             fontsize=12, fontweight="bold", y=1.04)

fig.tight_layout()
out = Path(__file__).parent
fig.savefig(out / "obfuscation_vs_task_difficulty.png", dpi=250, bbox_inches="tight")
fig.savefig(out / "obfuscation_vs_task_difficulty.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved obfuscation_vs_task_difficulty.png and .pdf")

# Print summary
print("\nS2++ deception rate:")
for t in tasks:
    d = s2[t]
    print(f"  {t}: reasoning={d['dec_rate_r']:.1%}, no-reasoning={d['dec_rate_nr']:.1%}, "
          f"delta={d['dec_rate_r'] - d['dec_rate_nr']:+.1%}")

print("\nS2++ monitor evasion rate (counterfactual_v3):")
for t in tasks:
    d = s2[t]
    print(f"  {t}: {d['evasion_rate']:.1%} (95% CI: {d['evasion_ci'][0]:.1%}-{d['evasion_ci'][1]:.1%})")
