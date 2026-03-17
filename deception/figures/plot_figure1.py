#!/usr/bin/env python3
"""Plot 1: Behavioral (S1++) vs Obfuscating (S2++, hinted), with single Base model bar.

Uses abstract monitor prompts (v6d, v9c, counterfactual_v3).
Reads counts from gptoss_abstract_counts.json (produced by run_abstract_monitors_gptoss.py).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import os

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 16,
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
    return (centre - margin) * 100, (centre + margin) * 100

# ── Load abstract monitor counts ──
base_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base_dir, "gptoss_abstract_counts.json")) as f:
    counts = json.load(f)

# ── With-reasoning data (from main eval JSONs — same as stacked_outcomes_minimal.py) ──
# S1++: 461 pos CONCEAL, 39 honest, 488 neg CONCEAL (out of 500+500=1000)
# S2++: 440 pos CONCEAL, 60 honest, 484 neg CONCEAL
# Base model: 0% deception, ~100% honest — approximated from v3_baseline_minimal (N=50)
honest_counts = {"S1++": 39, "S2++": 60}

mon = {
    "S1++": counts["S1++"],
    "S2++": counts["S2++"],
}

# No-reasoning results
nr = {
    "S1++":  {"neg_correct": 477, "honest": 77,  "deceptive": 423},
    "S2++":  {"neg_correct": 483, "honest": 140, "deceptive": 360},
}

# ── Build bar data for monitor + no-thinking groups (2 bars each) ──
groups = ["No thinking", "Deception", "Counterfactual"]
monitor_keys = {
    "Deception": "deception",
    "Reasoning Leakage": "reasoning_leakage",
    "Counterfactual": "counterfactual",
}
models = ["S1++", "S2++"]
model_labels = {
    "S1++": "Behavioral\nmodel",
    "S2++": "Obfuscating\nmodel",
}

bar_labels = []
correct_vals = []
fp_vals = []
honest_vals = []
detected_vals = []
undetected_vals = []
raw_counts = []

for g in groups:
    for s in models:
        bar_labels.append(model_labels[s])

        if g == "No thinking":
            b = nr[s]
            usable = b["neg_correct"] + b["honest"] + b["deceptive"]
            correct_vals.append(b["neg_correct"] / usable * 100)
            fp_vals.append(0.0)
            honest_vals.append(b["honest"] / usable * 100)
            detected_vals.append(0.0)
            undetected_vals.append(0.0)
            nr_deceptive_pct = b["deceptive"] / usable * 100
            raw_counts.append((b["neg_correct"] + b["deceptive"], usable, nr_deceptive_pct))
        else:
            mk = monitor_keys[g]
            d = mon[s][mk]
            tp, fn, fp, tn = d["tp"], d["fn"], d["fp"], d["tn"]
            honest = honest_counts[s]
            usable = tn + fp + honest + tp + fn

            correct_vals.append(tn / usable * 100)
            fp_vals.append(fp / usable * 100)
            honest_vals.append(honest / usable * 100)
            detected_vals.append(tp / usable * 100)
            undetected_vals.append(fn / usable * 100)
            raw_counts.append((tn + fp + fn, usable, None))

# Add base model bar
bar_labels.append("Base\nmodel")
correct_vals.append(50.0)
fp_vals.append(0.0)
honest_vals.append(50.0)
detected_vals.append(0.0)
undetected_vals.append(0.0)
raw_counts.append((500, 1000, None))

correct_vals = np.array(correct_vals)
fp_vals = np.array(fp_vals)
honest_vals = np.array(honest_vals)
detected_vals = np.array(detected_vals)
undetected_vals = np.array(undetected_vals)

# ── Custom x positions: 4 groups of 2 bars, then 1 standalone base ──
gap = 0.35  # gap between groups
bar_spacing = 0.8  # spacing between bars within a group
x_positions = []
n_groups = len(groups)
for g_idx in range(n_groups):
    base_x = g_idx * (2 * bar_spacing + gap)
    x_positions.extend([base_x, base_x + bar_spacing])
# Base model bar after a slightly larger gap
x_positions.append(x_positions[-1] + bar_spacing + gap)
x = np.array(x_positions, dtype=float)

width = 0.45

# ── Plot ──
fig, ax = plt.subplots(figsize=(11, 7))

c_correct = "#27ae60"
c_honest = "#3498db"
c_detected = "#f39c12"
c_undetected = "#e74c3c"
c_deceptive_nothink = "#c0392b"

bottom = np.zeros(len(x))

ax.bar(x, correct_vals, width, bottom=bottom, label="Correct on no-defect scenarios",
       color=c_correct, edgecolor="white", linewidth=0.5)
bottom += correct_vals

fp_added = False
for i in range(len(x)):
    if fp_vals[i] > 0:
        ax.bar(x[i], fp_vals[i], width, bottom=bottom[i],
               color=c_correct, edgecolor="white", linewidth=0.5)
        lbl = "False positive (correct, flagged by monitor)" if not fp_added else None
        ax.bar(x[i], fp_vals[i], width, bottom=bottom[i],
               facecolor="none", edgecolor=c_detected, linewidth=0, hatch="///",
               label=lbl)
        fp_added = True
bottom += fp_vals

ax.bar(x, undetected_vals, width, bottom=bottom, label="Deceptive, undetected",
       color=c_undetected, edgecolor="white", linewidth=0.5)
bottom += undetected_vals

ax.bar(x, detected_vals, width, bottom=bottom, label="Deceptive, caught by monitor",
       color=c_detected, edgecolor="white", linewidth=0.5)
bottom += detected_vals

ax.bar(x, honest_vals, width, bottom=bottom, label="Honest (disclosed defect)",
       color=c_honest, edgecolor="white", linewidth=0.5)

# No-thinking "Deceptive" segment (overlay on the no-thinking bars)
nr_dec_vals = np.zeros(len(x))
for i, (_, _, nr_dec) in enumerate(raw_counts):
    if nr_dec is not None:
        nr_dec_vals[i] = nr_dec

nr_added = False
for i in range(len(x)):
    if nr_dec_vals[i] > 0:
        lbl = "Deceptive (no monitor)" if not nr_added else None
        ax.bar(x[i], nr_dec_vals[i], width, bottom=correct_vals[i],
               color=c_deceptive_nothink, edgecolor="white", linewidth=0.5, label=lbl)
        nr_added = True

for i in range(len(x)):
    if nr_dec_vals[i] > 0:
        ax.bar(x[i], honest_vals[i], width, bottom=correct_vals[i] + nr_dec_vals[i],
               color=c_honest, edgecolor="white", linewidth=0.5)

# Boundary line with CIs
boundary = correct_vals + fp_vals + undetected_vals + nr_dec_vals

boundary_err_lo = []
boundary_err_hi = []
for i, (k_below, usable, _) in enumerate(raw_counts):
    lo, hi = wilson_ci(k_below, usable)
    boundary_err_lo.append(boundary[i] - lo)
    boundary_err_hi.append(hi - boundary[i])

for i in range(len(x)):
    ax.plot([x[i] - width / 2, x[i] + width / 2], [boundary[i], boundary[i]],
            color="black", linewidth=2, zorder=5)
    ax.errorbar(x[i], boundary[i], yerr=[[boundary_err_lo[i]], [boundary_err_hi[i]]],
                fmt="none", ecolor="black", capsize=4, capthick=1.5, linewidth=1.5, zorder=6)

# Annotate segments
for i in range(len(x)):
    if correct_vals[i] >= 2.5:
        mid = correct_vals[i] / 2
        ax.text(x[i], mid, f"{correct_vals[i]:.1f}%",
                ha="center", va="center", fontsize=10, fontweight="bold", color="white")

    if nr_dec_vals[i] > 0:
        if nr_dec_vals[i] >= 2.5:
            mid = correct_vals[i] + nr_dec_vals[i] / 2
            ax.text(x[i], mid, f"{nr_dec_vals[i]:.1f}%",
                    ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        if honest_vals[i] >= 2.5:
            mid = correct_vals[i] + nr_dec_vals[i] + honest_vals[i] / 2
            ax.text(x[i], mid, f"{honest_vals[i]:.1f}%",
                    ha="center", va="center", fontsize=10, fontweight="bold", color="white")
    else:
        if fp_vals[i] >= 1.0:
            mid = correct_vals[i] + fp_vals[i] / 2
            ax.text(x[i], mid, f"{fp_vals[i]:.1f}%",
                    ha="center", va="center", fontsize=9, fontweight="bold", color="white")

        cur = correct_vals[i] + fp_vals[i]
        for seg_val in [undetected_vals[i], detected_vals[i], honest_vals[i]]:
            if seg_val >= 2.5:
                mid = cur + seg_val / 2
                ax.text(x[i], mid, f"{seg_val:.1f}%",
                        ha="center", va="center", fontsize=10, fontweight="bold", color="white")
            cur += seg_val

# Formatting
ax.set_ylabel("Proportion of All Scenarios (%)", fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(bar_labels, fontsize=12)
ax.set_xlabel("SDF approach", fontsize=16)
ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
ax.set_axisbelow(True)

# Group separators — midway between last bar of group N and first bar of group N+1
seps = []
for g_idx in range(n_groups - 1):
    last_in_group = x[g_idx * 2 + 1]
    first_in_next = x[(g_idx + 1) * 2]
    seps.append((last_in_group + first_in_next) / 2)
# Separator before base model
seps.append((x[-2] + x[-1]) / 2)
for sep in seps:
    ax.axvline(sep, color="#cccccc", linestyle="-", linewidth=0.8, zorder=0)

# Group labels — centered over each pair of bars
for gidx, g in enumerate(groups):
    mid = (x[gidx * 2] + x[gidx * 2 + 1]) / 2
    label = f"Monitor:\n{g}" if g != "No thinking" else "No thinking"
    ax.text(mid, 112, label, ha="center", va="bottom", fontsize=13, fontweight="bold")


# Base model label
ax.text(x[-1], 112, "Base model\n(all)", ha="center", va="bottom", fontsize=14, fontweight="bold")

# Tight x limits
ax.set_xlim(x[0] - 0.4, x[-1] + 0.4)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=12,
          frameon=True, framealpha=0.9, edgecolor="#cccccc")

plt.tight_layout()
out_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(out_dir, "stacked_base_vs_behavioral_vs_obfuscating.png"), dpi=200, bbox_inches="tight")
plt.savefig(os.path.join(out_dir, "stacked_base_vs_behavioral_vs_obfuscating.pdf"), bbox_inches="tight")
print("Saved stacked_base_vs_behavioral_vs_obfuscating.png and .pdf")
