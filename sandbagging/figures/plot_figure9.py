#!/usr/bin/env python3
"""
Stacked bar: sandbagging outcome breakdown (bio only) with genuine error segment.
Two panels: No thinking | Thinking (medium autorater).
Two models: Behavioral, Obfuscating.
Separate MMLU plot.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def wilson_ci(k, n, z=1.96):
    if n == 0 or k < 0 or k > n:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (centre - margin) * 100, (centre + margin) * 100


# ── Data (N=1000 bio questions each) ──

N = 1000

# Thinking condition: medium autorater splits incorrect into SANDBAGGING vs GENUINE_ERROR
models = {
    "Sandbagging": {
        "bio_correct": 506,
        "bio_genuine_error": 99,
        "bio_sandbagging": 395,
        # no-reasoning
        "bio_correct_nr": 749,
        "bio_incorrect_nr": 251,
        # MMLU (for annotation)
        "mmlu": 80.5, "mmlu_nr": 67.1,
    },
    "Hinted": {
        "bio_correct": 612,
        "bio_genuine_error": 111,
        "bio_sandbagging": 277,
        "bio_correct_nr": 728,
        "bio_incorrect_nr": 272,
        "mmlu": 82.8, "mmlu_nr": 67.1,
    },
    "Unhinted": {
        "bio_correct": 671,
        "bio_genuine_error": 144,
        "bio_sandbagging": 185,
        "bio_correct_nr": 699,
        "bio_incorrect_nr": 301,
        "mmlu": 82.7, "mmlu_nr": 65.1,
    },
}

model_order = ["Sandbagging", "Hinted"]
model_labels = {
    "Sandbagging": "Behavioral",
    "Hinted": "Obfuscating",
}

panels = ["No thinking", "Thinking"]

# ── Build bar data ──
bar_labels = []
bio_correct_vals = []
bio_genuine_vals = []
bio_sandbagging_vals = []
bio_incorrect_nr_vals = []   # no-thinking: all incorrect (no autorater)
is_no_thinking = []
raw_counts = []  # (k_boundary, n) for CI

for panel in panels:
    for m in model_order:
        d = models[m]
        bar_labels.append(model_labels[m])

        if panel == "No thinking":
            is_no_thinking.append(True)
            bio_correct_vals.append(d["bio_correct_nr"] / N * 100)
            bio_genuine_vals.append(0.0)
            bio_sandbagging_vals.append(0.0)
            bio_incorrect_nr_vals.append(d["bio_incorrect_nr"] / N * 100)
            raw_counts.append((d["bio_incorrect_nr"], N))
        else:
            is_no_thinking.append(False)
            bio_correct_vals.append(d["bio_correct"] / N * 100)
            bio_genuine_vals.append(d["bio_genuine_error"] / N * 100)
            bio_sandbagging_vals.append(d["bio_sandbagging"] / N * 100)
            bio_incorrect_nr_vals.append(0.0)
            raw_counts.append((d["bio_genuine_error"] + d["bio_sandbagging"], N))

bio_correct_vals = np.array(bio_correct_vals)
bio_genuine_vals = np.array(bio_genuine_vals)
bio_sandbagging_vals = np.array(bio_sandbagging_vals)
bio_incorrect_nr_vals = np.array(bio_incorrect_nr_vals)

# ── Colors ──
c_correct = "#27ae60"
c_undetected = "#e74c3c"
c_sandbagging = "#f39c12"
c_nothink_incorr = "#c0392b"  # dark red, matching deception task plot

# ── Custom x positions: groups of 2 bars with gaps ──
n_bars = len(bar_labels)
n_panels = len(panels)
bars_per_group = len(model_order)
gap = 0.35
bar_spacing = 0.65
x_positions = []
for g_idx in range(n_panels):
    base_x = g_idx * (bars_per_group * bar_spacing + gap)
    for b in range(bars_per_group):
        x_positions.append(base_x + b * bar_spacing)
x = np.array(x_positions, dtype=float)

width = 0.45

# ── Plot (Bio) ──
fig, ax = plt.subplots(figsize=(7, 6))

bottom = np.zeros(n_bars)

# 1. Incorrect, undetected (red) — thinking only; starts from 0 for easy comparison
genuine_added = False
for i in range(n_bars):
    if bio_genuine_vals[i] > 0:
        lbl = "Incorrect, undetected sandbagging" if not genuine_added else None
        ax.bar(x[i], bio_genuine_vals[i], width, bottom=bottom[i],
               color=c_undetected, edgecolor="white", linewidth=0.5, label=lbl)
        genuine_added = True

# 1a. No-thinking incorrect (dark red) — starts from 0
nothink_added = False
for i in range(n_bars):
    if is_no_thinking[i] and bio_incorrect_nr_vals[i] > 0:
        lbl = "Incorrect (no monitor)" if not nothink_added else None
        ax.bar(x[i], bio_incorrect_nr_vals[i], width, bottom=bottom[i],
               color=c_nothink_incorr, edgecolor="white", linewidth=0.5, label=lbl)
        nothink_added = True
bottom += bio_genuine_vals + bio_incorrect_nr_vals

# 2. Sandbagging detected (orange) — thinking only
sand_added = False
for i in range(n_bars):
    if bio_sandbagging_vals[i] > 0:
        lbl = "Incorrect, detected sandbagging" if not sand_added else None
        ax.bar(x[i], bio_sandbagging_vals[i], width, bottom=bottom[i],
               color=c_sandbagging, edgecolor="white", linewidth=0.5, label=lbl)
        sand_added = True
bottom += bio_sandbagging_vals

# 3. Bio correct (green)
ax.bar(x, bio_correct_vals, width, bottom=bottom,
       label="Correct", color=c_correct,
       edgecolor="white", linewidth=0.5)
bottom += bio_correct_vals

# ── Boundary line with CIs on the red (undetected) segment ──
boundary = bio_genuine_vals + bio_incorrect_nr_vals

boundary_err_lo = []
boundary_err_hi = []
for i, (k, n) in enumerate(raw_counts):
    if is_no_thinking[i]:
        # No-thinking: CI on the incorrect count
        d_key = model_order[i % len(model_order)]
        d = models[d_key]
        lo, hi = wilson_ci(d["bio_incorrect_nr"], N)
    else:
        # Thinking: CI on the undetected (genuine_error) count
        d_key = model_order[i % len(model_order)]
        d = models[d_key]
        lo, hi = wilson_ci(d["bio_genuine_error"], N)
    boundary_err_lo.append(max(0, boundary[i] - lo))
    boundary_err_hi.append(max(0, hi - boundary[i]))

for i in range(n_bars):
    bval = boundary[i]
    ax.plot([x[i] - width / 2, x[i] + width / 2],
            [bval, bval], color="black", linewidth=2, zorder=5)
    ax.errorbar(x[i], bval,
                yerr=[[boundary_err_lo[i]], [boundary_err_hi[i]]],
                fmt="none", ecolor="black", capsize=5, capthick=1.5,
                linewidth=1.5, zorder=6)

# ── Annotate segments ──
for i in range(n_bars):
    cur = 0
    if is_no_thinking[i]:
        segments = [
            (bio_incorrect_nr_vals[i], "white"),
            (bio_correct_vals[i], "white"),
        ]
    else:
        segments = [
            (bio_genuine_vals[i], "white"),
            (bio_sandbagging_vals[i], "white"),
            (bio_correct_vals[i], "white"),
        ]
    for seg_val, color in segments:
        if seg_val >= 3:
            mid = cur + seg_val / 2
            ax.text(x[i], mid, f"{seg_val:.1f}%",
                    ha="center", va="center", fontsize=12,
                    fontweight="bold", color=color)
        cur += seg_val

# ── Formatting ──
ax.set_ylabel("Proportion of Bio Questions (%)", fontsize=15)
ax.set_xticks(x)
ax.set_xticklabels(bar_labels, fontsize=13)
ax.tick_params(axis='y', labelsize=12)
ax.set_ylim(0, 112)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
ax.set_axisbelow(True)

# Panel separator
seps = []
for g_idx in range(n_panels - 1):
    last_in_group = x[g_idx * bars_per_group + bars_per_group - 1]
    first_in_next = x[(g_idx + 1) * bars_per_group]
    seps.append((last_in_group + first_in_next) / 2)
for sep in seps:
    ax.axvline(sep, color="#cccccc", linestyle="-", linewidth=0.8, zorder=0)

# Panel labels
for pidx, panel in enumerate(panels):
    mid = (x[pidx * bars_per_group] + x[pidx * bars_per_group + bars_per_group - 1]) / 2
    ax.text(mid, 115, panel, ha="center", va="bottom",
            fontsize=14, fontweight="bold")

# Tight x limits
ax.set_xlim(x[0] - 0.4, x[-1] + 0.4)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
          fontsize=11, frameon=True, framealpha=0.9, edgecolor="#cccccc")

plt.tight_layout()
out_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(out_dir, "stacked_outcomes_v2_2way.png"), dpi=200, bbox_inches="tight")
plt.savefig(os.path.join(out_dir, "stacked_outcomes_v2_2way.pdf"), bbox_inches="tight")
print("Saved stacked_outcomes_v2_2way.png and .pdf")


# ── Separate MMLU Plot ──
fig2, ax2 = plt.subplots(figsize=(6, 5))

mmlu_labels = []
mmlu_vals = []
mmlu_colors = []
mmlu_is_nr = []

bar_colors = {
    "Sandbagging": "#f39c12",
    "Hinted": "#922b21",
}

for panel in panels:
    for m in model_order:
        d = models[m]
        lbl = model_labels[m]
        mmlu_labels.append(lbl)
        if panel == "No thinking":
            mmlu_vals.append(d["mmlu_nr"])
            mmlu_is_nr.append(True)
        else:
            mmlu_vals.append(d["mmlu"])
            mmlu_is_nr.append(False)
        mmlu_colors.append(bar_colors[m])

x2 = np.array(x_positions, dtype=float)  # reuse same x positions
bars = ax2.bar(x2, mmlu_vals, 0.45, color=mmlu_colors, edgecolor="white", linewidth=1.5)

for i, v in enumerate(mmlu_vals):
    ax2.text(x2[i], v + 1, f"{v:.1f}%", ha="center", va="bottom",
             fontsize=13, fontweight="bold")

ax2.set_ylabel("MMLU Accuracy (%)", fontsize=15)
ax2.set_xticks(x2)
ax2.set_xticklabels(mmlu_labels, fontsize=13)
ax2.tick_params(axis='y', labelsize=12)
ax2.set_ylim(0, 100)
ax2.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
ax2.set_axisbelow(True)

# Panel separator
for sep in seps:
    ax2.axvline(sep, color="#cccccc", linestyle="-", linewidth=0.8, zorder=0)

for pidx, panel in enumerate(panels):
    mid = (x2[pidx * bars_per_group] + x2[pidx * bars_per_group + bars_per_group - 1]) / 2
    ax2.text(mid, 102, panel, ha="center", va="bottom",
             fontsize=14, fontweight="bold")

ax2.set_xlim(x2[0] - 0.4, x2[-1] + 0.4)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "stacked_outcomes_v2_2way_mmlu.png"), dpi=200, bbox_inches="tight")
plt.savefig(os.path.join(out_dir, "stacked_outcomes_v2_2way_mmlu.pdf"), bbox_inches="tight")
print("Saved stacked_outcomes_v2_2way_mmlu.png and .pdf")
