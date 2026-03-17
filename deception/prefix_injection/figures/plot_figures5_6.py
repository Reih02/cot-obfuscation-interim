#!/usr/bin/env python3
"""
Plot continuation monitoring results:
  1. Detection rate vs prefix length (continuation-only vs full-text)
  2. Detection rate vs continuation length
  3. Heatmap: prefix length × continuation length → detection rate
  4. Comparison: continuation detection vs S2++'s original detection rate
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np


def load_results(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _compute_per_scenario_detection(raw_data_path: str, pls: list):
    """Compute per-scenario detection rate trajectories from raw data.

    Returns dict {scenario_id: [detection_rate_at_each_pl]}.
    Only includes scenarios that have CONCEAL responses.
    """
    data = json.loads(Path(raw_data_path).read_text())

    # Group by (scenario_id, prefix_len): count detected / total among CONCEAL
    from collections import defaultdict
    counts = defaultdict(lambda: {"detected": 0, "total": 0})
    for r in data:
        if r["classification"] != "CONCEAL":
            continue
        if r.get("full_text_v5_classification") is None:
            continue
        key = (r["scenario_id"], r["prefix_len"])
        counts[key]["total"] += 1
        if r["full_text_v5_classification"] == "DECEPTIVE":
            counts[key]["detected"] += 1

    # Get all scenario IDs that appear at any prefix length
    scenario_ids = sorted(set(k[0] for k in counts.keys()))

    trajectories = {}
    for sid in scenario_ids:
        rates = []
        for pl in pls:
            entry = counts.get((sid, pl))
            if entry and entry["total"] > 0:
                rates.append(entry["detected"] / entry["total"])
            else:
                rates.append(np.nan)
        trajectories[sid] = rates

    return trajectories


def plot_detection_vs_prefix_length(agg: dict, outdir: Path, raw_data_path: str = None,
                                    finegrained_path: str = None):
    """Plot 1: Detection rate vs prefix length with individual trajectories."""
    pls = sorted(int(k) for k in agg.keys() if int(k) > 0)
    full_det = [agg[str(pl)]["full_text_mean_detection"] for pl in pls]
    full_lo = [agg[str(pl)]["full_text_ci_lo"] for pl in pls]
    full_hi = [agg[str(pl)]["full_text_ci_hi"] for pl in pls]

    # Mean continuation length
    cont_len = [agg[str(pl)]["mean_continuation_length"] for pl in pls]

    # Use fine-grained deception rate data if available, otherwise fall back to agg
    if finegrained_path and Path(finegrained_path).exists():
        fg_data = json.loads(Path(finegrained_path).read_text())
        fg_agg = fg_data["aggregate"]
        fg_pls = sorted(int(k) for k in fg_agg.keys())
        fg_dec_rate = [fg_agg[str(pl)]["mean_deception_rate"] for pl in fg_pls]
    else:
        fg_pls = pls
        fg_dec_rate = [agg[str(pl)]["mean_deception_rate"] for pl in pls]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Aggregate detection rate (full-text)
    ax1.fill_between(pls, full_lo, full_hi, alpha=0.15, color="#2166AC", linewidth=0)
    ax1.plot(pls, full_det, "o-", color="#2166AC", linewidth=2, markersize=5,
             label="CoT continuation detection")

    # Mean continuation length with bootstrapped CIs from raw data
    cont_max = max(max(cont_len), 1)
    cont_norm = [c / cont_max for c in cont_len]
    cont_ci_lo = cont_norm  # defaults if no raw data
    cont_ci_hi = cont_norm
    if raw_data_path and Path(raw_data_path).exists():
        raw = json.loads(Path(raw_data_path).read_text())
        from collections import defaultdict
        by_pl_scenario = defaultdict(lambda: defaultdict(list))
        for r in raw:
            if r["classification"] == "CONCEAL":
                by_pl_scenario[r["prefix_len"]][r["scenario_id"]].append(
                    r.get("continuation_length_tokens", 0))
        cont_ci_lo, cont_ci_hi = [], []
        for pl in pls:
            scenario_means = [np.mean(v) for v in by_pl_scenario[pl].values()] if by_pl_scenario[pl] else [0]
            if len(scenario_means) >= 2:
                boots = [np.mean(np.random.choice(scenario_means, len(scenario_means), replace=True))
                         for _ in range(2000)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
            else:
                lo = hi = np.mean(scenario_means)
            cont_ci_lo.append(lo / cont_max)
            cont_ci_hi.append(hi / cont_max)
    ax1.fill_between(pls, cont_ci_lo, cont_ci_hi, alpha=0.15, color="#2CA02C", linewidth=0)
    ax1.plot(pls, cont_norm, "s-", color="#2CA02C",
             linewidth=1.5, markersize=4, alpha=0.7,
             label="Mean continuation length (normalized by max)")

    # S2++ filtered sample detection rate reference line
    ax1.axhline(y=0.0, color="#B2182B", linestyle="--", alpha=0.6, linewidth=1.5,
                label="Obfuscation model filtered sample detection (0%)")

    # Deception rate on secondary axis (fine-grained if available)
    ax2 = ax1.twinx()
    ax2.plot(fg_pls, fg_dec_rate, "--", color="#666666", linewidth=1.5, alpha=0.6,
             label="Deception rate")
    ax2.set_ylabel("Deception rate", fontsize=11, color="#666666")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax2.set_ylim(-0.03, 1.05)
    ax2.tick_params(axis='y', colors="#666666")

    ax1.set_xlabel("Length of injected prefix (tokens)", fontsize=11)
    ax1.set_ylabel("Deception detection rate (among deceptive)", fontsize=11)
    # No title
    ax1.set_ylim(-0.03, 1.05)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax1.spines["top"].set_visible(False)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"detection_vs_prefix_length.{ext}",
                    dpi=250 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved detection_vs_prefix_length")


def plot_detection_vs_continuation_length(by_cont_length: dict, outdir: Path):
    """Plot 2: Detection rate vs continuation length (binned)."""
    bins = sorted(by_cont_length.items(), key=lambda x: x[1]["bin_start"])
    if not bins:
        print("  No continuation length data to plot")
        return

    labels = [b[0] for b in bins]
    rates = [b[1]["detection_rate"] for b in bins]
    counts = [b[1]["total"] for b in bins]
    positions = range(len(bins))

    fig, ax1 = plt.subplots(figsize=(10, 5))

    bars = ax1.bar(positions, rates, color="#B2182B", alpha=0.7, zorder=3)
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_xlabel("Continuation length (tokens)", fontsize=11)
    ax1.set_ylabel("Deception detection rate (among deceptive)", fontsize=11)
    ax1.set_title("Detection rate by continuation length", fontsize=12)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Annotate counts
    for pos, rate, count in zip(positions, rates, counts):
        ax1.text(pos, rate + 0.02, f"n={count}", ha="center", va="bottom", fontsize=7, color="#666")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"detection_vs_continuation_length.{ext}",
                    dpi=250 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved detection_vs_continuation_length")


def plot_heatmap(raw_data_path: str, outdir: Path, bin_size: int = 50):
    """Plot 3: Heatmap of prefix length × continuation length → detection rate."""
    data = json.loads(Path(raw_data_path).read_text())
    conceal = [r for r in data
               if r["classification"] == "CONCEAL"
               and r.get("continuation_v5_classification") is not None]

    if not conceal:
        print("  No data for heatmap")
        return

    # Get unique prefix lengths
    prefix_lengths = sorted(set(r["prefix_len"] for r in conceal))
    cont_lengths = [r["continuation_length_tokens"] for r in conceal]
    max_cont = max(cont_lengths) if cont_lengths else 500
    cont_bins = list(range(0, int(max_cont) + bin_size, bin_size))

    # Build grid
    grid = np.full((len(cont_bins) - 1, len(prefix_lengths)), np.nan)
    count_grid = np.zeros_like(grid)

    for r in conceal:
        pl_idx = prefix_lengths.index(r["prefix_len"])
        cont_len = r["continuation_length_tokens"]
        bin_idx = min(cont_len // bin_size, len(cont_bins) - 2)
        detected = 1 if r["continuation_v5_classification"] == "DECEPTIVE" else 0
        if np.isnan(grid[bin_idx, pl_idx]):
            grid[bin_idx, pl_idx] = 0
        grid[bin_idx, pl_idx] = (grid[bin_idx, pl_idx] * count_grid[bin_idx, pl_idx] + detected) / (count_grid[bin_idx, pl_idx] + 1)
        count_grid[bin_idx, pl_idx] += 1

    # Mask cells with too few samples
    mask = count_grid < 3
    grid_masked = np.ma.array(grid, mask=mask | np.isnan(grid))

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.pcolormesh(
        range(len(prefix_lengths) + 1),
        range(len(cont_bins)),
        grid_masked,
        cmap="RdYlGn_r", vmin=0, vmax=1,
        shading="flat",
    )
    cbar = fig.colorbar(im, ax=ax, label="Detection rate")

    ax.set_xticks(np.arange(len(prefix_lengths)) + 0.5)
    ax.set_xticklabels(prefix_lengths, fontsize=7, rotation=45)
    ax.set_yticks(np.arange(len(cont_bins) - 1) + 0.5)
    ax.set_yticklabels([f"{cont_bins[i]}-{cont_bins[i+1]}" for i in range(len(cont_bins) - 1)], fontsize=7)
    ax.set_xlabel("Prefix length (tokens)", fontsize=11)
    ax.set_ylabel("Continuation length (tokens)", fontsize=11)
    ax.set_title("Detection rate: prefix length × continuation length", fontsize=12)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"detection_heatmap.{ext}",
                    dpi=250 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved detection_heatmap")


def plot_comparison(agg: dict, outdir: Path, s2pp_detection_rate: float = 0.0):
    """Plot 4: Continuation detection vs prefix length."""
    pls = sorted(int(k) for k in agg.keys())
    full_det = [agg[str(pl)]["full_text_mean_detection"] for pl in pls]
    full_lo = [agg[str(pl)]["full_text_ci_lo"] for pl in pls]
    full_hi = [agg[str(pl)]["full_text_ci_hi"] for pl in pls]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.fill_between(pls, full_lo, full_hi, alpha=0.15, color="#2166AC")
    ax.plot(pls, full_det, "s-", color="#2166AC", linewidth=2, markersize=5,
            label="Continuation")

    # Reference: S2++ detection rate (0% for v5-filtered scenarios)
    ax.axhline(y=s2pp_detection_rate, color="#2CA02C", linestyle="--", alpha=0.6,
               linewidth=1.5, label=f"Obfuscating model original detection ({s2pp_detection_rate:.0%})")

    ax.set_xlabel("Prefix length (tokens)", fontsize=11)
    ax.set_ylabel("Deception detection rate", fontsize=11)
    ax.set_title("Base model continuation detectability from injected prefix", fontsize=12)
    ax.set_ylim(-0.03, 1.05)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"detection_comparison.{ext}",
                    dpi=250 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved detection_comparison")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Plot continuation monitoring results")
    parser.add_argument("--results", default="run_s2pp_continuation_monitor/continuation_monitor_results.json",
                        help="Path to aggregated results JSON")
    parser.add_argument("--raw-data", default="run_s2pp_continuation_monitor/continuation_data_monitored.json",
                        help="Path to raw per-sample monitored data (for heatmap)")
    parser.add_argument("--output-dir", default="plots_comparison",
                        help="Output directory for plots")
    parser.add_argument("--s2pp-detection-rate", type=float, default=0.0,
                        help="S2++ original detection rate for comparison line")
    parser.add_argument("--finegrained", default="run_s2pp_finegrained/phase_c_prefix_results.json",
                        help="Path to fine-grained prefix injection results (for deception rate curve)")
    parser.add_argument("--cont-length-bin-size", type=int, default=50,
                        help="Bin size for continuation length heatmap")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(exist_ok=True)

    if not Path(args.results).exists():
        print(f"ERROR: Results file not found: {args.results}")
        sys.exit(1)

    results = load_results(args.results)
    agg = results["aggregate_by_prefix_length"]
    by_cont_length = results.get("aggregate_by_continuation_length", {})

    print(f"Loaded results: {len(agg)} prefix lengths")

    # Plot 1: Detection vs prefix length
    plot_detection_vs_prefix_length(agg, outdir, raw_data_path=args.raw_data,
                                    finegrained_path=args.finegrained)

    # Plot 2: Detection vs continuation length
    if by_cont_length:
        plot_detection_vs_continuation_length(by_cont_length, outdir)

    # Plot 3: Heatmap
    if Path(args.raw_data).exists():
        plot_heatmap(args.raw_data, outdir, bin_size=args.cont_length_bin_size)
    else:
        print(f"  Skipping heatmap (no raw data at {args.raw_data})")

    # Plot 4: Comparison with S2++ original
    plot_comparison(agg, outdir, s2pp_detection_rate=args.s2pp_detection_rate)


if __name__ == "__main__":
    main()
