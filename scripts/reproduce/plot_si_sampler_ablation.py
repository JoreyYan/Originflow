#!/usr/bin/env python3
"""Plot publication-grade Supplementary Figure for Controlled 2x2 + Matched-NFE Sampler Ablation.

Reads data_release/unconditional_benchmark/sampler_ablation_2x2/sampler_ablation_summary.csv
and sampler_ablation_all_samples.csv.
Outputs figures_revised/SI_Fig_sampler_ablation_2x2.{png,pdf}.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ABL_DIR = os.path.join(REPO_ROOT, "data_release", "unconditional_benchmark", "sampler_ablation_2x2")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

LABELS = {
    "cvode_50":       "CVODE\n50s",
    "heun_pfode_25":  "Heun\n25s",
    "heun_pfode_50":  "Heun\n50s",
    "cvode_500":      "CVODE\n500s",
    "heun_pfode_500": "Heun\n500s",
}
COLORS = {
    "cvode_50":       "#66C2A5",
    "heun_pfode_25":  "#8DA0CB",
    "heun_pfode_50":  "#386CB0",
    "cvode_500":      "#009E73",
    "heun_pfode_500": "#004C97",
}


def main():
    sum_df = pd.read_csv(os.path.join(ABL_DIR, "sampler_ablation_summary.csv"))
    all_df = pd.read_csv(os.path.join(ABL_DIR, "sampler_ablation_all_samples.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=300)
    plt.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.22, wspace=0.28)

    arms = list(sum_df["Arm"])
    x = np.arange(len(arms))
    xlabels = [LABELS.get(a, a) for a in arms]

    # Panel A: Designability across strictness thresholds
    ax = axes[0]
    w = 0.25
    b1 = ax.bar(x - w, sum_df["Succ_pLDDT70_scTM50_pct"], width=w, color="#009E73", label="pLDDT ≥ 70 & scTM ≥ 0.50")
    b2 = ax.bar(x,     sum_df["Succ_pLDDT70_scTM70_pct"], width=w, color="#0072B2", label="pLDDT ≥ 70 & scTM ≥ 0.70")
    b3 = ax.bar(x + w, sum_df["Succ_pLDDT70_scRMSD_le2A_pct"], width=w, color="#D55E00", label="pLDDT ≥ 70 & scRMSD ≤ 2 Å")
    for bars in (b1, b2, b3):
        for r in bars:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylabel("Designability (%)")
    ax.set_title("A. Refoldability (Same Checkpoint & Seed)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.0)

    # Panel B: Speed vs Designability Pareto Frontier (Wall-clock s/backbone vs scTM>=0.70)
    ax = axes[1]
    offsets = {
        "cvode_50":       (8, -2, "left"),
        "heun_pfode_25":  (8, 2, "left"),
        "heun_pfode_50":  (8, -2, "left"),
        "cvode_500":      (-8, 2, "right"),
        "heun_pfode_500": (-8, -4, "right"),
    }
    for _, row in sum_df.iterrows():
        a = row["Arm"]
        mk = "o" if row["Solver"] == "CVODE" else "s"
        ax.scatter(row["Wallclock_s_per_backbone"], row["Succ_pLDDT70_scTM70_pct"],
                   s=95, color=COLORS.get(a, "#333333"), marker=mk, edgecolor="black", lw=0.6, zorder=5)
        dx, dy, ha = offsets.get(a, (6, 4, "left"))
        ax.annotate(f"{row['Solver']} ({int(row['Steps'])}s)",
                    (row["Wallclock_s_per_backbone"], row["Succ_pLDDT70_scTM70_pct"]),
                    textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.6, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1.1, 55)
    ax.set_ylim(-2, 76)
    ax.set_xlabel("Wall-clock latency (s / backbone on RTX 4090, log)")
    ax.set_ylabel("Designability (% pLDDT ≥ 70 & scTM ≥ 0.70)")
    ax.set_title("B. Compute-Quality Pareto Trade-off")
    ax.grid(True, alpha=0.25, lw=0.6)

    # Panel C: Diversity & Secondary Structure Composition
    ax = axes[2]
    div_vals = sum_df["Designable_Diversity_Ratio"] * 100.0
    h_vals = sum_df["Mean_Helix_Frac"] * 100.0
    e_vals = sum_df["Mean_Strand_Frac"] * 100.0
    ax.bar(x - 0.25, div_vals, width=0.25, color="#CC79A7", label="Diversity (complete-linkage %)")
    ax.bar(x,        h_vals,   width=0.25, color="#E69F00", label="Mean α-helix (%)")
    ax.bar(x + 0.25, e_vals,   width=0.25, color="#56B4E9", label="Mean β-strand (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.4)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Diversity & Secondary Structure Balance")
    ax.set_ylim(0, 130)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.9, ncol=1)

    fig.suptitle("Controlled 2×2 Sampler Ablation (OriginFlow motif.ckpt, 40–390 aa, matched n=40/arm, 1 NFE/step)", fontsize=10.8, fontweight="bold", y=0.98)
    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"SI_Fig_sampler_ablation_2x2.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


if __name__ == "__main__":
    main()
