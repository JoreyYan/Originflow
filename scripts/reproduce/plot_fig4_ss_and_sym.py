#!/usr/bin/env python3
"""Redraw publication-grade Fig. 4A/C (Secondary-Structure Conditioning & CATH Hierarchy).

Reads:
  - data_release/motif_and_ss/ss_cath_mainalpha_sim.csv
  - data_release/motif_and_ss/ss_cath_mainbeta_sim.csv
  - data_release/motif_and_ss/ss_cath_alphabeta_sim.csv
  - data_release/motif_and_ss/ss_cath_level_summary.csv
Outputs:
  - figures_revised/Fig4_AC_ss_conditioning.{png,pdf}
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOTIF_DIR = os.path.join(REPO_ROOT, "data_release", "motif_and_ss")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    d_a = pd.read_csv(os.path.join(MOTIF_DIR, "ss_cath_mainalpha_sim.csv"))
    d_ab = pd.read_csv(os.path.join(MOTIF_DIR, "ss_cath_alphabeta_sim.csv"))
    d_b = pd.read_csv(os.path.join(MOTIF_DIR, "ss_cath_mainbeta_sim.csv"))
    d_cath = pd.read_csv(os.path.join(MOTIF_DIR, "ss_cath_level_summary.csv"))

    fig, (axA, axC) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.16, wspace=0.28)

    # --- Panel A: Per-Class SS Fidelity (Accuracy & F1) ---
    groups = [
        ("Mainly α\n(n=80)", d_a["accuracy"] * 100.0, "#0072B2"),
        ("α/β\n(n=118)",     d_ab["accuracy"] * 100.0, "#009E73"),
        ("Mainly β\n(n=100)", d_b["accuracy"] * 100.0, "#D55E00"),
    ]
    rng = np.random.default_rng(42)
    positions = np.arange(len(groups))

    bp = axA.boxplot(
        [g[1] for g in groups],
        positions=positions,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.8),
        whiskerprops=dict(color="#444444", lw=1.0),
        capprops=dict(color="#444444", lw=1.0),
    )
    for patch, (_, vals, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.28)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.3)

    for i, (_, vals, col) in enumerate(groups):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        axA.scatter(np.full(len(vals), i) + jitter, vals, s=14, alpha=0.55, color=col, edgecolors="none", zorder=3)
        mu, sd = float(vals.mean()), float(vals.std())
        axA.text(i, 102.5, f"{mu:.1f}% ± {sd:.1f}%", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=col)

    axA.set_xticks(positions)
    axA.set_xticklabels([g[0] for g in groups], fontweight="bold")
    axA.set_ylabel("Residue-level secondary-structure accuracy (%)")
    axA.set_title("Secondary-Structure Fidelity Across 27 CATH Targets")
    axA.set_ylim(60, 109)
    axA.grid(axis="y", alpha=0.25, lw=0.6)
    axA.text(-0.14, 1.11, "A", transform=axA.transAxes, fontsize=13, fontweight="bold", va="top")

    # --- Panel C: CATH Hierarchical Match Rates ---
    level_order = ["class", "architecture", "topology", "homologous"]
    level_labels = ["Class\n(C)", "Architecture\n(A)", "Topology\n(T)", "Homologous\nSuperfamily (H)"]
    d_cath = d_cath.set_index("level").loc[level_order].reset_index()

    xc = np.arange(len(level_order))
    wc = 0.34
    b1 = axC.bar(xc - wc / 2, d_cath["rate_prefix_match"] * 100.0, width=wc, color="#009E73",
                 edgecolor="white", label="Hierarchical prefix match")
    b2 = axC.bar(xc + wc / 2, d_cath["rate_exact_highest"] * 100.0, width=wc, color="#0072B2",
                 edgecolor="white", label="Exact highest-level match")

    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            axC.text(r.get_x() + r.get_width() / 2.0, h + 1.5, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    axC.set_xticks(xc)
    axC.set_xticklabels(level_labels)
    axC.set_ylabel("CATH match rate among designable hits (%)")
    axC.set_title("CATH Structural Hierarchy Preservation (Foldseek)")
    axC.set_ylim(0, 96)
    axC.grid(axis="y", alpha=0.25, lw=0.6)
    axC.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    axC.text(-0.14, 1.11, "C", transform=axC.transAxes, fontsize=13, fontweight="bold", va="top")

    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"Fig4_AC_ss_conditioning.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


if __name__ == "__main__":
    main()
