#!/usr/bin/env python3
"""Redraw publication-grade Fig. 2D-G (Unconditional Generation Benchmarks).

Outputs vector PDF + 300 DPI PNG to figures_revised/Fig2_DEFG_unconditional_benchmarks.{pdf,png}.
Fixes all inconsistent naming (OriginFlow, FoldFlow2, FrameFlow2, RFdiffusion, Genie2, Chroma),
explicitly states exact sample sizes N in legend, and uses colorblind-safe Okabe-Ito palette.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH_DIR = os.path.join(REPO_ROOT, "data_release", "unconditional_benchmark")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.9,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

STYLE = {
    "Originflow":       {"name": "OriginFlow (CVODE)",      "color": "#009E73", "ls": "-",  "marker": "o", "z": 6, "lw": 2.3},
    "Originflow_PFODE": {"name": "OriginFlow (PFODE-Heun)", "color": "#0072B2", "ls": "--", "marker": "s", "z": 5, "lw": 1.9},
    "RFdiffusion":      {"name": "RFdiffusion",             "color": "#4D4D4D", "ls": "-",  "marker": "^", "z": 4, "lw": 1.8},
    "Genie2":           {"name": "Genie2",                  "color": "#D55E00", "ls": "-",  "marker": "D", "z": 4, "lw": 1.8},
    "Foldflow_v2":      {"name": "FoldFlow2",               "color": "#CC79A7", "ls": "-",  "marker": "v", "z": 4, "lw": 1.8},
    "Frameflow_v2":     {"name": "FrameFlow2",              "color": "#56B4E9", "ls": "-",  "marker": "P", "z": 3, "lw": 1.7},
    "Chroma":           {"name": "Chroma",                  "color": "#E69F00", "ls": "-",  "marker": "X", "z": 3, "lw": 1.7},
}
ORDER_ALL = ["Originflow", "Originflow_PFODE", "RFdiffusion", "Genie2", "Foldflow_v2", "Frameflow_v2", "Chroma"]
ORDER_MAIN = ["Originflow", "RFdiffusion", "Genie2", "Foldflow_v2", "Frameflow_v2", "Chroma"]


def add_panel_label(ax, label):
    ax.text(-0.14, 1.07, label, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top", ha="left")


def main():
    df_succ = pd.read_csv(os.path.join(BENCH_DIR, "success_rate_vs_threshold_sctm_600aa.csv"))
    df_div  = pd.read_csv(os.path.join(BENCH_DIR, "diversity_success_curve_all.csv"))
    df_len  = pd.read_csv(os.path.join(BENCH_DIR, "success_rate_vs_length.csv"))
    df_nov  = pd.read_csv(os.path.join(BENCH_DIR, "novelty_merged_summary.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.08, wspace=0.25, hspace=0.32)

    # --- Panel D: Designability vs scTM threshold (<=600 aa) ---
    ax = axes[0, 0]
    for m in ORDER_ALL:
        sub = df_succ[df_succ["label"] == m].sort_values("threshold")
        if sub.empty:
            continue
        st = STYLE[m]
        n_tot = int(sub["total"].iloc[0])
        ax.plot(sub["threshold"], sub["success_rate"] * 100.0,
                color=st["color"], ls=st["ls"], marker=st["marker"],
                lw=st["lw"], zorder=st["z"], label=f"{st['name']} (n={n_tot})")
    ax.axvline(0.65, color="#888888", ls=":", lw=1.0, alpha=0.8)
    ax.text(0.658, 83.5, "scTM ≥ 0.65\ncrossover", fontsize=7.6, color="#444444", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#DDDDDD", alpha=0.88))
    ax.set_xlabel("Self-consistency TM-score threshold (scTM ≥ τ)")
    ax.set_ylabel("Designability (% with pLDDT ≥ 70 & scTM ≥ τ)")
    ax.set_title("Designability vs. scTM Threshold (40–590 aa)")
    ax.set_xlim(0.49, 0.91)
    ax.set_ylim(-2, 88)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", ncol=1)
    add_panel_label(ax, "D")

    # --- Panel E: Diversity on Designable Backbones (Single-linkage cluster ratio) ---
    ax = axes[0, 1]
    for m in ORDER_ALL:
        sub = df_div[df_div["model"] == m].sort_values("tm_threshold")
        if sub.empty:
            continue
        st = STYLE[m]
        ax.plot(sub["tm_threshold"], sub["div_single"],
                color=st["color"], ls=st["ls"], marker=st["marker"],
                lw=st["lw"], zorder=st["z"], label=st["name"])
    ax.set_xlabel("Pairwise TM-score clustering threshold")
    ax.set_ylabel("Structural diversity (unique clusters / N)")
    ax.set_title("Structural Diversity Across TM Thresholds (n=240/model)")
    ax.set_xlim(0.49, 0.91)
    ax.set_ylim(0.25, 1.03)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    add_panel_label(ax, "E")

    # --- Panel F: Length-stratified Designability (40-590 aa) ---
    ax = axes[1, 0]
    for m in ORDER_MAIN:
        sub = df_len[df_len["model"] == m].sort_values("len_key")
        if sub.empty:
            continue
        st = STYLE[m]
        ax.plot(sub["len_key"], sub["success_rate"] * 100.0,
                color=st["color"], ls=st["ls"], marker=st["marker"],
                lw=st["lw"], zorder=st["z"], label=st["name"])
    ax.axvspan(480, 605, color="#009E73", alpha=0.06)
    ax.text(542, 95, "Long-chain\nregime", fontsize=7.5, color="#006B4E", ha="center", va="top")
    ax.set_xlabel("Designed backbone length (residues)")
    ax.set_ylabel("Designability (% with pLDDT ≥ 70 & scTM ≥ 0.5)")
    ax.set_title("Length-Stratified Unconditional Designability")
    ax.set_xticks(range(40, 600, 50))
    ax.set_xlim(25, 605)
    ax.set_ylim(-3, 106)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", ncol=2)
    add_panel_label(ax, "F")

    # --- Panel G: Fold Novelty against CATH-S40 vs Query Coverage (Matched n=240) ---
    ax = axes[1, 1]
    for m in ORDER_MAIN:
        sub = df_nov[df_nov["Model"] == m].sort_values("qcov_min")
        if sub.empty:
            continue
        st = STYLE[m]
        ax.plot(sub["qcov_min"] * 100.0, sub["Novel_Ratio"] * 100.0,
                color=st["color"], ls=st["ls"], marker=st["marker"],
                lw=st["lw"], zorder=st["z"], label=st["name"])
    ax.set_xlabel("Foldseek minimum query coverage cutoff (%)")
    ax.set_ylabel("Novel fold rate among designable samples (%)")
    ax.set_title("Structural Novelty vs. CATH-S40 (Matched n=240)")
    ax.set_xlim(38, 77)
    ax.set_ylim(3, 41)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", ncol=2)
    add_panel_label(ax, "G")

    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"Fig2_DEFG_unconditional_benchmarks.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


if __name__ == "__main__":
    main()
