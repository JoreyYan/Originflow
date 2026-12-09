#!/usr/bin/env python3
"""Plot publication-grade Supplementary Figure for 17-Motif Full-Scaffold Refold Consistency.

Addresses Reviewer 1 Major Comment #2:
- Panel A: Per-task success rates across all 17 benchmark motifs comparing:
    1) Standard motif criterion (pLDDT > 70 & motif Cα RMSD < 1.0 Å)
    2) Joint motif + full-scaffold consistency (scTM ≥ 0.50)
    3) Strict joint motif + full-scaffold consistency (scRMSD ≤ 2.0 Å)
- Panel B: Distribution of full-scaffold scTM among motif-passing designs per task,
  demonstrating that generated scaffolds are faithfully recovered alongside the constrained motif.
Outputs figures_revised/SI_Fig_motif17_scaffold_consistency.{png,pdf}.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "motif17_full_rerun")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def short_task_name(t: str) -> str:
    return t.replace("_MED", "").replace("_LONG", "").replace("_60", "")


def main():
    sum_df = pd.read_csv(os.path.join(DATA_DIR, "motif17_full_summary_with_scaffold_sc.csv"))
    all_df = pd.read_csv(os.path.join(DATA_DIR, "motif17_all_1700_designs.csv"))
    sum_df = sum_df.sort_values(["Success_Motif_Pct", "Success_Motif_and_scTM05_Pct"], ascending=[False, False]).reset_index(drop=True)

    fig, (axA, axB) = plt.subplots(2, 1, figsize=(12.4, 7.8), dpi=300, gridspec_kw={"height_ratios": [1.15, 1.0]})
    plt.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.09, hspace=0.36)

    x = np.arange(len(sum_df))
    w = 0.27
    labels = [f"{short_task_name(r['Task'])}\n(n={int(r['N_samples'])})" for _, r in sum_df.iterrows()]

    n_std = int((sum_df["Success_Motif_Count"] > 0).sum())
    n_tm = int((sum_df["Success_Motif_and_scTM05_Count"] > 0).sum())
    n_rmsd = int((sum_df["Success_Motif_and_scRMSD2_Count"] > 0).sum())

    b1 = axA.bar(x - w, sum_df["Success_Motif_Pct"], width=w, color="#009E73", edgecolor="white", lw=0.4,
                 label=f"Motif standard: pLDDT > 70 & motif Cα RMSD < 1.0 Å ({n_std}/17 solved)")
    b2 = axA.bar(x,     sum_df["Success_Motif_and_scTM05_Pct"], width=w, color="#0072B2", edgecolor="white", lw=0.4,
                 label=f"Joint motif + full-scaffold scTM ≥ 0.50 ({n_tm}/17 solved)")
    b3 = axA.bar(x + w, sum_df["Success_Motif_and_scRMSD2_Pct"], width=w, color="#D55E00", edgecolor="white", lw=0.4,
                 label=f"Strict joint motif + full-scaffold scRMSD ≤ 2.0 Å ({n_rmsd}/17 solved)")

    for rect, val in zip(b1, sum_df["Success_Motif_Pct"]):
        if val > 0:
            axA.text(rect.get_x() + rect.get_width() / 2.0, val + 1.5, f"{val:.0f}%",
                     ha="center", va="bottom", fontsize=6.8, color="#005A40", fontweight="bold")

    axA.set_xticks(x)
    axA.set_xticklabels(labels, fontsize=7.6, fontweight="bold")
    axA.set_ylabel("Success rate (%)")
    axA.set_title("A. Independent 17-Motif Reproduction: Motif Preservation vs. Full-Scaffold Self-Consistency")
    axA.set_ylim(0, 114)
    axA.set_xlim(-0.6, len(sum_df) - 0.4)
    axA.grid(axis="y", alpha=0.25, lw=0.6)
    axA.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    # Panel B: Full-scaffold scTM distribution on motif-passing designs per task
    rng = np.random.default_rng(42)
    axB.axhline(0.50, color="#666666", ls="--", lw=1.0, alpha=0.8, label="Same-fold threshold (scTM = 0.50)")
    axB.axhline(0.80, color="#0072B2", ls=":", lw=1.0, alpha=0.7, label="High-fidelity threshold (scTM = 0.80)")

    for i, row in sum_df.iterrows():
        t = row["Task"]
        sub = all_df[(all_df["Task"] == t) & (all_df["Pass_Motif_Standard"] == True)]["Scaffold_scTM"].dropna().to_numpy()
        if len(sub) == 0:
            axB.text(i, 0.25, "n=0", ha="center", va="center", fontsize=7.0, color="#888888")
            continue
        jitter = rng.uniform(-0.18, 0.18, size=len(sub))
        axB.scatter(np.full(len(sub), i) + jitter, sub, s=14, alpha=0.55, color="#0072B2", edgecolors="none", zorder=3)
        mu = float(np.mean(sub))
        axB.hlines(mu, i - 0.28, i + 0.28, color="#D55E00", lw=2.2, zorder=5,
                   label="Mean full-scaffold scTM (on successes)" if i == 0 else None)
        axB.text(i, min(1.02, max(sub) + 0.03), f"{mu:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#A84300")

    axB.set_xticks(x)
    axB.set_xticklabels([short_task_name(t) for t in sum_df["Task"]], fontsize=8.0, fontweight="bold")
    axB.set_ylabel("Full-scaffold self-consistency TM-score (scTM)")
    axB.set_title("B. Full-Scaffold Refold Agreement (scTM) Among Motif-Passing Designs")
    axB.set_ylim(0.15, 1.09)
    axB.set_xlim(-0.6, len(sum_df) - 0.4)
    axB.grid(axis="y", alpha=0.25, lw=0.6)
    axB.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    fig.suptitle("Supplementary Figure: Complete 17-Motif Benchmark Audit (Motif-Fixed ProteinMPNN + ESMFold v1, Paired Per-Sequence Evaluation)",
                 fontsize=10.8, fontweight="bold", y=0.975)
    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"SI_Fig_motif17_scaffold_consistency.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


if __name__ == "__main__":
    main()
