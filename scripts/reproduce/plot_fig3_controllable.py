#!/usr/bin/env python3
"""Redraw publication-grade Fig. 3 (17-Motif Scaffolding & Joint Motif+SS Conditioning).

Fixes:
- Label typo 'Proflow' -> 'OriginFlow' (Reviewer 2 Comment 2(2))
- PDB ID typo '6ezx' -> '6EXZ'
- Reports exact Motif+SS denominators (300, 600, 200, 500; 100 per SS specification)
  and corrected 1MM9 rate (2/200 = 1.0%, previously misstated as 2.0%; Reviewer 1 Major #2).
Outputs vector PDF + 300 DPI PNG to figures_revised/Fig3_motif_and_motifss.{pdf,png}.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MOTIF_DIR = os.path.join(REPO_ROOT, "data_release", "motif_and_ss")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    df_m17 = pd.read_csv(os.path.join(MOTIF_DIR, "motif_17_summary.csv"))
    df_m17["case"] = df_m17["case"].str.upper().replace({"6EZX": "6EXZ"})
    df_m17 = df_m17.sort_values(["OriginFlow", "RFdiffusion", "EvoDiff"], ascending=[False, False, False]).reset_index(drop=True)

    df_mss = pd.read_csv(os.path.join(MOTIF_DIR, "motif_ss_all_designs_summary.csv"))
    df_mss["domain"] = df_mss["domain"].str.upper()

    fig = plt.figure(figsize=(12.2, 8.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.0, 1.15],
                           hspace=0.36, wspace=0.28, left=0.07, right=0.98, top=0.93, bottom=0.08)

    # --- Panel A (top full width): 17-Motif Benchmark ---
    axA = fig.add_subplot(gs[0, :])
    x = np.arange(len(df_m17))
    w = 0.26
    c_ori = "#009E73"
    c_rfd = "#4D4D4D"
    c_evo = "#E69F00"

    n_ori = int((df_m17["OriginFlow"] > 0).sum())
    n_rfd = int((df_m17["RFdiffusion"] > 0).sum())
    n_evo = int((df_m17["EvoDiff"] > 0).sum())

    b1 = axA.bar(x - w, df_m17["OriginFlow"], width=w, color=c_ori, edgecolor="white", lw=0.5,
                 label=f"OriginFlow ({n_ori}/17 solved; mean {df_m17['OriginFlow'].mean():.1f}%)")
    b2 = axA.bar(x,     df_m17["RFdiffusion"], width=w, color=c_rfd, edgecolor="white", lw=0.5,
                 label=f"RFdiffusion ({n_rfd}/17 solved; mean {df_m17['RFdiffusion'].mean():.1f}%)")
    b3 = axA.bar(x + w, df_m17["EvoDiff"], width=w, color=c_evo, edgecolor="white", lw=0.5,
                 label=f"EvoDiff ({n_evo}/17 solved; mean {df_m17['EvoDiff'].mean():.1f}%)")

    # Annotate OriginFlow values on top of bars
    for rect, val in zip(b1, df_m17["OriginFlow"]):
        axA.text(rect.get_x() + rect.get_width() / 2.0, val + 1.4, f"{int(val)}",
                 ha="center", va="bottom", fontsize=7.2, color="#006B4E", fontweight="bold")

    axA.set_xticks(x)
    axA.set_xticklabels(df_m17["case"], rotation=0, fontweight="bold")
    axA.set_ylabel("Successful designs per 100 samples (%)")
    axA.set_title("Functional-Motif Scaffolding Across 17 Benchmark Targets (Motif RMSD < 1.0 Å & pLDDT > 70)")
    axA.set_ylim(0, 112)
    axA.set_xlim(-0.6, len(df_m17) - 0.4)
    axA.grid(axis="y", alpha=0.25, lw=0.6)
    axA.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", ncol=3)
    axA.text(-0.055, 1.09, "A", transform=axA.transAxes, fontsize=13, fontweight="bold", va="top")

    # --- Panel B (bottom-left): Joint Motif+SS Aggregated & Per-Condition Success ---
    axB = fig.add_subplot(gs[1, 0])
    dom_order = ["1CLL", "1YCR", "1MM9", "1FNA"]
    dom_labels = []
    rate_lt2 = []
    rate_lt1 = []
    per_cond_pts = []
    counts_txt = []

    for d in dom_order:
        sub = df_mss[df_mss["domain"] == d]
        n_tot = len(sub)
        n_cond = sub["folder"].nunique()
        c2 = int(((sub["plddt"] > 70) & (sub["rmsd"] < 2.0)).sum())
        c1 = int(((sub["plddt"] > 70) & (sub["rmsd"] < 1.0)).sum())
        rate_lt2.append(100.0 * c2 / n_tot)
        rate_lt1.append(100.0 * c1 / n_tot)
        dom_labels.append(f"{d}\n({n_cond} SS specs,\nn={n_tot})")
        counts_txt.append(f"{c2}/{n_tot}\n({100.0*c2/n_tot:.1f}%)")
        # Per-condition rates (each n=100)
        cond_rates = []
        for _, g in sub.groupby("folder"):
            cond_rates.append(100.0 * ((g["plddt"] > 70) & (g["rmsd"] < 2.0)).mean())
        per_cond_pts.append(cond_rates)

    xb = np.arange(len(dom_order))
    wb = 0.34
    axB.bar(xb - wb / 2, rate_lt2, width=wb, color="#009E73", alpha=0.88, edgecolor="white",
            label="pLDDT > 70 & RMSD < 2.0 Å")
    axB.bar(xb + wb / 2, rate_lt1, width=wb, color="#0072B2", alpha=0.88, edgecolor="white",
            label="pLDDT > 70 & RMSD < 1.0 Å")

    # Overlay individual SS-condition replicates (n=100 each)
    rng = np.random.default_rng(42)
    for i, pts in enumerate(per_cond_pts):
        jitter = rng.uniform(-0.08, 0.08, size=len(pts))
        axB.scatter(np.full(len(pts), xb[i] - wb / 2) + jitter, pts,
                    color="#111111", s=20, alpha=0.75, zorder=5,
                    label="Individual SS spec (n=100)" if i == 0 else None)
        axB.text(xb[i] - wb / 2, max(rate_lt2[i], max(pts) if pts else 0) + 1.0,
                 counts_txt[i], ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#005A40")

    axB.set_xticks(xb)
    axB.set_xticklabels(dom_labels)
    axB.set_ylabel("Success rate (%)")
    axB.set_title("Joint Motif + SS Conditioning (Exact Denominators)")
    axB.set_ylim(0, 29)
    axB.grid(axis="y", alpha=0.25, lw=0.6)
    axB.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.6)
    axB.text(-0.14, 1.09, "B", transform=axB.transAxes, fontsize=13, fontweight="bold", va="top")

    # --- Panel C (bottom-right): Joint Motif+SS RMSD vs pLDDT Distribution ---
    axC = fig.add_subplot(gs[1, 1])
    dom_colors = {"1CLL": "#009E73", "1YCR": "#0072B2", "1MM9": "#E69F00", "1FNA": "#CC79A7"}
    axC.axvspan(0, 2.0, ymin=(70 - 20) / (102 - 20), ymax=1.0, color="#009E73", alpha=0.09, zorder=0)
    axC.axvline(2.0, color="#009E73", ls="--", lw=1.0, alpha=0.8)
    axC.axvline(1.0, color="#0072B2", ls=":", lw=1.0, alpha=0.8)
    axC.axhline(70.0, color="#444444", ls="--", lw=1.0, alpha=0.8)

    for d in ["1FNA", "1MM9", "1YCR", "1CLL"]:
        sub = df_mss[df_mss["domain"] == d]
        rmsd_clip = np.clip(sub["rmsd"].to_numpy(), 0, 8.0)
        axC.scatter(rmsd_clip, sub["plddt"], s=11, alpha=0.45, color=dom_colors[d],
                    edgecolors="none", label=f"{d} (n={len(sub)})")

    axC.text(0.12, 97.5, "Success zone\n(pLDDT > 70, RMSD < 2 Å)", fontsize=7.6, color="#005A40",
             fontweight="bold", va="top")
    axC.set_xlabel("Motif backbone RMSD (Å, clipped at 8 Å)")
    axC.set_ylabel("ESMFold pLDDT")
    axC.set_title("Per-Design Motif RMSD vs. pLDDT Across All 1,600 Samples")
    axC.set_xlim(0, 8.2)
    axC.set_ylim(20, 102)
    axC.grid(True, alpha=0.22, lw=0.6)
    axC.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", markerscale=1.6)
    axC.text(-0.12, 1.09, "C", transform=axC.transAxes, fontsize=13, fontweight="bold", va="top")

    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"Fig3_motif_and_motifss.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


if __name__ == "__main__":
    main()
