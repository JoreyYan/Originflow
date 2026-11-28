#!/usr/bin/env python3
"""Redraw publication-grade Fig. 5D-F + SI Thermal Melt (all 19) + SI SPR Sensorgrams.

Addresses:
- Reviewer 2 Minor / Fig. 5D typo: 'SARC-CoV-2 RBD' -> 'SARS-CoV-2 RBD'
- Reviewer 1 Major #5: Rigorous Tm curves with 4-parameter logistic fits + 95% CI ONLY
  for bounded transitions (7RBY-75, 7RBY-94, 7RBY-40), explicitly separating incomplete
  high-T transitions (>85-90 C), thermally stable alpha-helices (>90 C), and beta-sheet
  constructs (Not detected at 222 nm), with verified ramp rate (1 C/min).
- Reviewer 1 Major #4: Releases clean multi-concentration SPR sensorgrams for top
  binders across all 3 targets alongside apparent steady-state KD summary.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WET_DIR = os.path.join(REPO_ROOT, "data_release", "wetlab")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def parse_chirascan_cd(path: str):
    lines = open(path, errors="ignore").readlines()
    start = None
    # Match the FIRST Data -> Wavelength -> CircularDichroism block (not the trailing Temperature block!)
    for i in range(len(lines) - 2):
        if lines[i].strip().startswith("Wavelength") and lines[i + 1].strip().startswith("CircularDichroism"):
            start = i + 2
            break
    if start is None:
        return None
    rows = []
    for ln in lines[start:]:
        parts = [p.strip() for p in ln.split(",") if p.strip() != ""]
        if len(parts) >= 2 and is_float(parts[0]) and is_float(parts[1]):
            rows.append((float(parts[0]), float(parts[1])))
        elif rows:
            break
    return pd.DataFrame(rows, columns=["Wavelength", "CD"]).sort_values("Wavelength")


def parse_chirascan_tm(path: str):
    lines = open(path, errors="ignore").readlines()
    idx = None
    for i in range(len(lines) - 2):
        if lines[i].strip().startswith("CircularDichroism") and lines[i + 1].strip().startswith("Temperature"):
            idx = i + 3
            break
    if idx is None:
        return None
    rows = []
    for ln in lines[idx:]:
        parts = [p.strip() for p in ln.split(",") if p.strip() != ""]
        nums = [p for p in parts if is_float(p)]
        if len(nums) >= 2:
            rows.append((float(nums[0]), float(nums[1])))
        elif rows:
            break
    return pd.DataFrame(rows, columns=["T", "CD"]).sort_values("T")


def logistic_4p(T, y_low, y_high, Tm, k):
    z = np.clip((Tm - T) / np.maximum(k, 1e-3), -60.0, 60.0)
    return y_low + (y_high - y_low) / (1.0 + np.exp(z))


def plot_main_fig5(tm_df: pd.DataFrame, kd_df: pd.DataFrame):
    fig = plt.figure(figsize=(12.6, 8.6), dpi=300)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.28,
                           left=0.06, right=0.98, top=0.92, bottom=0.09)

    # --- Top row (Panel D1-D3): Far-UV CD Spectra by Target ---
    cd_groups = [
        ("PD-L1 (5O45)", ["5O45-18.csv", "5O45-28.csv", "5O45-50.csv"], ["#0072B2", "#009E73", "#D55E00"]),
        ("SARS-CoV-2 RBD (7RBY)", ["7RBY-34.csv", "7RBY-40.csv", "7RBY-75.csv", "7RBY-81.csv", "7RBY-94.csv"],
         ["#0072B2", "#CC79A7", "#D55E00", "#009E73", "#E69F00"]),
        ("VEGF-A (1BJ1; representative α & β)", ["ve1.csv", "ve4.csv", "ve9.csv", "ve12.csv", "ve3.csv", "ve5.csv", "ve8.csv"],
         ["#0072B2", "#009E73", "#56B4E9", "#1B9E77", "#CC79A7", "#E69F00", "#888888"]),
    ]

    for idx, (title, files, colors) in enumerate(cd_groups):
        ax = fig.add_subplot(gs[0, idx])
        ax.axhline(0, color="#AAAAAA", lw=0.7, ls="--")
        for fn, col in zip(files, colors):
            p = os.path.join(WET_DIR, "cd_raw", fn)
            if not os.path.exists(p):
                continue
            d = parse_chirascan_cd(p)
            d = d[(d["Wavelength"] >= 200) & (d["Wavelength"] <= 260)]
            lbl = os.path.splitext(fn)[0].upper()
            ls = "--" if lbl in {"7RBY-40", "VE3", "VE5", "VE8"} else "-"
            ax.plot(d["Wavelength"], d["CD"], color=col, lw=1.6, ls=ls, label=lbl)
        ax.set_title(title)
        ax.set_xlabel("Wavelength (nm)")
        if idx == 0:
            ax.set_ylabel("Circular dichroism (mdeg)")
            ax.text(-0.18, 1.11, "D", transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
        ax.set_xlim(200, 260)
        ax.grid(True, alpha=0.22, lw=0.6)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", ncol=2 if len(files) > 4 else 1)

    # --- Bottom-left (Panel E): Representative Thermal Melt Curves (Bounded vs Incomplete) ---
    axE = fig.add_subplot(gs[1, 0:2])
    rep_specs = [
        ("7r75tm.csv", "7RBY-75 (Tm = 64.7 ± 0.1 °C, bounded)", "#D55E00", True),
        ("7r94tm.csv", "7RBY-94 (Tm = 73.8 ± 1.3 °C, bounded)", "#E69F00", True),
        ("7r40tm.csv", "7RBY-40 (Tm = 81.3 ± 0.6 °C, bounded)", "#CC79A7", True),
        ("5o28tm.csv", "5O45-28 (>85–90 °C, incomplete onset)", "#009E73", False),
        ("5o50tm.csv", "5O45-50 (>90 °C, stable α-helix)", "#0072B2", False),
        ("ve12tm.csv", "VE12 (>85–90 °C, incomplete onset)", "#4D4D4D", False),
    ]
    for fn, lbl, col, do_fit in rep_specs:
        d = parse_chirascan_tm(os.path.join(WET_DIR, "tm_raw", fn))
        T, Y = d["T"].to_numpy(), d["CD"].to_numpy()
        # Normalize relative to 20-25 C baseline so curves share clean visual scale (delta CD from 20 C)
        y0 = np.median(Y[T <= 25.0])
        Yn = Y - y0
        axE.plot(T, Yn, color=col, lw=1.2 if do_fit else 1.7, alpha=0.45 if do_fit else 0.9,
                 ls="-" if do_fit else "--", label=None if do_fit else lbl)
        if do_fit:
            popt, pcov = curve_fit(logistic_4p, T, Yn, p0=[0.0, np.median(Yn[T >= 85]), 70.0, 5.0],
                                   bounds=([-20, -20, 20, 0.5], [20, 20, 120, 30]), maxfev=30000)
            Tgrid = np.linspace(20, 90, 200)
            yfit = logistic_4p(Tgrid, *popt)
            axE.plot(Tgrid, yfit, color=col, lw=2.2, label=lbl)
            axE.axvline(popt[2], color=col, ls=":", lw=1.0, alpha=0.7)

    axE.set_xlabel("Temperature (°C; ramp rate 1 °C min⁻¹)")
    axE.set_ylabel("ΔCD at 222 nm relative to 20 °C (mdeg)")
    axE.set_title("Thermal Denaturation Profiles: Bounded Cooperative Fits vs. High-Stability Constructs")
    axE.set_xlim(20, 91)
    axE.grid(True, alpha=0.22, lw=0.6)
    axE.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#DDDDDD", fontsize=7.6)
    axE.text(-0.09, 1.09, "E", transform=axE.transAxes, fontsize=13, fontweight="bold", va="top")

    # --- Bottom-right (Panel F): SPR Apparent Steady-State KD Summary ---
    axF = fig.add_subplot(gs[1, 2])
    kd = kd_df.copy()
    def get_target(c):
        if c.startswith("5O45"): return "PD-L1"
        if c.startswith("7RBY"): return "SARS-CoV-2 RBD"
        return "VEGF-A"
    kd["Target"] = kd["Construct"].map(get_target)
    target_order = {"PD-L1": 0, "SARS-CoV-2 RBD": 1, "VEGF-A": 2}
    kd["tord"] = kd["Target"].map(target_order)
    kd = kd.sort_values(["tord", "KD_final (µM)"]).reset_index(drop=True)

    t_colors = {"PD-L1": "#009E73", "SARS-CoV-2 RBD": "#0072B2", "VEGF-A": "#D55E00"}
    y_pos = np.arange(len(kd))
    for i, r in kd.iterrows():
        col = t_colors[r["Target"]]
        mk = "o" if "10" in str(r["Chosen_regime"]) else "s"
        axF.hlines(i, 1.0, r["KD_final (µM)"], color=col, alpha=0.45, lw=1.4)
        axF.scatter(r["KD_final (µM)"], i, color=col, marker=mk, s=36, zorder=4, edgecolor="white", lw=0.4)

    # Legend proxies
    for tname, col in t_colors.items():
        axF.scatter([], [], color=col, marker="o", s=34, label=tname)
    axF.scatter([], [], color="#555555", marker="o", s=30, label="≤10 µM fit")
    axF.scatter([], [], color="#555555", marker="s", s=30, label="≤50 µM fit")

    axF.set_xscale("log")
    axF.axvline(10.0, color="#666666", ls=":", lw=0.9, alpha=0.7)
    axF.set_yticks(y_pos)
    axF.set_yticklabels(kd["Construct"], fontsize=7.5)
    axF.invert_yaxis()
    axF.set_xlabel(r"Apparent steady-state $K_\mathrm{D}$ (µM, log scale)")
    axF.set_title("SPR Apparent Affinity (19 Constructs)")
    max_kd = float(kd["KD_final (µM)"].max())
    axF.set_xlim(2.5, max(400.0, max_kd * 1.45))
    axF.grid(axis="x", alpha=0.25, lw=0.6)
    axF.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=6.6)
    axF.text(-0.20, 1.09, "F", transform=axF.transAxes, fontsize=13, fontweight="bold", va="top")

    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"Fig5_DEF_biophysical_validation.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


def plot_si_all19_tm(tm_df: pd.DataFrame):
    cls_colors = {
        "Bounded cooperative Tm": "#D55E00",
        "Incomplete high-T transition (>85-90 C)": "#009E73",
        "Thermally stable alpha-helix (no unfolding <=90 C)": "#0072B2",
        "Not detected at 222 nm (beta-sheet)": "#888888",
    }
    # Sort logically: PD-L1, RBD, VEGF
    def sort_key(c):
        if c.startswith("5O45"): return (0, int(c.split("-")[1]))
        if c.startswith("7RBY"): return (1, int(c.split("-")[1]))
        return (2, int(c.replace("VE", "")))
    df = tm_df.copy()
    df["_k"] = df["Construct"].map(sort_key)
    df = df.sort_values("_k").reset_index(drop=True)

    fig, axes = plt.subplots(4, 5, figsize=(14.5, 10.5), dpi=300)
    axes_flat = axes.flatten()
    for i, row in df.iterrows():
        ax = axes_flat[i]
        d = parse_chirascan_tm(os.path.join(WET_DIR, "tm_raw", row["Raw_File"]))
        T, Y = d["T"].to_numpy(), d["CD"].to_numpy()
        cls = row["Classification"]
        col = cls_colors.get(cls, "#333333")

        ax.plot(T, Y, color=col, lw=1.1, alpha=0.65)
        if cls == "Bounded cooperative Tm":
            popt, pcov = curve_fit(logistic_4p, T, Y,
                                   p0=[row["CD_20_25C_mdeg"], row["CD_85_90C_mdeg"], row["Fitted_Tm_C"], row["Transition_Width_k_C"]],
                                   bounds=([-100, -100, 10, 0.5], [100, 100, 150, 40]), maxfev=30000)
            Tgrid = np.linspace(20, 90, 200)
            yfit = logistic_4p(Tgrid, *popt)
            ax.plot(Tgrid, yfit, color="#111111", lw=1.6)
            ci_lo, ci_hi = row["Tm_CI95_low_C"], row["Tm_CI95_high_C"]
            ax.axvspan(ci_lo, ci_hi, color=col, alpha=0.22)
            ax.axvline(row["Fitted_Tm_C"], color="#111111", ls=":", lw=1.0)
            note = f"Tm={row['Fitted_Tm_C']:.1f}±{1.96*row['Tm_SE_C']:.1f}°C\nR²={row['R2_Logistic']:.3f}"
        elif cls.startswith("Incomplete"):
            note = f">85–90 °C (incomplete)\nRetained@90°C: {row['Pct_CD_Retained_at_90C']:.0f}%"
        elif cls.startswith("Thermally stable"):
            note = f">90 °C (stable α)\nRetained@90°C: {row['Pct_CD_Retained_at_90C']:.0f}%"
        else:
            note = f"Not detected (β-sheet)\nΔCD={row['Delta_CD_mdeg']:.2f} mdeg"

        ax.set_title(f"{row['Construct']} ({row['SS_Class']})", fontsize=8.8, color=col, fontweight="bold")
        ax.text(0.04, 0.94, note, transform=ax.transAxes, fontsize=6.8, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#DDDDDD", alpha=0.88))
        ax.set_xlim(20, 90)
        ax.grid(True, alpha=0.2, lw=0.5)
        if i >= 15:
            ax.set_xlabel("T (°C)", fontsize=7.8)
        if i % 5 == 0:
            ax.set_ylabel("CD 222 nm (mdeg)", fontsize=7.8)

    # Legend in unused 20th subplot
    axL = axes_flat[19]
    axL.axis("off")
    for cls, col in cls_colors.items():
        axL.plot([], [], color=col, lw=3.0, label=cls)
    axL.legend(loc="center", frameon=True, edgecolor="#CCCCCC", fontsize=7.8, title="Rigorous Tm Classification\n(1 °C/min, 20–90 °C)", title_fontsize=8.3)

    fig.suptitle("Supplementary Figure: Complete Thermal Denaturation Audit Across All 19 Soluble Binder Constructs", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"SI_Fig_Tm_all19_rigorous.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


def plot_si_spr_sensorgrams(kd_df: pd.DataFrame):
    xlsx_path = os.path.join(WET_DIR, "spr_raw", "SPR_all_sensorgrams_raw.xlsx")
    xl = pd.ExcelFile(xlsx_path)

    # Top 9 representative constructs (3 per target)
    panels = [
        ("28",             "5O45-28 (PD-L1)"),
        ("50",             "5O45-50 (PD-L1)"),
        ("18",             "5O45-18 (PD-L1)"),
        ("20250311 7R-34", "7RBY-34 (SARS-CoV-2 RBD)"),
        ("7R-40",          "7RBY-40 (SARS-CoV-2 RBD)"),
        ("7R-75",          "7RBY-75 (SARS-CoV-2 RBD)"),
        ("VE1",            "VE1 (VEGF-A)"),
        ("VE5",            "VE5 (VEGF-A)"),
        ("VE4",            "VE4 (VEGF-A)"),
    ]
    kd_map = dict(zip(kd_df["Construct"], kd_df["KD_final (µM)"]))

    fig, axes = plt.subplots(3, 3, figsize=(12.6, 9.2), dpi=300)
    cmap = plt.cm.viridis(np.linspace(0.15, 0.92, 8))

    for ax, (sheet, title) in zip(axes.flatten(), panels):
        df = xl.parse(sheet)
        cols = list(df.columns)
        # Extract (X, Y, conc) pairs cleanly
        traces = []
        last_x = None
        for c in cols:
            cs = str(c)
            if cs.endswith("_X"):
                last_x = pd.to_numeric(df[c], errors="coerce")
            elif cs.endswith("_Y"):
                y = pd.to_numeric(df[c], errors="coerce")
                m = re.search(r"([0-9.]+)\s*(?:uM|µM|μM|礛|nM)", cs, flags=re.I)
                conc = float(m.group(1)) if m else np.nan
                if last_x is not None:
                    traces.append((conc, last_x, y))
        traces = sorted([t for t in traces if np.isfinite(t[0])], key=lambda t: t[0])
        seen_labels = set()
        y_body = []
        for k, (conc, x, y) in enumerate(traces):
            col = cmap[int(k * (len(cmap) - 1) / max(len(traces) - 1, 1))]
            mask = x.notna() & y.notna() & (x >= -15) & (x <= 220)
            xm, ym = x[mask], y[mask]
            # Collect clean association/dissociation body (excluding injection spikes at t~0 and t~120)
            body = ym[((xm >= 4) & (xm <= 116)) | ((xm >= 124) & (xm <= 215))]
            if len(body) > 0:
                y_body.append(body.to_numpy())
            lbl = f"{conc:g} µM"
            if lbl in seen_labels:
                lbl = None
            else:
                seen_labels.add(lbl)
            ax.plot(xm, ym, color=col, lw=1.15, label=lbl)

        if y_body:
            all_y = np.concatenate(y_body)
            lo = min(0.0, float(np.percentile(all_y, 1)))
            hi = float(np.percentile(all_y, 99.5))
            span = max(hi - lo, 10.0)
            ax.set_ylim(lo - 0.08 * span, hi + 0.36 * span)

        cname = title.split(" ")[0]
        kd_val = kd_map.get(cname, np.nan)
        ax.set_title(rf"{title}" + "\n" + rf"Apparent $K_\mathrm{{D}} \approx {kd_val:.1f}$ µM", fontsize=8.8)
        ax.axvline(0, color="#999999", ls=":", lw=0.7)
        ax.set_xlabel("Time (s)", fontsize=8.0)
        ax.set_ylabel("Response (RU)", fontsize=8.0)
        ax.grid(True, alpha=0.22, lw=0.5)
        ax.legend(loc="upper right", frameon=True, framealpha=0.90, edgecolor="#DDDDDD", fontsize=6.3, ncol=3)

    fig.suptitle("Supplementary Figure: Multi-Concentration SPR Sensorgrams Across All Three Targets\n(Reference-subtracted experimental traces; raw Fc1 blank channel not archived)", fontsize=10.8, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"SI_Fig_SPR_sensorgrams_representative.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)


def main():
    tm_df = pd.read_csv(os.path.join(WET_DIR, "tm_rigorous_analysis.csv"))
    kd_df = pd.read_csv(os.path.join(WET_DIR, "spr_raw", "SPR_KD_final_by_construct.csv"))
    plot_main_fig5(tm_df, kd_df)
    plot_si_all19_tm(tm_df)
    plot_si_spr_sensorgrams(kd_df)


if __name__ == "__main__":
    main()
