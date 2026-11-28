#!/usr/bin/env python3
"""Export all 19 soluble constructs' SPR sensorgrams from Excel to clean UTF-8 CSVs
and plot a complete 4x5 Supplementary Figure (SI_Fig_SPR_all19_sensorgrams.{png,pdf}).

Addresses Reviewer 1 Major Comments #4 & #6:
- Fixes garbled encoding ('礛' -> 'uM') from instrument Excel exports.
- Exports one clean CSV per construct under data_release/wetlab/spr_raw/sensorgrams_csv/.
- Generates a complete 19-panel publication-grade SI figure showing all multi-concentration
  traces with spike-clipped y-axes and apparent KD annotations.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPR_DIR = os.path.join(REPO_ROOT, "data_release", "wetlab", "spr_raw")
CSV_OUT_DIR = os.path.join(SPR_DIR, "sensorgrams_csv")
FIG_DIR = os.path.join(REPO_ROOT, "figures_revised")
os.makedirs(CSV_OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 5.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Canonical ordering: PD-L1 (3), SARS-CoV-2 RBD (5), VEGF-A (11)
SHEET_MAP = [
    ("18",             "5O45-18", "PD-L1"),
    ("28",             "5O45-28", "PD-L1"),
    ("50",             "5O45-50", "PD-L1"),
    ("20250311 7R-34", "7RBY-34", "SARS-CoV-2 RBD"),
    ("7R-40",          "7RBY-40", "SARS-CoV-2 RBD"),
    ("7R-75",          "7RBY-75", "SARS-CoV-2 RBD"),
    ("7R-81",          "7RBY-81", "SARS-CoV-2 RBD"),
    ("7R-94",          "7RBY-94", "SARS-CoV-2 RBD"),
    ("VE1",            "VE1",     "VEGF-A"),
    ("VE3",            "VE3",     "VEGF-A"),
    ("VE4",            "VE4",     "VEGF-A"),
    ("VE5",            "VE5",     "VEGF-A"),
    ("VE6",            "VE6",     "VEGF-A"),
    ("VE7",            "VE7",     "VEGF-A"),
    ("VE8",            "VE8",     "VEGF-A"),
    ("VE9",            "VE9",     "VEGF-A"),
    ("VE10",           "VE10",    "VEGF-A"),
    ("VE11",           "VE11",    "VEGF-A"),
    ("VE12",           "VE12",    "VEGF-A"),
]


def parse_sheet_traces(df: pd.DataFrame):
    traces = []
    last_x = None
    for c in df.columns:
        cs = str(c)
        if cs.endswith("_X"):
            last_x = pd.to_numeric(df[c], errors="coerce")
        elif cs.endswith("_Y"):
            y = pd.to_numeric(df[c], errors="coerce")
            m = re.search(r"([0-9.]+)\s*(?:uM|µM|μM|礛|nM)", cs, flags=re.I)
            conc = float(m.group(1)) if m else np.nan
            if last_x is not None and np.isfinite(conc):
                traces.append((conc, last_x, y))
    traces.sort(key=lambda t: t[0])
    return traces


def export_clean_csv(construct: str, traces):
    cols = {}
    seen = {}
    for conc, x, y in traces:
        tag = f"{conc:g}uM"
        seen[tag] = seen.get(tag, 0) + 1
        suffix = f"_rep{seen[tag]}" if seen[tag] > 1 else ""
        cols[f"time_s_{tag}{suffix}"] = x.reset_index(drop=True)
        cols[f"response_RU_{tag}{suffix}"] = y.reset_index(drop=True)
    out_df = pd.DataFrame(cols)
    out_path = os.path.join(CSV_OUT_DIR, f"{construct}_spr_sensorgram.csv")
    out_df.to_csv(out_path, index=False)
    return out_path, len(traces)


def main():
    xlsx_path = os.path.join(SPR_DIR, "SPR_all_sensorgrams_raw.xlsx")
    kd_df = pd.read_csv(os.path.join(SPR_DIR, "SPR_KD_final_by_construct.csv"))
    kd_map = dict(zip(kd_df["Construct"], kd_df["KD_final (µM)"]))
    conf_map = dict(zip(kd_df["Construct"], kd_df["Confidence"]))

    xl = pd.ExcelFile(xlsx_path)
    fig, axes = plt.subplots(4, 5, figsize=(15.2, 11.2), dpi=300)
    axes_flat = axes.flatten()
    cmap = plt.cm.viridis(np.linspace(0.12, 0.92, 9))

    exported = 0
    for idx, (sheet, construct, target) in enumerate(SHEET_MAP):
        ax = axes_flat[idx]
        df = xl.parse(sheet)
        traces = parse_sheet_traces(df)
        export_clean_csv(construct, traces)
        exported += 1

        seen_lbl = set()
        y_body = []
        for k, (conc, x, y) in enumerate(traces):
            col = cmap[int(k * (len(cmap) - 1) / max(len(traces) - 1, 1))]
            mask = x.notna() & y.notna() & (x >= -15) & (x <= 220)
            xm, ym = x[mask], y[mask]
            body = ym[((xm >= 4) & (xm <= 116)) | ((xm >= 124) & (xm <= 215))]
            if len(body) > 0:
                y_body.append(body.to_numpy())
            lbl = f"{conc:g} µM"
            if lbl in seen_lbl:
                lbl = None
            else:
                seen_lbl.add(lbl)
            ax.plot(xm, ym, color=col, lw=1.0, label=lbl)

        if y_body:
            all_y = np.concatenate(y_body)
            lo = min(0.0, float(np.percentile(all_y, 1)))
            hi = float(np.percentile(all_y, 99.5))
            span = max(hi - lo, 8.0)
            ax.set_ylim(lo - 0.08 * span, hi + 0.42 * span)

        kd_val = kd_map.get(construct, np.nan)
        conf = conf_map.get(construct, "")
        ax.set_title(rf"{construct} ({target})" + "\n" + rf"App. $K_\mathrm{{D}} \approx {kd_val:.1f}$ µM ({conf})", fontsize=7.6)
        ax.axvline(0, color="#999999", ls=":", lw=0.6)
        ax.grid(True, alpha=0.20, lw=0.5)
        ax.legend(loc="upper right", frameon=True, framealpha=0.88, edgecolor="#DDDDDD", fontsize=5.3, ncol=2)
        if idx >= 15:
            ax.set_xlabel("Time (s)", fontsize=7.5)
        if idx % 5 == 0:
            ax.set_ylabel("Response (RU)", fontsize=7.5)

    # 20th panel: clear provenance & caveat note
    axN = axes_flat[19]
    axN.axis("off")
    note = (
        "SPR Data Provenance & Caveats\n\n"
        "• All 19 soluble constructs shown\n"
        "  (3 PD-L1, 5 SARS-CoV-2 RBD,\n"
        "   11 VEGF-A).\n"
        "• Reference-subtracted instrument\n"
        "  traces exported to clean CSVs\n"
        "  in data_release/wetlab/spr_raw/\n"
        "  sensorgrams_csv/.\n"
        "• Raw Fc1 blank & off-target\n"
        "  channels were not archived;\n"
        "  values reported conservatively\n"
        "  as apparent steady-state K_D.\n"
        "• Confidence: High / Medium / Low\n"
        "  from 3-window stability audit."
    )
    axN.text(0.05, 0.92, note, transform=axN.transAxes, va="top", ha="left", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.5", fc="#F8F9FA", ec="#CCCCCC"))

    fig.suptitle("Supplementary Figure: Complete Multi-Concentration SPR Sensorgrams Across All 19 Soluble Binder Constructs",
                 fontsize=11.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    for ext in ("png", "pdf"):
        outp = os.path.join(FIG_DIR, f"SI_Fig_SPR_all19_sensorgrams.{ext}")
        fig.savefig(outp, dpi=300, bbox_inches="tight")
        print(f"Saved -> {outp}")
    plt.close(fig)
    print(f"Exported {exported} clean SPR CSV files -> {CSV_OUT_DIR}")


if __name__ == "__main__":
    main()
