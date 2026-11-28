import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from matplotlib.lines import Line2D
# ---- Load ----
f50 = "/home/junyu/project/frame-flow-main/eva/FIG5/SPR_KD_summary_strict_three_windows_50um_clean.csv"
f10 = "/home/junyu/project/frame-flow-main/eva/FIG5/SPR_KD_summary_strict_three_windows_10um_clean.csv"
df50_raw = pd.read_csv(f50)
df10_raw = pd.read_csv(f10)

# ---- Robust normalization (fix: ensure renames persist) ----
def normalize_one(name: str):
    s = str(name).replace("\u00A0", " ").strip()
    # exact drop: 20250311 7R-34
    if re.fullmatch(r"20250311\s*7R[-\s]?34", s, flags=re.IGNORECASE):
        return None  # mark as drop
    # rename: 20250311 7R-34-2 -> 7R-34
    if re.fullmatch(r"20250311\s*7R[-\s]?34-2", s, flags=re.IGNORECASE):
        return "7R-34"
    # 18/28/50 -> 5o45-*
    if re.fullmatch(r"18", s):
        return "5o45-18"
    if re.fullmatch(r"28", s):
        return "5o45-28"
    if re.fullmatch(r"50", s):
        return "5o45-50"
    return s

def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Sheet"] = out["Sheet"].map(normalize_one)
    out = out.dropna(subset=["Sheet"]).reset_index(drop=True)
    return out

df50 = normalize_df(df50_raw)
df10 = normalize_df(df10_raw)

# ---- Sort order: 5o45 -> 7R (numeric) -> VE (numeric) -> others ----
def sort_key(sheet: str):
    s = str(sheet)
    if s.startswith("5o45"):
        order = {"5o45-18":0,"5o45-28":1,"5o45-50":2}
        return (0, order.get(s, 99))
    m = re.match(r"7R-(\d+)", s)
    if m:
        return (1, int(m.group(1)))
    m = re.match(r"VE(\d+)", s)
    if m:
        return (2, int(m.group(1)))
    return (3, s)

sheets = sorted(set(df50["Sheet"]).union(set(df10["Sheet"])), key=sort_key)
x = np.arange(len(sheets))

idx50 = df50.set_index(["Sheet","Window (s)"])
idx10 = df10.set_index(["Sheet","Window (s)"])

win_colors = {"100.0-130.0":"red","120.0-150.0":"blue","140.0-170.0":"green"}
x_off = 0.12

def plot_points(ax, show_errorbars=True, connector_alpha=0.5):
    for w, color in win_colors.items():
        for i, sheet in enumerate(sheets):
            y50 = y10 = None
            lo50 = hi50 = lo10 = hi10 = np.nan
            if (sheet,w) in idx50.index:
                row50 = idx50.loc[(sheet,w)]
                if isinstance(row50, pd.DataFrame): row50=row50.iloc[0]
                y50 = row50["KD (µM)"]; lo50 = row50["KD CI low (µM)"]; hi50 = row50["KD CI high (µM)"]
            if (sheet,w) in idx10.index:
                row10 = idx10.loc[(sheet,w)]
                if isinstance(row10, pd.DataFrame): row10=row10.iloc[0]
                y10 = row10["KD (µM)"]; lo10 = row10["KD CI low (µM)"]; hi10 = row10["KD CI high (µM)"]

            if y50 is not None and y10 is not None and np.isfinite(y50) and np.isfinite(y10) and y50>0 and y10>0:
                ax.plot([i-x_off, i+x_off], [y50, y10], color=color, alpha=0.5, linewidth=0.8)
            if y50 is not None and np.isfinite(y50) and y50>0:
                yerr50 = None
                if show_errorbars and np.isfinite(lo50) and np.isfinite(hi50):
                    yerr50 = [[y50-lo50],[hi50-y50]]
                ax.errorbar(i-x_off, y50, yerr=yerr50, fmt="o", color=color,
                            alpha=0.6, capsize=1 if show_errorbars else 0, markersize=10,
                            markeredgecolor="k", markeredgewidth=0.4)
            if y10 is not None and np.isfinite(y10) and y10>0:
                yerr10 = None
                if show_errorbars and np.isfinite(lo10) and np.isfinite(hi10):
                    yerr10 = [[y10-lo10],[hi10-y10]]
                ax.errorbar(i+x_off, y10, yerr=yerr10, fmt="^", color=color,
                            alpha=0.6, capsize=1 if show_errorbars else 0, markersize=10,
                            markeredgecolor="k", markeredgewidth=0.4)

# ---- Figure 1: linear 0–150 µM ----
# ---- Figure 1: linear 0–150 µM ----
fig1, ax1 = plt.subplots(figsize=(14,6))
plot_points(ax1, show_errorbars=True, connector_alpha=0.5)
ax1.set_ylim(0, 150)
ax1.set_xticks(x)
ax1.set_xticklabels(sheets, rotation=30, ha="right", fontsize=16)
ax1.set_ylabel("KD (µM)", fontsize=16)
ax1.set_xlabel("Sheet", fontsize=16)
ax1.set_title("SPR KD by Three Windows — Linear scale (0–60 µM)", fontsize=16)
ax1.tick_params(axis='y', labelsize=16)
ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

legend_elements = [
    Line2D([0],[0], marker='o', color='black', label='≤50 µM',
           markerfacecolor='none', markeredgecolor='black', linestyle='None'),
    Line2D([0],[0], marker='^', color='black', label='≤10 µM',
           markerfacecolor='none', markeredgecolor='black', linestyle='None'),
    Line2D([0],[0], color='red', lw=2, label='100–130 s'),
    Line2D([0],[0], color='blue', lw=2, label='120–150 s'),
    Line2D([0],[0], color='green', lw=2, label='140–170 s'),
]
ax1.legend(handles=legend_elements, title="Fit & Window", fontsize=16,
           title_fontsize=16, loc="upper right", bbox_to_anchor=(0.85, 1))

out_path1 = "fig_spr_three_windows_linear0to150_clean_font16_inplotlegend_left.png"
plt.tight_layout()
plt.savefig(out_path1, dpi=300, bbox_inches="tight")
plt.close(fig1)

# ---- Figure 2: log 1–1e17 µM ----
fig2, ax2 = plt.subplots(figsize=(14,6))
plot_points(ax2, show_errorbars=True, connector_alpha=0.5)
ax2.set_yscale("log")
ax2.set_ylim(1e0, 1e17)
ax2.set_xticks(x)
ax2.set_xticklabels(sheets, rotation=30, ha="right", fontsize=16)
ax2.set_ylabel("KD (µM, log scale)", fontsize=16)
ax2.set_xlabel("Sheet", fontsize=16)
ax2.set_title("SPR KD by Three Windows — Log scale (1–1e17 µM)", fontsize=16)
ax2.tick_params(axis='y', labelsize=16)
ax2.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)

ax2.legend(handles=legend_elements, title="Fit & Window", fontsize=16,
           title_fontsize=16, loc="upper right", bbox_to_anchor=(0.85, 1))

out_path2 = "fig_spr_three_windows_log1to1e17_clean_font16_inplotlegend_left.png"
plt.tight_layout()
plt.savefig(out_path2, dpi=300, bbox_inches="tight")
plt.close(fig2)

