#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from typing import List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# —— 固定色谱：Okabe–Ito（色盲友好）——
PALETTE = {
"cath":   "red",  # 绿
    "Originflow":   "#009E73",  # 绿
"Origin_500_cos":   "yellow",  # 绿
    "Chroma":       "#E69F00",  # 橙
    "RFdiffusion":  "#999999",  # 蓝
    "Genie2":       "#D55E00",  # 朱红
    "Frameflow_v2": "#56B4E9",  # 天蓝
    "Foldflow_v2":   "#CC79A7",  # 洋红
}
# 可选：统一图例顺序（有哪个就画哪个）
MODEL_ORDER = ["Originflow","Chroma","RFdiffusion","Genie2","Frameflow_v2","Foldlow_v2"]

def iter_models_in_order(keys):
    seen = set()
    # 先按预设顺序
    for k in MODEL_ORDER:
        if k in keys and k not in seen:
            seen.add(k); yield k
    # 再补充意外的键（如果以后新增）
    for k in keys:
        if k not in seen:
            yield k

# ===================== 基础 I/O =====================

def find_info_csv(run_dir: str) -> str:
    """
    在 run_dir 中查找 info.csv 文件。
    """
    info_csv = os.path.join(run_dir, "info.csv")
    if not os.path.exists(info_csv):
        # 兜底：尝试父目录
        maybe_parent = os.path.join(os.path.dirname(run_dir.rstrip("/")), "info.csv")
        if os.path.exists(maybe_parent):
            info_csv = maybe_parent
        else:
            raise FileNotFoundError(f"info.csv (with pLDDT & scTM/scRMSD) not found near: {run_dir}")
    return info_csv


def _find_col(df: pd.DataFrame, keys_exact=(), keys_contains=()) -> Optional[str]:
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}
    for k in keys_exact:
        if k in lower_map:
            return lower_map[k]
    for c in cols:
        cl = c.lower()
        if any(sub in cl for sub in keys_contains):
            return c
    return None


def load_info(info_csv: str) -> pd.DataFrame:
    """
    读取 info.csv，输出标准列：
      domain, plddt, sctm(可空), scrmsd(可空), seqlen
    """
    df = pd.read_csv(info_csv)

    # pLDDT
    plddt_col = _find_col(df, keys_contains=("plddt",))
    if plddt_col is None:
        raise ValueError(f"{info_csv} 未找到 pLDDT 列（列名需包含 'plddt'）")

    # scTM
    sctm_col = _find_col(df, keys_exact=("sctm",), keys_contains=("sctm",))  # 兼容包含 sctm 的列名
    if sctm_col is None:
        # 次选：精确 'tm'
        tm_exact = _find_col(df, keys_exact=("tm",))
        if tm_exact is not None:
            sctm_col = tm_exact

    # scRMSD（优先匹配带前缀的；再退化到 'rmsd'）
    scrmsd_col = _find_col(df, keys_exact=("scrmsd", "sc_rmsd"), keys_contains=("scrmsd", "sc_rmsd"))
    if scrmsd_col is None:
        rmsd_fallback = _find_col(df, keys_exact=("rmsd",), keys_contains=("rmsd",))
        # 注意：如果 info 里只有通用 rmsd，这里也会接收；用户需自行确认这是 self-consistency RMSD
        if rmsd_fallback is not None:
            scrmsd_col = rmsd_fallback

    # 序列长度
    seqlen_col = _find_col(
        df,
        keys_exact=("seqlen", "seq_len", "length", "len"),
        keys_contains=("seqlen", "seq_len", "length", "len"),
    )
    if seqlen_col is None:
        raise ValueError(f"{info_csv} 未找到序列长度列（尝试 'seqlen'/'length'/'len'/'seq_len' 等）")

    # ID 列
    id_col = None
    for candidate in ["domain", "id", "name"]:
        if candidate in df.columns:
            id_col = candidate
            break
    if id_col is None:
        obj_cols = [c for c in df.columns if df[c].dtype == object]
        if not obj_cols:
            raise ValueError(f"{info_csv} 未找到样本 ID 列（尝试 'domain'/'id'/'name' 或任一字符串列）")
        id_col = max(obj_cols, key=lambda c: df[c].nunique())

    # 标准化
    out_cols = [id_col, plddt_col, seqlen_col]
    out_names = ["domain", "plddt", "seqlen"]

    if sctm_col is not None:
        out_cols.append(sctm_col)
        out_names.append("sctm")
    else:
        # 也留出列，但为 NaN
        df["__sctm_nan__"] = np.nan
        out_cols.append("__sctm_nan__")
        out_names.append("sctm")

    if scrmsd_col is not None:
        out_cols.append(scrmsd_col)
        out_names.append("scrmsd")
    else:
        df["__scrmsd_nan__"] = np.nan
        out_cols.append("__scrmsd_nan__")
        out_names.append("scrmsd")

    out = df[out_cols].copy()
    out.columns = out_names
    out["domain"] = out["domain"].astype(str)
    return out
def setup_exact_plot_area(plot_width_inch=7.0, plot_height_inch=6, dpi=150):
    """
    设置精确的绘图区域大小，自动计算所需的画布大小和边距
    """
    # 估算边距需求（可根据字体大小调整）
    margin_left = 0.8  # 用于Y轴标签
    margin_bottom = 0.6  # 用于X轴标签
    margin_right = 0.3  # 右边距
    margin_top = 0.5  # 用于标题

    # 计算总画布大小
    fig_width = plot_width_inch + margin_left + margin_right
    fig_height = plot_height_inch + margin_bottom + margin_top

    # 创建图形
    plt.figure(figsize=(fig_width, fig_height), dpi=dpi)

    # 计算subplots_adjust参数
    left = margin_left / fig_width
    bottom = margin_bottom / fig_height
    right = 1 - (margin_right / fig_width)
    top = 1 - (margin_top / fig_height)

    plt.subplots_adjust(left=left, bottom=bottom, right=right, top=top)

    print(f"设定的绘图区域: {plot_width_inch} × {plot_height_inch} 英寸")
    print(f"实际画布大小: {fig_width:.2f} × {fig_height:.2f} 英寸")

    return plt.gca()

# ===================== 成功判定（支持 scTM / scRMSD） =====================

def success_mask(info_df: pd.DataFrame,
                 metric: str,
                 threshold: float,
                 plddt_min: float,
                 length_thr: int) -> pd.Series:
    """
    metric: 'sctm' or 'scrmsd'
    - sctm: success if sctm >= threshold
    - scrmsd: success if scrmsd <= threshold
    一律要求 plddt >= plddt_min 且 seqlen <= length_thr
    """
    base = (info_df["plddt"] >= plddt_min) & (info_df["seqlen"] <= length_thr)

    if metric == "sctm":
        if "sctm" not in info_df.columns:
            raise ValueError("info.csv 未包含 sctm 列，无法按 scTM 计算成功率")
        met_ok = info_df["sctm"] >= threshold
    elif metric == "scrmsd":
        if "scrmsd" not in info_df.columns:
            raise ValueError("info.csv 未包含 scrmsd/rmsd 列，无法按 scRMSD 计算成功率")
        met_ok = info_df["scrmsd"] <= threshold
    else:
        raise ValueError(f"未知 metric: {metric}")

    return base & met_ok


# ===================== 主流程：成功率 =====================

def parse_args():
    parser = argparse.ArgumentParser(description="Success rate with scTM or scRMSD thresholds")
    parser.add_argument("--metric", choices=["sctm", "scrmsd"], default="sctm",
                        help="用于成功判定的结构一致性指标：sctm（阈值取 ≥）或 scrmsd（阈值取 ≤）")
    parser.add_argument("--plddt-min", type=float, default=70.0)
    parser.add_argument("--length-thr", type=int, default=600)
    parser.add_argument("--thresholds", type=str, default=None,
                        help="自定义阈值列表，逗号分隔。如 '0.4,0.5,0.6' 或 '0.5,1.0,1.5'。若不提供则按 metric 给默认网格")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 你要比较的结果目录
    runs_dict = {
       # 'OriginMotif': '/home/junyu/project/motif_test/weight/motif/RECHECK_usemotifmodel_mono/monomer_cvode_temp1_200_0819_clean/pdb///ESMfold_results_8/',
     #   'Originflow_5h_old': '//home/junyu/project/monomer_test/base_neigh/base_rcsbcluster30_fixtopo_motif_1000_fix_update_generateall/2024-06-02_00-02-49/last/motifmodel_for_monomer/32_cvode_temp1_500/out_0711_ESMfold_mini_ca_seq8/',

        # 'Originflow_motif_500s_16mix': '/home/junyu/project/motif_test/weight/motif/tryfindbest_16mixed_20250825_155001/monomer_cvode_temp1_500_0819_clean/ESMfold_results_8/',
        # 'Originflow_motif_200s_16mix': '/home/junyu/project/motif_test/weight/motif/tryfindbest_16mixed_20250825_163925/monomer_cvode_temp1_200_0819_clean/ESMfold_results_8/',
        # 'Originflow_motif_1000s_16mix': '/home/junyu/project/motif_test/weight/motif/tryfindbest_16mixed_20250825_171520/monomer_cvode_temp1_1000_0819_clean/ESMfold_results_8/',
        #
        # 'Originflow_mono_1000s_600aa_16' : '/home/junyu/project/motif_test/weight/motif/16mixed_1000/ESMfold_results_8/info.csv',
        #
        # 'Originflow_mono_pre_400A_16M' :'/home/junyu/project/monomer_test/origin_spera/pre/info.csv',
        # 'Originflow_mono_50S_400A_16M' :'/home/junyu/project/monomer_test/origin_spera/50/info.csv',
        # 'Originflow_mono_100S_400A_16M': '/home/junyu/project/monomer_test/origin_spera/100/info_026.csv',
        # 'Originflow_mono_200S_400A_16M': '/home/junyu/project/monomer_test/origin_spera/200/info_906.csv',
        #'Originflow_mono_500S_400A_16M': '/home/junyu/project/monomer_test/origin_spera/500/info_728.csv',
        'Originflow': '//home/junyu/project/monomer_test/0821test/csv/Originflow.csv',
        'Originflow_PFODE': '//home/junyu/project/monomer_test/0821test/csv/Originflow_PFODE.csv',
       # 'Origin_500_cos': '//home/junyu/project/monomer_test/0821test/csv/Origin_500_cos.csv',
       #  'Origin_1000_cos': '//home/junyu/project/monomer_test/0821test/csv/Origin_1000_cos.csv',
       #  'Origin_3609': '//home/junyu/project/monomer_test/0821test/csv/origin_3609.csv',
        # 'Originflow_mono_1000_sS_400A_16M': '/home/junyu/project/monomer_test/origin_spera/1000_s/info_216.csv',

         'Chroma': '//home/junyu/project/monomer_test/0821test/csv/Chroma.csv',
         'RFdiffusion': '//home/junyu/project/monomer_test/0821test/csv/RFdiffusion.csv',
      "Genie2-2": "//home/junyu/project/monomer_test/0821test/csv/Genie2-2.csv",
         "Genie2": "//home/junyu/project/monomer_test/0821test/csv/Genie2.csv",
         "Frameflow_v2": "//home/junyu/project/monomer_test/0821test/csv/Frameflow_v2.csv",
         "Foldflow_v2": "//home/junyu/project/monomer_test/0821test/csv//Foldflow_v2.csv",
    }

    # 阈值网格
    if args.thresholds is not None:
        thresholds = np.array([float(x) for x in args.thresholds.split(",")], dtype=float)
    else:
        thresholds = np.arange(0.50, 0.91, 0.05) if args.metric == "sctm" else np.arange(0.5, 4.1, 0.5)

    plddt_min = args.plddt_min
    length_thr = args.length_thr
    metric = args.metric

    # 输出表
    rows_succ = []

    for label, run in runs_dict.items():
        # 如果直接给出了 info.csv 路径，就直接使用
        if run.endswith('.csv') and os.path.exists(run):
            info_csv = run
        else:
            info_csv = find_info_csv(run)

        info_df = load_info(info_csv)

        # 符合长度要求的样本
        eligible_mask = info_df["seqlen"] <= length_thr
        eligible_total = eligible_mask.sum()

        if eligible_total == 0:
            for thr in thresholds:
                rows_succ.append({"label": label, "threshold": thr, "metric": metric,
                                  "success_rate": np.nan, "success_count": 0, "total": 0})
            continue

        # 逐阈值计算成功率
        for thr in thresholds:
            succ_mask = success_mask(info_df, metric=metric, threshold=thr,
                                     plddt_min=plddt_min, length_thr=length_thr)
            succ_count = succ_mask.sum()
            success_rate = succ_count / eligible_total if eligible_total else np.nan
            rows_succ.append({"label": label, "threshold": thr, "metric": metric,
                              "success_rate": success_rate, "success_count": succ_count, "total": eligible_total})

    succ_df = pd.DataFrame(rows_succ)

    # 保存成功率表
    succ_csv = f"success_rate_vs_threshold_{metric}_{length_thr}aa.csv"
    succ_df.to_csv(succ_csv, index=False)
    print(f"Saved -> {succ_csv}")

    # ===================== 绘图 =====================

    # 成功率曲线
    # plt.figure(figsize=(7.0, 5.51))
    setup_exact_plot_area()
    for label in iter_models_in_order(runs_dict.keys()):
        sub = succ_df[(succ_df["label"] == label) & (succ_df["metric"] == metric)].sort_values("threshold")
        if sub.empty:
            continue
        plt.plot(
            sub["threshold"], sub["success_rate"],
            marker="o", lw=2,
            color=PALETTE.get(label, "#999999"),
            label=label,

        )

    xlab = "TM-score threshold (success uses ≥)" if metric == "sctm" \
        else "scRMSD threshold (Å) (success uses ≤)"
    plt.xlabel(xlab, fontsize=16)
    plt.ylabel(f"Success rate (pLDDT≥{plddt_min} & {metric} {'≥' if metric == 'sctm' else '≤'} threshold)", fontsize=16)
    plt.title(f"Success Rate vs Threshold [{metric}, length≤{length_thr}]", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.legend( fontsize=16)
    plt.tight_layout()
    plt.tick_params(axis='both', which='major', labelsize=14)
    fig1 = f"fig_success_rate_vs_threshold_{metric}_{length_thr}aa.png"
    plt.savefig(fig1, dpi=180)
    print(f"Saved -> {fig1}")

    plt.show()