#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PALETTE = {
    "cath": "red",            # 红（对照）
    "Originflow": "#009E73",  # 绿
    "Chroma": "#E69F00",      # 橙
    "RFdiffusion": "#999999", # 灰
    "Genie2": "#D55E00",      # 朱红
    "Frameflow_v2": "#56B4E9",# 天蓝
    "Foldflow_v2": "#CC79A7", # 洋红
}

def setup_exact_plot_area(plot_width_inch=7.0, plot_height_inch=6, dpi=150):
    """
    设置精确的绘图区域大小，自动计算所需的画布大小和边距
    """
    # 估算边距需求（可根据字体大小调整）
    margin_left = 0.8  # 用于Y轴标签
    margin_bottom = 0.1  # 用于X轴标签
    margin_right = 0.3  # 右边距
    margin_top = 2.  # 用于标题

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
def load_and_concat(csv_paths):
    dfs = []
    for p in csv_paths:
        p = Path(p)
        if not p.exists():
            print(f"[WARN] 文件不存在，跳过：{p}")
            continue
        df = pd.read_csv(p)
        # 关键列存在性检查
        need_cols = [
            "Model","pLDDT_thr","scTM_thr","Presampled","Sampled_Success",
            "Novel_Count","Novel_Ratio","tm_col","tm_thresh",
            "qcov_min","qcov_high","tm_low","per_len_sample","len_bin","seed","TopCases"
        ]
        miss = [c for c in need_cols if c not in df.columns]
        if miss:
            raise ValueError(f"{p} 缺少列：{miss}")

        df["source_file"] = p.name
        dfs.append(df)
    if not dfs:
        raise SystemExit("没有成功读取到任何 CSV。")
    all_df = pd.concat(dfs, ignore_index=True)

    # 类型清洗
    all_df["qcov_min"] = pd.to_numeric(all_df["qcov_min"], errors="coerce")
    all_df["Novel_Ratio"] = pd.to_numeric(all_df["Novel_Ratio"], errors="coerce")
    return all_df

def plot_lines(df, out_png, title=None, dpi=180):
    # 仅保留有数值的行
    df = df.dropna(subset=["qcov_min","Novel_Ratio","Model"]).copy()

    # 同一 (Model, qcov_min) 如果有重复行，取均值（或你也可以改成取最大/最小/中位数）
    agg = (df
           .groupby(["Model","qcov_min"], as_index=False)["Novel_Ratio"]
           .mean())

    # 画图
    setup_exact_plot_area()
    models = sorted(agg["Model"].unique(), key=lambda m: list(PALETTE.keys()).index(m) if m in PALETTE else 999)

    for m in models:
        sub = agg[agg["Model"] == m].sort_values("qcov_min")
        if sub.empty:
            continue
        color = PALETTE.get(m, None)  # 若没在调色板里，就用默认颜色
        plt.plot(sub["qcov_min"], sub["Novel_Ratio"], marker="o", label=m, color=color)

    plt.xlabel("qcov_min",fontsize=16)
    plt.ylabel("Novel_Ratio",fontsize=16)
    plt.title(title or "Novel_Ratio vs qcov_min",fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.legend(title="Model", fontsize=10,loc="upper left",)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.show()
    plt.savefig(out_png, dpi=dpi)
    print(f"[OK] 图已保存：{out_png}")

def main():
    ap = argparse.ArgumentParser(description="绘制 Novel_Ratio 随 qcov_min 变化的图（按 Model 分线）")
    ap.add_argument("--csvs", nargs="+", help="多个 summary_presampled_*.csv 路径",
                    default=[
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov40_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov45_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov50_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov55_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov60_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov65_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov70_hiqcov80_tmlow30_per20_bin10.csv',
                        '/home/junyu/project/frame-flow-main/eva/fig1/novel_ratio_results_presampled/summary_presampled_plddt70_sctm40_tm20_qcov75_hiqcov80_tmlow30_per20_bin10.csv',

                    ])
    ap.add_argument("--out_png", default="novel_ratio_by_qcovmin.png", help="输出图片路径")
    ap.add_argument("--out_csv", default="merged_summary.csv", help="合并后的明细 CSV")
    ap.add_argument("--out_pivot", default="pivot_novel_ratio.csv", help="Model × qcov_min 透视表")
    ap.add_argument("--title", default=None, help="图标题")
    args = ap.parse_args()

    df = load_and_concat(args.csvs)

    # 保存合并后的表
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[OK] 合并明细已保存：{args.out_csv}")

    # 透视表：行=Model，列=qcov_min，值=Novel_Ratio（均值）
    pivot = (df.pivot_table(index="Model", columns="qcov_min", values="Novel_Ratio", aggfunc="mean")
               .sort_index())
    pivot.to_csv(args.out_pivot)
    print(f"[OK] 透视表已保存：{args.out_pivot}")

    # 画图
    plot_lines(df, args.out_png, title=args.title)

if __name__ == "__main__":
    main()
