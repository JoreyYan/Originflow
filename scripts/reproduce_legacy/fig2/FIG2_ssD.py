#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, os
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ternary_diagram import TernaryDiagram

# -------- 固定色谱（色盲友好 Okabe–Ito）+ 兜底调色板 --------
PALETTE = {
"CATH":   "#D9D9D9",  # 绿
    "Originflow":   "#009E73",  # 绿
    "Chroma":       "#E69F00",  # 橙
    "RFdiffusion":  "#999999",  # 蓝
    "Genie2":       "#D55E00",  # 朱红
    "Frameflow_v2": "#56B4E9",  # 天蓝
    "Foldflow_v2":   "#CC79A7",  # 洋红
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

def next_fallback_color(i: int) -> str:
    # tab10 循环备用
    return plt.get_cmap("tab10")(i % 10)

# -------------------- 通用读取工具 --------------------

def find_col(df: pd.DataFrame, exact=(), contains=()) -> Optional[str]:
    lower = {str(c).lower(): c for c in df.columns}
    for k in exact:
        if k in lower:
            return lower[k]
    for c in df.columns:
        cl = str(c).lower()
        if any(k in cl for k in contains):
            return c
    return None

def infer_label_from_path(path: str) -> str:
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    # 去掉一些常见前缀
    for pref in ("summary_", "metrics_", "results_", "model_"):
        if name.lower().startswith(pref):
            name = name[len(pref):]
            break
    return name

def load_data(csv: str, dataset_type: str, min_res: float, max_len: Optional[int],
              helix_col: str, strand_col: str, len_col: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv)

    # 分辨率过滤（仅 train）
    if dataset_type == "train":
        res_col = find_col(df, exact=("resolution",), contains=("resolution", "resol", "res"))
        if res_col:
            df = df[pd.to_numeric(df[res_col], errors="coerce") < float(min_res)]
        else:
            print(f"[WARN] {csv}: 无 resolution 列，跳过分辨率过滤。")

    # 长度过滤
    if max_len is not None and len_col in df.columns:
        df = df[pd.to_numeric(df[len_col], errors="coerce") < int(max_len)]

    if helix_col not in df.columns or strand_col not in df.columns or len_col not in df.columns:
        raise ValueError(f"{csv}: 需要列 {helix_col}, {strand_col}, {len_col}")

    h = pd.to_numeric(df[helix_col], errors="coerce").to_numpy(dtype=float)
    s = pd.to_numeric(df[strand_col], errors="coerce").to_numpy(dtype=float)
    L = pd.to_numeric(df[len_col],    errors="coerce").to_numpy(dtype=float)

    # 允许输入是 0–100（百分比），自动归一化到 0–1
    max_hs = np.nanmax([np.nanmax(h), np.nanmax(s)])
    if np.isfinite(max_hs) and max_hs > 1.5:
        h = h / 100.0
        s = s / 100.0

    c = 1.0 - h - s
    mask = (
        np.isfinite(h) & np.isfinite(s) & np.isfinite(c) & np.isfinite(L) &
        (h >= 0) & (s >= 0) & (c >= 0) &
        (h <= 1) & (s <= 1) & (c <= 1) &
        (np.abs(h + s + c - 1.0) <= 1e-3)
    )
    print(f"{csv.split('/')[-1]} helix : {np.sum(h)} / {len(mask)} ({np.sum(h) / len(mask):.2%})")
    print(f"{csv.split('/')[-1]} s : {np.sum(s)} / {len(mask)} ({np.sum(s) / len(mask):.2%})")
    print(f"{csv.split('/')[-1]} c : {np.sum(c)} / {len(mask)} ({np.sum(c) / len(mask):.2%})")
    return h[mask], s[mask], c[mask], L[mask]

# -------------------- 画图 --------------------

def plot_ternary_multi(args):
    # 设置固定的绘图区域大小
    ax = setup_exact_plot_area(plot_width_inch=7.0, plot_height_inch=6.0, dpi=args.dpi)

    # 初始化三元图
    labels = ["Coil", r"$\beta$-sheet", r"$\alpha$-helix"]
    # 如果你不想要角标，改成 ['', '', '']
    tri_labels = ['', '', '']  # if args.hide_corner_labels else labels
    td = TernaryDiagram(tri_labels)

    # 逐 CSV 画散点（统一颜色，不按长度上色）
    handles = []
    used_labels = []
    all_handles={}
    fallback_i = 0

    for item in args.csvs:
        # 支持 label=path.csv 形式
        if "=" in item:
            label, path = item.split("=", 1)
            label = label.strip()
        else:
            path = item
            label = infer_label_from_path(path)

        # 用固定色表；若无则兜底轮换
        color = PALETTE.get(label, next_fallback_color(fallback_i))
        if label not in PALETTE:
            fallback_i += 1

        try:
            h, s, c, L = load_data(
                path, args.dataset, args.min_resolution, args.max_len,
                args.helix_col, args.strand_col, args.len_col
            )
        except Exception as e:
            print(f"[ERROR] 读取 {path} 失败：{e}")
            continue

        if len(h) == 0:
            print(f"[WARN] {path} 没有有效数据点，跳过。")
            continue

        vectors = np.stack([c, s, h], axis=1).tolist()

        # 画点：同一模型统一颜色
        td.scatter(vector=vectors, marker="o",
                   s=args.size, alpha=args.alpha, c=color, edgecolors="none",
                   )

        used_labels.append(label)
        # 为图例添加代理句柄
        hndl = plt.Line2D([0], [0], marker='o', linestyle='',
                          markersize=np.sqrt(args.size), alpha=args.alpha, color=color, label=label,
                         )
        handles.append(hndl)
        all_handles[label] = hndl

    # 三条边的中点标签（手动）
    if args.edge_labels:
        # plt.text(0.5, -0.08, r"$\alpha$-helix", ha="center", va="top", fontsize=12)
        # plt.text(-0.06, 0.52, r"$\beta$-sheet", ha="right", va="center", fontsize=12, rotation=60)
        # plt.text(1.06, 0.52, "Coil",          ha="left",  va="center", fontsize=12, rotation=-60)

        # 手动加边 label
        plt.text(0.5, -0.07, r"$\alpha$-helix", ha="center", va="top", fontsize=16)

        # 左边 β-sheet
        plt.text(0.2, 0.5, r"$\beta$-sheet", ha="right", va="center",
                 fontsize=16, rotation=60)

        # 右边 Coil
        plt.text(0.82, 0.5, r"$coil$", ha="left", va="center",
                 fontsize=16, rotation=-60)

    plt.title(f"Ternary plot ( L < {args.max_len})",y=0.95, fontsize=16)
  #  if handles:

       # plt.legend(handles=handles, frameon=False, ncol=args.legend_ncol, fontsize=12, loc='upper right')

    # 移除plt.tight_layout()，因为我们已经用subplots_adjust固定了布局
    # plt.tight_layout()  # 注释掉这行
        # 方法1: 在setup函数中直接设置tick字体大小（推荐）

        # 方法1: 左右两边分别放置图例（推荐）
    # 如果没有指定分组，自动分组
    # 修复的图例代码 - 替换你原来的图例部分

    if handles:
        ax = plt.gca()  # 获取当前轴对象
        mid_point = len(handles) // 2

        # 创建左边图例
        left_handles = handles[:mid_point]
        if left_handles:
            leg1 = plt.legend(handles=left_handles,
                             bbox_to_anchor=(0.35, 0.8),
                             loc='center right',
                             frameon=False,
                             fontsize=12)
            # 关键：将第一个图例添加为artist
            ax.add_artist(leg1)

        # 创建右边图例
        right_handles = handles[mid_point:]
        if right_handles:
            leg2 = plt.legend(handles=right_handles,
                             bbox_to_anchor=(0.65, 0.8),
                             loc='center left',
                             frameon=False,
                             fontsize=12)

    plt.tick_params(axis='both', which='major', labelsize=14)  # 设置刻度标签字体大小
    plt.savefig(args.out, dpi=args.dpi, bbox_inches=None)  # 添加bbox_inches=None
    print("Saved ->", args.out)
    if not args.no_show:
        plt.show()
    plt.close()  # 添加close确保图形正确关闭

# -------------------- CLI --------------------

def main():
    ap = argparse.ArgumentParser(description="三元图：多个 CSV 叠加，每个模型一个颜色")
    ap.add_argument("--csvs", nargs="+",default=[

        '/home/junyu/project/frame-flow-main/analysis/CATH.csv',
    '//home/junyu/project/monomer_test/0821test/csv/ss_csv/Originflow.csv',
    '//home/junyu/project/monomer_test/0821test/csv/ss_csv/Originflow_PFODE.csv',
        '//home/junyu/project/monomer_test/0821test/csv/ss_csv/Originflow_heun_PFODE.csv',
   #     '/home/junyu/project/motif_test/weight/motif/16_20250916_135700/monomer_ode_R3SO3_temp1_500_0819_clean/Originflow_PFso3ODE.csv',
    #     '/home/junyu/project/monomer_test/0821test/csv/ss_csv/Chroma.csv',
    # # RFdiffusion_path= '/home/junyu/project/monomer_test/RFdiffusion/sample/case/ESMfold_results/info.csv'
    # '/home/junyu/project/monomer_test/0821test/csv/ss_csv/RFdiffusion.csv',
    #  "/home/junyu/project/monomer_test/0821test/csv/ss_csv/Genie2.csv",
    #  "/home/junyu/project/monomer_test/0821test/csv/ss_csv/Frameflow_v2.csv",
    # "/home/junyu/project/monomer_test/0821test/csv/ss_csv/Foldflow_v2.csv",


    ],
                    help="多个 CSV；支持 label=path.csv，为该 CSV 指定图例名/模型名")
    ap.add_argument("--dataset", choices=["train", "other"], default="train")
    ap.add_argument("--min-resolution", type=float, default=3.5)
    ap.add_argument("--max-len", type=int, default=600)
    ap.add_argument("--helix-col", default="helix_percent")
    ap.add_argument("--strand-col", default="strand_percent")
    ap.add_argument("--len-col", default="seq_len")
    ap.add_argument("--out", default="ternary_multi.png")
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--size", type=float, default=20.0, help="散点 marker 面积（matplotlib 的 s）")
    ap.add_argument("--alpha", type=float, default=0.7, help="散点透明度")
    ap.add_argument("--legend-ncol", type=int, default=2)
    ap.add_argument("--no-show", action="store_true", help="仅保存不展示")
    ap.add_argument("--hide-corner-labels", action="store_true", help="隐藏三角形三个角的默认文字")
    ap.add_argument("--edge-labels", default=True,action="store_true", help="在三条边中点手动标注 α/β/coil")
    args = ap.parse_args()
    plot_ternary_multi(args)

if __name__ == "__main__":
    main()
