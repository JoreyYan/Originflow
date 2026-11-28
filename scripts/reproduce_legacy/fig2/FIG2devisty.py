#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ===================== I/O =====================

def load_pair(pair_csv: str) -> pd.DataFrame:
    """
    读取 pair_tertiary.csv，并将 (A,B)/(B,A) 去重后取均值为 tm_mean。
    需要列：domain_1, domain_2, tm
    """
    pair = pd.read_csv(pair_csv)
    pair["domain_1"] = pair["domain_1"].astype(str)
    pair["domain_2"] = pair["domain_2"].astype(str)
    pair["key"] = pair.apply(lambda r: tuple(sorted([r["domain_1"], r["domain_2"]])), axis=1)
    pair = (
        pair.groupby("key", as_index=False)["tm"]
            .mean()
            .rename(columns={"tm": "tm_mean"})
    )
    pair[["domain_1", "domain_2"]] = pd.DataFrame(pair["key"].tolist(), index=pair.index)
    return pair[["domain_1", "domain_2", "tm_mean"]]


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


def load_info_plddt(info_csv: str) -> pd.DataFrame:
    """
    读取 info 类 CSV，输出标准列：
      domain, plddt, seqlen
    要求至少包含 pLDDT；seqlen 若缺失则填 NaN。
    """
    df = pd.read_csv(info_csv)

    # pLDDT
    plddt_col = _find_col(df, keys_contains=("plddt",))
    if plddt_col is None:
        raise ValueError(f"{info_csv} 未找到 pLDDT 列（列名需包含 'plddt'）")

    # 序列长度
    seqlen_col = _find_col(
        df,
        keys_exact=("seqlen", "seq_len", "length", "len"),
        keys_contains=("seqlen", "seq_len", "length", "len"),
    )
    if seqlen_col is None:
        df["__seqlen_nan__"] = np.nan
        seqlen_col = "__seqlen_nan__"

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

    out = df[[id_col, plddt_col, seqlen_col]].copy()
    out.columns = ["domain", "plddt", "seqlen"]
    out["domain"] = out["domain"].astype(str)
    return out


# ===================== 多样性（层次聚类 + TM 阈值） =====================

def build_tm_matrix(pair_df: pd.DataFrame, domains: List[str]) -> np.ndarray:
    """
    根据 pair_tertiary 的 tm_mean，构建 |domains| x |domains| 的 TM 矩阵。
    缺失对视为 0；对角线设 1；对称化。
    """
    n = len(domains)
    idx = {d: i for i, d in enumerate(domains)}
    tm = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(tm, 1.0)
    for _, r in pair_df.iterrows():
        a, b, v = str(r["domain_1"]), str(r["domain_2"]), float(r["tm_mean"])
        if a == b:
            continue
        if a in idx and b in idx:
            i, j = idx[a], idx[b]
            tm[i, j] = max(tm[i, j], v)
            tm[j, i] = max(tm[j, i], v)
    return tm


def hcluster_tm(dists: np.ndarray, linkage: str, threshold: float) -> List[List[int]]:
    """
    用 TM 相似度做凝聚层次聚类；合并直到簇间 linkage-相似度 < threshold。
    linkage ∈ {'single','complete','average'}
    """
    def compute_cluster_tm(cluster_i, cluster_j, linkage):
        if linkage == 'single':
            max_tm = 0.0
            for i in cluster_i:
                for j in cluster_j:
                    tm = dists[i, j]
                    if tm > max_tm:
                        max_tm = tm
            return max_tm
        elif linkage == 'complete':
            min_tm = 1.0
            for i in cluster_i:
                for j in cluster_j:
                    tm = dists[i, j]
                    if tm < min_tm:
                        min_tm = tm
            return min_tm
        else:  # average
            s, c = 0.0, 0
            for i in cluster_i:
                for j in cluster_j:
                    s += dists[i, j]
                    c += 1
            return (s / c) if c > 0 else 0.0

    clusters = [[i] for i in range(dists.shape[0])]
    if len(clusters) <= 1:
        return clusters

    while len(clusters) > 1:
        best_i, best_j, best_ctm = None, None, 0.0
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                ctm = compute_cluster_tm(clusters[i], clusters[j], linkage)
                if ctm > best_ctm:
                    best_i, best_j, best_ctm = i, j, ctm
        if best_ctm < threshold:
            break
        new_cluster = clusters[best_i] + clusters[best_j]
        del clusters[best_j]
        del clusters[best_i]
        clusters.append(new_cluster)

    return clusters


def diversity_on_success_curve(pair_df: pd.DataFrame,
                               success_ids: List[str],
                               tm_thresholds: np.ndarray) -> List[Dict[str, float]]:
    """
    在“成功样本”子集上，随 TM 阈值扫描计算多样性（簇数/成功样本数），返回每个阈值的三种 linkage 指标。
    """
    if len(success_ids) == 0:
        return [{
            "tm_threshold": thr,
            "n_success": 0,
            "div_single": np.nan, "n_clusters_single": 0,
            "div_complete": np.nan, "n_clusters_complete": 0,
            "div_average": np.nan, "n_clusters_average": 0,
        } for thr in tm_thresholds]

    if len(success_ids) == 1:
        return [{
            "tm_threshold": thr,
            "n_success": 1,
            "div_single": 1.0, "n_clusters_single": 1,
            "div_complete": 1.0, "n_clusters_complete": 1,
            "div_average": 1.0, "n_clusters_average": 1,
        } for thr in tm_thresholds]

    domains = sorted(set(success_ids))
    tm_mat = build_tm_matrix(pair_df, domains)

    out_rows = []
    for thr in tm_thresholds:
        row = {"tm_threshold": float(thr), "n_success": len(domains)}
        for lk in ["single", "complete", "average"]:
            clusters = hcluster_tm(tm_mat, linkage=lk, threshold=float(thr))
            n_clusters = len(clusters)
            row[f"div_{lk}"] = n_clusters / len(domains)
            row[f"n_clusters_{lk}"] = n_clusters
        out_rows.append(row)
    return out_rows


# ===================== CLI：筛成功 → 多样性-阈值曲线 =====================

def parse_args():
    parser = argparse.ArgumentParser(
        description="按 pLDDT（可选 seqlen）筛成功样本；在成功子集上随 TM 阈值扫描计算多样性曲线（基于各模型 pair_tertiary 的 TM 层次聚类）。"
    )
    parser.add_argument("--csv-dir", type=str, default="/home/junyu/project/monomer_test/0821test/csv",
                        help="包含多个 info CSV 的目录（文件名去掉 .csv 后作为模型名）")
    parser.add_argument("--pair-root", type=str, default="/home/junyu/project/originpaper/fig1",
                        help="每个模型一个子目录，内含 pair_tertiary.csv")
    parser.add_argument("--plddt-min", type=float, default=00.0, help="成功判定的 pLDDT 阈值（≥）")
    parser.add_argument("--length-thr", type=int, default=None,
                        help="（可选）只统计 seqlen ≤ 该阈值的样本；若 info 无 seqlen 列则忽略")
    parser.add_argument("--tm-thresholds", type=str,
                        default="0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90",
                        help="TM 阈值列表（逗号分隔），用于多样性聚类停止条件）")
    parser.add_argument("--save-per-model", action="store_true",
                        help="为每个模型单独输出一份 diversity 曲线 CSV（默认只输出合集）")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1) 匹配模型：csv_dir/*.csv 与 pair_root/<model>/pair_tertiary.csv
    model_to_info = {}
    for f in os.listdir(args.csv_dir):
        if f.endswith(".csv"):
            name = os.path.splitext(f)[0]
            model_to_info[name] = os.path.join(args.csv_dir, f)

    runs: Dict[str, Tuple[str, str]] = {}
    for model, info_csv in model_to_info.items():

        pair_csv = os.path.join(args.pair_root, model, "results/pair_tertiary.csv")
        if os.path.exists(pair_csv) and os.path.exists(info_csv):
            runs[model] = (pair_csv, info_csv)
        else:
            print(f"[Skip] {model}: pair/info 缺失 -> {pair_csv} | {info_csv}")

    if not runs:
        raise FileNotFoundError("未匹配到任意 (pair_tertiary.csv, info.csv)。请检查路径。")

    tm_thresholds = np.array([float(x) for x in args.tm_thresholds.split(",")], dtype=float)

    # 2) 逐模型：筛成功 → 计算成功子集的多样性-阈值曲线
    all_rows = []
    for model, (pair_csv, info_csv) in runs.items():
        print(f"\n==> {model}\n pair: {pair_csv}\n info: {info_csv}")

        pair_df = load_pair(pair_csv)
        info_df = load_info_plddt(info_csv)

        # 仅保留出现在 pair 图里的样本，保证多样性分母一致
        graph_domains = sorted(set(pair_df["domain_1"]).union(set(pair_df["domain_2"])))
        graph_set = set(graph_domains)
        info_df = info_df[info_df["domain"].isin(graph_set)].copy()

        # 可选长度过滤
        if args.length_thr is None or info_df["seqlen"].isna().all():
            eligible_mask = pd.Series(True, index=info_df.index)
        else:
            eligible_mask = info_df["seqlen"] <= args.length_thr

        # 成功（仅 pLDDT）
        succ_mask = eligible_mask & (info_df["plddt"] >= args.plddt_min)
        succ_ids = info_df.loc[succ_mask, "domain"].astype(str).tolist()

        # 成功子集多样性曲线
        curve_rows = diversity_on_success_curve(pair_df, succ_ids, tm_thresholds=tm_thresholds)
        for r in curve_rows:
            r.update({
                "model": model,
                "plddt_min": args.plddt_min,
                "length_thr": args.length_thr if args.length_thr is not None else "NA"
            })
        all_rows.extend(curve_rows)

        # 可选：为每个模型单独导出
        if args.save_per_model:
            per_model_df = pd.DataFrame(curve_rows)
            per_model_df = per_model_df[[
                "tm_threshold", "n_success",
                "div_single", "n_clusters_single",
                "div_complete", "n_clusters_complete",
                "div_average", "n_clusters_average",
            ]]
            out_path = f"diversity_success_curve_{model}.csv"
            per_model_df.to_csv(out_path, index=False)
            print(f"Saved per-model -> {out_path}")

    # 3) 合集导出
    all_df = pd.DataFrame(all_rows).sort_values(["model", "tm_threshold"])
    out_csv = "diversity_success_curve_all.csv"
    all_df.to_csv(out_csv, index=False)
    print(f"\nSaved (all models) -> {out_csv}")

    # 4) 绘图：1×3 子图（single/complete/average）
    linkages = ["single", "complete", "average"]
    titles = {
        "single": "Diversity on Success (single linkage)",
        "complete": "Diversity on Success (complete linkage)",
        "average": "Diversity on Success (average linkage)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=False, sharey=False)
    for ax, lk in zip(axes, linkages):
        for model in sorted(runs.keys()):
            sub = all_df[all_df["model"] == model].sort_values("tm_threshold")
            ax.plot(sub["tm_threshold"], sub[f"div_{lk}"], marker="o", label=model)
        ax.set_title(titles[lk])
        ax.set_xlabel("TM threshold")
        ax.set_ylabel("clusters / successful samples")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(6, len(handles)))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig_path = "fig_diversity_success_curve.png"
    plt.savefig(fig_path, dpi=180, bbox_inches="tight")
    print(f"Saved figure -> {fig_path}")


if __name__ == "__main__":
    main()
