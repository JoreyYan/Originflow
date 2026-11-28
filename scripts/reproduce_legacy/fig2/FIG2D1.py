import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ternary_diagram import TernaryDiagram

def find_col(df, exact=(), contains=()):
    lower = {c.lower(): c for c in df.columns}
    for k in exact:
        if k in lower:
            return lower[k]
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in contains):
            return c
    return None

def load_data(csv, dataset_type="other", min_res=3.5, max_len=None,
              helix_col="pct_helix", strand_col="pct_strand", len_col="seqlen"):
    df = pd.read_csv(csv)

    # train 数据集需要分辨率过滤
    if dataset_type == "train":
        res_col = find_col(df, exact=("resolution",), contains=("resolution","resol","res"))
        if res_col:
            df = df[pd.to_numeric(df[res_col], errors="coerce") < min_res]

    # 长度过滤
    if max_len is not None and len_col in df.columns:
        df = df[pd.to_numeric(df[len_col], errors="coerce") < max_len]

    # 拿三列
    h = pd.to_numeric(df[helix_col], errors="coerce").to_numpy()
    s = pd.to_numeric(df[strand_col], errors="coerce").to_numpy()
    L = pd.to_numeric(df[len_col], errors="coerce").to_numpy()

    if np.nanmax([np.nanmax(h), np.nanmax(s)]) > 1.5:
        h = h/100
        s = s/100
    c = 1 - h - s

    mask = np.isfinite(h)&np.isfinite(s)&np.isfinite(c)&np.isfinite(L)&\
           (h>=0)&(s>=0)&(c>=0)&(h<=1)&(s<=1)&(c<=1)&(np.abs(h+s+c-1)<=1e-3)
    return h[mask], s[mask], c[mask], L[mask]

def plot_one(label, csv, dataset_type="other", max_len=None, out_dir="plots"):
    os.makedirs(out_dir, exist_ok=True)

    h,s,c,L = load_data(csv, dataset_type=dataset_type, max_len=max_len)
    print(len(h), len(s), len(c), len(L))

    vectors = np.stack([c,s,h], axis=1).tolist()
    labels=['','','']
    td = TernaryDiagram(labels)

    sc = td.scatter(vectors, z=L, cmap="viridis", s=20, alpha=0.7)

    # cb = plt.colorbar(sc, label="seqlen", format="%.0f")

    # 手动加边 label
    plt.text(0.5, -0.1, r"$\alpha$-helix", ha="center", va="top", fontsize=12)

    # 左边 β-sheet
    plt.text(0.2, 0.5, r"$\beta$-sheet", ha="right", va="center",
             fontsize=12, rotation=60)

    # 右边 Coil
    plt.text(0.82, 0.5, r"$coil$", ha="left", va="center",
             fontsize=12, rotation=-60)

    plt.title(f"{label} (dataset={dataset_type}, seqlen<{max_len})")
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{label}_ternary.png")
    plt.show()
    # plt.savefig(out_path, dpi=200)
    # plt.close()
    # print("Saved ->", out_path)

# =========== 你已有的 runs_dict ===========
runs_dict = {
    'OriginMotif': '/home/junyu/project/motif_test/weight/motif/RECHECK_usemotifmodel_mono/monomer_cvode_temp1_200_0819_clean/pdb///ESMfold_results_8/info.csv',
    'Originflow_5h_old': '//home/junyu/project/monomer_test/base_neigh/base_rcsbcluster30_fixtopo_motif_1000_fix_update_generateall/2024-06-02_00-02-49/last/motifmodel_for_monomer/32_cvode_temp1_500/out_0711_ESMfold_mini_ca_seq8/info.csv',
    'Originflow_motif_500s_new':'/home/junyu/project/motif_test/weight/motif/RECHECK_usemotifmodel_find_best_monomer/monomer_cvode_temp1_500_0815/pdb/ESMfold_results_8/info.csv',
    'Originflow_motif_500s_16mix': '/home/junyu/project/motif_test/weight/motif/tryfindbest_16mixed_20250825_155001/monomer_cvode_temp1_500_0819_clean/ESMfold_results_8/info.csv',
    'Originflow_motif_200s_16mix': '/home/junyu/project/motif_test/weight/motif/tryfindbest_16mixed_20250825_163925/monomer_cvode_temp1_200_0819_clean/ESMfold_results_8/info.csv',
    'Originflow_motif_1000s_16mix': '/home/junyu/project/motif_test/weight/motif/tryfindbest_16mixed_20250825_171520/monomer_cvode_temp1_1000_0819_clean/ESMfold_results_8/info.csv',
    'Chroma': '/home/junyu/project/monomer_test/chroma_500/devisrty/info.csv',
    'RFdiffusion': '/home/junyu/project/monomer_test/RFdiffusion/sample/case/ESMfold_results/info.csv',
    "Genie2": "/home/junyu/project/genie2/results/base/outputs/pdbs/ESMfold_results_8/info.csv",
    "Frameflowv2": "/home/junyu/project/monomer_test/0821test/frameflow_default/ESMfold_results_8/info.csv",
    "Foldlowv2": "/home/junyu/project/FoldFlow/collected_samples/foldflow/ESMfold_results_8/info.csv",
}

# =========== 批量处理 ===========
for label, csv in runs_dict.items():
    dataset_type = "train" if "train" in label.lower() else "other"
    plot_one(label, csv, dataset_type=dataset_type, max_len=500, out_dir="plots")
