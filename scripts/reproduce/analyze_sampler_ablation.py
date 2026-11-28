#!/usr/bin/env python3
"""Aggregate 2x2 + Matched-NFE sampler ablation results (designability, timing, diversity, SS).

Addresses Reviewer 1 Major Comment #3:
- Summarizes refoldability (pLDDT>=70 & scTM>=0.5 / 0.7 / 0.8; scRMSD<=2.0 A),
  wall-clock generation latency (total & per-backbone sec/sample),
  pairwise structural diversity (mean pairwise TM-score & TM<0.5 cluster ratio on
  designable backbones via bundled TMalign), and secondary structure fractions.
- Writes clean CSVs to data_release/unconditional_benchmark/sampler_ablation_2x2/.
"""
import argparse
import glob
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TMALIGN_BIN = os.path.join(REPO_ROOT, "evaluations", "TMscore", "TMalign")
OUT_RELEASE = os.path.join(REPO_ROOT, "data_release", "unconditional_benchmark", "sampler_ablation_2x2")

ARM_SPECS = [
    ("cvode_50",       "CVODE",      50,   50),
    ("heun_pfode_25",  "PFODE-Heun", 25,   25),
    ("heun_pfode_50",  "PFODE-Heun", 50,   50),
    ("cvode_500",      "CVODE",     500,  500),
    ("heun_pfode_500", "PFODE-Heun",500,  500),
]


def parse_wallclock(arm_dir: str):
    wc_path = os.path.join(arm_dir, "wallclock.txt")
    total_sec = float("nan")
    if os.path.exists(wc_path):
        for line in open(wc_path):
            if line.startswith("elapsed_sec="):
                total_sec = float(line.strip().split("=", 1)[1])

    # Also check timing.csv written by Originflow_un.py (pure sampling time excluding model load)
    t_csvs = glob.glob(os.path.join(arm_dir, "gen", "**", "timing.csv"), recursive=True)
    pure_total_sec = float("nan")
    pure_per_sample = float("nan")
    if t_csvs:
        tdf = pd.read_csv(t_csvs[0])
        for col in ["sample_time", "elapsed_s", "time", "duration_sec", "total_time"]:
            if col in tdf.columns:
                pure_total_sec = float(tdf[col].sum())
                pure_per_sample = float(tdf[col].mean())
                break
    return total_sec, pure_total_sec, pure_per_sample


def run_tmalign_pair(pair):
    p1, p2 = pair
    try:
        res = subprocess.run(
            [TMALIGN_BIN, p1, p2],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        tms = re.findall(r"TM-score=\s*([0-9.]+)", res.stdout)
        if len(tms) >= 2:
            # Symmetric mean TM-score avoids length-asymmetry chaining (short helix inside long bundle)
            return 0.5 * (float(tms[0]) + float(tms[1]))
        elif len(tms) == 1:
            return float(tms[0])
    except Exception:
        pass
    return float("nan")


def compute_diversity(pdb_paths):
    """Compute mean pairwise TM-score and complete-linkage cluster ratio (TM>=0.5) among designable backbones."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform

    n = len(pdb_paths)
    if n == 0:
        return float("nan"), 0, float("nan")
    if n == 1:
        return 0.0, 1, 1.0

    pairs = []
    idx_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((pdb_paths[i], pdb_paths[j]))
            idx_pairs.append((i, j))

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        scores = list(ex.map(run_tmalign_pair, pairs))

    valid_scores = [s for s in scores if np.isfinite(s)]
    mean_tm = float(np.mean(valid_scores)) if valid_scores else float("nan")

    # Complete-linkage clustering at symmetric TM >= 0.50 (distance <= 0.50), matching Fig. 2E
    dist_mat = np.zeros((n, n), dtype=float)
    for (i, j), s in zip(idx_pairs, scores):
        d = max(0.0, 1.0 - (s if np.isfinite(s) else 0.0))
        dist_mat[i, j] = d
        dist_mat[j, i] = d
    Z = linkage(squareform(dist_mat), method="complete")
    labels = fcluster(Z, t=0.50, criterion="distance")
    n_clusters = int(len(set(labels)))
    cluster_ratio = n_clusters / n
    return mean_tm, n_clusters, cluster_ratio


def estimate_ca_ss_fractions(pdb_path: str):
    """Fast backbone CA-distance-based helix/strand/coil estimator (no external DSSP binary needed)."""
    ca = []
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    ca.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except Exception:
                    pass
    coords = np.asarray(ca, dtype=float)
    L = len(coords)
    if L < 5:
        return 0.0, 0.0, 1.0
    # Helix signature: d(i, i+2) ~ 5.4 A (4.8-6.1), d(i, i+3) ~ 5.1 A (4.4-6.0)
    # Strand signature: extended d(i, i+2) > 6.2 A and d(i, i+3) > 8.5 A
    is_h = np.zeros(L, dtype=bool)
    is_e = np.zeros(L, dtype=bool)
    for i in range(L - 3):
        d2 = np.linalg.norm(coords[i + 2] - coords[i])
        d3 = np.linalg.norm(coords[i + 3] - coords[i])
        if 4.6 <= d2 <= 6.2 and 4.2 <= d3 <= 6.2:
            is_h[i:i + 4] = True
        elif d2 >= 6.1 and d3 >= 8.2:
            is_e[i:i + 4] = True
    is_e = is_e & (~is_h)
    h_frac = float(is_h.mean())
    e_frac = float(is_e.mean())
    c_frac = max(0.0, 1.0 - h_frac - e_frac)
    return h_frac, e_frac, c_frac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation_dir", required=True)
    args = parser.parse_args()

    os.makedirs(OUT_RELEASE, exist_ok=True)
    summary_rows = []
    all_samples = []

    for arm_name, solver, steps, nfe in ARM_SPECS:
        arm_dir = os.path.join(args.ablation_dir, arm_name)
        info_csv = os.path.join(arm_dir, "eval_esmfold", "info.csv")
        if not os.path.exists(info_csv):
            print(f"[SKIP] Missing {info_csv}")
            continue

        df = pd.read_csv(info_csv)
        # Normalize column names
        col_map = {c.lower(): c for c in df.columns}
        c_dom = col_map.get("domain", df.columns[0])
        c_len = col_map.get("seqlen", col_map.get("length", None))
        c_tm = col_map.get("sctm", col_map.get("tm", None))
        c_rmsd = col_map.get("scrmsd", col_map.get("rmsd", None))
        c_plddt = col_map.get("plddt", None)

        df = df.copy()
        df["arm"] = arm_name
        df["solver"] = solver
        df["steps"] = steps
        df["nfe"] = nfe
        raw_n = len(df)
        # If an arm has >5 samples per length (e.g. cvode_50 n=80), save full table and
        # evaluate on the exact matched first-5-per-length (n=40) subset so all 5 arms match N=40.
        if c_len is not None and raw_n > 40:
            df.to_csv(os.path.join(OUT_RELEASE, f"{arm_name}_full{raw_n}_info.csv"), index=False)
            df = df.sort_values([c_len, c_dom]).groupby(c_len, as_index=False).head(5).reset_index(drop=True)

        n_tot = len(df)
        sctm = df[c_tm].astype(float)
        scrmsd = df[c_rmsd].astype(float)
        plddt = df[c_plddt].astype(float)

        succ_tm50 = (plddt >= 70.0) & (sctm >= 0.50)
        succ_tm70 = (plddt >= 70.0) & (sctm >= 0.70)
        succ_tm80 = (plddt >= 70.0) & (sctm >= 0.80)
        succ_rmsd2 = (scrmsd <= 2.0)
        succ_rmsd2_plddt = (plddt >= 70.0) & (scrmsd <= 2.0)

        # Match designable PDB paths for diversity & SS
        pdb_dir = os.path.join(arm_dir, "pdbs")
        pdb_map = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(pdb_dir, "*.pdb"))}

        succ_pdbs = []
        h_list, e_list, c_list = [], [], []
        for idx, row in df.iterrows():
            dom = str(row[c_dom])
            p = pdb_map.get(dom)
            if p is None:
                # fallback match by substring
                for k, v in pdb_map.items():
                    if dom in k or k in dom:
                        p = v
                        break
            if p is not None:
                hf, ef, cf = estimate_ca_ss_fractions(p)
                h_list.append(hf); e_list.append(ef); c_list.append(cf)
                if bool(succ_tm50.loc[idx]):
                    succ_pdbs.append(p)

        mean_pair_tm, n_clusters, cluster_ratio = compute_diversity(succ_pdbs)
        wall_total, pure_total, pure_per_sample = parse_wallclock(arm_dir)

        summary_rows.append({
            "Arm": arm_name,
            "Solver": solver,
            "Steps": steps,
            "NFE": nfe,
            "N_samples": n_tot,
            "Wallclock_Total_s": round(wall_total, 2),
            "Wallclock_s_per_backbone": round(wall_total / max(raw_n, 1), 3),
            "Pure_Sampling_s_per_backbone": round(pure_per_sample, 3) if np.isfinite(pure_per_sample) else np.nan,
            "Mean_scTM": round(float(sctm.mean()), 4),
            "Mean_scRMSD_A": round(float(scrmsd.mean()), 3),
            "Mean_pLDDT": round(float(plddt.mean()), 2),
            "Succ_pLDDT70_scTM50_pct": round(float(succ_tm50.mean() * 100.0), 2),
            "Succ_pLDDT70_scTM70_pct": round(float(succ_tm70.mean() * 100.0), 2),
            "Succ_pLDDT70_scTM80_pct": round(float(succ_tm80.mean() * 100.0), 2),
            "Succ_scRMSD_le2A_pct": round(float(succ_rmsd2.mean() * 100.0), 2),
            "Succ_pLDDT70_scRMSD_le2A_pct": round(float(succ_rmsd2_plddt.mean() * 100.0), 2),
            "N_Designable_TM50": len(succ_pdbs),
            "Designable_Mean_Pairwise_TM": round(mean_pair_tm, 4) if np.isfinite(mean_pair_tm) else np.nan,
            "Designable_Clusters_TM05": n_clusters,
            "Designable_Diversity_Ratio": round(cluster_ratio, 4) if np.isfinite(cluster_ratio) else np.nan,
            "Mean_Helix_Frac": round(float(np.mean(h_list)), 3) if h_list else np.nan,
            "Mean_Strand_Frac": round(float(np.mean(e_list)), 3) if e_list else np.nan,
            "Mean_Coil_Frac": round(float(np.mean(c_list)), 3) if c_list else np.nan,
        })

        # Save per-arm info.csv into release dir
        df.to_csv(os.path.join(OUT_RELEASE, f"{arm_name}_info.csv"), index=False)
        all_samples.append(df)

    sum_df = pd.DataFrame(summary_rows)
    sum_path = os.path.join(OUT_RELEASE, "sampler_ablation_summary.csv")
    sum_df.to_csv(sum_path, index=False)
    if all_samples:
        pd.concat(all_samples, ignore_index=True).to_csv(
            os.path.join(OUT_RELEASE, "sampler_ablation_all_samples.csv"), index=False
        )
    print("\n=== CONTROLLED 2x2 + MATCHED-NFE SAMPLER ABLATION SUMMARY ===")
    print(sum_df.to_string(index=False))
    print(f"\nSaved -> {sum_path}")


if __name__ == "__main__":
    main()
