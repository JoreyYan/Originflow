#!/usr/bin/env python3
"""Exact per-condition and aggregated breakdown for joint Motif + SS conditioning (Fig. 3F).

Addresses Reviewer 1 Major Comment #2:
Clarifies exact denominators (100 samples per SS/length specification; 3 specifications for 1CLL = 300,
6 specifications for 1YCR = 600, 2 specifications for 1MM9 = 200, plus 5 for 1FNA = 500) and computes
exact counts and percentages across multiple RMSD/pLDDT criteria.
"""
import os
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IN_CSV = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "motif_ss_all_designs_summary.csv")
OUT_FOLDER = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "motif_ss_per_condition_breakdown.csv")
OUT_DOMAIN = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "motif_ss_exact_domain_summary.csv")


def summarize(g: pd.DataFrame) -> dict:
    n = len(g)
    ok_1a = int(((g["plddt"] > 70) & (g["rmsd"] < 1.0)).sum())
    ok_2a = int(((g["plddt"] > 70) & (g["rmsd"] < 2.0)).sum())
    ok_ca_2a = int(((g["plddt"] > 70) & (g["ca_rmsd"] < 2.0)).sum())
    return {
        "n_samples": n,
        "plddt_gt70_rmsd_lt1_count": ok_1a,
        "plddt_gt70_rmsd_lt1_pct": round(100.0 * ok_1a / n, 2),
        "plddt_gt70_rmsd_lt2_count": ok_2a,
        "plddt_gt70_rmsd_lt2_pct": round(100.0 * ok_2a / n, 2),
        "plddt_gt70_carmsd_lt2_count": ok_ca_2a,
        "plddt_gt70_carmsd_lt2_pct": round(100.0 * ok_ca_2a / n, 2),
        "best_plddt": round(float(g["plddt"].max()), 2),
        "min_rmsd": round(float(g["rmsd"].min()), 3),
        "mean_plddt": round(float(g["plddt"].mean()), 2),
        "mean_rmsd": round(float(g["rmsd"].mean()), 3),
    }


def main():
    df = pd.read_csv(IN_CSV)

    # Per-condition breakdown (each folder = 100 designs)
    f_rows = []
    for (dom, fol), g in df.groupby(["domain", "folder"]):
        r = {"domain": dom.upper(), "condition_folder": fol}
        r.update(summarize(g))
        f_rows.append(r)
    df_f = pd.DataFrame(f_rows)
    df_f.to_csv(OUT_FOLDER, index=False)

    # Per-domain aggregated breakdown
    d_rows = []
    for dom, g in df.groupby("domain"):
        r = {
            "domain": dom.upper(),
            "n_conditions": int(g["folder"].nunique()),
            "samples_per_condition": 100,
        }
        r.update(summarize(g))
        d_rows.append(r)
    df_d = pd.DataFrame(d_rows)
    df_d.to_csv(OUT_DOMAIN, index=False)

    print("=== AGGREGATED PER-MOTIF SUMMARY (Exact Denominators) ===")
    print(df_d[["domain", "n_conditions", "n_samples", "plddt_gt70_rmsd_lt1_count", "plddt_gt70_rmsd_lt1_pct",
                "plddt_gt70_rmsd_lt2_count", "plddt_gt70_rmsd_lt2_pct", "best_plddt", "min_rmsd"]].to_string(index=False))
    print("\n=== PER-CONDITION BREAKDOWN (100 samples each) ===")
    print(df_f[["domain", "condition_folder", "n_samples", "plddt_gt70_rmsd_lt1_count",
                "plddt_gt70_rmsd_lt2_count", "best_plddt", "min_rmsd"]].to_string(index=False))


if __name__ == "__main__":
    main()
