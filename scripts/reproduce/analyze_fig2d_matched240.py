#!/usr/bin/env python3
"""Verify Fig. 2D / 2E / 2F unconditional benchmark numbers across thresholds and sample sizes.

Addresses Reviewer 2 Comment 2(1) and Reviewer 1 Major Comment #1:
- Audits the exact source CSVs used for Fig. 2D (600 aa scTM curves), Fig. 2E (diversity),
  Fig. 2F (length-stratified success), and novelty summaries.
- Explicitly tabulates sample sizes (N=360 vs N=240 vs N=260), threshold-dependent rankings
  (scTM >= 0.50 vs 0.60, 0.70, 0.80, 0.90), and length-capped subsets (<=400 aa, <=500 aa, <=600 aa)
  so manuscript prose matches every curve exactly.
"""
import argparse
import os
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH_DIR = os.path.join(REPO_ROOT, "data_release", "unconditional_benchmark")
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--extra_bench_dir", default=os.environ.get("ORIGINFLOW_EXTRA_BENCH_DIR", ""))
_args, _ = _parser.parse_known_args()
EVA_FIG1 = _args.extra_bench_dir
OUT_CSV = os.path.join(BENCH_DIR, "fig2d_verified_comparison.csv")


def main():
    p600 = os.path.join(BENCH_DIR, "success_rate_vs_threshold_sctm_600aa.csv")
    df600 = pd.read_csv(p600)
    df600["threshold"] = df600["threshold"].round(2)

    print("=== FIG. 2D (<=600 aa, pLDDT>=70) EXACT SUCCESS RATE MATRIX ===")
    piv = df600.pivot_table(index="label", columns="threshold", values="success_rate")
    totals = df600.groupby("label")["total"].first()
    piv.insert(0, "N_total", totals)
    piv_pct = piv.copy()
    for c in piv_pct.columns:
        if c != "N_total":
            piv_pct[c] = (piv_pct[c] * 100.0).round(2)
    print(piv_pct.sort_values(0.50, ascending=False).to_string())

    # Save tidy verified table
    df600["success_pct"] = (df600["success_rate"] * 100.0).round(2)
    df600.to_csv(OUT_CSV, index=False)
    print(f"\nSaved -> {OUT_CSV}")

    # Check <=400aa and <=500aa tables if available in legacy eva/fig1
    for tag, fname in [("<=400 aa (scTM)", "success_rate_vs_threshold_sctm_400aa.csv"),
                       ("<=500 aa (scTM)", "success_rate_vs_threshold_sctm_500aa.csv"),
                       ("<=400 aa (scRMSD)", "success_rate_vs_threshold_scrmsd_400aa.csv")]:
        fp = os.path.join(EVA_FIG1, fname)
        if os.path.exists(fp):
            d = pd.read_csv(fp)
            d["threshold"] = d["threshold"].round(2)
            pv = d.pivot_table(index="label", columns="threshold", values="success_rate") * 100.0
            pv.insert(0, "N_total", d.groupby("label")["total"].first())
            print(f"\n=== {tag} ({fname}) ===")
            print(pv.round(2).to_string())

    # Check diversity at key thresholds
    pdiv = os.path.join(BENCH_DIR, "diversity_on_success_vs_threshold_sctm_600aa.csv")
    if os.path.exists(pdiv):
        ddiv = pd.read_csv(pdiv)
        print("\n=== FIG. 2E DIVERSITY ON SUCCESS (<=600 aa) ===")
        print(ddiv.head(20).to_string(index=False))

    # Check length-stratified success if present
    plen = os.path.join(EVA_FIG1, "success_rate_vs_length.csv")
    if os.path.exists(plen):
        dlen = pd.read_csv(plen)
        print("\n=== SUCCESS RATE VS LENGTH ===")
        print(dlen.to_string(index=False))

    # Check novelty summary
    pnov = os.path.join(BENCH_DIR, "novelty_merged_summary.csv")
    if os.path.exists(pnov):
        dnov = pd.read_csv(pnov)
        print("\n=== NOVELTY SUMMARY (Presampled N=240) ===")
        print(dnov.to_string(index=False))


if __name__ == "__main__":
    main()
