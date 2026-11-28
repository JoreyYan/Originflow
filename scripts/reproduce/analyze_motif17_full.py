#!/usr/bin/env python3
"""Evaluate full 17-Motif benchmark outputs: Motif RMSD + Full-Scaffold Refold Consistency.

Addresses Reviewer 1 Major Comment #2:
- For every generated scaffold across all 17 benchmark motifs (100 samples each),
  combines:
    1) Motif preservation: exact Kabsch C-alpha & backbone (N,CA,C) RMSD between
       native motif coordinates and the best ESMFold refold (and generated backbone).
    2) Full-scaffold refold consistency: scTM, scRMSD, pLDDT, pAE between the
       generated scaffold and its ProteinMPNN + ESMFold v1 refolded structure.
- Reports per-task success counts/fractions under both:
    (a) Standard criterion: pLDDT > 70 & motif_RMSD < 1.0 A
    (b) Joint motif + full-scaffold criterion: pLDDT > 70 & motif_RMSD < 1.0 A &
        full-scaffold scTM >= 0.50 (and scRMSD <= 2.0 A).
- Writes tidy CSVs to data_release/motif_and_ss/motif17_full_rerun/.
"""
import argparse
import glob
import os
import re
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_RELEASE = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "motif17_full_rerun")


def extract_bb_coords(pdb_path: str):
    """Extract (L, 3, 3) backbone N, CA, C coordinates and (L, 3) CA coords ordered by residue."""
    res_atoms = {}
    order = []
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in ("N", "CA", "C"):
                continue
            chain = line[21]
            resseq = line[22:27].strip()
            key = (chain, resseq)
            if key not in res_atoms:
                res_atoms[key] = {}
                order.append(key)
            try:
                xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                res_atoms[key][atom] = xyz
            except Exception:
                pass
    ca_list = []
    bb_list = []
    for k in order:
        d = res_atoms[k]
        if "CA" in d:
            ca_list.append(d["CA"])
            n_xyz = d.get("N", d["CA"])
            c_xyz = d.get("C", d["CA"])
            bb_list.append([n_xyz, d["CA"], c_xyz])
    return np.asarray(ca_list, dtype=float), np.asarray(bb_list, dtype=float)


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Exact Kabsch RMSD between two (N, 3) point sets."""
    if len(P) == 0 or len(P) != len(Q):
        return float("nan")
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    P_rot = Pc @ R.T
    diff = P_rot - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def analyze_case(case_dir: str, eval_dir: str):
    domain = os.path.basename(case_dir).split("__")[0]
    info_csv = os.path.join(eval_dir, "info.csv")
    if not os.path.exists(info_csv):
        return None, None

    info_df = pd.read_csv(info_csv)
    col_map = {c.lower(): c for c in info_df.columns}
    c_dom = col_map.get("domain", info_df.columns[0])
    c_len = col_map.get("seqlen", None)
    c_tm = col_map.get("sctm", col_map.get("tm", None))
    c_rmsd = col_map.get("scrmsd", col_map.get("rmsd", None))
    c_plddt = col_map.get("plddt", None)
    c_pae = col_map.get("pae", None)

    native_pdb = os.path.join(case_dir, "native", f"{domain}_motif_native.pdb")
    native_mask_path = os.path.join(case_dir, "motif_masks", f"{domain}_motif_native_mask.npy")
    nat_ca, nat_bb = extract_bb_coords(native_pdb)
    nat_mask = np.loadtxt(native_mask_path).ravel() > 0.5
    nat_motif_ca = nat_ca[nat_mask[:len(nat_ca)]]
    nat_motif_bb = nat_bb[nat_mask[:len(nat_bb)]].reshape(-1, 3)

    # Locate best ESMFold refolded PDBs (in designs/ or structures/)
    designs_dir = os.path.join(eval_dir, "designs")
    structs_dir = os.path.join(eval_dir, "structures")

    rows = []
    for _, r in info_df.iterrows():
        dom_name = str(r[c_dom])
        mask_path = os.path.join(case_dir, "motif_masks", f"{dom_name}_mask.npy")
        gen_pdb = os.path.join(case_dir, f"{dom_name}.pdb")

        # Find best refolded structure (designs/<dom_name>.pdb or best among structures/<dom_name>_*.pdb)
        refold_candidates = []
        cand_best = os.path.join(designs_dir, f"{dom_name}.pdb")
        if os.path.exists(cand_best):
            refold_candidates.append(cand_best)
        refold_candidates.extend(sorted(glob.glob(os.path.join(structs_dir, f"{dom_name}_*.pdb"))))

        gen_motif_ca_rmsd = float("nan")
        best_refold_motif_ca_rmsd = float("nan")
        best_refold_motif_bb_rmsd = float("nan")

        if os.path.exists(mask_path):
            dmask = np.loadtxt(mask_path).ravel() > 0.5
            if os.path.exists(gen_pdb):
                gca, _ = extract_bb_coords(gen_pdb)
                if len(gca) == len(dmask) and int(dmask.sum()) == len(nat_motif_ca):
                    gen_motif_ca_rmsd = kabsch_rmsd(gca[dmask], nat_motif_ca)

            for rp in refold_candidates:
                rca, rbb = extract_bb_coords(rp)
                if len(rca) == len(dmask) and int(dmask.sum()) == len(nat_motif_ca):
                    ca_r = kabsch_rmsd(rca[dmask], nat_motif_ca)
                    bb_r = kabsch_rmsd(rbb[dmask].reshape(-1, 3), nat_motif_bb)
                    if not np.isfinite(best_refold_motif_ca_rmsd) or ca_r < best_refold_motif_ca_rmsd:
                        best_refold_motif_ca_rmsd = ca_r
                        best_refold_motif_bb_rmsd = bb_r

        plddt = float(r[c_plddt])
        sctm = float(r[c_tm])
        scrmsd = float(r[c_rmsd])
        pae = float(r[c_pae]) if c_pae else float("nan")
        seqlen = int(r[c_len]) if c_len else -1

        rows.append({
            "Task": domain.upper(),
            "Design": dom_name,
            "Length": seqlen,
            "pLDDT": round(plddt, 2),
            "pAE": round(pae, 2) if np.isfinite(pae) else np.nan,
            "Scaffold_scTM": round(sctm, 4),
            "Scaffold_scRMSD_A": round(scrmsd, 3),
            "Gen_Motif_CA_RMSD_A": round(gen_motif_ca_rmsd, 3) if np.isfinite(gen_motif_ca_rmsd) else np.nan,
            "Refold_Motif_CA_RMSD_A": round(best_refold_motif_ca_rmsd, 3) if np.isfinite(best_refold_motif_ca_rmsd) else np.nan,
            "Refold_Motif_BB_RMSD_A": round(best_refold_motif_bb_rmsd, 3) if np.isfinite(best_refold_motif_bb_rmsd) else np.nan,
            "Pass_Motif_Standard": bool((plddt > 70.0) and np.isfinite(best_refold_motif_ca_rmsd) and (best_refold_motif_ca_rmsd < 1.0)),
            "Pass_Motif_and_scTM05": bool((plddt > 70.0) and np.isfinite(best_refold_motif_ca_rmsd) and (best_refold_motif_ca_rmsd < 1.0) and (sctm >= 0.50)),
            "Pass_Motif_and_scRMSD2": bool((plddt > 70.0) and np.isfinite(best_refold_motif_ca_rmsd) and (best_refold_motif_ca_rmsd < 1.0) and (scrmsd <= 2.0)),
        })

    cdf = pd.DataFrame(rows)
    n = len(cdf)
    pass_std = cdf["Pass_Motif_Standard"]
    summary = {
        "Task": domain.upper(),
        "N_samples": n,
        "Success_Motif_Count": int(pass_std.sum()),
        "Success_Motif_Pct": round(float(pass_std.mean() * 100.0), 1),
        "Success_Motif_and_scTM05_Count": int(cdf["Pass_Motif_and_scTM05"].sum()),
        "Success_Motif_and_scTM05_Pct": round(float(cdf["Pass_Motif_and_scTM05"].mean() * 100.0), 1),
        "Success_Motif_and_scRMSD2_Count": int(cdf["Pass_Motif_and_scRMSD2"].sum()),
        "Success_Motif_and_scRMSD2_Pct": round(float(cdf["Pass_Motif_and_scRMSD2"].mean() * 100.0), 1),
        "Mean_Scaffold_scTM_all": round(float(cdf["Scaffold_scTM"].mean()), 3),
        "Mean_Scaffold_scTM_on_Success": round(float(cdf.loc[pass_std, "Scaffold_scTM"].mean()), 3) if pass_std.any() else np.nan,
        "Mean_Scaffold_scRMSD_on_Success": round(float(cdf.loc[pass_std, "Scaffold_scRMSD_A"].mean()), 2) if pass_std.any() else np.nan,
        "Min_Motif_CA_RMSD_A": round(float(cdf["Refold_Motif_CA_RMSD_A"].min()), 3),
        "Max_pLDDT": round(float(cdf["pLDDT"].max()), 2),
    }
    return summary, cdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motif_run_dir", required=True, help="Directory containing *__motif_scaffolding folders")
    parser.add_argument("--eval_root", required=True, help="Directory containing per-task eval_esmfold outputs")
    args = parser.parse_args()

    os.makedirs(OUT_RELEASE, exist_ok=True)
    case_dirs = sorted(glob.glob(os.path.join(args.motif_run_dir, "*__motif_scaffolding")))
    summaries = []
    all_dfs = []
    for cdir in case_dirs:
        domain = os.path.basename(cdir).split("__")[0]
        edir = os.path.join(args.eval_root, domain)
        s, df = analyze_case(cdir, edir)
        if s is not None:
            summaries.append(s)
            all_dfs.append(df)

    sum_df = pd.DataFrame(summaries).sort_values("Success_Motif_Count", ascending=False)
    sum_csv = os.path.join(OUT_RELEASE, "motif17_full_summary_with_scaffold_sc.csv")
    sum_df.to_csv(sum_csv, index=False)
    if all_dfs:
        pd.concat(all_dfs, ignore_index=True).to_csv(
            os.path.join(OUT_RELEASE, "motif17_all_1700_designs.csv"), index=False
        )
    print("=== 17-MOTIF FULL BENCHMARK SUMMARY (MOTIF RMSD + FULL-SCAFFOLD scTM/scRMSD) ===")
    print(sum_df.to_string(index=False))
    print(f"\nSolved (>=1 pass standard): {(sum_df['Success_Motif_Count']>0).sum()}/{len(sum_df)}")
    print(f"Solved (>=1 pass motif + scTM>=0.5): {(sum_df['Success_Motif_and_scTM05_Count']>0).sum()}/{len(sum_df)}")
    print(f"Saved -> {sum_csv}")


if __name__ == "__main__":
    main()
