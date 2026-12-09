#!/usr/bin/env python3
"""Evaluate full 17-Motif benchmark outputs with strictly paired per-sequence metrics.

Addresses Reviewer 1 Major Comment #2:
- For every generated scaffold across all 17 benchmark motifs (up to 100 samples/task)
  and each of its 8 ProteinMPNN + ESMFold v1 refolded structures, evaluates that exact
  refold's OWN paired 4-tuple:
      (own_pLDDT, own_motif_CA_RMSD, own_scaffold_scTM, own_scaffold_scRMSD)
  with ZERO mixing of metrics across different sequences.
- Extracts native motif coordinates in the EXACT segment order from examples/motif_17_unique.csv
  and handles multi-chain sorted-chain complexes (6VW1: RBD target + ACE2 motif scaffold).
- Reports per-task success counts/fractions under:
    (1) Standard motif criterion:       pLDDT > 70 & motif_CA_RMSD < 1.0 A
    (2) Joint motif + scaffold scTM:    pLDDT > 70 & motif_CA_RMSD < 1.0 A & scTM >= 0.50
    (3) Joint motif + scaffold scRMSD:  pLDDT > 70 & motif_CA_RMSD < 1.0 A & scRMSD <= 2.0 A
- Writes tidy CSVs to data_release/motif_and_ss/motif17_full_rerun/.
"""
import argparse
import glob
import os
import re
import sys
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data import utils as du
from data.m2 import MotifSamplerMultiChain
from help.test_process_mc_input import process_input

OUT_RELEASE = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "motif17_full_rerun")
MOTIF_CSV = os.path.join(REPO_ROOT, "examples", "motif_17_unique.csv")
PKL_DIR = os.path.join(REPO_ROOT, "examples", "rf_pdb_pkl")


def extract_bb_coords(pdb_path: str):
    res_atoms = {}
    order = []
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in ("N", "CA", "C"):
                continue
            key = (line[21], line[22:27].strip())
            if key not in res_atoms:
                res_atoms[key] = {}
                order.append(key)
            try:
                res_atoms[key][atom] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            except Exception:
                pass
    ca_list, bb_list = [], []
    for k in order:
        d = res_atoms[k]
        if "CA" in d:
            ca_list.append(d["CA"])
            bb_list.append([d.get("N", d["CA"]), d["CA"], d.get("C", d["CA"])])
    return np.asarray(ca_list, dtype=float), np.asarray(bb_list, dtype=float)


def get_chain_plddt(pdb_path: str, chain_id: str = None) -> float:
    vals = []
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                if chain_id is None or line[21] == chain_id:
                    try:
                        vals.append(float(line[60:66]))
                    except Exception:
                        pass
    if not vals:
        return float("nan")
    m = float(np.mean(vals))
    return m * 100.0 if m <= 1.0 else m


def parse_tmscore_txt(txt_path: str):
    """Return (scTM, scRMSD) from TMscore output file."""
    if not os.path.exists(txt_path):
        return float("nan"), float("nan")
    sctm, scrmsd = float("nan"), float("nan")
    with open(txt_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("RMSD of"):
                m = re.search(r"=\s*([0-9.]+)", line)
                if m:
                    scrmsd = float(m.group(1))
            elif line.startswith("TM-score"):
                m = re.search(r"=\s*([0-9.]+)", line)
                if m:
                    sctm = float(m.group(1))
    return sctm, scrmsd


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    if len(P) == 0 or len(P) != len(Q):
        return float("nan")
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T
    diff = (Pc @ R.T) - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def get_ordered_native_motif_coords(domain: str, input_str: str):
    ref_data = du.read_pkl(os.path.join(PKL_DIR, f"{domain.lower()}.pkl"))
    sampler = MotifSamplerMultiChain(input_str)
    final_output = sampler.get_final_output()
    init_motif, fixed_mask, _, _, _ = process_input(final_output, ref_data)
    m = fixed_mask.numpy() > 0.5
    nat_ca = np.asarray(init_motif[m, 1, :], dtype=float)
    nat_bb = np.asarray(init_motif[m][:, [0, 1, 2], :], dtype=float).reshape(-1, 3)
    return nat_ca, nat_bb


def analyze_case(case_dir: str, eval_dir: str, input_map: dict):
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

    input_str = input_map.get(domain.lower())
    nat_motif_ca, nat_motif_bb = get_ordered_native_motif_coords(domain, input_str)

    structs_dir = os.path.join(eval_dir, "structures")
    scores_dir = os.path.join(eval_dir, "scores")

    rows = []
    for _, r in info_df.iterrows():
        dom_name = str(r[c_dom])
        mask_path = os.path.join(case_dir, "motif_masks", f"{dom_name}_mask.npy")
        cm_path = os.path.join(case_dir, "motif_masks", f"{dom_name}_Chain_mask.npy")
        gen_pdb = os.path.join(case_dir, f"{dom_name}.pdb")

        dmask_raw = np.loadtxt(mask_path).ravel() > 0.5
        is_multichain = False
        eval_mask = dmask_raw
        target_nat_ca = nat_motif_ca
        target_nat_bb = nat_motif_bb

        if os.path.exists(cm_path):
            cm_raw = np.loadtxt(cm_path).ravel()
            uniq_c = sorted(set(cm_raw))
            if len(uniq_c) > 1 and len(cm_raw) == len(dmask_raw):
                is_multichain = True
                scaffold_cid = min(uniq_c, key=lambda c: float(dmask_raw[cm_raw == c].mean()))
                order = np.argsort(cm_raw, kind="stable")
                eval_mask = (dmask_raw & (cm_raw == scaffold_cid))[order]
                nat_sel = (cm_raw[dmask_raw] == scaffold_cid)
                if len(nat_sel) == len(nat_motif_ca):
                    target_nat_ca = nat_motif_ca[nat_sel]
                    target_nat_bb = nat_motif_bb.reshape(-1, 3, 3)[nat_sel].reshape(-1, 3)

        gen_motif_ca_rmsd = float("nan")
        if os.path.exists(gen_pdb):
            gca, _ = extract_bb_coords(gen_pdb)
            if len(gca) == len(eval_mask) and int(eval_mask.sum()) == len(target_nat_ca):
                gen_motif_ca_rmsd = kabsch_rmsd(gca[eval_mask], target_nat_ca)

        # Strictly paired per-sequence evaluation across all 8 refolds
        # Compare two selection protocols:
        #   - Criterion B (standard best-of-8 paired, RFdiffusion/EvoDiff): >=1 of 8 refolds passes its own paired tuple
        #   - Criterion A (legacy pipeline_pdb.py L545-583): pick the single refold with min whole-structure scRMSD first, then check motif & pLDDT on that 1 sequence only
        refolds = sorted(glob.glob(os.path.join(structs_dir, f"{dom_name}-resample_*.pdb")))
        best_seq = None  # tuple: (rank_tuple, plddt, ca_r, bb_r, sctm, scrmsd)
        min_scrmsd_seq = None  # tuple: (scrmsd_for_pick, plddt, ca_r, bb_r, sctm, scrmsd, ok_std, ok_tm05, ok_rmsd2)
        pass_std_any = False
        pass_tm05_any = False
        pass_rmsd2_any = False
        pass_whole_plddt_any = False
        min_scrmsd_whole_plddt_ok = False

        for rp in refolds:
            stem = os.path.splitext(os.path.basename(rp))[0]
            sctm_i, scrmsd_i = parse_tmscore_txt(os.path.join(scores_dir, f"{stem}.txt"))
            plddt_i = get_chain_plddt(rp, "A" if is_multichain else None)
            plddt_whole_i = get_chain_plddt(rp, None)
            rca, rbb = extract_bb_coords(rp)
            if len(rca) != len(eval_mask) or int(eval_mask.sum()) != len(target_nat_ca):
                continue
            ca_r = kabsch_rmsd(rca[eval_mask], target_nat_ca)
            bb_r = kabsch_rmsd(rbb[eval_mask].reshape(-1, 3), target_nat_bb)

            ok_std = bool(np.isfinite(plddt_i) and plddt_i > 70.0 and np.isfinite(ca_r) and ca_r < 1.0)
            ok_tm05 = bool(ok_std and np.isfinite(sctm_i) and sctm_i >= 0.50)
            ok_rmsd2 = bool(ok_std and np.isfinite(scrmsd_i) and scrmsd_i <= 2.0)
            ok_whole_std = bool(np.isfinite(plddt_whole_i) and plddt_whole_i > 70.0 and np.isfinite(ca_r) and ca_r < 1.0)

            pass_std_any = pass_std_any or ok_std
            pass_tm05_any = pass_tm05_any or ok_tm05
            pass_rmsd2_any = pass_rmsd2_any or ok_rmsd2
            pass_whole_plddt_any = pass_whole_plddt_any or ok_whole_std

            # Criterion A selector: single refold minimizing TMscore whole-structure scRMSD
            pick_key = scrmsd_i if np.isfinite(scrmsd_i) else 9999.0
            if min_scrmsd_seq is None or pick_key < min_scrmsd_seq[0]:
                min_scrmsd_seq = (pick_key, plddt_i, ca_r, bb_r, sctm_i, scrmsd_i, ok_std, ok_tm05, ok_rmsd2, ok_whole_std)

            # Criterion B representative selector: prioritize passing strict -> standard -> lowest motif RMSD
            rank = (int(ok_rmsd2), int(ok_tm05), int(ok_std), -ca_r if np.isfinite(ca_r) else -999.0)
            if best_seq is None or rank > best_seq[0]:
                best_seq = (rank, plddt_i, ca_r, bb_r, sctm_i, scrmsd_i)

        if best_seq is not None:
            _, plddt, ca_r, bb_r, sctm, scrmsd = best_seq
        else:
            plddt = float(r[c_plddt])
            sctm = float(r[c_tm])
            scrmsd = float(r[c_rmsd])
            ca_r = bb_r = float("nan")

        if min_scrmsd_seq is not None:
            _, plddt_a, ca_r_a, _, sctm_a, scrmsd_a, critA_std, critA_tm05, critA_rmsd2, min_scrmsd_whole_plddt_ok = min_scrmsd_seq
        else:
            plddt_a = ca_r_a = sctm_a = scrmsd_a = float("nan")
            critA_std = critA_tm05 = critA_rmsd2 = False

        seqlen = int(r[c_len]) if c_len else -1
        rows.append({
            "Task": domain.upper(),
            "Design": dom_name,
            "Length": seqlen,
            "pLDDT": round(plddt, 2) if np.isfinite(plddt) else np.nan,
            "Scaffold_scTM": round(sctm, 4) if np.isfinite(sctm) else np.nan,
            "Scaffold_scRMSD_A": round(scrmsd, 3) if np.isfinite(scrmsd) else np.nan,
            "Gen_Motif_CA_RMSD_A": round(gen_motif_ca_rmsd, 3) if np.isfinite(gen_motif_ca_rmsd) else np.nan,
            "Refold_Motif_CA_RMSD_A": round(ca_r, 3) if np.isfinite(ca_r) else np.nan,
            "Refold_Motif_BB_RMSD_A": round(bb_r, 3) if np.isfinite(bb_r) else np.nan,
            "Pass_Motif_Standard": pass_std_any,
            "Pass_Motif_and_scTM05": pass_tm05_any,
            "Pass_Motif_and_scRMSD2": pass_rmsd2_any,
            "CritA_pLDDT": round(plddt_a, 2) if np.isfinite(plddt_a) else np.nan,
            "CritA_Scaffold_scTM": round(sctm_a, 4) if np.isfinite(sctm_a) else np.nan,
            "CritA_Scaffold_scRMSD_A": round(scrmsd_a, 3) if np.isfinite(scrmsd_a) else np.nan,
            "CritA_Refold_Motif_CA_RMSD_A": round(ca_r_a, 3) if np.isfinite(ca_r_a) else np.nan,
            "CritA_Pass_Motif_Standard": critA_std,
            "CritA_Pass_Motif_and_scTM05": critA_tm05,
            "CritA_Pass_Motif_and_scRMSD2": critA_rmsd2,
            "Pass_WholeComplex_pLDDT_CritB": pass_whole_plddt_any,
            "Pass_WholeComplex_pLDDT_CritA": min_scrmsd_whole_plddt_ok,
        })

    cdf = pd.DataFrame(rows)
    n = len(cdf)
    pass_std = cdf["Pass_Motif_Standard"]
    critA_pass = cdf["CritA_Pass_Motif_Standard"]
    summary = {
        "Task": domain.upper(),
        "N_samples": n,
        # Criterion B (strictly paired best-of-8, RFdiffusion / EvoDiff standard)
        "Success_Motif_Count": int(pass_std.sum()),
        "Success_Motif_Pct": round(float(pass_std.mean() * 100.0), 1),
        "Success_Motif_and_scTM05_Count": int(cdf["Pass_Motif_and_scTM05"].sum()),
        "Success_Motif_and_scTM05_Pct": round(float(cdf["Pass_Motif_and_scTM05"].mean() * 100.0), 1),
        "Success_Motif_and_scRMSD2_Count": int(cdf["Pass_Motif_and_scRMSD2"].sum()),
        "Success_Motif_and_scRMSD2_Pct": round(float(cdf["Pass_Motif_and_scRMSD2"].mean() * 100.0), 1),
        # Criterion A (legacy pipeline_pdb.py single min-scRMSD sequence selection)
        "CritA_Success_Motif_Count": int(critA_pass.sum()),
        "CritA_Success_Motif_Pct": round(float(critA_pass.mean() * 100.0), 1),
        "CritA_Success_Motif_and_scTM05_Count": int(cdf["CritA_Pass_Motif_and_scTM05"].sum()),
        "CritA_Success_Motif_and_scTM05_Pct": round(float(cdf["CritA_Pass_Motif_and_scTM05"].mean() * 100.0), 1),
        "CritA_Success_Motif_and_scRMSD2_Count": int(cdf["CritA_Pass_Motif_and_scRMSD2"].sum()),
        "CritA_Success_Motif_and_scRMSD2_Pct": round(float(cdf["CritA_Pass_Motif_and_scRMSD2"].mean() * 100.0), 1),
        # Shared scaffold quality statistics (Criterion B)
        "Mean_Scaffold_scTM_all": round(float(cdf["Scaffold_scTM"].mean()), 3),
        "Mean_Scaffold_scTM_on_Success": round(float(cdf.loc[pass_std, "Scaffold_scTM"].mean()), 3) if pass_std.any() else np.nan,
        "Mean_Scaffold_scRMSD_on_Success": round(float(cdf.loc[pass_std, "Scaffold_scRMSD_A"].mean()), 2) if pass_std.any() else np.nan,
        "CritA_Mean_Scaffold_scTM_on_Success": round(float(cdf.loc[critA_pass, "CritA_Scaffold_scTM"].mean()), 3) if critA_pass.any() else np.nan,
        "Min_Motif_CA_RMSD_A": round(float(cdf["Refold_Motif_CA_RMSD_A"].min()), 3),
        "Max_pLDDT": round(float(cdf["pLDDT"].max()), 2),
    }
    return summary, cdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motif_run_dir", required=True)
    parser.add_argument("--eval_root", required=True)
    args = parser.parse_args()

    os.makedirs(OUT_RELEASE, exist_ok=True)
    csv_df = pd.read_csv(MOTIF_CSV)
    input_map = {str(r["Name"]).lower(): str(r["Input"]) for _, r in csv_df.iterrows()}

    case_dirs = sorted(glob.glob(os.path.join(args.motif_run_dir, "*__motif_scaffolding")))
    summaries, all_dfs = [], []
    for cdir in case_dirs:
        domain = os.path.basename(cdir).split("__")[0]
        edir = os.path.join(args.eval_root, domain)
        s, df = analyze_case(cdir, edir, input_map)
        if s is not None:
            summaries.append(s)
            all_dfs.append(df)

    sum_df = pd.DataFrame(summaries).sort_values("Success_Motif_Pct", ascending=False)
    sum_csv = os.path.join(OUT_RELEASE, "motif17_full_summary_with_scaffold_sc.csv")
    sum_df.to_csv(sum_csv, index=False)
    full_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    if not full_df.empty:
        full_df.to_csv(
            os.path.join(OUT_RELEASE, "motif17_all_1700_designs.csv"), index=False
        )
    print("=== 17-MOTIF FULL BENCHMARK SUMMARY (N=100 PER TASK, CRITERION B vs CRITERION A) ===")
    print(sum_df.to_string(index=False))
    print("\n--- Criterion B (Paired Best-of-8, RFdiffusion/EvoDiff Standard) ---")
    print(f"Total designs: {sum_df['N_samples'].sum()} (mean per-task std success: {sum_df['Success_Motif_Pct'].mean():.2f}%)")
    print(f"Solved (>=1 pass standard):            {(sum_df['Success_Motif_Count']>0).sum()}/{len(sum_df)}")
    print(f"Solved (>=1 pass motif + scTM>=0.5):   {(sum_df['Success_Motif_and_scTM05_Count']>0).sum()}/{len(sum_df)} (mean: {sum_df['Success_Motif_and_scTM05_Pct'].mean():.2f}%)")
    print(f"Solved (>=1 pass motif + scRMSD<=2.0): {(sum_df['Success_Motif_and_scRMSD2_Count']>0).sum()}/{len(sum_df)} (mean: {sum_df['Success_Motif_and_scRMSD2_Pct'].mean():.2f}%)")
    print("\n--- Criterion A (Legacy pipeline_pdb.py: Single min-scRMSD Sequence Only) ---")
    print(f"Total designs: {sum_df['N_samples'].sum()} (mean per-task std success: {sum_df['CritA_Success_Motif_Pct'].mean():.2f}%)")
    print(f"Solved (>=1 pass standard):            {(sum_df['CritA_Success_Motif_Count']>0).sum()}/{len(sum_df)}")
    print(f"Solved (>=1 pass motif + scTM>=0.5):   {(sum_df['CritA_Success_Motif_and_scTM05_Count']>0).sum()}/{len(sum_df)} (mean: {sum_df['CritA_Success_Motif_and_scTM05_Pct'].mean():.2f}%)")
    print(f"Solved (>=1 pass motif + scRMSD<=2.0): {(sum_df['CritA_Success_Motif_and_scRMSD2_Count']>0).sum()}/{len(sum_df)} (mean: {sum_df['CritA_Success_Motif_and_scRMSD2_Pct'].mean():.2f}%)")
    if not full_df.empty and "6VW1" in set(full_df["Task"]):
        v = full_df[full_df["Task"] == "6VW1"]
        print("\n--- 6VW1 Multi-Chain Diagnostic (N=100) ---")
        print(f"Chain-A (scaffold) pLDDT > 70 | Crit B (best-of-8):        {int(v['Pass_Motif_Standard'].sum())}/{len(v)} ({v['Pass_Motif_Standard'].mean()*100:.1f}%)")
        print(f"Chain-A (scaffold) pLDDT > 70 | Crit A (min-whole-scRMSD): {int(v['CritA_Pass_Motif_Standard'].sum())}/{len(v)} ({v['CritA_Pass_Motif_Standard'].mean()*100:.1f}%)")
        print(f"Whole-complex (A+B) pLDDT > 70 | Crit B (best-of-8):       {int(v['Pass_WholeComplex_pLDDT_CritB'].sum())}/{len(v)} ({v['Pass_WholeComplex_pLDDT_CritB'].mean()*100:.1f}%)")
        print(f"Whole-complex (A+B) pLDDT > 70 | Crit A (min-whole-scRMSD):{int(v['Pass_WholeComplex_pLDDT_CritA'].sum())}/{len(v)} ({v['Pass_WholeComplex_pLDDT_CritA'].mean()*100:.1f}%)")
    print(f"Saved -> {sum_csv}")


if __name__ == "__main__":
    main()
