#!/usr/bin/env python3
"""Audit training dataset cutoff date and PDB overlap with benchmark targets.

Addresses Reviewer 1 Major Comment #1:
- Verifies exact PDB deposition/release cutoff date from the local mmCIF mirror
  used to construct OriginFlow's training metadata (passed via --data_root or
  ORIGINFLOW_DATA_ROOT).
- Checks PDB ID overlap between all 17 motif-scaffolding benchmark PDBs,
  4 motif+SS benchmark PDBs, and 3 wet-lab binder target PDBs against:
    (a) mmcif/allchainprocessd/metadata.csv (base/motif monomer & multimer corpus)
    (b) mmcif/allchainprocessd/metadata_homoer.csv (homomer corpus)
    (c) pdbbind.csv (PDBbind binder fine-tuning corpus)
    (d) serialized training .pkl manifests (if present under --data_root)
- Reports honest, transparent overlap findings so the manuscript makes no
  unsupported temporal-exclusion claims.
"""
import argparse
import os
import re
import gzip
import pickle
import glob
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_CSV = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "training_cutoff_and_overlap_audit.csv")
OUT_SUMMARY = os.path.join(REPO_ROOT, "data_release", "motif_and_ss", "training_corpus_audit_summary.txt")

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--data_root", default=os.environ.get("ORIGINFLOW_DATA_ROOT", ""))
_args, _ = _parser.parse_known_args()
DATA_ROOT = _args.data_root
META_ALL = os.path.join(DATA_ROOT, "mmcif", "allchainprocessd", "metadata.csv")
META_HOMO = os.path.join(DATA_ROOT, "mmcif", "allchainprocessd", "metadata_homoer.csv")
PDBBIND_CSV = os.path.join(DATA_ROOT, "pdbbind.csv")
MMCIF_DIR = os.path.join(DATA_ROOT, "mmcif", "gzipmmcif")

BENCHMARK_TARGETS = [
    # 17 Motif-scaffolding benchmark PDBs (Table / Fig. 3A)
    ("1BCF", "Motif-17"),
    ("2KL8", "Motif-17"),
    ("1PRW", "Motif-17"),
    ("6EXZ", "Motif-17"),
    ("3IXT", "Motif-17"),
    ("1YCR", "Motif-17;Motif+SS"),
    ("5IUS", "Motif-17"),
    ("6E6R", "Motif-17"),
    ("4ZYP", "Motif-17"),
    ("5TRV", "Motif-17"),
    ("6VW1", "Motif-17"),
    ("5WN9", "Motif-17"),
    ("1QJG", "Motif-17"),
    ("7MRX", "Motif-17"),
    ("5TPN", "Motif-17"),
    ("5YUI", "Motif-17"),
    ("4JHW", "Motif-17"),
    # Additional 3 Motif+SS PDBs (1YCR already listed above)
    ("1CLL", "Motif+SS"),
    ("1FNA", "Motif+SS"),
    ("1MM9", "Motif+SS"),
    # 3 Wet-lab Binder Targets
    ("5O45", "Binder-WetLab (PD-L1)"),
    ("7RBY", "Binder-WetLab (SARS-CoV-2 RBD)"),
    ("1BJ1", "Binder-WetLab (VEGF-A)"),
]


def extract_cif_dates(pdb_id: str):
    """Extract deposition and initial release date from local mmCIF file if present."""
    p = pdb_id.lower()
    sub = p[1:3]
    candidates = [
        os.path.join(MMCIF_DIR, sub, f"{p}.cif"),
        os.path.join(MMCIF_DIR, sub, f"{p}.cif.gz"),
        os.path.join(DATA_ROOT, "mmcif", "mmCIF", sub, f"{p}.cif"),
        os.path.join(DATA_ROOT, "mmcif", "mmCIF", sub, f"{p}.cif.gz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            opener = gzip.open if path.endswith(".gz") else open
            dep_date = ""
            rel_date = ""
            try:
                with opener(path, "rt", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i > 1200:
                            break
                        if "_pdbx_database_status.recvd_initial_deposition_date" in line:
                            m = re.search(r"(\d{4}-\d{2}-\d{2})", line)
                            if m:
                                dep_date = m.group(1)
                        elif line.startswith("1 ") and re.search(r"\d{4}-\d{2}-\d{2}", line):
                            # _pdbx_audit_revision_history first release row
                            if not rel_date:
                                m = re.search(r"(\d{4}-\d{2}-\d{2})", line)
                                if m:
                                    rel_date = m.group(1)
                        elif "_pdbx_audit_revision_history.revision_date" in line:
                            m = re.search(r"(\d{4}-\d{2}-\d{2})", line)
                            if m and not rel_date:
                                rel_date = m.group(1)
                        if dep_date and rel_date:
                            break
            except Exception:
                pass
            return True, dep_date, rel_date, path
    return False, "", "", ""


def extract_pdb_ids_from_pkl(pkl_path: str):
    """Safely extract 4-character PDB IDs from a training .pkl file."""
    if not os.path.exists(pkl_path):
        return None, "missing"
    try:
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
    except Exception as e:
        return None, f"load_error: {e}"

    ids = set()
    n_items = 0
    if isinstance(obj, pd.DataFrame):
        n_items = len(obj)
        for col in ["pdb_name", "pdb_id", "pdb", "name", "processed_path", "raw_path"]:
            if col in obj.columns:
                for val in obj[col].dropna().astype(str):
                    m = re.search(r"(?:^|/)([0-9][a-z0-9]{3})(?:[_.\s/]|$)", val.lower())
                    if m:
                        ids.add(m.group(1))
                    elif len(val) == 4 and val[0].isdigit():
                        ids.add(val.lower())
    elif isinstance(obj, dict):
        n_items = len(obj)
        for k in obj.keys():
            ks = str(k).lower()
            m = re.search(r"(?:^|/)([0-9][a-z0-9]{3})(?:[_.\s/]|$)", ks)
            if m:
                ids.add(m.group(1))
            elif len(ks) >= 4 and ks[0].isdigit() and ks[:4].isalnum():
                ids.add(ks[:4])
    elif isinstance(obj, (list, tuple)):
        n_items = len(obj)
        for item in obj:
            if isinstance(item, dict):
                for key in ["pdb_name", "pdb_id", "name", "raw_path", "processed_path"]:
                    if key in item and item[key]:
                        s = str(item[key]).lower()
                        m = re.search(r"(?:^|/)([0-9][a-z0-9]{3})(?:[_.\s/]|$)", s)
                        if m:
                            ids.add(m.group(1))
                        elif len(s) >= 4 and s[0].isdigit() and s[:4].isalnum():
                            ids.add(s[:4])
            elif isinstance(item, str):
                s = item.lower()
                m = re.search(r"(?:^|/)([0-9][a-z0-9]{3})(?:[_.\s/]|$)", s)
                if m:
                    ids.add(m.group(1))
    return ids, f"{type(obj).__name__}(n={n_items}, unique_pdbs={len(ids)})"


def main():
    summary_lines = []
    summary_lines.append("=== ORIGINFLOW TRAINING CORPUS CUTOFF & OVERLAP AUDIT ===\n")

    # 1. Load CSV metadata
    meta_all_ids = set()
    if os.path.exists(META_ALL):
        df_all = pd.read_csv(META_ALL, usecols=["pdb_name", "raw_path"])
        for v in df_all["pdb_name"].dropna().astype(str):
            meta_all_ids.add(v.strip().lower()[:4])
        for v in df_all["raw_path"].dropna().astype(str):
            m = re.search(r"/([0-9][a-z0-9]{3})\.cif", v.lower())
            if m:
                meta_all_ids.add(m.group(1))
        summary_lines.append(f"metadata.csv rows={len(df_all)}, unique 4-char PDB IDs={len(meta_all_ids)}")

    meta_homo_ids = set()
    if os.path.exists(META_HOMO):
        df_homo = pd.read_csv(META_HOMO, usecols=["raw_path"])
        for v in df_homo["raw_path"].dropna().astype(str):
            m = re.search(r"/([0-9][a-z0-9]{3})\.cif", v.lower())
            if m:
                meta_homo_ids.add(m.group(1))
        summary_lines.append(f"metadata_homoer.csv rows={len(df_homo)}, unique 4-char PDB IDs={len(meta_homo_ids)}")

    pdbbind_ids = set()
    if os.path.exists(PDBBIND_CSV):
        df_pb = pd.read_csv(PDBBIND_CSV)
        col = df_pb.columns[0]
        pdbbind_ids = set(df_pb[col].dropna().astype(str).str.strip().str.lower().str[:4])
        summary_lines.append(f"pdbbind.csv rows={len(df_pb)}, unique PDB IDs={len(pdbbind_ids)}")

    # 2. Sample newest PDB IDs (8xxx/9xxx) from metadata.csv to determine exact mirror release cutoff
    latest_candidates = sorted([p for p in meta_all_ids if p.startswith("8") or p.startswith("9")])
    summary_lines.append(f"Entries starting with '8' or '9' in metadata.csv: {len(latest_candidates)} (e.g. max lex = {latest_candidates[-10:] if latest_candidates else []})")
    max_rel_date = ""
    max_rel_pdb = ""
    max_dep_date = ""
    max_dep_pdb = ""
    checked_dates = 0
    # Sample evenly + tail of 8xxx entries to find true max release date
    sample_8 = latest_candidates[-200:] + latest_candidates[::max(1, len(latest_candidates)//200)]
    for p in set(sample_8):
        ok, dep, rel, _ = extract_cif_dates(p)
        if ok:
            checked_dates += 1
            if rel and rel > max_rel_date:
                max_rel_date, max_rel_pdb = rel, p
            if dep and dep > max_dep_date:
                max_dep_date, max_dep_pdb = dep, p
    summary_lines.append(f"Checked {checked_dates} recent 8xxx mmCIF headers:")
    summary_lines.append(f"  Latest initial release date observed: {max_rel_date} (PDB {max_rel_pdb})")
    summary_lines.append(f"  Latest deposition date observed:      {max_dep_date} (PDB {max_dep_pdb})")

    # 3. Inspect training .pkl files (fast ones first + main base/binder pickles)
    pkl_specs = [
        ("in_monocluster_pkl", os.path.join(DATA_ROOT, "allchainprocessd_40_450_monocluster.pkl")),
        ("in_pdbbind_pkl", os.path.join(DATA_ROOT, "pdbbind_all_complex_2_1k_1k.pkl")),
        ("in_merged_binder_pkl", os.path.join(DATA_ROOT, "merged_binder_file.pkl")),
        ("in_base_384_pkl", os.path.join(DATA_ROOT, "2.6_all_all_1000_40_cutTrue_cutlength384_clusterTrue_forbase.pkl")),
    ]
    pkl_sets = {}
    for col_name, path in pkl_specs:
        ids, desc = extract_pdb_ids_from_pkl(path)
        pkl_sets[col_name] = ids if ids is not None else set()
        summary_lines.append(f"PKL {os.path.basename(path)}: {desc}")

    # 4. Build target overlap table
    rows = []
    for pdb_id, role in BENCHMARK_TARGETS:
        p = pdb_id.lower()
        in_mirror, dep_date, rel_date, _ = extract_cif_dates(p)
        row = {
            "PDB_ID": pdb_id,
            "Benchmark_Role": role,
            "Deposition_Date": dep_date,
            "Initial_Release_Date": rel_date,
            "In_mmCIF_Mirror": in_mirror,
            "In_metadata_csv": p in meta_all_ids,
            "In_metadata_homoer_csv": p in meta_homo_ids,
            "In_pdbbind_csv": p in pdbbind_ids,
        }
        for col_name, _ in pkl_specs:
            row[col_name] = p in pkl_sets[col_name]
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)

    # Summary stats per role
    motif17 = out_df[out_df["Benchmark_Role"].str.contains("Motif-17")]
    binders = out_df[out_df["Benchmark_Role"].str.contains("Binder-WetLab")]
    summary_lines.append("\n=== OVERLAP COUNTS ===")
    summary_lines.append(
        f"Motif-17 ({len(motif17)} PDBs): "
        f"in_mmCIF_mirror={motif17['In_mmCIF_Mirror'].sum()}/{len(motif17)}, "
        f"in_metadata_csv={motif17['In_metadata_csv'].sum()}/{len(motif17)}, "
        f"in_monocluster_pkl={motif17['in_monocluster_pkl'].sum()}/{len(motif17)}, "
        f"in_base_384_pkl={motif17['in_base_384_pkl'].sum()}/{len(motif17)}"
    )
    summary_lines.append(
        f"Binder-WetLab ({len(binders)} PDBs): "
        f"in_metadata_csv={binders['In_metadata_csv'].sum()}/{len(binders)}, "
        f"in_pdbbind_csv={binders['In_pdbbind_csv'].sum()}/{len(binders)}, "
        f"in_merged_binder_pkl={binders['in_merged_binder_pkl'].sum()}/{len(binders)}"
    )

    with open(OUT_SUMMARY, "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("\n".join(summary_lines))
    print("\n" + out_df.to_string(index=False))
    print(f"\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
