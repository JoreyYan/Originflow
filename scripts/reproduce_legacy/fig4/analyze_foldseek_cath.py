# Write a ready-to-run script that:
# - reads a Foldseek easy-search .m8 file
# - parses best hit per query
# - maps reference (from query filename) and target (from Foldseek hit) to CATH levels using cath-domain-list.txt
# - compares level-by-level (Class, Architecture, Topology, Homologous superfamily)
# - outputs per-query comparison CSV + overall summary CSV and prints stats

# -*- coding: utf-8 -*-
"""
Analyze Foldseek results against CATH to assess topology consistency.

Usage:
  python analyze_foldseek_cath_levels.py \
    --m8 /path/to/result_caths40.m8 \
    --cath /path/to/cath-domain-list.txt \
    --out /path/to/output_dir \
    --tm_col qtmscore \
    --qcov_min 0.5

Inputs:
- Foldseek easy-search output (m8/tsv). Recommended --format-output includes:
  "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,alntmscore,qtmscore"
- CATH cath-domain-list.txt (nonredundant S40 or full). We parse the first 5 tokens:
  domain_id, class, architecture, topology, homologous_superfamily

Outputs:
- per_query_cath_match.csv: per-query best hit and level matching (0..4 levels)
- cath_level_summary.csv: counts and rates for matching at Class/Architecture/Topology/Homologous

Notes:
- We extract the *reference domain* from the query filename. By default we take the first token
  before the first underscore, e.g. "2ynzC0_idx_10_len_160.pdb" -> "2ynzC0".
  If exact match is not found in CATH, we try to expand to "2ynzC01"/"2ynzC02"... by scanning
  all domain IDs sharing the same 6-char prefix (e.g. "2ynzC0").
- qcov is estimated as alnlen / seqlen. seqlen is parsed from the query name; we look for
  "len_###" or "L###". If not found, qcov filtering is skipped for that query.
"""

import os
import re
import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd

def read_m8(path: Path) -> pd.DataFrame:
    # try no-header first
    try:
        df = pd.read_csv(path, sep=r"\s+|\t", engine="python", header=None, comment="#", dtype=str)
        # Attempt to assign columns if ≥14
        if df.shape[1] >= 14:
            cols = ["query","target","fident","alnlen","mismatch","gapopen",
                    "qstart","qend","tstart","tend","evalue","bits","alntmscore","qtmscore"]
            cols = cols + [f"extra{i}" for i in range(df.shape[1]-len(cols))]
            df.columns = cols[:df.shape[1]]
            return df
        else:
            raise ValueError("not enough columns for m8; trying headered read")
    except Exception:
        df = pd.read_csv(path, sep=r"\s+|\t", engine="python", header=0, comment="#", dtype=str)
        # normalize column names to lower
        lower = {c.lower(): c for c in df.columns}
        need = {}
        for key in ["query","target","alnlen","evalue"]:
            cand = next((lower[k] for k in lower if k.startswith(key)), None)
            if cand is None:
                raise ValueError(f"missing required column like '{key}' in {list(df.columns)}")
            need[key] = cand
        # optional TM columns
        alntm = lower.get("alntmscore") or lower.get("alntm") or lower.get("tmscore")
        qtm   = lower.get("qtmscore") or lower.get("qtm")
        bits  = lower.get("bits") or lower.get("bitscore") or lower.get("score")
        keep = [need["query"], need["target"], need["alnlen"], need["evalue"]]
        if bits: keep.append(bits)
        if alntm: keep.append(alntm)
        if qtm: keep.append(qtm)
        out = df[keep].copy()
        # rename
        rename = {
            need["query"]: "query",
            need["target"]: "target",
            need["alnlen"]: "alnlen",
            need["evalue"]: "evalue"
        }
        if bits: rename[bits] = "bits"
        if alntm: rename[alntm] = "alntmscore"
        if qtm: rename[qtm] = "qtmscore"
        out = out.rename(columns=rename)
        return out

def parse_len_from_query(q: str) -> float:
    s = os.path.basename(str(q))
    s = re.sub(r'\.(pdb|cif)(\.gz)?$', '', s, flags=re.I)
    # priority: len_###
    m = re.search(r'len[_-]?(\d+)', s, flags=re.I)
    if m: return float(m.group(1))
    m = re.search(r'\bL(\d+)\b', s, flags=re.I)
    if m: return float(m.group(1))
    # fallback: last number in name
    m = re.findall(r'(\d+)', s)
    if m: return float(m[-1])
    return float('nan')

def get_ref_domain_from_query(q: str) -> str:
    """Take first token before underscore as reference domain, e.g. 2ynzC0_idx... -> 2ynzC0"""
    base = os.path.basename(str(q))
    base = re.sub(r'\.(pdb|cif)(\.gz)?$', '', base, flags=re.I)
    tok = base.split("_")[0]
    return tok

def load_cath_levels(cath_file: Path) -> dict:
    """
    Returns:
      levels[domain_id] = [class, architecture, topology, homologous]
    Accepts files where columns are: domain class architecture topology homologous ... (whitespace-separated).
    """
    levels = {}
    with open(cath_file, "r") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            dom = parts[0]
            cls_, arch, topo, hom = parts[1], parts[2], parts[3], parts[4]
            levels[dom] = [cls_, arch, topo, hom]
    return levels

def expand_ref_if_needed(ref: str, cath_levels: dict) -> str | None:
    """If exact ref not found, try to match by prefix like 2ynzC0 -> 2ynzC01/02..."""
    if ref in cath_levels:
        return ref
    # try adding a trailing 1 or 01
    for cand in (ref+"1", ref+"01", ref+"02"):
        if cand in cath_levels:
            return cand
    # generic prefix scan
    pref = ref
    # common base is 6 chars (pdbid 4 + chain 1 + domain index 1)
    if len(ref) >= 6:
        pref = ref[:6]
    for k in cath_levels.keys():
        if k.startswith(pref):
            return k
    return None

def compare_levels(a: list[str] | None, b: list[str] | None) -> dict:
    """
    Compare CATH levels of two domains.
    Returns dict with:
      match_class, match_arch, match_topo, match_hom (bools)
      n_levels_matched (0..4)
      highest_matched ('none'|'class'|'architecture'|'topology'|'homologous')
    """
    labels = ["class","architecture","topology","homologous"]
    res = {f"match_{lbl}": False for lbl in labels}
    if not a or not b:
        return {**res, "n_levels_matched": 0, "highest_matched": "none"}
    count = 0
    highest = "none"
    for i, lbl in enumerate(labels):
        eq = (a[i] == b[i])
        res[f"match_{lbl}"] = eq
        if eq:
            count = i + 1
            highest = lbl
        else:
            # stop at first mismatch in hierarchy sense
            # but still record lower level comparisons as False
            break
    res["n_levels_matched"] = count
    res["highest_matched"] = highest
    return res

def main():
    ap = argparse.ArgumentParser(description="Analyze Foldseek vs CATH: level-wise consistency")
    ap.add_argument("--m8", required=True, help="Foldseek easy-search output (.m8/.tsv)")
    ap.add_argument("--cath", required=True, help="cath-domain-list.txt")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--tm_col", default="qtmscore", choices=["qtmscore","alntmscore"],
                    help="which TM column to use to rank best hit")
    ap.add_argument("--qcov_min", type=float, default=0.5,
                    help="min query coverage (alnlen/seqlen) to keep a hit; set 0 to disable")
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    df = read_m8(Path(args.m8))
    cath_levels = load_cath_levels(Path(args.cath))

    # Basic numeric casts
    # if "alnlen" in df.columns:
    #     df["alnlen"] = pd.to_numeric(df["alnlen"], errors="coerce")
    # 用区间长度覆盖 alnlen
    df["alnlen"] = (pd.to_numeric(df["qend"]) - pd.to_numeric(df["qstart"]) + 1).astype("Int64")
    if "evalue" in df.columns:
        df["evalue"] = pd.to_numeric(df["evalue"], errors="coerce")
    if args.tm_col in df.columns:
        df[args.tm_col] = pd.to_numeric(df[args.tm_col], errors="coerce")

    # add seqlen & qcov
    df["seqlen"] = df["query"].map(parse_len_from_query)
    df["qcov"] = df["alnlen"] / df["seqlen"]
    # filter by qcov if requested
    if args.qcov_min > 0:
        df = df[df["qcov"] >= float(args.qcov_min)].copy()

    # keep the best per query (TM desc, then evalue asc)
    sort_cols = [args.tm_col] if args.tm_col in df.columns else []
    sort_cols = ["query"] + sort_cols + (["evalue"] if "evalue" in df.columns else [])
    df = df.sort_values(sort_cols, ascending=[True] + [False] * (len(sort_cols)-2) + [True] if len(sort_cols)>1 else True)
    best = df.groupby("query", as_index=False).first()

    # Map reference & target to CATH levels
    ref_domains = best["query"].map(get_ref_domain_from_query)
    ref_keys = [expand_ref_if_needed(r, cath_levels) for r in ref_domains]
    tgt_domains = best["target"].astype(str)

    ref_levels = [cath_levels.get(k) if k else None for k in ref_keys]
    tgt_levels = [cath_levels.get(t) for t in tgt_domains]

    # Compare level by level
    rows = []
    for i, row in best.iterrows():
        ref_dom_raw = get_ref_domain_from_query(row["query"])
        ref_key = ref_keys[i]
        tgt = row["target"]
        ref_lv = ref_levels[i]
        tgt_lv = tgt_levels[i]

        comp = compare_levels(ref_lv, tgt_lv)
        rows.append({
            "query": row["query"],
            "ref_domain": ref_dom_raw,
            "ref_domain_cath_key": ref_key or "",
            "ref_class": (ref_lv[0] if ref_lv else ""),
            "ref_architecture": (ref_lv[1] if ref_lv else ""),
            "ref_topology": (ref_lv[2] if ref_lv else ""),
            "ref_homologous": (ref_lv[3] if ref_lv else ""),
            "best_target": tgt,
            "tgt_class": (tgt_lv[0] if tgt_lv else ""),
            "tgt_architecture": (tgt_lv[1] if tgt_lv else ""),
            "tgt_topology": (tgt_lv[2] if tgt_lv else ""),
            "tgt_homologous": (tgt_lv[3] if tgt_lv else ""),
            "match_class": comp["match_class"],
            "match_architecture": comp["match_architecture"],
            "match_topology": comp["match_topology"],
            "match_homologous": comp["match_homologous"],
            "n_levels_matched": comp["n_levels_matched"],
            "highest_matched": comp["highest_matched"],
            args.tm_col: row.get(args.tm_col, ""),
            "evalue": row.get("evalue", ""),
            "alnlen": row.get("alnlen", ""),
            "seqlen": row.get("seqlen", ""),
            "qcov": row.get("qcov", ""),
        })

    per_query = pd.DataFrame(rows)
    per_query_file = Path(out_dir) / "per_query_cath_match.csv"
    per_query.to_csv(per_query_file, index=False)

    # Summary
    summary = []
    total = len(per_query)
    lvl_names = ["class","architecture","topology","homologous"]
    # counts where highest matched >= that level (i.e., prefix match)
    # Also exact-by-level (strict equality up to that level)
    counts_prefix = defaultdict(int)
    counts_exact = defaultdict(int)
    for _, r in per_query.iterrows():
        hm = str(r["highest_matched"])
        # prefix: if highest is 'topology', it implies class+arch also match
        order = {"none":0,"class":1,"architecture":2,"topology":3,"homologous":4}
        k = order.get(hm, 0)
        for i, name in enumerate(lvl_names, start=1):
            if k >= i:
                counts_prefix[name] += 1
        # exact highest at that level
        if hm in lvl_names:
            counts_exact[hm] += 1
        elif hm == "none":
            pass

    for name in lvl_names:
        summary.append({
            "level": name,
            "n_prefix_match": counts_prefix[name],
            "rate_prefix_match": (counts_prefix[name]/total if total else 0.0),
            "n_exact_highest": counts_exact[name],
            "rate_exact_highest": (counts_exact[name]/total if total else 0.0),
        })

    summary_df = pd.DataFrame(summary)
    summary_file = Path(out_dir) / "cath_level_summary.csv"
    summary_df.to_csv(summary_file, index=False)

    print(f"[DONE] Wrote per-query: {per_query_file}")
    print(f"[DONE] Wrote summary : {summary_file}")
    print("\nSummary (prefix match rates):")
    if total:
        for _, r in summary_df.iterrows():
            print(f"  {r['level']:>12s}: {int(r['n_prefix_match'])}/{total}  ({r['rate_prefix_match']*100:5.1f}%)")
    else:
        print("  (no queries)")

if __name__ == "__main__":
    main()
