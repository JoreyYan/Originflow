#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, gzip, argparse
from pathlib import Path
import numpy as np
import pandas as pd

# ============ 基础工具 ============
def strip_struct_ext(x: str) -> str:
    s = os.path.basename(str(x)).strip()
    return re.sub(r'\.(?:pdb|cif)(?:\.gz)?$', '', s, flags=re.IGNORECASE)

INDEX_MAP = {"chroma":1,"foldflow":1,"frameflow":1,"genie":0,"origin":1,"rfdiffusion":3}
RF_LONG_LEN_MAP = {"0725":90,"0828":140}

def parse_len_from_query(q: str, model: str) -> int | float:
    s = strip_struct_ext(q); m = (model or "").lower()
    if "rfdiffusion" in m:
        mm = re.search(r'(?:^|_)design_unconditional_(\d{4})_long(?:_|$)', s, flags=re.IGNORECASE) or \
             re.search(r'(\d{4})_long', s, flags=re.IGNORECASE)
        if mm:
            code = mm.group(1)
            return int(RF_LONG_LEN_MAP[code]) if code in RF_LONG_LEN_MAP else np.nan
    mm = re.search(r'len(?:gth)?[_-]?(\d+)', s, flags=re.IGNORECASE)
    if mm: return int(mm.group(1))
    mm = re.search(r'\bL(\d+)\b', s, flags=re.IGNORECASE)
    if mm: return int(mm.group(1))
    idx = next((i for k,i in INDEX_MAP.items() if k in m), None)
    parts = s.split("_")
    if idx is not None and 0 <= idx < len(parts):
        mm = re.search(r'(\d+)', parts[idx]);
        if mm: return int(mm.group(1))
    mm = re.search(r'(\d+)', s)
    return int(mm.group(1)) if mm else np.nan

def stratified_sample_by_len(queries: pd.Series, seqlen_map: dict,
                             per_bin: int = 20, binw: int = 10, seed: int = 42) -> set:
    """按长度桶等量抽样（先抽样、后判成功）。"""
    rng = np.random.default_rng(seed)
    buckets = {}
    for q in queries.astype(str).unique():
        L = seqlen_map.get(q, np.nan)
        if pd.isna(L): continue
        key = int(binw * round(int(L)/binw)) if binw and binw>0 else int(L)
        buckets.setdefault(key, []).append(q)
    picked = set()
    for key, arr in buckets.items():
        arr = sorted(set(arr)); k = min(per_bin, len(arr))
        if k>0: picked.update(list(rng.choice(arr, size=k, replace=False)))
    return picked

# ============ 读取 foldseek ============
def _open_text(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "r")

def read_foldseek_any(path: Path) -> pd.DataFrame:
    if not path.exists(): raise FileNotFoundError(f"文件不存在: {path}")
    try:
        with _open_text(path) as f:
            df = pd.read_csv(f, sep=r"\s+|\t", engine="python", header=None, dtype=str, comment="#")
        if df.shape[1] >= 14:
            df = df.iloc[:, :15].copy()
            df.columns = ["query","target","fident","alnlen","mismatch","gapopen",
                          "qstart","qend","tstart","tend","evalue","bits","alntmscore","qtmscore",
                          *([f"extra{i}" for i in range(df.shape[1]-14)])]
            return df[["query","target","alnlen","evalue","alntmscore","qtmscore"]]
        raise ValueError
    except Exception:
        with _open_text(path) as f:
            df = pd.read_csv(f, sep=r"\s+|\t", engine="python", header=0, dtype=str, comment="#")
        lower = {str(c).lower(): c for c in df.columns}
        def pick(cands, required=True):
            for c in cands:
                if c in lower: return lower[c]
            if required: raise ValueError(f"缺列: {cands}"); return None
        q = pick(["query","qacc","qid","qname"])
        t = pick(["target","sacc","tid","tacc","subject","tname"])
        ev = pick(["evalue","e_val","expect","e-val"])
        aln = pick(["alnlen","align_len","qlen_align","aln_len"], required=False)
        alntm = lower.get("alntmscore"); qtm = lower.get("qtmscore")
        cols = [q,t,ev] + ([aln] if aln else []) + ([alntm] if alntm else []) + ([qtm] if qtm else [])
        out = df[cols].copy()
        ren = {q:"query", t:"target", ev:"evalue"}
        if aln: ren[aln]="alnlen"
        if alntm: ren[alntm]="alntmscore"
        if qtm: ren[qtm]="qtmscore"
        out = out.rename(columns=ren)
        for c in ["alnlen","alntmscore","qtmscore"]:
            if c not in out.columns: out[c]=pd.NA
        return out

# ============ 读取 pLDDT/scTM + 预抽样（关键改动在这里） ============
def _find_col(df: pd.DataFrame, keys_exact=(), keys_contains=()):
    lower = {str(c).lower(): c for c in df.columns}
    for k in keys_exact:
        if k in lower: return lower[k]
    for c in df.columns:
        if any(sub in str(c).lower() for sub in keys_contains): return c
    return None

def load_plddt_for_model(info_dir: Path, model: str,
                         do_presample: bool = True,
                         per_len_sample: int = 20, len_bin: int = 10, seed: int = 42) -> pd.DataFrame:
    """
    读取 {model}.csv -> 返回列: query, plddt, scTM, seqlen
    若 do_presample=True，则先按长度桶等量抽样，仅保留被抽样的 query。
    """
    p = info_dir / f"{model}.csv"
    if not p.exists(): raise FileNotFoundError(f"pLDDT 文件不存在: {p}")
    df = pd.read_csv(p)

    id_col   = _find_col(df, keys_exact=("domain","query","id","name"),
                            keys_contains=("domain","query","id","name"))
    plddt_col= _find_col(df, keys_contains=("plddt",))
    scTM_col = _find_col(df, keys_contains=("sctm",))
    if id_col is None or plddt_col is None:
        raise ValueError(f"{p} 未找到 ID 或 pLDDT 列")

    out = df[[id_col, plddt_col]].copy(); out.columns = ["query","plddt"]
    out["scTM"] = pd.to_numeric(df[scTM_col], errors="coerce") if scTM_col is not None else np.nan

    # Originflow 特殊命名
    if str(model).lower()=="originflow":
        def _rename(q: str):
            q=str(q); last=q.split("_")[-1]; m=re.search(r"(\d+)", last); x=m.group(1) if m else last
            return f"len_{x}_{q}"
        out["query"]=out["query"].apply(_rename)

    out["query"]=out["query"].astype(str)
    out["plddt"]=pd.to_numeric(out["plddt"], errors="coerce")

    # === 先计算 seqlen，并进行“等长度桶等量抽样” ===
    out["seqlen"] = [parse_len_from_query(q, model) for q in out["query"]]
    if do_presample:
        seqlen_map = dict(zip(out["query"], out["seqlen"]))
        picked = stratified_sample_by_len(out["query"], seqlen_map,
                                          per_bin=per_len_sample, binw=len_bin, seed=seed)
        if picked:
            out = out[out["query"].isin(picked)].copy()
        else:
            # 没抽到则返回空，后续会自然跳过
            out = out.iloc[0:0].copy()

    return out

# ============ 统计：novel ratio（分母=预抽样后成功集） ============
def analyze_novel_ratio_for_model(
    m8_path: Path, model: str, info_dir: Path,
    plddt_thr: float, sctm_thr: float,
    tm_col: str = "qtmscore", tm_thresh: float = 0.5, qcov_min: float = 0.5,
    per_len_sample: int = 20, len_bin: int = 10, seed: int = 42,
    presample_on: bool = True
):
    # 读 m8
    df = read_foldseek_any(m8_path)
    df["query"] = df["query"].map(strip_struct_ext)
    for c in ["alntmscore","qtmscore","evalue","alnlen"]:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")

    # 读 pLDDT/scTM，并在这里先“按长度分层抽样”
    plddt_df = load_plddt_for_model(info_dir, model,
                                    do_presample=presample_on,
                                    per_len_sample=per_len_sample,
                                    len_bin=len_bin, seed=seed)
    plddt_df["query"] = plddt_df["query"].map(strip_struct_ext)

    # 成功集（分母）：抽样后的集合里，再筛 pLDDT & scTM
    mask_success = (plddt_df["plddt"] >= float(plddt_thr)) & (plddt_df["scTM"] >= float(sctm_thr))
    success_q = set(plddt_df.loc[mask_success, "query"].astype(str))
    sampled_all = set(plddt_df["query"].astype(str))
    if len(success_q) == 0:
        return {
            "model": model, "pLDDT_thr": plddt_thr, "scTM_thr": sctm_thr,
            "Presampled": len(sampled_all), "Sampled_Success": 0,
            "Novel_Count": 0, "Novel_Ratio": 0.0,
            "novel_queries": [], "sampled_queries_all": sorted(sampled_all),
            "sampled_success_queries": []
        }

    # m8 分桶
    grouped = {q: sub for q, sub in df.groupby("query")}

    # seqlen map（供 qcov 估算）
    seqlen_map = dict(zip(plddt_df["query"], plddt_df["seqlen"]))

    # 判定 novel：成功集中，若 m8 没此 query，或虽存在但无任何达标 (TM≥阈值 & qcov≥阈值)
    novel = []
    for q in success_q:
        sub = grouped.get(q, None)
        if sub is None or sub.empty:
            novel.append(q); continue
        if "qcov" in sub.columns:
            qcov = pd.to_numeric(sub["qcov"], errors="coerce")
        else:
            L = seqlen_map.get(q, np.nan)
            qcov = sub["alnlen"]/float(L) if np.isfinite(L) and L>0 else pd.Series([np.nan]*len(sub), index=sub.index)
        if tm_col not in sub.columns:
            fallback = "alntmscore" if tm_col=="qtmscore" else "qtmscore"
            tm_vals = pd.to_numeric(sub.get(fallback, pd.Series([np.nan]*len(sub), index=sub.index)), errors="coerce")
        else:
            tm_vals = pd.to_numeric(sub[tm_col], errors="coerce")
        ok = (tm_vals >= float(tm_thresh)) & (qcov >= float(qcov_min))
        if not ok.any(): novel.append(q)

    novel = sorted(set(novel))
    denom = len(success_q)
    ratio = (len(novel)/denom) if denom>0 else 0.0

    return {
        "model": model, "pLDDT_thr": plddt_thr, "scTM_thr": sctm_thr,
        "Presampled": len(sampled_all),
        "Sampled_Success": int(denom),
        "Novel_Count": int(len(novel)),
        "Novel_Ratio": float(round(ratio, 6)),
        "novel_queries": novel,
        "sampled_queries_all": sorted(sampled_all),
        "sampled_success_queries": sorted(success_q)
    }

# ============ CLI ============
def main():
    parser = argparse.ArgumentParser(description="先分层抽样，再以 pLDDT+scTM 判成功；在成功集上统计 CATH 无有效命中比例")
    parser.add_argument("--base_dir", default="/home/junyu/project/originpaper/fig1")
    parser.add_argument("--models", nargs="+",
                        default=["Originflow","rfdiffusion","chroma","chroma_600","chroma_mono",
                                 "foldflow_v2","frameflow_v2","genie_v2","origin_200","origin_3609",
                                 "origin_500","500_allr"])
    parser.add_argument("--m8_name", default="designs/result_caths40.m8")
    parser.add_argument("--info_dir", default="/home/junyu/project/monomer_test/0821test/csv")
    parser.add_argument("--out_dir", default="novel_ratio_results_presampled")

    # 成功判据
    parser.add_argument("--plddt_thr", type=float, default=70.0)
    parser.add_argument("--sctm_thr", type=float, default=0.45)

    # CATH 命中有效性阈值
    parser.add_argument("--tm_col", default="qtmscore", choices=["qtmscore","alntmscore"])
    parser.add_argument("--tm_thresh", type=float, default=0.3)
    parser.add_argument("--qcov_min", type=float, default=0.5)

    # 预抽样参数（在 load_plddt_for_model 内部执行）
    parser.add_argument("--per_len_sample", type=int, default=20)
    parser.add_argument("--len_bin", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_presample", action="store_true", help="关闭预抽样（调试用）")

    args = parser.parse_args()

    base = Path(args.base_dir)
    info_dir = Path(args.info_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model in args.models:
        m8_path = base / model / args.m8_name
        if not m8_path.exists():
            print(f"[{model}] 跳过：{m8_path} 不存在"); continue

        print(f"[{model}] 先按长度桶抽样（per_bin={args.per_len_sample}, bin={args.len_bin}），"
              f"再用 pLDDT≥{args.plddt_thr} & scTM≥{args.sctm_thr} 判成功；"
              f"CATH有效：TM≥{args.tm_thresh} & qcov≥{args.qcov_min}。")

        res = analyze_novel_ratio_for_model(
            m8_path=m8_path, model=model, info_dir=info_dir,
            plddt_thr=args.plddt_thr, sctm_thr=args.sctm_thr,
            tm_col=args.tm_col, tm_thresh=args.tm_thresh, qcov_min=args.qcov_min,
            per_len_sample=args.per_len_sample, len_bin=args.len_bin, seed=args.seed,
            presample_on=(not args.no_presample)
        )

        # 保存列表
        pd.DataFrame({"query": res["sampled_queries_all"]}).to_csv(
            out_dir / f"{model}_presampled_queries.csv", index=False)
        pd.DataFrame({"query": res["sampled_success_queries"]}).to_csv(
            out_dir / f"{model}_presampled_success_queries_plddt{int(args.plddt_thr)}_sctm{int(args.sctm_thr*100)}.csv", index=False)
        pd.DataFrame({"query": res["novel_queries"]}).to_csv(
            out_dir / f"{model}_novel_candidates_plddt{int(args.plddt_thr)}_sctm{int(args.sctm_thr*100)}_tm{int(args.tm_thresh*100)}_qcov{int(args.qcov_min*100)}.csv", index=False)

        print(f"  预抽样={res['Presampled']}  成功={res['Sampled_Success']}  "
              f"Novel={res['Novel_Count']}  Ratio={res['Novel_Ratio']:.3f}")

        rows.append({
            "Model": res["model"],
            "pLDDT_thr": res["pLDDT_thr"], "scTM_thr": res["scTM_thr"],
            "Presampled": res["Presampled"], "Sampled_Success": res["Sampled_Success"],
            "Novel_Count": res["Novel_Count"], "Novel_Ratio": res["Novel_Ratio"],
            "tm_col": args.tm_col, "tm_thresh": args.tm_thresh, "qcov_min": args.qcov_min,
            "per_len_sample": args.per_len_sample, "len_bin": args.len_bin, "seed": args.seed
        })

    if rows:
        summary = pd.DataFrame(rows).sort_values(["Novel_Ratio","Novel_Count"], ascending=[False, False])
        out_csv = out_dir / (
            f"summary_presampled_plddt{int(args.plddt_thr)}_sctm{int(args.sctm_thr*100)}_"
            f"tm{int(args.tm_thresh*100)}_qcov{int(args.qcov_min*100)}_"
            f"per{args.per_len_sample}_bin{args.len_bin}.csv"
        )
        summary.to_csv(out_csv, index=False)
        print("\n汇总："); print(summary.to_string(index=False))
        print(f"\n汇总结果已保存：{out_csv}")
    else:
        print("没有可用结果，请检查路径与输入文件。")

if __name__ == "__main__":
    main()
