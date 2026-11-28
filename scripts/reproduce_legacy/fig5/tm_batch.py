#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Chirascan CSV Batch Processor
1) 自动识别：光谱扫描 (CD vs Wavelength) 或 热熔扫描 (CD vs Temperature @ fixed λ)
2) 光谱：绘图（可选结构标注）
3) 热熔：拟合 Tm（logistic），输出 PNG + tm_summary.csv

用法：
# 处理单个文件
python cd_batch.py --input /path/to/5o18tm.csv

# 批量处理目录（非递归）
python cd_batch.py --input /path/to/dir --out /path/to/outdir

# 递归子目录
python cd_batch.py --input /path/to/dir --recursive
"""

import os, re, glob, math, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Optional, List
from dataclasses import dataclass
from scipy.optimize import curve_fit

try:
    from scipy.signal import savgol_filter
    HAS_SAVGOL = True
except Exception:
    HAS_SAVGOL = False


# -------------------- 通用工具 --------------------
def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.readlines()

def ensure_outdir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def is_float(x: str) -> bool:
    try:
        float(x); return True
    except:
        return False


# -------------------- 解析：光谱扫描 --------------------
def parse_chirascan_spectrum(lines: List[str]) -> Optional[pd.DataFrame]:
    """
    从 Chirascan 导出的“光谱扫描”里解析出 Wavelength, CircularDichroism (mdeg)
    返回 DataFrame[Wavelength_nm, CD_mdeg] 或 None（如果不是光谱格式）
    """
    # 寻找块头：两行 header 之后开始数据
    start = None
    for i in range(len(lines)-1):
        if lines[i].strip().startswith("Wavelength") and lines[i+1].strip().startswith("CircularDichroism"):
            start = i + 2
            break
    if start is None:
        return None

    rows = []
    for j in range(start, len(lines)):
        parts = [p.strip() for p in lines[j].split(",")]
        if len(parts) != 2:
            break
        if is_float(parts[0]) and is_float(parts[1]):
            rows.append((float(parts[0]), float(parts[1])))
        else:
            break
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["Wavelength_nm", "CD_mdeg"]).sort_values("Wavelength_nm")
    return df


# -------------------- 解析：热熔扫描（固定 λ） --------------------
def parse_chirascan_tm(lines: List[str]) -> Optional[pd.DataFrame]:
    """
    从 Chirascan 导出的“热熔扫描”里解析 Temperature(°C), CD(mdeg)
    该格式常见为：
        CircularDichroism
        Temperature,Wavelength
        ,222,
        20.0,-3.90
        20.2,-3.91
        ...
    返回 DataFrame[Temperature_C, CD_mdeg, Wavelength_nm] 或 None
    """
    # 找到 "CircularDichroism" 然后下一行 "Temperature,Wavelength"，再下一行给出 ",222,"
    idx = None
    for i in range(len(lines)-2):
        if lines[i].strip().startswith("CircularDichroism") and \
           lines[i+1].strip().startswith("Temperature") and "Wavelength" in lines[i+1]:
            idx = i + 2
            break
    if idx is None:
        return None

    # 读取固定波长
    lam = np.nan
    if idx < len(lines):
        header_line = lines[idx].strip()
        # 形如 ",222," 或 "222" 等
        nums = re.findall(r"[-+]?\d*\.?\d+", header_line)
        if nums:
            try: lam = float(nums[0])
            except: pass
        idx += 1

    rows = []
    for j in range(idx, len(lines)):
        parts = [p.strip() for p in lines[j].split(",") if p.strip() != ""]
        if len(parts) < 2:
            # 可能是空行或另一个块
            # 若只有一个值且看起来不像数据，结束
            continue
        # 取前两个数：Temperature, CD
        # 注意某些导出是 "T, CD"；也可能是 "CD, T"。我们优先假设 T 在前。
        nums = [p for p in parts if is_float(p)]
        if len(nums) < 2:
            # 碰到非数据行就停止
            break
        T = float(nums[0]); Y = float(nums[1])
        rows.append((T, Y))

    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["Temperature_C", "CD_mdeg"]).sort_values("Temperature_C")
    df["Wavelength_nm"] = lam
    return df


# -------------------- 光谱绘图 --------------------
def plot_spectrum(df: pd.DataFrame, save_path: Optional[str]=None,
                  show_x=(180,280), clip_x=(200,260),
                  helix=(208,222), strand=(215,218),
                  dpi=300, fontsize=16):
    d = df[(df["Wavelength_nm"] >= clip_x[0]) & (df["Wavelength_nm"] <= clip_x[1])]
    if d.empty: d = df.copy()

    ymin = float(np.floor(d["CD_mdeg"].min()/5.0)*5)
    ymax = float(np.ceil(d["CD_mdeg"].max()/5.0)*5)
    label_y = ymax - (ymax - ymin)*0.4

    plt.figure(figsize=(8,5), dpi=dpi)
    plt.plot(d["Wavelength_nm"], d["CD_mdeg"], lw=1.5, color="black", label="CD data")
    plt.xlabel("Wavelength (nm)", fontsize=fontsize)
    plt.ylabel("CD (mdeg)", fontsize=fontsize)
    plt.xlim(*show_x); plt.ylim(ymin, ymax)

    for wl in helix:
        plt.axvline(wl, color="red", ls="--", alpha=0.7, label="Helix" if wl==helix[0] else None)
        plt.text(wl, label_y, f"{wl} nm", rotation=90, color="red", va="bottom", ha="left", fontsize=10)
    for wl in strand:
        plt.axvline(wl, color="blue", ls="--", alpha=0.7, label="Strand" if wl==strand[0] else None)
        plt.text(wl, label_y, f"{wl} nm", rotation=90, color="blue", va="bottom", ha="left", fontsize=10)

    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=fontsize)
    if save_path:
        ensure_outdir(save_path)
        plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close()


# -------------------- Tm 拟合 --------------------
def logistic(T, y_low, y_high, Tm, k):
    return y_low + (y_high - y_low) / (1.0 + np.exp((Tm - T)/k))

@dataclass
class FitResult:
    Tm: float
    ci95: Tuple[float,float]
    y_low: float
    y_high: float
    k: float
    r2: float
    n: int

def fit_tm(T: np.ndarray, Y: np.ndarray, normalize=False) -> FitResult:
    T = np.asarray(T, float); Y = np.asarray(Y, float)

    Yfit = Y.copy()
    if normalize:
        mn, mx = float(np.nanmin(Y)), float(np.nanmax(Y))
        if mx - mn > 1e-12:
            Yfit = (Y - mn)/(mx - mn)

    # 初值
    ylow0 = float(np.percentile(Yfit, 5))
    yhigh0 = float(np.percentile(Yfit, 95))
    Tm0 = float(np.median(T))
    p0 = [ylow0, yhigh0, Tm0, 3.0]

    popt, pcov = curve_fit(logistic, T, Yfit, p0=p0, maxfev=20000)
    y_low, y_high, Tm, k = popt

    # R^2
    Yhat = logistic(T, *popt)
    ss_res = np.sum((Yfit - Yhat)**2)
    ss_tot = np.sum((Yfit - np.mean(Yfit))**2) + 1e-12
    r2 = 1 - ss_res/ss_tot

    # Tm 置信区间（近似）
    if pcov is not None and np.isfinite(pcov).all():
        try:
            tm_sigma = math.sqrt(pcov[2,2])
            ci95 = (Tm - 1.96*tm_sigma, Tm + 1.96*tm_sigma)
        except Exception:
            ci95 = (np.nan, np.nan)
    else:
        ci95 = (np.nan, np.nan)

    return FitResult(Tm=float(Tm), ci95=(float(ci95[0]), float(ci95[1])),
                     y_low=float(y_low), y_high=float(y_high),
                     k=float(k), r2=float(r2), n=len(T))

def maybe_smooth(y: np.ndarray, win: int) -> np.ndarray:
    if win and win >=3 and win % 2 == 1 and HAS_SAVGOL and len(y) >= win:
        return savgol_filter(y, win, 2, mode="interp")
    return y

def plot_tm(T: np.ndarray, Y: np.ndarray, fit: FitResult, title: str, save_path: str):
    ensure_outdir(save_path)
    plt.figure(figsize=(6,4), dpi=300)
    plt.scatter(T, Y, s=12, alpha=0.6, label="data")
    tfit = np.linspace(np.min(T), np.max(T), 400)
    yfit = logistic(tfit, fit.y_low, fit.y_high, fit.Tm, fit.k)
    plt.plot(tfit, yfit, "-", lw=2, label=f"fit: Tm={fit.Tm:.2f}°C")
    plt.axvline(fit.Tm, ls="--", c="tab:red", lw=1.2)
    plt.xlabel("Temperature (°C)")
    plt.ylabel("CD (mdeg)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()


# -------------------- 自动识别 & 批量 --------------------
def process_file(path: str, outdir: str, smooth_win=0, normalize=False) -> Optional[dict]:
    lines = read_lines(path)

    # 尝试热熔
    tm_df = parse_chirascan_tm(lines)
    if tm_df is not None:
        T = tm_df["Temperature_C"].to_numpy()
        Y = tm_df["CD_mdeg"].to_numpy()
        Yplot = maybe_smooth(Y, smooth_win)
        fit = fit_tm(T, Y, normalize=normalize)
        base = os.path.splitext(os.path.basename(path))[0]
        plot_tm(T, Yplot, fit, title=f"{base} (λ={tm_df['Wavelength_nm'].iloc[0]:.0f} nm)",
                save_path=os.path.join(outdir, f"{base}_Tm.png"))
        return {
            "file": os.path.basename(path),
            "type": "thermal_melt",
            "wavelength_nm": float(tm_df["Wavelength_nm"].iloc[0]),
            "Tm_C": fit.Tm,
            "Tm_CI95_low": fit.ci95[0],
            "Tm_CI95_high": fit.ci95[1],
            "R2": fit.r2,
            "N": fit.n,
        }

    # 尝试光谱
    sp_df = parse_chirascan_spectrum(lines)
    if sp_df is not None:
        base = os.path.splitext(os.path.basename(path))[0]
        plot_spectrum(sp_df, save_path=os.path.join(outdir, f"{base}_spectrum.png"))
        return {
            "file": os.path.basename(path),
            "type": "spectrum",
            "points": int(len(sp_df)),
            "wl_min": float(sp_df["Wavelength_nm"].min()),
            "wl_max": float(sp_df["Wavelength_nm"].max()),
        }

    # 未识别
    return {"file": os.path.basename(path), "type": "unknown"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV 文件或目录")
    ap.add_argument("--out", default=None, help="输出目录（默认：与输入同级的 _out）")
    ap.add_argument("--recursive", action="store_true", help="递归遍历目录")
    ap.add_argument("--smooth", type=int, default=0, help="热熔曲线的 Savitzky-Golay 平滑窗口（奇数；0=不平滑）")
    ap.add_argument("--normalize", action="store_true", help="拟合时对 y 归一化（提高稳健性）")
    args = ap.parse_args()

    # 输出目录
    if args.out:
        outdir = args.out
    else:
        base = os.path.basename(os.path.abspath(args.input))
        outdir = os.path.join(os.path.dirname(os.path.abspath(args.input)), f"{base}_out")
    os.makedirs(outdir, exist_ok=True)

    # 收集文件
    if os.path.isdir(args.input):
        pattern = "**/*.csv" if args.recursive else "*.csv"
        files = glob.glob(os.path.join(args.input, pattern), recursive=args.recursive)
    else:
        files = [args.input]

    if not files:
        print("未找到 CSV 文件。"); return

    rows = []
    for i, f in enumerate(sorted(files), 1):
        try:
            res = process_file(f, outdir, smooth_win=args.smooth, normalize=args.normalize)
            rows.append(res)
            print(f"[{i}/{len(files)}] {os.path.basename(f)} -> {res['type']}")
            if res["type"] == "thermal_melt":
                print(f"   Tm = {res['Tm_C']:.2f} °C (R2={res['R2']:.3f})")
        except Exception as e:
            print(f"[{i}/{len(files)}] 处理失败: {os.path.basename(f)} -> {e}")

    # 汇总
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(outdir, "summary.csv"), index=False)
        print(f"\n汇总已保存到：{os.path.join(outdir, 'summary.csv')}")
        print(f"图像输出目录：{outdir}")


if __name__ == "__main__":
    main()
