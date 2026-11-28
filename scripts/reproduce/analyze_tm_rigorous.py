#!/usr/bin/env python3
"""Rigorous thermal-denaturation (Tm) analysis for all 19 soluble constructs.

Addresses Reviewer 1 Major Comment #5:
- Fits both a linear drift model (2 params) and a four-parameter two-state logistic
  transition curve (4 params) to raw Chirascan CD(222 nm) vs T (20-90 C).
- Computes delta-AIC (linear vs logistic), 95% confidence intervals (from covariance),
  R^2, signal amplitude (delta_CD), % helical ellipticity retained at 90 C, and
  pre-/post-transition baseline diagnostics.
- Classifies each construct transparently into 4 biophysically grounded categories:
    1) 'Bounded cooperative Tm': well-defined sigmoidal unfolding within [20, 90] C
       with both baselines established, strong improvement over linear drift, and
       tight 95% CI (<= 5.0 C).
    2) 'Incomplete high-T unfolding onset (Tm > 85-90 C)': accelerating loss of
       helical signal near 70-90 C without reaching an unfolded high-T plateau
       (cannot support a bounded Tm without extrapolation).
    3) 'Thermally stable alpha-helix (no cooperative unfolding <= 90 C)': retains
       >=75% of 20 C helical ellipticity at 90 C with gradual near-linear thermal
       drift rather than a cooperative transition (apparent Tm > 90 C).
    4) 'Not detected at 222 nm (beta-sheet construct)': beta-sheet designs whose
       222 nm ellipticity shows flat or slightly negative drift without a positive
       helical unfolding transition.
"""
import os
import re
import glob
import math
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TM_DIR = os.path.join(REPO_ROOT, "data_release", "wetlab", "tm_raw")
OUT_CSV = os.path.join(REPO_ROOT, "data_release", "wetlab", "tm_rigorous_analysis.csv")

# Secondary structure class from CD spectra & author summary (Tm_CD_author_summary.xlsx)
SS_CLASS = {
    "5O45-18": "alpha", "5O45-28": "alpha", "5O45-50": "alpha",
    "7RBY-34": "alpha", "7RBY-40": "beta",  "7RBY-75": "alpha",
    "7RBY-81": "alpha", "7RBY-94": "alpha",
    "VE1": "alpha", "VE3": "beta", "VE4": "alpha", "VE5": "beta",
    "VE6": "beta",  "VE7": "beta", "VE8": "beta",  "VE9": "alpha",
    "VE10": "beta", "VE11": "beta", "VE12": "alpha",
}

AUTHOR_REPORTED = {
    "5O45-18": ">90", "5O45-28": ">90", "5O45-50": ">90",
    "7RBY-34": ">90", "7RBY-40": "82.7", "7RBY-75": "65.3",
    "7RBY-81": "78.9", "7RBY-94": "76.2",
    "VE1": ">90", "VE3": "Not Detected", "VE4": ">90", "VE5": "Not Detected",
    "VE6": "Not Detected", "VE7": "Not Detected", "VE8": "Not Detected", "VE9": "71.2",
    "VE10": "Not Detected", "VE11": "Not Detected", "VE12": ">90",
}


def is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def parse_chirascan_tm(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    ramp_rate = None
    for ln in lines[:30]:
        if "ramp-rate" in ln.lower():
            m = re.search(r"ramp-rate of\s*([0-9.]+)\s*degrees", ln, flags=re.I)
            if m:
                ramp_rate = float(m.group(1))

    idx = None
    for i in range(len(lines) - 2):
        if lines[i].strip().startswith("CircularDichroism") and lines[i + 1].strip().startswith("Temperature"):
            idx = i + 2
            break
    if idx is None:
        return None, ramp_rate

    idx += 1
    rows = []
    for j in range(idx, len(lines)):
        parts = [p.strip() for p in lines[j].split(",") if p.strip() != ""]
        nums = [p for p in parts if is_float(p)]
        if len(nums) < 2:
            if rows:
                break
            continue
        rows.append((float(nums[0]), float(nums[1])))
    df = pd.DataFrame(rows, columns=["T", "CD"]).sort_values("T").reset_index(drop=True)
    return df, ramp_rate


def logistic_4p(T, y_low, y_high, Tm, k):
    z = np.clip((Tm - T) / np.maximum(k, 1e-3), -60.0, 60.0)
    return y_low + (y_high - y_low) / (1.0 + np.exp(z))


def canonical_name(fname: str) -> str:
    stem = os.path.splitext(os.path.basename(fname))[0].lower().replace("tm", "")
    if stem.startswith("5o"):
        return f"5O45-{stem[2:]}"
    if stem.startswith("7r"):
        return f"7RBY-{stem[2:]}"
    if stem.startswith("ve"):
        return f"VE{stem[2:]}"
    return stem.upper()


def analyze_one(path: str) -> dict:
    df, ramp_rate = parse_chirascan_tm(path)
    T = df["T"].to_numpy(dtype=float)
    Y = df["CD"].to_numpy(dtype=float)
    n = len(T)
    cname = canonical_name(path)
    ss = SS_CLASS.get(cname, "unknown")

    cd_20_25 = float(np.median(Y[T <= 25.0]))
    cd_85_90 = float(np.median(Y[T >= 85.0]))
    delta_cd = cd_85_90 - cd_20_25
    pct_retained_90 = (cd_85_90 / cd_20_25 * 100.0) if abs(cd_20_25) > 1e-6 else float("nan")

    slope_lo = float(np.polyfit(T[T <= 40.0], Y[T <= 40.0], 1)[0])
    slope_hi = float(np.polyfit(T[T >= 75.0], Y[T >= 75.0], 1)[0])
    slope_ratio_hi_lo = slope_hi / (abs(slope_lo) + 1e-4)

    # Linear drift null model (2 parameters)
    lin_coef = np.polyfit(T, Y, 1)
    y_lin = np.polyval(lin_coef, T)
    ss_res_lin = float(np.sum((Y - y_lin) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2)) + 1e-12
    r2_lin = 1.0 - ss_res_lin / ss_tot
    aic_lin = n * math.log(max(ss_res_lin / n, 1e-12)) + 2 * 2

    # Four-parameter two-state logistic fit (4 parameters)
    p0 = [cd_20_25, cd_85_90, 70.0, 5.0]
    unbounded_ok = True
    try:
        popt_u, pcov_u = curve_fit(
            logistic_4p, T, Y, p0=p0,
            bounds=([-100.0, -100.0, 0.0, 0.5], [100.0, 100.0, 200.0, 40.0]),
            maxfev=40000,
        )
        y_low, y_high, Tm, k = [float(v) for v in popt_u]
        yhat = logistic_4p(T, *popt_u)
        ss_res = float(np.sum((Y - yhat) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        rmse = float(np.sqrt(ss_res / n))
        aic_log = n * math.log(max(ss_res / n, 1e-12)) + 2 * 4
        delta_aic = aic_lin - aic_log  # positive => logistic strongly outperforms linear drift
        tm_se = float(math.sqrt(pcov_u[2, 2])) if np.isfinite(pcov_u[2, 2]) and pcov_u[2, 2] >= 0 else float("nan")
        ci_lo = Tm - 1.96 * tm_se
        ci_hi = Tm + 1.96 * tm_se
        frac_at_90 = float(1.0 / (1.0 + math.exp(np.clip((Tm - 90.0) / max(k, 1e-3), -60, 60))))
        frac_at_20 = float(1.0 / (1.0 + math.exp(np.clip((Tm - 20.0) / max(k, 1e-3), -60, 60))))
    except Exception:
        unbounded_ok = False
        y_low = y_high = Tm = k = r2 = rmse = aic_log = delta_aic = tm_se = ci_lo = ci_hi = frac_at_90 = frac_at_20 = float("nan")

    # Biophysically grounded 4-class decision rules
    if ss == "beta" and delta_cd <= 0.5:
        status = "Not detected at 222 nm (beta-sheet)"
        reported = "Not detected (beta-sheet)"
        reason = f"Beta-sheet construct monitored at 222 nm; no positive unfolding transition (delta_CD={delta_cd:.2f} mdeg)"
    elif (
        unbounded_ok
        and 30.0 <= Tm <= 83.0
        and r2 >= 0.90
        and (r2 - r2_lin) >= 0.08  # genuine sigmoidal curvature beyond linear drift
        and np.isfinite(tm_se)
        and (1.96 * tm_se) <= 5.0
        and delta_cd >= 1.5
        and frac_at_90 >= 0.85
        and frac_at_20 <= 0.15
    ):
        status = "Bounded cooperative Tm"
        reported = f"{Tm:.1f} +/- {1.96 * tm_se:.1f} C"
        reason = f"Complete sigmoidal transition within 20-90 C (R2_log={r2:.4f} vs R2_lin={r2_lin:.4f}, frac@90C={frac_at_90:.2f})"
    elif unbounded_ok and delta_cd >= 1.0 and (Tm > 83.0 or (slope_hi > 1.5 * max(slope_lo, 0.01) and frac_at_90 < 0.85)):
        status = "Incomplete high-T transition (>85-90 C)"
        reported = ">85-90 C (incomplete)"
        reason = f"High-T unfolding onset without upper plateau by 90 C (fitted Tm={Tm:.1f} C, retained@90C={pct_retained_90:.1f}%, slope_75_90={slope_hi:.3f})"
    elif pct_retained_90 >= 74.0 and cd_20_25 <= -3.0:
        status = "Thermally stable alpha-helix (no unfolding <=90 C)"
        reported = ">90 C (no cooperative unfolding <=90 C)"
        reason = f"Retains {pct_retained_90:.1f}% of 222 nm ellipticity at 90 C with near-linear drift (R2_lin={r2_lin:.3f}, R2_log={r2:.3f}, delta_CD={delta_cd:.2f} mdeg)"
    else:
        status = "Unconstrained / No clear cooperative transition"
        reported = "Not detected / Unconstrained"
        reason = f"Does not meet bounded sigmoid criteria (R2_log={r2:.3f}, R2_lin={r2_lin:.3f}, delta_CD={delta_cd:.2f} mdeg)"

    return {
        "Construct": cname,
        "SS_Class": ss,
        "Author_Excel_Tm_C": AUTHOR_REPORTED.get(cname, ""),
        "Raw_File": os.path.basename(path),
        "N_points": n,
        "Ramp_Rate_C_per_min": ramp_rate,
        "CD_20_25C_mdeg": round(cd_20_25, 3),
        "CD_85_90C_mdeg": round(cd_85_90, 3),
        "Delta_CD_mdeg": round(delta_cd, 3),
        "Pct_CD_Retained_at_90C": round(pct_retained_90, 1),
        "Slope_20_40C": round(slope_lo, 4),
        "Slope_75_90C": round(slope_hi, 4),
        "R2_Linear": round(r2_lin, 4),
        "R2_Logistic": round(r2, 4) if np.isfinite(r2) else np.nan,
        "Delta_AIC_Lin_minus_Log": round(delta_aic, 1) if np.isfinite(delta_aic) else np.nan,
        "Fitted_Tm_C": round(Tm, 2) if np.isfinite(Tm) else np.nan,
        "Tm_SE_C": round(tm_se, 3) if np.isfinite(tm_se) else np.nan,
        "Tm_CI95_low_C": round(ci_lo, 2) if np.isfinite(ci_lo) else np.nan,
        "Tm_CI95_high_C": round(ci_hi, 2) if np.isfinite(ci_hi) else np.nan,
        "Transition_Width_k_C": round(k, 2) if np.isfinite(k) else np.nan,
        "Frac_Unfolded_at_90C": round(frac_at_90, 3) if np.isfinite(frac_at_90) else np.nan,
        "Classification": status,
        "Recommended_Report": reported,
        "Diagnostic_Note": reason,
    }


def main():
    files = sorted(glob.glob(os.path.join(TM_DIR, "*tm.csv")))
    rows = [analyze_one(p) for p in files]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved rigorous Tm analysis ({len(df)} constructs) -> {OUT_CSV}\n")
    cols = [
        "Construct", "SS_Class", "Author_Excel_Tm_C", "Pct_CD_Retained_at_90C",
        "R2_Linear", "R2_Logistic", "Fitted_Tm_C", "Tm_SE_C", "Classification", "Recommended_Report"
    ]
    print(df[cols].to_string(index=False))
    print("\nSummary counts:")
    print(df["Classification"].value_counts().to_string())


if __name__ == "__main__":
    main()
