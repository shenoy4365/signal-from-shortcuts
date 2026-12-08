"""White-matter / FLAIR / ADC / log|J| numbers (results/investigations/wm_flair/, wm_flair.md).

Class P = GM-like (k-means class 2), class B = WM-like (class 3). Summary rows are looked up by their
`set` label ("<outcome> | <stratum> | <test>"); patient-level values are median per-patient slope,
n positive / N patients, Wilcoxon p. Two values are computed here rather than read from a summary:
  QCBstable  per-scan fraction of baseline class-B voxels (tissue0 == 3) that are class B at follow-up
             (tissuek == 3), all rows of data/derived_inv_wm/voxels/*.parquet; median and IQR over scans.
  ADCPanat   bootstrap 95% CI of the median per-patient adjusted class-P ADC slope: patient slopes from
             anatadj_bins.parquet (inv_wm_lib.scan_slopes, voxel-weighted per patient), 2000 resamples of
             patients, numpy default_rng(0) (same procedure as boot_median in inv_wm_11_figures.py).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _lib():
    spec = importlib.util.spec_from_file_location("inv_wm_lib", ROOT / "code" / "inv_wm_lib.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- formatting
def fp(p):
    """p-value: 2 decimals from 0.10 up, 3 decimals down to 0.001, else a×10^{-b} (1 significant digit)."""
    if p >= 0.0995:
        return f"{p:.2f}"
    if 0.045 <= p < 0.055 and f"{p:.3f}" == "0.050" and abs(p - 0.05) > 1e-12:
        return f"{p:.4f}"   # never round across 0.05
    if p >= 0.00095:
        return f"{p:.3f}"
    m, e = f"{p:.0e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def P(p):
    return f"$p={fp(p)}$"


def fs(x, d=3):
    """Signed slope in math mode, d decimals (an exact-looking zero is printed unsigned, not as -0.000)."""
    s = f"{x:+.{d}f}"
    return f"${0:.{d}f}$" if float(s) == 0 else f"${s}$"


def fadc(x):
    """Signed ADC slope (x1e-6 mm^2/s): integer when |x| >= 10, else one decimal."""
    return f"${x:+.0f}$" if abs(x) >= 9.95 else f"${x:+.1f}$"


def fint(x):
    """Unsigned-style integer in math mode (minus sign only), for CI bounds."""
    return f"${x:.0f}$"


def pct(x):
    return f"{100 * x:.0f}\\%"


def frac(r):
    return f"{int(r.n_positive)}/{int(r.n_patients)}"


# ---------------------------------------------------------------- lookups
def _row(df, label):
    r = df[df["set"] == label]
    if len(r) != 1:
        raise KeyError(f"expected one row '{label}', found {len(r)}")
    return r.iloc[0]


def _boot_median_ci(x, n=2000, seed=0):
    x = np.asarray(x)
    m = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return np.quantile(m, 0.025), np.quantile(m, 0.975)


def _class_b_stability(D):
    fr = []
    for f in sorted((D / "derived_inv_wm" / "voxels").glob("*.parquet")):
        v = pd.read_parquet(f, columns=["tp", "tissue0", "tissuek"])
        for _, g in v[v.tissue0 == 3].groupby("tp"):
            fr.append((g.tissuek == 3).mean())
    if not fr:
        raise FileNotFoundError(D / "derived_inv_wm" / "voxels")
    return np.median(fr), np.percentile(fr, 25), np.percentile(fr, 75)


def macros(R, D):
    W = R / "wm_flair"
    rd = lambda name: pd.read_csv(W / name)
    qc = pd.read_csv(W / "tissue_qc_summary.csv", index_col=0)["median"]
    st, pc, plj = rd("strata_summary.csv"), rd("placebo_cross_summary.csv"), rd("placebo_cross_logjac_summary.csv")
    aa, ag, ac = rd("anatadj_summary.csv"), rd("anatadj_geom_summary.csv"), rd("anatadj_csf_summary.csv")
    ai, aci, ljr = rd("anatadj_inject_summary.csv"), rd("anatadj_csf_inject_summary.csv"), rd("logjac_real_summary.csv")
    rec = rd("anatadj_inject_recovery.csv")
    out = {}

    # --- tissue-class QC
    out["QCdeepP"] = pct(qc["deep_far_csf_frac_gm"])
    out["QCdeepB"] = pct(qc["deep_far_csf_frac_wm"])
    out["QCBnearCSF"] = pct(qc["wm_frac_dcsf<6"])
    out["QCadcP"] = f"{qc['gm_adc']:.0f}"
    out["QCadcB"] = f"{qc['wm_adc']:.0f}"
    m, q1, q3 = _class_b_stability(D)
    out["QCBstable"] = f"a median of {pct(m)} (IQR {100 * q1:.0f}--{pct(q3)})"

    # --- FLAIR class B
    r = _row(st, "fl_orig | WM_csf<6")
    out["FLBnear"] = f"{fs(r.median_slope)} ({frac(r)} positive, Wilcoxon {P(r.wilcoxon_p)})"
    r = _row(st, "fl_orig | WM_csf>=6")
    out["FLBfar"] = f"{fs(r.median_slope)} ({frac(r)}, {P(r.wilcoxon_p)})"
    r = _row(pc, "fl_orig | WMlike | slope_dose_only")
    out["FLBplacebo"] = f"{fs(r.median_slope)} (Wilcoxon {P(r.wilcoxon_p)})"
    r = _row(ac, "fl_orig_adj | WMlike | real dose")
    out["FLBcsfadj"] = f"{fs(r.median_slope)} ({frac(r)}, {P(r.wilcoxon_p)})"
    out["FLdeepreal"] = fs(_row(ac, "fl_orig | DEEP | real dose").median_slope)
    out["FLdeepplacebo"] = fs(_row(pc, "fl_orig | DEEP | slope_dose_only").median_slope)

    # --- ADC class P controls
    r = _row(pc, "adc | GMlike | slope_dose_only")
    out["ADCPplacebo"] = f"{fadc(r.median_slope)} (Wilcoxon {P(r.wilcoxon_p)})"
    out["ADCPreal"] = fadc(_row(aa, "adc | GMlike | real dose").median_slope)
    r = _row(aa, "adc_adj | GMlike | real dose")
    L = _lib()
    B = pd.read_parquet(W / "anatadj_bins.parquet")
    s = L.scan_slopes(B[(B.stratum == "GMlike") & (B.outcome == "adc_adj")])
    ps = s.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)
    if not np.isclose(ps.median(), r.median_slope, rtol=1e-9):
        raise ValueError("anatadj_bins.parquet does not reproduce anatadj_summary.csv (adc_adj | GMlike)")
    lo, hi = _boot_median_ci(ps.values)
    out["ADCPanat"] = (f"{fadc(r.median_slope)} ({frac(r)} positive, {P(r.wilcoxon_p)}; "
                       f"bootstrap 95\\% CI {fint(lo)} to {fint(hi)})")
    r = _row(ag, "adc_adj | GMlike | real dose")
    out["ADCPanatgeom"] = f"{fadc(r.median_slope)} ({P(r.wilcoxon_p)})"
    r = _row(ac, "adc_adj | GMlike | real dose")
    out["ADCPanatcsf"] = f"{fadc(r.median_slope)} ({P(r.wilcoxon_p)})"
    rr = rec[(rec.stratum == "GMlike") & (rec.outcome == "adc_adj")].iloc[0]
    out["ADCPanatrecov"] = f"{rr.median_recovery:.2f}"
    out["ADCPanatinjp"] = fp(_row(ai, "adc_adj | GMlike | real dose").wilcoxon_p)

    # --- borrowed dose with the distance term
    r = _row(pc, "fl_orig | WMlike | slope_dose_dist")
    out["FLBplaceboDist"] = f"{fs(r.median_slope)} ({frac(r)} positive, {P(r.wilcoxon_p)})"
    r = _row(pc, "fl_orig | GMlike | slope_dose_only")
    out["FLPplacebo"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"
    r = _row(pc, "fl_orig | GMlike | slope_dose_dist")
    out["FLPplaceboDist"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"
    r = _row(pc, "adc | GMlike | slope_dose_dist")
    out["ADCPplaceboDist"] = f"{fadc(r.median_slope)} ({P(r.wilcoxon_p)})"

    # --- CSF-only adjustment with an injected effect
    r = _row(aci, "fl_orig_adj | WMlike | real dose")
    out["FLBcsfinj"] = f"{fs(r.median_slope)} ({frac(r)} positive, {P(r.wilcoxon_p)})"
    r = _row(aci, "adc_adj | GMlike | real dose")
    out["ADCPcsfinj"] = f"{fadc(r.median_slope)} ({frac(r)} positive, {P(r.wilcoxon_p)})"

    # --- log|J|, real dose
    r = _row(ljr, "logjac | WMlike | real dose")
    out["LJBreal"] = f"{fs(r.median_slope)} ({frac(r)} positive, Wilcoxon {P(r.wilcoxon_p)})"
    r = _row(ljr, "logjac | WMlike_bnd | real dose")
    out["LJBnear"] = f"{fs(r.median_slope)} ({frac(r)}, {P(r.wilcoxon_p)})"
    r = _row(ljr, "logjac | WMlike_deep | real dose")
    out["LJBfar"] = f"{fs(r.median_slope)} ({frac(r)}, {P(r.wilcoxon_p)})"
    r = _row(ljr, "logjac | SUPERF | real dose")
    out["LJSreal"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"

    # --- log|J|, borrowed dose
    r = _row(plj, "logjac | WMlike | slope_dose_only")
    out["LJBplacebo"] = f"{fs(r.median_slope)} ({frac(r)}, {P(r.wilcoxon_p)})"
    r = _row(plj, "logjac | WMlike | slope_dose_dist")
    out["LJBplaceboDist"] = f"{fs(r.median_slope)} ({frac(r)}, {P(r.wilcoxon_p)})"
    r = _row(plj, "logjac | SUPERF | slope_dose_only")
    out["LJSplacebo"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"

    # --- log|J|, class P and deep under the controls
    r = _row(ljr, "logjac | GMlike | real dose")
    out["LJPreal"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"
    r = _row(plj, "logjac | GMlike | slope_dose_only")
    out["LJPplacebo"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"
    r = _row(plj, "logjac | GMlike | slope_dose_dist")
    out["LJPplaceboDist"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"
    r = _row(ljr, "logjac | DEEP | real dose")
    out["LJdeep"] = f"{fs(r.median_slope)} ({P(r.wilcoxon_p)})"
    return out
