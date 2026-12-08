"""Shared helpers for the white-matter ADC/FLAIR investigation (inv_wm_*.py).

Reads the extended voxel tables from inv_wm_01_build.py, derives normalised outcomes, bins them
exactly like code/02_voxel_tables.py (4 Gy dose band x distance band), and computes per-patient
dose slopes exactly like code/16_patient_slopes.py (weighted LS of bin means on (EQD2/60)^0.6,
exp(-dist/15 mm) and an intercept, per scan; voxel-weighted average per patient; sign test and
Wilcoxon across patients).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "data" / "derived_inv_wm"
INV.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "investigations" / "wm_flair"
RES.mkdir(parents=True, exist_ok=True)
DOSE_BINS = np.arange(0, 68, 4.0)
DIST_BINS = np.array([0, 5, 10, 20, 30, 200.0])


def scans():
    s = pd.read_csv(INV / "scans.csv")
    return s


def ids():
    return sorted(int(p.stem) for p in (INV / "voxels").glob("*.parquet"))


def load(pid, sc, normal=True):
    """One patient's voxels joined with scan-level reference stats, restricted to the paper's
    'normal brain outside the target' (dist >= 10 mm, dose < 85% of prescription) if normal."""
    v = pd.read_parquet(INV / "voxels" / f"{pid:03d}.parquet")
    v = v.merge(sc, on=["id", "tp"], how="left")
    if normal:
        v = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * v.dose_presc)]
    return v


def add_outcomes(v):
    """Normalised FLAIR variants and ADC."""
    o = {}
    if "flair0" in v:
        f0, f1 = v.flair0.astype(float), v.flair1.astype(float)
        o["fl_orig"] = f1 / v.flair_orig_med1 - f0 / v.flair_orig_med0            # as in the paper
        o["fl_wm"] = f1 / v.flair_wm_med1 - f0 / v.flair_wm_med0                  # WM-only reference
        o["fl_log"] = np.log(np.clip(f1, 1, None) / v.flair_orig_med1) - np.log(np.clip(f0, 1, None) / v.flair_orig_med0)
        o["fl_logwm"] = np.log(np.clip(f1, 1, None) / v.flair_wm_med1) - np.log(np.clip(f0, 1, None) / v.flair_wm_med0)
        o["fl_z"] = (f1 - v.flair_wm_med1) / v.flair_wm_rsd1 - (f0 - v.flair_wm_med0) / v.flair_wm_rsd0
        o["fl_base_z"] = (f0 - v.flair_wm_med0) / v.flair_wm_rsd0                    # baseline FLAIR vs low-dose WM
        o["fl_base_n"] = f0 / v.flair_orig_med0
    if "adc0" in v:
        o["adc"] = v.adc1.astype(float) - v.adc0.astype(float)
        o["adc_base_z"] = (v.adc0 - v.adc_wm_med0) / v.adc_wm_rsd0
        o["adc_rel"] = (v.adc1 - v.adc_wm_med1) - (v.adc0 - v.adc_wm_med0)       # ADC change relative to low-dose WM
    return v.assign(**o)


def binned(v, y, extra_keys=()):
    """Bin voxels (already subset) by scan x dose band x distance band; returns bin means."""
    d = v[["id", "tp", "dose", "dist_gtv", "n_fx", "dose_presc", "weeks_since_rt_end", *extra_keys]].copy()
    d["y"] = np.asarray(y, float)
    d = d[np.isfinite(d.y)]
    d["db"] = np.digitize(d.dose, DOSE_BINS)
    d["xb"] = np.digitize(d.dist_gtv, DIST_BINS)
    g = d.groupby(["id", "tp", "db", "xb", *extra_keys], observed=True).agg(
        dose_mean=("dose", "mean"), dist_gtv_mean=("dist_gtv", "mean"), y_mean=("y", "mean"), y_std=("y", "std"),
        y_count=("y", "size"), n_fx=("n_fx", "first"), dose_presc=("dose_presc", "first"),
        weeks=("weeks_since_rt_end", "first")).reset_index()
    return g


def scan_slopes(b, min_n=30, min_bins=6, covars=()):
    b = b[b.y_count >= min_n]
    rows = []
    for (pid, tp), g in b.groupby(["id", "tp"]):
        if len(g) < min_bins:
            continue
        e = g.dose_mean * (g.dose_mean / g.n_fx + 2) / 4
        X = [np.ones(len(g)), (np.clip(e, 0, None) / 60) ** 0.6, np.exp(-g.dist_gtv_mean / 15)]
        X += [g[c].values for c in covars]
        X = np.column_stack(X)
        w = np.sqrt(g.y_count.values.astype(float))
        beta = np.linalg.lstsq(X * w[:, None], g.y_mean.values * w, rcond=None)[0]
        rows.append({"id": pid, "tp": tp, "slope": beta[1], "n": g.y_count.sum(), "weeks": g.weeks.iloc[0]})
    return pd.DataFrame(rows)


def patient_test(s, label=""):
    if s is None or len(s) == 0:
        return {"set": label, "n_patients": 0}
    p = s.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)
    pos = int((p > 0).sum())
    return {"set": label, "n_patients": len(p), "n_positive": pos, "median_slope": float(p.median()),
            "mean_slope": float(p.mean()), "sign_test_p": binomtest(pos, len(p)).pvalue,
            "wilcoxon_p": wilcoxon(p).pvalue if len(p) > 5 else np.nan}


def fmt(df):
    return df.to_string(index=False, float_format=lambda x: f"{x:.4g}")
