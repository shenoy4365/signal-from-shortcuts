"""Investigation (WM ADC/FLAIR) step 4: anatomically defined tissue, cleaner normalisation,
baseline-normal restriction and smooth-field (bias) removal, with patient-level slope tests.

Tissue definitions (all at baseline, all within 'normal brain outside the target'):
  PAR        k-means GM-like or WM-like (the paper's parenchyma, tissue0 in {2,3})
  GMlike / WMlike   the paper's classes
  DEEP       PAR, depth >= 15 mm from the brain surface and >= 6 mm from baseline CSF
             (white-matter proxy: centrum semiovale / corona radiata; few cortical voxels)
  DEEP_SUPRA DEEP above the highest ventricular slice (centrum semiovale only; no deep GM nuclei)
  SUPERF     GM-like, depth < 10 mm (cortical ribbon proxy, includes juxtacortical WM)
  WMlike_bnd / WMlike_deep  WM-like split by distance to CSF (< 6 / >= 6 mm)
  *_N        additionally baseline FLAIR and ADC within +-2 robust SD of that patient's low-dose
             (<5 Gy), far (>=30 mm) DEEP tissue (ADC criterion only where ADC exists)
Outcomes:
  fl_orig    paper's FLAIR change (scan / median of GM+WM-like <5 Gy >=30 mm reference)
  fl_deep    log FLAIR change normalised to the low-dose far DEEP reference of the same scan
  fl_deep_f1 / fl_deep_f2   fl_deep minus a 1st / 2nd-order polynomial field in (x,y,z), fitted per
             scan to PAR voxels with EQD2 < 10 Gy only, then extrapolated (bias-field control)
  adc, adc_f1, adc_f2       ADC change, and with the same smooth-field removal
  logjac
Output: results/investigations/wm_flair/anat_bins.parquet, anat_slopes.csv, anat_summary.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("L", ROOT / "code" / "inv_wm_lib.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def poly(v, order):
    x, y, z = [(v[c].values - v[c].values.mean()) / 30.0 for c in ("ix", "iy", "iz")]
    cols = [np.ones(len(v)), x, y, z]
    if order >= 2:
        cols += [x * x, y * y, z * z, x * y, x * z, y * z]
    return np.column_stack(cols)


def field_removed(v, y, fit_mask, order):
    """Per scan: fit y ~ poly(x,y,z) on fit_mask voxels, subtract prediction from all voxels."""
    out = np.full(len(v), np.nan)
    for tp in v.tp.unique():
        s = (v.tp == tp).values
        fm = s & fit_mask & np.isfinite(y)
        if fm.sum() < 500:
            continue
        X = poly(v[s], order)
        Xf = X[fm[s]]
        beta = np.linalg.lstsq(Xf, y[fm], rcond=None)[0]
        out[s] = y[s] - X @ beta
    return out


def per_patient(v):
    t0 = v.tissue0.values
    par = np.isin(t0, (2, 3))
    deep = par & (v.depth.values >= 15) & (v.dist_csf.values >= 6)
    # per-scan reference: low-dose far DEEP tissue
    o = {}
    ref = deep & (v.dose.values < 5) & (v.dist_gtv.values >= 30)
    fz = np.full(len(v), np.nan)
    az = np.full(len(v), np.nan)
    has_fl = "flair0" in v
    has_adc = "adc0" in v
    if has_fl:
        o["fl_orig"] = (v.flair1 / v.flair_orig_med1 - v.flair0 / v.flair_orig_med0).values
        fd = np.full(len(v), np.nan)
    for tp in v.tp.unique():
        s = (v.tp == tp).values
        r = s & ref
        if r.sum() < 200:
            continue
        if has_fl and np.isfinite(v.flair0.values[r]).all():
            f0, f1 = v.flair0.values, v.flair1.values
            m0 = np.median(f0[r])
            l0 = np.log(np.clip(f0[r], 1, None) / m0)
            if np.isfinite(f1[r]).all():
                m1 = np.median(f1[r])
                fd[s] = np.log(np.clip(f1[s], 1, None) / m1) - np.log(np.clip(f0[s], 1, None) / m0)
            q1, q3 = np.percentile(l0, [25, 75])
            fz[s] = (np.log(np.clip(f0[s], 1, None) / m0) - np.median(l0)) / ((q3 - q1) / 1.349)
        if has_adc and np.isfinite(v.adc0.values[r]).all():
            a0 = v.adc0.values
            q1, q2, q3 = np.percentile(a0[r], [25, 50, 75])
            az[s] = (a0[s] - q2) / ((q3 - q1) / 1.349)
    lowd = par & (v.eqd2.values < 10)
    if has_fl:
        o["fl_deep"] = fd
        o["fl_deep_f1"] = field_removed(v, fd, lowd, 1)
        o["fl_deep_f2"] = field_removed(v, fd, lowd, 2)
    if has_adc:
        a = (v.adc1 - v.adc0).values.astype(float)
        o["adc"] = a
        o["adc_f1"] = field_removed(v, a, lowd, 1)
        o["adc_f2"] = field_removed(v, a, lowd, 2)
    if "logjac" in v:
        o["logjac"] = v.logjac.values.astype(float)
    # baseline-normal: within +-2 robust SD of low-dose far DEEP tissue on every available modality
    normal = ((np.abs(fz) < 2) | ~np.isfinite(fz)) & ((np.abs(az) < 2) | ~np.isfinite(az))
    normal &= np.isfinite(fz) | np.isfinite(az)
    gml, wml = t0 == 2, t0 == 3
    ipsi = v.ipsi.values == 1
    strata = {
        "PAR": par, "GMlike": gml, "WMlike": wml,
        "GMlike_deep": gml & deep, "GMlike_superf": gml & (v.depth.values < 10),
        "WMlike_bnd": wml & (v.dist_csf.values < 6), "WMlike_deep": wml & (v.dist_csf.values >= 6),
        "DEEP": deep, "DEEP_SUPRA": deep & (v.supra.values == 1), "SUPERF": gml & (v.depth.values < 10),
        "DEEP_N": deep & normal, "DEEP_SUPRA_N": deep & (v.supra.values == 1) & normal, "SUPERF_N": gml & (v.depth.values < 10) & normal,
        "DEEP_ipsi": deep & ipsi, "DEEP_contra": deep & ~ipsi,
        "DEEP_N_ipsi": deep & normal & ipsi,
        "DEEP_abn": deep & ~normal & (np.isfinite(fz) | np.isfinite(az)),
    }
    return o, strata, fz, az


def main():
    sc = L.scans()
    allb = []
    for pid in L.ids():
        v = L.load(pid, sc)
        if len(v) == 0:
            continue
        o, strata, fz, az = per_patient(v)
        for sn, m in strata.items():
            if m.sum() == 0:
                continue
            vm = v[m]
            for oc, y in o.items():
                yy = y[m]
                if not np.isfinite(yy).any():
                    continue
                b = L.binned(vm, yy)
                if len(b):
                    allb.append(b.assign(stratum=sn, outcome=oc))
        print(pid, flush=True)
    B = pd.concat(allb, ignore_index=True)
    B.to_parquet(L.RES / "anat_bins.parquet", index=False)
    summarize(B, sc)


def summarize(B, sc):
    rows, sl = [], []
    sc = sc.set_index(["id", "tp"])
    for (st, oc), b in B.groupby(["stratum", "outcome"]):
        s = L.scan_slopes(b)
        if len(s) == 0:
            continue
        s = s.join(sc[["scanner_change", "rano_t0_to_tk"]], on=["id", "tp"])
        sl.append(s.assign(stratum=st, outcome=oc))
        rows.append({**L.patient_test(s, st), "outcome": oc, "subset": "all"})
        rows.append({**L.patient_test(s[~s.scanner_change.astype(bool)], st), "outcome": oc, "subset": "same scanner"})
        rows.append({**L.patient_test(s[s.rano_t0_to_tk != "Progressive Disease (PD)"], st), "outcome": oc, "subset": "excl PD"})
    S = pd.DataFrame(rows)[["outcome", "set", "subset", "n_patients", "n_positive", "median_slope", "mean_slope", "sign_test_p", "wilcoxon_p"]]
    S = S.rename(columns={"set": "stratum"}).sort_values(["outcome", "subset", "stratum"])
    S.to_csv(L.RES / "anat_summary.csv", index=False)
    pd.concat(sl).to_csv(L.RES / "anat_slopes.csv", index=False)
    print(L.fmt(S[S.subset == "all"]))


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summarize(pd.read_parquet(L.RES / "anat_bins.parquet"), L.scans())
    else:
        main()
