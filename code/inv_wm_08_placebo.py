"""Investigation (WM ADC/FLAIR) step 8: mirrored-dose placebo (negative control).

The dose map is mirrored across the brain midline (left-right flip about the t0 brain-mask
centroid), giving a 'placebo dose' with the same spatial shape as the real plan but centred on
the contralateral homologue of the tumour. In contralateral voxels (real EQD2 < 20 Gy), per-scan
voxel-level OLS: y ~ 1 + S(placebo) + exp(-placebo distance/15 mm) + S(real), with
S(x) = (EQD2/60)^0.6. A real radiation effect predicts a placebo coefficient of ~0 (the real dose
is adjusted for); an artefact tied to generic anatomy with a dose-like shape (central vs
peripheral, periventricular) predicts a non-zero placebo coefficient of the same sign as the
real-dose result. For comparison, the same voxel-level model with the real dose (and real
distance) is fitted in ipsilateral voxels; 'real_contra' is the real-dose coefficient of the
contralateral model, and 'placebo_lt5Gy' repeats the placebo test in contralateral voxels with real
EQD2 < 5 Gy (no real-dose term).
Output: results/investigations/wm_flair/placebo_summary.csv, placebo_slopes.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]


def imp(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L = imp("L", "inv_wm_lib.py")
A = imp("A", "inv_wm_04_anat.py")
SRC = ROOT / "data" / "cfb_gbm_2mm"
STRATA = ["GMlike", "WMlike", "DEEP_N", "SUPERF_N", "WMlike_bnd"]
OUTC = ["adc", "fl_orig"]


def main():
    sc = L.scans()
    rows = []
    for pid in L.ids():
        v = L.load(pid, sc, normal=False)
        v = v[v.dist_gtv >= 10]
        if len(v) == 0:
            continue
        o, strata, fz, az = A.per_patient(v)
        z = np.load(SRC / f"{pid:03d}.npz")
        dose = z["rtdose"].astype(np.float32)
        m0 = z["t0_brain_mask"] >= 230
        gtv = z["t0_gtv"] > 127 if "t0_gtv" in z.files else None
        if gtv is None or not gtv.any():
            continue
        ii = np.indices(dose.shape)[0]
        mid = float(ii[m0].mean())
        n0 = dose.shape[0]
        ixm = np.clip(np.round(2 * mid - v.ix.values).astype(int), 0, n0 - 1)
        dpl = dose[ixm, v.iy.values, v.iz.values]
        # mirrored GTV distance
        gtv_m = np.zeros_like(gtv)
        src = np.clip(np.round(2 * mid - np.arange(n0)).astype(int), 0, n0 - 1)
        gtv_m[:] = gtv[src]
        dist_m = ndi.distance_transform_edt(~gtv_m, sampling=2.0)[v.ix.values, v.iy.values, v.iz.values]
        nfx = v.n_fx.values
        Sp = (np.clip(dpl * (dpl / nfx + 2) / 4, 0, None) / 60) ** 0.6
        Sr = (np.clip(v.dose.values * (v.dose.values / nfx + 2) / 4, 0, None) / 60) ** 0.6
        Dp, Dr = np.exp(-dist_m / 15), np.exp(-v.dist_gtv.values / 15)
        contra = (v.ipsi.values == 0) & (v.eqd2.values < 20) & (dist_m >= 10) & (dpl < 0.85 * v.dose_presc.values)
        ipsi = (v.ipsi.values == 1) & (v.dose.values < 0.85 * v.dose_presc.values)
        for sn in STRATA:
            for oc in OUTC:
                if oc not in o:
                    continue
                y = o[oc]
                for tp in v.tp.unique():
                    base = strata[sn] & (v.tp.values == tp) & np.isfinite(y)
                    r = {"id": pid, "tp": tp, "stratum": sn, "outcome": oc}
                    mc = base & contra
                    if mc.sum() >= 300 and np.ptp(Sp[mc]) > 0.2:
                        X = np.column_stack([np.ones(mc.sum()), Sp[mc], Dp[mc], Sr[mc]])
                        bb = np.linalg.lstsq(X, y[mc], rcond=None)[0]
                        r["placebo"], r["real_contra"] = bb[1], bb[3]
                        r["n_c"] = int(mc.sum())
                    m5 = mc & (v.eqd2.values < 5)
                    if m5.sum() >= 300 and np.ptp(Sp[m5]) > 0.2:
                        X = np.column_stack([np.ones(m5.sum()), Sp[m5], Dp[m5]])
                        r["placebo_lt5Gy"] = np.linalg.lstsq(X, y[m5], rcond=None)[0][1]
                        r["n_c5"] = int(m5.sum())
                    mi = base & ipsi
                    if mi.sum() >= 300 and np.ptp(Sr[mi]) > 0.2:
                        X = np.column_stack([np.ones(mi.sum()), Sr[mi], Dr[mi]])
                        r["real_ipsi"] = np.linalg.lstsq(X, y[mi], rcond=None)[0][1]
                        r["n_i"] = int(mi.sum())
                    if len(r) > 4:
                        rows.append(r)
        print(pid, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(L.RES / "placebo_slopes.csv", index=False)
    out = []
    for (sn, oc), g in R.groupby(["stratum", "outcome"]):
        for col, n in (("placebo", "n_c"), ("real_contra", "n_c"), ("placebo_lt5Gy", "n_c5"), ("real_ipsi", "n_i")):
            if col not in g:
                continue
            gg = g[np.isfinite(g[col])].rename(columns={col: "slope", n: "n"})
            if len(gg):
                out.append(L.patient_test(gg[["id", "slope", "n"]], f"{oc} | {sn} | {col}"))
    S = pd.DataFrame(out)
    S.to_csv(L.RES / "placebo_summary.csv", index=False)
    print(L.fmt(S))


if __name__ == "__main__":
    main()
