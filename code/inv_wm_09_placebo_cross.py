"""Investigation (WM ADC/FLAIR) step 9: cross-patient placebo dose (negative control #2).

Each patient's change maps are regressed on OTHER patients' dose maps (same 2 mm index grid; all
volumes are head-centred 128x128x~104, z cropped/padded at the top), restricted to voxels whose
REAL EQD2 is < 5 Gy (so the real dose cannot drive the result). Model per scan, voxel level:
y ~ 1 + S(placebo EQD2) [+ exp(-placebo GTV distance / 15 mm)], with S(x) = (x/60)^0.6, and voxels
also required to have placebo dose < 85% of the placebo prescription and >= 10 mm from the
placebo GTV. Three placebo partners per patient (the next three patients with a dose map); the
per-patient placebo slope is the mean over partners. Unlike the mirrored placebo (inv_wm_08), this
breaks any link to the patient's own tumour location, so a non-zero slope means generic
'dose-shaped' spatial structure (central vs peripheral, superior vs inferior) in the change maps.
Output: results/investigations/wm_flair/placebo_cross_summary.csv, placebo_cross_slopes.csv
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
STRATA = ["GMlike", "WMlike", "DEEP_N", "SUPERF_N", "PAR", "DEEP", "SUPERF", "WMlike_bnd", "WMlike_deep", "GMlike_deep"]
OUTC = ["adc", "fl_orig"]
import sys
TAG = ""
if "--logjac" in sys.argv:   # borrowed-dose control for the volume endpoint -> placebo_cross_logjac_*
    OUTC, TAG = ["logjac"], "logjac_"


def fit_shape(a, shape):
    out = np.zeros(shape, a.dtype)
    nz = min(a.shape[2], shape[2])
    out[:, :, :nz] = a[:, :, :nz]
    return out


def main():
    sc = L.scans().drop_duplicates("id").set_index("id")
    pids = L.ids()
    cache = {}

    def placebo(j, shape):
        if j not in cache:
            z = np.load(SRC / f"{j:03d}.npz")
            g = z["t0_gtv"] > 127 if "t0_gtv" in z.files else np.zeros(z["rtdose"].shape, bool)
            d = ndi.distance_transform_edt(~g, sampling=2.0) if g.any() else np.full(g.shape, 200.0)
            cache[j] = (z["rtdose"].astype(np.float32), d.astype(np.float32), float(sc.loc[j, "n_fx"]), float(sc.loc[j, "dose_presc"]))
        d, dist, nfx, presc = cache[j]
        return fit_shape(d, shape), fit_shape(dist, shape), nfx, presc

    rows = []
    for k, pid in enumerate(pids):
        v = L.load(pid, L.scans(), normal=False)
        v = v[(v.dist_gtv >= 10) & (v.eqd2 < 5)]
        if len(v) == 0:
            continue
        o, strata, fz, az = A.per_patient(v)
        shape = np.load(SRC / f"{pid:03d}.npz")["rtdose"].shape
        partners = [pids[(k + s) % len(pids)] for s in (1, 2, 3)]
        idx = (v.ix.values, v.iy.values, v.iz.values)
        for j in partners:
            dpl, dist, nfx, presc = placebo(j, shape)
            dp, dd = dpl[idx], dist[idx]
            S = (np.clip(dp * (dp / nfx + 2) / 4, 0, None) / 60) ** 0.6
            D = np.exp(-dd / 15)
            ok = (dd >= 10) & (dp < 0.85 * presc)
            for sn in STRATA:
                for oc in OUTC:
                    if oc == "logjac":
                        y = v.logjac.values.astype(float)
                    elif oc not in o:
                        continue
                    else:
                        y = o[oc]
                    for tp in v.tp.unique():
                        m = strata[sn] & ok & (v.tp.values == tp) & np.isfinite(y)
                        if m.sum() < 300 or np.ptp(S[m]) < 0.2:
                            continue
                        b1 = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), S[m]]), y[m], rcond=None)[0][1]
                        b2 = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), S[m], D[m]]), y[m], rcond=None)[0][1]
                        rows.append({"id": pid, "tp": tp, "partner": j, "stratum": sn, "outcome": oc,
                                     "n": int(m.sum()), "slope_dose_only": b1, "slope_dose_dist": b2})
        print(pid, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(L.RES / f"placebo_cross_{TAG}slopes.csv", index=False)
    out = []
    for (sn, oc), g in R.groupby(["stratum", "outcome"]):
        for col in ("slope_dose_only", "slope_dose_dist"):
            gg = g.groupby(["id", "tp"]).agg(slope=(col, "mean"), n=("n", "mean")).reset_index()
            out.append(L.patient_test(gg, f"{oc} | {sn} | {col}"))
    S_ = pd.DataFrame(out)
    S_.to_csv(L.RES / f"placebo_cross_{TAG}summary.csv", index=False)
    print(L.fmt(S_))


if __name__ == "__main__":
    main()
