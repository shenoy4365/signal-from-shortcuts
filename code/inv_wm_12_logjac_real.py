"""Investigation (WM ADC/FLAIR) step 12: real-dose log|J| slopes on the same voxel tables and strata
as the borrowed-dose control (inv_wm_09_placebo_cross.py --logjac), so the two are comparable.
Per scan: WLS of bin means (4 Gy x distance band) on (EQD2/60)^0.6 + exp(-d/15 mm) (inv_wm_lib);
patient = voxel-weighted mean of scan slopes; median + Wilcoxon, plus two-sided sign-flip of the mean.
Output: results/investigations/wm_flair/logjac_real_summary.csv, logjac_real_slopes.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def imp(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L = imp("L", "inv_wm_lib.py")
A = imp("A", "inv_wm_04_anat.py")
STRATA = ["GMlike", "WMlike", "WMlike_bnd", "WMlike_deep", "DEEP", "SUPERF", "PAR"]


def signflip(x, n=20000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    null = np.abs((r.choice([-1, 1], (n, len(x))) * x).mean(1))
    return (1 + (null >= abs(x.mean())).sum()) / (n + 1)


if __name__ == "__main__":
    sc = L.scans()
    sl = []
    for pid in L.ids():
        v = L.load(pid, sc, normal=True).reset_index(drop=True)
        if len(v) == 0 or "logjac" not in v:
            continue
        o, strata, fz, az = A.per_patient(v)
        y = v.logjac.values.astype(float)
        for sn in STRATA:
            m = strata[sn] & np.isfinite(y)
            if m.sum() == 0:
                continue
            s = L.scan_slopes(L.binned(v[m], y[m]))
            if len(s):
                sl.append(s.assign(stratum=sn))
    S = pd.concat(sl)
    S.to_csv(L.RES / "logjac_real_slopes.csv", index=False)
    out = []
    for sn, g in S.groupby("stratum"):
        r = L.patient_test(g, f"logjac | {sn} | real dose")
        p = g.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)
        r["signflip_p"] = signflip(p.values)
        out.append(r)
    R = pd.DataFrame(out)
    R.to_csv(L.RES / "logjac_real_summary.csv", index=False)
    print(L.fmt(R))
