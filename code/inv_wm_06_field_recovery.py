"""Investigation (WM ADC/FLAIR) step 6: how much of a TRUE dose effect survives smooth-field removal?

inv_wm_04_anat.py removes a 1st/2nd-order polynomial field fitted per scan to parenchyma with
EQD2 < 10 Gy. Because dose is itself spatially smooth and the response is concave (a third of the
60 Gy effect is already present at 10 Gy), that control can also remove real signal. Here we pass a
noise-free synthetic signal y = (EQD2/60)^0.6 (true slope = 1 in every scan) through the identical
field removal + binning + per-scan slope pipeline, on every real scan's geometry and voxel selection.
The returned slope is the fraction of a true effect that the control would keep.
Output: results/investigations/wm_flair/field_recovery.csv (per scan) and printed medians.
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


def main():
    sc = L.scans()
    rows = []
    for pid in L.ids():
        v = L.load(pid, sc)
        if len(v) == 0 or "adc0" not in v:
            continue
        o, strata, fz, az = A.per_patient(v)
        e = v.dose.values * (v.dose.values / v.n_fx.values + 2) / 4
        sig = (np.clip(e, 0, None) / 60) ** 0.6
        lowd = np.isin(v.tissue0.values, (2, 3)) & (v.eqd2.values < 10)
        ys = {"raw": sig, "f1": A.field_removed(v, sig, lowd, 1), "f2": A.field_removed(v, sig, lowd, 2)}
        for sn in ("GMlike", "DEEP_N", "SUPERF_N", "PAR"):
            m = strata[sn]
            for k, y in ys.items():
                s = L.scan_slopes(L.binned(v[m], y[m]))
                for _, r in s.iterrows():
                    rows.append({"id": pid, "tp": r.tp, "stratum": sn, "field": k, "recovered_slope": r.slope})
        print(pid, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(L.RES / "field_recovery.csv", index=False)
    print(R.groupby(["stratum", "field"]).recovered_slope.describe(percentiles=[0.25, 0.5, 0.75]).round(3).to_string())


if __name__ == "__main__":
    main()
