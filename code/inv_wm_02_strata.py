"""Investigation (WM ADC/FLAIR) step 2: patient-level dose slopes in diagnostic strata.

For each patient, voxels of normal brain outside the target (>=10 mm from GTV, <85% Rx) are
split into strata (tissue class, baseline FLAIR / ADC abnormality, hemisphere, CSF proximity,
class stability, distance) and outcome definitions (normalisation variants). Each (stratum,
outcome) is binned and tested exactly like code/16_patient_slopes.py.
Also saves a 3% random voxel subsample for exploratory figures.
Output: results/investigations/wm_flair/strata_bins.parquet, strata_slopes.csv, strata_summary.csv,
        data/derived_inv_wm/subsample.parquet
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

WM, GM, HY = 3, 2, 4


def variants(v):
    t0, tk = v.tissue0.values, v.tissuek.values
    fz = v.fl_base_z.values if "fl_base_z" in v else np.full(len(v), np.nan)
    az = v.adc_base_z.values if "adc_base_z" in v else np.full(len(v), np.nan)
    wm, gm = t0 == WM, t0 == GM
    farcsf = v.dist_csf.values >= 6
    stable_wm = wm & (tk == WM)
    out = {
        "WM": wm, "GM": gm, "HYPER0": t0 == HY,
        "WM_stable": stable_wm, "WM_to_other": wm & (tk != WM),
        "WM_fz<0": wm & (fz < 0), "WM_fz0-1": wm & (fz >= 0) & (fz < 1), "WM_fz1-2": wm & (fz >= 1) & (fz < 2),
        "WM_fz>=2": wm & (fz >= 2),
        "WM_az<0": wm & (az < 0), "WM_az0-1": wm & (az >= 0) & (az < 1), "WM_az1-2": wm & (az >= 1) & (az < 2),
        "WM_az>=2": wm & (az >= 2),
        "WM_ipsi": wm & (v.ipsi.values == 1), "WM_contra": wm & (v.ipsi.values == 0),
        "GM_ipsi": gm & (v.ipsi.values == 1), "GM_contra": gm & (v.ipsi.values == 0),
        "WM_csf>=6": wm & farcsf, "WM_csf<6": wm & ~farcsf,
        "WM_d>=30": wm & (v.dist_gtv.values >= 30), "WM_d10-30": wm & (v.dist_gtv.values < 30),
        # candidate "clean" white matter: stable class, away from CSF, baseline FLAIR and ADC normal
        "WM_clean_f": stable_wm & farcsf & (np.abs(fz) < 1.5),
        "WM_clean_fa": stable_wm & farcsf & (np.abs(fz) < 1.5) & (np.abs(az) < 1.5),
        "GM_clean_fa": gm & (tk == GM) & farcsf & (np.abs(fz - np.nanmedian(fz[gm])) < 1.5) & (np.abs(az - np.nanmedian(az[gm])) < 1.5)
        if gm.any() else gm,
    }
    return out


OUTCOMES = ["fl_orig", "fl_wm", "fl_log", "fl_logwm", "fl_z", "adc", "adc_rel", "logjac"]


def main():
    sc = L.scans()
    allb, sub = [], []
    rng = np.random.default_rng(0)
    for pid in L.ids():
        v = L.add_outcomes(L.load(pid, sc))
        if len(v) == 0:
            continue
        masks = variants(v)
        for name, m in masks.items():
            if m.sum() == 0:
                continue
            vm = v[m]
            for oc in OUTCOMES:
                if oc not in vm:
                    continue
                b = L.binned(vm, vm[oc].values)
                if len(b):
                    allb.append(b.assign(stratum=name, outcome=oc))
        keep = rng.random(len(v)) < 0.03
        sub.append(v[keep & np.isin(v.tissue0, (2, 3, 4))])
        print(pid, flush=True)
    B = pd.concat(allb, ignore_index=True)
    B.to_parquet(L.RES / "strata_bins.parquet", index=False)
    pd.concat(sub, ignore_index=True).to_parquet(L.INV / "subsample.parquet", index=False)
    summarize(B, sc)


def summarize(B, sc):
    rows, allslopes = [], []
    sc = sc.set_index(["id", "tp"])
    for (st, oc), b in B.groupby(["stratum", "outcome"]):
        s = L.scan_slopes(b)
        if len(s) == 0:
            continue
        s = s.join(sc[["scanner_change", "rano_t0_to_tk"]], on=["id", "tp"])
        allslopes.append(s.assign(stratum=st, outcome=oc))
        rows.append(L.patient_test(s, f"{oc} | {st}"))
        nsc = s[~s.scanner_change.astype(bool)]
        rows.append(L.patient_test(nsc, f"{oc} | {st} | same scanner"))
        npd = s[s.rano_t0_to_tk != "Progressive Disease (PD)"]
        rows.append(L.patient_test(npd, f"{oc} | {st} | excl PD"))
    S = pd.DataFrame(rows)
    S.to_csv(L.RES / "strata_summary.csv", index=False)
    pd.concat(allslopes).to_csv(L.RES / "strata_slopes.csv", index=False)
    print(L.fmt(S[~S.set.str.contains("same scanner|excl PD")]))


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summarize(pd.read_parquet(L.RES / "strata_bins.parquet"), L.scans())
    else:
        main()
