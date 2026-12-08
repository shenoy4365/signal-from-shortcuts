"""Investigation (WM ADC/FLAIR) step 13: recovery of the injected signal by the anatomy adjustment.

inv_wm_10_anatadj.py --inject adds a known dose effect (50e-6 mm^2/s x (EQD2/60)^0.6 to ADC, 0.05 x the
same to FLAIR) to every voxel before training and adjustment. Here, per stratum and outcome (raw and
anatomy-adjusted), the per-patient slope of the uninjected run is subtracted from that of the injected
run and divided by the injected amplitude: 1.00 means the full signal survives the adjustment.
Per scan: WLS of bin means on (EQD2/60)^0.6 + exp(-d/15 mm) (inv_wm_lib.scan_slopes); patient =
voxel-weighted mean of scan slopes (as in inv_wm_lib.patient_test). Patients present in both runs.
Inputs:  results/investigations/wm_flair/anatadj_bins.parquet         (inv_wm_10_anatadj.py)
         results/investigations/wm_flair/anatadj_inject_bins.parquet  (inv_wm_10_anatadj.py --inject)
Output:  results/investigations/wm_flair/anatadj_inject_recovery.csv
         (stratum, outcome, n patients, median and quartiles of the per-patient recovery ratio)
Usage:   python code/inv_wm_13_inject_recovery.py [--out PATH]
"""
import argparse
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
AMP = {"adc": 50.0, "fl_orig": 0.05}   # injected amplitudes, as in inv_wm_10_anatadj.py --inject


def patient_slopes(b):
    s = L.scan_slopes(b)
    return s.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(L.RES / "anatadj_inject_recovery.csv"))
    a = ap.parse_args()
    B0 = pd.read_parquet(L.RES / "anatadj_bins.parquet")
    B1 = pd.read_parquet(L.RES / "anatadj_inject_bins.parquet")
    rows = []
    for (sn, oc), b1 in B1.groupby(["stratum", "outcome"]):
        b0 = B0[(B0.stratum == sn) & (B0.outcome == oc)]
        amp = AMP[oc.removesuffix("_adj")]
        r = ((patient_slopes(b1) - patient_slopes(b0)) / amp).dropna()
        rows.append({"stratum": sn, "outcome": oc, "n": len(r), "median_recovery": r.median(),
                     "q25": r.quantile(0.25), "q75": r.quantile(0.75)})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(L.fmt(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
