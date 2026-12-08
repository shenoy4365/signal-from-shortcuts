"""Investigation (WM ADC/FLAIR) step 5: mechanism tests with per-scan voxel-level regressions.

For each scan and stratum (from inv_wm_04_anat.per_patient), voxel-level OLS of the change y on
  M0: 1, S = (EQD2/60)^0.6, exp(-d/15 mm)                         (voxel analogue of 16_patient_slopes)
  M1: M0 + log|J|                                                (local volume change / residual misregistration)
  M2: M1 + 1[follow-up class = CSF]                              (tissue replaced by CSF at follow-up)
  M3: M0 + z0 + S*z0, z0 = baseline deviation of the same modality from low-dose far DEEP tissue
      (robust z). Coefficient of S = dose effect in tissue that was normal at baseline; S*z0 = whether
      baseline-abnormal tissue regresses more at high dose (oedema resolution / regression to the mean).
  M4: M3 + log|J|
The S coefficient (and S*z0 for M3/M4) is averaged per patient (weights = voxels) and tested across
patients (sign test, Wilcoxon), as in code/16_patient_slopes.py.
Output: results/investigations/wm_flair/mech_summary.csv, mech_slopes.csv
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
STRATA = ["WMlike", "WMlike_bnd", "WMlike_deep", "GMlike", "PAR", "DEEP", "SUPERF"]
OUTC = {"fl_orig": "fz", "fl_deep": "fz", "adc": "az"}


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    sc = L.scans()
    rows = []
    for pid in L.ids():
        v = L.load(pid, sc)
        if len(v) == 0:
            continue
        o, strata, fz, az = A.per_patient(v)
        zz = {"fz": fz, "az": az}
        e = v.dose.values * (v.dose.values / v.n_fx.values + 2) / 4
        S = (np.clip(e, 0, None) / 60) ** 0.6
        D = np.exp(-v.dist_gtv.values / 15)
        lj = v.logjac.values.astype(float) if "logjac" in v else np.full(len(v), np.nan)
        csfk = (v.tissuek.values == 1).astype(float)
        for sn in STRATA:
            m0 = strata[sn]
            for oc, zn in OUTC.items():
                if oc not in o:
                    continue
                y, z0 = o[oc], zz[zn]
                for tp in v.tp.unique():
                    m = m0 & (v.tp.values == tp) & np.isfinite(y) & np.isfinite(lj)
                    if m.sum() < 500 or np.ptp(S[m]) < 0.2:
                        continue
                    one = np.ones(m.sum())
                    base = [one, S[m], D[m]]
                    r = {"id": pid, "tp": tp, "stratum": sn, "outcome": oc, "n": int(m.sum())}
                    r["M0"] = ols(np.column_stack(base), y[m])[1]
                    r["M1"] = ols(np.column_stack(base + [lj[m]]), y[m])[1]
                    r["M2"] = ols(np.column_stack(base + [lj[m], csfk[m]]), y[m])[1]
                    mz = m & np.isfinite(z0) & (np.abs(z0) < 6)
                    if mz.sum() >= 500:
                        Z = np.clip(z0[mz], -6, 6)
                        b3 = ols(np.column_stack([np.ones(mz.sum()), S[mz], D[mz], Z, S[mz] * Z]), y[mz])
                        b4 = ols(np.column_stack([np.ones(mz.sum()), S[mz], D[mz], Z, S[mz] * Z, lj[mz]]), y[mz])
                        r.update({"M3": b3[1], "M3_SxZ": b3[4], "M3_Z": b3[3], "M4": b4[1], "M4_SxZ": b4[4]})
                    rows.append(r)
        print(pid, flush=True)
    R = pd.DataFrame(rows)
    R = R.merge(sc[["id", "tp", "scanner_change", "rano_t0_to_tk"]], on=["id", "tp"], how="left")
    R.to_csv(L.RES / "mech_slopes.csv", index=False)
    out = []
    for (sn, oc), g in R.groupby(["stratum", "outcome"]):
        for col in ("M0", "M1", "M2", "M3", "M3_SxZ", "M3_Z", "M4", "M4_SxZ"):
            gg = g[np.isfinite(g[col])] if col in g else g.iloc[:0]
            if len(gg) == 0:
                continue
            t = L.patient_test(gg.rename(columns={col: "slope"})[["id", "slope", "n"]], f"{oc} | {sn} | {col}")
            out.append(t)
    S_ = pd.DataFrame(out)
    S_.to_csv(L.RES / "mech_summary.csv", index=False)
    print(L.fmt(S_))


if __name__ == "__main__":
    main()
