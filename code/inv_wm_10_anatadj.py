"""Investigation (WM ADC/FLAIR) step 10: remove the generic (dose-independent) spatial pattern of
change learned across OTHER patients, then redo the real-dose and cross-patient placebo tests.

inv_wm_09 showed that, in tissue receiving < 5 Gy, other patients' dose maps 'predict' FLAIR change
(all strata) and baseline-normal-restricted ADC change: the change maps contain systematic spatial
structure (depth, distance to CSF/ventricles, height, distance from midline) shared across patients.
Here that structure is learned from low-dose voxels (real EQD2 < 5 Gy) of the other patients
(5-fold split by patient; HistGradientBoosting on depth, dist_csf, dvent, dmid, height relative to
the brain centre, baseline class) and subtracted from every voxel's change before binning.
Because tumour location varies across patients, a population map of anatomy-vs-change learned on
low-dose tissue does not encode any one patient's dose distribution.
Output: results/investigations/wm_flair/anatadj_summary.csv (real-dose patient slopes and
        cross-patient placebo after adjustment)
Variant: --features geom (depth, dmid, zrel only) or --features csf (dist_csf, dvent, tissue0 only)
        runs without the placebo loop and writes anatadj_<variant>_summary.csv.
Recovery test: --inject adds a known signal (50e-6 mm^2/s x (EQD2/60)^0.6 to ADC, 0.05 x the same to
        FLAIR) to every voxel BEFORE training and adjustment (all six features, no placebo loop) and
        writes anatadj_inject_*; compare with the uninjected run to get the fraction recovered.
"""
import sys
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]


def imp(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L = imp("L", "inv_wm_lib.py")
A = imp("A", "inv_wm_04_anat.py")
P9 = imp("P9", "inv_wm_09_placebo_cross.py")
SRC = ROOT / "data" / "cfb_gbm_2mm"
FEAT = ["depth", "dist_csf", "dvent", "dmid", "zrel", "tissue0"]
VARIANT = ""
INJECT = "--inject" in sys.argv
if INJECT:
    VARIANT = "inject"
if "--features" in sys.argv:
    VARIANT = sys.argv[sys.argv.index("--features") + 1]
    FEAT = {"geom": ["depth", "dmid", "zrel"], "csf": ["dist_csf", "dvent", "tissue0"]}[VARIANT]
    if INJECT:   # e.g. --features csf --inject -> anatadj_csf_inject_*
        VARIANT += "_inject"
OUTC = ["fl_orig", "adc"]
STRATA = ["GMlike", "WMlike", "WMlike_bnd", "DEEP", "DEEP_N", "SUPERF", "PAR"]


def prep(pid, sc):
    v = L.load(pid, sc, normal=False)
    v = v[v.dist_gtv >= 10].reset_index(drop=True)
    if len(v) == 0:
        return None
    o, strata, fz, az = A.per_patient(v)
    v["zrel"] = (v.iz - v.iz.mean()) * 2.0
    if INJECT:
        Sx = (np.clip(v.dose.values * (v.dose.values / v.n_fx.values + 2) / 4, 0, None) / 60) ** 0.6
        for oc, amp in (("adc", 50.0), ("fl_orig", 0.05)):
            if oc in o:
                o[oc] = o[oc] + amp * Sx
    for oc in OUTC:
        if oc in o:
            y = o[oc].astype(float).copy()
            for tp in v.tp.unique():   # remove each scan's median (scan offset is free in every model)
                s = (v.tp == tp).values & np.isfinite(y)
                if s.any():
                    y[(v.tp == tp).values] -= np.median(y[s])
            v[oc] = y
    return v, strata


def main():
    sc = L.scans()
    pids = L.ids()
    folds = {p: i % 5 for i, p in enumerate(pids)}
    rng = np.random.default_rng(1)
    train = {oc: [] for oc in OUTC}
    for pid in pids:
        r = prep(pid, sc)
        if r is None:
            continue
        v, _ = r
        low = v[(v.eqd2 < 5) & np.isin(v.tissue0, (2, 3))]
        for oc in OUTC:
            if oc in low:
                d = low[np.isfinite(low[oc])]
                if len(d) > 20000:
                    d = d.iloc[rng.choice(len(d), 20000, replace=False)]
                train[oc].append(d[FEAT + [oc]].assign(fold=folds[pid]))
        print("train", pid, flush=True)
    models = {}
    for oc in OUTC:
        T = pd.concat(train[oc], ignore_index=True)
        lo, hi = np.percentile(T[oc], [0.5, 99.5])
        T = T[(T[oc] > lo) & (T[oc] < hi)]
        for f in range(5):
            t = T[T.fold != f]
            m = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=31, learning_rate=0.1,
                                              categorical_features=[FEAT.index("tissue0")] if "tissue0" in FEAT else None, random_state=0)
            m.fit(t[FEAT].values, t[oc].values)
            models[(oc, f)] = m
        print(oc, "trained on", len(T), flush=True)
    bins, prows = [], []
    for k, pid in enumerate(pids):
        r = prep(pid, sc)
        if r is None:
            continue
        v, strata = r
        adj = {}
        for oc in OUTC:
            if oc in v:
                adj[oc + "_adj"] = v[oc].values - models[(oc, folds[pid])].predict(v[FEAT].values)
                adj[oc] = v[oc].values
        normal = (v.dose < 0.85 * v.dose_presc).values
        for sn in STRATA:
            m = strata[sn] & normal
            for oc, y in adj.items():
                if m.sum() and np.isfinite(y[m]).any():
                    b = L.binned(v[m], y[m])
                    bins.append(b.assign(stratum=sn, outcome=oc))
        # cross-patient placebo on the adjusted change (real EQD2 < 5 Gy)
        low = (v.eqd2 < 5).values
        shape = np.load(SRC / f"{pid:03d}.npz")["rtdose"].shape
        idx = (v.ix.values, v.iy.values, v.iz.values)
        for j in ([] if VARIANT else [pids[(k + s) % len(pids)] for s in (1, 2, 3)]):
            zj = np.load(SRC / f"{j:03d}.npz")
            dpl = P9.fit_shape(zj["rtdose"].astype(np.float32), shape)[idx]
            sj = sc[sc.id == j].iloc[0]
            S = (np.clip(dpl * (dpl / sj.n_fx + 2) / 4, 0, None) / 60) ** 0.6
            ok = low & (dpl < 0.85 * sj.dose_presc)
            for sn in STRATA:
                for oc, y in adj.items():
                    for tp in v.tp.unique():
                        m = strata[sn] & ok & (v.tp.values == tp) & np.isfinite(y)
                        if m.sum() < 300 or np.ptp(S[m]) < 0.2:
                            continue
                        b1 = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), S[m]]), y[m], rcond=None)[0][1]
                        prows.append({"id": pid, "tp": tp, "partner": j, "stratum": sn, "outcome": oc, "n": int(m.sum()), "slope": b1})
        print("eval", pid, flush=True)
    B = pd.concat(bins, ignore_index=True)
    tag = f"anatadj_{VARIANT}_" if VARIANT else "anatadj_"
    B.to_parquet(L.RES / f"{tag}bins.parquet", index=False)
    P = pd.DataFrame(prows, columns=["id", "tp", "partner", "stratum", "outcome", "n", "slope"])
    P.to_csv(L.RES / f"{tag}placebo_slopes.csv", index=False)
    out = []
    for (sn, oc), b in B.groupby(["stratum", "outcome"]):
        s = L.scan_slopes(b)
        out.append({**L.patient_test(s, f"{oc} | {sn} | real dose"), "stratum": sn, "outcome": oc, "test": "real"})
        g = P[(P.stratum == sn) & (P.outcome == oc)]
        if len(g):
            gg = g.groupby(["id", "tp"]).agg(slope=("slope", "mean"), n=("n", "mean")).reset_index()
            out.append({**L.patient_test(gg, f"{oc} | {sn} | cross-patient placebo"), "stratum": sn, "outcome": oc, "test": "placebo"})
    S_ = pd.DataFrame(out)
    S_.to_csv(L.RES / f"{tag}summary.csv", index=False)
    print(L.fmt(S_.drop(columns=["stratum", "outcome", "test"])))


if __name__ == "__main__":
    main()
