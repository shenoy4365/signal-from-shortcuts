"""Investigation (volume): diagnose the CFB-GBM log|J| dose association and test alternative atrophy readouts.

Input: data/derived_inv_vol/voxels/*.parquet and scan_global.csv (inv_vol_cfb_features.py),
       data/derived_syn/scans.csv (timing, schedule, RANO).
1. Profiles: mean log|J| (per-patient medians, then mean over patients) vs distance from ventricles,
   superficial CSF and GTV; and how dose co-varies with those distances.
2. Per-patient dose slopes (method of 16_patient_slopes.py: per scan, bin means regressed on
   (EQD2/60)^0.6 + exp(-d_GTV/15) + intercept; voxel-weighted; averaged per patient; Wilcoxon), for
   outcomes logjac, logjac_s8, dpf4, dpf8, by tissue, in strata that progressively remove the
   suspected confounders (CSF proximity, tumour-bed proximity, progression), and with ventricle/sulcal
   proximity as extra covariates.
3. Patient-level (global) dose-atrophy: per scan, change in brain volume / non-CSF tissue / ventricles
   (segmentation and Jacobian) regressed on mean brain dose, V20, V30, schedule, time, age, GTV change.
Output: results/investigations/volume_proteas/cfb_*.csv, figs/cfb_*.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "data" / "derived_inv_vol"
INV.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)
DOSE_BINS = np.arange(0, 68, 4.0)
DIST_BINS = np.array([0, 5, 10, 20, 30, 200.0])


def load():
    sc = pd.read_csv(ROOT / "data" / "derived_syn" / "scans.csv")
    vs = []
    for p in sorted((INV / "voxels").glob("*.parquet")):
        vs.append(pd.read_parquet(p))
    v = pd.concat(vs, ignore_index=True)
    v = v.merge(sc[["id", "tp", "n_fx", "dose_presc", "weeks_since_rt_end", "rano_t0_to_tk", "scanner_change"]], on=["id", "tp"])
    v["eqd2"] = v.dose * (v.dose / v.n_fx + 2) / 4
    return v, sc


def patient_slopes(v, y, extra=()):
    v = v[np.isfinite(v[y])]
    v = v.assign(db=pd.cut(v.dose, DOSE_BINS, right=False).cat.codes, gb=pd.cut(v.dist_gtv, DIST_BINS, right=False).cat.codes)
    agg = {y: "mean", "dose": "mean", "dist_gtv": "mean", "n_fx": "first"}
    for e in extra:
        agg[e] = "mean"
    g = v.groupby(["id", "tp", "db", "gb"]).agg(agg)
    g["n"] = v.groupby(["id", "tp", "db", "gb"]).size()
    g = g[g.n >= 30].reset_index()
    rows = []
    for (pid, tp), h in g.groupby(["id", "tp"]):
        if len(h) < 6 or h.dose.max() - h.dose.min() < 8:
            continue
        e = h.dose * (h.dose / h.n_fx + 2) / 4
        cols = [np.ones(len(h)), (np.clip(e, 0, None) / 60) ** 0.6, np.exp(-h.dist_gtv / 15)]
        for ex in extra:
            cols.append(h[ex].values)
        X = np.column_stack(cols)
        w = np.sqrt(h.n.values.astype(float))
        beta = np.linalg.lstsq(X * w[:, None], h[y].values * w, rcond=None)[0]
        rows.append({"id": pid, "tp": tp, "slope": beta[1], "n": h.n.sum()})
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    return s.groupby("id").apply(lambda q: np.average(q.slope, weights=q.n), include_groups=False).rename("slope").reset_index()


def summarise(p, label):
    if len(p) < 5:
        return {"set": label, "n_patients": len(p)}
    pos = int((p.slope > 0).sum())
    return {"set": label, "n_patients": len(p), "n_positive": pos, "median_slope": p.slope.median(),
            "sign_test_p": binomtest(pos, len(p)).pvalue, "wilcoxon_p": wilcoxon(p.slope).pvalue}


def main():
    v, sc = load()
    base = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * v.dose_presc) & v.tissue0.isin([2, 3])]
    # ---- 1. profiles
    prof = []
    for col, edges in (("dist_vent", [0, 2.1, 4.1, 6.1, 8.1, 10.1, 15, 20, 30, 200]),
                       ("dist_sulc", [0, 2.1, 4.1, 6.1, 8.1, 10.1, 15, 20, 200]),
                       ("dist_gtv", [10, 15, 20, 30, 40, 60, 200])):
        b = base.assign(bin=pd.cut(base[col], edges, right=False))
        for t in (2, 3):
            q = b[b.tissue0 == t].groupby(["id", "bin"], observed=True).agg(lj=("logjac", "median"), dpf=("dpf8", "median"),
                                                                          dose=("dose", "median"), n=("logjac", "size"))
            q = q[q.n >= 20].reset_index().groupby("bin", observed=True).agg(logjac=("lj", "mean"), logjac_se=("lj", "sem"),
                                                                             dpf8=("dpf", "mean"), dose=("dose", "mean"), n_pat=("lj", "size"))
            prof.append(q.reset_index().assign(dist=col, tissue=t))
    prof = pd.concat(prof)
    prof["bin"] = prof["bin"].astype(str)
    prof.to_csv(OUT / "cfb_logjac_profiles.csv", index=False)
    print(prof.round(4).to_string(index=False))
    # within-scan correlation of dose with proximity to ventricles / sulci (Spearman per scan, median)
    from scipy.stats import spearmanr
    cors = []
    for (pid, tp), h in base.groupby(["id", "tp"]):
        if len(h) < 500:
            continue
        hh = h.sample(min(len(h), 20000), random_state=0)
        cors.append({"id": pid, "tp": tp, "r_dose_distvent": spearmanr(hh.dose, hh.dist_vent)[0],
                     "r_dose_distsulc": spearmanr(hh.dose, hh.dist_sulc)[0], "r_dose_distgtv": spearmanr(hh.dose, hh.dist_gtv)[0],
                     "r_lj_distvent": spearmanr(hh.logjac, hh.dist_vent)[0], "r_lj_distgtv": spearmanr(hh.logjac, hh.dist_gtv)[0]})
    cors = pd.DataFrame(cors)
    cors.to_csv(OUT / "cfb_dose_geometry_correlations.csv", index=False)
    print(cors.describe().round(3))
    # ---- 2. per-patient slopes
    v["pv_vent"] = np.exp(-v.dist_vent / 6.0)
    v["pv_sulc"] = np.exp(-v.dist_sulc / 4.0)
    nopd = v.rano_t0_to_tk != "Progressive Disease (PD)"
    base = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * v.dose_presc)]
    strata = {
        "A paper selection (>=10 mm GTV)": base,
        "B + >=10 mm ventricles, >=6 mm superficial CSF": base[(base.dist_vent >= 10) & (base.dist_sulc >= 6)],
        "C + >=20 mm GTV": base[(base.dist_vent >= 10) & (base.dist_sulc >= 6) & (base.dist_gtv >= 20)],
        "D = C, excl. RANO-PD": base[(base.dist_vent >= 10) & (base.dist_sulc >= 6) & (base.dist_gtv >= 20) & nopd.loc[base.index]],
        "E >=30 mm GTV, excl. RANO-PD": base[(base.dist_gtv >= 30) & nopd.loc[base.index]],
    }
    res, allp = [], []
    for sname, d in strata.items():
        for t, tn in ((2, "GM-like"), (3, "WM-like")):
            dd = d[d.tissue0 == t]
            for y in ("logjac", "logjac_s8", "dpf4", "dpf8"):
                p = patient_slopes(dd, y)
                res.append(summarise(p, f"{y} {tn} | {sname}"))
                allp.append(p.assign(outcome=y, tissue=tn, stratum=sname))
            if sname.startswith("A"):
                for y in ("logjac", "dpf8"):
                    p = patient_slopes(dd, y, extra=("pv_vent", "pv_sulc"))
                    res.append(summarise(p, f"{y} {tn} | A + ventricle/sulcal proximity covariates"))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "cfb_patient_slopes_strata.csv", index=False)
    pd.concat(allp).to_csv(OUT / "cfb_patient_slopes_strata_long.csv", index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
