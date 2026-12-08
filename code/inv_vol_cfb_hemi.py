"""Investigation (volume): hemispheric ventricle analysis (CFB-GBM), to separate a dose effect on ventricular
enlargement from mass-effect relief around the tumour.

Per scan: lateral-ventricle volume (t0 deep-CSF class, >= 16 mm from the brain edge) split at the
mid-sagittal plane (brain-mask centre of mass along the left-right axis, found as the axis of best
mirror symmetry). For each hemisphere: ventricle volume at t0 and tk (segmentation, rigid space),
mean |J| over the t0 ventricle (SyN), mean dose to the ventricle and to a 10 mm periventricular shell.
The hemisphere containing most of the t0 GTV is 'ipsi'.
Analyses
  contra-only: log volume ratio of the contralateral ventricle ~ contralateral periventricular dose
               + weeks + age + schedule + baseline GTV volume + baseline ventricle asymmetry + scanner change
  within-patient: (ipsi - contra) log ratio ~ (ipsi - contra) periventricular dose, same covariates.
Output: results/investigations/volume_proteas/cfb_hemi_ventricles.csv, cfb_hemi_models.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SRC, PROC, SYN = (ROOT / "data" / d for d in ("cfb_gbm_2mm", "cfb_gbm_2mm_proc", "cfb_gbm_2mm_syn"))
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)
VOX = 2.0


def lr_axis(m):
    best, ax = -1, 0
    for a in (0, 1):
        c = int(round(ndi.center_of_mass(m)[a]))
        mm = np.moveaxis(m, a, 0)
        lo, hi = max(0, 2 * c - mm.shape[0] + 1), mm.shape[0]
        idx = np.arange(lo, min(hi, 2 * c + 1))
        f = mm[2 * c - idx]
        s = (mm[idx] & f).sum() / max((mm[idx] | f).sum(), 1)
        if s > best:
            best, ax = s, a
    return ax


def main():
    rows = []
    for p in sorted(SYN.glob("*.npz")):
        pid = int(p.stem)
        zr, zp, zs = np.load(SRC / p.name), np.load(PROC / p.name), np.load(p)
        if "t0_seg" not in zp.files:
            continue
        m0 = zr["t0_brain_mask"] >= 128
        seg0 = zp["t0_seg"]
        gtv = zr["t0_gtv"] > 127
        dose = zr["rtdose"].astype(np.float32)
        edge0 = ndi.distance_transform_edt(m0, sampling=VOX)
        vent = (seg0 == 1) & m0 & (edge0 >= 16)
        if vent.sum() < 50 or not gtv.any():
            continue
        ax = lr_axis(m0)
        c = ndi.center_of_mass(m0)[ax]
        coord = np.indices(m0.shape)[ax]
        left = coord < c
        ipsi_left = gtv[left].sum() > gtv[~left].sum()
        dv = ndi.distance_transform_edt(~vent, sampling=VOX)
        shell = (dv <= 10) & ~vent & m0 & ~gtv
        for tk in ("t1", "t2"):
            if f"{tk}_seg" not in zp.files or f"{tk}_logjac" not in zs.files:
                continue
            mk = zr[f"{tk}_brain_mask"] >= 128
            ek = ndi.distance_transform_edt(mk, sampling=VOX)
            ventk = (zp[f"{tk}_seg"] == 1) & mk & (ek >= 16)
            J = np.exp(zs[f"{tk}_logjac"].astype(np.float32))
            r = {"id": pid, "tp": tk, "lr_axis": ax, "ipsi_left": int(ipsi_left), "gtv0_ml": gtv.sum() * 8e-3}
            for side, hm in (("ipsi", left if ipsi_left else ~left), ("contra", ~left if ipsi_left else left)):
                v0 = vent & hm
                r[f"{side}_vent0_ml"] = v0.sum() * 8e-3
                r[f"{side}_ventk_ml"] = (ventk & hm).sum() * 8e-3
                r[f"{side}_vent_jac"] = float(J[v0].mean()) if v0.any() else np.nan
                r[f"{side}_vent_dose"] = float(dose[v0].mean()) if v0.any() else np.nan
                r[f"{side}_periv_dose"] = float(dose[shell & hm].mean()) if (shell & hm).any() else np.nan
            rows.append(r)
        print(pid, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "cfb_hemi_ventricles.csv", index=False)
    sc = pd.read_csv(ROOT / "data" / "derived_syn" / "scans.csv")
    d = d.merge(sc, on=["id", "tp"])
    for s in ("ipsi", "contra"):
        d[f"{s}_lr_seg"] = np.log(d[f"{s}_ventk_ml"].clip(lower=0.5) / d[f"{s}_vent0_ml"].clip(lower=0.5))
        d[f"{s}_lr_jac"] = np.log(d[f"{s}_vent_jac"])
        d[f"{s}_pd10"] = d[f"{s}_periv_dose"] / 10
    d["asym0"] = np.log(d.ipsi_vent0_ml.clip(lower=0.5) / d.contra_vent0_ml.clip(lower=0.5))
    d["wk"] = d.weeks_since_rt_end - d.weeks_since_rt_end.median()
    d["hypo"] = (d.n_fx < 20).astype(int)
    d["sc_ch"] = d.scanner_change.astype(int)
    d["pd"] = (d.rano_t0_to_tk == "Progressive Disease (PD)").astype(int)
    d["lgtv0"] = np.log(d.gtv0_ml)
    d["diff_seg"] = d.ipsi_lr_seg - d.contra_lr_seg
    d["diff_jac"] = d.ipsi_lr_jac - d.contra_lr_jac
    d["diff_pd10"] = d.ipsi_pd10 - d.contra_pd10
    res = []
    for sub, dd in (("all", d), ("no PD", d[d.pd == 0])):
        for y, x in (("contra_lr_seg", "contra_pd10"), ("contra_lr_jac", "contra_pd10"), ("ipsi_lr_seg", "ipsi_pd10"),
                     ("ipsi_lr_jac", "ipsi_pd10"), ("diff_seg", "diff_pd10"), ("diff_jac", "diff_pd10")):
            q = dd.dropna(subset=[y, x, "age"])
            q = q[(q.contra_vent0_ml >= 2) & (q.ipsi_vent0_ml >= 2)]
            f = f"{y} ~ {x} + wk + age + hypo + lgtv0 + asym0 + sc_ch"
            m = smf.ols(f, data=q).fit(cov_type="cluster", cov_kwds={"groups": q.id})
            res.append({"subset": sub, "outcome": y, "dose": x, "n_scans": len(q), "n_pat": q.id.nunique(),
                        "beta_per10Gy": m.params[x], "se": m.bse[x], "p": m.pvalues[x], "beta_asym0": m.params["asym0"],
                        "p_asym0": m.pvalues["asym0"], "beta_wk": m.params["wk"], "p_wk": m.pvalues["wk"],
                        "outcome_mean": q[y].mean(), "dose_sd_10Gy": q[x].std()})
    res = pd.DataFrame(res)
    res.to_csv(OUT / "cfb_hemi_models.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
