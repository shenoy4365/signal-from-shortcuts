"""Investigation (volume): patient-level dose-atrophy test in CFB-GBM (literature-standard design).

One row per follow-up scan (data/derived_inv_vol/scan_global.csv from inv_vol_cfb_features.py).
Outcomes (log ratios follow-up / baseline; negative = loss):
  vent_seg   log(ventricle volume tk / t0), deep-CSF class (rigid, segmentation)
  vent_jac   log(mean |J| over t0 ventricles)          (SyN)
  far_jac    log(mean |J| over GM/WM >= 20 mm from GTV) (SyN)
  brain_jac  log(mean |J| over the t0 brain mask)      (SyN)
  brain_mask log(brain-mask volume tk / t0)             (HD-BET masks, no registration)
Dose metrics (planned physical dose, outside the t0 GTV): mean brain dose, V30, mean periventricular dose.
Model: OLS, outcome ~ dose_metric * weeks_since_rt_end (centred) + age + schedule + log GTV ratio +
scanner change + RANO-PD, cluster-robust SEs by patient. Also the simple Spearman correlation at the
later scan per patient, and a version restricted to non-PD scans.
Output: results/investigations/volume_proteas/cfb_global_dose_atrophy.csv, figs/cfb_global_dose_atrophy.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figs").mkdir(exist_ok=True)


def main():
    g = pd.read_csv(ROOT / "data" / "derived_inv_vol" / "scan_global.csv")
    sc = pd.read_csv(ROOT / "data" / "derived_syn" / "scans.csv")
    d = g.merge(sc, on=["id", "tp"])
    d["vent_seg"] = np.log(d.vent_ml_tk_seg.clip(lower=0.5) / d.vent_ml_t0.clip(lower=0.5))
    d["vent_jac"] = np.log(d.vent_ratio_jac)
    d["far_jac"] = np.log(d.far_tissue_ratio_jac)
    d["brain_jac"] = np.log(d.brain_ratio_jac)
    d["brain_mask"] = np.log(d.brain_ml_tk / d.brain_ml_t0)
    d["gtv_lr"] = np.log((d.gtv_ml_tk + 1) / (d.gtv_ml_t0 + 1))
    d["pd"] = (d.rano_t0_to_tk == "Progressive Disease (PD)").astype(int)
    d["hypo"] = (d.n_fx < 20).astype(int)
    d["wk"] = d.weeks_since_rt_end - d.weeks_since_rt_end.median()
    d["sc_ch"] = d.scanner_change.astype(int)
    d["dose10"] = d.dose_mean_brain / 10
    d["periv10"] = d.dose_mean_periv / 10
    d["v30_10"] = d.v30 * 10
    h = pd.read_csv(OUT / "cfb_hemi_ventricles.csv")   # from inv_vol_cfb_hemi.py (run it first)
    h["asym0"] = np.log(h.ipsi_vent0_ml.clip(lower=0.5) / h.contra_vent0_ml.clip(lower=0.5))
    d = d.merge(h[["id", "tp", "asym0"]], on=["id", "tp"], how="left")
    d["lgtv0"] = np.log(d.gtv_ml_t0)
    rows = []
    for y in ("vent_seg", "vent_jac", "far_jac", "brain_jac", "brain_mask"):
        for x in ("dose10", "periv10", "v30_10"):
            for sub, dd in (("all", d), ("no PD", d[d.pd == 0]), ("no PD, + baseline GTV & ventricle asymmetry", d[d.pd == 0])):
                dd = dd.dropna(subset=[y, x, "age", "wk", "asym0"])
                f = f"{y} ~ {x} * wk + age + hypo + gtv_lr + sc_ch" + (" + pd" if sub == "all" else "") + (" + lgtv0 + asym0" if "asym" in sub else "")
                m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.id})
                rows.append({"outcome": y, "dose_metric": x, "subset": sub, "n_scans": len(dd), "n_pat": dd.id.nunique(),
                             "beta_dose_per10Gy": m.params[x], "se": m.bse[x], "p": m.pvalues[x],
                             "beta_dose_x_wk": m.params[f"{x}:wk"], "p_dose_x_wk": m.pvalues[f"{x}:wk"],
                             "beta_wk": m.params["wk"], "p_wk": m.pvalues["wk"], "beta_gtv_lr": m.params["gtv_lr"], "p_gtv_lr": m.pvalues["gtv_lr"],
                             "outcome_median": dd[y].median()})
                last = dd.sort_values("weeks_since_rt_end").groupby("id").tail(1)
                r, p = spearmanr(last[x], last[y])
                rows[-1].update({"spearman_last_scan": r, "spearman_p": p})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cfb_global_dose_atrophy.csv", index=False)
    print(res.round(4).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    last = d[d.pd == 0].sort_values("weeks_since_rt_end").groupby("id").tail(1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, y, lab in zip(ax, ("vent_seg", "vent_jac", "far_jac"), ("log ventricle volume ratio (segmentation)",
                                                                   "log mean |J| over ventricles (SyN)", "log mean |J|, GM/WM >=20 mm from GTV")):
        a.scatter(last.dose_mean_periv if y.startswith("vent") else last.dose_mean_brain, last[y], s=10, c=last.weeks_since_rt_end, cmap="viridis")
        a.axhline(0, color="k", lw=0.5)
        a.set_xlabel("mean periventricular dose (Gy)" if y.startswith("vent") else "mean brain dose (Gy)")
        a.set_ylabel(lab, fontsize=8)
    fig.suptitle("CFB-GBM, last non-PD follow-up per patient (colour = weeks after RT)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "cfb_global_dose_atrophy.png", dpi=110)


if __name__ == "__main__":
    main()
