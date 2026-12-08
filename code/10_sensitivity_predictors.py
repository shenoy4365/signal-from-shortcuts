"""Can baseline features predict a patient's radiation sensitivity A_i? (Aim 1, exploratory ML)

A_i = A_pop * exp(sd_A * z_i). We take the posterior mean of z_i (log-sensitivity, standardised)
from a fitted kinetic model and relate it to features available before RT:
age, sex, WHO performance status, fractionation arm, baseline tumour (GTV) volume, BMI,
field strength of the baseline scanner, and baseline normal-appearing-tissue ADC.
Analyses: (1) Spearman correlations (Benjamini-Hochberg FDR); (2) leave-one-out
cross-validated ridge regression and random forest vs the intercept-only model (CV R^2),
with a permutation test (200 label shuffles) for the ridge CV R^2.
Patients whose z_i is weakly informed (posterior SD > 0.9, i.e. close to the N(0,1) prior)
are reported but excluded from the regressions.
Output: results/aim1_sensitivity/predictors_<tag>.csv, cv_<tag>.json, z_vs_features_<tag>.png
Usage: python code/10_sensitivity_predictors.py adc_notarget_gm_power [--der data/derived]
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("km", ROOT / "code" / "04_kinetic_model.py")
km = importlib.util.module_from_spec(spec)
spec.loader.exec_module(km)
META = ROOT / "data" / "cfb_gbm_metadata"
OUT = ROOT / "results" / "aim1_sensitivity"


def tsv(name):
    return pd.DataFrame(list(csv.DictReader(open(META / name), delimiter="\t")))


def baseline_features(ids):
    clin = tsv("CFB-GBM_clinical_data_v03_20260619.tsv")
    tx = tsv("CFB-GBM_treatment_data_v02_20260129.tsv")
    mri = tsv("CFB-GBM_mri_availability_v02_20260129.tsv")
    d = clin.merge(tx, on="id_patient")
    d["id"] = d.id_patient.astype(int)
    d = d[d.id.isin(ids)].copy()
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    f = pd.DataFrame({"id": d.id, "age": num("age_at_t0 (years)"), "female": (d.gender == "F").astype(float),
                      "who_ps": num("who_performance_status"),
                      "hypofx_40_15": (num("fractions_number") == 15).astype(float),
                      "bmi": num("weight (kg)") / (num("height (cm)") / 100) ** 2})
    m0 = mri[mri.temporality == "t0"].copy()
    m0["id"] = m0.id_patient.astype(int)
    m0["field_3T"] = m0.mri_machine.str.contains("3T").astype(float)
    f = f.merge(m0[["id", "field_3T"]], on="id", how="left")
    gtv, adc0 = [], []
    for pid in f.id:
        z = np.load(ROOT / "data" / "cfb_gbm_2mm" / f"{pid:03d}.npz")
        g = z["t0_gtv"] > 127 if "t0_gtv" in z.files else np.zeros(1, bool)
        gtv.append(g.sum() * 8 / 1000.0)  # mL at 2 mm
        if "t0_adc" in z.files:
            zp = np.load(ROOT / "data" / "cfb_gbm_2mm_proc" / f"{pid:03d}.npz")
            ok = np.isin(zp["t0_seg"], (2, 3)) & (z["rtdose"].astype(float) < 5) & (z["t0_brain_mask"] >= 230)
            adc0.append(float(np.median(z["t0_adc"].astype(float)[ok])) if ok.sum() > 500 else np.nan)
        else:
            adc0.append(np.nan)
    f["gtv_ml_t0"] = gtv
    f["adc_normal_t0"] = adc0
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="posterior tag, e.g. adc_notarget_gm_power")
    ap.add_argument("--der", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    outcome = a.tag.split("_")[0]
    tissue = (3,) if "_wm" in a.tag else (2,) if "_gm" in a.tag else (2, 3)
    b = km.load_design(outcome, exclude_target="notarget" in a.tag, tissue=tissue, der=a.der)
    ids = pd.factorize(b.id)[1].values
    post = np.load(ROOT / "results" / "aim1_kinetic" / f"posterior_{a.tag}.npz")
    zt = pd.DataFrame({"id": ids, "z_mean": post["z"].mean(0), "z_sd": post["z"].std(0)})
    f = baseline_features(list(ids)).merge(zt, on="id")
    feats = ["age", "female", "who_ps", "hypofx_40_15", "bmi", "field_3T", "gtv_ml_t0", "adc_normal_t0"]
    rows = []
    for c in feats:
        ok = f[[c, "z_mean"]].dropna()
        rho, p = spearmanr(ok[c], ok.z_mean)
        rows.append({"feature": c, "n": len(ok), "spearman_rho": rho, "p": p})
    r = pd.DataFrame(rows).dropna(subset=["p"]).sort_values("p").reset_index(drop=True)
    feats = list(r.feature)          # constant features (e.g. one scanner in a sub-cohort) are dropped
    m = len(r)
    pv = r.p.values * m / np.arange(1, m + 1)
    r["q_bh"] = np.minimum(np.minimum.accumulate(pv[::-1])[::-1], 1.0)
    r.to_csv(OUT / f"predictors_{a.tag}.csv", index=False)
    print(f"{len(f)} patients; z posterior SD median {f.z_sd.median():.2f}")
    print(r.to_string(index=False))

    g = f[f.z_sd <= 0.9].dropna(subset=feats + ["z_mean"]).reset_index(drop=True)
    X, y = g[feats].values, g.z_mean.values
    loo = LeaveOneOut()
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
    rf = RandomForestRegressor(300, min_samples_leaf=5, random_state=0)
    cvr2 = lambda pred: 1 - np.sum((y - pred) ** 2) / np.sum((y - np.array([np.mean(np.delete(y, i)) for i in range(len(y))])) ** 2)
    res = {"n": int(len(g)), "ridge_cv_r2": float(cvr2(cross_val_predict(ridge, X, y, cv=loo))),
           "rf_cv_r2": float(cvr2(cross_val_predict(rf, X, y, cv=loo)))}
    rng = np.random.default_rng(0)
    perm = [cvr2(cross_val_predict(ridge, X, rng.permutation(y), cv=loo)) for _ in range(200)]
    res["ridge_perm_p"] = float((1 + np.sum(np.array(perm) >= res["ridge_cv_r2"])) / (1 + len(perm)))
    json.dump(res, open(OUT / f"cv_{a.tag}.json", "w"), indent=1)
    print(res)

    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5))
    for ax in axes.flat[len(feats):]:
        ax.axis("off")
    for ax, c in zip(axes.flat, feats):
        ax.errorbar(f[c], f.z_mean, yerr=f.z_sd, fmt="o", ms=3, color="#0f7c86", alpha=0.6, elinewidth=0.6)
        rr = r.set_index("feature").loc[c]
        ax.set_title(f"{c}: ρ={rr.spearman_rho:+.2f}, q={rr.q_bh:.2f}", fontsize=9)
        ax.axhline(0, color="grey", lw=0.6)
    axes[0, 0].set_ylabel("patient log-sensitivity z_i")
    fig.suptitle(f"{a.tag}: baseline features vs fitted radiation sensitivity (n={len(f)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"z_vs_features_{a.tag}.png", dpi=130)


if __name__ == "__main__":
    main()
