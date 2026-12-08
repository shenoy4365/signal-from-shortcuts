"""Part A: two-stage predictors of patient sensitivity (new image features) and sensitivity vs outcomes.

Sensitivity measures (one per patient, primary ADC GM-like SyN design, 60 patients):
  z_mean      : posterior mean of z_i from the paper's model (posterior_adc_notarget_gm_power_syn.npz)
  slope       : model-free per-patient dose slope (code/16_patient_slopes.py statistic)
  slope_ancova: slope adjusted for the bin's baseline ADC (inv_stats_baseline.py)
  A_add       : posterior mean of A_i from the additive (sign-free) random-effect model (inv_stats_run.py add)
1. Spearman correlations of each measure with ~25 baseline features (BH-FDR within measure).
2. Reliability of z_mean (posterior variance vs total variance) and the implied attenuation; power of
   n = 60 to detect a true rho after attenuation.
3. LOO ridge (and permutation p) with the expanded feature set.
4. Survival: overall survival is measured from the t0 MRI and every patient in the file has died (no
   censoring indicator exists; the data dictionary defines survival as death - t0). Sensitivity is only
   measured at follow-up MRI, so a patient must survive to that scan: we use a LANDMARK at the last follow-up
   scan used for sensitivity (residual survival = survival - weeks of that scan). Cox PH: sensitivity
   (standardised) alone, + age, WHO PS, schedule, log GTV; + any RANO-PD; and restricted to patients without
   any PD scan and with sensitivity re-estimated from non-PD scans. Uncertainty in z_i propagated by refitting
   the Cox model on 200 posterior draws (Rubin's rules).
5. RANO progression vs sensitivity (Mann-Whitney), with the reverse-causation caveat.
Output: results/investigations/stats/outcomes_*.csv, outcomes_summary.json, fig_outcomes.png
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import spearmanr, mannwhitneyu, norm
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("km", ROOT / "code" / "04_kinetic_model.py")
km = importlib.util.module_from_spec(spec); spec.loader.exec_module(km)
spec = importlib.util.spec_from_file_location("isl", ROOT / "code" / "inv_stats_slopes.py")
isl = importlib.util.module_from_spec(spec); spec.loader.exec_module(isl)
PD = "Progressive Disease (PD)"
FEATS = ["age", "female", "who_ps", "hypofx_40_15", "bmi", "delay_to_rt_wk", "log_gtv_ml", "edema_ml",
         "gtv_side_axis0_pos", "gtv_abs_midline_mm", "gtv_ap_mm", "gtv_si_mm", "brain_ml", "csf_frac", "deep_csf_frac",
         "sulcal_csf_frac", "contra_hyp_frac", "contra_flair_z3_frac", "mean_brain_dose", "v20_brain", "v30_brain",
         "adc_normal_t0", "adc_gm_t0", "mean_eqd2_analysed", "n_scans", "mean_weeks"]


def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    q = np.empty(m); q[o] = np.minimum(1, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1])
    return q


def rubin(est, var):
    est, var = np.asarray(est), np.asarray(var)
    qbar = est.mean(); W = var.mean(); B = est.var(ddof=1); T = W + (1 + 1 / len(est)) * B
    return qbar, np.sqrt(T)


def cox(df, cols, dur="resid_weeks"):
    c = CoxPHFitter().fit(df[cols + [dur]].assign(event=1), duration_col=dur, event_col="event")
    return c


def main():
    f = pd.read_csv(OUT / "features_baseline.csv")
    f["log_gtv_ml"] = np.log(f.gtv_ml_t0)
    b = km.load_design("adc", exclude_target=True, tissue=(2,), der=ROOT / "data" / "derived_syn")
    ids = pd.factorize(b.id)[1].values
    post = np.load(ROOT / "results" / "aim1_kinetic" / "posterior_adc_notarget_gm_power_syn.npz")
    z = post["z"]
    f = f.set_index("id").loc[ids].reset_index()
    f["z_mean"] = z.mean(0); f["z_sd"] = z.std(0)
    bb = isl.load()
    _, sl = isl.patient_slopes(bb)
    f["slope"] = f.id.map(sl)
    bp = pd.read_csv(OUT / "baseline_patient_slopes.csv", index_col=0)
    f["slope_ancova"] = f.id.map(bp.slope_ancova); f["slope_base"] = f.id.map(bp.slope_base)
    addp = OUT / "model" / "add_full_post.npz"
    measures = ["z_mean", "slope", "slope_ancova"]
    if addp.exists():
        a = np.load(addp)
        f["A_add"] = f.id.map(pd.Series(a["A_i"].mean(0), index=a["ids"]))
        measures.append("A_add")
    res = {}
    # ---- 1. correlations ----
    rows = []
    for mname in measures:
        for c in FEATS:
            ok = f[[c, mname]].dropna()
            if ok[c].nunique() < 2:
                continue
            rho, p = spearmanr(ok[c], ok[mname])
            rows.append({"measure": mname, "feature": c, "n": len(ok), "rho": rho, "p": p})
    r = pd.DataFrame(rows)
    r["q_bh"] = r.groupby("measure").p.transform(bh)
    r.sort_values(["measure", "p"]).to_csv(OUT / "outcomes_feature_correlations.csv", index=False)
    res["best_by_measure"] = {m: g.nsmallest(3, "p")[["feature", "rho", "p", "q_bh"]].round(4).to_dict("records")
                              for m, g in r.groupby("measure")}
    res["n_q_lt_0.1"] = {m: int((g.q_bh < 0.1).sum()) for m, g in r.groupby("measure")}
    # ---- 2. reliability / attenuation / power ----
    vz, pv = f.z_mean.var(), (f.z_sd ** 2).mean()
    rel = vz / (vz + pv)
    res["z_reliability"] = {"var_post_mean": vz, "mean_post_var": pv, "reliability": rel,
                            "attenuation_factor": float(np.sqrt(rel)),
                            "spearman_zmean_vs_zsd": spearmanr(f.z_mean, f.z_sd)[0],
                            "spearman_zmean_vs_slope": spearmanr(f.z_mean, f.slope)[0]}
    def power(rho_true, n=60, alpha=0.05, m=1):
        rho = rho_true * np.sqrt(rel)
        zc = norm.ppf(1 - alpha / (2 * m)); se = 1 / np.sqrt(n - 3)
        return float(norm.sf(zc - np.arctanh(rho) / se) + norm.cdf(-zc - np.arctanh(rho) / se))
    res["power_n60"] = {f"rho_true={rt}": {"single_test": power(rt), "bonferroni_26": power(rt, m=len(FEATS))}
                        for rt in (0.2, 0.3, 0.4, 0.5)}
    # n needed for 80% power, single test, rho_true = 0.3
    for n in range(20, 2000):
        if power(0.3, n=n) >= 0.8:
            res["n_for_80pct_power_rho0.3"] = n; break
    # ---- 3. LOO ridge with expanded features ----
    cv = {}
    for mname in measures:
        g = f.dropna(subset=[mname]).copy()
        X = g[FEATS].fillna(g[FEATS].median()).values; y = g[mname].values
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))
        loo = LeaveOneOut()
        def cvr2(yy):
            pred = cross_val_predict(ridge, X, yy, cv=loo)
            base = np.array([np.mean(np.delete(yy, i)) for i in range(len(yy))])
            return 1 - np.sum((yy - pred) ** 2) / np.sum((yy - base) ** 2)
        r2 = cvr2(y)
        rng = np.random.default_rng(0)
        perm = [cvr2(rng.permutation(y)) for _ in range(200)]
        cv[mname] = {"loo_ridge_r2": float(r2), "perm_p": float((1 + np.sum(np.array(perm) >= r2)) / 201), "n": len(y)}
    res["loo_ridge_expanded"] = cv
    # ---- 4. survival ----
    last_wk = b.drop_duplicates(["id", "tp"]).groupby("id").weeks_from_t0.max()
    f["last_scan_wk"] = f.id.map(last_wk)
    f["resid_weeks"] = f.survival_weeks - f.last_scan_wk
    res["survival_data"] = {"n": len(f), "n_missing": int(f.survival_weeks.isna().sum()),
                            "median_os_wk": float(f.survival_weeks.median()),
                            "min_resid_weeks": float(f.resid_weeks.min()),
                            "n_resid_le0": int((f.resid_weeks <= 0).sum())}
    f.loc[f.resid_weeks <= 0, "resid_weeks"] = 0.5     # death within the landmark week
    std = lambda v: (v - v.mean()) / v.std()
    adj = ["age", "who_ps", "hypofx_40_15", "log_gtv_ml"]
    surv = {}
    for mname in measures:
        d = f.copy(); d["sens"] = std(d[mname])
        for label, cols in (("unadjusted", ["sens"]), ("adjusted", ["sens"] + adj), ("adjusted+pd", ["sens"] + adj + ["any_pd"])):
            c = cox(d, cols)
            surv[f"{mname}|{label}"] = {"HR_per_SD": float(np.exp(c.params_["sens"])),
                                        "CI95": [float(np.exp(c.confidence_intervals_.loc["sens"].iloc[0])),
                                                 float(np.exp(c.confidence_intervals_.loc["sens"].iloc[1]))],
                                        "p": float(c.summary.loc["sens", "p"]), "n": len(d)}
    # posterior propagation for z
    rng = np.random.default_rng(1)
    est, var = [], []
    for k in rng.choice(z.shape[0], 200, replace=False):
        d = f.copy(); d["sens"] = std(pd.Series(z[k]))
        c = cox(d, ["sens"] + adj)
        est.append(c.params_["sens"]); var.append(c.variance_matrix_.loc["sens", "sens"])
    qb, se = rubin(est, var)
    surv["z_draws|adjusted (Rubin)"] = {"HR_per_SD": float(np.exp(qb)), "CI95": [float(np.exp(qb - 1.96 * se)), float(np.exp(qb + 1.96 * se))],
                                        "p": float(2 * norm.sf(abs(qb / se)))}
    if addp.exists():   # same with the additive-model amplitudes A_i (sign-free)
        Ad = pd.DataFrame(a["A_i"], columns=a["ids"])[ids].values
        est, var = [], []
        for k in rng.choice(Ad.shape[0], 200, replace=False):
            d = f.copy(); d["sens"] = std(pd.Series(Ad[k]))
            c = cox(d, ["sens"] + adj)
            est.append(c.params_["sens"]); var.append(c.variance_matrix_.loc["sens", "sens"])
        qb, se = rubin(est, var)
        surv["A_add_draws|adjusted (Rubin)"] = {"HR_per_SD": float(np.exp(qb)), "CI95": [float(np.exp(qb - 1.96 * se)), float(np.exp(qb + 1.96 * se))],
                                                "p": float(2 * norm.sf(abs(qb / se)))}
    # non-PD patients, slope from non-PD scans only
    bn = isl.load(no_pd=True)
    _, sln = isl.patient_slopes(bn)
    d = f[f.any_pd == 0].copy(); d["sens"] = std(d.id.map(sln))
    d = d.dropna(subset=["sens"])
    for label, cols in (("unadjusted", ["sens"]), ("adjusted", ["sens"] + adj)):
        c = cox(d, cols)
        surv[f"slope_noPDpatients|{label}"] = {"HR_per_SD": float(np.exp(c.params_["sens"])),
                                               "CI95": [float(np.exp(c.confidence_intervals_.loc["sens"].iloc[0])),
                                                        float(np.exp(c.confidence_intervals_.loc["sens"].iloc[1]))],
                                               "p": float(c.summary.loc["sens", "p"]), "n": len(d)}
    # reference: do the adjustment covariates themselves predict survival here? (sanity check of power)
    c = cox(f, adj)
    surv["covariates_only"] = {k: {"HR": float(np.exp(c.params_[k])), "p": float(c.summary.loc[k, "p"])} for k in adj}
    res["survival_cox"] = surv
    # spearman with residual survival (rank, no PH assumption)
    res["spearman_sens_vs_resid_survival"] = {m: list(spearmanr(f[m], f.resid_weeks)) for m in measures}
    # ---- 5. RANO PD ----
    res["sens_vs_anyPD"] = {m: {"median_PD": float(f[f.any_pd == 1][m].median()), "median_noPD": float(f[f.any_pd == 0][m].median()),
                                "mannwhitney_p": float(mannwhitneyu(f[f.any_pd == 1][m], f[f.any_pd == 0][m]).pvalue),
                                "n_PD": int(f.any_pd.sum())} for m in measures}
    f.to_csv(OUT / "outcomes_patient_table.csv", index=False)
    json.dump(res, open(OUT / "outcomes_summary.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].errorbar(f.slope, f.z_mean, yerr=f.z_sd, fmt="o", ms=3, alpha=0.6, color="#0f7c86", elinewidth=0.6)
    ax[0].axvline(0, color="grey", lw=0.6)
    ax[0].set(xlabel="model-free patient slope", ylabel="posterior mean z_i (±SD)",
              title="Lognormal z_i vs empirical slope")
    ax[1].scatter(f.z_mean, f.z_sd, s=12, color="#0f7c86")
    ax[1].set(xlabel="posterior mean z_i", ylabel="posterior SD z_i", title="z_i precision depends on z_i")
    ax[2].scatter(f[measures[1]], f.resid_weeks, s=12, c=f.any_pd, cmap="coolwarm")
    ax[2].set(xlabel="patient slope", ylabel="survival after last scan (wk)", yscale="log", title="Sensitivity vs survival (red=PD)")
    fig.tight_layout(); fig.savefig(OUT / "fig_outcomes.png", dpi=130)


if __name__ == "__main__":
    main()
