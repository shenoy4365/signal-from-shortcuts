"""Kinetics investigation, step 1: what does the sampling design contain about time?

  * scan-time distribution (ADC GM-like, SyN analysis set), pairs, arm confounding
  * prior vs posterior of kon, r, P (paper's primary posterior), posterior K(t) band and the
    K(t2)/K(t1) ratio the fitted model actually predicts for the 25 patients with 2 ADC scans
  * stage-1 per-scan dose slopes (WLS, model weights) and a variance decomposition:
    between-patient, within-patient (scan-to-scan beyond noise), sampling noise
  * within-patient tests of time: fu2 - fu1 slope difference (sign / Wilcoxon), split by fu1 timing;
    fixed-patient-effect meta-regression of slope on time
Output: results/investigations/kinetics/design_*.{csv,png,json}
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

import inv_kinetics_common as C

OUT = C.OUT


def prior_post():
    s = np.load(C.ROOT / "results/aim1_kinetic/posterior_adc_notarget_gm_power_syn.npz")
    rng = np.random.default_rng(1)
    n = 200000
    prior = {"kon": rng.lognormal(np.log(0.15), 1.0, n), "r": rng.beta(1.5, 3.0, n), "P": rng.beta(1.5, 1.5, n)}
    out = {}
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    tr = {"kon": np.log, "r": lambda x: np.log(x / (1 - x)), "P": lambda x: np.log(x / (1 - x))}
    for a, k in zip(ax[:3], ("kon", "r", "P")):
        pr, po = prior[k], s[k]
        out[k] = {"prior_q05_q50_q95": [float(np.quantile(pr, q)) for q in (.05, .5, .95)],
                  "post_q05_q50_q95": [float(np.quantile(po, q)) for q in (.05, .5, .95)],
                  "contraction_sd_ratio_transformed": float(np.std(tr[k](po)) / np.std(tr[k](pr)))}
        bins = np.logspace(-2.5, 0.5, 60) if k == "kon" else np.linspace(0, 1, 50)
        a.hist(pr, bins=bins, density=True, alpha=.4, color="grey", label="prior")
        a.hist(po, bins=bins, density=True, alpha=.6, color="#0f7c86", label="posterior")
        if k == "kon":
            a.set_xscale("log")
        a.set_title(f"{k}: post/prior SD = {out[k]['contraction_sd_ratio_transformed']:.2f}", fontsize=9)
        a.legend(fontsize=7)
    # K(t) band
    t = np.linspace(0, 60, 121)
    Ks = np.array([C.K_np(t, "turnover", {"kon": s["kon"][i], "r": s["r"][i], "P": s["P"][i]})
                   for i in range(0, len(s["kon"]), 5)])
    Kpr = np.array([C.K_np(t, "turnover", {"kon": prior["kon"][i], "r": prior["r"][i], "P": prior["P"][i]})
                    for i in range(2000)])
    ax[3].fill_between(t, *np.quantile(Kpr, [.05, .95], 0), color="grey", alpha=.25, label="prior 90%")
    ax[3].fill_between(t, *np.quantile(Ks, [.05, .95], 0), color="#0f7c86", alpha=.35, label="posterior 90%")
    ax[3].plot(t, np.median(Ks, 0), color="#0f7c86")
    ax[3].set_xlabel("weeks from RT midpoint"); ax[3].set_ylabel("K(t)"); ax[3].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "design_prior_posterior.png", dpi=130); plt.close(fig)
    return s, out


def fig_design_times(sc, npp):
    """Timing of the ADC follow-ups (class P, SyN set): histogram and within-patient pairs."""
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.0))
    bins = np.arange(-2, 46, 2)
    ax[0].hist([sc[sc.tp == "t1"].te, sc[sc.tp == "t2"].te], bins=bins, stacked=True, color=["#0f7c86", "#c47a12"],
               label=["first follow-up", "second follow-up"])
    ax[0].set_xlabel("weeks after end of RT"); ax[0].set_ylabel("ADC scans (class P)"); ax[0].legend(frameon=False)
    ax[0].set_title("(a) all ADC follow-ups", loc="left", fontsize=9)
    pairs = sc[sc.id.isin(npp[npp == 2].index)].pivot(index="id", columns="tp", values="te").sort_values("t1")
    for k, (i, r) in enumerate(pairs.iterrows()):
        ax[1].plot([r.t1, r.t2], [k, k], "-o", color="grey", ms=3)
    ax[1].set_xlabel("weeks after end of RT"); ax[1].set_ylabel("patient")
    ax[1].set_title(f"(b) {len(pairs)} patients with two ADC follow-ups", loc="left", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "design_times.png", dpi=220); plt.close(fig)


def main():
    b = C.design()
    sc = b.groupby("scan", sort=False).agg(id=("id", "first"), tp=("tp", "first"), t_mid=("t_mid", "first"),
                                           te=("weeks_since_rt_end", "first"), n_fx=("n_fx", "first"),
                                           age=("age", "first"), ps=("who_ps", "first"),
                                           rano=("rano_t0_to_tk", "first"), scanner_change=("scanner_change", "first")).reset_index()
    npp = sc.groupby("id").size()
    info = {"n_bins": len(b), "n_patients": int(b.id.nunique()), "n_scans": len(sc),
            "patients_with_2_adc_fu": int((npp == 2).sum()), "patients_with_1_adc_fu": int((npp == 1).sum()),
            "te_quantiles_all": sc.te.quantile([0, .1, .25, .5, .75, .9, 1]).round(1).tolist(),
            "n_scans_te_lt8": int((sc.te < 8).sum()), "n_scans_tmid_lt10": int((sc.t_mid < 10).sum()),
            "n_scans_te_gt35": int((sc.te > 35).sum())}
    arm = sc.drop_duplicates("id").assign(hypo=lambda d: d.n_fx <= 15)
    info["arm_table"] = arm.groupby("hypo").agg(n=("id", "size"), age_med=("age", "median"),
                                                age_min=("age", "min"), age_max=("age", "max"),
                                                ps_mean=("ps", "mean")).reset_index().to_dict("records")
    info["te_by_arm"] = sc.assign(hypo=sc.n_fx <= 15).groupby("hypo").te.median().to_dict()

    fig_design_times(sc, npp)

    s, pp = prior_post()
    info["prior_posterior"] = pp
    # implied K ratio for pairs
    idx = np.arange(0, len(s["kon"]), 4)
    ratios = []
    for _, r in sc[sc.id.isin(npp[npp == 2].index)].pivot(index="id", columns="tp", values="t_mid").iterrows():
        k1 = np.array([C.K_np(np.array([r.t1]), "turnover", {"kon": s["kon"][i], "r": s["r"][i], "P": s["P"][i]})[0] for i in idx])
        k2 = np.array([C.K_np(np.array([r.t2]), "turnover", {"kon": s["kon"][i], "r": s["r"][i], "P": s["P"][i]})[0] for i in idx])
        ratios.append({"id": r.name, "t1": r.t1, "t2": r.t2, "K2_over_K1_med": float(np.median(k2 / k1)),
                       "q05": float(np.quantile(k2 / k1, .05)), "q95": float(np.quantile(k2 / k1, .95))})
    ratios = pd.DataFrame(ratios)
    ratios.to_csv(OUT / "design_pair_K_ratio.csv", index=False)
    info["pair_K2_over_K1_median_of_medians"] = float(ratios.K2_over_K1_med.median())
    info["pair_K2_over_K1_range"] = [float(ratios.K2_over_K1_med.min()), float(ratios.K2_over_K1_med.max())]
    # K spread over the observed scans (what the static model misses)
    Kmed = np.median([C.K_np(sc.t_mid.values, "turnover", {"kon": s["kon"][i], "r": s["r"][i], "P": s["P"][i]}) for i in idx], 0)
    info["K_over_scans_posterior_median"] = {"mean": float(Kmed.mean()), "sd": float(Kmed.std()),
                                             "cv": float(Kmed.std() / Kmed.mean()),
                                             "q": np.quantile(Kmed, [0, .1, .5, .9, 1]).round(3).tolist()}

    # stage 1 slopes
    st = C.scan_slopes(b, gamma=0.68, b_dist=-74.3)
    st_free = C.scan_slopes(b, gamma=0.68)
    st = st.merge(st_free[["scan", "slope", "se"]].rename(columns={"slope": "slope_freedist", "se": "se_freedist"}), on="scan")
    st.to_csv(OUT / "design_scan_slopes.csv", index=False)
    info["stage1"] = {"median_se": float(st.se.median()), "sd_slope": float(st.slope.std()),
                      "median_slope": float(st.slope.median()), "frac_pos_scans": float((st.slope > 0).mean()),
                      "corr_fixed_vs_free_dist": float(np.corrcoef(st.slope, st.slope_freedist)[0, 1])}

    # variance decomposition by ML: slope = mu + u_i + v_ik + e_ik, e ~ N(0, se^2)
    def nll(p, d, time_cov=None):
        mu, lt_b, lt_w = p[:3]
        beta = p[3] if time_cov is not None else 0.0
        tb, tw = np.exp(lt_b), np.exp(lt_w)
        ll = 0.0
        for _, g in d.groupby("id"):
            yv = g.slope.values - mu - (beta * g[time_cov].values if time_cov is not None else 0)
            V = np.diag(g.se.values ** 2 + tw ** 2) + tb ** 2
            ll += stats.multivariate_normal.logpdf(yv, mean=np.zeros(len(yv)), cov=V)
        return -ll

    r0 = minimize(nll, [50, np.log(40), np.log(20)], args=(st,), method="Nelder-Mead", options={"maxiter": 4000})
    info["var_decomp"] = {"mu": r0.x[0], "tau_between_patient": float(np.exp(r0.x[1])),
                          "tau_within_patient_scan": float(np.exp(r0.x[2])),
                          "median_sampling_se": float(st.se.median()), "nll": r0.fun}
    st["K_post"] = np.median([C.K_np(st.t_mid.values, "turnover", {"kon": s["kon"][i], "r": s["r"][i], "P": s["P"][i]}) for i in idx], 0)
    st["early"] = (st.t_mid < C.T_STEP).astype(float)
    for cov in ("K_post", "early"):
        r1 = minimize(nll, list(r0.x) + [0.0], args=(st, cov), method="Nelder-Mead", options={"maxiter": 6000})
        info[f"meta_{cov}"] = {"beta": float(r1.x[3]), "LR": float(2 * (r0.fun - r1.fun)),
                               "p": float(stats.chi2.sf(2 * (r0.fun - r1.fun), 1)),
                               "tau_between": float(np.exp(r1.x[1])), "tau_within": float(np.exp(r1.x[2]))}

    # within-patient: pairs
    pr = st[st.id.isin(npp[npp == 2].index)].pivot(index="id", columns="tp", values=["slope", "se", "t_mid", "te", "K_post"])
    d = pd.DataFrame({"s1": pr["slope"]["t1"], "s2": pr["slope"]["t2"], "se1": pr["se"]["t1"], "se2": pr["se"]["t2"],
                      "t1": pr["t_mid"]["t1"], "t2": pr["t_mid"]["t2"], "K1": pr["K_post"]["t1"], "K2": pr["K_post"]["t2"]})
    d["diff"] = d.s2 - d.s1
    d.to_csv(OUT / "design_pairs_slopes.csv")
    res = {}
    for lab, dd in (("all", d), ("fu1_tmid_lt10", d[d.t1 < 10]), ("fu1_tmid_ge10", d[d.t1 >= 10])):
        if len(dd) < 3:
            continue
        res[lab] = {"n": len(dd), "n_fu2_gt_fu1": int((dd["diff"] > 0).sum()),
                    "sign_p": float(stats.binomtest(int((dd["diff"] > 0).sum()), len(dd)).pvalue),
                    "wilcoxon_p": float(stats.wilcoxon(dd["diff"]).pvalue), "median_diff": float(dd["diff"].median()),
                    "median_s1": float(dd.s1.median()), "median_s2": float(dd.s2.median()),
                    "median_se_diff": float(np.median(np.sqrt(dd.se1 ** 2 + dd.se2 ** 2)))}
    # does the diff track what the kinetic model predicts? predicted diff = A_hat (K2 - K1), A_hat = mean slope/K
    Ahat = np.average(st.slope / st.K_post, weights=1 / st.se ** 2)
    d["pred_diff"] = Ahat * (d.K2 - d.K1)
    res["spearman_diff_vs_pred"] = list(map(float, stats.spearmanr(d["diff"], d["pred_diff"])))
    res["spearman_diff_vs_t1"] = list(map(float, stats.spearmanr(d["diff"], d.t1)))
    res["corr_s1_s2_pearson"] = list(map(float, stats.pearsonr(d.s1, d.s2)))
    res["corr_s1_s2_spearman"] = list(map(float, stats.spearmanr(d.s1, d.s2)))
    info["pairs"] = res
    # between-scan pattern by time window (all scans)
    st["win"] = pd.cut(st.te, [-1, 7.5, 15.5, 25.5, 60], labels=["0-7", "8-15", "16-25", "26-40"])
    info["slope_by_window"] = st.groupby("win", observed=True).apply(
        lambda g: pd.Series({"n": len(g), "wmean": np.average(g.slope, weights=1 / (g.se ** 2 + 40 ** 2)),
                             "median": g.slope.median(), "frac_pos": (g.slope > 0).mean()}), include_groups=False).round(2).to_dict("index")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].errorbar(st.te, st.slope, yerr=st.se, fmt="o", ms=3, alpha=.6, color="#0f7c86")
    tt = np.linspace(0, 45, 100)
    ax[0].plot(tt, Ahat * np.median([C.K_np(tt + 3, "turnover", {"kon": s["kon"][i], "r": s["r"][i], "P": s["P"][i]}) for i in idx], 0),
               color="k", label="A_hat x posterior K(t)")
    ax[0].axhline(0, color="grey", lw=.5); ax[0].set_xlabel("weeks after RT end"); ax[0].set_ylabel("per-scan dose slope (ADC at 60 Gy)")
    ax[0].legend(fontsize=7)
    for _, r in d.iterrows():
        ax[1].plot([r.t1, r.t2], [r.s1, r.s2], "-o", ms=3, color="#c47a12" if r.t1 < 10 else "grey", alpha=.7)
    ax[1].axhline(0, color="grey", lw=.5); ax[1].set_xlabel("weeks from RT midpoint"); ax[1].set_title("within-patient pairs (orange: fu1 < 10 wk)", fontsize=9)
    ax[2].scatter(d.s1, d.s2, s=12); lim = [min(d.s1.min(), d.s2.min()), max(d.s1.max(), d.s2.max())]
    ax[2].plot(lim, lim, "k--", lw=.6); ax[2].set_xlabel("slope fu1"); ax[2].set_ylabel("slope fu2")
    ax[2].set_title(f"Pearson r = {res['corr_s1_s2_pearson'][0]:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "design_slopes_time.png", dpi=130); plt.close(fig)
    json.dump(info, open(OUT / "design_summary.json", "w"), indent=1, default=float)
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
