"""Kinetics investigation, step 4: where could alpha/beta information come from, and is it there?

Within one schedule, local dose per fraction is D/n, so EQD2 = D (D/n + ab)/(2 + ab)
= [ab/(2+ab)] * D * (1 + D/(n ab)). The factor ab/(2+ab) is absorbed by the amplitude, so ab only
sets the curvature 1/(n ab) of EQD2 in physical dose, which trades off against the dose-response
exponent gamma (local elasticity of S in D is gamma * (1 + D/(n ab + D))).
Information sources examined, ADC GM-like, SyN, outside target:
 P1  within-patient curvature only, 60/30 arm    : WLS with free scan offsets + free patient amplitudes
 P2  within-patient curvature only, both arms
 P3  + between-arm contrast (one common amplitude): both arms
 P4  as P3 with gamma fixed = 1 (linear in EQD2; the usual LQ assumption)
 For each, profile deviance over ab (gamma profiled out unless fixed). Student-t IRLS (nu = 3).
 Matched-dose arm comparison: per-scan slopes on S_ab restricted to physical dose <= 34 Gy (the
 range both arms share), averaged per patient; arm difference (hypo - conv) as a function of ab,
 unadjusted and adjusted for age; ab where the difference is 0 and the set where |t| < 1.96.
 Bayesian: the hierarchical static model with ab free under a wide prior (LogNormal(log 3, 1.5)):
 prior vs posterior.
Output: results/investigations/kinetics/ab_*.{csv,json,png}
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import inv_kinetics_common as C

GRID_AB = np.array([0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 50, 1000.0])
GRID_G = np.concatenate([np.linspace(0.05, 0.2, 4)[:-1], np.linspace(0.2, 1.6, 29), np.linspace(1.7, 3.0, 14)])
NU = 3.0


def design_matrix(b, ab, g, common_amp):
    e = b.dose_mean.values * (b.dose_mean.values / b.n_fx.values + ab) / (2 + ab)
    S = (np.clip(e, 1e-3, None) / 60.0) ** g
    ns, npid = b.scan_idx.max() + 1, b.pid_idx.max() + 1
    X_c = np.zeros((len(b), ns)); X_c[np.arange(len(b)), b.scan_idx.values] = 1
    if common_amp:
        X_a = S[:, None]
    else:
        X_a = np.zeros((len(b), npid)); X_a[np.arange(len(b)), b.pid_idx.values] = S
    return np.column_stack([X_c, X_a, np.exp(-b.dist_gtv_mean.values / 15.0)])


def irls_dev(b, y, v, ab, g, common_amp, iters=15):
    """-2 log-lik of a Student-t (nu=3, known scale^2 = v) regression, by IRLS."""
    X = design_matrix(b, ab, g, common_amp)
    w = 1 / v
    for _ in range(iters):
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        r2 = (y - X @ beta) ** 2 / v
        w = (NU + 1) / (NU + r2) / v
    return float(-2 * np.sum(stats.t.logpdf((y - X @ beta) / np.sqrt(v), NU) - 0.5 * np.log(v)))


def profile(b, label, common_amp, gamma_fixed=None):
    b = C.reindex(b)
    y = b.adc_mean.values.astype(float)
    v = 16.6 ** 2 + b.adc_std.fillna(b.adc_std.median()).values ** 2 / (b.adc_count.values / C.N_EFF)
    rows = []
    for ab in GRID_AB:
        gs = [gamma_fixed] if gamma_fixed else GRID_G
        devs = [irls_dev(b, y, v, ab, g, common_amp) for g in gs]
        k = int(np.argmin(devs))
        rows.append({"set": label, "ab": ab, "dev": devs[k], "gamma_hat": gs[k]})
    r = pd.DataFrame(rows)
    r["ddev"] = r.dev - r.dev.min()
    print(r.to_string(index=False), flush=True)
    return r


def matched_dose(b):
    b = b[b.dose_mean <= 34.0].copy()
    rows = []
    for ab in GRID_AB:
        st = C.scan_slopes(b, gamma=0.68, b_dist=-74.3, ab=ab)
        p = st.groupby("id").apply(lambda g: pd.Series({"slope": np.average(g.slope, weights=1 / (g.se ** 2 + 35 ** 2)),
                                                        "hypo": float(g.n_fx.iloc[0] <= 15), "age": g.age.iloc[0],
                                                        "t": g.t_mid.mean()}), include_groups=False).reset_index()
        h, c = p[p.hypo == 1].slope, p[p.hypo == 0].slope
        tt = stats.ttest_ind(h, c, equal_var=False)
        m = smf.ols("slope ~ hypo + age + t", p).fit(cov_type="HC3")
        rows.append({"ab": ab, "n_hypo": len(h), "n_conv": len(c), "mean_hypo": h.mean(), "mean_conv": c.mean(),
                     "median_hypo": h.median(), "median_conv": c.median(), "diff": h.mean() - c.mean(),
                     "diff_se": (h.mean() - c.mean()) / tt.statistic if tt.statistic != 0 else np.nan, "welch_p": tt.pvalue,
                     "ratio_means": h.mean() / c.mean(), "adj_diff": m.params["hypo"], "adj_se": m.bse["hypo"],
                     "adj_p": m.pvalues["hypo"]})
    r = pd.DataFrame(rows)
    print(r.round(3).to_string(index=False), flush=True)
    return r, p


def expected_ratio(b, gamma=0.68):
    """Expected hypo/conv slope ratio at matched physical dose if the true ab is ab_true and slopes
    are computed in physical dose (ab -> inf): regress S_ab_true on S_inf over hypo bins <= 34 Gy."""
    d = b[(b.dose_mean <= 34) & (b.n_fx <= 15)].dose_mean.values
    dc = b[(b.dose_mean <= 34) & (b.n_fx == 30)].dose_mean.values
    out = {}
    for abt in (1, 2, 3, 5, 10):
        def coef(dd, n):
            e = dd * (dd / n + abt) / (2 + abt)
            s_true = (e / 60) ** gamma
            s_phys = (dd / 60) ** gamma
            X = np.column_stack([np.ones_like(s_phys), s_phys])
            return np.linalg.lstsq(X, s_true, rcond=None)[0][1]
        out[abt] = coef(d, 15) / coef(dc, 30)
    return out


def bayes_ab(b):
    kw = C.arrays(b)
    y = b.adc_mean.values
    sc = float(np.nanstd(y))
    res = {}
    rng = np.random.default_rng(0)
    prior = rng.lognormal(np.log(3), 1.5, 100000)
    res["prior"] = [float(np.quantile(prior, q)) for q in (.05, .5, .95)]
    for lab, gf in (("gamma_free", None), ("gamma_1", 1.0)):
        m = C.fit(kw, y, sc, seed=3, warmup=800, samples=800, chains=2, ktype="static", ab_fixed=None,
                  ab_mu=3.0, ab_sd=1.5, gamma_fixed=gf)
        s = C.samples(m)
        res[lab] = {"ab_q05_q50_q95": [float(np.quantile(s["ab"], q)) for q in (.05, .5, .95)],
                    "post_over_prior_sd_logab": float(np.std(np.log(s["ab"])) / 1.5),
                    "gamma_q50": float(np.median(s["gamma"])) if "gamma" in s else 1.0}
        print(lab, res[lab], flush=True)
    return res


def main():
    b = C.design()
    info = {}
    conv = b[b.n_fx == 30]
    two = b[(b.n_fx == 30) | (b.n_fx == 15)]
    prof = pd.concat([profile(conv, "P1 within-patient, 60/30 only", False),
                      profile(two, "P2 within-patient, both arms", False),
                      profile(two, "P3 common amplitude, both arms", True),
                      profile(two, "P4 common amplitude, both arms, gamma=1", True, gamma_fixed=1.0)])
    prof.to_csv(C.OUT / "ab_profiles.csv", index=False)
    md, pslopes = matched_dose(two)
    md.to_csv(C.OUT / "ab_matched_dose.csv", index=False)
    info["expected_ratio_hypo_over_conv_physical"] = expected_ratio(two)
    ph = pslopes.assign(arm=np.where(pslopes.hypo == 1, "hypo", "conv"))
    info["age_overlap"] = {"conv_age_ge70": int(((ph.arm == "conv") & (ph.age >= 70)).sum()),
                           "hypo_age_lt70": int(((ph.arm == "hypo") & (ph.age < 70)).sum()),
                           "n_conv": int((ph.arm == "conv").sum()), "n_hypo": int((ph.arm == "hypo").sum()),
                           "age_auc_hypo_vs_conv": float(stats.mannwhitneyu(ph[ph.arm == "hypo"].age, ph[ph.arm == "conv"].age).statistic
                                                         / ((ph.arm == "hypo").sum() * (ph.arm == "conv").sum()))}
    ref = md[md.ab == 1000.0].iloc[0]
    info["physical_dose_ratio_obs"] = {"ratio_means": float(ref.ratio_means), "mean_hypo": float(ref.mean_hypo),
                                       "mean_conv": float(ref.mean_conv), "diff": float(ref["diff"]), "diff_se": float(ref.diff_se)}
    # bootstrap CI of the observed ratio of means (physical dose scale)
    p = pslopes
    rng = np.random.default_rng(0)
    h, c = p[p.hypo == 1].slope.values, p[p.hypo == 0].slope.values
    bs = [rng.choice(h, len(h)).mean() / rng.choice(c, len(c)).mean() for _ in range(5000)]
    info["physical_dose_ratio_boot95"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    info["bayes"] = bayes_ab(two)
    json.dump(info, open(C.OUT / "ab_summary.json", "w"), indent=1, default=float)
    print(json.dumps(info, indent=1, default=float))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for lab, g in prof.groupby("set", sort=False):
        ax[0].plot(g.ab, -g.ddev / 2, "-o", ms=3, label=lab)
    ax[0].axhline(-1.92, ls="--", color="grey"); ax[0].set_xscale("log"); ax[0].set_xlabel("α/β (Gy)")
    ax[0].set_ylabel("profile log-lik (rel. max)"); ax[0].legend(fontsize=6)
    ax[1].errorbar(md.ab, md["diff"], yerr=1.96 * md.diff_se, fmt="-o", ms=3, label="unadjusted")
    ax[1].errorbar(md.ab * 1.08, md.adj_diff, yerr=1.96 * md.adj_se, fmt="-s", ms=3, label="adj. age, time")
    ax[1].axhline(0, color="grey"); ax[1].set_xscale("log"); ax[1].set_xlabel("α/β (Gy)")
    ax[1].set_ylabel("mean slope hypo − conv (ADC @60 Gy)"); ax[1].legend(fontsize=7)
    ax[1].set_title("matched physical dose ≤34 Gy", fontsize=9)
    fig.tight_layout(); fig.savefig(C.OUT / "ab_profiles.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
