"""Kinetics investigation, step 5: the most the CV metric could ever reward kinetics, and age.

(a) Ceiling. With the TRUE parameters known (no estimation error), the expected within-scan R^2
    on the real design (ADC GM-like, SyN bins: dose, distance, voxel counts, within-bin SDs,
    scan times) for
      new patient (paper CV)  : static (amplitude E[A] * mean K), kinetic (E[A] K(t)), oracle (A_i K(t))
      known patient (next-scan, 25 pairs): static (A_i K(t_other)), kinetic = oracle (A_i K(t))
    Expectations are analytic over z (lognormal amplitudes) and the Student-t noise (var = nu/(nu-2) sd^2).
(b) Age and arm: per-patient slopes (stage 1) vs age within the 60/30 arm, and arm adjusted for age.
Output: results/investigations/kinetics/ceiling.json, ceiling_age.png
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
from inv_kinetics_03_sim import TRUTHS


def ceiling(b, ktype, p):
    nu = p["nu"]
    rows, pair_rows = [], []
    m1 = np.exp(p["sd_A"] ** 2 / 2)       # E[e^{sd z}]
    m2 = np.exp(2 * p["sd_A"] ** 2)       # E[e^{2 sd z}]
    Kall = C.K_np(b.drop_duplicates("scan").t_mid.values, ktype, p)
    Kbar = Kall.mean()
    per_scan = {}
    for scan, g in b.groupby("scan", sort=False):
        w = g.adc_count.values.astype(float)
        e = g.dose_mean.values * (g.dose_mean.values / g.n_fx.values + 2) / 4
        S = (np.clip(e, 1e-3, None) / 60) ** p["gamma"]
        S = S - np.average(S, weights=w)
        gd = np.exp(-g.dist_gtv_mean.values / 15) * p["b_dist"]
        gd = gd - np.average(gd, weights=w)
        sd2 = p["sig_bin"] ** 2 + g.adc_std.fillna(b.adc_std.median()).values ** 2 / (w / C.N_EFF)
        noise = np.sum(w * sd2 * nu / (nu - 2))
        K = C.K_np(np.array([g.t_mid.iloc[0]]), ktype, p)[0]
        A0 = p["A_pop"]
        Ea, Ea2 = A0 * m1 * K, A0 ** 2 * m2 * K ** 2
        SS, SG, GG = np.sum(w * S * S), np.sum(w * S * gd), np.sum(w * gd * gd)
        null = Ea2 * SS + 2 * Ea * SG + GG + noise
        # E[(a - c)^2] = Ea2 - 2 c Ea + c^2
        def sse(c):
            return (Ea2 - 2 * c * Ea + c ** 2) * SS + noise
        rows.append({"scan": scan, "null": null, "static": sse(A0 * m1 * Kbar), "kinetic": sse(A0 * m1 * K),
                     "oracle": noise})
        per_scan[scan] = (g.id.iloc[0], g.tp.iloc[0], K, SS, noise, Ea2 * SS + 2 * Ea * SG + GG + noise)
    r = pd.DataFrame(rows)
    out = {k: float(1 - r[k].sum() / r["null"].sum()) for k in ("static", "kinetic", "oracle")}
    out["K_over_scans_cv"] = float(Kall.std() / Kall.mean())
    # next-scan: for pair patients, E over z of A_i^2 (K_o - K_t)^2 SS
    ps = pd.DataFrame([(s, *v) for s, v in per_scan.items()], columns=["scan", "id", "tp", "K", "SS", "noise", "null"])
    npair = ps.groupby("id").size()
    ps = ps[ps.id.isin(npair[npair == 2].index)]
    A2 = p["A_pop"] ** 2 * m2
    st_sse, kin_sse, nul = 0.0, 0.0, 0.0
    for _, g in ps.groupby("id"):
        Kt = g.K.values
        for j in range(2):
            o = 1 - j
            st_sse += A2 * (Kt[o] - Kt[j]) ** 2 * g.SS.values[j] + g.noise.values[j]
            kin_sse += g.noise.values[j]
            nul += g.null.values[j]
    out["next_scan_static"] = float(1 - st_sse / nul)
    out["next_scan_kinetic_oracle"] = float(1 - kin_sse / nul)
    return out


def main():
    b = C.design()
    res = {}
    for name, (kt, p) in TRUTHS.items():
        res[name] = ceiling(b, kt, p)
        print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
    # age
    st = pd.read_csv(C.OUT / "design_scan_slopes.csv")
    p = st.groupby("id").apply(lambda g: pd.Series({"slope": np.average(g.slope, weights=1 / (g.se ** 2 + 35 ** 2)),
                                                    "age": g.age.iloc[0], "hypo": float(g.n_fx.iloc[0] <= 15),
                                                    "ps": g.who_ps.iloc[0], "t": g.t_mid.mean()}), include_groups=False).reset_index()
    conv = p[p.n_fx_dummy == 0] if "n_fx_dummy" in p else p[p.hypo == 0]
    res["age"] = {"spearman_slope_age_conv": list(map(float, stats.spearmanr(conv.slope, conv.age))),
                  "spearman_slope_age_all": list(map(float, stats.spearmanr(p.slope, p.age))),
                  "spearman_slope_age_hypo": list(map(float, stats.spearmanr(p[p.hypo == 1].slope, p[p.hypo == 1].age))),
                  "n_conv": len(conv)}
    for f in ("slope ~ hypo", "slope ~ age", "slope ~ hypo + age", "slope ~ hypo + age + ps + t"):
        m = smf.ols(f, p.dropna()).fit(cov_type="HC3")
        res["age"][f] = {k: [float(m.params[k]), float(m.bse[k]), float(m.pvalues[k])] for k in m.params.index if k != "Intercept"}
    json.dump(res, open(C.OUT / "ceiling.json", "w"), indent=1)
    print(json.dumps(res["age"], indent=1))
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for h, col, lab in ((0, "#0f7c86", "60/30 (and other)"), (1, "#c47a12", "40.05/15, 25/5")):
        q = p[p.hypo == h]
        ax.scatter(q.age, q.slope, s=14, color=col, label=lab)
    ax.axhline(0, color="grey", lw=.5); ax.set_xlabel("age (years)"); ax.set_ylabel("per-patient dose slope (ADC @60 Gy)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(C.OUT / "ceiling_age.png", dpi=130)


if __name__ == "__main__":
    main()
