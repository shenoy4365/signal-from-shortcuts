"""Adversarial re-analysis of the model-free patient-slope test (primary result: GM-like ADC, SyN).

Re-implements code/16_patient_slopes.py (identical filters) with switchable analysis choices and
reports, for each variant, n positive / n, sign-test p, Wilcoxon p, one-sample t p, sign-flip
permutation p of the mean, and a patient bootstrap CI of the median slope.
Analysis choices varied (a "multiverse"):
  exponent gamma in (EQD2/60)^gamma : 0.3, 0.6 (paper), 0.68 (SyN posterior), 1.0 (linear)
  rank-based: per-scan Spearman rho of bin mean vs EQD2 (raw, and partial on exp(-d/15))
  distance adjustment: exp(-d/15) (paper) / none / distance-band dummies
  bin weights: voxel count (paper) / equal
  patient aggregation: voxel-weighted mean of scan slopes (paper) / equal / first scan only / last scan only
  min distance to GTV: 10 (paper), 20, 30 mm ; RANO-PD scans in / out
Also: leave-one-patient-out influence on the Wilcoxon p; "fragility" = how many of the most
positive patients must be removed for p > 0.05; test-retest correlation of scan slopes (t1 vs t2)
within patients (is "sensitivity" a stable patient trait?); multiplicity across the 8 endpoint x
tissue tests of Table 2 (conventional slopes).
Output: results/investigations/stats/slopes_*.csv, slopes_summary.json, fig_slopes_*.png
"""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon, ttest_1samp, spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
PD = "Progressive Disease (PD)"


def load(outcome="adc", tissue=(2,), der="derived_syn", min_dist=10.0, no_pd=False):
    b = pd.read_parquet(ROOT / "data" / der / "bins.parquet")
    b = b[b.tissue0.isin(tissue) & (b.dist_gtv_mean >= min_dist) & (b[f"{outcome}_count"] >= 30)
          & (b.dose_mean < 0.85 * b.dose_presc)].copy()
    if no_pd:
        b = b[b.rano_t0_to_tk != PD]
    b["eqd2"] = b.dose_mean * (b.dose_mean / b.n_fx + 2) / 4
    return b


def scan_stat(g, outcome, gamma=0.6, dist="exp15", weight="count", rank=None):
    """Dose statistic for one scan."""
    y = g[f"{outcome}_mean"].values
    e = np.clip(g.eqd2.values, 0, None)
    if rank == "spearman":
        return spearmanr(e, y)[0]
    if dist == "exp15":
        Z = np.exp(-g.dist_gtv_mean.values / 15)[:, None]
    elif dist == "bands":
        Z = pd.get_dummies(g.dist_bin).values.astype(float)[:, 1:]
    else:
        Z = np.zeros((len(g), 0))
    if rank == "partial_spearman":   # rank both, residualise on distance, correlate
        from scipy.stats import rankdata
        ry, re_ = rankdata(y), rankdata(e)
        X = np.column_stack([np.ones(len(g)), Z])
        r1 = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
        r2 = re_ - X @ np.linalg.lstsq(X, re_, rcond=None)[0]
        return np.corrcoef(r1, r2)[0, 1] if r1.std() > 0 and r2.std() > 0 else np.nan
    X = np.column_stack([np.ones(len(g)), (e / 60) ** gamma, Z])
    w = np.sqrt(g[f"{outcome}_count"].values.astype(float)) if weight == "count" else np.ones(len(g))
    return np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0][1]


def patient_slopes(b, outcome="adc", agg="count", **kw):
    rows = []
    for (pid, tp), g in b.groupby(["id", "tp"]):
        if len(g) < 6:
            continue
        rows.append({"id": pid, "tp": tp, "s": scan_stat(g, outcome, **kw), "n": g[f"{outcome}_count"].sum(),
                     "weeks": g.weeks_since_rt_end.iloc[0]})
    s = pd.DataFrame(rows).dropna()
    if agg == "count":
        f = lambda h: np.average(h.s, weights=h.n)
    elif agg == "equal":
        f = lambda h: h.s.mean()
    elif agg == "first":
        f = lambda h: h.sort_values("tp").s.iloc[0]
    elif agg == "last":
        f = lambda h: h.sort_values("tp").s.iloc[-1]
    return s, s.groupby("id").apply(f, include_groups=False).rename("slope")


def tests(x, rng=np.random.default_rng(0), nperm=20000, nboot=4000):
    x = np.asarray(x)
    pos = int((x > 0).sum())
    flips = rng.choice([-1, 1], size=(nperm, len(x)))
    pm = (1 + np.sum(np.abs((flips * x).mean(1)) >= abs(x.mean()))) / (1 + nperm)
    bs = np.median(rng.choice(x, size=(nboot, len(x))), axis=1)
    return {"n": len(x), "n_pos": pos, "sign_p": binomtest(pos, len(x)).pvalue, "wilcoxon_p": wilcoxon(x).pvalue,
            "t_p": ttest_1samp(x, 0).pvalue, "signflip_mean_p": pm, "median": float(np.median(x)),
            "median_ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], "mean": float(x.mean())}


def main():
    res = {}
    # ---------------- 1. multiverse for the primary endpoint ----------------
    rows = []
    cache = {}
    for der, min_dist, no_pd in itertools.product(["derived_syn", "derived"], [10.0, 20.0, 30.0], [False, True]):
        cache[(der, min_dist, no_pd)] = load(der=der, min_dist=min_dist, no_pd=no_pd)
    specs = []
    for gamma in (0.3, 0.6, 0.68, 1.0):
        specs.append(dict(gamma=gamma))
    specs += [dict(rank="spearman"), dict(rank="partial_spearman")]
    for (der, md, npd), b in cache.items():
        for sp in specs:
            for dist_ in ("exp15", "none", "bands"):
                if sp.get("rank") == "spearman" and dist_ != "exp15":
                    continue
                for weight in ("count", "equal"):
                    if sp.get("rank") and weight == "equal":
                        continue
                    for agg in ("count", "equal", "first", "last"):
                        _, p = patient_slopes(b, gamma=sp.get("gamma", 0.6), rank=sp.get("rank"), dist=dist_,
                                              weight=weight, agg=agg)
                        t = tests(p.values, nperm=2000, nboot=200)
                        rows.append({"registration": "SyN" if "syn" in der else "rigid", "min_dist": md, "excl_pd": npd,
                                     "stat": sp.get("rank") or f"gamma={sp['gamma']}", "dist_adj": dist_,
                                     "bin_weight": weight, "patient_agg": agg,
                                     **{k: v for k, v in t.items() if k != "median_ci95"}})
    mv = pd.DataFrame(rows)
    mv.to_csv(OUT / "slopes_multiverse.csv", index=False)
    syn = mv[mv.registration == "SyN"]
    res["multiverse"] = {
        "n_specs_syn": len(syn),
        "frac_wilcoxon_lt_0.05_syn": float((syn.wilcoxon_p < 0.05).mean()),
        "frac_sign_lt_0.05_syn": float((syn.sign_p < 0.05).mean()),
        "frac_median_pos_syn": float((syn["median"] > 0).mean()),
        "wilcoxon_p_quantiles_syn": syn.wilcoxon_p.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_dict(),
        "n_pos_range_syn": [int(syn.n_pos.min()), int(syn.n_pos.max())],
        "by_factor_frac_sig": {c: syn.groupby(c).wilcoxon_p.apply(lambda v: float((v < 0.05).mean())).to_dict()
                               for c in ("min_dist", "excl_pd", "stat", "dist_adj", "bin_weight", "patient_agg")},
        "frac_wilcoxon_lt_0.05_rigid": float((mv[mv.registration == "rigid"].wilcoxon_p < 0.05).mean()),
    }
    # the paper's exact spec and the requested variants
    prim = syn[(syn.min_dist == 10) & (~syn.excl_pd) & (syn.dist_adj == "exp15") & (syn.bin_weight == "count")
               & (syn.patient_agg == "count")]
    prim.to_csv(OUT / "slopes_primary_variants.csv", index=False)
    print(prim[["stat", "n", "n_pos", "sign_p", "wilcoxon_p", "t_p", "signflip_mean_p", "median"]].to_string(index=False))

    # ---------------- 2. primary spec in detail ----------------
    b = cache[("derived_syn", 10.0, False)]
    scans, p = patient_slopes(b)
    t = tests(p.values)
    res["primary"] = t
    # LOO influence and fragility
    loo = [wilcoxon(p.drop(i).values).pvalue for i in p.index]
    res["loo_wilcoxon_p"] = {"min": float(np.min(loo)), "max": float(np.max(loo)),
                             "most_influential_id": int(p.index[int(np.argmax(loo))])}
    order = p.sort_values(ascending=False)
    k = 0
    while wilcoxon(order.iloc[k:].values).pvalue < 0.05:
        k += 1
    res["fragility_remove_top_k_for_p_gt_0.05"] = k
    # same for the sign test: how many negatives would need to flip / positives to add
    # test-retest
    w = scans.pivot(index="id", columns="tp", values="s").dropna()
    r_p, p_p = pearsonr(w.t1, w.t2)
    r_s, p_s = spearmanr(w.t1, w.t2)
    res["test_retest_scan_slopes"] = {"n_patients_two_scans": len(w), "pearson": r_p, "pearson_p": p_p,
                                      "spearman": r_s, "spearman_p": p_s,
                                      "same_sign_frac": float((np.sign(w.t1) == np.sign(w.t2)).mean())}
    # variance decomposition of scan slopes: between-patient vs within-patient (one-way RE, method of moments)
    g = scans.groupby("id").s
    ni = g.size()
    msw = ((scans.s - g.transform("mean")) ** 2).sum() / (len(scans) - len(ni))
    msb = (ni * (g.mean() - scans.s.mean()) ** 2).sum() / (len(ni) - 1)
    n0 = (len(scans) - (ni ** 2).sum() / len(scans)) / (len(ni) - 1)
    s2b = max((msb - msw) / n0, 0.0)
    res["icc_scan_slopes"] = {"icc": s2b / (s2b + msw), "sd_between": float(np.sqrt(s2b)), "sd_within": float(np.sqrt(msw))}
    # rigid test-retest for comparison
    sr, _ = patient_slopes(cache[("derived", 10.0, False)])
    wr = sr.pivot(index="id", columns="tp", values="s").dropna()
    res["test_retest_rigid"] = {"n": len(wr), "pearson": pearsonr(wr.t1, wr.t2)[0], "spearman": spearmanr(wr.t1, wr.t2)[0],
                                "spearman_p": spearmanr(wr.t1, wr.t2)[1]}
    scans.to_csv(OUT / "slopes_primary_scans.csv", index=False)

    # ---------------- 3. multiplicity across Table 2 endpoints ----------------
    summ = pd.read_csv(ROOT / "results" / "aim1_sensitivity" / "patient_slopes_summary.csv")
    fam = summ[~summ.set.str.contains("excl")].copy()
    for name, sub in (("all8", fam), ("syn6", fam[~fam.set.str.contains("rigid")])):
        pv = sub.wilcoxon_p.values
        m = len(pv)
        o = np.argsort(pv)
        holm = np.empty(m)
        holm[o] = np.minimum(1, np.maximum.accumulate(pv[o] * (m - np.arange(m))))
        bh = np.empty(m)
        bh[o] = np.minimum(1, np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1])
        sub = sub.assign(holm=holm, bh=bh, bonferroni=np.minimum(1, pv * m))
        sub.to_csv(OUT / f"slopes_multiplicity_{name}.csv", index=False)
        res[f"multiplicity_{name}"] = sub.set_index("set")[["wilcoxon_p", "holm", "bh", "bonferroni"]].round(5).to_dict("index")
    json.dump(res, open(OUT / "slopes_summary.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    srt = p.sort_values()
    ax[0].bar(range(len(srt)), srt.values, color=np.where(srt.values > 0, "#0f7c86", "#c47a12"))
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(title=f"Primary per-patient slopes (SyN GM ADC), {t['n_pos']}/{t['n']} > 0", ylabel="slope (x1e-6 mm2/s at 60 Gy)",
              xlabel="patient (sorted)")
    ax[1].scatter(w.t1, w.t2, s=14, color="#0f7c86")
    ax[1].axhline(0, color="grey", lw=0.5); ax[1].axvline(0, color="grey", lw=0.5)
    ax[1].set(title=f"Test-retest: scan slope t1 vs t2 (n={len(w)}, rho={r_s:.2f})", xlabel="slope at t1", ylabel="slope at t2")
    ax[2].hist(np.log10(syn.wilcoxon_p), bins=30, color="#0f7c86")
    ax[2].axvline(np.log10(0.05), color="r", lw=1)
    ax[2].set(title=f"Multiverse (SyN, {len(syn)} specs): Wilcoxon p", xlabel="log10 p")
    fig.tight_layout()
    fig.savefig(OUT / "fig_slopes_primary.png", dpi=130)


if __name__ == "__main__":
    main()
