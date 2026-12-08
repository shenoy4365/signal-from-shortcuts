"""Mirror investigation step 3: patient-level tests, subsets, power, figure.

Reads results/investigations/mirror/scan_slopes.csv (inv_mirror_02_pairs.py). Per configuration and
subset: per-patient pair-weighted mean of scan slopes; sign-flip permutation test of the mean
(200k flips), one-sample t, Wilcoxon, sign test, patient-bootstrap CI of the mean.
Subsets: all scans; excluding RANO progressive-disease scans; 60 Gy/30 fx; 40.05 Gy/15 fx.
Power: patient slopes are centred to mean 0 (null) and the per-patient injected increment
(slope with +50*(EQD2/60)^0.6 injected minus raw slope) is added; 2000 patient-bootstrap samples of
n = 60 give the detection rate at two-sided alpha = 0.05 (t-test and Wilcoxon). Minimum detectable
effect (80 % power, t approximation) = 2.80 x SE of the patient mean.
Output: summary.csv, power.csv, patient_slopes.csv, fig_mirror.png
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ML", ROOT / "code" / "inv_mirror_lib.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

SUBSETS = {
    "all": lambda s: s,
    "excl_PD": lambda s: s[s.rano != "Progressive Disease (PD)"],
    "60Gy/30": lambda s: s[(s.presc == 60) & (s.n_fx == 30)],
    "40.05Gy/15": lambda s: s[(s.presc == 40.05) & (s.n_fx == 15)],
}


def main():
    s = pd.read_csv(L.RES / "scan_slopes.csv")
    s = s[s.config != "GM_pairstats"]
    out, pats = [], []
    for (mode, cfg), g in s.groupby(["mode", "config"]):
        for sub, f in SUBSETS.items():
            if sub != "all" and not (cfg in ("headline", "GM_p06", "GM_lin", "PAR_p06", "PAR_lin", "GM_p06_inj", "GM_p06_csf6")):
                continue
            h = f(g)
            if len(h) == 0:
                continue
            r = L.patient_test(h, cfg)
            r.update({"mode": mode, "subset": sub})
            out.append(r)
            if sub == "all":
                pats.append(L.patient_means(h).rename("slope").reset_index().assign(mode=mode, config=cfg))
    S = pd.DataFrame(out)
    cols = ["mode", "set", "subset", "n_patients", "n_scans", "n_positive", "mean_slope", "mean_ci_lo", "mean_ci_hi",
            "se_mean", "median_slope", "signflip_p", "t_p", "wilcoxon_p", "sign_test_p", "n_pairs"]
    S = S[cols].sort_values(["mode", "subset", "set"])
    S.to_csv(L.RES / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(L.fmt(S))
    Pt = pd.concat(pats)
    Pt.to_csv(L.RES / "patient_slopes.csv", index=False)

    # power
    rng = np.random.default_rng(1)
    prow = []
    for mode in ("syn", "rigid"):
        for raw, inj in (("GM_p06", "GM_p06_inj"), ("GM_lin", "GM_lin_inj"), ("PAR_p06", "PAR_p06_inj")):
            a = Pt[(Pt["mode"] == mode) & (Pt.config == raw)].set_index("id").slope
            b = Pt[(Pt["mode"] == mode) & (Pt.config == inj)].set_index("id").slope
            j = a.index.intersection(b.index)
            a, b = a[j].values, b[j].values
            inc = b - a
            x0 = a - a.mean()
            pt = pw = 0
            B = 2000
            curve = {}
            for delta in (25.0, 50.0, 78.0, 100.0):
                ct = cw = 0
                for _ in range(B):
                    k = rng.integers(0, len(a), len(a))
                    y = x0[k] + inc[k] * delta / 50.0
                    ct += ttest_1samp(y, 0).pvalue < 0.05
                    cw += wilcoxon(y).pvalue < 0.05
                curve[f"power_t_{delta:g}"] = ct / B
                curve[f"power_wilcoxon_{delta:g}"] = cw / B
            pt, pw = curve["power_t_50"] * B, curve["power_wilcoxon_50"] * B
            se = a.std(ddof=1) / np.sqrt(len(a))
            prow.append({"mode": mode, "config": raw, "n_patients": len(a), "injected": 50.0,
                         "recovery_median": float(np.median(inc / 50)), "recovery_mean": float(np.mean(inc / 50)),
                         "inj_test_mean": float(b.mean()), "inj_signflip_p": L.signflip_p(b),
                         "inj_wilcoxon_p": float(wilcoxon(b).pvalue), "inj_n_pos": int((b > 0).sum()),
                         "power_t_null_centred": pt / B, "power_wilcoxon_null_centred": pw / B,
                         "se_mean": float(se), "MDE80_t": float(2.80 * se),
                         "sd_patient_slopes": float(a.std(ddof=1)), **curve})
    Pw = pd.DataFrame(prow)
    Pw.to_csv(L.RES / "power.csv", index=False)
    print()
    print(L.fmt(Pw))
    # paired comparison: headline voxel slope vs homologous-pair slope, same patients
    crow = []
    for mode in ("syn", "rigid"):
        for hl, pc in (("headline", "GM_p06"), ("headline", "GM_p06_csf6"), ("headline_d20", "GM_p06_d20")):
            a = Pt[(Pt["mode"] == mode) & (Pt.config == hl)].set_index("id").slope
            b = Pt[(Pt["mode"] == mode) & (Pt.config == pc)].set_index("id").slope
            j = a.index.intersection(b.index)
            d = (a[j] - b[j]).values
            crow.append({"mode": mode, "headline": hl, "pairs": pc, "n": len(j), "headline_mean": float(a[j].mean()),
                         "pairs_mean": float(b[j].mean()), "diff_mean": float(d.mean()),
                         "diff_se": float(d.std(ddof=1) / np.sqrt(len(d))), "diff_signflip_p": L.signflip_p(d),
                         "corr_patient_slopes": float(np.corrcoef(a[j], b[j])[0, 1])})
    C = pd.DataFrame(crow)
    C.to_csv(L.RES / "headline_vs_pairs.csv", index=False)
    print()
    print(L.fmt(C))
    # intercepts (hemisphere offset in the ipsi-oriented fit; high-dose-side offset in the primary)
    sc = pd.read_csv(L.RES / "scan_slopes.csv")
    irow = []
    for (mode, cfg), g in sc[sc.config.isin(["GM_p06", "GM_p06_ipsi", "PAR_p06"])].groupby(["mode", "config"]):
        p = g.groupby("id").apply(lambda h: np.average(h.intercept, weights=h.n), include_groups=False)
        irow.append({"mode": mode, "config": cfg, "n": len(p), "mean_intercept": float(p.mean()),
                     "se": float(p.std(ddof=1) / np.sqrt(len(p))), "signflip_p": L.signflip_p(p.values)})
    I = pd.DataFrame(irow)
    I.to_csv(L.RES / "intercepts.csv", index=False)
    print()
    print(L.fmt(I))
    # pair statistics (dose contrast available)
    ps = sc[(sc.config == "GM_pairstats")].groupby("mode")[["n", "n_x_analysed", "frac_dEQD2_gt10", "frac_dEQD2_gt20", "dEQD2_p95"]].median()
    ps.to_csv(L.RES / "pairstats_median.csv")
    print()
    print(ps)
    figure(Pt)


def figure(Pt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = pd.read_csv(L.RES / "pair_bins.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    cfgs = [("headline", "headline voxel slope"), ("GM_p06", "mirror pairs"), ("GM_p06_dist", "pairs + dist term"),
            ("GM_p06_csf6", "pairs, CSF>=6 mm"), ("GM_p06_placebo", "cross-patient placebo"), ("GM_p06_inj", "pairs + injected 50")]
    for i, (c, lab) in enumerate(cfgs):
        y = Pt[(Pt["mode"] == "syn") & (Pt.config == c)].slope.values
        ax[0].scatter(np.full(len(y), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(y)), y, s=9, alpha=0.6, color="#4a6fa5")
        m = y.mean()
        se = y.std(ddof=1) / np.sqrt(len(y))
        ax[0].errorbar(i + 0.3, m, yerr=1.96 * se, fmt="o", color="#c0392b", capsize=3)
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].axhline(50, color="gray", lw=0.7, ls="--")
    ax[0].set_xticks(range(len(cfgs)))
    ax[0].set_xticklabels([l for _, l in cfgs], rotation=25, ha="right", fontsize=8)
    ax[0].set_ylabel("per-patient slope (x1e-6 mm2/s per unit (EQD2/60)^0.6)")
    ax[0].set_ylim(-1200, 1200)
    ax[0].set_title("GM-like ADC, SyN: patient slopes (red: mean +/- 1.96 SE)", fontsize=9)
    g = b[(b["mode"] == "syn") & (b.tissue == "GM")]
    pm = g.groupby(["id", "dEQD2_band"]).apply(lambda h: np.average(h.dADC_mean, weights=h.n), include_groups=False).rename("d").reset_index()
    t = pm.groupby("dEQD2_band").d.agg(["mean", "std", "size"])
    t = t[t["size"] >= 10]
    ax[1].errorbar(t.index + 2.5, t["mean"], yerr=1.96 * t["std"] / np.sqrt(t["size"]), fmt="o-", color="#4a6fa5")
    for x, n in zip(t.index, t["size"]):
        ax[1].text(x + 2.5, ax[1].get_ylim()[0], f"{n}", fontsize=7, ha="center", va="bottom")
    ax[1].axhline(0, color="k", lw=0.7)
    ax[1].set_xlabel("|EQD2(x) - EQD2(M(x))| band (Gy)")
    ax[1].set_ylabel("mean dADC change, higher- minus lower-dose voxel")
    ax[1].set_title("Homologous pairs: dADC vs dose contrast (mean over patients, n per band)", fontsize=9)
    fig.tight_layout()
    fig.savefig(L.RES / "fig_mirror.png", dpi=110)


if __name__ == "__main__":
    main()
