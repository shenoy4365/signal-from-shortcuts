"""Write paper/numbers.tex: every number quoted in the paper, read from the result files.

Missing results become a red \\tbd{pending} so the draft always compiles.
Usage: python code/13_paper_numbers.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
macros = {}


def put(name, fn):
    try:
        macros[name] = fn()
    except Exception:
        macros[name] = r"\tbd{pending}"


def ci(v, fmt="{:.0f}"):
    return f"{fmt.format(v[0])} ({fmt.format(v[1])}\\text{{--}}{fmt.format(v[2])})"


def fitj(tag):
    return json.load(open(R / "aim1_kinetic" / f"fit_{tag}_ab2.0.json"))


def sens(tag):
    return json.load(open(R / "aim1_sensitivity" / f"sens_{tag}.json"))


def cv(tag):
    r = pd.read_csv(R / "aim1_model_comparison" / f"cv_{tag}.csv", keep_default_na=False, na_values=[""])
    null = r[r.model == "null"].set_index("fold").rmse
    r["r2"] = 1 - (r.rmse / r.fold.map(null)) ** 2
    return r.groupby("model").r2.agg(["mean", "std"]), r.groupby("model").lppd.sum(min_count=1)


def pct(x):
    return f"{100 * x:.0f}\\%"


t1 = pd.read_csv(R / "paper" / "table1_cohort.csv", index_col=0)
put("NdosePatients", lambda: str(t1.loc["patients"].iloc[0]))
put("NfuPatients", lambda: str(t1.loc["patients"].iloc[1]))
put("NfuScans", lambda: str(t1.loc["follow-up scans analyzed"].iloc[1]))
put("NadcPatients", lambda: str(t1.loc["patients"].iloc[2]))
put("NadcScans", lambda: str(t1.loc["follow-up scans analyzed"].iloc[2]))

for T, tis in (("GM", "gm"), ("WM", "wm")):
    for suffix, tag_s, sens_key in (("", "", "base"), ("Syn", "_syn", "syn")):
        tag = f"adc_notarget_{tis}_power{tag_s}"
        put(f"{T}{suffix}gamma", lambda tag=tag: ci([fitj(tag)["gamma"][k] for k in ("median", "q05", "q95")], "{:.2f}"))
        put(f"{T}{suffix}kon", lambda tag=tag: ci([fitj(tag)["kon"][k] for k in ("median", "q05", "q95")], "{:.3f}"))
        put(f"{T}{suffix}tauon", lambda tag=tag: f"{1 / fitj(tag)['kon']['median']:.0f}")
        put(f"{T}{suffix}P", lambda tag=tag: ci([fitj(tag)["P"][k] for k in ("median", "q05", "q95")], "{:.2f}"))
        put(f"{T}{suffix}sdA", lambda tag=tag: ci([fitj(tag)["sd_A"][k] for k in ("median", "q05", "q95")], "{:.2f}"))
        put(f"{T}{suffix}sdAfold", lambda tag=tag: f"{np.exp(fitj(tag)['sd_A']['median']):.1f}")
        put(f"{T}{suffix}rhat", lambda tag=tag: f"{max(d['r_hat'] for d in fitj(tag)['diagnostics'].values()):.3f}")
        put(f"{T}{suffix}effSixty", lambda T=T, tis=tis, k=sens_key: ci(sens(f"adc_{tis}_power")[k]["effect_60"]))
        put(f"{T}{suffix}effTen", lambda T=T, tis=tis, k=sens_key: ci(sens(f"adc_{tis}_power")[k]["effect_10"]))
    for suffix, tag in (("", f"adc_{tis}"), ("Syn", f"adc_{tis}_syn")):
        for m, M in (("power", "Power"), ("static", "Static"), ("linear", "Linear"), ("emax", "Emax"), ("binned", "Binned")):
            put(f"{T}{suffix}cv{M}", lambda tag=tag, m=m: f"{100 * cv(tag)[0].loc[m, 'mean']:.1f}\\%")
        put(f"{T}{suffix}cvRtwo", lambda tag=tag: f"{100 * cv(tag)[0].loc['power', 'mean']:.0f}\\%")
        put(f"{T}{suffix}lppdDiff", lambda tag=tag: f"{cv(tag)[1]['power'] - cv(tag)[1]['static']:+.1f}")

for k in ("csf6", "no_pd", "dist20", "ab3", "syn_csf6", "syn_no_pd"):
    name = "GMsens" + k.replace("_", "").replace("6", "six").replace("3", "three").replace("20", "twenty")
    put(name, lambda k=k: ci(sens("adc_gm_power")[k]["effect_60"]))
    put(name + "N", lambda k=k: str(sens("adc_gm_power")[k]["n_patients"]))

for tis, T in (("gm", "GM"), ("wm", "WM")):
    tag = f"logjac_notarget_{tis}_power_syn"
    put(f"LJ{T}Apop", lambda tag=tag: ci([100 * fitj(tag)["A_pop"][k] for k in ("median", "q05", "q95")], "{:.1f}"))
    put(f"LJ{T}gamma", lambda tag=tag: ci([fitj(tag)["gamma"][k] for k in ("median", "q05", "q95")], "{:.2f}"))
    tagf = f"flair_notarget_{tis}_power_syn"
    put(f"FL{T}Apop", lambda tagf=tagf: ci([fitj(tagf)["A_pop"][k] for k in ("median", "q05", "q95")], "{:.3f}"))
put("LJcvRtwo", lambda: f"{100 * cv('logjac_gm_syn')[0].loc['power', 'mean']:.0f}\\%")
put("LJcvStatic", lambda: f"{100 * cv('logjac_gm_syn')[0].loc['static', 'mean']:.0f}\\%")

def pred():
    j = json.load(open(R / "aim1_sensitivity" / "cv_adc_notarget_gm_power.json"))
    return j
put("PredRidge", lambda: f"{pred()['ridge_cv_r2']:.2f}")
put("PredRF", lambda: f"{pred()['rf_cv_r2']:.2f}")
put("PredPerm", lambda: f"{pred()['ridge_perm_p']:.2f}")
put("PredN", lambda: str(pred()["n"]))
NICE = {"gtv_ml_t0": "baseline GTV volume", "adc_normal_t0": "baseline normal-tissue ADC", "hypofx_40_15": "hypofractionated schedule", "who_ps": "WHO performance status", "field_3T": "3 T scanner"}
def best_pred():
    p = pd.read_csv(R / "aim1_sensitivity" / "predictors_adc_notarget_gm_power.csv").iloc[0]
    return f"{NICE.get(p.feature, p.feature)} ($\\rho={p.spearman_rho:+.2f}$, $q={p.q_bh:.2f}$)"
put("PredBest", best_pred)

def ab(tag):
    r = pd.read_csv(R / "aim1_alpha_beta" / f"profile_{tag}.csv")
    best = r.loc[r.llf.idxmax()]
    rng = r[r.llf >= best.llf - 1.92].ab
    return best, rng
put("ABallBest", lambda: f"{ab('hyp_new')[0].ab:g}")
put("ABnotargetRange", lambda: f"{ab('flair_notarget')[1].min():g}--{ab('flair_notarget')[1].max():g}")
put("ABadcRange", lambda: f"{ab('adc_notarget')[1].min():g}--{ab('adc_notarget')[1].max():g}")

# per-patient slope tests (16_patient_slopes.py) -> table3_slopes.tex and macros
try:
    ps = pd.read_csv(R / "aim1_sensitivity" / "patient_slopes_summary.csv")
    def fmtp(x):  # one style: 2 decimals >= 0.1, 2 significant digits >= 0.001, then a x 10^-b
        if pd.isna(x):
            return "--"
        if x >= 0.0995:
            return f"{x:.2f}"
        if x >= 0.001:
            return f"{x:.2g}"
        if x < 1e-4:
            return "$<10^{-4}$"
        m, e = f"{x:.0e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    fmts = lambda x: f"{x:.3g}" if abs(x) >= 1 else f"{x:.3f}"
    with open(ROOT / "paper" / "table3_slopes.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrr}\n\\toprule\nEndpoint, class, registration & Patients & Positive & Mean slope & Sign-flip $p$ & Holm $p$ & Sign test $p$ \\\\\n\\midrule\n")
        for _, r in ps.iterrows():
            f.write(f"{r.set.replace('|', '$|$').replace('excl. RANO-PD', 'excl. progression')} & {r.n_patients} & {r.n_positive} & {fmts(r.mean_slope)} & {fmtp(r.signflip_p)} & {fmtp(r.signflip_p_holm)} & {fmtp(r.sign_test_p)} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    def sl(name):
        r = ps[ps.set == name].iloc[0]
        pv = "p<10^{-4}" if r.signflip_p < 1e-4 else f"p={r.signflip_p:.2g}"
        return f"{r.n_positive} of {r.n_patients} patients positive, sign-flip ${pv}$"
    put("SlopeRigid", lambda: sl("ADC class P, rigid"))
    put("SlopeSyn", lambda: sl("ADC class P, SyN"))
    put("SlopeSynNoPD", lambda: sl("ADC class P, SyN, excl. RANO-PD"))
    put("SlopeFlairWM", lambda: sl("FLAIR class B, SyN"))
    put("SlopeLJWM", lambda: sl("log|J| class B, SyN"))
    put("SlopeLJGMNoPD", lambda: sl("log|J| class P, SyN, excl. RANO-PD"))
except Exception as e:
    print("slopes:", e)
put("ProtN", lambda: str(pd.read_csv(ROOT / "data" / "derived_proteas" / "scans.csv").id.nunique()))
put("ProtScans", lambda: str(len(pd.read_csv(ROOT / "data" / "derived_proteas" / "scans.csv"))))
put("ProtWeeks", lambda: (lambda s: f"{s.weeks_since_rt_end.min():.0f}--{s.weeks_since_rt_end.max():.0f}")(pd.read_csv(ROOT / "data" / "derived_proteas" / "scans.csv")))
put("ProtCvFlair", lambda: f"{100 * cv('flair_gm_proteas')[0].loc['power', 'mean']:.0f}\\%")
put("ProtCvLJ", lambda: f"{100 * cv('logjac_gm_proteas')[0].loc['power', 'mean']:.0f}\\%")
put("LJsensSyn", lambda: ci([100 * x for x in sens("logjac_gm_power")["syn"]["effect_60"]], "{:.1f}"))
put("LJsensNoPD", lambda: ci([100 * x for x in sens("logjac_gm_power")["syn_no_pd"]["effect_60"]], "{:.1f}"))
put("LJsensCSF", lambda: ci([100 * x for x in sens("logjac_gm_power")["syn_csf6"]["effect_60"]], "{:.1f}"))

# Appendix Table 9: posterior medians (90% CrI) of the power-law kinetic model
# (class-B fits omitted: there wm=1 everywhere, so A_pop and the class multiplier 1+b_wm are not separable)
cols = [("adc_notarget_gm_power", "ADC, class P (rigid)"), ("adc_notarget_gm_power_syn", "ADC, class P (SyN)")]
pars = [("A_pop", "$A_{\\text{pop}}$ (amplitude at 60 Gy, $K=1$)", "{:.3g}"), ("gamma", "$\\gamma$ (dose exponent)", "{:.2f}"),
        ("kon", "$k_{\\text{on}}$ (wk$^{-1}$)", "{:.3f}"), ("koff", "$k_{\\text{off}}$ (wk$^{-1}$)", "{:.3f}"),
        ("P", "$P$ (persistent fraction)", "{:.2f}"), ("sd_A", "$\\sigma_A$ (patient SD, log scale)", "{:.2f}"),
        ("b_dist", "$b_{\\text{dist}}$", "{:.3g}"), ("nu", "$\\nu$ (Student-$t$ df)", "{:.1f}")]
avail = []
for tag, lab in cols:
    try:
        avail.append((lab, fitj(tag)))
    except Exception:
        pass
if avail:
    with open(ROOT / "paper" / "table2_params.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(avail) + "}\n\\toprule\n")
        f.write("Parameter & " + " & ".join(l for l, _ in avail) + " \\\\\n\\midrule\n")
        for k, lab, fmt in pars:
            f.write(lab + " & " + " & ".join(
                (fmt.format(j[k]["median"]) + " (" + fmt.format(j[k]["q05"]) + ", " + fmt.format(j[k]["q95"]) + ")") if k in j else "--"
                for _, j in avail) + " \\\\\n")
        f.write("max $\\hat R$ & " + " & ".join(f"{max(d['r_hat'] for d in j['diagnostics'].values()):.3f}" for _, j in avail) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

out = ROOT / "paper" / "numbers.tex"
with open(out, "w") as f:
    f.write("% generated by code/13_paper_numbers.py -- do not edit by hand\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
pending = [k for k, v in macros.items() if "tbd" in v]
print(f"wrote {out}: {len(macros)} macros, {len(pending)} pending: {pending}")
