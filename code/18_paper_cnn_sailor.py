"""Paper numbers and figure for the CNN shortcut experiment and the SAILOR confirmatory test.

Reads cnn_shortcut/results/scan_metrics.csv (from cnn_shortcut/evaluate.py) and the SAILOR cohort-level summaries
(summary, power, afterpd_22_summary, posthoc, posthoc_power .csv and posthoc_timing.txt, from sailor_07/08/09), and writes
  paper/numbers_ext.tex          one macro per quoted number (missing inputs become a red \\tbd{pending})
  paper/figures/fig5_cnn_sailor.pdf
CNN per-patient values use the same aggregation as evaluate.py (voxel-weighted mean over a patient's scans); means are
tested with a two-sided sign-flip test (20,000 flips, seed 0) and given patient-bootstrap 95% CIs (5,000 resamples,
seed 0). SAILOR statistics are taken as written by the pre-registered script.

SAILOR is under a data-use agreement, so results/sailor/ is never released. The paper's SAILOR numbers always come
from results/sailor_aggregate/: the cohort-level summary files listed above (no patient-level rows) of the
preregistered confirmatory run, which is released. If results/sailor/ is present and the aggregate does not exist
yet, the script creates it. If both exist (a later rerun with SAILOR access), the rerun's aggregate goes to
results/sailor/rerun_aggregate/ with a side-by-side comparison (rerun_vs_released.csv), and the paper is unchanged.
Usage: python code/18_paper_cnn_sailor.py [--refresh-aggregate]   # the flag replaces the released aggregate
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT / "cnn_shortcut" / "results"
SR = ROOT / "results" / "sailor"
AGG = ROOT / "results" / "sailor_aggregate"
AGG_FILES = ["summary.csv", "power.csv", "afterpd_22_summary.csv", "posthoc.csv", "posthoc_power.csv",
             "posthoc_timing.txt"]


def build_aggregate(dst):
    """Write the cohort-level SAILOR summaries (no patient-level data) from results/sailor to dst."""
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    for _f in AGG_FILES:
        shutil.copy(SR / _f, dst / _f)
    (dst / "n_scans.txt").write_text(f"{len(pd.read_csv(SR / 'scans.csv'))}\n")
    import glob
    import json
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    import sailor_lib as SL
    ses = pd.read_csv(ROOT / "data" / "derived_sailor" / "sessions.csv")
    pat, qc, scans = (pd.read_csv(SR / f) for f in ("patients.csv", "qc.csv", "scans.csv"))
    # sessions per patient = pre-op + post-op + the time points during and after chemoradiotherapy
    nses = ses.groupby("sub").size()
    # DTI sessions in the follow-up window that the MNI-session requirement (Amendment 2) removed
    b = ses[ses.role == "baseline"].set_index("sub").day
    c = ses[ses.dti.notna() & ses.has_bval & ses.mni_ses.isna() & ses["sub"].isin(b.index)].copy()
    c["ds"] = c.day.values - b.loc[c["sub"]].values
    n_nomni = int(((c.ds > 0) & (c.ds <= SL.MAX_WEEKS * 7)).sum())
    # patient whose prescription fell outside the 5% band (audit deviation 3)
    odd = pat[~pat.n_fx.isin([15, 30])]
    # DTI repetition time before / after the scanner software upgrade, and patients whose scans span it
    def tr(sub, s_):
        v = {round(json.load(open(j))["RepetitionTime"], 2)
             for j in glob.glob(str(SL.RAW / sub / s_ / "dwi" / "*dti*.json"))}
        assert len(v) == 1, (sub, s_, v)
        return v.pop()
    base = ses[ses.role == "baseline"].set_index("sub").ses
    trs = {sub: (tr(sub, base[sub]), [tr(sub, x) for x in g.ses]) for sub, g in scans.groupby("sub")}
    allv = pd.Series([v for b0, f in trs.values() for v in [b0] + f])
    split = (allv.min() + allv.max()) / 2
    cross = sum(b0 > split and min(f) < split for b0, f in trs.values())
    facts = {"n_patients_total": ses["sub"].nunique(), "timepoints_min": int(nses.min() - 2),
             "timepoints_max": int(nses.max() - 2), "n_dti_no_mni": n_nomni, "n_odd_presc": len(odd),
             "odd_presc_gy": round(float(odd.presc.iloc[0]), 1), "odd_n_fx": int(odd.n_fx.iloc[0]),
             "tr_pre": float(allv[allv > split].mode().iloc[0]), "tr_post": float(allv[allv < split].mode().iloc[0]),
             "n_cross_upgrade": int(cross), "n_qc_review": int(qc.flag.fillna("").str.contains("review:").sum())}
    pd.Series(facts).to_csv(dst / "facts.csv", header=["value"], index_label="fact")


# The released aggregate is the preregistered confirmatory run (2026-11-27), whose QC review was done by eye.
# A later local rerun (e.g. code/reproduce_all.sh with SAILOR access) does not replace it: its aggregate is
# written to results/sailor/rerun_aggregate/ (DUA-protected, never released) and compared with the released one.
if (SR / "summary.csv").exists():
    if "--refresh-aggregate" in sys.argv or not (AGG / "summary.csv").exists():
        build_aggregate(AGG)
    else:
        RA = SR / "rerun_aggregate"
        build_aggregate(RA)
        a, b = (pd.read_csv(d / "summary.csv").set_index("set") for d in (AGG, RA))
        cmp = a[["n_patients", "n_positive", "mean", "signflip_p"]].join(
            b[["n_patients", "n_positive", "mean", "signflip_p"]], rsuffix="_rerun")
        cmp.to_csv(RA / "rerun_vs_released.csv")
        print("SAILOR rerun vs the released confirmatory run (the paper reports the released run):")
        print(cmp.round(4).to_string())
SR = AGG                                            # everything below reads the cohort-level aggregate only
OUT, FIG = ROOT / "paper" / "numbers_ext.tex", ROOT / "paper" / "figures"
K_INJ = 0.05
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#7a5cc7"
INK, MUTED, GRID = "#0b0b0b", "#8a8984", "#e6e5e0"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
macros = {}


def put(name, fn):
    try:
        macros[name] = fn()
    except Exception as e:  # noqa: BLE001
        print(f"  {name}: pending ({e})")
        macros[name] = r"\tbd{pending}"


def signflip(x, n=20000, seed=0):
    x = np.asarray(x)
    null = np.abs((np.random.default_rng(seed).choice([-1, 1], (n, len(x))) * x).mean(1))
    return (1 + (null >= abs(x.mean())).sum()) / (n + 1)


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def fp(p):
    if p < 1e-4:
        return r"p<10^{-4}"
    if p < 0.001:
        m, e = f"{p:.0e}".split("e")
        return rf"p={m}\times10^{{{int(e)}}}"
    if p > 0.99:
        return "p>0.99"
    return f"p={p:.2g}" if p < 0.1 else f"p={p:.2f}"


def s(v, d=3):
    return "0." + "0" * d if abs(v) < 0.5 * 10 ** -d else f"{v:+.{d}f}"


# ---------------------------------------------------------------- CNN
def cnn_patients():
    M = pd.read_csv(CNN / "scan_metrics.csv")
    cols = [c for c in M if c.startswith(("slope_", "r_"))]
    out = {}
    for (k, t), g in M.groupby(["inject", "tissue"]):
        out[(k, t)] = g.groupby("id").apply(
            lambda h: pd.Series({c: np.average(h[c].dropna(), weights=h.n[h[c].notna()]) if h[c].notna().any()
                                 else np.nan for c in cols}), include_groups=False)
    return M, out


def stat(pp, col):
    v = pp[col].dropna().values
    lo, hi = boot_ci(v)
    return v.mean(), lo, hi, signflip(v), v


M, PP = cnn_patients()
# Headline tissue: baseline classes P and B, the paper's analysis tissue ("pb"). "all" adds the FLAIR-hyperintense
# class 4, which the network was also trained on; it and class 4 alone are reported as sensitivity analyses.
A0, A1 = PP[(0.0, "pb")], PP[(K_INJ, "pb")]
B0, B1 = PP[(0.0, "all")], PP[(K_INJ, "all")]
put("CnnN", lambda: str(A0.shape[0]))
put("CnnScans", lambda: str(M[(M.inject == 0) & (M.tissue == "pb")].shape[0]))
put("CnnFracFour", lambda: (lambda g: f"{100 * (1 - g.n.sum() / M[(M.inject == 0) & (M.tissue == 'all')].n.sum()):.0f}\\%")(
    M[(M.inject == 0) & (M.tissue == "pb")]))


def ci_txt(col, pp, d=3, with_p=True):
    m, lo, hi, p, _ = stat(pp, col)
    t = f"${s(m, d)}$ (95\\% CI ${s(lo, d)}$ to ${s(hi, d)}$"
    return t + (f", ${fp(p)}$)" if with_p else ")")


for name, col, d in [("Obs", "slope_observed", 3), ("PredAnat", "slope_pred_anat", 3), ("PredDose", "slope_pred_dose", 3),
                     ("PredBorrow", "slope_pred_borrow", 3), ("Resid", "slope_resid_anat", 3),
                     ("AttrDose", "slope_attr_dose", 4), ("AttrBorrow", "slope_attr_borrow", 4)]:
    put(f"Cnn{name}", lambda col=col, d=d: ci_txt(col, A0, d))
    put(f"Cnn{name}Inj", lambda col=col, d=d: ci_txt(col, A1, d))
for tn, tag in (("pb_near_csf", "Near"), ("pb_parenchyma", "Par")):
    put(f"CnnObs{tag}", lambda tn=tn: ci_txt("slope_observed", PP[(0.0, tn)]))
    put(f"CnnPredAnat{tag}", lambda tn=tn: ci_txt("slope_pred_anat", PP[(0.0, tn)]))
    put(f"CnnResid{tag}", lambda tn=tn: ci_txt("slope_resid_anat", PP[(0.0, tn)]))
    put(f"CnnResid{tag}Inj", lambda tn=tn: ci_txt("slope_resid_anat", PP[(K_INJ, tn)]))
# sensitivity: all analysis voxels including class 4, and class 4 alone
put("CnnObsAll", lambda: ci_txt("slope_observed", B0))
put("CnnPredAnatAll", lambda: ci_txt("slope_pred_anat", B0))
put("CnnResidAll", lambda: ci_txt("slope_resid_anat", B0))
put("CnnResidAllInj", lambda: ci_txt("slope_resid_anat", B1))
put("CnnResidFour", lambda: ci_txt("slope_resid_anat", PP[(0.0, "class4")]))


def recovery(col):                                  # paired per-patient shift / injected size, with bootstrap CI
    d = ((A1[col] - A0[col]) / K_INJ).dropna().values
    return d.mean(), *boot_ci(d)


put("CnnRecov", lambda: f"{100 * recovery('slope_resid_anat')[0]:.0f}\\%")
put("CnnRecovCI", lambda: (lambda r: f"{100 * r[0]:.0f}\\% (95\\% CI {100 * r[1]:.0f} to {100 * r[2]:.0f}\\%)")(recovery("slope_resid_anat")))
put("CnnAbsorb", lambda: f"{100 * recovery('slope_pred_anat')[0]:.0f}\\%")
put("CnnAttrShift", lambda: f"${s(K_INJ * recovery('slope_attr_dose')[0])}$")
put("CnnAttrRecov", lambda: f"{100 * recovery('slope_attr_dose')[0]:.0f}\\%")
put("CnnBound", lambda: (lambda hi, r: f"{hi / r[0]:.3f}")(boot_ci(A0.slope_resid_anat.dropna().values)[1], recovery("slope_resid_anat")))
put("CnnBoundLo", lambda: (lambda lo, r: f"${lo / r[0]:+.3f}$".replace("-", "-"))(boot_ci(A0.slope_resid_anat.dropna().values)[0], recovery("slope_resid_anat")))
put("CnnBoundHi", lambda: (lambda hi, r: f"{hi / r[1]:.3f}")(boot_ci(A0.slope_resid_anat.dropna().values)[1], recovery("slope_resid_anat")))
for mdl in ("anat", "dose", "borrow"):
    put(f"CnnR{mdl.capitalize()}", lambda mdl=mdl: f"{A0[f'r_{mdl}'].mean():.3f}")
put("CnnRdiff", lambda: (lambda d: f"${s(d.mean(), 4)}$ (${fp(signflip(d.values))}$)")((A0.r_dose - A0.r_anat).dropna()))
put("CnnRdiffInj", lambda: (lambda d: f"${s(d.mean(), 4)}$ (${fp(signflip(d.values))}$)")((A1.r_dose - A1.r_anat).dropna()))
put("CnnRdiffBorrow", lambda: (lambda d: f"${s(d.mean(), 4)}$ (${fp(signflip(d.values))}$)")((A0.r_dose - A0.r_borrow).dropna()))


# ---------------------------------------------------------------- SAILOR
def srow(name):
    return pd.read_csv(SR / "summary.csv").set_index("set").loc[name]


def s_txt(name, d=3, n=False):
    r = srow(name)
    t = f"${s(r['mean'], d)}$ (95\\% CI ${s(r.ci_lo, d)}$ to ${s(r.ci_hi, d)}$, ${fp(r.signflip_p)}$"
    return t + (f"; {int(r.n_positive)} of {int(r.n_patients)} positive)" if n else ")")


put("SaN", lambda: str(int(srow("T").n_patients)))
put("SaScans", lambda: (SR / "n_scans.txt").read_text().strip())
def _pc(x):
    """Power as a percentage; values that round to 100 without being 1 print as >99%."""
    return ">99\\%" if 0.995 <= x < 1 else f"{100 * x:.0f}\\%"


_fact = lambda k: pd.read_csv(SR / "facts.csv", index_col="fact").value[k]  # noqa: E731
_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
put("SaPatientsTotal", lambda: f"{int(_fact('n_patients_total'))}")
put("SaTimepoints", lambda: f"{int(_fact('timepoints_min'))} to {int(_fact('timepoints_max'))}")
put("SaDtiNoMni", lambda: f"{int(_fact('n_dti_no_mni'))}")
put("SaOddPresc", lambda: f"{float(_fact('odd_presc_gy')):.1f}")
put("SaOddFx", lambda: f"{int(_fact('odd_n_fx'))}")
put("SaTRpre", lambda: f"{float(_fact('tr_pre')):.2f}")
put("SaTRpost", lambda: f"{float(_fact('tr_post')):.2f}")
put("SaCrossUpgrade", lambda: _WORDS[int(_fact('n_cross_upgrade'))].capitalize())
put("SaQcReview", lambda: _WORDS[int(_fact('n_qc_review'))])
put("SaPrimary", lambda: s_txt("T", n=True))
put("SaMirror", lambda: s_txt("T_mirror"))
put("SaPlacebo", lambda: s_txt("T_placebo"))
put("SaRealFive", lambda: s_txt("T_real5"))
put("SaRealMinusPlacebo", lambda: s_txt("real5_minus_placebo"))
put("SaAccrual", lambda: s_txt("accrual_slope", n=True))
put("SaNawm", lambda: s_txt("T_nawm"))
put("SaUnadj", lambda: s_txt("T_unadjusted"))
put("SaShiftMinus", lambda: s_txt("T_shift-7"))
put("SaShiftPlus", lambda: s_txt("T_shift+7"))
put("SaExclReview", lambda: s_txt("T_excl_review"))
put("SaExclSubTwentySix", lambda: s_txt("T_excl_sub26"))
put("SaAfterPD", lambda: (lambda r: f"${s(r['mean'])}$ (95\\% CI ${s(r.ci_lo)}$ to ${s(r.ci_hi)}$, ${fp(r.signflip_p)}$; "
                          f"{int(r.n_patients)} patients)")(pd.read_csv(SR / "afterpd_22_summary.csv").iloc[0]))
pw = pd.read_csv(SR / "power.csv").set_index("k")
put("SaPowThirtySeven", lambda: _pc(pw.loc[37.0].power_primary))
put("SaPowThirtySevenMir", lambda: _pc(pw.loc[37.0].power_mirror))
put("SaPowSeventyEight", lambda: _pc(pw.loc[78.0].power_primary))
put("SaInjThirtySeven", lambda: f"${s(pw.loc[37.0].mean_T_injected)}$")
put("SaInjThirtySevenMir", lambda: f"${s(pw.loc[37.0].mean_Tmirror_injected)}$")
put("SaInjSeventyEight", lambda: f"${s(pw.loc[78.0].mean_T_injected)}$")
put("SaPrimWil", lambda: (lambda r: f"Wilcoxon ${fp(r.wilcoxon_p)}$, sign test ${fp(r.sign_test_p)}$")(srow("T")))
put("SaNawmN", lambda: str(int(srow("T_nawm").n_patients)))
put("SaNawmWil", lambda: (lambda r: f"Wilcoxon ${fp(r.wilcoxon_p)}$; {int(r.n_positive)} of {int(r.n_patients)} positive")(srow("T_nawm")))
# post hoc (code/sailor_09_posthoc.py)
ph = lambda: pd.read_csv(SR / "posthoc.csv").set_index("set")  # noqa: E731
put("SaPlaceboLit", lambda: (lambda r: f"${s(r['mean'])}$ (95\\% CI ${s(r.ci_lo)}$ to ${s(r.ci_hi)}$, ${fp(r.signflip_p)}$)")(ph().loc["T_placebo_literal"]))
put("SaRealMinusPlaceboLit", lambda: (lambda r: f"${s(r['mean'])}$ (95\\% CI ${s(r.ci_lo)}$ to ${s(r.ci_hi)}$, ${fp(r.signflip_p)}$)")(ph().loc["real5_minus_placebo_literal"]))
put("SaSubFourteen", lambda: f"${s(ph().loc['T_sub14_n30', 'mean'])}$ (${fp(ph().loc['T_sub14_n30', 'signflip_p'])}$)")
pp_ = lambda: pd.read_csv(SR / "posthoc_power.csv").set_index(["time_course", "k"])  # noqa: E731
for tc, tag in (("constant", "Const"), ("after_rt_end", "AfterRT"), ("from_day70", "DaySeventy")):
    for k, kt in ((37.0, "ThirtySeven"), (78.0, "SeventyEight")):
        put(f"SaPow{tag}{kt}", lambda tc=tc, k=k: _pc(pp_().loc[(tc, k)].power_primary))
        put(f"SaPow{tag}{kt}Mir", lambda tc=tc, k=k: _pc(pp_().loc[(tc, k)].power_mirror))
import re as _re  # noqa: E402
_tim = lambda: [int(x) for x in _re.findall(r"\d+", (SR / "posthoc_timing.txt").read_text())]  # noqa: E731
put("SaFuMedian", lambda: str(_tim()[0]))
put("SaFuMax", lambda: str(_tim()[1]))
put("SaFuAfterSeventy", lambda: f"{_tim()[6]} of {_tim()[8]} follow-ups, in {_tim()[7]} patients")

with open(OUT, "w") as f:
    f.write("% Generated by code/18_paper_cnn_sailor.py from cnn_shortcut/results/ and results/sailor_aggregate/. Do not edit.\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {OUT} ({len(macros)} macros)")


# ---------------------------------------------------------------- figure
def rowplot(a, rows, xlabel, title):
    for i, (lab, items) in enumerate(rows):
        for off, col, v, m, lo, hi, name in items:
            y = -i + off
            if v is not None:
                jit = np.random.default_rng(i).uniform(-0.09, 0.09, len(v))
                a.scatter(v, y + jit, s=4, color=col, alpha=0.25, lw=0)
            a.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
            a.plot(m, y, "o", color=col, ms=4.5, mec="white", mew=0.8, label=name if i == 0 else None)
    a.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    a.axvline(0, color=MUTED, lw=0.8)
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.set_xlabel(xlabel)
    a.set_title(title, loc="left", fontsize=9)


try:
    def item(pp, col, off, color, name):
        m, lo, hi, _, v = stat(pp, col)
        return (off, color, v, m, lo, hi, name)

    cnn_rows = [(lab, [item(A0, col, 0.17, C1, "real data"), item(A1, col, -0.17, C3, f"known effect +{K_INJ:g} injected")])
                for lab, col in [("observed change", "slope_observed"),
                                 ("anatomy-only CNN\n(no dose input)", "slope_pred_anat"),
                                 ("observed minus\nanatomy-only CNN", "slope_resid_anat"),
                                 ("dose-channel effect,\ndose network", "slope_attr_dose"),
                                 ("dose-channel effect,\nborrowed-plan network", "slope_attr_borrow")]]
    sm = pd.read_csv(SR / "summary.csv").set_index("set")
    sa_rows = [(lab, [(0, col, None, sm.loc[c, "mean"], sm.loc[c, "ci_lo"], sm.loc[c, "ci_hi"], None)])
               for lab, c, col in [("primary\n(own dose)", "T", C1), ("mirror pairs", "T_mirror", C4),
                                   ("borrowed dose,\nEQD2 < 5 Gy tissue", "T_placebo", C2)]]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    rowplot(ax[0], cnn_rows, "dose slope of FLAIR change (per patient)", "(a) CNN shortcut experiment (CFB-GBM, FLAIR)")
    ax[0].axvline(K_INJ, color=C3, lw=0.8, ls=(0, (3, 2)))
    allv = np.concatenate([it[2] for _, its in cnn_rows for it in its])
    ax[0].set_xlim(np.floor(allv.min() * 20) / 20, np.ceil(allv.max() * 20) / 20)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7,
                 handletextpad=0.2)
    rowplot(ax[1], sa_rows, "mean patient statistic (Spearman correlation)", "(b) SAILOR confirmatory test (MD)")
    for k, ls in ((37.0, (0, (3, 2))), (78.0, (0, (1, 1.5)))):
        ax[1].axvline(pw.loc[k].mean_T_injected, color=C1, lw=0.8, ls=ls)
        ax[1].text(pw.loc[k].mean_T_injected, 0.55, f"+{k:.0f}", color=INK, fontsize=7, ha="center", va="bottom")
    ax[1].set_ylim(-2.6, 0.85)
    ax[1].set_xlim(-0.06, 0.17)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig5_cnn_sailor.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig5_cnn_sailor.png", dpi=170, bbox_inches="tight")
    print(f"wrote {FIG / 'fig5_cnn_sailor.pdf'}")
except Exception as e:  # noqa: BLE001
    print(f"figure skipped: {e}")
