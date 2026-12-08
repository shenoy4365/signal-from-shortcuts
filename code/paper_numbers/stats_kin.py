"""Macros for the statistics review (stats/, stats.md) and the kinetics / alpha-beta investigation (kinetics/, kinetics.md).

Inputs (R = results/investigations):
  R/stats/slopes_summary.json          primary slope test, multiverse, multiplicity, test-retest (inv_stats_slopes.py)
  R/stats/slopes_primary_variants.csv  primary spec with alternative per-scan statistics (inv_stats_slopes.py)
  R/stats/by_arm.txt                   per-arm slope tests (inv_stats_by_arm.py)
  R/stats/model_comparison_table.csv   model variants, held-out lppd (inv_stats_model_table.py)
  R/stats/model/arm_fits.json          model refit per fractionation arm (inv_stats_arm_fit.py)
  R/stats/bootstrap_summary.json       patient-cluster bootstrap (inv_stats_figures.py)
  R/stats/ppc_summary.json             posterior-predictive check (inv_stats_ppc.py)
  R/stats/outcomes_summary.json        reliability, power, feature correlations, Cox models (inv_stats_outcomes.py)
  R/stats/predictor_multiverse.csv     predictor associations across slope definitions (inv_stats_predictor_multiverse.py)
  R/kinetics/ceiling.json, design_summary.json, realfit_syn.json, realcv_summary_syn.csv, ab_summary.json
                                        (inv_kinetics_05_ceiling.py, _01_design.py, _02_realcv.py, _04_alphabeta.py)
  results/aim1_model_comparison/cv_adc_gm_syn.csv   the paper's patient-grouped CV folds (07_model_comparison.py)
"""
import json
import math
import re

import pandas as pd

# the five clinical-cluster predictors of stats.md A2 (contra_flair_z3_frac, also in the file, is not one of them)
CLUSTER = ("who_ps", "log_gtv_ml", "gtv_abs_midline_mm", "age", "hypofx_40_15")



def _first(d, *keys):
    """The entry under the first key present (class labels were renamed from GM-/WM-like to class P/B)."""
    for k in keys:
        if k in d:
            return d[k]
    raise KeyError(keys)

def sig(x, n):
    """x to n significant figures, keeping trailing zeros (4.001 -> '4.0', 0.00966 -> '0.01')."""
    if x == 0:
        return "0"
    r = float(f"{x:.{n}g}")
    return f"{r:.{max(0, n - 1 - math.floor(math.log10(abs(r))))}f}"


def i0(x):
    """Integer, negatives in math mode."""
    v = int(round(x))
    return f"${v}$" if v < 0 else f"{v}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def ci_str(m, lo, hi, nd, label="95\\% CI "):
    return f"{m:.{nd}f} ({label}{lo:.{nd}f}--{hi:.{nd}f})"


def load_by_arm(path):
    """Parse by_arm.txt into {label: dict(std_k, std_n, std_p, hypo_k, hypo_n, hypo_p, mw_p)}."""
    out = {}
    pat = re.compile(r"^(?P<lab>.+?) (?:armstd|std) (?P<sk>\d+)/(?P<sn>\d+) wil=(?P<sp>[\d.e-]+)(?: med=\S+)? \| "
                     r"(?:arm)?40/15 (?P<hk>\d+)/(?P<hn>\d+) wil=(?P<hp>[\d.e-]+)(?: med=\S+)? \| (?:between-arm )?MW p=(?P<mw>[\d.e-]+)$")
    for line in path.read_text().splitlines():
        m = pat.match(line)
        if m:
            g = m.groupdict()
            out[g["lab"]] = {"std_k": int(g["sk"]), "std_n": int(g["sn"]), "std_p": float(g["sp"]),
                             "hypo_k": int(g["hk"]), "hypo_n": int(g["hn"]), "hypo_p": float(g["hp"]), "mw_p": float(g["mw"])}
    return out


def cell(s, k=0):
    """k-th number in a table cell such as '67 (40-93)'."""
    return float(re.findall(r"-?\d+(?:\.\d+)?", s)[k])


def stats_macros(R):
    S = R / "stats"
    sl = json.load(open(S / "slopes_summary.json"))
    pr = sl["primary"]
    mv = sl["multiverse"]
    var = pd.read_csv(S / "slopes_primary_variants.csv").set_index("stat")
    arm = load_by_arm(S / "by_arm.txt")
    tab = pd.read_csv(S / "model_comparison_table.csv").set_index("variant")
    af = json.load(open(S / "model" / "arm_fits.json"))
    bs = json.load(open(S / "bootstrap_summary.json"))
    ppc = json.load(open(S / "ppc_summary.json"))
    oc = json.load(open(S / "outcomes_summary.json"))
    pm = pd.read_csv(S / "predictor_multiverse.csv")
    out = {}
    out["StSignP"] = f"{pr['sign_p']:.3f}"
    lo, hi = pr["median_ci95"]
    out["StMedianCI"] = f"{i0(pr['median'])} (95\\% CI {i0(lo)} to {i0(hi)})"
    out["StFragile"] = str(sl["fragility_remove_top_k_for_p_gt_0.05"])
    out["StSpecN"] = str(mv["n_specs_syn"])
    out["StSpecFrac"] = pct(mv["frac_wilcoxon_lt_0.05_syn"])
    out["StSpecSign"] = pct(mv["frac_sign_lt_0.05_syn"])
    sp = var.loc["spearman"]
    out["StSpearman"] = f"{sp.n_pos}/{sp.n} positive, Wilcoxon $p={sig(sp.wilcoxon_p, 1)}$"
    # standard (not 40.05/15) arm, SyN, primary filters (min distance 10 mm, PD scans included)
    a = arm["derived_syn all 0.6"]
    out["StArmStd"] = f"{a['std_k']}/{a['std_n']} positive, Wilcoxon $p={sig(a['std_p'], 2)}$"
    a = arm["SyN mindist 10.0 {'gamma': 0.6, 'weight': 'equal'}"]
    out["StArmEqual"] = f"{a['std_k']}/{a['std_n']} positive, Wilcoxon $p={sig(a['std_p'], 1)}$"
    # range over the rank-based per-scan statistics at the primary filters: Spearman, partial Spearman with
    # exp(-d/15) and with distance-band adjustment (Wilcoxon p 0.00966, 0.00374, 0.00406)
    rank = [arm["derived_syn all spearman"]["std_p"], arm["SyN mindist 10.0 {'rank': 'partial_spearman'}"]["std_p"],
            arm["SyN mindist 10.0 {'rank': 'partial_spearman', 'dist': 'bands'}"]["std_p"]]
    out["StArmStdRank"] = f"$p\\approx{sig(min(rank), 1)}$--${sig(max(rank), 1)}$"
    b = bs["base"]
    out["StGammaBoot"] = pct(b["boot_frac_gamma_gt1"])
    out["StGammaScanRE"] = f"{cell(tab.loc['scanre', 'gamma']):.2f}"
    out["StGammaStd"] = ci_str(*af["std_not_15fx|lognormal"]["gamma"], 2, label="").replace("--", "\\text{--}").replace(" (", "~(")  # used in math mode
    out["StGammaHypo"] = f"{af['hypo_40_15|lognormal']['gamma'][0]:.2f}"
    lo, hi = b["boot_pct_ci90_effect60"]
    out["StBootSixty"] = f"{i0(lo)}--{i0(hi)}"
    out["StCrIwidth"] = f"{b['ratio_sd60']:.2f}"
    out["StBootB"] = str(b["B"])
    pn = ppc["base|new"]
    out["StPPCpred"] = f"{pn['n_pos_median']:.0f}"
    out["StPPCp"] = sig(pn["ppp_n_pos_le_obs"], 1)
    out["StAddLppd"] = f"{int(round(tab.loc['add', 'd_vs_base'])):+d}"
    out["StAddSE"] = f"{tab.loc['add', 'se']:.0f}"
    out["StAddSixty"] = f"{cell(tab.loc['add', 'eff60']):.0f}"
    out["StReliab"] = f"{oc['z_reliability']['reliability']:.2f}"
    out["StPowerN"] = str(oc["n_for_80pct_power_rho0.3"])
    ps = next(r for r in oc["best_by_measure"]["slope_ancova"] if r["feature"] == "who_ps")
    out["StPS"] = f"$\\rho={ps['rho']:+.2f}$, $q={sig(ps['q_bh'], 1)}$"
    fr = [(pm[c + "_p"] < 0.05).mean() for c in CLUSTER]
    out["StPSrobust"] = f"{100 * min(fr):.0f}--{pct(max(fr))}"
    h = oc["survival_cox"]["z_draws|adjusted (Rubin)"]
    out["StHRmodel"] = ci_str(h["HR_per_SD"], *h["CI95"], 2)
    out["StHRfree"] = f"{oc['survival_cox']['slope|adjusted']['HR_per_SD']:.2f}"
    out["StHolmWil"] = sig(_first(sl["multiplicity_syn6"], "ADC class P, SyN", "ADC GM-like, SyN")["holm"], 1)
    return out


def kin_macros(R):
    K = R / "kinetics"
    ce = json.load(open(K / "ceiling.json"))["fitted"]
    ds = json.load(open(K / "design_summary.json"))
    rf = json.load(open(K / "realfit_syn.json"))
    cv = pd.read_csv(K / "realcv_summary_syn.csv").set_index(["design", "model"]).r2_within
    ab = json.load(open(K / "ab_summary.json"))
    sl = json.load(open(R / "stats" / "slopes_summary.json"))
    out = {}
    out["KinCeilStatic"] = pct(ce["static"], 2)
    out["KinCeilKin"] = pct(ce["kinetic"], 2)
    # fold-to-fold SD (percentage points) of power-minus-static within-scan R^2 in the paper's SyN CV
    f = pd.read_csv(R.parent / "aim1_model_comparison" / "cv_adc_gm_syn.csv", keep_default_na=False, na_values=[""])
    rm = f.pivot(index="fold", columns="model", values="rmse")
    r2 = 1 - rm.div(rm["null"], axis=0) ** 2
    out["KinFoldSD"] = f"{100 * (r2['power'] - r2['static']).std():.1f}"
    out["KinKcv"] = f"{ds['K_over_scans_posterior_median']['cv']:.2f}"
    out["KinTwoFu"] = str(ds["patients_with_2_adc_fu"])
    out["KinEarly"] = str(ds["pairs"]["fu1_tmid_lt10"]["n"])
    out["KinRatioR"] = f"{ds['prior_posterior']['r']['contraction_sd_ratio_transformed']:.2f}"
    out["KinRatioP"] = f"{ds['prior_posterior']['P']['contraction_sd_ratio_transformed']:.2f}"
    out["KinFuRho"] = f"{ds['pairs']['corr_s1_s2_spearman'][0]:.2f}"
    out["KinSDbetween"] = f"{ds['var_decomp']['tau_between_patient']:.0f}"
    out["KinSDwithin"] = f"{ds['var_decomp']['tau_within_patient_scan']:.0f}"
    p = ds["pairs"]["all"]
    out["KinPair"] = f"{p['n_fu2_gt_fu1']}/{p['n']} ($p={p['sign_p']:.2f}$)"
    m = rf["step_free"]["m_early"]
    out["KinEarlyRatio"] = ci_str(m["median"], m["q05"], m["q95"], 2, label="90\\% CI ")
    out["KinNextBackStatic"] = pct(cv[("next_backward", "static_normal")], 1)
    out["KinNextBackTurn"] = pct(cv[("next_backward", "turnover")], 1)
    out["KinNextFwdStatic"] = pct(cv[("next_forward", "static_normal")], 1)
    out["KinNextFwdTurn"] = f"{i0(100 * cv[('next_forward', 'turnover')])}\\%"
    lo, hi = ab["physical_dose_ratio_boot95"]
    out["ABmatched"] = f"{sig(ab['physical_dose_ratio_obs']['ratio_means'], 2)} (95\\% CI {sig(lo, 2)}--{sig(hi, 2)})"
    # LQ-allowed hypo/conv ratio at matched physical dose, over alpha/beta = 1..10 Gy
    lq = ab["expected_ratio_hypo_over_conv_physical"].values()
    out["ABlq"] = f"{min(lq):.2f}--{max(lq):.2f}"
    ages = {r["hypo"]: r["age_med"] for r in ds["arm_table"]}
    out["ABage"] = f"{ages[True]:.0f} vs {ages[False]:.0f}"
    out["ABauc"] = f"{ab['age_overlap']['age_auc_hypo_vs_conv']:.2f}"
    # test-retest Spearman of the paper-definition scan slopes (inv_stats_slopes.py)
    out["KinFuRhoPaper"] = f"{sl['test_retest_scan_slopes']['spearman']:.2f}"
    return out


def macros(R, D):
    return {**stats_macros(R), **kin_macros(R)}
