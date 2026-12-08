"""Numbers typed in the running text of the paper (abstract, Methods, Results, Discussion, appendix), as Tx* macros.

Every value is computed from a result file (or, for cohort counts, from data/); none is copied from the .tex.
Most are short forms of values that also appear, in a longer format, in numbers.tex / numbers_ext.tex /
numbers_inv.tex (e.g. the abstract's "+37, 95% CI -16 to 94"), computed here from the same source files.

Macros that sit inside math in the .tex hold bare math content (no $), e.g. "-0.093" or "4\\times10^{-6}", so the
typesetting is identical to the hand-typed version. Sources (R = results/investigations, D = data):
  cohort       results/paper/table1_cohort.csv; D/cfb_gbm_metadata clinical tsv (collection size);
               D/cfb_gbm_2mm_syn/*.npz (<tk>_ncc_rigid / <tk>_ncc_syn, written by code/08_syn_register.py);
               D/cfb_gbm_2mm_proc/<id>.npz t0_seg_quality == 0 (T1Gd-only baseline segmentation, code/02a);
               D/derived/scans.csv and bins.parquet (ADC sub-cohort, same rule as code/09_cohort_table.py)
  slopes       results/aim1_sensitivity/patient_slopes_summary.csv (sign-flip tests, code/16)
  cv           results/aim1_model_comparison/cv_adc_gm_syn.csv (same R^2 definition as code/13)
  controls     R/wm_flair/{anatadj,anatadj_csf,anatadj_csf_inject,strata,placebo_cross,placebo_cross_logjac,
               logjac_real}_summary.csv: per-patient median slope and Wilcoxon p
  tissue QC    R/wm_flair/tissue_qc.csv (one row per patient with a four-class baseline segmentation)
  mirror       R/mirror/summary.csv (mode syn, subset all) and R/mirror/headline_vs_pairs.csv: mean, 95% CI,
               sign-flip p
  stats/kin    R/stats/{ppc_summary,outcomes_summary}.json, R/stats/by_arm.txt, R/kinetics/realcv_summary_syn.csv
  CNN          cnn_shortcut/results/scan_metrics.csv, aggregated exactly as in code/18_paper_cnn_sailor.py
               (voxel-weighted patient means, patient bootstrap 5000 resamples, seed 0)
  SAILOR       results/sailor_aggregate/{summary,afterpd_22_summary}.csv (cohort-level only)
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- formatting
def fp(p):
    """Short p-value: 2 decimals from 0.01 up, 1 significant digit down to 0.001, else a\\times10^{-b}."""
    if p >= 0.0095:
        s = f"{p:.2f}"
        return f"{p:.3f}" if s == "0.05" and abs(p - 0.05) > 1e-12 else s   # never round across 0.05
    if p >= 0.00095:
        return f"{p:.1g}"
    m, e = f"{p:.0e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def sg(v, d):
    """Signed number with d decimals (as typed in math: +0.069, -27); a rounded zero is printed unsigned."""
    s = f"{v:+.{d}f}"
    return f"{0:.{d}f}" if float(s) == 0 else s


def num(v, d):
    """Unsigned format for an upper CI limit typed without a plus sign."""
    return f"{v:.{d}f}"


# ---------------------------------------------------------------- readers
def _row(path, label):
    t = pd.read_csv(path)
    r = t[t["set"] == label]
    if len(r) != 1:
        raise SystemExit(f"text.py: {path.name}: expected one row '{label}', found {len(r)}")
    return r.iloc[0]


def _mirror(R, s, mode="syn", subset="all"):
    t = pd.read_csv(R / "mirror" / "summary.csv")
    r = t[(t["mode"] == mode) & (t["set"] == s) & (t["subset"] == subset)]
    if len(r) != 1:
        raise SystemExit(f"text.py: mirror/summary.csv: no unique row {mode}/{s}/{subset}")
    return r.iloc[0]


def _cnn(root):
    """Per-patient CNN slopes for (inject, tissue), as in code/18_paper_cnn_sailor.py."""
    M = pd.read_csv(root / "cnn_shortcut" / "results" / "scan_metrics.csv")
    cols = [c for c in M if c.startswith(("slope_", "r_"))]
    g = M[(M.inject == 0.0) & (M.tissue == "pb")]
    return g.groupby("id").apply(
        lambda h: pd.Series({c: np.average(h[c].dropna(), weights=h.n[h[c].notna()]) if h[c].notna().any()
                             else np.nan for c in cols}), include_groups=False)


def _boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def macros(R, D):
    R, D = Path(R), Path(D)
    ROOT = R.parents[1]
    RES = ROOT / "results"
    out = {}

    # ------------------------------------------------ cohort (results.tex s.Cohort, Figure 1 flow, appendix)
    t1 = pd.read_csv(RES / "paper" / "table1_cohort.csv", index_col=0)
    c_all, c_fu, c_adc = t1.columns[:3]
    out["TxAgeMedian"] = str(t1.loc["age, median (IQR)", c_all]).split(" ")[0]
    out["TxArmStdAll"] = str(int(t1.loc["60 Gy/30 fx", c_all]))
    out["TxArmHypoAll"] = str(int(t1.loc["40.05 Gy/15 fx", c_all]))
    out["TxArmOtherAll"] = str(int(t1.loc["other schedule", c_all]))
    out["TxArmStdAdc"] = str(int(t1.loc["60 Gy/30 fx", c_adc]))
    wk = re.match(r"(\d+) \((\d+)\D(\d+)\)", str(t1.loc["weeks from RT end to scan, median (IQR)", c_fu]))
    out["TxFuWeeks"], out["TxFuWeeksIQR"] = wk.group(1), f"{wk.group(2)}--{wk.group(3)}"
    n_dose, n_fu, n_adc = (int(t1.loc["patients", c]) for c in (c_all, c_fu, c_adc))
    meta = D / "cfb_gbm_metadata" / "CFB-GBM_clinical_data_v03_20260619.tsv"
    n_coll = len({r["id_patient"] for r in csv.DictReader(open(meta), delimiter="\t")})
    out["TxFlowNoDose"] = str(n_coll - n_dose)
    out["TxFlowNoFu"] = str(n_dose - n_fu)
    out["TxFlowNoAdc"] = str(n_fu - n_adc)

    rig, syn = [], []
    for f in sorted((D / "cfb_gbm_2mm_syn").glob("*.npz")):
        z = np.load(f)
        for k in z.files:
            if k.endswith("_ncc_rigid"):
                rig.append(float(z[k]))
                syn.append(float(z[k[: -len("_ncc_rigid")] + "_ncc_syn"]))
    rig, syn = np.array(rig), np.array(syn)
    n_imp = int((syn > rig).sum())
    out["TxRegImproved"] = f"all {len(rig)}" if n_imp == len(rig) else f"{n_imp} of {len(rig)}"
    out["TxNccRigid"] = f"{np.median(rig):.2f}"
    out["TxNccSyn"] = f"{np.median(syn):.2f}"

    # baseline segmented without FLAIR (T1Gd-only, seg_quality 0): patients / follow-ups, overall and in ADC set
    s = pd.read_csv(D / "derived" / "scans.csv")
    b = pd.read_parquet(D / "derived" / "bins.parquet",
                        columns=["id", "adc_count", "tissue0", "dose_mean", "dose_presc", "dist_gtv_mean"])
    adc_ids = set(b[(b.adc_count >= 30) & b.tissue0.isin([2]) & (b.dose_mean < 0.85 * b.dose_presc)
                    & (b.dist_gtv_mean >= 10)].id)
    t1only = [i for i in sorted(s.id.unique())
              if int(np.load(D / "cfb_gbm_2mm_proc" / f"{i:03d}.npz")["t0_seg_quality"]) == 0]
    out["TxTonlyN"] = str(len(t1only))
    out["TxTonlyScans"] = str(int(s.id.isin(t1only).sum()))
    out["TxTonlyAdcN"] = str(len(set(t1only) & adc_ids))
    out["TxTonlyAdcScans"] = str(int((s.id.isin(t1only) & s.id.isin(adc_ids) & s.has_adc).sum()))

    # ------------------------------------------------ tissue-class audit
    qc = pd.read_csv(R / "wm_flair" / "tissue_qc.csv")
    out["TxQCN"] = str(len(qc))
    out["TxQCNadc"] = str(int(qc.gm_adc.notna().sum()))

    # ------------------------------------------------ conventional slopes (sign-flip, patient_slopes_summary.csv)
    ps = pd.read_csv(RES / "aim1_sensitivity" / "patient_slopes_summary.csv").set_index("set")
    out["TxSynPos"] = str(int(ps.loc["ADC class P, SyN", "n_positive"]))
    out["TxSynN"] = str(int(ps.loc["ADC class P, SyN", "n_patients"]))
    pmax = max(ps.loc["FLAIR class B, SyN", "signflip_p"], ps.loc["log|J| class B, SyN", "signflip_p"])
    out["TxFlLjP"] = "p<10^{-4}" if pmax < 1e-4 else f"p={pmax:.2g}"

    # ------------------------------------------------ control-pipeline cells (Table tab:controls and text)
    W = R / "wm_flair"

    def cell(path, label, d):
        r = _row(W / path, label)
        return sg(r.median_slope, d), fp(r.wilcoxon_p)

    for name, path, label, d in [
        ("FlConv", "anatadj_summary.csv", "fl_orig | WMlike | real dose", 3),
        ("LjConv", "logjac_real_summary.csv", "logjac | WMlike | real dose", 3),
        ("AdcConv", "anatadj_summary.csv", "adc | GMlike | real dose", 0),
        ("FlPlac", "placebo_cross_summary.csv", "fl_orig | WMlike | slope_dose_only", 3),
        ("FlPlacDist", "placebo_cross_summary.csv", "fl_orig | WMlike | slope_dose_dist", 3),
        ("LjPlac", "placebo_cross_logjac_summary.csv", "logjac | WMlike | slope_dose_only", 3),
        ("AdcPlac", "placebo_cross_summary.csv", "adc | GMlike | slope_dose_only", 0),
        ("AdcPlacDist", "placebo_cross_summary.csv", "adc | GMlike | slope_dose_dist", 0),
        ("FlFar", "strata_summary.csv", "fl_orig | WM_csf>=6", 3),
        ("LjFar", "logjac_real_summary.csv", "logjac | WMlike_deep | real dose", 3),
        ("FlCsf", "anatadj_csf_summary.csv", "fl_orig_adj | WMlike | real dose", 3),
        ("AdcCsf", "anatadj_csf_summary.csv", "adc_adj | GMlike | real dose", 0),
    ]:
        out[f"TxCtl{name}"], out[f"TxCtl{name}P"] = cell(path, label, d)
    for name, label in [("FlCsfInj", "fl_orig_adj | WMlike | real dose"), ("AdcCsfInj", "adc_adj | GMlike | real dose")]:
        out[f"TxCtl{name}P"] = cell("anatadj_csf_inject_summary.csv", label, 0)[1]   # injected effect: p only

    # ------------------------------------------------ mirror (mode syn, all patients)
    mh, mp = _mirror(R, "headline"), _mirror(R, "GM_p06")
    out["TxMirHead"] = sg(mh.mean_slope, 0)
    out["TxMirPairs"] = sg(mp.mean_slope, 0)
    out["TxMirPairsLo"] = sg(mp.mean_ci_lo, 0)
    out["TxMirPairsHi"] = num(mp.mean_ci_hi, 0)
    out["TxMirPairsP"] = fp(mp.signflip_p)
    mc = _mirror(R, "GM_p06_csf6")
    out["TxMirCsf"], out["TxMirCsfP"] = sg(mc.mean_slope, 0), fp(mc.signflip_p)
    out["TxMirParCsfP"] = fp(_mirror(R, "PAR_p06_csf6").signflip_p)
    ms = _mirror(R, "GM_p06_strict")
    out["TxMirStrict"], out["TxMirStrictP"] = sg(ms.mean_slope, 0), fp(ms.signflip_p)
    md = _mirror(R, "GM_p06_dist")
    out["TxMirDist"], out["TxMirDistLo"], out["TxMirDistHi"] = (sg(md.mean_slope, 0), sg(md.mean_ci_lo, 0),
                                                                num(md.mean_ci_hi, 0))
    hv = pd.read_csv(R / "mirror" / "headline_vs_pairs.csv")
    hv = hv[(hv["mode"] == "syn") & (hv.headline == "headline") & (hv.pairs == "GM_p06")].iloc[0]
    out["TxMirDiffP"] = fp(hv.diff_signflip_p)
    # smallest sign-flip p over the subgroups that results.tex says were not significant on their own
    sub = [("GM_p06", "60Gy/30"), ("GM_p06", "40.05Gy/15"), ("GM_lin", "all"), ("GM_p06_d20", "all"), ("GM_p06", "excl_PD")]
    out["TxMirSubMinP"] = fp(min(_mirror(R, st, subset=ss).signflip_p for st, ss in sub))

    # ------------------------------------------------ fragile statistics / design / between-patient (stats, kinetics)
    arm = re.search(r"derived_syn all 0\.6 armstd \d+/(\d+)", (R / "stats" / "by_arm.txt").read_text())
    out["TxArmStdN"] = arm.group(1)
    out["TxPPCobs"] = str(int(json.load(open(R / "stats" / "ppc_summary.json"))["observed"]["n_pos"]))
    oc = json.load(open(R / "stats" / "outcomes_summary.json"))
    out["TxPowerRhoThree"] = f"{100 * oc['power_n60']['rho_true=0.3']['single_test']:.0f}\\%"
    un = [x for x in oc["best_by_measure"]["slope"] if x["feature"] == "who_ps"][0]
    out["TxPSunadjRho"], out["TxPSunadjQ"] = f"{un['rho']:+.2f}", f"{un['q_bh']:.2f}"

    cvr = pd.read_csv(RES / "aim1_model_comparison" / "cv_adc_gm_syn.csv", keep_default_na=False, na_values=[""])
    null = cvr[cvr.model == "null"].set_index("fold").rmse
    cvr["r2"] = 1 - (cvr.rmse / cvr.fold.map(null)) ** 2
    m = cvr.groupby("model").r2.mean()
    out["TxCvStaticGap"] = f"{100 * (m[['power', 'linear', 'emax']].max() - m['static']):.1f}"
    rc = pd.read_csv(R / "kinetics" / "realcv_summary_syn.csv").set_index(["design", "model"]).r2_within
    out["TxNextBackStatic"] = f"{100 * rc[('next_backward', 'static')]:.1f}\\%"
    out["TxNextFwdStatic"] = f"{100 * rc[('next_forward', 'static')]:.1f}"

    # ------------------------------------------------ CNN (abstract short forms)
    A0 = _cnn(ROOT)
    out["TxCnnObs"] = sg(A0.slope_observed.dropna().mean(), 3)
    out["TxCnnPredAnat"] = sg(A0.slope_pred_anat.dropna().mean(), 3)
    v = A0.slope_resid_anat.dropna().values
    lo, hi = _boot_ci(v)
    out["TxCnnResid"], out["TxCnnResidLo"], out["TxCnnResidHi"] = sg(v.mean(), 3), sg(lo, 3), num(hi, 3)

    # ------------------------------------------------ SAILOR (cohort-level aggregate)
    AGG = RES / "sailor_aggregate"
    T = pd.read_csv(AGG / "summary.csv").set_index("set").loc["T"]
    out["TxSaMean"], out["TxSaLo"], out["TxSaHi"] = sg(T["mean"], 3), sg(T.ci_lo, 3), num(T.ci_hi, 3)
    out["TxSaP"] = fp(T.signflip_p)
    out["TxSaAfterPDN"] = str(int(pd.read_csv(AGG / "afterpd_22_summary.csv").iloc[0].n_patients))
    return out
