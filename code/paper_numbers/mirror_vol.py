"""Macros for the mirror (contralateral-homologue) test and the volume / PROTEAS audit.

Sources
  mirror/          summary.csv, power.csv, headline_vs_pairs.csv, scan_slopes.csv, register_qc.csv
                   (code/inv_mirror_01_register.py, inv_mirror_02_pairs.py, inv_mirror_03_summary.py; report mirror.md)
  volume_proteas/  synthetic_jacobian.csv, cfb_depth_covariates.csv, cfb_global_dose_atrophy.csv,
                   cfb_adc_depth_covariates.csv, proteas_qc_normal_dose.csv, proteas_tissue_agreement.csv
                   (code/inv_vol_*.py; report volume_proteas.md)
  data/derived_proteas/voxels/*.parquet   the paper's PROTEAS analysis voxels (code/14_proteas.py), for ProtHighDoseFrac

All numbers are read from these files; only the formatting (rounding, wording) lives here.
Rounding is half-up on the shortest decimal repr of each float (Decimal(repr(x))), so e.g. a power of 0.4055
(811 of 2000 resamples) prints as 41%.
"""
import math
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd


# ----------------------------------------------------------------------------------------------- formatting
def _q(x, dec):
    """x rounded half-up to `dec` decimals, as a Decimal."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP)


def num(x, dec=0):
    """Plain number, no sign for positives: 28, 0.55."""
    s = f"{_q(x, dec):f}"
    return "0" if s in ("-0", "0") and dec == 0 else s


def sgn(x, dec=0):
    """Signed number in math mode: $+78$, $-7$, $+0.089$."""
    v = _q(x, dec)
    s = f"{abs(v):f}"
    return f"$-{s}$" if v < 0 else f"$+{s}$"


def ci_end(x, dec=0):
    """CI endpoint as written in the paper: positives plain, negatives in math mode ($-16$)."""
    v = _q(x, dec)
    return f"${v:f}$" if v < 0 else f"{v:f}"


def pval(p, sig=2, dec=None):
    """p-value string. `sig` significant figures (trailing zeros kept: 0.20), or a fixed `dec` decimals."""
    p = float(p)
    if dec is None:
        dec = sig - 1 - math.floor(math.log10(p))
    return f"{_q(p, dec):f}"


def sci_p(p):
    """p in a\\times10^{b} form with one significant figure: 2\\times10^{-4}."""
    p = float(p)
    e = math.floor(math.log10(p))
    m = _q(p / 10 ** e, 0)
    if m == 10:
        m, e = Decimal(1), e + 1
    return f"{m}\\times10^{{{e}}}"


def pct(frac, dec=0):
    return f"{num(100 * float(frac), dec)}\\%"


def rng(lo, hi, f):
    """'lo--hi' (or a single value if both format identically)."""
    a, b = f(lo), f(hi)
    return a if a == b else f"{a}--{b}"


def one(df, **kw):
    """The single row of df matching column==value for every kw (fails loudly otherwise)."""
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    r = df[m]
    if len(r) != 1:
        raise ValueError(f"expected one row for {kw}, got {len(r)}")
    return r.iloc[0]


# ----------------------------------------------------------------------------------------------- mirror
def _mirror(R):
    M = R / "mirror"
    s = pd.read_csv(M / "summary.csv")
    pw = pd.read_csv(M / "power.csv")
    hp = pd.read_csv(M / "headline_vs_pairs.csv")
    sc = pd.read_csv(M / "scan_slopes.csv")
    qc = pd.read_csv(M / "register_qc.csv")
    row = lambda mode, st, sub="all": one(s, mode=mode, set=st, subset=sub)
    out = {}

    def est_ci_p(r, extra=""):
        return (f"{sgn(r.mean_slope)} (95\\% CI {ci_end(r.mean_ci_lo)} to {ci_end(r.mean_ci_hi)}; "
                f"sign-flip $p={pval(r.signflip_p, 1 if r.signflip_p < 0.01 else 2)}${extra})")

    # primary: SyN, headline voxel slope on the mirror grid vs homologous pairs (GM-like = class P, S^0.6)
    h = row("syn", "headline")
    out["MirHeadline"] = est_ci_p(h)
    pr = row("syn", "GM_p06")
    out["MirPairs"] = est_ci_p(pr, f"; {int(pr.n_positive)}/{int(pr.n_patients)} positive")
    r = row("rigid", "GM_p06")
    out["MirPairsRigid"] = f"{sgn(r.mean_slope)} ($p={pval(r.signflip_p)}$)"
    r = row("rigid", "headline")
    out["MirHeadRigid"] = f"{sgn(r.mean_slope)} ($p={pval(r.signflip_p)}$)"
    r = row("syn", "GM_p06_csf6")   # both voxels >= 6 mm from baseline CSF
    out["MirCSF"] = est_ci_p(r, f", Wilcoxon $p={pval(r.wilcoxon_p)}$")
    r = row("syn", "GM_p06_placebo")   # cross-patient borrowed dose
    out["MirPlacebo"] = f"{sgn(r.mean_slope)} ($p={pval(r.signflip_p)}$)"

    # power (power.csv, SyN GM_p06): injected +50 recovery, null-centred bootstrap power (t / Wilcoxon), MDE80 (t)
    p = one(pw, mode="syn", config="GM_p06")
    out["MirInjRecov"] = num(p.recovery_median, 2)
    out["MirPowerFifty"] = pct(p.power_t_50)
    head_col = f"power_t_{num(h.mean_slope)}"   # "effect of the conventional size" = rounded SyN headline mean
    out["MirPowerHead"] = pct(p[head_col])
    out["MirMDE"] = num(p.MDE80_t)
    out["MirPowerWil"] = f"{pct(p.power_wilcoxon_50)} and {pct(p[head_col.replace('_t_', '_wilcoxon_')])}"

    # mirror-map QC (register_qc.csv, medians over the 60 patients, T1Gd map)
    out["MirSymCorr"] = num(qc.corr_reg.median(), 2)
    out["MirSymNaive"] = num(qc.corr_flip_centroid.median(), 2)
    out["MirRoundTrip"] = num(qc.inv_consistency_median_mm.median(), 2)

    # schedules, SyN pairs
    out["MirArmStd"] = sgn(row("syn", "GM_p06", "60Gy/30").mean_slope)
    out["MirArmHypo"] = sgn(row("syn", "GM_p06", "40.05Gy/15").mean_slope)

    # headline minus pairs, same patients (mean +- SE, paired sign-flip p)
    d = one(hp, mode="syn", headline="headline", pairs="GM_p06")
    out["MirDiff"] = f"${num(d.diff_mean)}\\pm{num(d.diff_se)}$ (sign-flip $p={pval(d.diff_signflip_p)}$)"
    d = one(hp, mode="rigid", headline="headline", pairs="GM_p06")
    out["MirDiffRigid"] = f"${num(d.diff_mean)}\\pm{num(d.diff_se)}$ ($p={pval(d.diff_signflip_p, 1)}$)"

    # pair coverage: per SyN scan, n pairs / n analysed GM-like voxels (GM_pairstats rows), median over scans.
    # Each pair is anchored on one analysed GM-like voxel x whose homologue M(x) also meets the inclusion.
    g = sc[(sc["mode"] == "syn") & (sc.config == "GM_pairstats")]
    out["MirPairFrac"] = pct((g.n / g.n_x_analysed).median())
    return out


# ----------------------------------------------------------------------------------------------- volume
def _volume(R):
    V = R / "volume_proteas"
    sj = pd.read_csv(V / "synthetic_jacobian.csv")
    out = {}
    # synthetic Jacobian test (patient 003, settings of 08_syn_register.py)
    r = one(sj, scenario="global3", region="brain")                     # uniform 3% linear expansion
    out["VolGlobalTruth"] = sgn(r.truth_mean, 3)
    out["VolGlobalRec"] = sgn(r.est_mean, 3)
    r = one(sj, scenario="ventricle", region="GM/WM 2.1-4.1 mm from ventricles")   # tissue 2-4 mm from enlarging ventricles
    out["VolVentTruth"] = sgn(r.truth_mean, 3)
    out["VolVentRec"] = sgn(r.est_mean, 3)
    lo = one(sj, scenario="intensity", region="blob centre (r<=2 vox)").est_mean       # T1 -15%, no motion
    hi = one(sj, scenario="intensity_up", region="blob centre (r<=2 vox)").est_mean    # T1 +15%, no motion
    out["VolIntens"] = f"{sgn(lo, 2)} to {sgn(hi, 2)}"
    out["VolIntensDown"], out["VolIntensUp"] = sgn(lo, 2), sgn(hi, 2)
    out["VolNullBlob"] = sgn(one(sj.assign(scenario=sj.scenario.fillna("null")), scenario="null", region="blob centre (r<=2 vox)").est_mean, 2)   # noise only

    # class-B (WM-like) log|J| per-patient test with ONE added covariate. The paper's sentence says "any single
    # depth or ventricle-proximity covariate", so the range spans {ventricle proximity, depth (linear)}.
    # (The superficial-CSF-proximity covariate gives 69/144, p=0.33 and is not in this set.)
    dc = pd.read_csv(V / "cfb_depth_covariates.csv")
    sub = dc[dc.set.isin(["logjac WM-like | ventricle proximity", "logjac WM-like | depth (linear)"])]
    assert len(sub) == 2 and sub.n_patients.nunique() == 1
    out["VolDepthAdj"] = (f"{rng(sub.n_positive.min(), sub.n_positive.max(), lambda x: str(int(x)))} of "
                          f"{int(sub.n_patients.iloc[0])} "
                          f"($p={rng(sub.wilcoxon_p.min(), sub.wilcoxon_p.max(), lambda x: pval(x, dec=2)).replace('--', '$--$')}$)")

    # patient level: ventricle log volume ratio (segmentation) vs periventricular dose, scans without PD
    ga = pd.read_csv(V / "cfb_global_dose_atrophy.csv")
    r = one(ga, outcome="vent_seg", dose_metric="periv10", subset="no PD")
    out["VolVentRho"] = f"$\\rho={num(r.spearman_last_scan, 2)}$, $p={sci_p(r.spearman_p)}$"
    r = one(ga, outcome="vent_seg", dose_metric="periv10", subset="no PD, + baseline GTV & ventricle asymmetry")
    out["VolVentAdjP"] = pval(r.p)

    # class-P (GM-like) ADC with all three geometric covariates (Wilcoxon p)
    ad = pd.read_csv(V / "cfb_adc_depth_covariates.csv")
    r = one(ad, set="adc GM-like | ventricle + superficial + depth")
    out["VolDepthADC"] = f"{int(r.n_positive)}/{int(r.n_patients)} positive, $p={pval(r.wilcoxon_p, 1)}$"
    return out


# ----------------------------------------------------------------------------------------------- PROTEAS
def _proteas(R, D):
    V = R / "volume_proteas"
    out = {}
    # share of normal tissue (outside all lesion masks) receiving >= 5 Gy that lies within 10 mm of a lesion;
    # per patient from the distance bands of proteas_qc_normal_dose.csv, median over patients
    nd = pd.read_csv(V / "proteas_qc_normal_dose.csv")
    nd["ml_ge5"] = nd.n_ml * nd.frac_ge5
    tot = nd.groupby("id").ml_ge5.sum()
    near = nd[nd.dist_hi <= 10].groupby("id").ml_ge5.sum().reindex(tot.index, fill_value=0.0)
    out["ProtDoseLost"] = pct((near / tot).median())

    # fraction of the paper's analysed PROTEAS voxels (data/derived_proteas/voxels, written by 14_proteas.py:
    # >= 10 mm from lesions, < 85% Rx, tissue 2/3) with dose >= 5 Gy, pooled over patients. Two denominators:
    #   each patient's voxel set counted once (first follow-up rows)  -> 3.2%
    #   voxel x follow-up rows, as entered into the per-scan fits     -> 3.7%
    # "about lo--hi%" spans these two, rounded to whole percent.
    # (Not used, for reference: the report's 3.2% is the voxel-weighted share of bins.parquet bins with mean dose
    #  >= 5 Gy (3.17%); proteas_qc_normal_dose.csv pooled over all >= 10 mm normal tissue gives 4.0%.)
    n_u = k_u = n_s = k_s = 0
    files = sorted((D / "derived_proteas" / "voxels").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("data/derived_proteas/voxels/*.parquet (run code/14_proteas.py)")
    for f in files:
        v = pd.read_parquet(f, columns=["tp", "dose"])
        ge = v.dose >= 5
        n_s += len(v)
        k_s += int(ge.sum())
        first = v.tp == v.tp.iloc[0]
        n_u += int(first.sum())
        k_u += int(ge[first].sum())
    fr = sorted([k_u / n_u, k_s / n_s])
    out["ProtHighDoseFrac"] = f"about {rng(fr[0], fr[1], lambda x: num(100 * x))}\\%"

    # agreement of the paper's Atropos class with the dataset's own GM label (label 40): median over patients
    ta = pd.read_csv(V / "proteas_tissue_agreement.csv")
    out["ProtLabelAgree"] = pct(ta.ref_gm_as_gm.median())
    return out


def macros(R, D):
    out = {}
    for part in (_mirror(R), _volume(R), _proteas(R, D)):
        out.update(part)
    return out
