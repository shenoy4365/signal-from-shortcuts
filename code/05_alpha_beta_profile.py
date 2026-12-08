"""Profile the alpha/beta ratio from the two fractionation arms (60 Gy/30 fx vs 40.05 Gy/15 fx).

For alpha/beta on a grid, local physical dose in each bin is converted to EQD2 and a linear
mixed model is fitted on patient-level bin means (baseline-normal GM/WM, >= MIN_DIST mm from
the t0 GTV):
    y ~ ns(EQD2, 4) + dist_bin + time window + age + WHO PS + tissue + scanner_change + arm
        + (1 | patient)
The alpha/beta with the highest likelihood is the imaging-based estimate (profile likelihood,
approximate 95% CI where the log-likelihood is within 1.92 of the maximum). The `arm`
coefficient at that alpha/beta tests whether EQD2 fully explains the difference between arms
(arm ~ 0 means it does). Only the two main arms are used.
Output: results/aim1_alpha_beta/profile_<outcome>.csv and .png
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
OUT = ROOT / "results" / "aim1_alpha_beta"
MIN_DIST = 10.0
GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]


def prep(outcome, exclude_target=False):
    b = pd.read_parquet(DER / "bins.parquet")
    b = b[b.tissue0.isin([2, 3]) & (b.dist_gtv_mean >= MIN_DIST)]
    b = b[((b.n_fx == 30) & (b.dose_presc == 60)) | (b.n_fx == 15)].copy()
    if outcome in ("hyp_new", "csf_conv"):
        b = b[b[f"{outcome}_count"] >= 30]
        b["y"] = b[f"{outcome}_sum"] / b[f"{outcome}_count"]
    else:
        b = b[b[f"{outcome}_count"] >= 30]
        b["y"] = b[f"{outcome}_mean"]
    b = b.dropna(subset=["y", "weeks_since_rt_end", "age", "who_ps"])
    if exclude_target:  # drop the target region (>= 85% of prescription), where tumour infiltration is likely
        b = b[b.dose_mean < 0.85 * b.dose_presc]
    b["arm"] = (b.n_fx == 15).astype(int)
    b["twin"] = pd.cut(b.weeks_since_rt_end, [-10, 8, 20, 35, 80], labels=["w0_8", "w8_20", "w20_35", "w35p"]).astype(str)
    b["dist"] = b.dist_bin.astype(str)
    b["wm"] = (b.tissue0 == 3).astype(int)
    b["sc"] = b.scanner_change.astype(int)
    b["d"] = b.dose_mean
    return b.reset_index(drop=True)


def fit(b, ab):
    b = b.copy()
    b["eqd2"] = b.d * (b.d / b.n_fx + ab) / (2 + ab)
    f = "y ~ bs(eqd2, df=4) + C(dist) + C(twin) + age + who_ps + wm + sc + arm"
    try:
        return smf.mixedlm(f, b, groups=b["id"]).fit(reml=False, method="lbfgs")
    except Exception:  # small cohorts (ADC): simpler covariate coding
        f = "y ~ bs(eqd2, df=3) + np.log(dist_gtv_mean) + weeks_since_rt_end + age + wm + arm"
        return smf.mixedlm(f, b, groups=b["id"]).fit(reml=False, method="powell")


def main(outcome, exclude_target=False):
    OUT.mkdir(parents=True, exist_ok=True)
    b = prep(outcome, exclude_target)
    tag = outcome + ("_notarget" if exclude_target else "")
    print(f"{tag}: {len(b)} rows, {b.id.nunique()} patients ({b[b.arm==1].id.nunique()} in 40/15 arm)")
    rows = []
    for ab in GRID:
        m = fit(b, ab)
        rows.append({"ab": ab, "llf": m.llf, "arm_coef": m.params["arm"], "arm_se": m.bse["arm"],
                     "arm_p": m.pvalues["arm"]})
        print(f"  a/b={ab:5.1f}  logLik={m.llf:10.2f}  arm={m.params['arm']:+.4f} (SE {m.bse['arm']:.4f}, p={m.pvalues['arm']:.3f})", flush=True)
    r = pd.DataFrame(rows)
    best = r.loc[r.llf.idxmax()]
    ci = r[r.llf >= best.llf - 1.92].ab
    print(f"  best a/b = {best.ab} Gy (approx 95% profile CI {ci.min()}-{ci.max()} on grid)")
    r.to_csv(OUT / f"profile_{tag}.csv", index=False)
    plot_profile(r, tag, b.id.nunique())


PRETTY = {"hyp_new": "new FLAIR hyperintensity, target included", "hyp_new_notarget": "new FLAIR hyperintensity, outside target",
          "flair": "FLAIR change, target included", "flair_notarget": "FLAIR change, outside target",
          "adc": "ADC change, target included", "adc_notarget": "ADC change, outside target"}


def plot_profile(r, tag, n):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(r.ab, r.llf - r.llf.max(), "-o", color="#0f7c86")
    ax[0].axhline(-1.92, ls="--", color="grey")
    ax[0].set_xscale("log"); ax[0].set_xlabel("α/β (Gy)"); ax[0].set_ylabel("profile log-likelihood (rel. to max)")
    ax[1].errorbar(r.ab, r.arm_coef, yerr=1.96 * r.arm_se, fmt="-o", color="#c47a12")
    ax[1].axhline(0, color="grey"); ax[1].set_xscale("log"); ax[1].set_xlabel("α/β (Gy)")
    ax[1].set_ylabel("residual arm effect (40/15 − 60/30)")
    fig.suptitle(f"{PRETTY.get(tag, tag)} (n = {n} patients)", fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / f"profile_{tag}.png", dpi=200)


def replot(outcome, exclude_target=False):
    """Redraw the figure from the saved profile CSV (no refitting)."""
    tag = outcome + ("_notarget" if exclude_target else "")
    plot_profile(pd.read_csv(OUT / f"profile_{tag}.csv"), tag, prep(outcome, exclude_target).id.nunique())

if __name__ == "__main__":
    if sys.argv[1:2] == ["--replot"]:
        for o in sys.argv[2:] or ["hyp_new", "flair", "adc"]:
            replot(o); replot(o, exclude_target=True)
    else:
        for o in sys.argv[1:] or ["hyp_new", "flair", "adc"]:
            main(o)
            main(o, exclude_target=True)
