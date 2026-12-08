"""Model-free check: does each patient's within-scan change rise with local dose?

For every follow-up scan, a voxel-count-weighted least-squares fit of the bin means on
(EQD2/60)^0.6 plus exp(-dist/15 mm) and an intercept gives a dose slope (change per unit of
the concave dose variable, i.e. roughly the change at 60 Gy EQD2). Slopes are averaged per
patient (weights = number of voxels), then tested across patients (sign test and Wilcoxon
signed-rank), with the patient as the unit of inference.
Output: results/aim1_sensitivity/patient_slopes.csv and patient_slopes_summary.csv
Usage: python code/16_patient_slopes.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aim1_sensitivity"
# Tissue classes: tissue0 == 2 is the k-means class first called "GM-like", renamed class P (parenchymal);
# tissue0 == 3 ("WM-like") is renamed class B (CSF-boundary) after tissue QC (results/investigations/wm_flair.md).
SETS = [("adc", (2,), "derived", "ADC class P, rigid"), ("adc", (2,), "derived_syn", "ADC class P, SyN"),
        ("adc", (3,), "derived", "ADC class B, rigid"), ("adc", (3,), "derived_syn", "ADC class B, SyN"),
        ("flair", (2,), "derived_syn", "FLAIR class P, SyN"), ("flair", (3,), "derived_syn", "FLAIR class B, SyN"),
        ("logjac", (2,), "derived_syn", "log|J| class P, SyN"), ("logjac", (3,), "derived_syn", "log|J| class B, SyN")]


def signflip_p(x, n=20000, seed=0):
    """Two-sided sign-flip permutation p-value for the mean (patient as the unit)."""
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    flips = r.choice([-1.0, 1.0], size=(n, len(x)))
    null = np.abs((flips * x).mean(axis=1))
    return (1 + (null >= abs(x.mean()) - 1e-12).sum()) / (n + 1)


def slopes(outcome, tissue, der, no_pd=False):
    b = pd.read_parquet(ROOT / "data" / der / "bins.parquet")
    b = b[b.tissue0.isin(tissue) & (b.dist_gtv_mean >= 10) & (b[f"{outcome}_count"] >= 30) & (b.dose_mean < 0.85 * b.dose_presc)]
    if no_pd:
        b = b[b.rano_t0_to_tk != "Progressive Disease (PD)"]
    rows = []
    for (pid, tp), g in b.groupby(["id", "tp"]):
        if len(g) < 6:
            continue
        e = g.dose_mean * (g.dose_mean / g.n_fx + 2) / 4
        X = np.column_stack([np.ones(len(g)), (np.clip(e, 0, None) / 60) ** 0.6, np.exp(-g.dist_gtv_mean / 15)])
        w = np.sqrt(g[f"{outcome}_count"].values.astype(float))
        beta = np.linalg.lstsq(X * w[:, None], g[f"{outcome}_mean"].values * w, rcond=None)[0]
        rows.append({"id": pid, "tp": tp, "slope": beta[1], "n": g[f"{outcome}_count"].sum(),
                     "weeks": g.weeks_since_rt_end.iloc[0]})
    s = pd.DataFrame(rows)
    return s.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False).rename("slope").reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ, allp = [], []
    for outcome, tissue, der, label in SETS:
        for no_pd in (False, True):
            p = slopes(outcome, tissue, der, no_pd)
            pos = int((p.slope > 0).sum())
            lab = label + (", excl. RANO-PD" if no_pd else "")
            summ.append({"set": lab, "n_patients": len(p), "n_positive": pos, "median_slope": p.slope.median(),
                         "mean_slope": p.slope.mean(), "signflip_p": signflip_p(p.slope.values),
                         "sign_test_p": binomtest(pos, len(p)).pvalue, "wilcoxon_p": wilcoxon(p.slope).pvalue})
            allp.append(p.assign(set=lab))
    s = pd.DataFrame(summ)
    # Holm adjustment of the sign-flip p across the six SyN endpoint x class tests (no progression exclusion)
    fam = s.set.str.endswith("SyN")
    ps_ = s.loc[fam, "signflip_p"].sort_values()
    m = len(ps_)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(ps_.values)])
    s["signflip_p_holm"] = np.nan
    s.loc[ps_.index, "signflip_p_holm"] = np.minimum(adj, 1)
    s.to_csv(OUT / "patient_slopes_summary.csv", index=False)
    pd.concat(allp).to_csv(OUT / "patient_slopes.csv", index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
