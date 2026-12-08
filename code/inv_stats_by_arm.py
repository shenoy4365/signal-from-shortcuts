"""Model-free patient-slope tests by fractionation arm (stats.md, B3 "By fractionation arm").

Arms: 40.05 Gy/15 fx (n_fx == 15, "arm40/15", n = 17) vs all other schedules ("armstd", n = 43; 38 on 60 Gy/30).
Per-patient slopes come from code/inv_stats_slopes.py (load, patient_slopes; same filters as the primary test).
Sections written, in order:
  1. arm composition: per-arm medians of patient covariates (outcomes_patient_table.csv, grouped by hypofx_40_15)
  2. for rigid ('derived') and SyN ('derived_syn') data, all scans / RANO-PD scans excluded, paper WLS slope
     ((EQD2/60)^0.6, '0.6') and per-scan Spearman: n positive / n, Wilcoxon p and median within each arm, and the
     between-arm Mann-Whitney p
  3. standard arm only: Spearman rho of the model-free slope and of the baseline-adjusted (ANCOVA) slope with
     WHO PS, log GTV volume, GTV distance from the midline and age (outcomes_patient_table.csv)
  4. follow-up time (weeks since RT end) per analysed scan, by arm (slopes_primary_scans.csv)
  5. SyN, min distance to GTV 10/20/30 mm: robust per-scan statistics (partial Spearman, with exp(-d/15) or
     distance-band adjustment; WLS with distance bands; equal-weight WLS) by arm
Inputs:  data/derived{,_syn}/bins.parquet; results/investigations/stats/outcomes_patient_table.csv,
         slopes_primary_scans.csv
Output:  results/investigations/stats/by_arm.txt
Usage:   python code/inv_stats_by_arm.py [--out PATH]
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "investigations" / "stats"
S.mkdir(parents=True, exist_ok=True)
OUT = S / "by_arm.txt"
spec = importlib.util.spec_from_file_location("isl", ROOT / "code" / "inv_stats_slopes.py")
isl = importlib.util.module_from_spec(spec); spec.loader.exec_module(isl)


def split(b, **kw):
    """Patient slopes split into (standard arm, 40.05/15 arm)."""
    _, p = isl.patient_slopes(b, **kw)
    hypo = b.groupby("id").n_fx.first().loc[p.index] == 15
    return p[~hypo], p[hypo]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    T = pd.read_csv(S / "outcomes_patient_table.csv").set_index("id")
    L = []
    comp = ["age", "who_ps", "log_gtv_ml", "mean_weeks", "n_scans", "mean_eqd2_analysed"]
    L.append(f"arm composition: {T.groupby('hypofx_40_15')[comp].median().round(2).to_dict('index')}")
    for der in ("derived", "derived_syn"):
        for no_pd in (False, True):
            b = isl.load(der=der, no_pd=no_pd)
            for stat, kw in (("0.6", {}), ("spearman", dict(rank="spearman"))):
                s, h = split(b, **kw)
                L.append(f"{der} {'noPD' if no_pd else 'all'} {stat} armstd {(s > 0).sum()}/{len(s)} "
                         f"wil={wilcoxon(s).pvalue:.3g} med={np.median(s):.3g} | arm40/15 {(h > 0).sum()}/{len(h)} "
                         f"wil={wilcoxon(h).pvalue:.3g} med={np.median(h):.3g} | between-arm MW p={mannwhitneyu(s, h).pvalue:.3g}")
    std = T[T.hypofx_40_15 == 0]
    for c in ("who_ps", "log_gtv_ml", "gtv_abs_midline_mm", "age"):
        r1, r2 = spearmanr(std.slope, std[c]), spearmanr(std.slope_ancova, std[c])
        L.append(f"std arm only: slope vs {c} rho={r1[0]:.2f} p={r1[1]:.3f} | ancova rho={r2[0]:.2f} p={r2[1]:.3f}")
    sc = pd.read_csv(S / "slopes_primary_scans.csv")
    sc["hypofx_40_15"] = sc.id.map(T.hypofx_40_15)
    L.append(str(sc.groupby("hypofx_40_15").weeks.describe()))
    for md in (10.0, 20.0, 30.0):
        b = isl.load(der="derived_syn", min_dist=md)
        for kw in ({"rank": "partial_spearman"}, {"rank": "partial_spearman", "dist": "bands"},
                   {"gamma": 0.6, "dist": "bands"}, {"gamma": 0.6, "weight": "equal"}):
            s, h = split(b, **kw)
            L.append(f"SyN mindist {md} {kw} std {(s > 0).sum()}/{len(s)} wil={wilcoxon(s).pvalue:.3g} | "
                     f"40/15 {(h > 0).sum()}/{len(h)} wil={wilcoxon(h).pvalue:.3g} | MW p={mannwhitneyu(s, h).pvalue:.3g}")
    txt = "\n".join(L) + "\n"
    Path(a.out).write_text(txt)
    print(txt, end="")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
