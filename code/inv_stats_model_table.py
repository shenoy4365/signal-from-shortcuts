"""Summary table of the hierarchical-model variants of the statistical review (stats.md, section B4).

For each variant of code/inv_stats_run.py: held-out lppd (patient-grouped 5-fold CV, quadrature over z_i), its
difference from the paper model ('base') with a paired SE over patients (SD of the per-patient lppd difference x
sqrt(n), as in inv_stats_figures.py), 90% predictive-interval coverage for bins and for scan dose slopes, and the
full-data posterior medians (90% CrI) of the 60 Gy and 10 Gy effects, gamma, sd_A, A_pop, max R-hat and
P(effect_60 > 0).
Inputs:  results/investigations/stats/model/<variant>_full.json, <variant>_cv.json, <variant>_cv.csv
Output:  results/investigations/stats/model_comparison_table.csv
Usage:   python code/inv_stats_model_table.py [--out PATH]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "results" / "investigations" / "stats" / "model"
M.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "results" / "investigations" / "stats" / "model_comparison_table.csv"
VS = ["base", "n4", "n16", "n1", "scanre", "cov_norm", "cov_hs", "add", "add_cov", "add_scanre", "add_n16"]


def ci(x, nd):
    m, lo, hi = x
    return f"{m:.{nd}f} ({lo:.{nd}f}-{hi:.{nd}f})"


def build():
    base = pd.read_csv(M / "base_cv.csv").set_index("id").lppd
    rows = []
    for v in VS:
        f = json.load(open(M / f"{v}_full.json"))
        cj = json.load(open(M / f"{v}_cv.json"))
        cv = pd.read_csv(M / f"{v}_cv.csv").set_index("id").lppd
        d = cv - base.loc[cv.index]
        rows.append({"variant": v, "lppd": round(cj["lppd"], 1), "d_vs_base": round(d.sum(), 1),
                     "se": round(d.std() * np.sqrt(len(d)), 1),
                     "cov_bin90": round(cj["cov_bin90"], 3), "cov_scan90": round(cj["cov_scan90"], 3),
                     "eff60": ci(f["effect_60"], 0), "eff10": ci(f["effect_10"], 1), "gamma": ci(f["gamma"], 2),
                     "sdA": ci(f["sd_A"], 2), "Apop": int(round(f["A_pop"][0])), "rhat": round(f["rhat_max"], 3),
                     "P60": round(f["P_effect60_gt0"], 3)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    t = build()
    t.to_csv(a.out, index=False)
    print(t.to_string(index=False))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
