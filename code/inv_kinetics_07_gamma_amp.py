"""Kinetics investigation, step 7: does the dose-response exponent depend on how amplitude
variation is structured? (Side check prompted by step 6: with free per-scan amplitudes gamma moved.)

Student-t (nu=3) IRLS profile over gamma (alpha/beta = 2 Gy) of
  y = c_scan + a_unit * (EQD2/60)^gamma + b * exp(-d/15)
with a_unit = one common amplitude / one per patient / one per scan. Per-scan amplitudes use only
within-scan dose contrasts for the shape, which is the cleanest shape estimate.
Output: results/investigations/kinetics/gamma_profiles.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

import inv_kinetics_common as C

NU = 3.0
GRID = np.round(np.concatenate([np.arange(0.1, 2.01, 0.1), [2.5, 3.0]]), 2)


def dev(b, y, v, g, unit):
    e = b.dose_mean.values * (b.dose_mean.values / b.n_fx.values + 2) / 4
    S = (np.clip(e, 1e-3, None) / 60) ** g
    n = len(b)
    Xc = np.zeros((n, b.scan_idx.max() + 1)); Xc[np.arange(n), b.scan_idx.values] = 1
    if unit == "common":
        Xa = S[:, None]
    else:
        col = b.pid_idx.values if unit == "patient" else b.scan_idx.values
        Xa = np.zeros((n, col.max() + 1)); Xa[np.arange(n), col] = S
    X = np.column_stack([Xc, Xa, np.exp(-b.dist_gtv_mean.values / 15)])
    w = 1 / v
    for _ in range(20):
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        r2 = (y - X @ beta) ** 2 / v
        w = (NU + 1) / (NU + r2) / v
    res = (y - X @ beta) / np.sqrt(v)
    return float(-2 * np.sum(stats.t.logpdf(res, NU) - 0.5 * np.log(v))), float(beta[-1])


def main():
    rows = []
    for der, lab in ((C.SYN, "syn"), (C.RIG, "rigid")):
        b = C.reindex(C.design(der=der))
        y = b.adc_mean.values.astype(float)
        v = 16.6 ** 2 + b.adc_std.fillna(b.adc_std.median()).values ** 2 / (b.adc_count.values / C.N_EFF)
        for unit in ("common", "patient", "scan"):
            for g in GRID:
                d, bd = dev(b, y, v, g, unit)
                rows.append({"data": lab, "unit": unit, "gamma": g, "dev": d, "b_dist": bd})
    r = pd.DataFrame(rows)
    r["ddev"] = r.dev - r.groupby(["data", "unit"]).dev.transform("min")
    r.to_csv(C.OUT / "gamma_profiles.csv", index=False)
    for (d, u), g in r.groupby(["data", "unit"]):
        best = g.loc[g.dev.idxmin()]
        ci = g[g.ddev <= 3.84].gamma
        print(f"{d:6s} {u:8s} gamma_hat={best.gamma:.1f} (approx 95% {ci.min():.1f}-{ci.max():.1f}), b_dist={best.b_dist:.1f}")


if __name__ == "__main__":
    main()
