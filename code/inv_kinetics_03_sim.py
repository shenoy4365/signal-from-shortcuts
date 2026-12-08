"""Kinetics investigation, step 3: can the real design distinguish kinetic from static at all?

Simulate ADC GM-like bins at the real design (same patients, scans, times, dose/distance bins, voxel
counts and within-bin SDs; SyN analysis set) from a known truth, then run
  * the paper's 5-fold patient-grouped CV (static vs turnover),
  * the next-scan CV (forward and backward; static vs turnover, patient z from the other scan),
  * the stage-1 within-patient pair test (fu2 - fu1 slope difference: sign test, Wilcoxon),
and record whether each procedure prefers the kinetic model.
Truths:
  fitted        : posterior medians of the paper's primary fit (turnover, lognormal sd_A = 1.26)
  fitted_lowvar : same mean amplitude E[A], sd_A = 0.3 (what if patients were similar?)
  rise_strong   : rise only (P = 1), kon = 0.04/wk (tau 25 wk; K 0.18 -> 0.8 across observed times), sd_A = 1.26
  static        : posterior medians of the static fit (false-positive calibration)
Output: results/investigations/kinetics/sim_<truth>.csv
Usage: python code/inv_kinetics_03_sim.py --truth fitted --reps 8
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro import handlers
from scipy import stats

import inv_kinetics_common as C
import inv_kinetics_cv as CV

BASE = {"A_pop": 73.2, "sd_A": 1.258, "gamma": 0.683, "b_dist": -74.3, "sig_bin": 16.6, "nu": 3.0}
TRUTHS = {
    "fitted": ("turnover", {**BASE, "kon": 0.0874, "r": 0.310, "P": 0.464}),
    "fitted_lowvar": ("turnover", {**BASE, "A_pop": 154.0, "sd_A": 0.3, "kon": 0.0874, "r": 0.310, "P": 0.464}),
    "rise_strong": ("rise", {**BASE, "A_pop": 90.0, "kon": 0.04}),
    "static": ("static", {"A_pop": 42.8, "sd_A": 1.265, "gamma": 0.545, "b_dist": -70.5, "sig_bin": 16.9, "nu": 3.04}),
}
SPECS = [{"name": "static", "ktype": "static"}, {"name": "turnover", "ktype": "turnover"}]


def simulate(b, ktype, truth, seed):
    kw = C.arrays(b)
    scale = float(np.nanstd(b.adc_mean.values))
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    cond = {k: jnp.array(v) for k, v in truth.items()}
    cond["z"] = jax.random.normal(k1, (kw["n_pid"],))
    cond["c"] = jax.random.normal(k2, (kw["n_scan"],)) * scale
    tr = handlers.trace(handlers.seed(handlers.condition(C.model, cond), k3)).get_trace(
        **kw, scale=scale, ktype=ktype, amp="lognormal")
    return np.asarray(tr["y"]["value"])


def pair_test(b, y):
    bb = b.copy()
    bb["adc_mean"] = y
    st = C.scan_slopes(bb, gamma=0.68, b_dist=-74.3)
    nsc = st.groupby("id").size()
    pr = st[st.id.isin(nsc[nsc == 2].index)].pivot(index="id", columns="tp", values=["slope", "t_mid"])
    d = pr["slope"]["t2"] - pr["slope"]["t1"]
    early = pr["t_mid"]["t1"] < 10
    out = {"pair_npos": int((d > 0).sum()), "pair_n": len(d), "pair_wilcoxon_p": float(stats.wilcoxon(d).pvalue),
           "pair_sign_p": float(stats.binomtest(int((d > 0).sum()), len(d)).pvalue),
           "pair_early_npos": int((d[early] > 0).sum()), "pair_early_n": int(early.sum()),
           "fu1fu2_spearman": float(stats.spearmanr(pr["slope"]["t1"], pr["slope"]["t2"])[0])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="fitted", choices=list(TRUTHS))
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=0)
    a = ap.parse_args()
    ktype, truth = TRUTHS[a.truth]
    b = C.design()
    rows = []
    for rep in range(a.seed0, a.seed0 + a.reps):
        t0 = time.time()
        y = simulate(b, ktype, truth, 1000 + rep)
        r = {"truth": a.truth, "rep": rep, **pair_test(b, y)}
        cv = pd.concat([CV.paper_cv(b, y, SPECS, seed=rep), CV.next_scan_cv(b, y, SPECS, seed=rep)])
        s = CV.summarise(cv)
        for _, q in s.iterrows():
            r[f"{q.design}_{q.model}_r2"] = q.r2_within
            r[f"{q.design}_{q.model}_lppd"] = q.lppd
        rows.append(r)
        pd.DataFrame(rows).to_csv(C.OUT / f"sim_{a.truth}_{a.seed0}.csv", index=False)
        print(a.truth, rep, f"{time.time() - t0:.0f}s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
