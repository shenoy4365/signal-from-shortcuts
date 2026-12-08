"""Kinetics investigation, step 2 (real data, ADC GM-like, SyN, outside target).

(a) Full-data fits of alternative time parameterisations x patient-amplitude distributions,
    including 'free' (unpooled) amplitudes, which identify the time course from within-patient
    contrasts only.
(b) The paper's patient-grouped 5-fold CV for the new variants.
(c) Next-scan CV (forward: fu1 -> fu2; backward: fu2 -> fu1) for the same variants, plus
    population-only predictions (z ~ N(0,1)) for reference.
Output: results/investigations/kinetics/realfit_*.json, realcv_*.csv
Usage: python code/inv_kinetics_02_realcv.py [--der rigid]
"""
import argparse
import json

import numpy as np
import pandas as pd

import inv_kinetics_common as C
import inv_kinetics_cv as CV

SPECS = [
    {"name": "static", "ktype": "static"},
    {"name": "turnover", "ktype": "turnover"},
    {"name": "rise", "ktype": "rise"},
    {"name": "step", "ktype": "step"},
    {"name": "loglin", "ktype": "loglin"},
    {"name": "static_normal", "ktype": "static", "amp": "normal"},
    {"name": "step_normal", "ktype": "step", "amp": "normal"},
    {"name": "loglin_normal", "ktype": "loglin", "amp": "normal"},
]
POP = [{"name": "static_pop", "ktype": "static"}, {"name": "turnover_pop", "ktype": "turnover"}]
KEYS = ("kon", "r", "P", "m_early", "theta", "A_pop", "sd_A", "gamma", "b_dist", "sig_bin", "nu")


def q(v):
    return {"median": float(np.median(v)), "q05": float(np.quantile(v, .05)), "q95": float(np.quantile(v, .95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--der", default="syn")
    ap.add_argument("--skip-fits", action="store_true")
    ap.add_argument("--skip-paper", action="store_true")
    a = ap.parse_args()
    der = C.SYN if a.der == "syn" else C.RIG
    tag = a.der
    b = C.design(der=der)
    y = b.adc_mean.values
    scale = float(np.nanstd(y))
    print(f"{len(b)} bins, {b.id.nunique()} patients, {b.scan.nunique()} scans", flush=True)
    if not a.skip_fits:
        fits = {}
        kw = C.arrays(b)
        for kt in ("static", "turnover", "rise", "step", "loglin"):
            for amp in ("lognormal", "normal", "free"):
                if kt == "static" and amp == "free":
                    continue
                m = C.fit(kw, y, scale, seed=1, warmup=800, samples=800, chains=2, ktype=kt, amp=amp)
                s = C.samples(m)
                from numpyro.diagnostics import summary as nsum
                dg = nsum({k: v for k, v in m.get_samples(group_by_chain=True).items() if k in KEYS})
                ex = m.get_extra_fields()
                fits[f"{kt}_{amp}"] = {**{k: q(s[k]) for k in KEYS if k in s},
                                       "max_rhat": float(max(np.max(v["r_hat"]) for v in dg.values())),
                                       "divergences": int(np.sum(np.asarray(ex.get("diverging", np.zeros(1)))))}
                print(kt, amp, json.dumps({k: round(v["median"], 3) for k, v in fits[f"{kt}_{amp}"].items() if isinstance(v, dict)}),
                      "rhat", round(fits[f"{kt}_{amp}"]["max_rhat"], 3), flush=True)
        json.dump(fits, open(C.OUT / f"realfit_{tag}.json", "w"), indent=1)
    rows = []
    if not a.skip_paper:
        r = CV.paper_cv(b, y, SPECS)
        rows.append(r)
        print(CV.summarise(r).to_string(), flush=True)
    r = CV.next_scan_cv(b, y, SPECS + POP)
    rows.append(r)
    allr = pd.concat(rows)
    allr.to_csv(C.OUT / f"realcv_{tag}.csv", index=False)
    s = CV.summarise(allr)
    s.to_csv(C.OUT / f"realcv_summary_{tag}.csv", index=False)
    print(s.to_string(), flush=True)


if __name__ == "__main__":
    main()
