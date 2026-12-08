"""Kinetics investigation, step 6: add scan-level amplitude noise (A_ik = A_i K(t) e^{omega u_ik}).

Stage-1 per-scan slopes show scan-to-scan amplitude variation within patients beyond bin-level
noise (tau_within ~ 35 x1e-6 mm^2/s on a mean slope of ~70). The paper's model has no such term,
so any scan-level deviation must be explained by K(t) or by the bin likelihood, which can make the
time course look better determined than it is. Refit with the term:
 (a) full-data fits: {static, step, loglin, rise, turnover} x {lognormal (pooled), free (within-patient only)}
 (b) next-scan CV (forward/backward) for static/step/loglin/turnover with the term.
Output: results/investigations/kinetics/scanre_fits.json, scanre_cv.csv, scanre_cv_summary.csv
"""
import json

import numpy as np
import pandas as pd

import inv_kinetics_common as C
import inv_kinetics_cv as CV

KEYS = ("kon", "r", "P", "m_early", "theta", "A_pop", "sd_A", "omega", "gamma", "b_dist", "sig_bin", "nu")


def q(v):
    return {"median": float(np.median(v)), "q05": float(np.quantile(v, .05)), "q95": float(np.quantile(v, .95))}


def main():
    b = C.design()
    y = b.adc_mean.values
    scale = float(np.nanstd(y))
    kw = C.arrays(b)
    fits = {}
    from numpyro.diagnostics import summary as nsum
    for kt in ("static", "step", "loglin", "rise", "turnover"):
        for amp in ("lognormal", "free"):
            if kt == "static" and amp == "free":
                continue
            m = C.fit(kw, y, scale, seed=2, warmup=700, samples=700, chains=2, ktype=kt, amp=amp, scan_re=True)
            s = C.samples(m)
            dg = nsum({k: v for k, v in m.get_samples(group_by_chain=True).items() if k in KEYS})
            fits[f"{kt}_{amp}"] = {**{k: q(s[k]) for k in KEYS if k in s},
                                   "max_rhat": float(max(np.max(v["r_hat"]) for v in dg.values() if np.isfinite(np.max(v["r_hat"]))))}
            print(kt, amp, json.dumps({k: [round(v["median"], 3), round(v["q05"], 3), round(v["q95"], 3)]
                                       for k, v in fits[f"{kt}_{amp}"].items() if isinstance(v, dict) and k in
                                       ("kon", "r", "P", "m_early", "theta", "omega", "sd_A", "gamma")}),
                  "rhat", round(fits[f"{kt}_{amp}"]["max_rhat"], 3), flush=True)
            json.dump(fits, open(C.OUT / "scanre_fits.json", "w"), indent=1)
    specs = [{"name": f"{k}_re", "ktype": k, "scan_re": True} for k in ("static", "step", "loglin", "turnover")]
    r = CV.next_scan_cv(b, y, specs)
    r.to_csv(C.OUT / "scanre_cv.csv", index=False)
    s = CV.summarise(r)
    s.to_csv(C.OUT / "scanre_cv_summary.csv", index=False)
    print(s.to_string(), flush=True)


if __name__ == "__main__":
    main()
