"""Investigation (WM ADC/FLAIR) step 7: power-law kinetic fit (code/04_kinetic_model.py, unchanged)
on the cleaned tissue definitions from inv_wm_04_anat.py (bins in results/investigations/wm_flair/anat_bins.parquet).

Reports effect_60 / effect_10 at 26 weeks for the median patient exactly as code/11_sensitivity.py.
Usage: XLA_FLAGS=--xla_force_host_platform_device_count=3 python code/inv_wm_07_kinetic.py STRATUM:OUTCOME [...]
Output: results/investigations/wm_flair/kinetic_<stratum>_<outcome>.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("km", ROOT / "code" / "04_kinetic_model.py")
km = importlib.util.module_from_spec(spec)
spec.loader.exec_module(km)
RES = ROOT / "results" / "investigations" / "wm_flair"
RES.mkdir(parents=True, exist_ok=True)


def design(stratum, outcome):
    B = pd.read_parquet(RES / "anat_bins.parquet")
    b = B[(B.stratum == stratum) & (B.outcome == outcome)].copy()
    o = "adc" if outcome.startswith("adc") else "flair"
    b = b.rename(columns={"y_mean": f"{o}_mean", "y_std": f"{o}_std", "y_count": f"{o}_count",
                          "weeks": "weeks_since_rt_end"})
    b["tissue0"] = 2   # single tissue: b_wm term is inert
    return km.load_design(o, min_dist=10.0, exclude_target=True, tissue=(2,), bins=b), o


def run(stratum, outcome, chains=3, warmup=800, samples=800):
    b, o = design(stratum, outcome)
    kw = km.arrays(b, o)
    y = b[f"{o}_mean"].values
    m = km.fit(kw, y, float(np.nanstd(y)), warmup=warmup, samples=samples, chains=chains, ab_fixed=2.0, shape="power")
    s = {k: np.asarray(v) for k, v in m.get_samples().items()}
    K26 = (1 - np.exp(-s["kon"] * 26)) * (s["P"] + (1 - s["P"]) * np.exp(-s["koff"] * 26))
    S10 = (10 / 60) ** s["gamma"]
    e60, e10 = s["A_pop"] * K26, s["A_pop"] * K26 * S10
    q = lambda v: [float(np.median(v)), float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))]
    from numpyro.diagnostics import summary as nsum
    diag = nsum({k: v for k, v in m.get_samples(group_by_chain=True).items() if k in km.SUMMARY})
    r = {"stratum": stratum, "outcome": outcome, "n_patients": int(kw["n_pid"]), "n_scans": int(kw["n_scan"]),
         "n_bins": len(b), "effect_60": q(e60), "effect_10": q(e10),
         **{k: q(s[k]) for k in ("A_pop", "gamma", "kon", "P", "sd_A", "b_dist") if k in s},
         "max_rhat": float(max(np.max(v["r_hat"]) for v in diag.values())),
         "min_neff": float(min(np.min(v["n_eff"]) for v in diag.values()))}
    json.dump(r, open(RES / f"kinetic_{stratum}_{outcome}.json", "w"), indent=1)
    print(json.dumps(r), flush=True)
    return r


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        st, oc = arg.split(":")
        run(st, oc)
