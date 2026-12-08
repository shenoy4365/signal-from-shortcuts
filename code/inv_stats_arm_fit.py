"""Refit the paper model (lognormal) and the additive model on each fractionation arm separately.
Output: results/investigations/stats/model/arm_fits.json"""
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ism", ROOT / "code" / "inv_stats_model.py"); ism = importlib.util.module_from_spec(spec); spec.loader.exec_module(ism)
b0 = ism.design()
res = {}
q = lambda v: [float(np.median(v)), float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))]
for arm, sub in (("std_not_15fx", b0[b0.n_fx != 15]), ("hypo_40_15", b0[b0.n_fx == 15])):
    sub = sub.reset_index(drop=True).copy()
    sub["pid_idx"] = pd.factorize(sub.id)[0]; sub["scan_idx"] = pd.factorize(sub.scan)[0]
    for re in ("lognormal", "normal"):
        m, _ = ism.fit(sub, None, seed=3, warmup=600, samples=600, chains=2, re=re)
        s = {k: np.asarray(v) for k, v in m.get_samples().items()}
        e = ism.effects(s, re)
        res[f"{arm}|{re}"] = {"n_pid": int(sub.id.nunique()), "effect_60": q(e["effect_60"]), "effect_10": q(e["effect_10"]),
                              "gamma": q(s["gamma"]), "sd_A": q(s["sd_A"]), "P_effect60_gt0": float(np.mean(e["effect_60"] > 0))}
        print(arm, re, res[f"{arm}|{re}"], flush=True)
json.dump(res, open(ROOT / "results/investigations/stats/model/arm_fits.json", "w"), indent=1)
