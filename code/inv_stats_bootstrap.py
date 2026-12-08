"""Patient-level (cluster) bootstrap of the primary population model, to check whether the posterior
credible interval of the 60 Gy / 10 Gy effect has frequentist width consistent with between-patient
resampling (a check of the n/8 effective-sample assumption and of the likelihood's independence assumption).

Each replicate resamples the 60 patients with replacement (duplicates get new ids and new scan ids), refits
the model with a short chain (default 400/400, 1 chain), and stores the posterior median of effect_60,
effect_10, gamma, sd_A. Compare: SD of bootstrap medians vs the full-data posterior SD (from <variant>_full_post).
Usage: python code/inv_stats_bootstrap.py <variant> [--B 40]
Output: results/investigations/stats/model/boot_<variant>.csv
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ism", ROOT / "code" / "inv_stats_model.py")
ism = importlib.util.module_from_spec(spec); spec.loader.exec_module(ism)
spec = importlib.util.spec_from_file_location("isr", ROOT / "code" / "inv_stats_run.py")
isr = importlib.util.module_from_spec(spec); spec.loader.exec_module(isr)
OUT = ROOT / "results" / "investigations" / "stats" / "model"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--B", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    opt = dict(isr.VARIANTS[a.variant])
    b = ism.design()
    pids = np.array(sorted(b.id.unique()))
    rng = np.random.default_rng(a.seed)
    path = OUT / f"boot_{a.variant}.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for r in range(len(rows), a.B):
        draw = rng.choice(pids, len(pids), replace=True)
        parts = []
        for j, p in enumerate(draw):
            g = b[b.id == p].copy()
            g["id"] = 100000 + j
            g["scan"] = g["id"].astype(str) + "_" + g.tp
            parts.append(g)
        bb = pd.concat(parts, ignore_index=True)
        bb["pid_idx"] = pd.factorize(bb.id)[0]; bb["scan_idx"] = pd.factorize(bb.scan)[0]
        m, _ = ism.fit(bb, None, seed=r, warmup=400, samples=400, chains=1, **opt)
        s = {k: np.asarray(v) for k, v in m.get_samples().items()}
        e = ism.effects(s, opt["re"])
        rows.append({"rep": r, "effect_60": float(np.median(e["effect_60"])), "effect_10": float(np.median(e["effect_10"])),
                     "gamma": float(np.median(s["gamma"])), "sd_A": float(np.median(s["sd_A"])),
                     "post_sd_effect_60": float(np.std(e["effect_60"]))})
        pd.DataFrame(rows).to_csv(path, index=False)
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
