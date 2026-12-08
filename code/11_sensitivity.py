"""Sensitivity analyses for the Aim 1 kinetic model (one refit per analysis choice).

Each configuration refits the chosen dose shape (default: power) on normal brain
(dose < 85% of prescription, >= 10 mm from the t0 GTV) and records the population
dose-response at two reference points:
  effect_60 = A_pop * S(60 Gy EQD2) * K(26 wk)   (S(60) = 1)
  effect_10 = A_pop * S(10 Gy EQD2) * K(26 wk)
Configurations:
  base        : as in the main fit
  csf6        : only voxels >= 6 mm from baseline CSF (tests CSF partial volume / atrophy)
  no_pd       : drop follow-ups labelled RANO progressive disease (tumour-growth contamination)
  dist20      : only bins >= 20 mm from the t0 GTV
  ab3         : alpha/beta = 3 Gy instead of 2 Gy
  syn         : follow-ups deformably registered to baseline (08_syn_register.py)
  syn_csf6    : syn + >= 6 mm from CSF
Output: results/aim1_sensitivity/sens_<outcome>_<tissue>_<shape>.json and forest_*.png
Usage: python code/11_sensitivity.py --outcome adc --tissue gm --shape power
"""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


km = load("km", "04_kinetic_model.py")
vt = load("vt", "02_voxel_tables.py")
OUT = ROOT / "results" / "aim1_sensitivity"


def rebin(der, min_dist_csf):
    """Re-aggregate voxel tables keeping only voxels >= min_dist_csf mm from baseline CSF."""
    cache = Path(der) / f"bins_csf{min_dist_csf:g}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    scans = pd.read_csv(Path(der) / "scans.csv")
    out = []
    for p in sorted((Path(der) / "voxels").glob("*.parquet")):
        v = pd.read_parquet(p)
        v = v[v.dist_csf >= min_dist_csf]
        if len(v):
            out.append(vt.binned(v, scans[scans.id == v.id.iloc[0]].to_dict("records")))
    b = pd.concat(out, ignore_index=True)
    b.to_parquet(cache, index=False)
    return b


def run(outcome, tissue, shape, bins, ab, min_dist=10.0, label=""):
    b = km.load_design(outcome, min_dist=min_dist, exclude_target=True, tissue=tissue, bins=bins)
    kw = km.arrays(b, outcome)
    y = b[f"{outcome}_mean"].values
    m = km.fit(kw, y, float(np.nanstd(y)), warmup=600, samples=600, chains=2, ab_fixed=ab, shape=shape)
    s = {k: np.asarray(v) for k, v in m.get_samples().items()}
    K26 = (1 - np.exp(-s["kon"] * 26)) * (s["P"] + (1 - s["P"]) * np.exp(-s["koff"] * 26))
    if shape == "static":
        K26 = np.ones_like(K26)
    S10 = (10 / 60) ** s["gamma"] if "gamma" in s else (10 / (10 + s["ed50"])) * (60 + s["ed50"]) / 60 if "ed50" in s else 10 / 60
    e60, e10 = s["A_pop"] * K26, s["A_pop"] * K26 * S10
    q = lambda v: [float(np.median(v)), float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))]
    r = {"label": label, "n_patients": int(kw["n_pid"]), "n_scans": int(kw["n_scan"]), "n_bins": len(b),
         "effect_60": q(e60), "effect_10": q(e10), **{k: q(s[k]) for k in ("A_pop", "gamma", "kon", "P", "sd_A") if k in s}}
    print(json.dumps(r), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", default="adc")
    ap.add_argument("--tissue", default="gm", choices=["gm", "wm"])
    ap.add_argument("--shape", default="power")
    ap.add_argument("--only", default="", help="comma list of configurations to run")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tissue = {"gm": (2,), "wm": (3,)}[a.tissue]
    der, syn = ROOT / "data" / "derived", ROOT / "data" / "derived_syn"
    base = pd.read_parquet(der / "bins.parquet")
    cfg = {
        "base": lambda: run(a.outcome, tissue, a.shape, base, 2.0, label="base"),
        "csf6": lambda: run(a.outcome, tissue, a.shape, rebin(der, 6), 2.0, label=">=6 mm from CSF"),
        "no_pd": lambda: run(a.outcome, tissue, a.shape, base[base.rano_t0_to_tk != "Progressive Disease (PD)"], 2.0,
                             label="exclude RANO-PD scans"),
        "dist20": lambda: run(a.outcome, tissue, a.shape, base, 2.0, min_dist=20.0, label=">=20 mm from GTV"),
        "ab3": lambda: run(a.outcome, tissue, a.shape, base, 3.0, label="alpha/beta = 3 Gy"),
    }
    if (syn / "bins.parquet").exists():
        sb = pd.read_parquet(syn / "bins.parquet")
        cfg["syn"] = lambda: run(a.outcome, tissue, a.shape, sb, 2.0, label="deformable registration (SyN)")
        cfg["syn_csf6"] = lambda: run(a.outcome, tissue, a.shape, rebin(syn, 6), 2.0, label="SyN + >=6 mm from CSF")
        cfg["syn_no_pd"] = lambda: run(a.outcome, tissue, a.shape, sb[sb.rano_t0_to_tk != "Progressive Disease (PD)"],
                                       2.0, label="SyN + exclude RANO-PD")
    if a.outcome == "logjac":   # log-Jacobian exists only in the SyN tables
        cfg = {k: v for k, v in cfg.items() if k.startswith("syn")}
    keys = a.only.split(",") if a.only else list(cfg)
    tag = f"{a.outcome}_{a.tissue}_{a.shape}"
    path = OUT / f"sens_{tag}.json"
    res = json.load(open(path)) if path.exists() else {}
    for k in keys:
        try:
            res[k] = cfg[k]()
        except Exception as e:  # keep going overnight; record the failure
            res[k] = {"label": k, "error": repr(e)}
            print(k, "failed:", e, flush=True)
        json.dump(res, open(path, "w"), indent=1)
    ok = [(k, v) for k, v in res.items() if "effect_60" in v]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.45 * len(ok) + 1.4), sharey=True)
    for ax, key, title in ((axes[0], "effect_60", "effect at 60 Gy EQD2, 26 wk"), (axes[1], "effect_10", "effect at 10 Gy EQD2, 26 wk")):
        for i, (k, v) in enumerate(ok):
            m, lo, hi = v[key]
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color="#0f7c86" if k == "base" else "#c47a12", capsize=3)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(title, fontsize=9)
    axes[0].set_yticks(range(len(ok)))
    axes[0].set_yticklabels([f"{v['label']} (n={v['n_patients']})" for k, v in ok], fontsize=8)
    fig.suptitle(f"Sensitivity analyses: {tag} (median, 90% CrI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"forest_{tag}.png", dpi=130)


if __name__ == "__main__":
    main()
