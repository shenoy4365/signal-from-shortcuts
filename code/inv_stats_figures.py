"""Summary figures and bootstrap summary for the statistical review.
Output: results/investigations/stats/fig_model_variants.png, fig_ppc_bootstrap.png, bootstrap_summary.json"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
M = OUT / "model"
VS = ["base", "n4", "n16", "n1", "scanre", "cov_norm", "cov_hs", "add", "add_cov", "add_scanre", "add_n16"]
LAB = {"base": "paper model (lognormal, n/8)", "n4": "n/4", "n16": "n/16", "n1": "n/1 (no autocorr.)",
       "scanre": "+ scan-level RE", "cov_norm": "+13 covariates, normal", "cov_hs": "+13 covariates, horseshoe",
       "add": "additive RE (sign-free)", "add_cov": "additive +13 covariates", "add_scanre": "additive + scan RE",
       "add_n16": "additive, n/16"}


def main():
    base = pd.read_csv(M / "base_cv.csv").set_index("id").lppd
    rows = []
    for v in VS:
        f = json.load(open(M / f"{v}_full.json")); cv = pd.read_csv(M / f"{v}_cv.csv").set_index("id").lppd
        cj = json.load(open(M / f"{v}_cv.json"))
        d = cv - base.loc[cv.index]
        rows.append({"v": v, **{k: f[k] for k in ("effect_60", "effect_10", "gamma")}, "dl": d.sum(), "se": d.std() * np.sqrt(len(d)),
                     "cov_scan": cj["cov_scan90"], "cov_bin": cj["cov_bin90"]})
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
    for i, r in enumerate(rows):
        for a, k in ((ax[0], "effect_60"), (ax[1], "effect_10"), (ax[2], "gamma")):
            m, lo, hi = r[k]
            a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color="#0f7c86" if r["v"] == "base" else "#c47a12", capsize=3)
        ax[3].errorbar(r["dl"], i, xerr=1.96 * r["se"], fmt="s", color="#444", capsize=3)
    ax[0].set_yticks(range(len(rows))); ax[0].set_yticklabels([LAB[r["v"]] for r in rows], fontsize=8)
    ax[0].set_title("effect 60 Gy, 26 wk (x1e-6 mm2/s)", fontsize=9); ax[1].set_title("effect 10 Gy, 26 wk", fontsize=9)
    ax[2].set_title("dose exponent gamma", fontsize=9); ax[2].axvline(1, color="grey", lw=0.6)
    ax[3].set_title("held-out patient lppd vs paper model (±1.96 SE)", fontsize=9); ax[3].axvline(0, color="grey", lw=0.6)
    for a in ax[:2]:
        a.axvline(0, color="grey", lw=0.6)
    ax[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(OUT / "fig_model_variants.png", dpi=130)

    # bootstrap + PPC
    res = {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for j, v in enumerate(("base", "add")):
        p = M / f"boot_{v}.csv"
        if not p.exists():
            continue
        b = pd.read_csv(p)
        f = json.load(open(M / f"{v}_full.json"))
        post = np.load(M / f"{v}_full_post.npz")
        K26 = (1 - np.exp(-post["kon"] * 26)) * (post["P"] + (1 - post["P"]) * np.exp(-post["koff"] * 26))
        e60 = post["A_pop"] * K26
        e10 = e60 * (10 / 60) ** post["gamma"]
        res[v] = {"B": len(b), "boot_sd_effect60": float(b.effect_60.std()), "post_sd_effect60": float(np.std(e60)),
                  "ratio_sd60": float(b.effect_60.std() / np.std(e60)),
                  "boot_sd_effect10": float(b.effect_10.std()), "post_sd_effect10": float(np.std(e10)),
                  "ratio_sd10": float(b.effect_10.std() / np.std(e10)),
                  "boot_pct_ci90_effect60": [float(b.effect_60.quantile(0.05)), float(b.effect_60.quantile(0.95))],
                  "boot_pct_ci90_effect10": [float(b.effect_10.quantile(0.05)), float(b.effect_10.quantile(0.95))],
                  "post_ci90_effect60": f["effect_60"][1:], "post_ci90_effect10": f["effect_10"][1:],
                  "boot_frac_effect60_le0": float((b.effect_60 <= 0).mean()),
                  "boot_gamma_quantiles": b.gamma.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist(),
                  "boot_frac_gamma_gt1": float((b.gamma > 1).mean())}
        ax[j].scatter(b.gamma, b.effect_10 / b.effect_60, s=14, color="#0f7c86")
        ax[j].set(xlabel="bootstrap gamma (posterior median)", ylabel="effect_10 / effect_60", title=f"patient bootstrap, {v} (B={len(b)})")
    ppc = json.load(open(OUT / "ppc_summary.json"))
    keys = [k for k in ppc if k.endswith("|new")]
    ax[2].errorbar([ppc[k]["n_pos_median"] for k in keys], range(len(keys)),
                   xerr=[[ppc[k]["n_pos_median"] - ppc[k]["n_pos_90"][0] for k in keys], [ppc[k]["n_pos_90"][1] - ppc[k]["n_pos_median"] for k in keys]],
                   fmt="o", color="#c47a12", capsize=3)
    ax[2].axvline(ppc["observed"]["n_pos"], color="r", lw=1)
    ax[2].set_yticks(range(len(keys))); ax[2].set_yticklabels([LAB[k.split("|")[0]] for k in keys], fontsize=7)
    ax[2].set(xlabel="patients with positive slope (of 60)", title="PPC, new patients (red = observed)")
    fig.tight_layout(); fig.savefig(OUT / "fig_ppc_bootstrap.png", dpi=130)
    json.dump(res, open(OUT / "bootstrap_summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
