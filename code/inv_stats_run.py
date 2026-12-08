"""Driver: full-data fits and patient-grouped CV for model variants of inv_stats_model.py.

Usage: python code/inv_stats_run.py <variant> [--cv] [--full] [--folds 5] [--der derived_syn] [--no-pd]
Variants (name -> options):
  base        lognormal, no covariates, n/8            (paper's primary model, refit)
  n4, n16     as base with n/4 and n/16
  scanre      base + scan-level random effect on the amplitude
  cov_norm    lognormal + 13 baseline covariates, beta ~ N(0, 0.5)
  cov_hs      lognormal + 13 covariates, regularised horseshoe
  add         additive normal random effect (sign-free), no covariates
  add_cov     additive + 13 covariates, normal prior
  add_scanre  additive + scan-level random effect
Output: results/investigations/stats/model/<variant>_{full.json,full_post.npz,cv.csv,cv.json}
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ism", ROOT / "code" / "inv_stats_model.py")
ism = importlib.util.module_from_spec(spec); spec.loader.exec_module(ism)
import numpy as np
import pandas as pd
from numpyro.diagnostics import summary as nsum

OUT = ROOT / "results" / "investigations" / "stats" / "model"
OUT.mkdir(parents=True, exist_ok=True)
VARIANTS = {
    "base": dict(re="lognormal"), "n4": dict(re="lognormal", neff=4.0), "n16": dict(re="lognormal", neff=16.0),
    "n1": dict(re="lognormal", neff=1.0),
    "scanre": dict(re="lognormal", scan_re=True), "cov_norm": dict(re="lognormal", prior="normal"),
    "cov_hs": dict(re="lognormal", prior="horseshoe"), "add": dict(re="normal"),
    "add_cov": dict(re="normal", prior="normal"), "add_scanre": dict(re="normal", scan_re=True),
    "add_n16": dict(re="normal", neff=16.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--der", default="derived_syn")
    ap.add_argument("--no-pd", action="store_true")
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--samples", type=int, default=600)
    ap.add_argument("--chains", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    opt = dict(VARIANTS[a.variant])
    use_x = opt.get("prior", "none") != "none"
    tag = a.variant + ("_rigid" if a.der == "derived" else "") + ("_nopd" if a.no_pd else "")
    b = ism.design(a.der, a.no_pd)
    ids = pd.factorize(b.id)[1].values
    if a.full:
        t0 = time.time()
        X = ism.covariates(ids) if use_x else None
        m, scale = ism.fit(b, X, seed=1, warmup=a.warmup, samples=a.samples, chains=a.chains, **opt)
        s = {k: np.asarray(v) for k, v in m.get_samples().items()}
        eff = ism.effects(s, opt["re"])
        q = lambda v: [float(np.median(v)), float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))]
        res = {"variant": a.variant, "opt": opt, "n_bins": len(b), "n_pid": len(ids), "seconds": time.time() - t0,
               **{k: q(v) for k, v in eff.items()},
               **{k: q(s[k]) for k in ("A_pop", "sd_A", "gamma", "kon", "P", "sig_bin", "nu", "tau_s") if k in s}}
        res["P_effect60_gt0"] = float(np.mean(eff["effect_60"] > 0))
        if "beta" in s:
            res["beta"] = {f: q(s["beta"][:, j]) for j, f in enumerate(ism.FEATS)}
            res["beta_P_gt0"] = {f: float(np.mean(s["beta"][:, j] > 0)) for j, f in enumerate(ism.FEATS)}
        gc = m.get_samples(group_by_chain=True)
        d = nsum({k: v for k, v in gc.items() if k in ("A_pop", "sd_A", "gamma", "kon", "P", "tau_s", "beta")})
        res["rhat_max"] = float(max(np.max(v["r_hat"]) for v in d.values()))
        res["neff_min"] = float(min(np.min(v["n_eff"]) for v in d.values()))
        # patient-level amplitude posterior (for sensitivity-vs-outcome analyses)
        z = s["z"]
        lin = (np.asarray(X) @ s["beta"].T).T if "beta" in s else 0.0
        if opt["re"] == "lognormal":
            logA = np.log(np.abs(s["A_pop"]))[:, None] + lin + s["sd_A"][:, None] * z
            Ai = s["A_pop"][:, None] * np.exp(lin + s["sd_A"][:, None] * z)
        else:
            Ai = s["A_pop"][:, None] + lin + s["sd_A"][:, None] * z
            logA = None
        np.savez(OUT / f"{tag}_full_post.npz", ids=ids, z=z, A_i=Ai, **{k: s[k] for k in ("A_pop", "sd_A", "gamma", "kon", "P", "koff") if k in s},
                 **({"beta": s["beta"]} if "beta" in s else {}), **({"tau_s": s["tau_s"]} if "tau_s" in s else {}))
        json.dump(res, open(OUT / f"{tag}_full.json", "w"), indent=1)
        print(json.dumps(res), flush=True)
    if a.cv:
        pids = np.array(sorted(b.id.unique()))
        rng = np.random.default_rng(0)
        fold_of = dict(zip(rng.permutation(pids), np.arange(len(pids)) % a.folds))
        b["fold"] = b.id.map(fold_of)
        rows, cov = [], []
        for f in range(a.folds):
            t0 = time.time()
            tr = b[b.fold != f].reset_index(drop=True); te = b[b.fold == f].reset_index(drop=True)
            for d_ in (tr, te):
                d_["pid_idx"] = pd.factorize(d_.id)[0]; d_["scan_idx"] = pd.factorize(d_.scan)[0]
            Xtr = ism.covariates(pd.factorize(tr.id)[1].values) if use_x else None
            # standardise test covariates with the TRAINING moments (no leakage)
            if use_x:
                fr = pd.read_csv(ROOT / "results" / "investigations" / "stats" / "features_baseline.csv")
                fr["log_gtv_ml"] = np.log(fr.gtv_ml_t0)
                fr = fr.set_index("id")[ism.FEATS]
                trf = fr.loc[pd.factorize(tr.id)[1].values]
                tef = fr.loc[pd.factorize(te.id)[1].values].fillna(trf.median())
                trf = trf.fillna(trf.median())
                Xtr = ((trf - trf.mean()) / trf.std()).values.astype(np.float32)
                Xte = ((tef - trf.mean()) / trf.std()).values.astype(np.float32)
            else:
                Xte = None
            m, _ = ism.fit(tr, Xtr, seed=f, warmup=500, samples=500, chains=1, **opt)
            sc = ism.heldout_scores(m, te, Xte, re=opt["re"], neff=opt.get("neff", 8.0), scan_re=opt.get("scan_re", False), seed=f)
            for pid_, lp in zip(sc["pid"], sc["lppd_pat"]):
                rows.append({"fold": f, "id": int(pid_), "lppd": float(lp)})
            cov.append({"fold": f, "cov_bin90": sc["cov_bin90"], "cov_scan90": sc["cov_scan90"], "n_scan": sc["n_scan_eval"],
                        "pit": sc["pit_scan"].tolist()})
            print(f"fold {f}: lppd={np.sum(sc['lppd_pat']):.1f} cov_bin={sc['cov_bin90']:.3f} cov_scan={sc['cov_scan90']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{tag}_cv.csv", index=False)
        nb = sum(c["n_scan"] for c in cov)
        allpit = np.concatenate([c["pit"] for c in cov])
        out = {"lppd": float(pd.DataFrame(rows).lppd.sum()),
               "cov_bin90": float(np.mean([c["cov_bin90"] for c in cov])),
               "cov_scan90": float(sum(c["cov_scan90"] * c["n_scan"] for c in cov) / nb), "n_scan": nb,
               "pit_scan_frac_lt05": float(np.mean(allpit < 0.05)), "pit_scan_frac_gt95": float(np.mean(allpit > 0.95)),
               "folds": cov}
        json.dump(out, open(OUT / f"{tag}_cv.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k != "folds"}), flush=True)


if __name__ == "__main__":
    main()
