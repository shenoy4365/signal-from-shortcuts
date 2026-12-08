"""Patient-grouped cross-validation of dose-response shapes and baselines (Aim 1).

Models (all share the free per-scan offset c_ik, so only within-scan dose contrasts are scored):
  null      : no dose effect (mu = c_ik)
  binned    : non-parametric benchmark. Weighted least squares with one coefficient per
              EQD2 band x time window (12 x 4 = 48 coefficients) + distance term. A flexible,
              assumption-light reference ("how much structure is there to explain at all").
  static    : A_i * (EQD2/60)^gamma, no time course (K = 1)
  linear    : A_i * (EQD2/60)   * K(t)       (model of 04_kinetic_model.py)
  power     : A_i * (EQD2/60)^g * K(t)
  emax      : A_i * Emax(EQD2)  * K(t)
Held-out scoring: patients are split into 5 folds. For each held-out scan the offset c_ik is
re-estimated from that scan (inverse-variance weighted mean of y - mu_dose) for every model,
patient sensitivity is unknown (z ~ N(0, 1) drawn per posterior sample), and the score is the
voxel-count-weighted RMSE of the residuals and, for the Bayesian models, the log pointwise
predictive density (lppd, higher is better).
Output: results/aim1_model_comparison/cv_<tag>.csv and summary_<tag>.csv
Usage: python code/07_model_comparison.py --outcome adc --tissue gm [--der data/derived_syn]
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("km", ROOT / "code" / "04_kinetic_model.py")
km = importlib.util.module_from_spec(spec)
spec.loader.exec_module(km)
import jax.numpy as jnp
from scipy.special import logsumexp
from scipy.stats import t as student_t

OUT = ROOT / "results" / "aim1_model_comparison"
EQ_BANDS = np.array([0, 4, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 80.0])
T_WIN = np.array([-5, 10, 22, 35, 200.0])
AB = 2.0


def eqd2(b):
    return b.dose_mean * (b.dose_mean / b.n_fx + AB) / (2 + AB)


def scan_center(r, w, scan):
    """Subtract each scan's weighted mean (the re-estimated offset c_ik)."""
    df = pd.DataFrame({"r": r * w, "w": w, "s": scan})
    g = df.groupby("s")[["r", "w"]].transform("sum")
    return r - g.r.values / g.w.values


def binned_design(b):
    e = eqd2(b).values
    i = np.clip(np.searchsorted(EQ_BANDS, e, side="right") - 1, 0, len(EQ_BANDS) - 2)
    j = np.clip(np.searchsorted(T_WIN, b.t_mid.values, side="right") - 1, 0, len(T_WIN) - 2)
    X = np.zeros((len(b), (len(EQ_BANDS) - 1) * (len(T_WIN) - 1) + 1))
    X[np.arange(len(b)), i * (len(T_WIN) - 1) + j] = 1.0
    X[:, -1] = np.exp(-b.dist_gtv_mean.values / 15.0)
    return X


def fit_binned(tr, te, y_tr, y_te, w_tr):
    X_tr, X_te = binned_design(tr), binned_design(te)
    # within-scan: centre X and y by scan (fixed scan effects), weighted
    Xc = np.column_stack([scan_center(X_tr[:, k], w_tr, tr.scan.values) for k in range(X_tr.shape[1])])
    yc = scan_center(y_tr, w_tr, tr.scan.values)
    sw = np.sqrt(w_tr)
    beta = np.linalg.lstsq(Xc * sw[:, None], yc * sw, rcond=None)[0]
    return X_te @ beta


def posterior_predict(mcmc, kw_te, shape, rng, n_draw=400):
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    idx = rng.choice(len(s["A_pop"]), n_draw, replace=False)
    D, nfx, t = (np.asarray(kw_te[k]) for k in ("D", "nfx", "t"))
    dmm, pid = np.asarray(kw_te["dist_mm"]), np.asarray(kw_te["pid"])
    mus, sds, nus = [], [], []
    for i in idx:
        e = D * (D / nfx + AB) / (2 + AB)
        x = np.clip(e, 1e-3, None) / 60.0
        if shape == "linear":
            S = x
        elif shape in ("power", "static"):
            S = x ** s["gamma"][i]
        else:
            S = (e / (e + s["ed50"][i])) * (60 + s["ed50"][i]) / 60
        tt = np.clip(t, 0, None)
        K = (1 - np.exp(-s["kon"][i] * tt)) * (s["P"][i] + (1 - s["P"][i]) * np.exp(-s["koff"][i] * tt))
        if shape == "static":
            K = np.ones_like(tt)
        z = rng.standard_normal(pid.max() + 1)
        A = s["A_pop"][i] * np.exp(s["sd_A"][i] * z[pid]) * (1.0 + s["b_wm"][i] * np.asarray(kw_te["wm"]))  # class multiplier, as in 04
        mus.append(A * S * K + s["b_dist"][i] * np.exp(-dmm / 15.0))
        sds.append(np.sqrt(s["sig_bin"][i] ** 2 + np.asarray(kw_te["s_within"]) ** 2 / (np.asarray(kw_te["n_vox"]) / km.N_EFF_FACTOR)))
        nus.append(s["nu"][i])
    return np.array(mus), np.array(sds), np.array(nus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", default="adc")
    ap.add_argument("--tissue", default="gm", choices=["gm", "wm", "both"])
    ap.add_argument("--der", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default="null,binned,static,linear,power,emax")
    ap.add_argument("--extra-filter", default="", help="pandas query applied to bins (sensitivity analyses)")
    ap.add_argument("--tag-suffix", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tissue = {"both": (2, 3), "gm": (2,), "wm": (3,)}[a.tissue]
    b = km.load_design(a.outcome, exclude_target=True, tissue=tissue, der=a.der)
    if a.extra_filter:
        b = b.query(a.extra_filter).reset_index(drop=True)
        b["pid_idx"] = pd.factorize(b.id)[0]
        b["scan_idx"] = pd.factorize(b.scan)[0]
    tag = f"{a.outcome}_{a.tissue}" + ("_syn" if a.der and "syn" in a.der else "") + a.tag_suffix
    y_all = b[f"{a.outcome}_mean"].values
    scale = float(np.nanstd(y_all))
    pids = np.array(sorted(b.id.unique()))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(rng.permutation(pids), np.arange(len(pids)) % a.folds))
    b["fold"] = b.id.map(fold_of)
    print(f"{tag}: {len(b)} bins, {len(pids)} patients, {b.scan.nunique()} scans", flush=True)
    rows = []
    for f in range(a.folds):
        tr = b[b.fold != f].reset_index(drop=True)
        te = b[b.fold == f].reset_index(drop=True)
        for d in (tr, te):
            d["pid_idx"] = pd.factorize(d.id)[0]
            d["scan_idx"] = pd.factorize(d.scan)[0]
        y_tr, y_te = tr[f"{a.outcome}_mean"].values, te[f"{a.outcome}_mean"].values
        w_tr, w_te = tr[f"{a.outcome}_count"].values.astype(float), te[f"{a.outcome}_count"].values.astype(float)
        for mname in a.models.split(","):
            lppd = np.nan
            if mname == "null":
                mu = np.zeros_like(y_te)
            elif mname == "binned":
                mu = fit_binned(tr, te, y_tr, y_te, w_tr)
            else:
                kw_tr, kw_te = km.arrays(tr, a.outcome), km.arrays(te, a.outcome)
                m = km.fit(kw_tr, y_tr, scale, seed=f, warmup=500, samples=500, chains=1, ab_fixed=AB, shape=mname)
                mus, sds, nus = posterior_predict(m, kw_te, mname, np.random.default_rng(f))
                # re-estimate the per-scan offset for each draw (inverse-variance weighted)
                res = y_te[None, :] - mus
                wt = 1.0 / sds ** 2
                cs = np.stack([pd.DataFrame({"r": res[i] * wt[i], "w": wt[i], "s": te.scan.values})
                               .groupby("s")[["r", "w"]].transform("sum").pipe(lambda g: (g.r / g.w).values)
                               for i in range(len(mus))])
                ll = student_t.logpdf(y_te[None, :], nus[:, None], loc=mus + cs, scale=sds)
                lppd = float(np.sum(logsumexp(ll, axis=0) - np.log(len(mus))))
                mu = np.mean(mus, 0)
            r = scan_center(y_te - mu, w_te, te.scan.values)
            rmse = float(np.sqrt(np.sum(w_te * r ** 2) / np.sum(w_te)))
            rows.append({"fold": f, "model": mname, "rmse": rmse, "lppd": lppd, "n_bins": len(te),
                         "n_patients": te.id.nunique()})
            print(f"  fold {f} {mname:7s} rmse={rmse:.4g} lppd={lppd:.1f}", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"cv_{tag}.csv", index=False)
    null = r[r.model == "null"].set_index("fold").rmse
    r["r2_within"] = 1 - (r.rmse / r.fold.map(null)) ** 2
    s = r.groupby("model").agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), lppd=("lppd", lambda x: x.sum(min_count=1)),
                               r2_within=("r2_within", "mean"), r2_sd=("r2_within", "std")).sort_values("rmse")
    s.to_csv(OUT / f"summary_{tag}.csv")
    print(s.to_string(), flush=True)


if __name__ == "__main__":
    main()
