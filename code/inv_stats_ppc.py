"""Posterior-predictive check of between-patient heterogeneity: can the model reproduce the observed
distribution of model-free patient slopes (code/16 statistic), in particular 25/60 negative slopes?

For each model variant (results/investigations/stats/model/<v>_full_post.npz) and 300 posterior draws:
  'new'    : new patients (z ~ N(0,1), u ~ N(0,1)) on the observed design -> replicated data -> patient slopes
  'fitted' : the fitted z_i of the same patients (only for variants without scan RE)
Noise: Student-t with the fitted sig_bin, nu and s/sqrt(n/neff) (offsets do not matter: the slope regression
has an intercept). Reported: replicated n_pos, median slope, SD of slopes, vs observed; posterior-predictive p.
Output: results/investigations/stats/ppc_summary.json
"""
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("ism", ROOT / "code" / "inv_stats_model.py")
ism = importlib.util.module_from_spec(spec); spec.loader.exec_module(ism)
spec = importlib.util.spec_from_file_location("isr", ROOT / "code" / "inv_stats_run.py")
isr = importlib.util.module_from_spec(spec); spec.loader.exec_module(isr)


def slopes_matrix(b):
    """Return function mapping a (n_bin,) vector to per-patient voxel-weighted slopes, as code/16."""
    e = np.clip(b.dose_mean * (b.dose_mean / b.n_fx + 2) / 4, 0, None).values
    projs = []
    for (pid, tp), g in b.groupby(["id", "tp"]):
        if len(g) < 6:
            continue
        ix = g.index.values
        X = np.column_stack([np.ones(len(g)), (e[ix] / 60) ** 0.6, np.exp(-g.dist_gtv_mean.values / 15)])
        w = np.sqrt(g.adc_count.values.astype(float))
        projs.append((pid, ix, np.linalg.pinv(X * w[:, None])[1] * w, g.adc_count.sum()))
    pids = sorted(set(p for p, *_ in projs))

    def f(Y):  # Y: draws x bins
        out = np.zeros((Y.shape[0], len(pids)))
        for j, p in enumerate(pids):
            ss = [(Y[:, ix] @ P, n) for q, ix, P, n in projs if q == p]
            out[:, j] = sum(s * n for s, n in ss) / sum(n for _, n in ss)
        return out
    return f


def main():
    b = ism.design()
    f = slopes_matrix(b)
    obs = f(b.adc_mean.values[None, :])[0]
    res = {"observed": {"n_pos": int((obs > 0).sum()), "median": float(np.median(obs)), "sd": float(np.std(obs)),
                        "q10": float(np.quantile(obs, 0.1)), "q90": float(np.quantile(obs, 0.9))}}
    D, nfx, t = b.dose_mean.values, b.n_fx.values, b.t_mid.values
    e = D * (D / nfx + 2) / 4
    x = np.clip(e, 1e-3, None) / 60
    tt = np.clip(t, 0, None)
    sw = b.adc_std.fillna(b.adc_std.median()).values; nv = b.adc_count.values.astype(float)
    pid = b.pid_idx.values; scan = b.scan_idx.values
    rng = np.random.default_rng(0)
    for v in ("base", "n4", "n16", "n1", "scanre", "add", "add_scanre", "cov_norm", "add_cov"):
        p = OUT / "model" / f"{v}_full_post.npz"
        if not p.exists():
            continue
        opt = isr.VARIANTS[v]
        s = dict(np.load(p))
        js = json.load(open(OUT / "model" / f"{v}_full.json"))
        # sig_bin / nu medians from the json (posterior draws of these were not saved)
        sig, nu = js["sig_bin"][0], js["nu"][0]
        neff = opt.get("neff", 8.0)
        sd = np.sqrt(sig ** 2 + sw ** 2 / (nv / neff))
        for mode in ("new", "fitted"):
            if mode == "fitted" and opt.get("scan_re"):
                continue
            Ys = []
            for i in rng.choice(len(s["A_pop"]), 300, replace=False):
                S = x ** s["gamma"][i]
                K = (1 - np.exp(-s["kon"][i] * tt)) * (s["P"][i] + (1 - s["P"][i]) * np.exp(-s["koff"][i] * tt))
                if mode == "fitted":
                    Ai = s["A_i"][i]
                else:
                    z = rng.standard_normal(pid.max() + 1)
                    Ai = (s["A_pop"][i] * np.exp(s["sd_A"][i] * z) if opt["re"] == "lognormal"
                          else s["A_pop"][i] + s["sd_A"][i] * z)
                A = Ai[pid]
                if opt.get("scan_re"):
                    u = rng.standard_normal(scan.max() + 1)
                    A = A * np.exp(s["tau_s"][i] * u[scan]) if opt["re"] == "lognormal" else A + s["tau_s"][i] * u[scan]
                Ys.append(A * S * K + sd * student_t.rvs(nu, size=len(b), random_state=rng))
            R = f(np.array(Ys))
            npos = (R > 0).sum(1)
            res[f"{v}|{mode}"] = {"n_pos_median": float(np.median(npos)), "n_pos_90": [float(np.quantile(npos, 0.05)), float(np.quantile(npos, 0.95))],
                                  "ppp_n_pos_le_obs": float(np.mean(npos <= res["observed"]["n_pos"])),
                                  "median_slope": float(np.median(np.median(R, 1))),
                                  "sd_slope_median": float(np.median(R.std(1))),
                                  "ppp_sd_ge_obs": float(np.mean(R.std(1) >= res["observed"]["sd"])),
                                  "q10_median": float(np.median(np.quantile(R, 0.1, axis=1)))}
            print(v, mode, res[f"{v}|{mode}"], flush=True)
    json.dump(res, open(OUT / "ppc_summary.json", "w"), indent=1)
    print(json.dumps(res["observed"]))


if __name__ == "__main__":
    main()
