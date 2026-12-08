"""Generalised version of the power-law kinetic model (code/04_kinetic_model.py) for the statistical review.

Variants (all keep the paper's mean structure c_ik + A * S(EQD2) * K(t) + b * exp(-d/15)):
  re      = 'lognormal' : A_i = A_pop * exp(x_i beta + sd_A z_i)       (paper; all patients share A_pop's sign)
            'normal'    : A_i = A_pop + x_i beta + sd_A z_i             (additive; allows negative sensitivity)
  prior   = 'none' | 'normal' (beta ~ N(0, 0.5) log-scale / N(0, 0.5 s_y) additive) | 'horseshoe' (regularised)
  neff    = voxels per effective sample (paper: 8)
  scan_re = True: extra scan-level deviation of the amplitude, A_ik = A_i * exp(tau u_ik) (lognormal) or
            A_i + tau u_ik (normal) -- a dose-effect random effect at the scan level, which absorbs scan-specific
            spatially-correlated structure that the bin-level likelihood treats as independent.
Held-out scoring (patient-grouped K-fold, 07_model_comparison-style offsets): for every held-out patient the
log predictive density of ALL of that patient's bins jointly, integrating the unknown z_i by Gauss-Hermite
quadrature (30 nodes) for each posterior draw, and re-estimating each scan's offset c_ik (weighted mean). This
is the right score for patient-level covariates (bin-wise lppd ignores that a patient's bins share z_i).
Also: coverage of 90% posterior-predictive intervals for (a) bins and (b) the per-scan dose slope statistic of
code/16_patient_slopes.py, on held-out patients (z, u drawn from their population distributions).
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("km", ROOT / "code" / "04_kinetic_model.py")
km = importlib.util.module_from_spec(spec); spec.loader.exec_module(km)

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from scipy.special import logsumexp
from scipy.stats import t as student_t

AB = 2.0
FEATS = ["age", "female", "who_ps", "hypofx_40_15", "bmi", "log_gtv_ml", "edema_ml", "gtv_abs_midline_mm",
         "deep_csf_frac", "sulcal_csf_frac", "contra_flair_z3_frac", "mean_brain_dose", "adc_gm_t0"]


def design(der="derived_syn", no_pd=False):
    b = km.load_design("adc", exclude_target=True, tissue=(2,), der=ROOT / "data" / der)
    if no_pd:
        b = b[b.rano_t0_to_tk != "Progressive Disease (PD)"].reset_index(drop=True)
        b["pid_idx"] = pd.factorize(b.id)[0]; b["scan_idx"] = pd.factorize(b.scan)[0]
    return b


def covariates(ids, feats=FEATS):
    f = pd.read_csv(ROOT / "results" / "investigations" / "stats" / "features_baseline.csv")
    f["log_gtv_ml"] = np.log(f.gtv_ml_t0)
    f = f.set_index("id").loc[list(ids), feats]
    f = f.fillna(f.median())
    return ((f - f.mean()) / f.std()).values.astype(np.float32)


def model(D, nfx, t, dist_mm, pid, scan, n_pid, n_scan, s_within, n_vox, scan_pid=None, X=None, y=None, scale=1.0,
          re="lognormal", prior="none", neff=8.0, scan_re=False):
    kon = numpyro.sample("kon", dist.LogNormal(jnp.log(0.15), 1.0))
    r = numpyro.sample("r", dist.Beta(1.5, 3.0))
    koff = numpyro.deterministic("koff", kon * r)
    P = numpyro.sample("P", dist.Beta(1.5, 1.5))
    g = numpyro.sample("gamma", dist.LogNormal(0.0, 0.5))
    A_pop = numpyro.sample("A_pop", dist.Normal(0.0, 2.0 * scale))
    if re == "lognormal":
        sd_A = numpyro.sample("sd_A", dist.HalfNormal(0.5))
    else:
        sd_A = numpyro.sample("sd_A", dist.HalfNormal(2.0 * scale))
    z = numpyro.sample("z", dist.Normal(0, 1).expand([n_pid]))
    lin = 0.0
    if X is not None and prior != "none":
        p = X.shape[1]
        unit = 1.0 if re == "lognormal" else scale
        if prior == "normal":
            beta = numpyro.sample("beta", dist.Normal(0.0, 0.5 * unit).expand([p]))
        else:  # regularised horseshoe (Piironen & Vehtari 2017), expect ~2 relevant of p
            tau0 = 2.0 / (p - 2.0) / jnp.sqrt(n_pid) * unit
            tau = numpyro.sample("hs_tau", dist.HalfCauchy(tau0))
            lam = numpyro.sample("hs_lam", dist.HalfCauchy(1.0).expand([p]))
            c2 = numpyro.sample("hs_c2", dist.InverseGamma(2.0, 2.0 * unit ** 2))   # slab scale ~ unit, df 4
            lt = jnp.sqrt(c2 * lam ** 2 / (c2 + tau ** 2 * lam ** 2))
            bz = numpyro.sample("hs_bz", dist.Normal(0, 1).expand([p]))
            beta = numpyro.deterministic("beta", bz * tau * lt)
        lin = X @ beta
    if re == "lognormal":
        A_i = A_pop * jnp.exp(lin + sd_A * z)
    else:
        A_i = A_pop + lin + sd_A * z
    A = A_i[pid]
    if scan_re:
        tau_s = numpyro.sample("tau_s", dist.HalfNormal(0.5 if re == "lognormal" else scale))
        u = numpyro.sample("u", dist.Normal(0, 1).expand([n_scan]))
        A = A * jnp.exp(tau_s * u[scan]) if re == "lognormal" else A + tau_s * u[scan]
    c = numpyro.sample("c", dist.Normal(0.0, 2.0 * scale).expand([n_scan]))
    b_dist = numpyro.sample("b_dist", dist.Normal(0.0, scale))
    sig = numpyro.sample("sig_bin", dist.HalfNormal(scale))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))
    eqd2 = D * (D / nfx + AB) / (2.0 + AB)
    S = (jnp.clip(eqd2, 1e-3, None) / 60.0) ** g
    tt = jnp.clip(t, 0.0, None)
    K = (1 - jnp.exp(-kon * tt)) * (P + (1 - P) * jnp.exp(-koff * tt))
    mu = c[scan] + A * S * K + b_dist * jnp.exp(-dist_mm / 15.0)
    sd = jnp.sqrt(sig ** 2 + s_within ** 2 / (n_vox / neff))
    numpyro.sample("y", dist.StudentT(nu, mu, sd), obs=y)


def kwargs(b):
    kw = km.arrays(b, "adc")
    kw.pop("wm")
    return kw


def fit(b, X=None, seed=0, warmup=500, samples=500, chains=1, **opt):
    kw = kwargs(b)
    y = b.adc_mean.values
    scale = float(np.nanstd(y))
    m = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=warmup, num_samples=samples, num_chains=chains,
             chain_method="sequential", progress_bar=False)
    m.run(jax.random.PRNGKey(seed), **kw, X=None if X is None else jnp.array(X), y=jnp.array(y), scale=scale, **opt)
    return m, scale


def effects(s, re):
    K26 = (1 - np.exp(-s["kon"] * 26)) * (s["P"] + (1 - s["P"]) * np.exp(-s["koff"] * 26))
    e60 = s["A_pop"] * K26
    return {"effect_60": e60, "effect_10": e60 * (10 / 60) ** s["gamma"]}


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(30)
GH_LW = np.log(GH_W / GH_W.sum())


def heldout_scores(m, te, X_te, re="lognormal", neff=8.0, scan_re=False, n_draw=200, seed=0, gamma_stat=0.6):
    """Patient-joint lppd (z integrated by quadrature; u by Monte Carlo if scan_re) and 90% coverage."""
    rng = np.random.default_rng(seed)
    s = {k: np.asarray(v) for k, v in m.get_samples().items()}
    idx = rng.choice(len(s["A_pop"]), n_draw, replace=False)
    y = te.adc_mean.values
    D, nfx, t = te.dose_mean.values, te.n_fx.values, te.t_mid.values
    dmm = te.dist_gtv_mean.values
    sw = te.adc_std.fillna(te.adc_std.median()).values
    nv = te.adc_count.values.astype(float)
    pid = te.pid_idx.values; scan = te.scan_idx.values
    e = D * (D / nfx + AB) / (2 + AB)
    x = np.clip(e, 1e-3, None) / 60.0
    tt = np.clip(t, 0, None)
    n_pid = pid.max() + 1
    n_scan = scan.max() + 1
    # weights for offset re-estimation
    lp_pat = np.zeros((n_draw, n_pid))
    sim_stats, cover_bins = [], []
    # design for slope statistic
    ee = np.clip(e, 0, None)
    for j, i in enumerate(idx):
        S = x ** s["gamma"][i]
        K = (1 - np.exp(-s["kon"][i] * tt)) * (s["P"][i] + (1 - s["P"][i]) * np.exp(-s["koff"][i] * tt))
        sd = np.sqrt(s["sig_bin"][i] ** 2 + sw ** 2 / (nv / neff))
        lin = X_te @ s["beta"][i] if (X_te is not None and "beta" in s) else np.zeros(n_pid)
        u = rng.standard_normal(n_scan) if scan_re else np.zeros(n_scan)
        ts = s["tau_s"][i] if scan_re else 0.0
        bd = s["b_dist"][i] * np.exp(-dmm / 15.0)
        wt = 1.0 / sd ** 2
        # quadrature over z for each patient: A_i(z) evaluated at all nodes
        if re == "lognormal":
            Az = s["A_pop"][i] * np.exp(lin[:, None] + s["sd_A"][i] * GH_X[None, :])          # n_pid x Q
            Ab = Az[pid] * np.exp(ts * u[scan])[:, None]
        else:
            Az = s["A_pop"][i] + lin[:, None] + s["sd_A"][i] * GH_X[None, :]
            Ab = Az[pid] + (ts * u[scan])[:, None]
        mu = Ab * (S * K)[:, None] + bd[:, None]                                         # n_bin x Q
        res = y[:, None] - mu
        num = np.zeros((n_scan, mu.shape[1])); den = np.zeros(n_scan)
        np.add.at(num, scan, res * wt[:, None]); np.add.at(den, scan, wt)
        cs = (num / den[:, None])[scan]
        ll = student_t.logpdf(y[:, None], s["nu"][i], loc=mu + cs, scale=sd[:, None])
        llp = np.zeros((n_pid, mu.shape[1])); np.add.at(llp, pid, ll)
        lp_pat[j] = logsumexp(llp + GH_LW[None, :], axis=1)
        # posterior-predictive simulation for coverage (one z per patient)
        zz = rng.standard_normal(n_pid)
        Ai = s["A_pop"][i] * np.exp(lin + s["sd_A"][i] * zz) if re == "lognormal" else s["A_pop"][i] + lin + s["sd_A"][i] * zz
        Ab1 = Ai[pid] * np.exp(ts * u[scan]) if re == "lognormal" else Ai[pid] + ts * u[scan]
        mu1 = Ab1 * S * K + bd
        yrep = mu1 + sd * student_t.rvs(s["nu"][i], size=len(y), random_state=rng)
        # residual after re-estimated offset, for bins (observed and replicated)
        r_obs = y - mu1; r_rep = yrep - mu1
        for r_ in (r_obs, r_rep):
            pass
        num1 = np.zeros(n_scan); np.add.at(num1, scan, r_obs * wt)
        num2 = np.zeros(n_scan); np.add.at(num2, scan, r_rep * wt)
        cover_bins.append((r_obs - (num1 / den)[scan], r_rep - (num2 / den)[scan]))
        sim_stats.append(yrep)
    lppd_pat = logsumexp(lp_pat, axis=0) - np.log(n_draw)
    # bin coverage: compare observed within-scan residual with the predictive distribution of replicated ones
    ro = np.array([c[0] for c in cover_bins]); rr = np.array([c[1] for c in cover_bins])
    # predictive interval for the centred observation: y_c ~ mu_c + noise; use quantiles of (mu1_c + noise_c)
    # = (r_obs - r_rep) shift: y_c_obs vs y_c_rep. Equivalent: rank of 0 within (r_obs - r_rep) across draws
    d = ro - rr     # = y_c - yrep_c per draw (offset-centred)
    lo, hi = np.quantile(d, 0.05, axis=0), np.quantile(d, 0.95, axis=0)
    cov_bin = float(np.mean((lo <= 0) & (0 <= hi)))
    # scan slope statistic coverage
    Y = np.array(sim_stats)
    cov_scan, pit = [], []
    for k in np.unique(scan):
        mk = scan == k
        if mk.sum() < 6:
            continue
        Xs = np.column_stack([np.ones(mk.sum()), (ee[mk] / 60) ** gamma_stat, np.exp(-dmm[mk] / 15)])
        w = np.sqrt(nv[mk])
        Pm = np.linalg.pinv(Xs * w[:, None])[1]
        obs = Pm @ (y[mk] * w)
        reps = (Y[:, mk] * w[None, :]) @ Pm
        q = np.quantile(reps, [0.05, 0.95])
        cov_scan.append(q[0] <= obs <= q[1]); pit.append(np.mean(reps < obs))
    return {"lppd_pat": lppd_pat, "pid": pd.factorize(te.id)[1].values, "cov_bin90": cov_bin,
            "cov_scan90": float(np.mean(cov_scan)), "pit_scan": np.array(pit), "n_scan_eval": len(cov_scan)}
