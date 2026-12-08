"""Shared helpers for the kinetics / alpha-beta investigation (results/investigations/kinetics/).

Re-uses load_design / arrays from code/04_kinetic_model.py (imported, not modified) and adds a
flexible variant of its model:
  ktype  : 'static'   K = 1
           'turnover' K = (1-e^{-kon t})(P + (1-P) e^{-koff t})      (the paper's model)
           'rise'     K = 1 - e^{-kon t}                               (P = 1, no recovery)
           'step'     K = m_early for t_mid < T_STEP weeks, 1 otherwise (m_early ~ LogNormal(0, 1))
           'loglin'   K = (t / 26 wk)^theta, theta ~ N(0, 1)            (smooth monotone, 1 param)
  amp    : 'lognormal' A_i = A_pop exp(sd_A z_i)   (paper)  |  'normal' A_i = A_pop + sd_A' z_i
           (allows patients with negative dose slopes, which 25/60 per-patient slopes are)
  ab     : fixed (default 2 Gy) or free with LogNormal(log ab_mu, ab_sd) prior
Everything else (priors, Student-t likelihood, n_eff = n/8, free per-scan offsets) is as in 04.
"""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=3")
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "kinetics"
OUT.mkdir(parents=True, exist_ok=True)
SYN = str(ROOT / "data" / "derived_syn")
RIG = str(ROOT / "data" / "derived")
T_STEP = 10.0   # weeks from RT midpoint (~7 wk after RT end for 60/30)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


km = _load("km", "04_kinetic_model.py")
N_EFF = km.N_EFF_FACTOR


def design(der=SYN, outcome="adc", tissue=(2,), bins=None):
    b = km.load_design(outcome, exclude_target=True, tissue=tissue, der=der, bins=bins)
    return b


def reindex(d):
    d = d.reset_index(drop=True).copy()
    d["pid_idx"] = pd.factorize(d.id)[0]
    d["scan_idx"] = pd.factorize(d.scan)[0]
    return d


def K_np(t, ktype, p):
    t = np.clip(t, 0, None)
    if ktype == "static":
        return np.ones_like(t)
    if ktype == "turnover":
        return (1 - np.exp(-p["kon"] * t)) * (p["P"] + (1 - p["P"]) * np.exp(-p["kon"] * p["r"] * t))
    if ktype == "rise":
        return 1 - np.exp(-p["kon"] * t)
    if ktype == "step":
        return np.where(t < T_STEP, p["m_early"], 1.0)
    if ktype == "loglin":
        return (np.clip(t, 1.0, None) / 26.0) ** p["theta"]
    raise ValueError(ktype)


def model(D, nfx, t, dist_mm, pid, scan, n_pid, n_scan, s_within, n_vox, y=None, scale=1.0,
          ktype="turnover", amp="lognormal", ab_fixed=2.0, ab_mu=2.5, ab_sd=0.5, gamma_fixed=None,
          kon_mu=0.15, kon_sd=1.0, scan_re=False):
    if ab_fixed is None:
        ab = numpyro.sample("ab", dist.LogNormal(jnp.log(ab_mu), ab_sd))
    else:
        ab = jnp.array(ab_fixed)
    tt = jnp.clip(t, 0.0, None)
    if ktype == "static":
        K = jnp.ones_like(tt)
    elif ktype == "turnover":
        kon = numpyro.sample("kon", dist.LogNormal(jnp.log(kon_mu), kon_sd))
        r = numpyro.sample("r", dist.Beta(1.5, 3.0))
        P = numpyro.sample("P", dist.Beta(1.5, 1.5))
        K = (1 - jnp.exp(-kon * tt)) * (P + (1 - P) * jnp.exp(-kon * r * tt))
    elif ktype == "rise":
        kon = numpyro.sample("kon", dist.LogNormal(jnp.log(kon_mu), kon_sd))
        K = 1 - jnp.exp(-kon * tt)
    elif ktype == "step":
        m = numpyro.sample("m_early", dist.LogNormal(0.0, 1.0))
        K = jnp.where(tt < T_STEP, m, 1.0)
    elif ktype == "loglin":
        th = numpyro.sample("theta", dist.Normal(0.0, 1.0))
        K = (jnp.clip(tt, 1.0, None) / 26.0) ** th
    else:
        raise ValueError(ktype)
    A_pop = numpyro.sample("A_pop", dist.Normal(0.0, 2.0 * scale))
    z = numpyro.sample("z", dist.Normal(0, 1).expand([n_pid]))
    if amp == "lognormal":
        sd_A = numpyro.sample("sd_A", dist.HalfNormal(0.5))
        A = A_pop * jnp.exp(sd_A * z[pid])
    elif amp == "normal":
        sd_A = numpyro.sample("sd_A", dist.HalfNormal(2.0 * scale))
        A = A_pop + sd_A * z[pid]
    else:  # 'free': unpooled patient amplitudes -> K identified from within-patient contrasts only
        sd_A = numpyro.deterministic("sd_A", jnp.array(3.0 * scale))
        A = sd_A * z[pid]
    if scan_re:  # scan-level multiplicative amplitude noise: A_ik = A_i K(t) exp(omega u_ik)
        omega = numpyro.sample("omega", dist.HalfNormal(0.5))
        u = numpyro.sample("u", dist.Normal(0, 1).expand([n_scan]))
        A = A * jnp.exp(omega * u[scan])
    c = numpyro.sample("c", dist.Normal(0.0, 2.0 * scale).expand([n_scan]))
    b_dist = numpyro.sample("b_dist", dist.Normal(0.0, scale))
    sig = numpyro.sample("sig_bin", dist.HalfNormal(scale))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))
    if gamma_fixed is None:
        g = numpyro.sample("gamma", dist.LogNormal(0.0, 0.5))
    else:
        g = jnp.array(gamma_fixed)
    eqd2 = D * (D / nfx + ab) / (2.0 + ab)
    S = (jnp.clip(eqd2, 1e-3, None) / 60.0) ** g
    mu = c[scan] + A * S * K + b_dist * jnp.exp(-dist_mm / 15.0)
    sd = jnp.sqrt(sig ** 2 + s_within ** 2 / (n_vox / N_EFF))
    numpyro.sample("y", dist.StudentT(nu, mu, sd), obs=y)


def arrays(b, outcome="adc"):
    kw = km.arrays(b, outcome)
    kw.pop("wm", None)
    return kw


def fit(kw, y, scale, seed=0, warmup=500, samples=500, chains=1, **mk):
    mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=warmup, num_samples=samples,
                num_chains=chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), **kw, y=jnp.array(y), scale=scale, **mk)
    return mcmc


def samples(m):
    return {k: np.asarray(v) for k, v in m.get_samples().items()}


def predict_draws(s, te, ktype, amp="lognormal", z_te=None, ab=2.0, n_draw=400, rng=None, gamma_fixed=None):
    """Mean dose term per draw for test bins (no scan offset). z_te: array (draws, n_te_pid) of
    patient effects from the posterior; if None, z ~ N(0,1) (new patient)."""
    rng = rng or np.random.default_rng(0)
    nd = len(s["A_pop"])
    idx = rng.choice(nd, min(n_draw, nd), replace=False)
    D, nfx, t = te.dose_mean.values, te.n_fx.values, te.t_mid.values
    dmm, pid = te.dist_gtv_mean.values, te.pid_idx.values
    sw = te["adc_std"].fillna(te["adc_std"].median()).values
    nv = te["adc_count"].values.astype(float)
    mus, sds, nus = [], [], []
    for j, i in enumerate(idx):
        abv = s["ab"][i] if "ab" in s else ab
        e = D * (D / nfx + abv) / (2 + abv)
        g = gamma_fixed if gamma_fixed is not None else s["gamma"][i]
        S = (np.clip(e, 1e-3, None) / 60.0) ** g
        K = K_np(t, ktype, {k: s[k][i] for k in ("kon", "r", "P", "m_early", "theta") if k in s})
        z = rng.standard_normal(pid.max() + 1) if z_te is None else z_te[i]
        if amp == "lognormal":
            A = s["A_pop"][i] * np.exp(s["sd_A"][i] * z[pid])
        elif amp == "normal":
            A = s["A_pop"][i] + s["sd_A"][i] * z[pid]
        else:
            A = s["sd_A"][i] * z[pid]
        if "omega" in s:  # unknown scan-level amplitude noise for a held-out scan
            A = A * np.exp(s["omega"][i] * rng.standard_normal(te.scan_idx.max() + 1)[te.scan_idx.values])
        mus.append(A * S * K + s["b_dist"][i] * np.exp(-dmm / 15.0))
        sds.append(np.sqrt(s["sig_bin"][i] ** 2 + sw ** 2 / (nv / N_EFF)))
        nus.append(s["nu"][i])
    return np.array(mus), np.array(sds), np.array(nus)


def score(te, y_te, mus, sds, nus):
    """Within-scan RMSE (count-weighted, offset re-estimated) of the posterior-mean prediction,
    the null RMSE, and lppd with per-draw re-estimated offsets."""
    from scipy.special import logsumexp
    from scipy.stats import t as student_t
    w = te["adc_count"].values.astype(float)
    sc = te.scan.values

    def centre(r, ww):
        df = pd.DataFrame({"r": r * ww, "w": ww, "s": sc})
        g = df.groupby("s")[["r", "w"]].transform("sum")
        return r - g.r.values / g.w.values

    mu = mus.mean(0)
    r = centre(y_te - mu, w)
    r0 = centre(y_te.copy(), w)
    res = y_te[None, :] - mus
    wt = 1.0 / sds ** 2
    cs = np.stack([pd.DataFrame({"r": res[i] * wt[i], "w": wt[i], "s": sc}).groupby("s")[["r", "w"]]
                   .transform("sum").pipe(lambda g: (g.r / g.w).values) for i in range(len(mus))])
    ll = student_t.logpdf(y_te[None, :], nus[:, None], loc=mus + cs, scale=sds)
    lppd = float(np.sum(logsumexp(ll, axis=0) - np.log(len(mus))))
    return {"sse": float(np.sum(w * r ** 2)), "sse0": float(np.sum(w * r0 ** 2)), "w": float(w.sum()), "lppd": lppd}


def scan_slopes(b, gamma=0.68, sig=16.6, b_dist=None, ab=2.0, ycol="adc_mean"):
    """Stage 1: per-scan weighted LS of bin means on S = (EQD2/60)^gamma (+ intercept, + distance
    term free per scan unless b_dist is given, in which case it is subtracted). Weights
    1/(sig^2 + s^2/(n/8)) as in the model likelihood. Returns one row per scan with slope + SE."""
    rows = []
    for scan, g in b.groupby("scan", sort=False):
        if len(g) < 5:
            continue
        e = g.dose_mean.values * (g.dose_mean.values / g.n_fx.values + ab) / (2 + ab)
        S = (np.clip(e, 1e-3, None) / 60.0) ** gamma
        y = g[ycol].values.astype(float)
        sw = g["adc_std"].fillna(b["adc_std"].median()).values
        v = sig ** 2 + sw ** 2 / (g["adc_count"].values / N_EFF)
        w = 1 / v
        if b_dist is None:
            X = np.column_stack([np.ones(len(g)), S, np.exp(-g.dist_gtv_mean.values / 15.0)])
        else:
            y = y - b_dist * np.exp(-g.dist_gtv_mean.values / 15.0)
            X = np.column_stack([np.ones(len(g)), S])
        XtW = X.T * w
        cov = np.linalg.pinv(XtW @ X)
        beta = cov @ (XtW @ y)
        res = y - X @ beta
        # robust (sandwich-free) scale: inflate SE if residual chi2/df > 1
        phi = max(1.0, float(np.sum(w * res ** 2) / max(len(g) - X.shape[1], 1)))
        rows.append({"scan": scan, "id": g.id.iloc[0], "tp": g.tp.iloc[0], "t_mid": g.t_mid.iloc[0],
                     "te": g.weeks_since_rt_end.iloc[0], "n_fx": g.n_fx.iloc[0], "age": g.age.iloc[0],
                     "who_ps": g.who_ps.iloc[0], "rano": g.rano_t0_to_tk.iloc[0], "n_bins": len(g),
                     "n_vox": float(g.adc_count.sum()), "slope": beta[1], "se": float(np.sqrt(cov[1, 1] * phi)),
                     "S_range": float(S.max() - S.min())})
    return pd.DataFrame(rows)
