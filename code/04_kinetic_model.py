"""Population kinetic dose-time-response model of post-RT brain MRI change (Aim 1).

Data unit: patient i, follow-up scan k, physical-dose bin j (and distance bin), baseline-normal
GM/WM voxels only. Observation y = patient-level mean change in the bin (e.g. Delta ADC) with
n voxels and within-bin SD s (from 02_voxel_tables.py, bins.parquet).

Model
  EQD2_j      = D_j (D_j/n_fx + ab) / (2 + ab)                (ab = alpha/beta, estimated)
  S(EQD2)     = EQD2 / 60                                      (linear; Hill variant optional)
  K(t)        = (1 - exp(-kon t)) * (P + (1 - P) exp(-koff t))
                rise with rate kon, then the transient part decays with koff (< kon) to a
                persistent fraction P in [0, 1]; K is dimensionless (max ~1), A carries the
                amplitude. (Re-parameterised after a recovery study showed an A <-> P trade-off
                in the additive Bateman + persistent form.)
  mu_ijk      = c_ik + A_i * S(EQD2_j) * K(t_ik) + beta_dist * g(dist)
  y_ijk       ~ StudentT(nu, mu_ijk, sqrt(sig_bin^2 + s_ijk^2 / n_eff))
  c_ik        : free per-scan offset (absorbs global intensity / normalisation shifts, so the
                dose effect is identified within each scan)
  A_i         = A_pop * exp(sd_A * z_i)   (patient sensitivity)
t is weeks from the RT midpoint. kon, koff, P, ab are population-level (2-3 scans per patient
cannot identify individual kinetics; the spread of scan times across patients identifies them).

Usage
  python code/04_kinetic_model.py --outcome adc            # fit real data
  python code/04_kinetic_model.py --outcome adc --simulate # recovery study on the real design
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
OUT = ROOT / "results" / "aim1_kinetic"
N_EFF_FACTOR = 8.0   # voxels per effective independent sample at 2 mm (spatial autocorrelation)


def load_design(outcome, min_dist=10.0, min_n=30, exclude_target=False, tissue=(2, 3), der=None, bins=None):
    b = pd.read_parquet(Path(der or DER) / "bins.parquet") if bins is None else bins
    b = b[b.tissue0.isin(list(tissue)) & (b.dist_gtv_mean >= min_dist) & (b[f"{outcome}_count"] >= min_n)].copy()
    if exclude_target:  # normal brain only: drop the target region (>= 85% of prescription)
        b = b[b.dose_mean < 0.85 * b.dose_presc]
    b = b[np.isfinite(b.weeks_since_rt_end) & np.isfinite(b.n_fx)]
    b["t_mid"] = b.weeks_since_rt_end + b.n_fx / 10.0   # end -> midpoint of RT
    b["scan"] = b.id.astype(str) + "_" + b.tp
    b["pid_idx"] = pd.factorize(b.id)[0]
    b["scan_idx"] = pd.factorize(b.scan)[0]
    b["wm"] = (b.tissue0 == 3).astype(float)
    return b.reset_index(drop=True)


SHAPES = ("linear", "power", "emax", "static")


def dose_shape(eqd2, shape):
    """S(EQD2), normalised so S(60 Gy) = 1. 'static' uses the power shape with K(t) = 1."""
    x = jnp.clip(eqd2, 1e-3, None) / 60.0
    if shape == "linear":
        return x
    if shape in ("power", "static"):
        g = numpyro.sample("gamma", dist.LogNormal(0.0, 0.5))      # < 1: steeper at low dose
        return x ** g
    if shape == "emax":
        ed50 = numpyro.sample("ed50", dist.LogNormal(jnp.log(30.0), 1.0))   # Gy EQD2
        return (eqd2 / (eqd2 + ed50)) * (60.0 + ed50) / 60.0
    raise ValueError(shape)


def model(D, nfx, t, dist_mm, wm, pid, scan, n_pid, n_scan, s_within, n_vox, y=None, scale=1.0, ab_fixed=None,
          shape="linear"):
    if ab_fixed is None:
        ab = numpyro.sample("ab", dist.LogNormal(jnp.log(2.5), 0.5))
    else:  # the two arms do not identify alpha/beta outside the target (05_alpha_beta_profile.py)
        ab = numpyro.deterministic("ab", jnp.array(ab_fixed))
    kon = numpyro.sample("kon", dist.LogNormal(jnp.log(0.15), 1.0))     # 1/week
    r = numpyro.sample("r", dist.Beta(1.5, 3.0))                        # koff / kon
    koff = numpyro.deterministic("koff", kon * r)
    P = numpyro.sample("P", dist.Beta(1.5, 1.5))                        # persistent fraction
    A_pop = numpyro.sample("A_pop", dist.Normal(0.0, 2.0 * scale))
    sd_A = numpyro.sample("sd_A", dist.HalfNormal(0.5))
    z = numpyro.sample("z", dist.Normal(0, 1).expand([n_pid]))
    c = numpyro.sample("c", dist.Normal(0.0, 2.0 * scale).expand([n_scan]))
    b_dist = numpyro.sample("b_dist", dist.Normal(0.0, scale))
    b_wm = numpyro.sample("b_wm", dist.Normal(0.0, 1.0))
    sig = numpyro.sample("sig_bin", dist.HalfNormal(scale))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))

    eqd2 = D * (D / nfx + ab) / (2.0 + ab)
    S = dose_shape(eqd2, shape)
    tt = jnp.clip(t, 0.0, None)
    K = (1 - jnp.exp(-kon * tt)) * (P + (1 - P) * jnp.exp(-koff * tt))
    if shape == "static":
        K = jnp.ones_like(tt)
    A = A_pop * jnp.exp(sd_A * z[pid]) * (1.0 + b_wm * wm)
    mu = c[scan] + A * S * K + b_dist * jnp.exp(-dist_mm / 15.0)
    sd = jnp.sqrt(sig ** 2 + s_within ** 2 / (n_vox / N_EFF_FACTOR))
    numpyro.sample("y", dist.StudentT(nu, mu, sd), obs=y)


def arrays(b, outcome):
    return dict(D=jnp.array(b.dose_mean.values), nfx=jnp.array(b.n_fx.values), t=jnp.array(b.t_mid.values),
                dist_mm=jnp.array(b.dist_gtv_mean.values), wm=jnp.array(b.wm.values),
                pid=jnp.array(b.pid_idx.values), scan=jnp.array(b.scan_idx.values),
                n_pid=int(b.pid_idx.max() + 1), n_scan=int(b.scan_idx.max() + 1),
                s_within=jnp.array(b[f"{outcome}_std"].fillna(b[f"{outcome}_std"].median()).values),
                n_vox=jnp.array(b[f"{outcome}_count"].values.astype(float)))


def fit(kw, y, scale, seed=0, warmup=800, samples=800, chains=2, ab_fixed=None, shape="linear"):
    numpyro.set_host_device_count(chains)
    mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=warmup, num_samples=samples,
                num_chains=chains, chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), **kw, y=jnp.array(y), scale=scale, ab_fixed=ab_fixed, shape=shape)
    return mcmc


SUMMARY = ["ab", "kon", "r", "koff", "P", "A_pop", "sd_A", "b_dist", "b_wm", "sig_bin", "nu", "gamma", "ed50"]


def summarize(mcmc):
    s = mcmc.get_samples()
    out = {}
    for k in SUMMARY:
        if k not in s:
            continue
        v = np.asarray(s[k])
        out[k] = {"median": float(np.median(v)), "q05": float(np.quantile(v, 0.05)), "q95": float(np.quantile(v, 0.95))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", default="adc", choices=["adc", "flair", "t1gd", "logjac"])
    ap.add_argument("--shape", choices=SHAPES, default="linear")
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--samples", type=int, default=800)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--der", default=None, help="derived-table folder (default data/derived; data/derived_syn after SyN)")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n-sim", type=int, default=3)
    ap.add_argument("--exclude-target", action="store_true")
    ap.add_argument("--ab", type=float, default=None, help="fix alpha/beta (Gy) for the real-data fit")
    ap.add_argument("--tissue", choices=["both", "gm", "wm"], default="both",
                    help="fit one baseline tissue class only (GM-like=2, WM-like=3 from 02a k-means)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tissue = {"both": (2, 3), "gm": (2,), "wm": (3,)}[a.tissue]
    b = load_design(a.outcome, exclude_target=a.exclude_target, tissue=tissue, der=a.der)
    tag = (a.outcome + ("_notarget" if a.exclude_target else "") + ("" if a.tissue == "both" else "_" + a.tissue)
           + ("" if a.shape == "linear" else "_" + a.shape) + ("_syn" if a.der and "syn" in str(a.der) else "") + ("_proteas" if a.der and "proteas" in str(a.der) else ""))
    kw = arrays(b, a.outcome)
    y = b[f"{a.outcome}_mean"].values
    scale = float(np.nanstd(y))
    print(f"{a.outcome}: {len(b)} bins, {kw['n_pid']} patients, {kw['n_scan']} scans; y sd={scale:.3g}", flush=True)
    if a.simulate:
        truth = {"ab": 2.0, "kon": 0.2, "r": 0.2, "P": 0.4, "A_pop": 1.5 * scale, "sd_A": 0.3,
                 "b_dist": 0.2 * scale, "b_wm": 0.3, "sig_bin": 0.3 * scale, "nu": 10.0}
        res = []
        for r in range(a.n_sim):
            rng = jax.random.PRNGKey(100 + r)
            from numpyro import handlers
            cond = {**{k: jnp.array(v) for k, v in truth.items()}}
            k1, k2, k3 = jax.random.split(rng, 3)
            cond["z"] = jax.random.normal(k1, (kw["n_pid"],))
            cond["c"] = jax.random.normal(k2, (kw["n_scan"],)) * scale
            tr = handlers.trace(handlers.seed(handlers.condition(model, cond), k3)).get_trace(**kw, scale=scale)
            ysim = tr["y"]["value"]
            m = fit(kw, np.asarray(ysim), scale, seed=r)
            sm = summarize(m)
            res.append({"rep": r, "truth": truth, "fit": sm})
            print(json.dumps({k: (truth.get(k), round(sm[k]["median"], 4), round(sm[k]["q05"], 4), round(sm[k]["q95"], 4))
                              for k in ("ab", "kon", "r", "P", "A_pop", "sd_A")}), flush=True)
        json.dump(res, open(OUT / f"simulation_{tag}.json", "w"), indent=1)
    else:
        m = fit(kw, y, scale, ab_fixed=a.ab, shape=a.shape, warmup=a.warmup, samples=a.samples, chains=a.chains)
        sm = summarize(m)
        from numpyro.diagnostics import summary as nsum
        diag = nsum({k: v for k, v in m.get_samples(group_by_chain=True).items() if k in SUMMARY})
        sm["diagnostics"] = {k: {"r_hat": float(np.max(v["r_hat"])), "n_eff": float(np.min(v["n_eff"]))} for k, v in diag.items()}
        np.savez(OUT / f"posterior_{tag}.npz", **{k: np.asarray(v) for k, v in m.get_samples().items() if k in SUMMARY or k in ("z",)})
        json.dump(sm, open(OUT / f"fit_{tag}{'_ab' + str(a.ab) if a.ab else ''}.json", "w"), indent=1)
        print(json.dumps(sm, indent=1))


if __name__ == "__main__":
    main()
