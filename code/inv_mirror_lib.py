"""Shared helpers for the homologous (mirror-voxel) investigation (inv_mirror_*.py).

Re-derives, on the 3-D grid, exactly the voxel inclusion of code/02_voxel_tables.py (SyN or rigid
follow-ups), so each analysed voxel can be paired with its contralateral homologue M(x) from
inv_mirror_01_register.py. Pairs, per-scan binned regressions and patient-level tests live here.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import binomtest, wilcoxon, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cfb_gbm_2mm"
PROC = ROOT / "data" / "cfb_gbm_2mm_proc"
SYN = ROOT / "data" / "cfb_gbm_2mm_syn"
MIR = ROOT / "data" / "derived_inv_mirror"
MIR.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "investigations" / "mirror"
RES.mkdir(parents=True, exist_ok=True)
VOX, EDGE_MM, AB = 2.0, 4.0, 2.0
DOSE_BINS = np.arange(0, 68, 4.0)
DIST_BINS = np.array([0, 5, 10, 20, 30, 200.0])


def scans(mode="syn"):
    return pd.read_csv(ROOT / "data" / ("derived_syn" if mode == "syn" else "derived") / "scans.csv")


def adc_ids(sc):
    return sorted(sc[sc.has_adc].id.unique().tolist())


def eqd2_of(dose, n_fx):
    return dose * (1 + dose / n_fx / AB) / (1 + 2.0 / AB)


def load_patient(pid, sc, mode="syn", map_key="M"):
    """Baseline-space arrays and per-follow-up inclusion masks / ADC change, as in 02_voxel_tables."""
    zr, zp = np.load(SRC / f"{pid:03d}.npz"), np.load(PROC / f"{pid:03d}.npz")
    zs = np.load(SYN / f"{pid:03d}.npz") if mode == "syn" else None
    seg0 = zp["t0_seg"]
    dose = zr["rtdose"].astype(np.float32)
    gtv0 = zr["t0_gtv"] > 127 if "t0_gtv" in zr.files else np.zeros(dose.shape, bool)
    m0 = zr["t0_brain_mask"] >= 230
    dist_gtv = ndi.distance_transform_edt(~gtv0, sampling=VOX) if gtv0.any() else np.full(dose.shape, 200.0, np.float32)
    csf0 = seg0 == 1
    dist_csf = ndi.distance_transform_edt(~csf0, sampling=VOX) if csf0.any() else np.full(dose.shape, 200.0, np.float32)
    a0 = zr["t0_adc"].astype(np.float32)
    s = sc[(sc.id == pid) & sc.has_adc]
    P = {"id": pid, "dose": dose, "dist_gtv": dist_gtv.astype(np.float32), "dist_csf": dist_csf.astype(np.float32),
         "seg0": seg0, "m0": m0, "gtv0": gtv0, "scans": []}
    mz = np.load(MIR / f"{pid:03d}.npz")
    P["M"] = mz[map_key].astype(np.int64)
    for _, r in s.iterrows():
        tk = r.tp
        if mode == "syn":
            mk = zs[f"{tk}_brain_mask_syn"] >= 230
            gk = zs[f"{tk}_gtv_syn"] > 127 if f"{tk}_gtv_syn" in zs.files else None
            ak = zs[f"{tk}_adc_syn"].astype(np.float32)
        else:
            mk = zr[f"{tk}_brain_mask"] >= 230
            gk = zr[f"{tk}_gtv"] > 127 if f"{tk}_gtv" in zr.files else None
            ak = zr[f"{tk}_adc"].astype(np.float32)
        both = m0 & mk
        edge = ndi.distance_transform_edt(both, sampling=VOX)
        sel = both & (edge >= EDGE_MM) & (dist_gtv > 0) & ~csf0
        if gk is not None:
            sel &= ~gk
        P["scans"].append({"tp": tk, "sel": sel, "y": ak - a0, "valid": (a0 > 0) & (ak > 0),
                           "n_fx": float(r.n_fx), "presc": float(r.dose_presc), "rano": r.rano_t0_to_tk,
                           "weeks": float(r.weeks_since_rt_end), "n_vox_table": int(r.n_vox)})
    return P


def side_info(P):
    """+1/-1 hemisphere of each voxel relative to its homologue; ipsilateral = same side as GTV."""
    M = P["M"]
    ix = np.indices(P["dose"].shape)[0]
    side = np.sign(ix - M[0]).astype(np.int8)          # 0 on the mid-plane or invalid
    if P["gtv0"].any():
        g = P["gtv0"] & (M[0] >= 0)
        gside = np.sign(np.sum(side[g]))
    else:
        gside = 0
    return side, int(gside)


def headline_bins(P, sk, y, tissue=(2,), min_dist=10):
    """16_patient_slopes-style bins for one scan (dose band x distance band) on this grid."""
    m = sk["sel"] & sk["valid"] & np.isin(P["seg0"], tissue)
    d = pd.DataFrame({"dose": P["dose"][m], "dist": P["dist_gtv"][m], "y": y[m]})
    d["db"] = np.digitize(d.dose, DOSE_BINS)
    d["xb"] = np.digitize(d.dist, DIST_BINS)
    g = d.groupby(["db", "xb"]).agg(dose_mean=("dose", "mean"), dist_mean=("dist", "mean"), y_mean=("y", "mean"),
                                    n=("y", "size")).reset_index()
    g = g[(g.dist_mean >= min_dist) & (g.n >= 30) & (g.dose_mean < 0.85 * sk["presc"])]
    if len(g) < 6:
        return None
    e = eqd2_of(g.dose_mean, sk["n_fx"])
    X = np.column_stack([np.ones(len(g)), (np.clip(e, 0, None) / 60) ** 0.6, np.exp(-g.dist_mean / 15)])
    w = np.sqrt(g.n.values.astype(float))
    beta = np.linalg.lstsq(X * w[:, None], g.y_mean.values * w, rcond=None)[0]
    return beta[1], int(g.n.sum())


def make_pairs(P, sk, tissue_x=(2,), tissue_m=(2, 3), dose_for_S=None, n_fx_S=None, presc_S=None,
               extra_x=None, csf_min=0.0, min_dist=10.0):
    """Unordered homologous pairs for one scan. Returns dict of 1-D arrays (one entry per pair),
    *not yet oriented*: index a (= x) and b (= M(x)). dose_for_S lets a placebo dose replace the real one
    (the inclusion < 85 % prescription is then also applied to the placebo dose/prescription)."""
    M = P["M"]
    sh = P["dose"].shape
    base = sk["sel"] & sk["valid"] & (P["dist_gtv"] >= min_dist) & (P["dose"] < 0.85 * sk["presc"])
    if csf_min > 0:
        base &= P["dist_csf"] >= csf_min
    if dose_for_S is not None:
        base &= dose_for_S < 0.85 * presc_S
    ok_m = base & np.isin(P["seg0"], tissue_m)
    A = base & np.isin(P["seg0"], tissue_x) & (M[0] >= 0)
    if extra_x is not None:
        A &= extra_x
    xi = np.flatnonzero(A)
    mx = np.ravel_multi_index((M[0].ravel()[xi], M[1].ravel()[xi], M[2].ravel()[xi]), sh)
    keep = ok_m.ravel()[mx] & (mx != xi)
    xi, mx = xi[keep], mx[keep]
    lo, hi = np.minimum(xi, mx), np.maximum(xi, mx)
    key = lo.astype(np.int64) * (np.prod(sh) + 1) + hi
    _, u = np.unique(key, return_index=True)
    xi, mx = xi[u], mx[u]
    flat = lambda a: a.ravel()
    D = flat(P["dose"]) if dose_for_S is None else flat(dose_for_S)
    nfx = sk["n_fx"] if n_fx_S is None else n_fx_S
    ea, eb = eqd2_of(D[xi], nfx), eqd2_of(D[mx], nfx)
    er_a, er_b = eqd2_of(flat(P["dose"])[xi], sk["n_fx"]), eqd2_of(flat(P["dose"])[mx], sk["n_fx"])
    return {"a": xi, "b": mx, "ea": ea, "eb": eb, "real_dE": er_a - er_b,
            "ya": flat(sk["y"])[xi].astype(float), "yb": flat(sk["y"])[mx].astype(float),
            "da": flat(P["dist_gtv"])[xi], "db": flat(P["dist_gtv"])[mx]}


def orient(pr, S="p06", y_add=None, by_side=None):
    """Oriented differences. Default: so that dS >= 0 (higher-dose member first). by_side=(side, gside):
    orient ipsilateral minus contralateral instead (dS signed)."""
    f = (lambda e: np.clip(e, 0, None) / 60) if S == "lin" else (lambda e: (np.clip(e, 0, None) / 60) ** 0.6)
    ya, yb = pr["ya"], pr["yb"]
    if y_add is not None:
        ya, yb = ya + y_add[0], yb + y_add[1]
    dS = f(pr["ea"]) - f(pr["eb"])
    dy = ya - yb
    dE = np.exp(-pr["da"] / 15) - np.exp(-pr["db"] / 15)
    if by_side is None:
        sgn = np.where(dS > 0, 1.0, np.where(dS < 0, -1.0, np.where(pr["a"] < pr["b"], 1.0, -1.0)))
    else:
        side, gside = by_side
        sa = side.ravel()[pr["a"]]
        sgn = np.where(sa == gside, 1.0, -1.0)
    return dS * sgn, dy * sgn, dE * sgn, np.abs(pr["real_dE"])


def fit_scan(dS, dy, dE=None, width=0.05, min_n=30, min_bins=4, signed=False):
    """Bin pairs by dS (and dE) and fit weighted LS of bin means on [1, dS (, dE)]; weights = counts."""
    ok = np.isfinite(dy)
    dS, dy = dS[ok], dy[ok]
    keys = [np.floor(dS / width).astype(int)]
    if dE is not None:
        dE = dE[ok]
        keys.append(np.floor(dE / 0.1).astype(int))
    d = pd.DataFrame({"s": dS, "y": dy, **({"e": dE} if dE is not None else {})})
    for i, k in enumerate(keys):
        d[f"k{i}"] = k
    agg = {"s": "mean", "y": ["mean", "size"]}
    if dE is not None:
        agg["e"] = "mean"
    g = d.groupby([f"k{i}" for i in range(len(keys))]).agg(agg)
    g.columns = ["_".join(c) for c in g.columns]
    g = g[g.y_size >= min_n]
    need = min_bins + (2 if dE is not None else 0)
    if len(g) < need or np.ptp(g.s_mean) < 2 * width:
        return None
    X = [np.ones(len(g)), g.s_mean.values]
    if dE is not None:
        X.append(g.e_mean.values)
    X = np.column_stack(X)
    w = np.sqrt(g.y_size.values.astype(float))
    beta = np.linalg.lstsq(X * w[:, None], g.y_mean.values * w, rcond=None)[0]
    return {"slope": float(beta[1]), "intercept": float(beta[0]), "n": int(g.y_size.sum()), "n_bins": len(g),
            "dS_max": float(g.s_mean.max()), "dS_min": float(g.s_mean.min())}


def signflip_p(x, n=200000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    cnt, done = 0, 0
    while done < n:
        k = min(20000, n - done)
        s = rng.choice((-1.0, 1.0), size=(k, len(x)))
        cnt += int((np.abs((s * x).mean(1)) >= obs - 1e-12).sum())
        done += k
    return (cnt + 1) / (n + 1)


def patient_means(s):
    return s.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)


def patient_test(s, label, boot=2000, seed=0):
    if s is None or len(s) == 0:
        return {"set": label, "n_patients": 0}
    p = patient_means(s)
    x = p.values
    pos = int((x > 0).sum())
    rng = np.random.default_rng(seed)
    bm = [rng.choice(x, len(x)).mean() for _ in range(boot)]
    out = {"set": label, "n_patients": len(x), "n_scans": len(s), "n_pairs": int(s.n.sum()), "n_positive": pos,
           "mean_slope": float(x.mean()), "mean_ci_lo": float(np.percentile(bm, 2.5)),
           "mean_ci_hi": float(np.percentile(bm, 97.5)), "se_mean": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan,
           "median_slope": float(np.median(x)),
           "signflip_p": signflip_p(x) if len(x) > 2 else np.nan,
           "t_p": float(ttest_1samp(x, 0).pvalue) if len(x) > 2 else np.nan,
           "wilcoxon_p": float(wilcoxon(x).pvalue) if len(x) > 5 else np.nan,
           "sign_test_p": float(binomtest(pos, len(x)).pvalue)}
    return out


def fmt(df):
    return df.to_string(index=False, float_format=lambda x: f"{x:.4g}")
