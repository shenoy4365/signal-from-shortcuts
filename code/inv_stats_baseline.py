"""Baseline ADC per analysis bin, and whether the per-patient dose slope is driven by the baseline.

Re-creates the voxel selection of code/02_voxel_tables.py (--syn) to recover the baseline ADC (t0_adc)
of every analysed voxel (the stored voxel tables only keep the change). The reconstruction is checked
against data/derived_syn/voxels/<id>.parquet (same voxel count and identical ADC change).
Then, per follow-up scan (primary filters: GM-like, >=10 mm from GTV, <85% of prescription, >=30 voxels,
>=6 bins):
  slope_delta : WLS slope of bin-mean ADC change on (EQD2/60)^0.6 + exp(-d/15)  (= paper's statistic)
  slope_base  : the same regression for the *baseline* ADC of the same bins
  slope_fu    : the same for the follow-up ADC (= base + delta)
  slope_ancova: slope of delta with the bin's baseline ADC added as a covariate
Questions: is a patient's 'sensitivity' (delta slope) just the mirror image of a baseline dose gradient
(e.g. resolving peritumoral oedema / regression to the mean)?  Does the headline survive ANCOVA?
Output: results/investigations/stats/bins_with_base.parquet, baseline_slopes.csv, baseline_summary.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import binomtest, wilcoxon, spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("vt", ROOT / "code" / "02_voxel_tables.py")
vt = importlib.util.module_from_spec(spec); spec.loader.exec_module(vt)
PD = "Progressive Disease (PD)"


def voxels_with_base(pid, syn=True):
    zr = np.load(vt.SRC / f"{pid:03d}.npz"); zp = np.load(vt.PROC / f"{pid:03d}.npz")
    z = {k: zr[k] for k in zr.files}
    for k in zp.files:
        z[k.replace("_n4", "")] = zp[k]
    if syn:
        zs = np.load(vt.SYN / f"{pid:03d}.npz")
        for k in zs.files:
            if k.endswith("_syn"):
                z[k[:-4]] = zs[k]
    keys = set(z)
    seg0 = z.get("t0_seg")
    dose = z["rtdose"].astype(np.float32)
    gtv0 = z["t0_gtv"] > 127 if "t0_gtv" in keys else np.zeros(dose.shape, bool)
    m0 = z["t0_brain_mask"] >= 230
    dist_gtv = ndi.distance_transform_edt(~gtv0, sampling=vt.VOX) if gtv0.any() else np.full(dose.shape, 200.0, np.float32)
    csf0 = (seg0 == 1) if seg0 is not None else np.zeros(dose.shape, bool)
    out = {}
    for tk in ("t1", "t2"):
        if f"{tk}_brain_mask" not in keys or "t0_adc" not in keys or f"{tk}_adc" not in keys:
            continue
        mk = z[f"{tk}_brain_mask"] >= 230
        both = m0 & mk
        edge = ndi.distance_transform_edt(both, sampling=vt.VOX)
        sel = both & (edge >= vt.EDGE_MM) & (dist_gtv > vt.EXCL_MM)
        if f"{tk}_gtv" in keys:
            sel &= z[f"{tk}_gtv"] <= 127
        if seg0 is not None:
            sel &= ~csf0
        x0 = z["t0_adc"].astype(np.float32); x1 = z[f"{tk}_adc"].astype(np.float32)
        out[tk] = pd.DataFrame({"adc_base": x0[sel], "adc_chk": (x1 - x0)[sel]})
    return out


def wls_slope(g, col, extra=None, gamma=0.6):
    e = np.clip(g.eqd2_mean.values, 0, None)
    cols = [np.ones(len(g)), (e / 60) ** gamma, np.exp(-g.dist_gtv_mean.values / 15)]
    if extra is not None:
        cols.append(g[extra].values)
    X = np.column_stack(cols)
    w = np.sqrt(g.adc_count.values.astype(float))
    return np.linalg.lstsq(X * w[:, None], g[col].values * w, rcond=None)[0][1]


def main():
    cache = OUT / "bins_with_base.parquet"
    if not cache.exists():
        parts = []
        for p in sorted((ROOT / "data" / "derived_syn" / "voxels").glob("*.parquet")):
            v = pd.read_parquet(p)
            if "adc" not in v or v.adc.isna().all():
                continue
            pid = int(p.stem)
            vb = voxels_with_base(pid)
            for tk, g in v.groupby("tp"):
                if tk not in vb or len(vb[tk]) != len(g):
                    print(pid, tk, "mismatch", len(g), len(vb.get(tk, [])))
                    continue
                d = vb[tk]
                ok = np.allclose(np.nan_to_num(d.adc_chk.values), np.nan_to_num(g.adc.values), atol=1e-2)
                if not ok:
                    print(pid, tk, "value mismatch"); continue
                g = g.copy(); g["adc_base"] = d.adc_base.values
                parts.append(g)
        v = pd.concat(parts, ignore_index=True)
        v["dose_bin"] = pd.cut(v["dose"], vt.DOSE_BINS, right=False, labels=vt.DOSE_BINS[:-1] + 2)
        v["dist_bin"] = pd.cut(v["dist_gtv"], vt.DIST_BINS, right=False,
                               labels=[f"{a:g}-{b:g}" for a, b in zip(vt.DIST_BINS[:-1], vt.DIST_BINS[1:])])
        g = v[v.adc.notna()].groupby(["id", "tp", "dose_bin", "dist_bin", "tissue0"], observed=True).agg(
            adc_base_mean=("adc_base", "mean"), adc_chk_mean=("adc", "mean"), n_chk=("adc", "size")).reset_index()
        g.to_parquet(cache, index=False)
    g = pd.read_parquet(cache)
    b = pd.read_parquet(ROOT / "data" / "derived_syn" / "bins.parquet")
    b = b[(b.tissue0 == 2) & (b.dist_gtv_mean >= 10) & (b.adc_count >= 30) & (b.dose_mean < 0.85 * b.dose_presc)].copy()
    for c in ("dose_bin",):
        b[c] = b[c].astype(float); g[c] = g[c].astype(float)
    b["dist_bin"] = b.dist_bin.astype(str); g["dist_bin"] = g.dist_bin.astype(str)
    b = b.merge(g, on=["id", "tp", "dose_bin", "dist_bin", "tissue0"], how="left")
    assert b.adc_base_mean.notna().all(), b.adc_base_mean.isna().sum()
    assert np.allclose(b.adc_chk_mean, b.adc_mean, atol=0.05)
    b["eqd2_mean"] = b.dose_mean * (b.dose_mean / b.n_fx + 2) / 4
    b["adc_fu_mean"] = b.adc_base_mean + b.adc_mean
    rows = []
    for (pid, tp), h in b.groupby(["id", "tp"]):
        if len(h) < 6:
            continue
        rows.append({"id": pid, "tp": tp, "n": h.adc_count.sum(), "pd": (h.rano_t0_to_tk == PD).any(),
                     "slope_delta": wls_slope(h, "adc_mean"), "slope_base": wls_slope(h, "adc_base_mean"),
                     "slope_fu": wls_slope(h, "adc_fu_mean"), "slope_ancova": wls_slope(h, "adc_mean", "adc_base_mean")})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "baseline_slopes.csv", index=False)
    pat = s.groupby("id").apply(lambda h: pd.Series({c: np.average(h[c], weights=h.n) for c in
                                                     ("slope_delta", "slope_base", "slope_fu", "slope_ancova")}),
                                include_groups=False)
    res = {}
    for c in pat.columns:
        x = pat[c].values
        res[c] = {"n_pos": int((x > 0).sum()), "n": len(x), "median": float(np.median(x)),
                  "sign_p": binomtest(int((x > 0).sum()), len(x)).pvalue, "wilcoxon_p": wilcoxon(x).pvalue}
    res["corr_delta_vs_base_patient"] = {"pearson": pearsonr(pat.slope_delta, pat.slope_base)[0],
                                         "spearman": spearmanr(pat.slope_delta, pat.slope_base)[0],
                                         "spearman_p": spearmanr(pat.slope_delta, pat.slope_base)[1]}
    # test-retest after removing the shared baseline: follow-up-only slopes, t1 vs t2
    w = s.pivot(index="id", columns="tp", values="slope_fu").dropna()
    wd = s.pivot(index="id", columns="tp", values="slope_delta").dropna()
    res["test_retest_fu_only"] = {"n": len(w), "spearman": spearmanr(w.t1, w.t2)[0], "spearman_p": spearmanr(w.t1, w.t2)[1],
                                  "pearson": pearsonr(w.t1, w.t2)[0]}
    res["test_retest_delta"] = {"n": len(wd), "spearman": spearmanr(wd.t1, wd.t2)[0], "pearson": pearsonr(wd.t1, wd.t2)[0]}
    # within-patient change between follow-ups (t2 - t1 of follow-up ADC): baseline cancels exactly
    res["sd_slope_base_patient"] = float(pat.slope_base.std())
    res["sd_slope_delta_patient"] = float(pat.slope_delta.std())
    res["sd_slope_fu_patient"] = float(pat.slope_fu.std())
    pat.to_csv(OUT / "baseline_patient_slopes.csv")
    json.dump(res, open(OUT / "baseline_summary.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
