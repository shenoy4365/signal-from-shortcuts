"""Mirror investigation step 2: homologous-pair dose test of ADC change, with controls.

For each ADC follow-up scan, every analysed voxel x (02_voxel_tables inclusion; >= 10 mm from the
t0 GTV; dose < 85 % of prescription; baseline tissue0 == 2 'GM-like', or {2,3} 'parenchyma') is
paired with its contralateral homologue M(x) (inv_mirror_01_register.py) when M(x) satisfies the
same inclusion with tissue0 in {2,3} and valid ADC. Each unordered pair is kept once and oriented so
dS = S(EQD2(x)) - S(EQD2(M(x))) >= 0; dADC = change(x) - change(M(x)). S = EQD2/60 ('lin') or
(EQD2/60)^0.6 ('p06', the headline's dose variable). Per scan: pairs binned by dS (width 0.05),
weighted LS of bin means on [1, dS] (weights = counts, bins with >= 30 pairs, >= 4 bins).
Configurations (per mode = 'syn' primary / 'rigid' secondary):
  GM_p06, GM_lin, PAR_p06, PAR_lin                     primary pair tests
  GM_p06_dist                                          + d(exp(-dist_GTV/15)) term (headline's covariate)
  GM_p06_ipsi                                          oriented ipsi - contra, signed dS (intercept = hemisphere offset)
  GM_p06_strict                                        homologue also tissue0 == 2
  GM_p06_d20 / headline_d20                            both voxels >= 20 mm from the GTV (peritumoural oedema)
  GM_p06_csf6, PAR_p06_csf6                            both voxels >= 6 mm from baseline CSF
  GM_p06_inj, PAR_p06_inj, GM_lin_inj                  + 50*(EQD2/60)^0.6 injected into every voxel's change
  GM_p06_lt5, PAR_p06_lt5                              real dose, pairs with real |dEQD2| < 5 Gy
  GM_p06_placebo, PAR_p06_placebo                      3 other patients' dose maps (brain-centroid aligned),
                                                       pairs with real |dEQD2| < 5 Gy (mean over partners)
  GM_p06_mapT1 (syn only)                              mirror map from T1Gd registration only
Also the headline 16_patient_slopes slope re-computed on this grid ('headline').
Output: results/investigations/mirror/scan_slopes.csv, pair_bins.csv (descriptive), stdout
Usage: python code/inv_mirror_02_pairs.py [--workers 3]
"""
import argparse
import importlib.util
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ML", ROOT / "code" / "inv_mirror_lib.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
INJ = 50.0
N_PARTNERS = 3


def fit_shape(a, shape):
    """Crop / zero-pad the z axis at the top (volumes share the in-plane 128x128 grid)."""
    out = np.zeros(shape, a.dtype)
    nz = min(a.shape[2], shape[2])
    out[:, :, :nz] = a[:, :, :nz]
    return out


def partner_dose(pid_self, m0_self, pid_p, sc):
    zr = np.load(L.SRC / f"{pid_p:03d}.npz")
    d = fit_shape(zr["rtdose"].astype(np.float32), m0_self.shape)
    mp = fit_shape(zr["t0_brain_mask"] >= 230, m0_self.shape)
    shift = np.array(np.argwhere(m0_self).mean(0)) - np.array(np.argwhere(mp).mean(0))
    d = ndi.shift(d, np.rint(shift), order=0, cval=0.0)
    r = sc[sc.id == pid_p].iloc[0]
    return d, float(r.n_fx), float(r.dose_presc)


def run_patient(args):
    pid, mode, partners = args
    os.environ["OMP_NUM_THREADS"] = "1"
    sc = L.scans(mode)
    P = L.load_patient(pid, sc, mode)
    side, gside = L.side_info(P)
    f06 = lambda e: (np.clip(e, 0, None) / 60) ** 0.6
    rows, binrows = [], []
    pl = [partner_dose(pid, P["m0"], q, sc) for q in partners] if partners else []
    for sk in P["scans"]:
        meta = {"id": pid, "tp": sk["tp"], "mode": mode, "n_fx": sk["n_fx"], "presc": sk["presc"],
                "rano": sk["rano"], "weeks": sk["weeks"]}
        hb = L.headline_bins(P, sk, sk["y"])
        if hb is not None:
            rows.append({**meta, "config": "headline", "slope": hb[0], "n": hb[1]})
        hb = L.headline_bins(P, sk, sk["y"], min_dist=20)
        if hb is not None:
            rows.append({**meta, "config": "headline_d20", "slope": hb[0], "n": hb[1]})
        for tname, tx in (("GM", (2,)), ("PAR", (2, 3))):
            pr = L.make_pairs(P, sk, tissue_x=tx)
            ra, rb = L.eqd2_of(P["dose"].ravel()[pr["a"]], sk["n_fx"]), L.eqd2_of(P["dose"].ravel()[pr["b"]], sk["n_fx"])
            inj = (INJ * f06(ra), INJ * f06(rb))
            cfgs = [("p06", {}, ""), ("lin", {}, ""), ("p06", {"y_add": inj}, "_inj")]
            if tname == "GM":
                cfgs += [("lin", {"y_add": inj}, "_inj")]
            for S, kw, suf in cfgs:
                dS, dy, dE, adE = L.orient(pr, S=S, **kw)
                fr = L.fit_scan(dS, dy)
                if fr:
                    rows.append({**meta, "config": f"{tname}_{S}{suf}", **fr})
                if S == "p06" and suf == "" and tname == "GM":
                    fr = L.fit_scan(dS, dy, dE=dE)
                    if fr:
                        rows.append({**meta, "config": "GM_p06_dist", **fr})
                    # descriptive: dADC by real dEQD2 band (oriented, higher-dose minus lower-dose)
                    dEq = np.abs(pr["real_dE"])
                    band = np.minimum(np.floor(dEq / 5).astype(int), 10)
                    for b in np.unique(band):
                        m = band == b
                        binrows.append({**meta, "tissue": tname, "dEQD2_band": int(b) * 5, "dADC_mean": float(dy[m].mean()),
                                        "n": int(m.sum())})
                    # pair counts / contrast
                    rows.append({**meta, "config": "GM_pairstats", "n": len(dS),
                                 "frac_dEQD2_gt10": float((dEq > 10).mean()), "frac_dEQD2_gt20": float((dEq > 20).mean()),
                                 "dEQD2_p95": float(np.percentile(dEq, 95)) if len(dEq) else np.nan,
                                 "n_x_analysed": int((P["seg0"][sk["sel"] & sk["valid"] & (P["dist_gtv"] >= 10) &
                                                             (P["dose"] < 0.85 * sk["presc"])] == 2).sum())})
                if S == "p06" and suf == "":
                    lt5 = adE < 5
                    fr = L.fit_scan(dS[lt5], dy[lt5])
                    if fr:
                        rows.append({**meta, "config": f"{tname}_p06_lt5", **fr})
            if tname == "GM":
                dS, dy, dE, _ = L.orient(pr, S="p06", by_side=(side, gside))
                fr = L.fit_scan(dS, dy, signed=True) if gside != 0 else None
                if fr:
                    rows.append({**meta, "config": "GM_p06_ipsi", **fr})
                prd = L.make_pairs(P, sk, tissue_x=(2,), min_dist=20.0)
                fr = L.fit_scan(*L.orient(prd, S="p06")[:2])
                if fr:
                    rows.append({**meta, "config": "GM_p06_d20", **fr})
                prs = L.make_pairs(P, sk, tissue_x=(2,), tissue_m=(2,))
                fr = L.fit_scan(*L.orient(prs, S="p06")[:2])
                if fr:
                    rows.append({**meta, "config": "GM_p06_strict", **fr})
            prc = L.make_pairs(P, sk, tissue_x=tx, csf_min=6.0)
            fr = L.fit_scan(*L.orient(prc, S="p06")[:2])
            if fr:
                rows.append({**meta, "config": f"{tname}_p06_csf6", **fr})
            # cross-patient placebo
            pls = []
            for (dpl, nfx_p, presc_p), q in zip(pl, partners):
                prp = L.make_pairs(P, sk, tissue_x=tx, dose_for_S=dpl, n_fx_S=nfx_p, presc_S=presc_p)
                dS, dy, _, adE = L.orient(prp, S="p06")
                lt5 = adE < 5
                fr = L.fit_scan(dS[lt5], dy[lt5])
                if fr:
                    pls.append(fr)
            if pls:
                rows.append({**meta, "config": f"{tname}_p06_placebo", "slope": float(np.mean([f["slope"] for f in pls])),
                             "n": int(np.mean([f["n"] for f in pls])), "n_partners": len(pls),
                             "dS_max": float(np.mean([f["dS_max"] for f in pls]))})
    if mode == "syn":
        P2 = L.load_patient(pid, sc, mode, map_key="M_t1gd")
        for sk in P2["scans"]:
            pr = L.make_pairs(P2, sk, tissue_x=(2,))
            fr = L.fit_scan(*L.orient(pr, S="p06")[:2])
            if fr:
                rows.append({"id": pid, "tp": sk["tp"], "mode": mode, "n_fx": sk["n_fx"], "presc": sk["presc"],
                             "rano": sk["rano"], "weeks": sk["weeks"], "config": "GM_p06_mapT1", **fr})
    return pid, mode, rows, binrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--modes", default="syn,rigid")
    ap.add_argument("ids", nargs="*", type=int)
    a = ap.parse_args()
    L.RES.mkdir(parents=True, exist_ok=True)
    jobs = []
    for mode in a.modes.split(","):
        ids = a.ids or L.adc_ids(L.scans(mode))
        allids = L.adc_ids(L.scans(mode))
        for pid in ids:
            i = allids.index(pid)
            partners = [allids[(i + k) % len(allids)] for k in range(1, N_PARTNERS + 1)]
            jobs.append((pid, mode, partners))
    rows, bins = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for pid, mode, r, b in ex.map(run_patient, jobs):
            rows += r
            bins += b
            h = [x for x in r if x["config"] in ("headline", "GM_p06")]
            print(f"{mode} {pid:03d} " + " ".join(f"{x['config']}:{x['tp']}={x['slope']:.0f}(n={x['n']})" for x in h), flush=True)
    sfx = "" if not a.ids else "_subset"
    pd.DataFrame(rows).to_csv(L.RES / f"scan_slopes{sfx}.csv", index=False)
    pd.DataFrame(bins).to_csv(L.RES / f"pair_bins{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
