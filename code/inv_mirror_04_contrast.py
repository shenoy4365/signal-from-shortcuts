"""Mirror investigation step 4 (post hoc, exploratory): model-free band contrast of homologous pairs.

Per patient (pair-weighted over scans): mean dADC (higher- minus lower-dose member) in pairs with
|dEQD2| >= 10 Gy minus that in pairs with |dEQD2| < 5 Gy. The <5 Gy band absorbs any hemisphere /
orientation offset. Patient-level sign-flip, Wilcoxon, sign test. Added after seeing fig_mirror.png
(right panel), so it is not a confirmatory test.
Output: results/investigations/mirror/band_contrast.csv
`--mapqc`: primary pair test excluding patients whose T1Gd/FLAIR mirror maps disagree by > 4 mm
(mapqc_sensitivity.csv).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ML", ROOT / "code" / "inv_mirror_lib.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def main():
    b = pd.read_csv(L.RES / "pair_bins.csv")
    rows = []
    for (mode, sub), f in [((m, s), f) for m in ("syn", "rigid") for s, f in
                           (("all", lambda d: d), ("excl_PD", lambda d: d[d.rano != "Progressive Disease (PD)"]))]:
        g = f(b[(b["mode"] == mode) & (b.tissue == "GM")])
        hi = g[g.dEQD2_band >= 10].groupby("id").apply(lambda h: np.average(h.dADC_mean, weights=h.n), include_groups=False)
        nhi = g[g.dEQD2_band >= 10].groupby("id").n.sum()
        lo = g[g.dEQD2_band == 0].groupby("id").apply(lambda h: np.average(h.dADC_mean, weights=h.n), include_groups=False)
        j = hi.index.intersection(lo.index)[nhi.reindex(hi.index.intersection(lo.index)).values >= 100]
        c = (hi[j] - lo[j]).values
        pos = int((c > 0).sum())
        rows.append({"mode": mode, "subset": sub, "n_patients": len(c), "mean_hi_minus_lo": c.mean(),
                     "se": c.std(ddof=1) / np.sqrt(len(c)), "median": np.median(c), "n_positive": pos,
                     "signflip_p": L.signflip_p(c), "wilcoxon_p": wilcoxon(c).pvalue,
                     "sign_test_p": binomtest(pos, len(c)).pvalue,
                     "mean_lo_band": lo[j].mean(), "lo_signflip_p": L.signflip_p(lo[j].values)})
    d = pd.DataFrame(rows)
    # expected contrast per unit slope: mean dS06 (>=10 Gy band) - mean dS06 (<5 Gy band), SyN, all scans
    sc = L.scans("syn")
    ex = []
    for pid in L.adc_ids(sc):
        P = L.load_patient(pid, sc, "syn")
        hs, ls, nh = [], [], []
        for sk in P["scans"]:
            pr = L.make_pairs(P, sk, tissue_x=(2,))
            dS, _, _, adE = L.orient(pr, S="p06")
            if (adE >= 10).sum() and (adE < 5).sum():
                hs.append(dS[adE >= 10].mean()); ls.append(dS[adE < 5].mean()); nh.append((adE >= 10).sum())
        if hs:
            ex.append(np.average(hs, weights=nh) - np.average(ls, weights=nh))
    k = float(np.mean(ex))
    d["dS06_contrast_mean"] = k
    d["expected_contrast_if_slope_78"] = 78 * k
    d["expected_contrast_if_slope_50"] = 50 * k
    d.to_csv(L.RES / "band_contrast.csv", index=False)
    print(L.fmt(d))


if __name__ == "__main__" and not __import__("sys").argv[1:]:
    main()


def map_qc_sensitivity():
    """Primary pair test excluding patients whose T1Gd- and FLAIR-derived mirror maps disagree by > 4 mm."""
    q = pd.read_csv(L.RES / "register_qc.csv")
    bad = set(q[q.t1gd_vs_flair_median_mm > 4].id)
    s = pd.read_csv(L.RES / "scan_slopes.csv")
    out = []
    for mode in ("syn", "rigid"):
        for cfg in ("GM_p06", "headline"):
            h = s[(s["mode"] == mode) & (s.config == cfg) & ~s.id.isin(bad)]
            r = L.patient_test(h, cfg)
            r.update(mode=mode, excluded=len(bad))
            out.append(r)
    d = pd.DataFrame(out)
    d.to_csv(L.RES / "mapqc_sensitivity.csv", index=False)
    print(L.fmt(d[["mode", "set", "excluded", "n_patients", "mean_slope", "mean_ci_lo", "mean_ci_hi", "signflip_p", "wilcoxon_p", "n_positive"]]))


if __name__ == "__main__" and __import__("sys").argv[1:] == ["--mapqc"]:
    map_qc_sensitivity()
