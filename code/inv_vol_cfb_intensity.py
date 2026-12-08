"""Investigation (volume): is the CFB-GBM WM log|J| dose slope explained by intensity change / baseline oedema?

The synthetic test (inv_vol_synthetic_jac.py) showed that a pure 15% T1Gd intensity change, with no
deformation, produces a spurious log|J| of -0.07 (darkening) to +0.17 (brightening) at 2 mm. Resolving
peritumoral oedema brightens T1Gd and is dose-correlated. Here, on the paper's own voxel tables
(data/derived_syn/voxels), we
  (a) measure the within-scan Spearman correlation of log|J| with the residual T1Gd change after SyN
      (t1gd) and with baseline normalised FLAIR (flair_base; sub-threshold oedema / gliosis proxy);
  (b) recompute per-patient dose slopes (method of 16_patient_slopes.py) for log|J| with the bin means of
      t1gd, flair_base and distance to CSF as extra covariates, and after excluding voxels with
      FLAIR_base above the scan's 75th percentile.
Output: results/investigations/volume_proteas/cfb_intensity_confound.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "inv_vol_cfb_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    sc = pd.read_csv(ROOT / "data" / "derived_syn" / "scans.csv")
    vs = []
    for p in sorted((ROOT / "data" / "derived_syn" / "voxels").glob("*.parquet")):
        v = pd.read_parquet(p).reindex(columns=["id", "tp", "dose", "dist_gtv", "dist_csf", "tissue0", "t1gd", "flair_base", "logjac"])
        vs.append(v[(v.dist_gtv >= 10) & v.tissue0.isin([2, 3])])
    v = pd.concat(vs, ignore_index=True).merge(sc[["id", "tp", "n_fx", "dose_presc", "rano_t0_to_tk"]], on=["id", "tp"])
    v = v[(v.dose < 0.85 * v.dose_presc) & np.isfinite(v.logjac)]
    cors = []
    for (pid, tp, t), h in v.groupby(["id", "tp", "tissue0"]):
        h = h.dropna(subset=["t1gd", "flair_base"])
        if len(h) < 500:
            continue
        h = h.sample(min(len(h), 20000), random_state=0)
        cors.append({"id": pid, "tp": tp, "tissue0": t, "r_lj_dt1gd": spearmanr(h.logjac, h.t1gd)[0],
                     "r_lj_flairbase": spearmanr(h.logjac, h.flair_base)[0], "r_dose_flairbase": spearmanr(h.dose, h.flair_base)[0],
                     "r_dose_dt1gd": spearmanr(h.dose, h.t1gd)[0]})
    cors = pd.DataFrame(cors)
    print(cors.groupby("tissue0").median(numeric_only=True).round(3))
    v["pv_csf"] = np.exp(-v.dist_csf / 4.0)
    res = []
    for t, tn in ((2, "GM-like"), (3, "WM-like")):
        d = v[v.tissue0 == t].dropna(subset=["t1gd", "flair_base"])
        q75 = d.groupby(["id", "tp"]).flair_base.transform(lambda x: x.quantile(0.75))
        for lab, dd, extra in (("baseline (paper method)", d, ()),
                               ("+ dT1Gd covariate", d, ("t1gd",)),
                               ("+ FLAIR_base covariate", d, ("flair_base",)),
                               ("+ CSF-proximity covariate", d, ("pv_csf",)),
                               ("+ all three covariates", d, ("t1gd", "flair_base", "pv_csf")),
                               ("FLAIR_base <= scan 75th pct", d[d.flair_base <= q75], ())):
            p = an.patient_slopes(dd, "logjac", extra=extra)
            res.append(an.summarise(p, f"logjac {tn} | {lab}"))
    res = pd.DataFrame(res)
    res.to_csv(OUT / "cfb_intensity_confound.csv", index=False)
    cors.to_csv(OUT / "cfb_intensity_correlations.csv", index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
