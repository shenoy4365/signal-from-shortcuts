"""Investigation (volume): which geometric covariate absorbs the CFB-GBM log|J| / dpf dose slopes?

Per-patient slopes (inv_vol_cfb_analysis.patient_slopes) on the paper selection (>= 10 mm from GTV,
< 85% Rx), adding one proximity covariate at a time: ventricles exp(-d_vent/6 mm), superficial CSF /
brain edge exp(-d_sulc/4 mm), and depth (d_sulc/20 mm, linear). Also a spatially-matched variant:
slopes estimated only within voxels 10-30 mm from superficial CSF and 6-20 mm from ventricles.
Output: results/investigations/volume_proteas/cfb_depth_covariates.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "inv_vol_cfb_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)

v, sc = an.load()
v = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * v.dose_presc)]
v["pv_vent"] = np.exp(-v.dist_vent / 6.0)
v["pv_sulc"] = np.exp(-v.dist_sulc / 4.0)
v["depth"] = v.dist_sulc / 20.0
res = []
for t, tn in ((2, "GM-like"), (3, "WM-like")):
    d = v[v.tissue0 == t]
    mid = d[(d.dist_sulc >= 10) & (d.dist_sulc <= 30) & (d.dist_vent >= 6) & (d.dist_vent <= 20)]
    for y in ("logjac", "dpf8"):
        for lab, dd, ex in (("none", d, ()), ("ventricle proximity", d, ("pv_vent",)), ("superficial-CSF proximity", d, ("pv_sulc",)),
                            ("depth (linear)", d, ("depth",)), ("ventricle + superficial", d, ("pv_vent", "pv_sulc")),
                            ("ventricle + superficial + depth", d, ("pv_vent", "pv_sulc", "depth")),
                            ("matched shell: 10-30 mm superficial, 6-20 mm ventricles", mid, ())):
            res.append(an.summarise(an.patient_slopes(dd, y, extra=ex), f"{y} {tn} | {lab}"))
res = pd.DataFrame(res)
res.to_csv(OUT / "cfb_depth_covariates.csv", index=False)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
