"""Investigation (volume) side check: does the depth/ventricle-proximity covariate that removes the log|J| and
atrophy-index dose slopes also remove the paper's primary GM-like ADC dose slope (SyN)?
Same method as inv_vol_cfb_depth.py, outcome = ADC change after SyN (x1e-6 mm^2/s), patients with ADC.
Output: results/investigations/volume_proteas/cfb_adc_depth_covariates.csv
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
v = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * v.dose_presc) & v.adc.notna()]
v["pv_vent"] = np.exp(-v.dist_vent / 6.0)
v["pv_sulc"] = np.exp(-v.dist_sulc / 4.0)
v["depth"] = v.dist_sulc / 20.0
nopd = v.rano_t0_to_tk != "Progressive Disease (PD)"
res = []
for t, tn in ((2, "GM-like"), (3, "WM-like")):
    d = v[v.tissue0 == t]
    for lab, dd, ex in (("none", d, ()), ("ventricle proximity", d, ("pv_vent",)), ("superficial-CSF proximity", d, ("pv_sulc",)),
                        ("depth (linear)", d, ("depth",)), ("ventricle + superficial + depth", d, ("pv_vent", "pv_sulc", "depth")),
                        (">=10 mm ventricles & >=6 mm superficial CSF", d[(d.dist_vent >= 10) & (d.dist_sulc >= 6)], ()),
                        ("excl. PD, ventricle + superficial + depth", d[nopd.loc[d.index]], ("pv_vent", "pv_sulc", "depth"))):
        res.append(an.summarise(an.patient_slopes(dd, "adc", extra=ex), f"adc {tn} | {lab}"))
res = pd.DataFrame(res)
res.to_csv(OUT / "cfb_adc_depth_covariates.csv", index=False)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
