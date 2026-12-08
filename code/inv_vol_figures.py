"""Investigation (volume): summary figure from the inv_vol_* outputs.
(a) synthetic test: truth vs SyN log|J| by region; (b) CFB log|J| vs distance from ventricles / superficial CSF;
(c) per-patient dose-slope tests (WM log|J|, WM atrophy index, GM ADC) with and without geometric covariates.
Output: results/investigations/volume_proteas/figs/volume_diagnostics.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "investigations" / "volume_proteas"
R.mkdir(parents=True, exist_ok=True)
(R / "figs").mkdir(exist_ok=True)
syn = pd.read_csv(R / "synthetic_jacobian.csv")
prof = pd.read_csv(R / "cfb_logjac_profiles.csv")
dep = pd.read_csv(R / "cfb_depth_covariates.csv")
adc = pd.read_csv(R / "cfb_adc_depth_covariates.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
# (a)
pick = [("global3", "brain", "3% global expansion"), ("wm_shrink", "blob centre (r<=2 vox)", "local WM shrink"),
        ("ventricle", "ventricles", "ventricles (+0.28)"), ("ventricle", "GM/WM 2.1-4.1 mm from ventricles", "tissue 2-4 mm from vent."),
        ("ventricle", "GM/WM 4.1-6.1 mm from ventricles", "tissue 4-6 mm from vent."),
        ("intensity", "blob centre (r<=2 vox)", "no motion, T1 -15%"), ("intensity_up", "blob centre (r<=2 vox)", "no motion, T1 +15%")]
x = np.arange(len(pick))
tr = [syn[(syn.scenario == s) & (syn.region == r)].truth_mean.iloc[0] for s, r, _ in pick]
es = [syn[(syn.scenario == s) & (syn.region == r)].est_mean.iloc[0] for s, r, _ in pick]
ax[0].bar(x - 0.2, tr, 0.4, label="truth", color="#888")
ax[0].bar(x + 0.2, es, 0.4, label="SyN estimate", color="#d95f02")
ax[0].set_xticks(x, [p[2] for p in pick], rotation=35, ha="right", fontsize=8)
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_ylabel("mean log|J|")
ax[0].set_title("(a) Synthetic deformations, 2 mm SyN as in 08_syn_register", fontsize=9)
ax[0].legend(fontsize=8)
# (b)
for dist, ls in (("dist_vent", "-"), ("dist_sulc", "--")):
    for t, col in ((2, "#1b9e77"), (3, "#7570b3")):
        q = prof[(prof.dist == dist) & (prof.tissue == t)]
        mids = [float(b.strip("[)").split(",")[0]) + min(5, float(b.strip("[)").split(",")[1]) - float(b.strip("[)").split(",")[0])) / 2 for b in q.bin]
        ax[1].errorbar(mids, q.logjac, yerr=1.96 * q.logjac_se, ls=ls, color=col, marker="o", ms=3,
                       label=f"{'GM' if t == 2 else 'WM'}-like vs distance from {'ventricles' if dist == 'dist_vent' else 'superficial CSF/edge'}")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlim(0, 35)
ax[1].set_xlabel("distance (mm)")
ax[1].set_ylabel("log|J| (mean of patient medians)")
ax[1].set_title("(b) CFB-GBM log|J| follows depth, not only dose", fontsize=9)
ax[1].legend(fontsize=7)
# (c)
rows = [("logjac WM-like | none", dep, "WM log|J|, paper"), ("logjac WM-like | depth (linear)", dep, "WM log|J| + depth"),
        ("logjac WM-like | ventricle proximity", dep, "WM log|J| + ventricle prox."),
        ("dpf8 WM-like | none", dep, "WM atrophy index, no cov."), ("dpf8 WM-like | depth (linear)", dep, "WM atrophy index + depth"),
        ("adc GM-like | none", adc, "GM ADC, paper"), ("adc GM-like | depth (linear)", adc, "GM ADC + depth"),
        ("adc GM-like | ventricle + superficial + depth", adc, "GM ADC + all three")]
fr = [df[df.set == s].iloc[0] for s, df, _ in rows]
y = np.arange(len(rows))[::-1]
frac = [r.n_positive / r.n_patients for r in fr]
ax[2].barh(y, frac, color=["#7570b3"] * 5 + ["#1b9e77"] * 3)
for yi, r in zip(y, fr):
    ax[2].text(0.02, yi, f"{int(r.n_positive)}/{int(r.n_patients)}, p={r.wilcoxon_p:.2g}", va="center", fontsize=7, color="w")
ax[2].axvline(0.5, color="k", lw=0.8, ls=":")
ax[2].set_yticks(y, [r[2] for r in rows], fontsize=8)
ax[2].set_xlim(0, 1)
ax[2].set_xlabel("fraction of patients with positive slope")
ax[2].set_title("(c) Patient-level dose slopes with geometric covariates", fontsize=9)
fig.tight_layout()
fig.savefig(R / "figs" / "volume_diagnostics.png", dpi=120)
