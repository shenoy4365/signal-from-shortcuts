"""Investigation (WM ADC/FLAIR) step 11: summary figures.

fig_wm_classes.png   what the k-means classes contain (tissue_qc.csv from inv_wm_03)
fig_wm_slopes.png    per-patient dose slopes by stratum: real dose (inv_wm_04) vs cross-patient
                     placebo dose in <5 Gy tissue (inv_wm_09); median and 95% bootstrap CI
Output: results/investigations/wm_flair/fig_wm_classes.png, fig_wm_slopes.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "investigations" / "wm_flair"
RES.mkdir(parents=True, exist_ok=True)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#8a8984"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def boot_median(x, n=2000, seed=0):
    x = np.asarray(x)
    r = np.random.default_rng(seed)
    m = np.median(r.choice(x, (n, len(x))), axis=1)
    return np.median(x), np.quantile(m, 0.025), np.quantile(m, 0.975)


def fig_classes():
    q = pd.read_csv(RES / "tissue_qc.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    regs = [("deep_far_csf", "deep, far from CSF\n(expect WM)"),
            ("superficial", "superficial 4-8 mm\n(expect cortex)")]
    x = np.arange(len(regs))
    for k, (c, lab, col) in enumerate((("gm", "GM-like", C1), ("wm", "WM-like", C2), ("hy", "FLAIR-hyper", C3))):
        vals = [q[f"{r}_frac_{c}"].median() for r, _ in regs]
        ax[0].bar(x + (k - 1) * 0.26, vals, 0.24, color=col, label=lab)
    ax[0].set_xticks(x, [l for _, l in regs], fontsize=7)
    ax[0].set_ylabel("median fraction of tissue voxels")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("Where the k-means classes sit (188 patients)", fontsize=8)
    for j, (m, lab) in enumerate((("adc", "baseline ADC (1e-6 mm²/s)"), ("frac_dcsf<6", "fraction of voxels <6 mm from CSF"))):
        a = ax[j + 1]
        data = [q[f"{c}_{m}"].dropna() for c in ("gm", "wm", "hy")]
        bp = a.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
        for p, col in zip(bp["boxes"], (C1, C2, C3)):
            p.set_facecolor(col); p.set_alpha(0.8)
        for med in bp["medians"]:
            med.set_color(INK)
        a.set_xticks([1, 2, 3], ["GM-like", "WM-like", "FLAIR-hyper"])
        a.set_ylabel(lab)
    ax[1].set_title("WM-like has CSF-like ADC", fontsize=8)
    ax[2].set_title("WM-like is a CSF-boundary class", fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig_wm_classes.png", dpi=150)


def fig_slopes():
    real = pd.read_csv(RES / "anat_slopes.csv")
    pl = pd.read_csv(RES / "placebo_cross_slopes.csv")
    strata = [("WMlike", "WM-like (paper)"), ("WMlike_bnd", "WM-like <6 mm from CSF"), ("WMlike_deep", "WM-like >=6 mm from CSF"),
              ("GMlike", "GM-like (paper)"), ("SUPERF", "superficial GM-like (<10 mm)"), ("DEEP", "deep parenchyma (WM proxy)"),
              ("DEEP_N", "deep, baseline-normal"), ("SUPERF_N", "superficial, baseline-normal")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, (oc, unit) in zip(axes, (("fl_orig", "FLAIR slope (normalised intensity at 60 Gy)"), ("adc", "ADC slope (1e-6 mm²/s at 60 Gy)"))):
        for i, (sn, lab) in enumerate(strata):
            r = real[(real.stratum == sn) & (real.outcome == oc)]
            rp = r.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)
            p = pl[(pl.stratum == sn) & (pl.outcome == oc)]
            pp = p.groupby("id").slope_dose_only.mean() if len(p) else pd.Series(dtype=float)
            for s, off, col, name in ((rp, -0.15, C1, "real dose"), (pp, 0.15, C2, "other patient's dose, <5 Gy tissue")):
                if len(s) < 5:
                    continue
                m, lo, hi = boot_median(s.values)
                a.plot([lo, hi], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
                a.plot(m, i + off, "o", color=col, ms=5, mec="white", mew=1, label=name if i == 0 else None)
        a.axvline(0, color=MUTED, lw=0.8)
        a.set_yticks(range(len(strata)), [l for _, l in strata])
        a.invert_yaxis()
        a.set_xlabel(unit)
        a.grid(axis="x", color="#e6e5e0", lw=0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center", ncol=2)
    axes[0].set_title("FLAIR: per-patient dose slope, median (95% bootstrap CI)", fontsize=8)
    axes[1].set_title("ADC", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(RES / "fig_wm_slopes.png", dpi=150)


if __name__ == "__main__":
    fig_classes()
    fig_slopes()
