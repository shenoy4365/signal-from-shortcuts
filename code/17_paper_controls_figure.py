"""Paper figures for the negative-control analyses (relabelled tissue classes).

fig3_controls.pdf  (a,b) per-patient dose slopes with the real dose vs another patient's dose map in
                   <5 Gy tissue (cross-patient placebo), FLAIR and ADC, by stratum
                   (inputs: results/investigations/wm_flair/anat_slopes.csv, placebo_cross_slopes.csv)
                   (c) ADC, class P, SyN: conventional slope vs geometry-matched mirror-pair slope,
                   placebo and injected-signal check (input: results/investigations/mirror/patient_slopes.csv)
figS_classes.pdf   what the k-means classes contain (results/investigations/wm_flair/tissue_qc.csv)

Class names: k-means "GM-like" = class P (parenchymal); "WM-like" = class B (CSF-boundary).
Usage: python code/17_paper_controls_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WM = ROOT / "results" / "investigations" / "wm_flair"
MIR = ROOT / "results" / "investigations" / "mirror"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#7a5cc7"
INK, MUTED, GRID = "#0b0b0b", "#8a8984", "#e6e5e0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

STRATA = [("WMlike", "class B (CSF-boundary)"), ("WMlike_bnd", "class B, <6 mm from CSF"),
          ("WMlike_deep", "class B, ≥6 mm from CSF"), ("GMlike", "class P (parenchymal)"),
          ("SUPERF", "class P, superficial (<10 mm deep)"), ("DEEP", "deep parenchyma")]


def boot_median(x, n=2000, seed=0):
    x = np.asarray(x)
    r = np.random.default_rng(seed)
    m = np.median(r.choice(x, (n, len(x))), axis=1)
    return np.median(x), np.quantile(m, 0.025), np.quantile(m, 0.975)


def mean_ci(x):
    x = np.asarray(x)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - 1.96 * se, x.mean() + 1.96 * se


def panel_placebo(a, oc, unit, real, pl, legend):
    for i, (sn, lab) in enumerate(STRATA):
        r = real[(real.stratum == sn) & (real.outcome == oc)]
        rp = r.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)
        p = pl[(pl.stratum == sn) & (pl.outcome == oc)]
        # same aggregation as inv_wm_lib.patient_test: mean over partners per scan, then voxel-weighted per patient
        if len(p):
            g = p.groupby(["id", "tp"]).agg(slope=("slope_dose_only", "mean"), n=("n", "mean")).reset_index()
            pp = g.groupby("id").apply(lambda h: np.average(h.slope, weights=h.n), include_groups=False)
        else:
            pp = pd.Series(dtype=float)
        for s, off, col, name in ((rp, -0.17, C1, "own dose map"), (pp, 0.17, C2, "another patient's dose map (<5 Gy tissue)")):
            if len(s) < 5:
                continue
            m, lo, hi = boot_median(s.values)
            a.plot([lo, hi], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
            a.plot(m, i + off, "o", color=col, ms=4.5, mec="white", mew=0.8, label=name if (i == 0 and legend) else None)
    a.axvline(0, color=MUTED, lw=0.8)
    a.set_yticks(range(len(STRATA)), [l for _, l in STRATA])
    a.set_xlabel(unit)
    a.grid(axis="x", color=GRID, lw=0.6)
    a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))


def fig_controls():
    real = pd.read_csv(WM / "anat_slopes.csv")
    pl = pd.read_csv(WM / "placebo_cross_slopes.csv")
    real = pd.concat([real, pd.read_csv(WM / "logjac_real_slopes.csv").assign(outcome="logjac")], ignore_index=True)
    pl = pd.concat([pl, pd.read_csv(WM / "placebo_cross_logjac_slopes.csv")], ignore_index=True)
    ms = pd.read_csv(MIR / "patient_slopes.csv")
    ms = ms[ms["mode"] == "syn"]
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.85], hspace=0.55, wspace=0.08)
    a1 = fig.add_subplot(gs[0, 0])
    a2 = fig.add_subplot(gs[0, 1], sharey=a1)
    a2b = fig.add_subplot(gs[0, 2], sharey=a1)
    panel_placebo(a1, "fl_orig", "FLAIR slope at 60 Gy EQD2", real, pl, True)
    panel_placebo(a2, "adc", "ADC slope at 60 Gy EQD2 (×10⁻⁶ mm²/s)", real, pl, False)
    panel_placebo(a2b, "logjac", "log|J| slope at 60 Gy EQD2", real, pl, False)
    plt.setp(a2.get_yticklabels(), visible=False)
    plt.setp(a2b.get_yticklabels(), visible=False)
    a2b.set_title("\n(c) Local volume (log|J|)", fontsize=9, loc="left")
    a1.invert_yaxis()
    a1.set_title("\n(a) FLAIR", fontsize=9, loc="left")
    a2.set_title("\n(b) ADC", fontsize=9, loc="left")
    fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2)

    a3 = fig.add_subplot(gs[1, :])
    cfgs = [("headline", "conventional slope\n(class P, SyN)", C1),
            ("GM_p06", "mirror pairs\n(geometry-matched)", C4),
            ("GM_p06_csf6", "mirror pairs,\n≥6 mm from CSF", C4),
            ("GM_p06_placebo", "mirror pairs,\nanother patient's dose", C2)]
    rng = np.random.default_rng(1)
    for i, (c, lab, col) in enumerate(cfgs):
        s = ms[ms.config == c].slope.values
        a3.scatter(i + rng.uniform(-0.18, 0.18, len(s)), s, s=7, color=col, alpha=0.35, lw=0)
        m, lo, hi = mean_ci(s)
        a3.plot([i + 0.3] * 2, [lo, hi], color=INK, lw=1.6)
        a3.plot(i + 0.3, m, "o", color=INK, ms=4.5)
    a3.axhline(0, color=MUTED, lw=0.8)
    a3.set_xticks(range(len(cfgs)), [l for _, l, _ in cfgs])
    a3.set_ylim(-700, 900)
    a3.set_ylabel("per-patient slope\n(×10⁻⁶ mm²/s at 60 Gy EQD2)")
    a3.set_title("(d) ADC, class P (SyN)", fontsize=9, loc="left")
    a3.grid(axis="y", color=GRID, lw=0.6)
    fig.savefig(OUT / "fig3_controls.pdf", bbox_inches="tight")


def fig_classes():
    q = pd.read_csv(WM / "tissue_qc.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    regs = [("deep_far_csf", "deep, far from CSF\n(expected: white matter)"),
            ("superficial", "superficial 4–8 mm\n(expected: cortex)")]
    names = (("gm", "class P", C1), ("wm", "class B", C2), ("hy", "FLAIR-bright", C3))
    x = np.arange(len(regs))
    for k, (c, lab, col) in enumerate(names):
        ax[0].bar(x + (k - 1) * 0.26, [q[f"{r}_frac_{c}"].median() for r, _ in regs], 0.24, color=col, label=lab)
    ax[0].set_xticks(x, [l for _, l in regs], fontsize=8)
    ax[0].set_ylabel("median fraction of tissue voxels")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("(a) Where the k-means classes sit", fontsize=9, loc="left")
    for j, (m, lab, t) in enumerate((("adc", "baseline ADC (×10⁻⁶ mm²/s)", "(b) Baseline ADC"),
                                     ("frac_dcsf<6", "fraction of voxels <6 mm from CSF", "(c) CSF proximity"))):
        a = ax[j + 1]
        bp = a.boxplot([q[f"{c}_{m}"].dropna() for c, _, _ in names], widths=0.5, patch_artist=True, showfliers=False)
        for p, (_, _, col) in zip(bp["boxes"], names):
            p.set_facecolor(col); p.set_alpha(0.8)
        for med in bp["medians"]:
            med.set_color(INK)
        a.set_xticks([1, 2, 3], [n for _, n, _ in names])
        a.set_ylabel(lab)
        a.set_title(t, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "figS_classes.pdf", bbox_inches="tight")


if __name__ == "__main__":
    fig_controls()
    fig_classes()
