"""Paper figures (Aim 1). Writes PNG/PDF into paper/figures/.

fig1_example   : one patient: baseline T1Gd with GTV and isodose lines, analysis mask coloured by
                 dose, follow-up Delta ADC, and that patient's ADC change vs dose
fig2_descriptive: patient-level mean change vs local dose by time window and schedule
                 (ADC GM-like, ADC WM-like, FLAIR GM+WM), normal brain outside the target
fig4_cv        : cross-validated within-scan R^2 by model (ADC GM-like and WM-like)
Usage: python code/12_paper_figures.py [fig1 fig2 fig4]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
DER = ROOT / "data" / "derived"
TEAL, AMBER, GREY = "#0f7c86", "#c47a12", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight")
    print("wrote", name)


def ndi_edt(m):
    from scipy import ndimage as ndi
    return ndi.distance_transform_edt(m, sampling=2.0)


def fig1(pid=None):
    b = pd.read_parquet(DER / "bins.parquet")
    if pid is None:  # ADC patient on the 60/30 arm with a t2 scan and most analysable ADC voxels
        c = b[(b.n_fx == 30) & (b.tp == "t2") & (b.adc_count > 0)].groupby("id").adc_count.sum()
        pid = int(c.idxmax())
    zr = np.load(ROOT / "data" / "cfb_gbm_2mm" / f"{pid:03d}.npz")
    zp = np.load(ROOT / "data" / "cfb_gbm_2mm_proc" / f"{pid:03d}.npz")
    synp = ROOT / "data" / "cfb_gbm_2mm_syn" / f"{pid:03d}.npz"
    zs = np.load(synp) if synp.exists() else None
    tk = "t2"
    dose = zr["rtdose"].astype(float)
    gtv = zr["t0_gtv"] > 127
    z = int(np.argmax((dose > 30).sum((0, 1)) * (gtv.sum((0, 1)) > 0)))  # slice through tumour and high dose
    t1 = zp["t0_t1gd_n4"].astype(float)[:, :, z]
    m0 = zr["t0_brain_mask"][:, :, z] >= 230
    adc_k = (zs[f"{tk}_adc_syn"] if zs is not None and f"{tk}_adc_syn" in zs.files else zr[f"{tk}_adc"]).astype(float)[:, :, z]
    seg0 = zp["t0_seg"][:, :, z]
    edge = ndi_edt(zr["t0_brain_mask"] >= 230)[:, :, z]
    show = m0 & (edge >= 4) & np.isin(seg0, (2, 3, 4, 5))       # hide CSF and the brain edge
    dadc = np.where(show, adc_k - zr["t0_adc"].astype(float)[:, :, z], np.nan)
    presc = float(b[b.id == pid].dose_presc.iloc[0])
    from scipy import ndimage as ndi
    dist = ndi.distance_transform_edt(~gtv, sampling=2.0)[:, :, z]
    mask = m0 & np.isin(seg0, (2, 3)) & (dist >= 10) & (dose[:, :, z] < 0.85 * presc)
    rot = lambda a: np.rot90(a)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    ax[0].imshow(rot(t1), cmap="gray", vmax=np.percentile(t1[m0], 99.5))
    ax[0].contour(rot(gtv[:, :, z]), [0.5], colors="red", linewidths=1)
    cs = ax[0].contour(rot(dose[:, :, z]), [20, 40, 0.95 * presc], colors=["#4aa3df", "#f2c14e", "#e4572e"], linewidths=0.9)
    ax[0].set_title(f"(a) T1Gd, GTV, isodoses 20/40/{0.95 * presc:.0f} Gy", fontsize=9, loc="left")
    ax[1].imshow(rot(t1), cmap="gray", vmax=np.percentile(t1[m0], 99.5))
    im = ax[1].imshow(rot(np.where(mask, dose[:, :, z], np.nan)), cmap="viridis", vmin=0, vmax=presc)
    plt.colorbar(im, ax=ax[1], fraction=0.046, label="dose (Gy)")
    ax[1].set_title("(b) analyzed tissue, local dose", fontsize=9, loc="left")
    ax[2].imshow(rot(t1), cmap="gray", vmax=np.percentile(t1[m0], 99.5))
    im = ax[2].imshow(rot(dadc), cmap="RdBu_r", vmin=-300, vmax=300)
    plt.colorbar(im, ax=ax[2], fraction=0.046, label="ΔADC (×10⁻⁶ mm²/s)")
    ax[2].set_title(f"(c) ΔADC, {tk} − t0", fontsize=9, loc="left")
    for a in ax[:3]:
        a.axis("off")
    g = b[(b.id == pid) & b.tissue0.isin([2, 3]) & (b.adc_count >= 30) & (b.dist_gtv_mean >= 10)]
    for tp, col in (("t1", AMBER), ("t2", TEAL)):
        h = g[g.tp == tp]
        if len(h):
            h = h.assign(wx=h.adc_mean * h.adc_count).groupby("dose_bin", observed=True)[["wx", "adc_count"]].sum()
            wk = b[(b.id == pid) & (b.tp == tp)].weeks_since_rt_end.iloc[0]
            ax[3].plot(h.index.astype(float), h.wx / h.adc_count, "-o", ms=3, color=col, label=f"{tp}: {wk:.0f} wk after RT")
    ax[3].axvline(0.85 * presc, color=GREY, ls="--", lw=0.8)
    ax[3].text(0.85 * presc, ax[3].get_ylim()[0], "target excluded ", fontsize=7, va="bottom", ha="right", rotation=90, color=GREY)
    ax[3].axhline(0, color=GREY, lw=0.6)
    ax[3].set_xlabel("local dose (Gy)"); ax[3].set_ylabel("mean ΔADC (×10⁻⁶ mm²/s)")
    ax[3].set_title("(d) ΔADC vs local dose", fontsize=9, loc="left")
    ax[3].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "fig1_example")


def patient_curves(b, outcome, tissue, rng):
    g = b[b.tissue0.isin(tissue) & (b.dist_gtv_mean >= 10) & (b[f"{outcome}_count"] >= 30) & (b.dose_mean < 0.85 * b.dose_presc)].copy()
    g["arm"] = np.where(g.n_fx == 15, "40.05 Gy/15 fx", np.where((g.n_fx == 30) & (g.dose_presc == 60), "60 Gy/30 fx", "other"))
    g = g[g.arm != "other"]
    g["eqd2"] = g.dose_mean * (g.dose_mean / g.n_fx + 2) / 4
    g["band"] = (g.eqd2 // 6) * 6 + 3
    g["twin"] = pd.cut(g.weeks_since_rt_end, [-5, 8, 20, 60], labels=["0–8 wk", "8–20 wk", ">20 wk"])
    g["wx"] = g[f"{outcome}_mean"] * g[f"{outcome}_count"]
    pp = g.groupby(["arm", "twin", "id", "tp", "band"], observed=True)[["wx", f"{outcome}_count"]].sum()
    pp["v"] = pp.wx / pp[f"{outcome}_count"]
    pp = pp.reset_index()
    ref = pp[pp.band < 6].set_index(["id", "tp"]).v.rename("ref")
    pp = pp.join(ref, on=["id", "tp"]).dropna(subset=["ref"])
    pp["c"] = pp.v - pp.ref
    out = []
    for (arm, tw, band), h in pp.groupby(["arm", "twin", "band"], observed=True):
        v = h.groupby("id").c.mean().values
        if len(v) >= 4:
            bs = rng.choice(v, (1000, len(v))).mean(1)
            out.append((arm, tw, band, v.mean(), *np.percentile(bs, [2.5, 97.5]), len(v)))
    return pd.DataFrame(out, columns=["arm", "twin", "band", "mean", "lo", "hi", "n"])


def fig2():
    b = pd.read_parquet(DER / "bins.parquet")
    rng = np.random.default_rng(0)
    rows = [("adc", (2,), "ΔADC, class P (×10⁻⁶ mm²/s)"), ("adc", (3,), "ΔADC, class B (×10⁻⁶ mm²/s)"),
            ("flair", (2, 3), "Δ normalized FLAIR, classes P+B")]
    tw = ["0–8 wk", "8–20 wk", ">20 wk"]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 7.5), sharex=True)
    for r, (oc, tis, lab) in enumerate(rows):
        d = patient_curves(b, oc, tis, rng)
        for c, w in enumerate(tw):
            ax = axes[r, c]
            ns = []
            for arm, col in (("60 Gy/30 fx", TEAL), ("40.05 Gy/15 fx", AMBER)):
                h = d[(d.arm == arm) & (d.twin == w)]
                if len(h):
                    ax.plot(h.band, h["mean"], "-o", ms=3, color=col, label=arm)
                    ns.append(f"n≤{h.n.max()}")
                    ax.fill_between(h.band, h.lo, h.hi, color=col, alpha=0.18, lw=0)
            ax.axhline(0, color=GREY, lw=0.6)
            if r == 0:
                ax.set_title(f"{w} after end of RT")
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
            if r == len(rows) - 1:
                ax.set_xlabel("local EQD2 (Gy, α/β = 2)")
            ax.text(0.02, 0.97, " / ".join(ns), transform=ax.transAxes, fontsize=7, va="top", color=GREY)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=9)
    save(fig, "fig2_descriptive")


def fig4():
    res = ROOT / "results" / "aim1_model_comparison"
    order = ["binned", "static", "linear", "power", "emax"]
    names = {"binned": "non-\nparametric", "static": "static\npower", "linear": "kinetic\nlinear",
             "power": "kinetic\npower", "emax": "kinetic\nEmax"}
    tags = [t for t in ("adc_gm", "adc_gm_syn") if (res / f"cv_{t}.csv").exists()]
    fig, axes = plt.subplots(1, len(tags), figsize=(4.4 * len(tags), 3.1), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tags):
        r = pd.read_csv(res / f"cv_{t}.csv", keep_default_na=False, na_values=[""])
        null = r[r.model == "null"].set_index("fold").rmse
        r["r2"] = 1 - (r.rmse / r.fold.map(null)) ** 2
        for i, m in enumerate(order):
            v = r[r.model == m].r2.values
            ax.bar(i, v.mean(), color=TEAL if m != "binned" else GREY, alpha=0.85)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, s=8, color="k", zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([names[m] for m in order], fontsize=7)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(("(b) " if t.endswith("_syn") else "(a) ") + t.replace("adc_", "ADC ").replace("gm", "class P").replace("wm", "class B").replace("_syn", ", SyN").replace("class P", "class P, rigid" if not t.endswith("_syn") else "class P"), fontsize=9, loc="left")
    axes[0].set_ylabel("held-out within-scan $R^2$\n(per fold; bar = mean)")
    fig.tight_layout()
    save(fig, "fig4_cv")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig2", "fig4"]
    for w in which:
        globals()[w]()
