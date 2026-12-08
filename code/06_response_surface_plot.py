"""Plot the fitted dose-time response against the data (Aim 1).

Both model and data are shown as a within-scan contrast: change at dose D minus change in the
same scan's 0-8 Gy tissue. This removes the free per-scan offset c_ik, so model and data are
directly comparable. Model bands: 90% posterior interval of A_pop * [S(EQD2(D)) - S(EQD2(4))] * K(t).
Data: patient-level mean contrast per dose bin, averaged over patients in each time window
(95% bootstrap CI over patients).
Usage: python code/06_response_surface_plot.py adc_notarget_gm [flair_notarget_gm ...]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
RES = ROOT / "results" / "aim1_kinetic"
WINDOWS = [(0, 10, 5), (10, 22, 16), (22, 50, 32)]   # weeks from RT midpoint: (lo, hi, plotted t)
rng = np.random.default_rng(1)


def eqd2(D, n, ab):
    return D * (D / n + ab) / (2 + ab)


def main(tag):
    outcome = tag.split("_")[0]
    parts = tag.split("_")
    tissue = [2] if "gm" in parts else [3] if "wm" in parts else [2, 3]
    shape = next((p for p in ("power", "emax", "static") if p in parts), "linear")
    post = np.load(RES / f"posterior_{tag}.npz")
    b = pd.read_parquet((DER.parent / "derived_syn" if "syn" in parts else DER) / "bins.parquet")
    b = b[b.tissue0.isin(tissue) & (b.dist_gtv_mean >= 10) & (b[f"{outcome}_count"] >= 30)]
    if "notarget" in tag:
        b = b[b.dose_mean < 0.85 * b.dose_presc]
    b = b[(b.n_fx == 30) & (b.dose_presc == 60)].copy()        # one arm for a clean dose axis
    b["t_mid"] = b.weeks_since_rt_end + b.n_fx / 10.0
    b["w"] = b[f"{outcome}_count"]
    b["wx"] = b[f"{outcome}_mean"] * b.w
    b["db"] = (b.dose_mean // 6) * 6 + 3
    pp = b.groupby(["id", "tp", "db"])[["wx", "w"]].sum()
    pp["v"] = pp.wx / pp.w
    pp = pp.reset_index()
    ref = pp[pp.db < 8].groupby(["id", "tp"]).apply(lambda g: np.average(g.v, weights=g.w)).rename("ref")
    pp = pp.merge(ref.reset_index(), on=["id", "tp"])
    pp["contrast"] = pp.v - pp.ref
    pp = pp.merge(b.drop_duplicates(["id", "tp"])[["id", "tp", "t_mid"]], on=["id", "tp"])

    D = np.linspace(4, 50, 60)
    A, kon, koff, P = (post[k] for k in ("A_pop", "kon", "koff", "P"))
    # data points average over patients, so compare with the population MEAN curve:
    # E[A_i] = A_pop * exp(sd_A^2 / 2) for log-normal sensitivity (A_pop itself is the median patient)
    A = A * np.exp(post["sd_A"] ** 2 / 2.0)
    ab = 2.0
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(13, 3.8), sharey=True)
    for ax, (lo, hi, t) in zip(axes, WINDOWS):
        K = (1 - np.exp(-kon * t)) * (P + (1 - P) * np.exp(-koff * t))
        if shape == "static":
            K = np.ones_like(K)
        e, e4 = eqd2(D, 30, ab)[None, :], eqd2(4.0, 30, ab)
        if shape in ("power", "static"):
            g = post["gamma"][:, None]
            S = (e / 60) ** g - (e4 / 60) ** g
        elif shape == "emax":
            h = post["ed50"][:, None]
            S = (e / (e + h) - e4 / (e4 + h)) * (60 + h) / 60
        else:
            S = (e - e4) / 60.0
        curves = (A * K)[:, None] * S
        ax.fill_between(D, *np.percentile(curves, [5, 95], axis=0), color="#0f7c86", alpha=0.25, label="model (population mean) 90% interval")
        ax.plot(D, np.median(curves, 0), color="#0f7c86", lw=2, label="model median")
        g = pp[(pp.t_mid >= lo) & (pp.t_mid < hi) & (pp.db >= 8)]
        s = g.groupby("db").contrast.agg(["mean", "count", list])
        s = s[s["count"] >= 3]
        ci = np.array([np.percentile(rng.choice(v, (1000, len(v))).mean(1), [2.5, 97.5]) for v in s["list"]])
        if len(s):
            ax.errorbar(s.index, s["mean"], yerr=[s["mean"] - ci[:, 0], ci[:, 1] - s["mean"]], fmt="o",
                        color="#c47a12", ms=4, capsize=2, label=f"data (n={g.id.nunique()} patients)")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"{lo}-{hi} wk from RT midpoint (model at {t} wk)")
        ax.set_xlabel("local physical dose, 60 Gy/30 fx arm (Gy)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel(f"Δ{outcome.upper()} vs same scan's 0–8 Gy tissue")
    fig.suptitle(f"{tag}: fitted kinetic dose-time response vs data", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / f"response_{tag}.png", dpi=130)
    print("wrote", RES / f"response_{tag}.png")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
