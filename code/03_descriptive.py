"""Descriptive dose-time-response curves (Aim 1, first look).

For each outcome (dFLAIR, dT1Gd, dADC, CSF conversion, new FLAIR hyperintensity) this computes,
for baseline-normal tissue (t0 GM or WM, >= MIN_DIST mm from the t0 GTV), the patient-level mean
change per dose bin, then averages over patients (patients are the unit; 95% bootstrap CI over
patients). Curves are split by time since end of RT and by fractionation arm.
Output: results/aim1_descriptive/<outcome>.png and summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data" / "derived"
OUT = ROOT / "results" / "aim1_descriptive"
MIN_DIST = 20.0
TWIN = [(-10, 8, "0-8 wk"), (8, 20, "8-20 wk"), (20, 35, "20-35 wk"), (35, 80, ">35 wk")]
OUTCOMES = {"flair": "Δ FLAIR (normalised)", "t1gd": "Δ T1Gd (normalised)", "adc": "Δ ADC (×10⁻⁶ mm²/s)",
            "csf_conv": "fraction of tissue turning CSF-like", "hyp_new": "fraction newly FLAIR-hyperintense"}
rng = np.random.default_rng(0)


def arm(r):
    if r.n_fx == 30 and r.dose_presc == 60:
        return "60 Gy/30 fx"
    if r.n_fx == 15:
        return "40 Gy/15 fx"
    return "other"


def patient_curves(b, out):
    d = b[(b.tissue0.isin([2, 3])) & (b.dist_gtv_mean >= MIN_DIST)].copy()
    if out in ("csf_conv", "hyp_new"):
        d = d[d[f"{out}_count"] > 0]
        agg = d.groupby(["id", "tp", "dose_bin"], observed=True)[[f"{out}_sum", f"{out}_count"]].sum()
        val = agg[f"{out}_sum"] / agg[f"{out}_count"]
        n = agg[f"{out}_count"]
    else:
        d = d[d[f"{out}_count"] > 0]
        d["w"] = d[f"{out}_count"]
        d["wx"] = d[f"{out}_mean"] * d["w"]
        agg = d.groupby(["id", "tp", "dose_bin"], observed=True)[["wx", "w"]].sum()
        val = agg["wx"] / agg["w"]
        n = agg["w"]
    pc = pd.DataFrame({"val": val, "n": n}).reset_index()
    pc = pc[pc.n >= 50]
    meta = b.drop_duplicates(["id", "tp"])[["id", "tp", "weeks_since_rt_end", "n_fx", "dose_presc"]]
    pc = pc.merge(meta, on=["id", "tp"])
    pc["arm"] = pc.apply(arm, axis=1)
    pc["twin"] = pd.cut(pc.weeks_since_rt_end, [t[0] for t in TWIN] + [TWIN[-1][1]], labels=[t[2] for t in TWIN])
    return pc


def boot(x, B=1000):
    x = np.asarray(x)
    if len(x) < 3:
        return np.nan, np.nan
    m = rng.choice(x, (B, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    b = pd.read_parquet(DER / "bins.parquet")
    b["dose_bin"] = b["dose_bin"].astype(float)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for out, label in OUTCOMES.items():
        if f"{out}_count" not in b:
            continue
        pc = patient_curves(b, out)
        fig, axes = plt.subplots(1, len(TWIN), figsize=(16, 3.8), sharey=True)
        for ax, (_, _, tw) in zip(axes, TWIN):
            for a, col in (("60 Gy/30 fx", "#0f7c86"), ("40 Gy/15 fx", "#c47a12")):
                g = pc[(pc.twin == tw) & (pc.arm == a)]
                if g.empty:
                    continue
                s = g.groupby("dose_bin").val.agg(["mean", "count", list])
                s = s[s["count"] >= 3]
                ci = np.array([boot(v) for v in s["list"]])
                ax.plot(s.index, s["mean"], "-o", ms=3, color=col, label=f"{a} (n={g.id.nunique()})")
                if len(ci):
                    ax.fill_between(s.index, ci[:, 0], ci[:, 1], color=col, alpha=0.18)
                for dbin, r in s.iterrows():
                    rows.append({"outcome": out, "twin": tw, "arm": a, "dose_bin": dbin, "mean": r["mean"],
                                 "n_patients": r["count"]})
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(f"{tw} after RT")
            ax.set_xlabel("local physical dose (Gy)")
            ax.legend(fontsize=7)
        axes[0].set_ylabel(label)
        fig.suptitle(f"{label}: baseline-normal GM/WM ≥{MIN_DIST:g} mm from tumour; mean over patients, 95% bootstrap CI", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"{out}.png", dpi=130)
        plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
