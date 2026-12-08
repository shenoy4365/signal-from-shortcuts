"""CNN shortcut experiment, step 3: evaluate the out-of-fold predictions.

For every scan, at the analysis voxels (normal brain >= 10 mm from the GTV, dose < 85% of prescription):
  skill        Pearson r between predicted and observed (scan-centred) FLAIR change
  slope tests  per-scan OLS on [1, S(EQD2), exp(-dist_GTV/15 mm)], S(x) = (x/60 Gy)^0.6, the paper's conventional
               slope; per patient the voxel-weighted mean over scans; Wilcoxon and sign-flip tests across patients.
               Applied to: observed change; each model's prediction; observed minus the anatomy-only prediction
               (CNN anatomy adjustment); and the dose-channel effect, pred - pred(dose channel = 0), regressed on the
               dose the model was given (own plan for "dose", another patient's plan for "borrow").
Tissue: all analysis voxels, < 6 mm and >= 6 mm from CSF; the same restricted to baseline classes P and B (the
paper's analysis tissue; classes from classes.py); and the FLAIR-hyperintense class alone.
Output: cnn_shortcut/results/{scan_metrics.csv, summary.csv, RESULTS.txt}
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
CACHE, RUNS, RES = HERE / "cache", HERE / "runs", HERE / "results"
# d: distance to CSF (mm); c: baseline k-means class (2 = P, 3 = B, 4 = FLAIR-hyperintense; classes.py).
# "pb*" use the paper's analysis tissue (classes P and B); the unprefixed sets also include class 4.
PB = lambda c: (c == 2) | (c == 3)  # noqa: E731
TISSUE = {"all": lambda d, c: d >= 0, "near_csf": lambda d, c: d < 6, "parenchyma": lambda d, c: d >= 6,
          "pb": lambda d, c: PB(c), "pb_near_csf": lambda d, c: PB(c) & (d < 6),
          "pb_parenchyma": lambda d, c: PB(c) & (d >= 6), "class4": lambda d, c: c == 4}


def ols_slope(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0][1]


def signflip(x, n=20000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    null = np.abs((rng.choice([-1, 1], (n, len(x))) * x).mean(1))
    return (1 + (null >= abs(x.mean())).sum()) / (n + 1)


def load_preds(tag):
    d = RUNS / tag
    out = {}
    for f in sorted(d.glob("fold*.npz")):
        z = np.load(f)
        out.update({k: z[k] for k in z.files})
    return out


def main():
    RES.mkdir(exist_ok=True)
    idx = pd.read_csv(CACHE / "index.csv")
    rows = []
    for k in (0.0, 0.05):
        P = {m: load_preds(f"{m}_k{k:g}_s0") for m in ("dose", "anat", "borrow")}
        if not all(P.values()):
            print("missing runs for k =", k)
            continue
        for r in idx.itertuples():
            key = f"{r.id:03d}_{r.tp}"
            if not all(f"{key}_pred" in P[m] for m in P):
                continue
            z = np.load(CACHE / f"{key}.npz")
            vx = tuple(z["vox"].astype(int))
            x = z["x"].astype(np.float32)
            y = z["y"].astype(np.float32)[vx]
            S = np.clip(x[4][vx], 0, None) ** 0.6
            Sb = np.clip(x[5][vx], 0, None) ** 0.6
            if k:
                y = y + k * S
                y = y - np.median(y)
            D = np.exp(-z["dist_gtv"] / 15)
            cls = np.load(CACHE / f"{key}_cls.npy")
            series = {"observed": y, "pred_dose": P["dose"][f"{key}_pred"], "pred_anat": P["anat"][f"{key}_pred"],
                      "pred_borrow": P["borrow"][f"{key}_pred"], "resid_anat": y - P["anat"][f"{key}_pred"]}
            attr = {"attr_dose": (P["dose"][f"{key}_pred"] - P["dose"][f"{key}_pred0"], S),
                    "attr_borrow": (P["borrow"][f"{key}_pred"] - P["borrow"][f"{key}_pred0"], Sb)}
            for tn, tf in TISSUE.items():
                m = tf(z["dist_csf"], cls)
                if m.sum() < 300 or np.ptp(S[m]) < 0.2:
                    continue
                X = np.column_stack([np.ones(m.sum()), S[m], D[m]])
                row = {"inject": k, "id": r.id, "tp": r.tp, "tissue": tn, "n": int(m.sum())}
                for nm, s in series.items():
                    row[f"slope_{nm}"] = ols_slope(s[m], X)
                for nm, (a, s) in attr.items():
                    row[f"slope_{nm}"] = ols_slope(a[m], np.column_stack([np.ones(m.sum()), s[m]])) if np.ptp(s[m]) > 0.1 else np.nan
                for mdl in ("dose", "anat", "borrow"):
                    row[f"r_{mdl}"] = np.corrcoef(series[f"pred_{mdl}"][m], y[m])[0, 1]
                rows.append(row)
    M = pd.DataFrame(rows)
    M.to_csv(RES / "scan_metrics.csv", index=False)
    cols = [c for c in M if c.startswith(("slope_", "r_"))]
    summ, lines = [], []
    for (k, tn), g in M.groupby(["inject", "tissue"]):
        pp = g.groupby("id").apply(lambda h: pd.Series({c: np.average(h[c].dropna(), weights=h.n[h[c].notna()])
                                                       if h[c].notna().any() else np.nan for c in cols}))
        lines.append(f"\n=== injected effect k = {k:g} | tissue = {tn} | {len(pp)} patients ===")
        for c in cols:
            v = pp[c].dropna()
            p_w = wilcoxon(v).pvalue if len(v) > 5 else np.nan
            rec = {"inject": k, "tissue": tn, "metric": c, "n_pat": len(v), "mean": v.mean(), "median": v.median(),
                   "frac_pos": (v > 0).mean(), "p_wilcoxon": p_w, "p_signflip": signflip(v.values)}
            summ.append(rec)
            lines.append(f"{c:22s} mean {v.mean():+.4f}  median {v.median():+.4f}  pos {100 * (v > 0).mean():3.0f}%"
                         f"  p_wilcox {p_w:.2g}  p_flip {rec['p_signflip']:.2g}")
        for a, b in (("r_dose", "r_anat"), ("r_dose", "r_borrow")):
            d = (pp[a] - pp[b]).dropna()
            lines.append(f"skill {a} - {b}: mean {d.mean():+.4f}, p_wilcox {wilcoxon(d).pvalue:.2g}")
    pd.DataFrame(summ).to_csv(RES / "summary.csv", index=False)
    txt = "\n".join(lines)
    (RES / "RESULTS.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
