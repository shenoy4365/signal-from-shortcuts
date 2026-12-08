"""Investigation (WM ADC/FLAIR) step 3: what are the k-means 'GM-like' and 'WM-like' classes?

No atlas or non-contrast T1 is available, so we use anatomy that does not depend on intensity:
  depth  = distance from the baseline brain-mask surface
  dcsf   = distance from the baseline k-means CSF class
Deep tissue far from CSF (depth >= 20 mm, dcsf >= 6 mm) is overwhelmingly white matter in an adult
brain (centrum semiovale, corona radiata) apart from thalamus/basal ganglia; superficial tissue
(depth 4-8 mm) adjacent to sulcal CSF is mostly cortex. If the classes were GM and WM, 'WM-like'
should dominate deep tissue and 'GM-like' the superficial ribbon.
Also reports, per class, baseline T1Gd / FLAIR (normalised to the scan's parenchymal median) and
ADC, and saves example slices.
Output: results/investigations/wm_flair/tissue_qc.csv, tissue_qc_summary.csv, fig_tissue_examples.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SRC, PROC = ROOT / "data" / "cfb_gbm_2mm", ROOT / "data" / "cfb_gbm_2mm_proc"
RES = ROOT / "results" / "investigations" / "wm_flair"
RES.mkdir(parents=True, exist_ok=True)


def main():
    rows = []
    ex = []
    for p in sorted(PROC.glob("*.npz")):
        pid = int(p.stem)
        zp, zr = np.load(p), np.load(SRC / p.name)
        if "t0_seg" not in zp.files or int(zp["t0_seg_quality"]) != 1:
            continue
        seg = zp["t0_seg"]
        m = zr["t0_brain_mask"] >= 128
        gtv = zr["t0_gtv"] > 127 if "t0_gtv" in zr.files else np.zeros(m.shape, bool)
        depth = ndi.distance_transform_edt(m, sampling=2.0)
        dcsf = ndi.distance_transform_edt(seg != 1, sampling=2.0)
        dgtv = ndi.distance_transform_edt(~gtv, sampling=2.0) if gtv.any() else np.full(m.shape, 200.0)
        par = np.isin(seg, (2, 3))
        fl = zp["t0_flair_n4"].astype(np.float32)
        t1 = zp["t0_t1gd_n4"].astype(np.float32)
        fl = fl / np.median(fl[par]); t1 = t1 / np.median(t1[par])
        adc = zr["t0_adc"].astype(np.float32) if "t0_adc" in zr.files else None
        far = dgtv >= 20
        regions = {"deep_far_csf": far & (depth >= 20) & (dcsf >= 6), "superficial": far & (depth >= 4) & (depth < 8),
                   "all": far & (depth >= 4)}
        r = {"id": pid}
        for rn, rm in regions.items():
            tot = np.isin(seg[rm], (2, 3, 4)).sum()
            for c, cn in ((2, "gm"), (3, "wm"), (4, "hy")):
                r[f"{rn}_frac_{cn}"] = (seg[rm] == c).sum() / max(tot, 1)
        for c, cn in ((2, "gm"), (3, "wm"), (4, "hy")):
            cm = (seg == c) & far & (depth >= 4)
            r[f"{cn}_t1"], r[f"{cn}_fl"] = float(np.median(t1[cm])), float(np.median(fl[cm]))
            r[f"{cn}_adc"] = float(np.median(adc[cm])) if adc is not None else np.nan
            r[f"{cn}_ml"] = cm.sum() * 8 / 1000
            r[f"{cn}_frac_dcsf<6"] = float((dcsf[cm] < 6).mean())
        rows.append(r)
        if len(ex) < 4 and adc is not None and pid in (6, 20, 50, 100, 150, 200) or (len(ex) < 4 and adc is not None and pid > 40 and pid % 37 == 0):
            zc = int(np.argmax((m & ~gtv).sum(axis=(0, 1)) * (np.arange(m.shape[2]) > m.shape[2] * 0.45)))
            ex.append((pid, zc, fl, t1, adc, seg))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "tissue_qc.csv", index=False)
    s = df.drop(columns="id").median().rename("median").to_frame()
    s["q25"], s["q75"] = df.drop(columns="id").quantile(0.25), df.drop(columns="id").quantile(0.75)
    s.to_csv(RES / "tissue_qc_summary.csv")
    print(len(df), "patients"); print(s.round(3).to_string())
    fig, ax = plt.subplots(len(ex), 4, figsize=(11, 2.9 * len(ex)))
    cmap = matplotlib.colors.ListedColormap(["black", "#4575b4", "#fdae61", "#d73027", "#ffffbf", "#1a9850"])
    for i, (pid, zc, fl, t1, adc, seg) in enumerate(ex):
        for j, (img, t, kw) in enumerate(((fl, "FLAIR (N4)", dict(cmap="gray", vmin=0, vmax=1.8)),
                                          (t1, "T1Gd (N4)", dict(cmap="gray", vmin=0, vmax=1.8)),
                                          (adc, "ADC", dict(cmap="gray", vmin=0, vmax=2500)),
                                          (seg, "k-means: CSF / GM-like(orange) / WM-like(red) / hyper / GTV", dict(cmap=cmap, vmin=0, vmax=5, interpolation="nearest")))):
            ax[i, j].imshow(np.rot90(img[:, :, zc]), **kw)
            ax[i, j].set_axis_off()
            ax[i, j].set_title(f"{pid:03d} z={zc}: {t}" if j == 0 else t, fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "fig_tissue_examples.png", dpi=130)


if __name__ == "__main__":
    main()
