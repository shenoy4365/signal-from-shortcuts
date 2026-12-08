"""Investigation (volume / PROTEAS): quality checks on the PROTEAS inputs at native 1 mm.

Per patient (zip read in memory, DICOM ignored):
  - dose map: max, prescription from the clinical sheet, dose inside each time point's lesion
    mask (does the high-dose region sit on the lesion, i.e. is the dose map aligned?)
  - labels in <P>_brain_mask.nii.gz (it is not binary) and tumour masks (BraTS-style labels)
  - per time point lesion volumes by label (1 necrosis?, 2 oedema, 3 enhancing)
  - number of follow-up folders vs number of non-empty follow-up dates in the clinical sheet,
    and the dates as parsed by 14_proteas.py vs a day/month-swap-aware parse
  - "is the t1 really non-contrast?": enhancement index = median(t1 in enhancing label) /
    median(t1 in brain), for t1 and t1c at every time point
  - dose distribution in normal tissue (brain, outside every lesion mask) by distance from lesion
  - an overlay PNG (t1c, lesion contour, isodose lines) through the baseline lesion centroid
Output: results/investigations/volume_proteas/proteas_qc_*.csv, figs/proteas_overlay_<P>.png
Usage: python code/inv_vol_proteas_qc.py [--workers 3]
"""
import argparse
import gzip
import importlib.util
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "proteas_raw"
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figs"


def load_sheet():
    x = pd.read_excel(RAW / "PROTEAS-Clinical_and_demographic_data.xlsx", header=None)
    hdr = x.iloc[1].tolist()
    d = x.iloc[2:].copy()
    d.columns = [str(h).strip() if h == h else f"c{i}" for i, h in enumerate(hdr)]
    d = d[d.iloc[:, 0].astype(str).str.match(r"^P\d+")]
    return d


def date_candidates(v):
    """Excel-native datetimes with day<=12 may have day and month swapped; strings are dd/mm/yyyy."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, str):
        t = pd.to_datetime(v, errors="coerce", dayfirst=True)
        return [t] if pd.notna(t) else []
    t = pd.Timestamp(v)
    c = [t]
    if t.day <= 12 and t.day != t.month:
        c.append(pd.Timestamp(year=t.year, month=t.day, day=t.month))
    return c


def fixed_dates(r):
    """Choose, per follow-up, the date candidate that keeps the sequence increasing and is closest
    to the nominal visit (6 wk, 3, 6, 9, 12 months after RT end)."""
    rt = pd.Timestamp(r["Date of RT end"]) if pd.notna(r["Date of RT end"]) else pd.Timestamp(r["Date of RT start"])
    nominal = [6, 13, 26, 39, 52]
    out, prev = [], rt
    for col, nom in zip(("6 weeks", "3 months", "6 months", "9 months", "12 months"), nominal):
        c = date_candidates(r[col])
        if not c:
            continue
        ok = [t for t in c if t > prev] or c
        t = min(ok, key=lambda t: abs((t - rt).days / 7 - nom))
        out.append((col, t, len(c) > 1))
        prev = t
    return out


def one(args):
    pid, row = args
    import nibabel as nib
    zf = zipfile.ZipFile(RAW / f"{pid}.zip")
    names = [n for n in zf.namelist() if "/DICOM/" not in n]

    def load(suffix):
        m = [n for n in names if n.endswith(suffix)]
        if not m:
            return None
        return np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(m[0]))).dataobj).astype(np.float32)

    dose = np.nan_to_num(load(f"{pid}_RTP.nii.gz"))
    bm = load(f"{pid}_brain_mask.nii.gz")
    tps = sorted({n.split("/BraTS/")[1].split("/")[0] for n in names if "/BraTS/" in n and n.endswith(".nii.gz")},
                 key=lambda s: (s.lower() != "baseline", s.lower()))
    base = [t for t in tps if t.lower() == "baseline"][0]
    presc = float(row["Number of Fractions"]) * float(row["Dose/Fraction"])
    res = {"id": pid, "presc_sheet": presc, "rx_margin": str(row["Rx dose at tumor margins"]).strip(),
           "n_fx_sheet": row["Number of Fractions"], "technique": str(row["Name of intervention (e.g., SRS, FSRT, WBRT)"]),
           "n_mets_sheet": row["Number of metastases"], "dose_max": float(dose.max()),
           "dose_p999_brain": float(np.percentile(dose[bm > 0], 99.9)),
           "bm_labels": ";".join(f"{int(u)}:{int((bm == u).sum())}" for u in np.unique(bm) if u > 0),
           "n_fu_folders": len(tps) - 1}
    fd = fixed_dates(row)
    res["n_fu_dates"] = len(fd)
    res["n_dates_ambiguous"] = int(sum(a for _, _, a in fd))
    union = np.zeros(dose.shape, bool)
    tprows = []
    def tmask(tp):
        m = [n for n in names if n.lower().endswith(f"{pid}_tumor_mask_{tp}.nii.gz".lower())]
        return load(m[0].split("/")[-1]) if m else None
    for tp in tps:
        tm = tmask(tp)
        t1, t1c = load(f"BraTS/{tp}/t1.nii.gz"), load(f"BraTS/{tp}/t1c.nii.gz")
        r = {"id": pid, "tp": tp}
        if tm is not None:
            union |= tm > 0
            for lab in (1, 2, 3, 4):
                if (tm == lab).any() and tp == base:
                    for nm, im in (("t1", t1), ("t1c", t1c)):
                        if im is not None:
                            r[f"lab{lab}_index_{nm}"] = float(np.median(im[tm == lab]) / (np.median(im[(bm > 0) & ~(tm > 0)]) + 1e-6))
                r[f"vol_lab{lab}_ml"] = float((tm == lab).sum()) / 1000.0
            les = tm > 0
            rx_eff = presc if (presc >= 15 and dose.max() < 1.6 * presc) else (20.0 if dose.max() < 30 else 35.0)
            et = (tm == 1) | (tm == 2)    # labels: 1 necrosis, 2 enhancing, 3 oedema (checked via t1c index)
            if et.any():
                r["et_ml"] = et.sum() / 1000.0
                r["dose_in_et_median"] = float(np.median(dose[et]))
                r["frac_et_ge_90rx"] = float((dose[et] >= 0.9 * rx_eff).mean())
                r["frac_et_ge_50rx"] = float((dose[et] >= 0.5 * rx_eff).mean())
            if les.any():
                r["dose_in_lesion_median"] = float(np.median(dose[les]))
                r["dose_in_lesion_p95"] = float(np.percentile(dose[les], 95))
                enh = tm == 3
                if enh.any():
                    r["dose_in_enh_min"] = float(np.percentile(dose[enh], 2))
                    r["frac_enh_ge_90pct_rx"] = float((dose[enh] >= 0.9 * presc).mean())
                    br = bm > 0
                    for nm, im in (("t1", t1), ("t1c", t1c)):
                        if im is not None:
                            r[f"enh_index_{nm}"] = float(np.median(im[enh]) / (np.median(im[br & ~les]) + 1e-6))
        tprows.append(r)
    # dose in normal tissue (brain label>0, outside the union of all lesion masks)
    from scipy import ndimage as ndi
    dist = ndi.distance_transform_edt(~union) if union.any() else np.full(dose.shape, 999.0)
    nt = (bm > 0) & ~union
    drows = []
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 999)):
        s = nt & (dist >= lo) & (dist < hi)
        if s.sum() == 0:
            continue
        dv = dose[s]
        drows.append({"id": pid, "dist_lo": lo, "dist_hi": hi, "n_ml": s.sum() / 1000.0,
                      "dose_median": float(np.median(dv)), "dose_p90": float(np.percentile(dv, 90)),
                      "frac_ge2": float((dv >= 2).mean()), "frac_ge5": float((dv >= 5).mean()),
                      "frac_ge10": float((dv >= 10).mean())})
    res["normal_ml"] = nt.sum() / 1000.0
    # dose-map alignment: where is the high-dose region?
    hi = dose >= 0.9 * min(presc if presc > 6 else 20.0, dose.max() / 1.1)
    res["v90_ml"] = hi.sum() / 1000.0
    res["v90_frac_in_lesion_union"] = float((hi & union).sum() / max(hi.sum(), 1))
    res["v90_frac_outside_brain"] = float((hi & ~(bm > 0) & ~union).sum() / max(hi.sum(), 1))
    for ax_ in (0, 1, 2):
        hf = np.flip(hi, ax_)
        res[f"v90_frac_in_lesion_flip{ax_}"] = float((hf & union).sum() / max(hf.sum(), 1))
    for thr in (1, 2, 4, 5, 10, 12):
        res[f"normal_frac_ge{thr}Gy"] = float((dose[nt] >= thr).mean())
        res[f"normal_ml_ge{thr}Gy"] = float((dose[nt] >= thr).sum()) / 1000.0
    # overlay
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tm0 = tmask(base)
        les0 = tm0 > 0 if tm0 is not None else union
        zc = int(np.round(np.mean(np.nonzero(les0)[2]))) if les0.any() else dose.shape[2] // 2
        # slice with the most lesion voxels instead of the centroid (multiple lesions)
        if les0.any():
            zc = int(np.argmax(les0.sum((0, 1))))
        t1c0 = load(f"BraTS/{base}/t1c.nii.gz")
        tpl = [t for t in tps if t != base]
        fig, ax = plt.subplots(1, 1 + min(2, len(tpl)), figsize=(4 * (1 + min(2, len(tpl))), 4.2))
        ax = np.atleast_1d(ax)
        for a, tp in zip(ax, [base] + tpl[:2]):
            im = t1c0 if tp == base else load(f"BraTS/{tp}/t1c.nii.gz")
            tmk = tmask(tp)
            a.imshow(np.rot90(im[:, :, zc]), cmap="gray", vmax=np.percentile(im[bm > 0], 99.5))
            cs = a.contour(np.rot90(dose[:, :, zc]), levels=sorted({2, 5, 10, 0.5 * dose.max() / 1.25, 0.9 * dose.max() / 1.25}), cmap="turbo", linewidths=0.8)
            a.clabel(cs, fmt="%.0f", fontsize=6)
            if tmk is not None:
                a.contour(np.rot90((tmk[:, :, zc] == 2).astype(float)), levels=[0.5], colors="cyan", linewidths=0.6, linestyles="--")
                a.contour(np.rot90((tmk[:, :, zc] == 3).astype(float)), levels=[0.5], colors="magenta", linewidths=0.8)
            a.set_title(f"{pid} {tp} t1c, z={zc}", fontsize=9)
            a.axis("off")
        fig.suptitle("isodose 2/5/10 Gy + 50%/90% of (Dmax/1.25); magenta=label 3 (oedema), cyan dashed=label 2 (enhancing)", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"proteas_overlay_{pid}.png", dpi=110)
        plt.close(fig)
    except Exception as e:
        res["overlay_error"] = str(e)
    return res, tprows, drows, [(pid, c, str(t.date()), a) for c, t, a in fd]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    d = load_sheet()
    rows = {str(r.iloc[0]).strip(): r for _, r in d.iterrows()}
    ids = sorted(p.stem for p in RAW.glob("P*.zip") if not p.stem.endswith("b"))
    jobs = [(pid, rows.get(pid, rows.get(pid + "a"))) for pid in ids]
    R, T, D, F = [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for res, tpr, dr, fd in ex.map(one, jobs):
            R.append(res); T += tpr; D += dr; F += fd
            print(res["id"], res["dose_max"], res["presc_sheet"], res["n_fu_folders"], res["n_fu_dates"], flush=True)
    pd.DataFrame(R).to_csv(OUT / "proteas_qc_patient.csv", index=False)
    pd.DataFrame(T).to_csv(OUT / "proteas_qc_timepoints.csv", index=False)
    pd.DataFrame(D).to_csv(OUT / "proteas_qc_normal_dose.csv", index=False)
    pd.DataFrame(F, columns=["id", "visit", "date_fixed", "ambiguous"]).to_csv(OUT / "proteas_qc_dates.csv", index=False)


if __name__ == "__main__":
    main()
