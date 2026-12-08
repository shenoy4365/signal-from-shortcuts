"""Investigation (volume): voxel features for diagnosing and replacing the log-Jacobian endpoint (CFB-GBM).

For every deformably registered follow-up (data/cfb_gbm_2mm_syn) we rebuild the analysis voxels of
02_voxel_tables.py (brain at both times, >= 4 mm from the edge, outside t0/tk GTV, GM/WM-like at t0,
not CSF at t0) and add:
  dist_vent  distance (mm) to deep CSF at t0 (CSF class >= 16 mm from the brain edge; ~ventricles)
  dist_sulc  distance to superficial CSF / brain edge (CSF class < 16 mm from the edge, or outside mask)
  dist_csf   distance to any t0 CSF (as in 02_voxel_tables.py)
  logjac     SyN log|J| (08_syn_register.py; baseline space)
  adc        ADC change (SyN-warped follow-up minus baseline), where available
  logjac_s8  log|J| averaged in an 8 mm Gaussian over *tissue only* (normalised convolution)
  dpf4/dpf8  segmentation-based local atrophy index, rigid space, no registration involved:
             PF_t = G_s * tissue_t / G_s * (m0 | mk),  tissue_t = brain mask_t & seg_t in {GM, WM, FLAIR-hyper};
             dpf = PF_tk - PF_t0 (negative = tissue replaced by CSF / non-brain = atrophy). s = 4 or 8 mm.
Per scan (global, saved to scan_global.csv):
  brain-mask volume t0/tk, non-CSF tissue volume inside the mask, deep-CSF (ventricle) volume by
  segmentation (rigid) and by integrating |J| over t0 ventricles, |J| integrated over t0 GTV (cavity /
  tumour bed change) and over GM/WM >= 20 mm from GTV; dose metrics: mean brain dose, mean EQD2,
  V10/V20/V30 (physical, fraction of brain), mean dose to ventricles and to a 10 mm periventricular
  shell, mean dose to GM/WM >= 20 mm from GTV; GTV volumes t0/tk.
Output: data/derived_inv_vol/voxels/<id>.parquet, data/derived_inv_vol/scan_global.csv
Usage: python code/inv_vol_cfb_features.py [--workers 3]
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SRC, PROC, SYN = (ROOT / "data" / d for d in ("cfb_gbm_2mm", "cfb_gbm_2mm_proc", "cfb_gbm_2mm_syn"))
OUT = ROOT / "data" / "derived_inv_vol"
OUT.mkdir(parents=True, exist_ok=True)
VOX = 2.0
AB = 2.0


def gsm(a, mm):
    return ndi.gaussian_filter(a.astype(np.float32), mm / VOX)


def one(pid):
    zr, zp, zs = np.load(SRC / f"{pid:03d}.npz"), np.load(PROC / f"{pid:03d}.npz"), np.load(SYN / f"{pid:03d}.npz")
    if "t0_seg" not in zp.files:
        return None, []
    dose = zr["rtdose"].astype(np.float32)
    m0 = zr["t0_brain_mask"] >= 230
    m0soft = zr["t0_brain_mask"] >= 128
    seg0 = zp["t0_seg"]
    gtv0 = zr["t0_gtv"] > 127
    edge0 = ndi.distance_transform_edt(m0soft, sampling=VOX)
    csf0 = (seg0 == 1) & m0soft
    vent = csf0 & (edge0 >= 16)
    sulc = (csf0 & (edge0 < 16)) | ~m0soft
    dist_vent = ndi.distance_transform_edt(~vent, sampling=VOX) if vent.any() else np.full(dose.shape, 200.0)
    dist_sulc = ndi.distance_transform_edt(~sulc, sampling=VOX)
    dist_csf = ndi.distance_transform_edt(~csf0, sampling=VOX) if csf0.any() else np.full(dose.shape, 200.0)
    dist_gtv = ndi.distance_transform_edt(~gtv0, sampling=VOX) if gtv0.any() else np.full(dose.shape, 200.0)
    tis0 = m0soft & np.isin(seg0, (2, 3, 4))
    rows, scans = [], []
    for tk in ("t1", "t2"):
        if f"{tk}_logjac" not in zs.files or f"{tk}_seg" not in zp.files or f"{tk}_brain_mask" not in zr.files:
            continue
        mk = zr[f"{tk}_brain_mask"] >= 230
        mksoft = zr[f"{tk}_brain_mask"] >= 128
        segk = zp[f"{tk}_seg"]
        lj = zs[f"{tk}_logjac"].astype(np.float32)
        both = m0 & mk
        edge = ndi.distance_transform_edt(both, sampling=VOX)
        sel = both & (edge >= 4) & ~csf0 & np.isin(seg0, (2, 3))
        gk_syn = zs[f"{tk}_gtv_syn"] > 127 if f"{tk}_gtv_syn" in zs.files else np.zeros(dose.shape, bool)
        gk = zr[f"{tk}_gtv"] > 127 if f"{tk}_gtv" in zr.files else np.zeros(dose.shape, bool)
        sel &= ~gtv0 & ~gk_syn & ~gk
        n_fx = None
        # segmentation-based local parenchymal fraction (rigid space)
        tisk = mksoft & np.isin(segk, (2, 3, 4))
        U = m0soft | mksoft
        out = {}
        for s in (4, 8):
            den = gsm(U, s) + 1e-6
            out[f"dpf{s}"] = ((gsm(tisk, s) - gsm(tis0, s)) / den)[sel]
        # tissue-only smoothed log|J| (normalised convolution over GM/WM-like t0 voxels)
        w = tis0 & ~gtv0
        out["logjac_s8"] = (gsm(np.where(w, lj, 0), 8) / (gsm(w, 8) + 1e-6))[sel]
        if f"{tk}_adc_syn" in zs.files and "t0_adc" in zr.files:   # ADC change after SyN (for the depth check)
            out["adc"] = (zs[f"{tk}_adc_syn"].astype(np.float32) - zr["t0_adc"].astype(np.float32))[sel]
        df = pd.DataFrame({"id": pid, "tp": tk, "dose": dose[sel], "dist_gtv": dist_gtv[sel], "dist_csf": dist_csf[sel],
                           "dist_vent": dist_vent[sel], "dist_sulc": dist_sulc[sel], "tissue0": seg0[sel],
                           "logjac": lj[sel], **out})
        rows.append(df)
        J = np.exp(lj)
        brain_ok = m0soft
        far = tis0 & (dist_gtv >= 20) & (edge0 >= 4)
        pv = (dist_vent <= 10) & ~vent & m0soft
        g = {"id": pid, "tp": tk,
             "brain_ml_t0": m0soft.sum() * 8e-3, "brain_ml_tk": mksoft.sum() * 8e-3,
             "tissue_ml_t0": tis0.sum() * 8e-3, "tissue_ml_tk": tisk.sum() * 8e-3,
             "csf_ml_t0": csf0.sum() * 8e-3, "csf_ml_tk": ((segk == 1) & mksoft).sum() * 8e-3,
             "vent_ml_t0": vent.sum() * 8e-3,
             "vent_ml_tk_seg": ((segk == 1) & mksoft & (ndi.distance_transform_edt(mksoft, sampling=VOX) >= 16)).sum() * 8e-3,
             "vent_ratio_jac": float(J[vent].mean()) if vent.any() else np.nan,
             "brain_ratio_jac": float(J[brain_ok].mean()),
             "gtv0_ratio_jac": float(J[gtv0].mean()) if gtv0.any() else np.nan,
             "far_tissue_ratio_jac": float(J[far].mean()) if far.any() else np.nan,
             "gtv_ml_t0": gtv0.sum() * 8e-3, "gtv_ml_tk": gk.sum() * 8e-3,
             "dose_mean_brain": float(dose[m0soft & ~gtv0].mean()),
             "v10": float((dose[m0soft & ~gtv0] >= 10).mean()), "v20": float((dose[m0soft & ~gtv0] >= 20).mean()),
             "v30": float((dose[m0soft & ~gtv0] >= 30).mean()),
             "dose_mean_vent": float(dose[vent].mean()) if vent.any() else np.nan,
             "dose_mean_periv": float(dose[pv].mean()) if pv.any() else np.nan,
             "dose_mean_far": float(dose[far].mean()) if far.any() else np.nan,
             "n_sel": int(sel.sum())}
        scans.append(g)
    return (pd.concat(rows, ignore_index=True) if rows else None), scans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    (OUT / "voxels").mkdir(parents=True, exist_ok=True)
    ids = sorted(int(p.stem) for p in SYN.glob("*.npz"))
    G = []
    with ProcessPoolExecutor(a.workers) as ex:
        for pid, (v, sc) in zip(ids, ex.map(one, ids)):
            G += sc
            if v is not None:
                for c in v.columns:
                    if v[c].dtype == np.float64:
                        v[c] = v[c].astype(np.float32)
                v.to_parquet(OUT / "voxels" / f"{pid:03d}.parquet", index=False)
            print(pid, 0 if v is None else len(v), flush=True)
    pd.DataFrame(G).to_csv(OUT / "scan_global.csv", index=False)


if __name__ == "__main__":
    main()
