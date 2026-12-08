"""Investigation (WM ADC/FLAIR): extended per-voxel tables on SyN-registered CFB-GBM data.

Same voxel selection as code/02_voxel_tables.py --syn (inside both brain masks, >=4 mm from the
edge, outside both GTVs, not CSF at t0), but keeps RAW N4 intensities at both times plus the
extra fields needed to diagnose the white-matter results:
  tissue0 / tissuek   baseline and (warped) follow-up k-means class (1 CSF 2 GM 3 WM 4 FLAIR-hyper)
  flair0, flair1      N4 FLAIR, not normalised (float32)
  adc0, adc1          ADC (1e-6 mm^2/s)
  t1gd0, t1gd1        N4 T1Gd
  logjac, dist_csf, dist_gtv, dose, eqd2
  ix, iy, iz          voxel indices (2 mm grid; axis 0 = left-right)
  ipsi                1 if on the same side of the midline as the GTV centroid
  dmid                |x - midline| in mm
  depth               distance from the t0 brain-mask surface (mm)
  dvent               distance from ventricular CSF (t0 CSF-class voxels >= 20 mm deep) (mm)
  supra               1 if the slice is above the highest ventricular-CSF slice (centrum semiovale level)
Per-scan reference statistics (median and robust SD = IQR/1.349) are written to scans.csv for
several candidate reference regions (orig = as in 02; wm = WM-like at both times; gm = GM-like
at both times; each <5 Gy and >=30 mm from the t0 GTV), so normalisation choices can be compared
without recomputing.
Only rows with tissue0 in (2,3,4) and dist_gtv >= 5 mm are written, to save disk.
Output: data/derived_inv_wm/voxels/<id>.parquet, data/derived_inv_wm/scans.csv
Usage: python code/inv_wm_01_build.py [--workers 3]
"""
import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vt", ROOT / "code" / "02_voxel_tables.py")
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)
SRC, PROC, SYN = vt.SRC, vt.PROC, vt.SYN
OUT = ROOT / "data" / "derived_inv_wm"
OUT.mkdir(parents=True, exist_ok=True)
VOX, EDGE_MM, REF_DOSE, AB = 2.0, 4.0, 5.0, 2.0


def rstat(x):
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return np.nan, np.nan, len(x)
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return float(q2), float((q3 - q1) / 1.349), len(x)


def process(pid):
    tx, clin, mri, rano = vt.load_meta()
    zr = np.load(SRC / f"{pid:03d}.npz")
    zp = np.load(PROC / f"{pid:03d}.npz")
    z = {k: zr[k] for k in zr.files}
    for k in zp.files:
        z[k.replace("_n4", "")] = zp[k]
    zs = np.load(SYN / f"{pid:03d}.npz")
    for k in zs.files:
        if k.endswith("_syn"):
            z[k[:-4]] = zs[k]
        elif k.endswith("_logjac"):
            z[k] = zs[k]
    keys = set(z)
    if "t0_seg" not in keys:
        return pid, None, []
    seg0 = z["t0_seg"]
    dose = z["rtdose"].astype(np.float32)
    gtv0 = z["t0_gtv"] > 127 if "t0_gtv" in keys else np.zeros(dose.shape, bool)
    m0 = z["t0_brain_mask"] >= 230
    D_tot, n_fx = vt.fnum(tx[pid]["dose (Gy)"]), vt.fnum(tx[pid]["fractions_number"])
    delay = vt.fnum(tx[pid]["delay_t0_to_radiotherapy (weeks)"])
    rt_weeks = n_fx / 5.0
    eqd2 = dose * (dose / n_fx + AB) / (2 + AB)
    dist_gtv = ndi.distance_transform_edt(~gtv0, sampling=VOX) if gtv0.any() else np.full(dose.shape, 200.0, np.float32)
    csf0 = seg0 == 1
    dist_csf = ndi.distance_transform_edt(~csf0, sampling=VOX)
    depth = ndi.distance_transform_edt(m0, sampling=VOX)
    vent = csf0 & (depth >= 20)
    dvent = ndi.distance_transform_edt(~vent, sampling=VOX) if vent.any() else np.full(dose.shape, 200.0)
    ii, jj, kk = np.indices(dose.shape, dtype=np.int16)
    vtop = int(kk[vent].max()) if vent.any() else 10 ** 4
    supra = (kk > vtop).astype(np.int8)
    mid = float(ii[m0].mean())
    gside = np.sign(ii[gtv0].mean() - mid) if gtv0.any() else 0.0
    ipsi = (np.sign(ii - mid) == gside).astype(np.int8)
    dmid = np.abs(ii - mid) * VOX
    rows, scans = [], []
    for tk in ("t1", "t2"):
        if f"{tk}_brain_mask" not in keys:
            continue
        mk = z[f"{tk}_brain_mask"] >= 230
        both = m0 & mk
        edge = ndi.distance_transform_edt(both, sampling=VOX)
        sel = both & (edge >= EDGE_MM) & (dist_gtv > 0) & ~csf0
        if f"{tk}_gtv" in keys:
            sel &= z[f"{tk}_gtv"] <= 127
        segk = z.get(f"{tk}_seg")
        if segk is None:
            segk = np.zeros(dose.shape, np.uint8)
        tissue_ok = np.isin(seg0, (2, 3)) & np.isin(segk, (2, 3))
        lowfar = sel & (dose < REF_DOSE) & (dist_gtv >= 30)
        refs = {"orig": lowfar & tissue_ok, "wm": lowfar & (seg0 == 3) & (segk == 3),
                "gm": lowfar & (seg0 == 2) & (segk == 2), "all": sel}
        if refs["orig"].sum() < 2000:
            refs["orig"] = sel & (dose <= np.quantile(dose[sel], 0.2))
        sc = {}
        for mod in ("flair", "t1gd", "adc"):
            a, b = f"t0_{mod}", f"{tk}_{mod}"
            if a not in keys or b not in keys:
                continue
            x0 = z[a].astype(np.float32)
            x1 = z[b].astype(np.float32)
            for rn, rm in refs.items():
                for t, x in (("0", x0), ("1", x1)):
                    med, rsd, n = rstat(x[rm])
                    sc[f"{mod}_{rn}_med{t}"], sc[f"{mod}_{rn}_rsd{t}"] = med, rsd
                sc[f"n_ref_{rn}"] = int(rm.sum())
        keep = sel & np.isin(seg0, (2, 3, 4)) & (dist_gtv >= 5)
        df = {"id": np.full(keep.sum(), pid, np.int16), "tp": tk,
              "dose": dose[keep], "eqd2": eqd2[keep].astype(np.float32),
              "dist_gtv": dist_gtv[keep].astype(np.float32), "dist_csf": dist_csf[keep].astype(np.float32),
              "tissue0": seg0[keep], "tissuek": segk[keep], "ix": ii[keep], "iy": jj[keep], "iz": kk[keep],
              "ipsi": ipsi[keep], "dmid": dmid[keep].astype(np.float32), "depth": depth[keep].astype(np.float32),
              "dvent": dvent[keep].astype(np.float32), "supra": supra[keep]}
        for mod in ("flair", "t1gd", "adc"):
            a, b = f"t0_{mod}", f"{tk}_{mod}"
            if a in keys and b in keys:
                df[mod + "0"] = z[a].astype(np.float32)[keep]
                df[mod + "1"] = z[b].astype(np.float32)[keep]
        if f"{tk}_logjac" in keys:
            df["logjac"] = z[f"{tk}_logjac"].astype(np.float32)[keep]
        rows.append(pd.DataFrame(df))
        rk = rano.get(pid, {})
        weeks = vt.fnum(mri.get((pid, tk), {}).get("time_diff_t0 (weeks)"))
        scans.append({"id": pid, "tp": tk, "weeks_from_t0": weeks, "weeks_since_rt_end": weeks - delay - rt_weeks,
                      "dose_presc": D_tot, "n_fx": n_fx, "rano_t0_to_tk": rk.get(f"rano_t0_to_{tk}", ""),
                      "scanner0": mri.get((pid, "t0"), {}).get("mri_machine", ""),
                      "scanner": mri.get((pid, tk), {}).get("mri_machine", ""),
                      "scanner_change": mri.get((pid, tk), {}).get("mri_machine", "") != mri.get((pid, "t0"), {}).get("mri_machine", ""),
                      "seg_quality0": int(z.get("t0_seg_quality", 0)), "seg_qualityk": int(z.get(f"{tk}_seg_quality", 0)),
                      "gtv0_ml": float(gtv0.sum() * 8 / 1000), "hyper0_ml": float((seg0 == 4).sum() * 8 / 1000),
                      "wm0_ml": float((seg0 == 3).sum() * 8 / 1000), "gm0_ml": float((seg0 == 2).sum() * 8 / 1000),
                      "gtv_side": gside, **sc})
    if not rows:
        return pid, None, scans
    v = pd.concat(rows, ignore_index=True)
    (OUT / "voxels").mkdir(parents=True, exist_ok=True)
    v.to_parquet(OUT / "voxels" / f"{pid:03d}.parquet", index=False)
    return pid, len(v), scans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("ids", type=int, nargs="*")
    a = ap.parse_args()
    ids = a.ids or sorted(int(p.stem) for p in SYN.glob("*.npz"))
    OUT.mkdir(parents=True, exist_ok=True)
    allsc = []
    with ProcessPoolExecutor(a.workers) as ex:
        for pid, n, sc in ex.map(process, ids):
            allsc += sc
            print(f"{pid:03d} rows={n}", flush=True)
    pd.DataFrame(allsc).to_csv(OUT / "scans.csv", index=False)


if __name__ == "__main__":
    main()
