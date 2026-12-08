"""CNN shortcut experiment, step 1: build per-scan training arrays from the CFB-GBM data already on disk.

For every FLAIR follow-up scan used in the paper (data/derived_inv_wm), crops a fixed 88x104x88 box (2 mm) around the
baseline brain and stores:
  inputs   flair0 (N4, / scan reference median), t1gd0 (N4, / median), brain mask, exp(-dist_GTV/15 mm),
           own planned EQD2/60 Gy, borrowed EQD2/60 Gy (next patient's plan on the same 2 mm index grid, exactly as
           the paper's borrowed-dose control, inv_wm_09)
  target   FLAIR change as in the paper (f1/median1 - f0/median0), centred per scan, only at analysis voxels:
           voxel-table voxels (inside both brains, outside both GTVs, not CSF at t0) with dist_GTV >= 10 mm and dose
           < 85% of prescription; NaN elsewhere
  eval     dist_csf, dist_gtv, own and borrowed EQD2 at the analysis voxels (for the slope tests)
Output: cnn_shortcut/cache/<id>_<tp>.npz and cnn_shortcut/cache/index.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SRC, PROC = ROOT / "data" / "cfb_gbm_2mm", ROOT / "data" / "cfb_gbm_2mm_proc"
INV = ROOT / "data" / "derived_inv_wm"
OUT = Path(__file__).resolve().parent / "cache"
BOX = (88, 104, 88)


def fit_shape(a, shape):          # same as code/inv_wm_09_placebo_cross.py
    out = np.zeros(shape, a.dtype)
    nz = min(a.shape[2], shape[2])
    out[:, :, :nz] = a[:, :, :nz]
    return out


def eqd2(d, nfx):
    return np.clip(d * (d / nfx + 2) / 4, 0, None)


def crop_box(mask):
    c = np.round(np.argwhere(mask).mean(0)).astype(int)
    lo = [int(ci - b // 2) for ci, b in zip(c, BOX)]
    return lo


def take(a, lo, fill=0.0):
    out = np.full(BOX, fill, np.float32)
    src = [slice(max(l, 0), min(l + b, n)) for l, b, n in zip(lo, BOX, a.shape)]
    dst = [slice(s.start - l, s.stop - l) for s, l in zip(src, lo)]
    out[tuple(dst)] = a[tuple(src)]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(INV / "scans.csv")
    pids = sorted(int(p.stem) for p in (INV / "voxels").glob("*.parquet"))
    meta = sc.drop_duplicates("id").set_index("id")
    rows = []
    for k, pid in enumerate(pids):
        if not (PROC / f"{pid:03d}.npz").exists():
            continue
        z, zp = np.load(SRC / f"{pid:03d}.npz"), np.load(PROC / f"{pid:03d}.npz")
        brain = z["t0_brain_mask"] >= 230
        gtv = z["t0_gtv"] > 127
        if not brain.any() or not gtv.any():
            continue
        shape = brain.shape
        nfx, presc = float(meta.loc[pid, "n_fx"]), float(meta.loc[pid, "dose_presc"])
        dose = z["rtdose"].astype(np.float32)
        dgtv = ndi.distance_transform_edt(~gtv, sampling=2.0).astype(np.float32)
        j = pids[(k + 1) % len(pids)]                         # borrowed plan: the next patient (paper's first partner)
        dj = fit_shape(np.load(SRC / f"{j:03d}.npz")["rtdose"].astype(np.float32), shape)
        lo = crop_box(brain)
        v_all = pd.read_parquet(INV / "voxels" / f"{pid:03d}.parquet")
        for tp, v in v_all.groupby("tp"):
            s = sc[(sc.id == pid) & (sc.tp == tp)].iloc[0]
            if not np.isfinite(s.flair_orig_med0) or not np.isfinite(s.flair_orig_med1):
                continue
            v = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * presc)]
            y = v.flair1.values / s.flair_orig_med1 - v.flair0.values / s.flair_orig_med0
            ok = np.isfinite(y)
            v, y = v[ok], y[ok]
            ix, iy, iz = (v.ix.values - lo[0], v.iy.values - lo[1], v.iz.values - lo[2])
            inb = (ix >= 0) & (iy >= 0) & (iz >= 0) & (ix < BOX[0]) & (iy < BOX[1]) & (iz < BOX[2])
            v, y, ix, iy, iz = v[inb], y[inb], ix[inb], iy[inb], iz[inb]
            if len(v) < 1000:
                continue
            tgt = np.full(BOX, np.nan, np.float32)
            tgt[ix, iy, iz] = y - np.median(y)
            x = np.stack([
                take(zp["t0_flair_n4"].astype(np.float32) / s.flair_orig_med0, lo),
                take(zp["t0_t1gd_n4"].astype(np.float32) / s.t1gd_orig_med0, lo),
                take(brain.astype(np.float32), lo),
                take(np.exp(-dgtv / 15), lo),
                take(eqd2(dose, nfx) / 60, lo),
                take(eqd2(dj, float(meta.loc[j, "n_fx"])) / 60, lo),
            ]).astype(np.float16)
            vox = np.stack([ix, iy, iz]).astype(np.int16)
            np.savez_compressed(OUT / f"{pid:03d}_{tp}.npz", x=x, y=tgt.astype(np.float16), vox=vox,
                                dist_csf=v.dist_csf.values.astype(np.float32),
                                dist_gtv=v.dist_gtv.values.astype(np.float32))
            rows.append({"id": pid, "tp": tp, "donor": j, "n_fx": nfx, "presc": presc, "n_vox": len(v),
                         "weeks_since_rt_end": s.weeks_since_rt_end})
        print(pid, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "index.csv", index=False)
    print(f"{len(rows)} scans, {len({r['id'] for r in rows})} patients")


if __name__ == "__main__":
    main()
