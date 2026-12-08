"""CNN shortcut experiment, step 1b: baseline tissue class of every analysis voxel in the cache.

prep.py stored the analysis voxels without their k-means class. The voxel tables (data/derived_inv_wm, from
code/inv_wm_01_build.py) keep classes 2 (P), 3 (B) and 4 (FLAIR-hyperintense) at baseline. This script re-applies
prep.py's selection to the same tables, in the same order, and writes cache/<id>_<tp>_cls.npy. It checks that the
selected voxels' distances to CSF and to the GTV equal those stored in the cache, so the alignment is exact.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from prep import BOX, INV, SRC, crop_box

CACHE = Path(__file__).resolve().parent / "cache"


def main():
    idx = pd.read_csv(CACHE / "index.csv")
    sc = pd.read_csv(INV / "scans.csv")
    for pid, g in idx.groupby("id"):
        brain = np.load(SRC / f"{pid:03d}.npz")["t0_brain_mask"] >= 230
        lo = crop_box(brain)
        v_all = pd.read_parquet(INV / "voxels" / f"{pid:03d}.parquet")
        for r in g.itertuples():
            s = sc[(sc.id == pid) & (sc.tp == r.tp)].iloc[0]
            v = v_all[v_all.tp == r.tp]
            v = v[(v.dist_gtv >= 10) & (v.dose < 0.85 * r.presc)]
            y = v.flair1.values / s.flair_orig_med1 - v.flair0.values / s.flair_orig_med0
            v = v[np.isfinite(y)]
            ix, iy, iz = v.ix.values - lo[0], v.iy.values - lo[1], v.iz.values - lo[2]
            inb = (ix >= 0) & (iy >= 0) & (iz >= 0) & (ix < BOX[0]) & (iy < BOX[1]) & (iz < BOX[2])
            v = v[inb]
            z = np.load(CACHE / f"{pid:03d}_{r.tp}.npz")
            assert np.allclose(v.dist_csf.values, z["dist_csf"]) and np.allclose(v.dist_gtv.values, z["dist_gtv"]), (pid, r.tp)
            np.save(CACHE / f"{pid:03d}_{r.tp}_cls.npy", v.tissue0.values.astype(np.int8))
    print(f"class arrays written for {len(idx)} scans")


if __name__ == "__main__":
    main()
