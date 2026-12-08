"""N4 bias-field correction and 4-class tissue segmentation on the 2 mm CFB-GBM volumes.

For each timepoint: N4 (within the HD-BET brain mask) on T1Gd and FLAIR, then ANTs Atropos
k-means 4-class segmentation on z-scored [FLAIR, T1Gd] with the GTV removed from the mask.
Classes are labelled from their centroids: lowest FLAIR = CSF, highest FLAIR = FLAIR-hyperintense
(edema / abnormal tissue), and of the middle two the one with lower FLAIR = WM, the other = GM.
(Checked on patient 006 t0: CSF 252 mL, WM 471 mL, GM 707 mL, hyperintense 149 mL.)
If FLAIR is missing, a 3-class T1Gd-only segmentation is used (seg_quality = 0).
Output: data/cfb_gbm_2mm_proc/<id>.npz with keys <tp>_t1gd_n4, <tp>_flair_n4 (float16),
<tp>_seg (uint8: 0 outside, 1 CSF, 2 GM, 3 WM, 4 FLAIR-hyperintense, 5 GTV), <tp>_seg_quality.
Usage: python code/02a_n4_tissue.py [ids...] [--workers 6]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cfb_gbm_2mm"
OUT = ROOT / "data" / "cfb_gbm_2mm_proc"


def to_ants(a, spacing=(2.0, 2.0, 2.0)):
    import ants
    return ants.from_numpy(np.ascontiguousarray(a, dtype=np.float32), spacing=spacing)


def process(pid):
    import ants
    from ants_seeded import atropos as atropos_seeded   # fixed-seed Atropos (identical reruns)
    z = np.load(SRC / f"{pid:03d}.npz")
    keys = set(z.files)
    out = {}
    for tp in ("t0", "t1", "t2"):
        if f"{tp}_brain_mask" not in keys:
            continue
        mask = z[f"{tp}_brain_mask"] >= 128
        gtv = (z[f"{tp}_gtv"] > 127) if f"{tp}_gtv" in keys else np.zeros(mask.shape, bool)
        m_ants = to_ants(mask.astype(np.float32))
        imgs = []
        for mod in ("t1gd", "flair"):
            k = f"{tp}_{mod}"
            if k not in keys:
                continue
            a = np.clip(z[k].astype(np.float32), 0, None)
            n4 = ants.n4_bias_field_correction(to_ants(a), mask=m_ants, shrink_factor=2)
            n4a = n4.numpy() * mask
            out[f"{tp}_{mod}_n4"] = n4a.astype(np.float16)
            imgs.append((mod, n4a))
        if not imgs:
            continue
        seg_mask = mask & ~gtv
        d = dict(imgs)
        zs = lambda a: np.where(seg_mask, (a - a[seg_mask].mean()) / (a[seg_mask].std() + 1e-6), 0).astype(np.float32)
        if "flair" in d:
            F, T = zs(d["flair"]), zs(d.get("t1gd", d["flair"]))
            res = atropos_seeded(a=[to_ants(F), to_ants(T)], x=to_ants(seg_mask.astype(np.float32)),
                               i="kmeans[4]", m="[0.2,1x1x1]", c="[5,0]")
            lab = res["segmentation"].numpy().astype(np.uint8)
            fm = np.array([F[lab == c].mean() if (lab == c).any() else 0 for c in (1, 2, 3, 4)])
            o = np.argsort(fm)  # ascending FLAIR
            remap = np.zeros(5, np.uint8)
            remap[o[0] + 1], remap[o[3] + 1] = 1, 4
            mid = sorted(o[1:3], key=lambda c: fm[c])
            remap[mid[0] + 1], remap[mid[1] + 1] = 3, 2  # lower FLAIR = WM
            quality = 1
        else:
            T = zs(d["t1gd"])
            res = atropos_seeded(a=to_ants(T), x=to_ants(seg_mask.astype(np.float32)),
                               i="kmeans[3]", m="[0.2,1x1x1]", c="[5,0]")
            lab = res["segmentation"].numpy().astype(np.uint8)
            tm = [T[lab == c].mean() if (lab == c).any() else np.inf for c in (1, 2, 3)]
            remap = np.zeros(5, np.uint8)
            for new, old in zip((1, 2, 3), np.argsort(tm)):
                remap[old + 1] = new
            quality = 0
        seg = remap[lab]
        seg[gtv & mask] = 5
        out[f"{tp}_seg_quality"] = np.array(quality)
        out[f"{tp}_seg"] = seg
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{pid:03d}.npz", **out)
    return pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    ids = a.ids or sorted(int(p.stem) for p in SRC.glob("*.npz"))
    done = {int(p.stem) for p in OUT.glob("*.npz")}
    todo = [i for i in ids if i not in done or a.ids]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, i): i for i in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                print(f"[{k}/{len(todo)}] {f.result():03d} ok", flush=True)
            except Exception as e:
                print(f"[{k}/{len(todo)}] {futs[f]:03d} error {e}", flush=True)


if __name__ == "__main__":
    main()
