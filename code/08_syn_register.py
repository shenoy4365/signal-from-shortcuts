"""Deformable (SyN) registration of each follow-up to baseline, and local volume change (Aim 1).

Why: the released volumes are only rigidly co-registered. After RT the brain shrinks and the
ventricles enlarge, so at 2 mm a voxel near cortex or ventricles can contain more CSF at
follow-up than at baseline. That raises ADC and lowers FLAIR for reasons that are partial
volume, not tissue injury. Warping each follow-up into baseline space removes most of this,
and the Jacobian determinant of the warp is itself an endpoint (local atrophy).

For each patient and follow-up tk:
  fixed  = baseline N4 T1Gd, skull-stripped with the t0 brain mask
  moving = follow-up N4 T1Gd, skull-stripped with the tk brain mask
  transform = SyN only (images already rigidly aligned on a shared grid), cost = mutual info
The warp (fixed -> moving) is applied to every follow-up image and mask (linear for images,
nearest neighbour for labels). log|J| of the forward warp is stored in baseline space:
log|J| < 0 means the tissue occupies less volume at follow-up (shrinkage).
Output: data/cfb_gbm_2mm_syn/<id>.npz with keys <tk>_{t1gd,flair,adc,brain_mask,gtv,seg}_syn,
<tk>_logjac, and QC (<tk>_ncc_rigid, <tk>_ncc_syn: brain-masked normalised cross-correlation
of T1Gd before/after warping).
Usage: python code/08_syn_register.py [--workers 5] [ids ...]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cfb_gbm_2mm"
PROC = ROOT / "data" / "cfb_gbm_2mm_proc"
OUT = ROOT / "data" / "cfb_gbm_2mm_syn"


def ncc(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def one(pid):
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3")
    import ants
    dst = OUT / f"{pid:03d}.npz"
    if dst.exists():
        return pid, "exists"
    zr, zp = np.load(SRC / f"{pid:03d}.npz"), np.load(PROC / f"{pid:03d}.npz")
    if "t0_t1gd_n4" not in zp.files:
        return pid, "no t0"
    img = lambda a: ants.from_numpy(np.asarray(a, np.float32), spacing=(2.0, 2.0, 2.0))
    m0 = zr["t0_brain_mask"] >= 128
    f = np.asarray(zp["t0_t1gd_n4"], np.float32) * m0
    f /= np.percentile(f[m0], 99)
    out, msg = {}, []
    for tk in ("t1", "t2"):
        if f"{tk}_t1gd_n4" not in zp.files or f"{tk}_brain_mask" not in zr.files:
            continue
        mk = zr[f"{tk}_brain_mask"] >= 128
        mv = np.asarray(zp[f"{tk}_t1gd_n4"], np.float32) * mk
        mv /= np.percentile(mv[mk], 99)
        fi, mi = img(f), img(mv)
        reg = ants.registration(fixed=fi, moving=mi, type_of_transform="SyNOnly",
                                syn_metric="mattes", reg_iterations=(60, 40, 20), verbose=False)
        fwd = reg["fwdtransforms"]
        jac = ants.create_jacobian_determinant_image(fi, fwd[0], do_log=True).numpy()
        out[f"{tk}_logjac"] = jac.astype(np.float16)
        warped = reg["warpedmovout"].numpy()
        out[f"{tk}_ncc_rigid"] = ncc(f, mv, m0 & mk)
        out[f"{tk}_ncc_syn"] = ncc(f, warped, m0)
        for key, interp in (("t1gd_n4", "linear"), ("flair_n4", "linear"), ("seg", "nearestNeighbor")):
            if f"{tk}_{key}" in zp.files:
                w = ants.apply_transforms(fi, img(zp[f"{tk}_{key}"]), fwd, interpolator=interp).numpy()
                out[f"{tk}_{key.replace('_n4', '')}_syn"] = w.astype(np.uint8 if key == "seg" else np.float16)
        for key in ("adc", "brain_mask", "gtv"):
            if f"{tk}_{key}" in zr.files:
                w = ants.apply_transforms(fi, img(zr[f"{tk}_{key}"]), fwd, interpolator="linear").numpy()
                out[f"{tk}_{key}_syn"] = (np.clip(w, 0, 255).astype(np.uint8) if key != "adc" else w.astype(np.float16))
        for p in fwd + reg["invtransforms"]:
            if os.path.exists(p) and p.startswith(("/tmp", "/var", "/private")):
                try:
                    os.remove(p)
                except OSError:
                    pass
        msg.append(f"{tk}: ncc {out[f'{tk}_ncc_rigid']:.3f}->{out[f'{tk}_ncc_syn']:.3f}, "
                   f"logJ median {np.median(jac[m0]):+.3f}")
    if not out:
        return pid, "no follow-up"
    np.savez_compressed(dst, **out)
    return pid, "; ".join(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("ids", nargs="*", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ids = a.ids or sorted(int(p.stem) for p in PROC.glob("*.npz"))
    with ProcessPoolExecutor(a.workers) as ex:
        for pid, msg in ex.map(one, ids):
            print(f"{pid:03d} {msg}", flush=True)


if __name__ == "__main__":
    main()
