"""Synthetic SAILOR-shaped dataset for testing the sailor_* pipeline end to end (no real data involved).

Writes a fake staged tree (rawdata_BIDS + derivatives/mni2009c-n-s + meta) with a known MD effect
k * f * (EQD2/60)^0.6 at follow-ups. Each native session is a random rigid transform away from MNI space, so the
registration step has to recover it. Usage:
  python code/sailor_mock.py --out <dir> --k 80 [--n 10]     then run the pipeline with SAILOR_ROOT=<dir>/sailor,
  SAILOR_DER=<dir>/derived, SAILOR_RES=<dir>/results (see code/sailor_run.sh --mock)
"""
import argparse
from pathlib import Path

import ants
import numpy as np
from scipy import ndimage as ndi

SH, SP = (64, 76, 64), 2.0          # stand-in "MNI" grid
DAYS = [0, 10, 40, 54, 68, 82, 124]
STATUS = ["no", "no", "no", "CRT", "CRT", "CRT", "TMZ"]


def img(a, sp=SP, origin=None):
    i = ants.from_numpy(a.astype(np.float32), spacing=(sp,) * 3)
    i.set_origin(tuple(-(np.array(a.shape) - 1) / 2 * sp) if origin is None else origin)
    return i


def phantom(rng):
    c = (np.indices(SH).T - (np.array(SH) - 1) / 2).T * SP        # mm from centre, x first
    r = np.sqrt((c[0] / 60) ** 2 + (c[1] / 72) ** 2 + (c[2] / 58) ** 2)
    brain = r < 1
    gm = brain & (r > 0.88)
    vent = (np.sqrt(((np.abs(c[0]) - 9) / 6) ** 2 + (c[1] / 22) ** 2 + ((c[2] - 4) / 9) ** 2) < 1)
    tex = ndi.gaussian_filter(rng.normal(size=SH), 3) * 60
    md = np.where(brain, 780 + tex, 0) + gm * 120
    md[vent] = 3000
    t1 = np.where(brain, 1000.0, 0) - gm * 300
    t1[vent] = 200
    return c, brain, vent, md, t1


def rigid(rng, max_deg=5, max_mm=5):
    a = np.deg2rad(rng.uniform(-max_deg, max_deg, 3))
    Rx = np.array([[1, 0, 0], [0, np.cos(a[0]), -np.sin(a[0])], [0, np.sin(a[0]), np.cos(a[0])]])
    Rz = np.array([[np.cos(a[2]), -np.sin(a[2]), 0], [np.sin(a[2]), np.cos(a[2]), 0], [0, 0, 1]])
    return ants.create_ants_transform(transform_type="AffineTransform", dimension=3, matrix=Rx @ Rz,
                                      translation=rng.uniform(-max_mm, max_mm, 3), center=(0, 0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--k", type=float, default=80.0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confound", type=float, default=0.0,
                    help="periventricular MD rise (1e-6 mm2/s at the last scan): a non-radiation shortcut")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    root = a.out / "sailor"
    raw, mni, meta = root / "rawdata_BIDS", root / "derivatives" / "mni2009c-n-s", root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    link, iv = ["subject\traw_session\tmni_session"], []
    c, brain, vent, md_base, t1 = phantom(rng)
    pv = np.exp(-ndi.distance_transform_edt(~vent, sampling=SP) / 12.0) * brain * ~vent   # periventricular profile
    nat_ref = img(np.zeros((70, 80, 70)), sp=1.8)
    dwi_ref = img(np.zeros((52, 60, 52)), sp=2.5)
    bvec = rng.normal(size=(3, 15))
    bvec /= np.linalg.norm(bvec, axis=0)
    bvals = np.r_[[0, 0], [1000] * 12, [2500] * 3]
    bvecs = np.c_[np.zeros((3, 2)), bvec]
    for i in range(1, a.n + 1):
        sub = f"sub-{i:02d}"
        side = 1 if i % 2 else -1
        ctr = np.array([side * rng.uniform(20, 35), rng.uniform(-30, 30), rng.uniform(-10, 20)])
        dtum = np.sqrt(((c.T - ctr) ** 2).sum(-1)).T
        tum = (dtum < 9) & brain
        # direction-dependent fall-off (beam arrangement / organ-at-risk sparing), so dose is not a function of
        # distance alone, as in real plans
        u = (c.T - ctr).T / np.maximum(dtum, 1e-6)
        w = rng.normal(size=3)
        sig = 22 + 10 * np.tanh(np.tensordot(w / np.linalg.norm(w), u, 1) * 2) + 4 * np.sin(3 * np.arctan2(u[1], u[0]))
        dose = 60 * np.exp(-np.clip(dtum - 15, 0, None) ** 2 / (2 * sig ** 2)) * brain
        eq = dose * (dose / 30 + 2) / 4
        (mni / sub).mkdir(parents=True, exist_ok=True)
        ants.image_write(img(dose), str(mni / sub / "DoseMap.nii.gz"))
        md0 = md_base + ndi.gaussian_filter(rng.normal(size=SH), 2) * 20 * brain
        md0[tum] = 1600
        iv.append((sub, np.diff(DAYS)))
        for j, (day, st) in enumerate(zip(DAYS, STATUS), start=1):
            ses = f"ses-{j:02d}"
            if i == 1 and j == 3:
                st = "CRT"          # tests the baseline rule when week 0 is itself labelled CRT
            md = mni / sub / ses
            md.mkdir(parents=True, exist_ok=True)
            ants.image_write(img(t1 * (1 + 0.02 * rng.normal())), str(md / "t1.nii.gz"))
            ants.image_write(img(brain.astype(float)), str(md / "brain_mask.nii.gz"))
            ants.image_write(img(tum.astype(float)), str(md / "tumor_CL.nii.gz"))
            (md / "treatment.txt").write_text(st + "\n")
            link.append(f"{sub}\t{ses}\t{ses}")
            # native images: rigid transform per session (output point -> MNI point)
            tx = rigid(rng)
            an = raw / sub / ses / "anat"
            an.mkdir(parents=True, exist_ok=True)
            t1n = ants.apply_ants_transform_to_image(tx, img(t1 + 40 * brain), nat_ref, interpolation="linear")
            ants.image_write(t1n, str(an / f"{sub}_{ses}_T1w.nii.gz"))
            if j < 3:
                continue        # pre-/post-operative sessions: no DTI
            f = np.clip((day - DAYS[2]) * 5 / 7 / 30, 0, 1)
            mdj = md0 + a.k * f * (eq / 60) ** 0.6 * (~tum) + ndi.gaussian_filter(rng.normal(size=SH), 1.5) * 25 * brain
            mdj = mdj + a.confound * (day - DAYS[2]) / (DAYS[-1] - DAYS[2]) * pv
            mdn = ants.apply_ants_transform_to_image(tx, img(mdj), dwi_ref, interpolation="linear").numpy()
            s0n = ants.apply_ants_transform_to_image(tx, img(np.where(brain, 1000.0, 0) + vent * 600), dwi_ref,
                                                     interpolation="linear").numpy()
            sig = s0n[..., None] * np.exp(-bvals[None, None, None, :] * mdn[..., None] * 1e-6)
            sig = np.abs(sig + rng.normal(0, 8, sig.shape))
            dw = raw / sub / ses / "dwi"
            dw.mkdir(parents=True, exist_ok=True)
            base = dw / f"{sub}_{ses}_acq-dti_dir-PA_dwi"
            aff = np.diag([2.5, 2.5, 2.5, 1.0])
            aff[:3, 3] = dwi_ref.origin
            aff[:2] *= -1        # nibabel RAS <-> ITK LPS
            import nibabel as nib
            nib.save(nib.Nifti1Image(sig.astype(np.float32), aff), str(base) + ".nii.gz")
            np.savetxt(str(base) + ".bval", bvals[None], fmt="%d")
            np.savetxt(str(base) + ".bvec", bvecs, fmt="%.6f")
    (mni / "raw-mni-link.tsv").write_text("\n".join(link) + "\n")
    lines = []
    for sub, d in iv:
        for n, x in enumerate(d):
            lines.append(f"echo {x} {'>' if n == 0 else '>>'} /x/sourcedata/{sub}/intervals-days.txt")
    (meta / "add-intervals-days.sh").write_text("\n".join(lines) + "\n")
    print(f"mock written to {root} (k = {a.k}, {a.n} patients)")


if __name__ == "__main__":
    main()
