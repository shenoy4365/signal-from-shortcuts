"""SAILOR step 4: mean diffusivity (MD) from DTI, in native space, for baseline and follow-up sessions.

Pre-registered (SAILOR_PREREG.md, "Outcome"): weighted-least-squares tensor fit (dipy) on the b = 0 volumes and
the highest shell up to b = 1100 s/mm^2; MD in 1e-6 mm^2/s; no distortion correction in the primary analysis.
Writes SAILOR_DER/native/<sub>/<ses>_{md,b0,mask}.nii.gz. Usage: python code/sailor_04_md.py [--jobs 6]
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402


def fit_one(sub, ses, dwi_path):
    from dipy.core.gradients import gradient_table
    from dipy.io.gradients import read_bvals_bvecs
    from dipy.reconst.dti import TensorModel
    from dipy.segment.mask import median_otsu

    out = L.DER / "native" / sub
    md_f = out / f"{ses}_md.nii.gz"
    if md_f.exists():
        return {"sub": sub, "ses": ses, "status": "exists"}
    p = Path(dwi_path)
    bval, bvec = p.with_name(p.name.replace(".nii.gz", ".bval")), p.with_name(p.name.replace(".nii.gz", ".bvec"))
    img = nib.load(str(p))
    data = img.get_fdata(dtype=np.float32)
    bvals, bvecs = read_bvals_bvecs(str(bval), str(bvec))
    is0 = bvals < 50
    shells = np.unique(np.round(bvals[~is0 & (bvals <= L.MAX_B + 1e-6)], -2))
    if not is0.any() or not len(shells):
        return {"sub": sub, "ses": ses, "status": f"no usable b-values {sorted(set(np.round(bvals)))}"}
    top = shells.max()
    use = is0 | (np.abs(bvals - top) <= 100)
    gt = gradient_table(bvals[use], bvecs=bvecs[use], b0_threshold=50)
    d = data[..., use]
    b0 = d[..., gt.b0s_mask].mean(-1)
    _, mask = median_otsu(b0, median_radius=2, numpass=2)
    fit = TensorModel(gt, fit_method="WLS").fit(d, mask=mask)
    md = np.nan_to_num(fit.md * 1e6).astype(np.float32)
    md[~mask] = 0
    out.mkdir(parents=True, exist_ok=True)
    for arr, name in ((md, "md"), (b0.astype(np.float32), "b0"), (mask.astype(np.uint8), "mask")):
        nib.save(nib.Nifti1Image(arr, img.affine), str(out / f"{ses}_{name}.nii.gz"))
    return {"sub": sub, "ses": ses, "status": "ok", "shell": float(top), "n_dirs": int((use & ~is0).sum()),
            "n_b0": int(is0.sum()), "median_md_mask": float(np.median(md[mask]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    s = pd.read_csv(L.DER / "sessions.csv")
    s = s[s.eligible_any & s.role.isin(["baseline", "followup", "followup_afterPD"])]
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(fit_one)(r["sub"], r.ses, r.dti) for _, r in s.iterrows())
    r = pd.DataFrame(res)
    r.to_csv(L.DER / "md_log.csv", index=False)
    print(r.status.value_counts().to_string())
    bad = r[~r.status.isin(["ok", "exists"])]
    if len(bad):
        print("\nfailed:\n" + bad.to_string(index=False))


if __name__ == "__main__":
    main()
