"""SAILOR step 2c: rescale sub-26's unscaled dose map (pre-registration amendment 1, decided before any outcome data).

The curators' history.txt notes that sub-26's dose map is provided unscaled ("DoseMap_unscaled", max ~32,400). Every other
dose map is a standard 60 Gy / 30-fraction plan. The unscaled map is multiplied by
median(prescription of the other maps) / prescription(sub-26), using the pre-registered prescription estimator, and
written as DoseMap.nii.gz. The original file is moved to data/sailor/meta/. The primary statistic (Spearman) is invariant to
this scale; it affects only the < 5 Gy placebo voxel set and the injected-effect sizes. Sensitivity: exclude sub-26.
"""
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402


def main():
    src = L.MNI / "sub-26" / "DoseMap_unscaled.nii.gz"
    if not src.exists():
        print("nothing to do")
        return
    pres = [L.prescription(nib.load(str(f)).get_fdata(dtype=np.float32)) for f in sorted(L.MNI.glob("sub-*/DoseMap.nii.gz"))]
    im = nib.load(str(src))
    d = im.get_fdata(dtype=np.float32)
    scale = float(np.median(pres)) / L.prescription(d)
    out = nib.Nifti1Image((d * scale).astype(np.float32), im.affine, im.header)
    out.set_data_dtype(np.float32)
    nib.save(out, str(src.with_name("DoseMap.nii.gz")))
    L.META.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), L.META / "sub-26_DoseMap_unscaled.nii.gz")
    (L.META / "sub-26_dose_scale.txt").write_text(f"scale={scale:.6g} median_presc_others={np.median(pres):.2f} n_others={len(pres)}\n")
    print(f"sub-26 rescaled by {scale:.5g} (median prescription of {len(pres)} other maps = {np.median(pres):.1f} Gy)")


if __name__ == "__main__":
    main()
