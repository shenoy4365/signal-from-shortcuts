"""Investigation (volume / PROTEAS): agreement of the 3-class Atropos labels used by 14_proteas.py (seg0, 2 mm
baseline T1) with the dataset's own baseline tissue labels (<P>_brain_mask.nii.gz: 30 WM, 40 GM, 10 ventricles),
over brain voxels. Output: results/investigations/volume_proteas/proteas_tissue_agreement.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sh", ROOT / "code" / "inv_vol_proteas_shell.py")
sh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sh)
rows = []
for f in sorted((ROOT / "data" / "proteas_2mm").glob("P*.npz")):
    z = np.load(f)
    labs, _ = sh.load_zip_masks(f.stem, [])
    seg0 = z["seg0"]
    gm, wm = labs["gm"] > 0.5, labs["wm"] > 0.5
    rows.append({"id": f.stem, "ref_gm_as_gm": float((seg0[gm] == 2).mean()), "ref_gm_as_wm": float((seg0[gm] == 3).mean()),
                 "ref_gm_as_csf": float((seg0[gm] == 1).mean()), "ref_wm_as_wm": float((seg0[wm] == 3).mean()),
                 "ref_wm_as_gm": float((seg0[wm] == 2).mean()), "ref_wm_as_csf": float((seg0[wm] == 1).mean())})
d = pd.DataFrame(rows)
d.to_csv(ROOT / "results" / "investigations" / "volume_proteas" / "proteas_tissue_agreement.csv", index=False)
print(d.describe().round(3))
