"""SAILOR step 5: map native MD into the provided per-patient MNI space (2 mm) and assemble one file per patient.

Pre-registered (SAILOR_PREREG.md, "Space, registration and tissue"): b0 -> native T1 rigid (mutual information),
native T1 -> the session's MNI T1 affine; one composed resampling (linear). Dose map and masks are already in
the MNI space and are resampled to the 2 mm grid of the baseline MNI T1.

Writes SAILOR_DER/patients/<sub>.npz with: dose (Gy), brain_<ses>, tumour (union over included sessions),
nawm (baseline, if provided), md_<ses>, origin/spacing/direction of the grid; and SAILOR_DER/registration_qc.csv
(normalised mutual information of registered b0 vs MNI T1, per session). No dose correlation is computed here.
Usage: python code/sailor_05_register.py [--jobs 4] [--only sub-01,sub-02]
"""
import argparse
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402

# Amendment 7 (2026-11-28, after the confirmatory run; reproducibility only): one ITK thread and a fixed ANTs seed,
# so that reruns give identical registrations. The confirmatory result is the original (unseeded) run.
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"


def nmi(a, b, m, bins=32):
    x, y = a[m], b[m]
    if x.size < 100:
        return np.nan
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)
    ent = lambda q: -np.sum(q[q > 0] * np.log(q[q > 0]))
    return float((ent(px) + ent(py)) / ent(p.ravel()))


def first(d, names, key):
    hit = L.match(names, key)
    return d / hit[0] if hit else None


def usable(f):
    """MNI image with real content (amendment 5: sub-23's first two MNI T1 files are empty in the release)."""
    if f is None:
        return False
    d = np.asanyarray(nib.load(str(f)).dataobj)
    return bool((d > 0).mean() > 0.01)


def t1_target(sub, ses_mni, all_mni):
    """The session's MNI T1 and brain mask; if that T1 is empty, those of the nearest MNI session of the same patient
    (all MNI sessions of a patient share one longitudinally co-registered space)."""
    order = sorted(all_mni, key=lambda x: (abs(int(x[4:]) - int(ses_mni[4:])), x))
    for m in order:
        d = L.MNI / sub / m
        names = L.nii_files(d)
        t1 = first(d, names, "t1")
        if usable(t1):
            return t1, first(d, names, "brain"), m
    return None, None, None


def do_patient(sub, g, dose_path):
    import ants
    ants.config._random_seed = 1   # Amendment 7 (ants.registration ignores a random_seed keyword)
    out = L.DER / "patients" / f"{sub}.npz"
    if out.exists():
        return []
    g = g.sort_values("idx")
    base = g[g.role == "baseline"].iloc[0]
    ref = ants.image_read(str(L.DER / "ref_grid_2mm.nii.gz"))   # common grid: borrowed doses line up voxel-wise
    A = {"origin": np.array(ref.origin), "spacing": np.array(ref.spacing), "direction": np.array(ref.direction)}
    A["dose"] = ants.resample_image_to_target(ants.image_read(dose_path), ref, interp_type="linear").numpy().astype(np.float32)
    tum = np.zeros(ref.shape, bool)
    qc, sess = [], []
    for _, r in g.iterrows():
        if r.role not in ("baseline", "followup", "followup_afterPD"):
            continue
        md_dir = L.MNI / sub / r.mni_ses
        names = L.nii_files(md_dir)
        t1m_f, bm_f, t1_ses = t1_target(sub, r.mni_ses, g.mni_ses.dropna().unique())
        for tf in (L.match(names, "tumour") if r.role != "followup_afterPD" else []):   # union over included sessions
            tum |= ants.resample_image_to_target(ants.image_read(str(md_dir / tf)), ref, interp_type="nearestNeighbor").numpy() > 0
        row = {"sub": sub, "ses": r.ses, "role": r.role, "status": "ok" if t1_ses == r.mni_ses else f"ok (MNI T1 of {t1_ses})"}
        nat = L.DER / "native" / sub
        if t1m_f is None or not r.t1 or not (nat / f"{r.ses}_md.nii.gz").exists():
            row["status"] = "missing input"
            qc.append(row)
            continue
        t1m = ants.image_read(str(t1m_f))
        bm = ants.image_read(str(bm_f)) if bm_f else ants.threshold_image(t1m, 1e-3, 1e9)
        b0, md = ants.image_read(str(nat / f"{r.ses}_b0.nii.gz")), ants.image_read(str(nat / f"{r.ses}_md.nii.gz"))
        b0m = ants.image_read(str(nat / f"{r.ses}_mask.nii.gz"))
        t1n = ants.image_read(r.t1)
        # b0 and native T1 share scanner coordinates (same session): start the rigid fit from identity, not from the
        # centres of mass (the native T1 includes skull and neck). Then skull-strip the native T1 with the mapped b0
        # brain mask before the affine fit to the brain-extracted MNI T1.
        rig = ants.registration(fixed=t1n, moving=b0, type_of_transform="Rigid", initial_transform="identity",
                                moving_mask=b0m, aff_metric="mattes")
        bn = ants.apply_transforms(t1n, b0m, rig["fwdtransforms"], interpolator="nearestNeighbor")
        bn = ants.iMath(ants.threshold_image(bn, 0.5, 2), "MD", 4)
        fmask = ants.iMath(ants.threshold_image(bm, 0.5, 1e9), "MD", 3)
        aff = ants.registration(fixed=t1m, moving=t1n * bn, type_of_transform="Affine", mask=fmask, moving_mask=bn,
                                aff_metric="mattes")
        tl = aff["fwdtransforms"] + rig["fwdtransforms"]
        md2 = ants.apply_transforms(ref, md, tl, interpolator="linear").numpy().astype(np.float32)
        b02 = ants.apply_transforms(ref, b0, tl, interpolator="linear").numpy()
        t1r = ants.resample_image_to_target(t1m, ref, interp_type="linear").numpy()
        brain = ants.resample_image_to_target(bm, ref, interp_type="nearestNeighbor").numpy() > 0.5
        A[f"md_{r.ses}"], A[f"brain_{r.ses}"] = md2, brain
        row["nmi_b0_t1"] = nmi(b02, t1r, brain)
        if r.role == "baseline":
            nw = first(md_dir, names, "nawm")
            if nw is not None:
                A["nawm"] = ants.resample_image_to_target(ants.image_read(str(nw)), ref, interp_type="nearestNeighbor").numpy() > 0
        sess.append((r.ses, r.role, float(r.days_since_base)))
        qc.append(row)
    bb = A.get(f"brain_{base.ses}")
    if bb is not None and tum[bb].mean() > 0.4:
        raise RuntimeError(f"{sub}: tumour union covers {tum[bb].mean():.0%} of the brain; check PATTERNS['tumour']")
    A["tumour"] = tum
    A["sessions"] = np.array(sess, dtype=object)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **A)
    return qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    s = pd.read_csv(L.DER / "sessions.csv")
    P = pd.read_csv(L.DER / "patients.csv").set_index("sub")
    s = s[s.eligible_any]
    subs = sorted(s["sub"].unique()) if not a.only else a.only.split(",")
    grid = L.DER / "ref_grid_2mm.nii.gz"
    if not grid.exists():   # 2 mm version of the first eligible patient's baseline MNI T1 (all share MNI space)
        import ants
        b = s[s.role == "baseline"].sort_values("sub").iloc[0]
        d = L.MNI / b["sub"] / b.mni_ses
        t1 = ants.image_read(str(first(d, L.nii_files(d), "t1")))
        ants.image_write(ants.resample_image(t1, (L.VOX,) * 3, use_voxels=False, interp_type=0), str(grid))
    res =Parallel(n_jobs=a.jobs, verbose=5)(delayed(do_patient)(sub, s[s["sub"] == sub], P.loc[sub, "dose"]) for sub in subs)
    q = pd.DataFrame([x for r in res for x in r])
    f = L.DER / "registration_qc.csv"
    if f.exists() and len(q):
        q = pd.concat([pd.read_csv(f), q]).drop_duplicates(["sub", "ses"], keep="last")
    elif f.exists():
        q = pd.read_csv(f)
    q.to_csv(f, index=False)
    print(q.status.value_counts().to_string() if len(q) else "nothing new")


if __name__ == "__main__":
    main()
