"""External cohort: PROTEAS brain metastases treated with radiosurgery (Zenodo 23171182, CC BY 4.0).

PROTEAS has no ADC, so this is an external check of the *volume* (log-Jacobian) and FLAIR
endpoints and of whether an EQD2-based dose response transfers from conventionally
fractionated GBM RT to single/few-fraction radiosurgery.

Per patient (zip read in memory; DICOM ignored):
  BraTS/{baseline,fu1,fu2,...}/{t1,t1c,fla}.nii.gz (1 mm, 240x240x155, already co-registered),
  <P>_RTP.nii.gz (planned dose, same grid), <P>_brain_mask.nii.gz, tumor_segmentation/*.
Processing: block-average to 2 mm; N4; 3-class Atropos (CSF/GM/WM) on baseline non-contrast T1;
SyN of each follow-up T1 to baseline T1; log|J|; FLAIR and T1 normalised by the median of
GM/WM tissue with dose < 1 Gy and >= 30 mm from any lesion.
Analysis voxels: brain, >= 4 mm from the brain edge, GM/WM at baseline, outside all lesion masks
(baseline and follow-up), >= 10 mm from baseline lesions, dose < 85% of the prescription.
Timing: k-th follow-up folder = k-th non-empty follow-up date in the clinical sheet (assumption;
the sheet lists 6 wk, 3, 6, 9, 12 months). Re-treatment courses (P07b, P17b) are skipped.
Output: data/proteas_2mm/<P>.npz, data/derived_proteas/{voxels/*.parquet, bins.parquet, scans.csv}
Usage: python code/14_proteas.py [--workers 3]
"""
import argparse
import gzip
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "proteas_raw"
OUT2 = ROOT / "data" / "proteas_2mm"
DER = ROOT / "data" / "derived_proteas"
DOSE_BINS = np.array([0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 40.0])
DIST_BINS = np.array([0, 5, 10, 20, 30, 200.0])
AB = 2.0


def clinical():
    x = pd.read_excel(RAW / "PROTEAS-Clinical_and_demographic_data.xlsx", header=None)
    hdr = x.iloc[1].tolist()           # row 0 = group headers, row 1 = column labels
    d = x.iloc[2:].copy()
    d.columns = [str(h).strip() if h == h else f"c{i}" for i, h in enumerate(hdr)]
    d = d[d.iloc[:, 0].astype(str).str.match(r"^P\d+")]
    rec = {}
    for _, r in d.iterrows():
        fu = [pd.to_datetime(r[c], errors="coerce", dayfirst=True) for c in ("6 weeks", "3 months", "6 months", "9 months", "12 months")]
        rec[str(r.iloc[0]).strip()] = {
            "base_date": pd.to_datetime(r["Brain Mets Imaging Date"], errors="coerce", dayfirst=True),
            "fu_dates": [f for f in fu if pd.notna(f)],
            "rt_start": pd.to_datetime(r["Date of RT start"], errors="coerce", dayfirst=True),
            "rt_end": pd.to_datetime(r["Date of RT end"], errors="coerce", dayfirst=True),
            "n_fx": pd.to_numeric(r["Number of Fractions"], errors="coerce"),
            "d_fx": pd.to_numeric(r["Dose/Fraction"], errors="coerce"),
            "age": pd.to_numeric(r["Age (years)"], errors="coerce"),
            "histology": r["Tumour Histology"], "technique": r["Name of intervention (e.g., SRS, FSRT, WBRT)"],
        }
    return rec


def block2(a):
    a = np.asarray(a, np.float32)[:, :, :154]
    return a.reshape(120, 2, 120, 2, 77, 2).mean((1, 3, 5))


def prep(pid):
    """Read the zip in memory, downsample to 2 mm, N4, tissue classes, SyN. Saves npz."""
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3")
    import ants
    import nibabel as nib
    dst = OUT2 / f"{pid}.npz"
    if dst.exists():
        return pid, "exists"
    zf = zipfile.ZipFile(RAW / f"{pid}.zip")
    names = zf.namelist()

    def load(suffix):
        m = [n for n in names if n.endswith(suffix) and "/DICOM/" not in n]
        if not m:
            return None
        return np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(m[0]))).dataobj).astype(np.float32)

    out = {}
    dose = load(f"{pid}_RTP.nii.gz")
    brain = load(f"{pid}_brain_mask.nii.gz")
    if dose is None or brain is None:
        return pid, "missing dose/mask"
    out["dose"] = block2(np.nan_to_num(dose))
    out["brain"] = block2(brain > 0)
    tps = sorted({n.split("/BraTS/")[1].split("/")[0] for n in names if "/BraTS/" in n and n.endswith(".nii.gz")},
                 key=lambda s: (s != "baseline", s))
    lesion = np.zeros(out["dose"].shape, np.float32)
    for tp in tps:
        for mod in ("t1", "t1c", "fla"):
            a = load(f"BraTS/{tp}/{mod}.nii.gz")
            if a is not None:
                out[f"{tp}_{mod}"] = block2(a)
        tm = load(f"{pid}_tumor_mask_{tp}.nii.gz")
        if tm is not None:
            lesion = np.maximum(lesion, block2(tm > 0))
    out["lesion"] = lesion
    if "baseline_t1" not in out:
        return pid, "no baseline t1"
    img = lambda a: ants.from_numpy(np.asarray(a, np.float32), spacing=(2.0, 2.0, 2.0))
    m = img((out["brain"] > 0.5).astype(np.float32))
    for k in [k for k in out if k.split("_")[-1] in ("t1", "t1c", "fla")]:
        x = np.clip(out[k], 0, None)
        out[k] = ants.n4_bias_field_correction(img(x), mask=m).numpy() * (out["brain"] > 0.5)
    t1b = img(out["baseline_t1"])
    from ants_seeded import atropos as atropos_seeded   # fixed-seed Atropos (identical reruns)
    seg = atropos_seeded(a=t1b, x=m, i="kmeans[3]", m="[0.2,1x1x1]", c="[5,0]")["segmentation"].numpy()
    # order classes by T1 intensity: CSF < GM < WM
    means = [np.mean(out["baseline_t1"][seg == c]) if (seg == c).any() else 0 for c in (1, 2, 3)]
    remap = {c: i + 1 for i, c in enumerate(np.argsort(means) + 1)}
    out["seg0"] = np.vectorize(lambda v: remap.get(int(v), 0))(seg).astype(np.uint8)
    nb = lambda a: a / np.percentile(a[out["brain"] > 0.5], 99)
    for tp in tps[1:]:
        if f"{tp}_t1" not in out:
            continue
        reg = ants.registration(fixed=img(nb(out["baseline_t1"])), moving=img(nb(out[f"{tp}_t1"])),
                                type_of_transform="SyNOnly", syn_metric="mattes", reg_iterations=(60, 40, 20))
        out[f"{tp}_logjac"] = ants.create_jacobian_determinant_image(t1b, reg["fwdtransforms"][0], do_log=True).numpy()
        for mod in ("t1", "t1c", "fla"):
            if f"{tp}_{mod}" in out:
                out[f"{tp}_{mod}"] = ants.apply_transforms(t1b, img(out[f"{tp}_{mod}"]), reg["fwdtransforms"]).numpy()
    np.savez_compressed(dst, **{k: (v.astype(np.float16) if v.dtype.kind == "f" and k not in ("dose",) else v) for k, v in out.items()},
                        tps=np.array(tps))
    return pid, f"tps={tps}"


def tables(clin):
    from scipy import ndimage as ndi
    (DER / "voxels").mkdir(parents=True, exist_ok=True)
    bins, scans = [], []
    for p in sorted(OUT2.glob("P*.npz")):
        pid = p.stem
        c = clin.get(pid) or clin.get(pid + "a")   # P31/P33: zip without suffix = first course
        if c is None or pd.isna(c["n_fx"]) or pd.isna(c["d_fx"]):
            continue
        z = np.load(p)
        tps = [str(t) for t in z["tps"]]
        dose = z["dose"].astype(np.float32)
        presc = float(c["n_fx"] * c["d_fx"])
        brain = z["brain"] > 0.9
        edge = ndi.distance_transform_edt(brain, sampling=2.0)
        les = z["lesion"] > 0.1
        dist = ndi.distance_transform_edt(~les, sampling=2.0) if les.any() else np.full(dose.shape, 200.0)
        seg0 = z["seg0"]
        sel = brain & (edge >= 4) & np.isin(seg0, (2, 3)) & ~les & (dist >= 10) & (dose < 0.85 * presc)
        ref = sel & (dose < 1.0) & (dist >= 30)
        if ref.sum() < 1000:
            continue
        t_mid_off = ((c["rt_end"] - c["rt_start"]).days / 2.0) / 7.0 if pd.notna(c["rt_end"]) else 0.0
        fus = [t for t in tps if t != "baseline"]
        rows = []
        for k, tp in enumerate(fus):
            if k >= len(c["fu_dates"]) or f"{tp}_logjac" not in z.files:
                continue
            wk_end = (c["fu_dates"][k] - (c["rt_end"] if pd.notna(c["rt_end"]) else c["rt_start"])).days / 7.0
            d = {"id": pid, "tp": tp, "dose": dose[sel], "dist_gtv": dist[sel], "tissue0": seg0[sel],
                 "logjac": z[f"{tp}_logjac"].astype(np.float32)[sel]}
            for mod, name in (("fla", "flair"), ("t1", "t1"), ("t1c", "t1gd")):
                if f"baseline_{mod}" in z.files and f"{tp}_{mod}" in z.files:
                    x0, x1 = z[f"baseline_{mod}"].astype(np.float32), z[f"{tp}_{mod}"].astype(np.float32)
                    r0, r1 = np.median(x0[ref]), np.median(x1[ref])
                    if r0 > 0 and r1 > 0:   # P40: empty FLAIR in the reference region
                        dd = (x1 / r1 - x0 / r0)[sel]
                        d[name] = np.where(np.isfinite(dd), dd, np.nan)   # float16 overflow in a few images
            v = pd.DataFrame(d)
            v["eqd2"] = v.dose * (v.dose / c["n_fx"] + AB) / (2 + AB)
            rows.append(v)
            scans.append({"id": pid, "tp": tp, "weeks_since_rt_end": wk_end, "t_mid_offset": t_mid_off,
                          "dose_presc": presc, "n_fx": float(c["n_fx"]), "age": c["age"], "histology": c["histology"]})
        if not rows:
            continue
        v = pd.concat(rows, ignore_index=True)
        v.to_parquet(DER / "voxels" / f"{pid}.parquet", index=False)
        v["dose_bin"] = pd.cut(v.dose, DOSE_BINS, right=False).cat.codes
        v["dist_bin"] = pd.cut(v.dist_gtv, DIST_BINS, right=False).cat.codes
        agg = {"dose": "mean", "eqd2": "mean", "dist_gtv": ["mean", "size"]}
        for mm in ("logjac", "flair", "t1", "t1gd"):
            if mm in v:
                agg[mm] = ["mean", "std", "count"]
        g = v.groupby(["id", "tp", "dose_bin", "dist_bin", "tissue0"]).agg(agg)
        g.columns = ["_".join(x) for x in g.columns]
        bins.append(g.reset_index())
        print(pid, len(v), fus, flush=True)
    s = pd.DataFrame(scans)
    s.to_csv(DER / "scans.csv", index=False)
    b = pd.concat(bins, ignore_index=True).merge(s, on=["id", "tp"])
    b.to_parquet(DER / "bins.parquet", index=False)
    print(f"{b.id.nunique()} patients, {len(s)} follow-ups, {len(b)} bins")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args()
    OUT2.mkdir(parents=True, exist_ok=True)
    clin = clinical()
    if not a.tables_only:
        log = RAW / "download.log"   # optional: "done <zip>" lines from a parallel download; skips unfinished zips
        done = ({l.split()[1] for l in open(log) if l.startswith("done")} if log.exists()
                else {p.name for p in RAW.glob("P*.zip")})
        ids = sorted(p.stem for p in RAW.glob("P*.zip") if not p.stem.endswith("b") and p.name in done)
        if a.ids:
            ids = [i for i in ids if i in a.ids]
        with ProcessPoolExecutor(a.workers) as ex:
            for pid, msg in ex.map(prep, ids):
                print(pid, msg, flush=True)
    tables(clin)


if __name__ == "__main__":
    main()
