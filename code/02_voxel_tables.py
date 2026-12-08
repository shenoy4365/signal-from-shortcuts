"""Build voxel-level and binned tables of post-RT MRI change vs local dose (Aim 1).

Input : data/cfb_gbm_2mm/<id>.npz (from 01_cfb_download_compact.py) + metadata TSVs
Output: data/derived/voxels/<id>.parquet  (one row per analysed voxel x follow-up)
        data/derived/bins.parquet          (patient x follow-up x dose bin x distance bin summaries)
        data/derived/scans.csv             (one row per follow-up scan with timing and QC)

Images: N4-corrected T1Gd/FLAIR and 4-class tissue labels from 02a_n4_tissue.py.
Analysed voxels (per follow-up k):
  - inside the brain mask at t0 and tk (mask fraction >= 0.9) and >= 4 mm from the brain edge
  - outside the t0 GTV dilated by EXCL_MM, and outside the tk GTV (if present)
  - not CSF at t0 (tissue that turns into CSF by tk is kept and flagged: csf_conv = 1)
Intensity normalisation (FLAIR, T1Gd): each scan is divided by the median intensity of a
reference region = analysed GM/WM voxels (at both times) with dose < REF_DOSE Gy and >= 30 mm
from the t0 GTV (fallback: the 20% lowest-dose analysed voxels). ADC is not normalised.
Outcomes per voxel: Delta = normalised intensity at tk minus t0 (FLAIR, T1Gd), Delta ADC,
csf_conv (non-CSF -> CSF, atrophy / ventricular enlargement), hyp_new (non-hyperintense ->
FLAIR-hyperintense class; noisy because classes are fitted per scan).
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cfb_gbm_2mm"
PROC = ROOT / "data" / "cfb_gbm_2mm_proc"
META = ROOT / "data" / "cfb_gbm_metadata"
SYN = ROOT / "data" / "cfb_gbm_2mm_syn"
DER = ROOT / "data" / "derived"          # becomes data/derived_syn with --syn
USE_SYN = False                          # --syn: use follow-ups warped to baseline by 08_syn_register.py
VOX = 2.0           # mm
EXCL_MM = 0.0       # extra exclusion margin around t0 GTV (distance is kept as a covariate)
EDGE_MM = 4.0
REF_DOSE = 5.0
AB = 2.0            # alpha/beta (Gy) for late CNS effects; varied in sensitivity analyses
DOSE_BINS = np.arange(0, 68, 4.0)
DIST_BINS = np.array([0, 5, 10, 20, 30, 200.0])


def tsv(name):
    return list(csv.DictReader(open(META / name), delimiter="\t"))


def load_meta():
    tx = {int(r["id_patient"]): r for r in tsv("CFB-GBM_treatment_data_v02_20260129.tsv")}
    clin = {int(r["id_patient"]): r for r in tsv("CFB-GBM_clinical_data_v03_20260619.tsv")}
    mri = {}
    for r in tsv("CFB-GBM_mri_availability_v02_20260129.tsv"):
        mri[(int(r["id_patient"]), r["temporality"])] = r
    rano = {int(r["id_patient"]): r for r in tsv("CFB-GBM_rano_criteria_v04_20260909.tsv")}
    return tx, clin, mri, rano


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def process(pid, tx, clin, mri, rano):
    zr = np.load(SRC / f"{pid:03d}.npz")
    zp = np.load(PROC / f"{pid:03d}.npz")
    z = {k: zr[k] for k in zr.files}
    for k in zp.files:  # N4 images replace raw T1Gd/FLAIR
        z[k.replace("_n4", "")] = zp[k]
    if USE_SYN:  # follow-up images and masks deformably warped into baseline space
        zs = np.load(SYN / f"{pid:03d}.npz")
        for k in zs.files:
            if k.endswith("_syn"):
                z[k[:-4]] = zs[k]
            elif k.endswith("_logjac"):
                z[k] = zs[k]
    keys = set(z)
    seg0 = z.get("t0_seg")
    dose = z["rtdose"].astype(np.float32)
    gtv0 = z["t0_gtv"] > 127 if "t0_gtv" in keys else np.zeros(dose.shape, bool)
    m0 = z["t0_brain_mask"] >= 230
    D_tot, n_fx = fnum(tx[pid]["dose (Gy)"]), fnum(tx[pid]["fractions_number"])
    delay = fnum(tx[pid]["delay_t0_to_radiotherapy (weeks)"])
    rt_weeks = n_fx / 5.0 if n_fx == n_fx else np.nan   # 5 fractions per week
    # per-voxel fraction size scales with local dose (d_v = D_v / n)
    d_v = dose / n_fx
    bed = dose * (1 + d_v / AB)
    eqd2 = bed / (1 + 2.0 / AB)
    dist_gtv = ndi.distance_transform_edt(~gtv0, sampling=VOX) if gtv0.any() else np.full(dose.shape, 200.0, np.float32)
    csf0 = (seg0 == 1) if seg0 is not None else np.zeros(dose.shape, bool)
    dist_csf = ndi.distance_transform_edt(~csf0, sampling=VOX) if csf0.any() else np.full(dose.shape, 200.0, np.float32)
    rows, scans = [], []
    for tk in ("t1", "t2"):
        if f"{tk}_brain_mask" not in keys:
            continue
        mk = z[f"{tk}_brain_mask"] >= 230
        both = m0 & mk
        edge = ndi.distance_transform_edt(both, sampling=VOX)
        sel = both & (edge >= EDGE_MM) & (dist_gtv > EXCL_MM)
        if f"{tk}_gtv" in keys:
            sel &= z[f"{tk}_gtv"] <= 127
        segk = z.get(f"{tk}_seg")
        if seg0 is not None:
            sel &= ~csf0
        tissue_ok = np.isin(seg0, (2, 3)) if seg0 is not None else np.ones(dose.shape, bool)
        if segk is not None:
            tissue_ok &= np.isin(segk, (2, 3))
        ref = sel & tissue_ok & (dose < REF_DOSE) & (dist_gtv >= 30)
        if ref.sum() < 2000:
            ref = sel & (dose <= np.quantile(dose[sel], 0.2))
        out = {}
        for mod in ("flair", "t1gd", "adc"):
            a, b = f"t0_{mod}", f"{tk}_{mod}"
            if a in keys and b in keys:
                x0 = z[a].astype(np.float32)
                x1 = z[b].astype(np.float32)
                if mod == "adc":
                    out[mod] = (x1 - x0)[sel]
                else:
                    r0, r1 = np.median(x0[ref]), np.median(x1[ref])
                    out[mod] = (x1 / r1 - x0 / r0)[sel]
                    out[mod + "_base"] = (x0 / r0)[sel]
        if f"{tk}_logjac" in keys:
            out["logjac"] = z[f"{tk}_logjac"].astype(np.float32)[sel]
        if not out:
            continue
        weeks = fnum(mri.get((pid, tk), {}).get("time_diff_t0 (weeks)"))
        t_since_end = weeks - delay - rt_weeks
        extra = {}
        if seg0 is not None:
            extra["tissue0"] = seg0[sel]
        if segk is not None:
            extra["csf_conv"] = (segk[sel] == 1).astype(np.int8)
            if seg0 is not None and int(z.get(f"{tk}_seg_quality", 0)) and int(z.get("t0_seg_quality", 0)):
                extra["hyp_new"] = ((segk[sel] == 4) & (seg0[sel] != 4)).astype(np.int8)
        df = pd.DataFrame({
            "id": pid, "tp": tk, "dose": dose[sel], "eqd2": eqd2[sel], "dist_gtv": dist_gtv[sel],
            "dist_csf": dist_csf[sel], **extra, **out,
        })
        rows.append(df)
        rk = rano.get(pid, {})
        scans.append({
            "id": pid, "tp": tk, "weeks_from_t0": weeks, "weeks_since_rt_end": t_since_end,
            "dose_presc": D_tot, "n_fx": n_fx, "age": fnum(clin.get(pid, {}).get("age_at_t0 (years)")),
            "who_ps": fnum(clin.get(pid, {}).get("who_performance_status")),
            "survival_weeks": fnum(clin.get(pid, {}).get("survival (weeks)")),
            "rano_t0_to_tk": rk.get(f"rano_t0_to_{tk}", ""), "n_vox": int(sel.sum()), "n_ref": int(ref.sum()),
            "scanner": mri.get((pid, tk), {}).get("mri_machine", ""),
            "scanner_change": mri.get((pid, tk), {}).get("mri_machine", "") != mri.get((pid, "t0"), {}).get("mri_machine", ""),
            "has_flair": "flair" in out, "has_t1gd": "t1gd" in out, "has_adc": "adc" in out,
        })
    if not rows:
        return None, scans
    return pd.concat(rows, ignore_index=True), scans


def binned(v, scans):
    v = v.copy()
    v["dose_bin"] = pd.cut(v["dose"], DOSE_BINS, right=False, labels=DOSE_BINS[:-1] + 2)
    v["dist_bin"] = pd.cut(v["dist_gtv"], DIST_BINS, right=False, labels=[f"{a:g}-{b:g}" for a, b in zip(DIST_BINS[:-1], DIST_BINS[1:])])
    agg = {"dose": "mean", "eqd2": "mean", "dist_gtv": ["mean", "size"]}
    for m in ("flair", "t1gd", "adc", "logjac"):
        if m in v:
            agg[m] = ["mean", "std", "count"]
    for m in ("csf_conv", "hyp_new"):
        if m in v:
            agg[m] = ["sum", "count"]
    keys = ["id", "tp", "dose_bin", "dist_bin"] + (["tissue0"] if "tissue0" in v else [])
    g = v.groupby(keys, observed=True).agg(agg)
    g.columns = ["_".join(c) for c in g.columns]
    g = g.reset_index().merge(pd.DataFrame(scans), on=["id", "tp"], how="left")
    return g


def main(ids=None):
    tx, clin, mri, rano = load_meta()
    (DER / "voxels").mkdir(parents=True, exist_ok=True)
    ids = ids or sorted(int(p.stem) for p in PROC.glob("*.npz"))
    all_scans, bins = [], []
    for pid in ids:
        try:
            v, scans = process(pid, tx, clin, mri, rano)
        except Exception as e:
            print(f"{pid:03d} error {e}")
            continue
        all_scans += scans
        if v is None:
            continue
        v.to_parquet(DER / "voxels" / f"{pid:03d}.parquet", index=False)
        bins.append(binned(v, scans))
        print(f"{pid:03d} vox={len(v)} scans={[s['tp'] for s in scans]}", flush=True)
    pd.DataFrame(all_scans).to_csv(DER / "scans.csv", index=False)
    if bins:
        pd.concat(bins, ignore_index=True).to_parquet(DER / "bins.parquet", index=False)


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if "--syn" in args:
        args.remove("--syn")
        USE_SYN, DER = True, ROOT / "data" / "derived_syn"
        PROC_IDS = sorted(int(p.stem) for p in SYN.glob("*.npz"))
        main([int(a) for a in args] or PROC_IDS)
    else:
        main([int(a) for a in args] or None)
