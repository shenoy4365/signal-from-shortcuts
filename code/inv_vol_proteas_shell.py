"""Investigation (volume / PROTEAS): re-test the PROTEAS dose association where radiosurgery actually puts dose.

Changes relative to 14_proteas.py / the paper's PROTEAS analysis
  * QC exclusions from inv_vol_proteas_qc.py: dose map not on the treated lesion (P05, P11, P28 = left-right
    mirrored), mixed courses whose dose map sums an SRS and an FSRT course (P07a, P31, P33), and P37 (sheet
    fractionation inconsistent with the dose map). Post-operative cavity boosts (FSRT after OP) are kept but
    flagged; a sensitivity analysis drops them.
  * Dates: Excel-native dates are kept unless they break the visit order, in which case the day/month swap
    that restores the order is used (fixes P09, P16). Folder fuK = K-th visit slot (verified: folders are
    missing exactly where the sheet has no date).
  * Tissue: the dataset's own baseline labels in <P>_brain_mask.nii.gz (10 ventricles, 30 WM, 40 GM,
    50 brainstem) instead of 3-class Atropos on 2 mm T1.
  * Voxels: GM/WM, >= 4 mm from the brain edge, outside every time point's lesion mask (enhancing, necrosis
    AND oedema labels) dilated by MARGIN mm; and, the key change, the dose 'shell': distance to lesion <= 30 mm.
    (The paper used >= 10 mm from any lesion, which leaves almost no dose: median normal tissue >= 5 Gy is
    ~40 mL per patient, mostly within 10 mm of the lesion.)
  * Per scan: bin means (dose bin x distance bin x tissue) regressed on physical dose / 10 Gy (SRS dose
    gradients are steep; EQD2 at single fraction is dominated by the quadratic term) + exp(-d_lesion/5 mm)
    + intercept; optionally + exp(-d_vent/6 mm) + exp(-d_edge/4 mm). Patient slopes = voxel-weighted mean
    over scans; Wilcoxon across patients. Endpoints: log|J| (14_proteas SyN, baseline space), FLAIR and T1
    change (normalised to tissue < 1 Gy and >= 30 mm from lesions).
  * Patient-level confounder: change of total lesion+oedema volume (label 1-3) between baseline and the scan.
Output: results/investigations/volume_proteas/proteas_shell_*.csv
Usage: python code/inv_vol_proteas_shell.py [--margin 2]
"""
import argparse
import gzip
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "proteas_raw"
P2 = ROOT / "data" / "proteas_2mm"
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)
EXCLUDE = {"P05": "dose map off lesion", "P11": "dose map off lesion", "P28": "dose map mirrored L-R",
           "P07a": "mixed SRS+FSRT courses in one dose map", "P31": "mixed courses", "P33": "mixed courses",
           "P37": "sheet fractionation inconsistent with dose map"}
DOSE_BINS = np.array([0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 45.0])
DIST_BINS = np.array([0, 3, 6, 10, 15, 20, 30, 200.0])


def block2(a):
    a = np.asarray(a, np.float32)[:, :, :154]
    return a.reshape(120, 2, 120, 2, 77, 2).mean((1, 3, 5))


def sheet():
    x = pd.read_excel(RAW / "PROTEAS-Clinical_and_demographic_data.xlsx", header=None)
    hdr = x.iloc[1].tolist()
    d = x.iloc[2:].copy()
    d.columns = [str(h).strip() if h == h else f"c{i}" for i, h in enumerate(hdr)]
    d = d[d.iloc[:, 0].astype(str).str.match(r"^P\d+")]
    return {str(r.iloc[0]).strip(): r for _, r in d.iterrows()}


def visit_dates(r):
    """Slot -> date. Keep Excel dates unless the order breaks; then try the day/month swap."""
    cols = ("6 weeks", "3 months", "6 months", "9 months", "12 months")
    raw = []
    for c in cols:
        v = r[c]
        if isinstance(v, str):
            raw.append([pd.to_datetime(v, dayfirst=True, errors="coerce")])
        elif pd.isna(v):
            raw.append([])
        else:
            t = pd.Timestamp(v)
            raw.append([t] + ([pd.Timestamp(year=t.year, month=t.day, day=t.month)] if t.day <= 12 and t.day != t.month else []))
    out, prev = {}, pd.Timestamp(r["Date of RT end"])
    for k, c in enumerate(raw, start=1):
        if not c:
            continue
        nxt = next((x[0] for x in raw[k:] if x), None)
        ok = [t for t in c if t > prev and (nxt is None or t < nxt or len(c) == 1)]
        t = ok[0] if ok else c[0]
        out[k] = t
        prev = t
    return out


def load_zip_masks(pid, tps):
    zf = zipfile.ZipFile(RAW / f"{pid}.zip")
    names = [n for n in zf.namelist() if "/DICOM/" not in n]

    def load(suffix):
        m = [n for n in names if n.lower().endswith(suffix.lower())]
        if not m:
            return None
        import nibabel as nib
        return np.asanyarray(nib.Nifti1Image.from_bytes(gzip.decompress(zf.read(m[0]))).dataobj).astype(np.float32)
    bm = load(f"{pid}_brain_mask.nii.gz")
    labs = {k: block2(bm == v) for k, v in (("vent", 10), ("wm", 30), ("gm", 40), ("stem", 50))}   # 30 = WM (brighter on T1, central), 40 = GM (cortical ribbon)
    les = {}
    for tp in tps:
        tm = load(f"{pid}_tumor_mask_{tp}.nii.gz")
        if tm is not None:
            les[tp] = (block2(tm > 0), float((tm > 0).sum()) / 1000.0, float(((tm == 1) | (tm == 2)).sum()) / 1000.0)
    return labs, les


def scan_slopes(g, y, extra=()):
    rows = []
    for (pid, tp), h in g.groupby(["id", "tp"]):
        h = h[np.isfinite(h[y])]
        if len(h) < 5 or h.dose.max() - h.dose.min() < 4:
            continue
        cols = [np.ones(len(h)), h.dose.values / 10.0, np.exp(-h.dist.values / 5.0)] + [h[e].values for e in extra]
        X = np.column_stack(cols)
        w = np.sqrt(h.n.values.astype(float))
        beta = np.linalg.lstsq(X * w[:, None], h[y].values * w, rcond=None)[0]
        rows.append({"id": pid, "tp": tp, "slope": beta[1], "n": h.n.sum()})
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    return s.groupby("id").apply(lambda q: np.average(q.slope, weights=q.n), include_groups=False).rename("slope").reset_index()


def summ(p, label):
    if len(p) < 5:
        return {"set": label, "n_patients": len(p)}
    pos = int((p.slope > 0).sum())
    return {"set": label, "n_patients": len(p), "n_positive": pos, "median_slope_per10Gy": p.slope.median(),
            "sign_test_p": binomtest(pos, len(p)).pvalue, "wilcoxon_p": wilcoxon(p.slope).pvalue}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=2.0)
    a = ap.parse_args()
    sh = sheet()
    bins, scans = [], []
    for f in sorted(P2.glob("P*.npz")):
        pid = f.stem
        r = sh.get(pid) if pid in sh else sh.get(pid + "a")
        z = np.load(f)
        tps = [str(t) for t in z["tps"]]
        if "baseline" not in tps:
            continue
        labs, les = load_zip_masks(pid, tps)
        dose = z["dose"].astype(np.float32)
        brain = z["brain"].astype(np.float32) > 0.9
        edge = ndi.distance_transform_edt(brain, sampling=2.0)
        lesu = np.zeros(dose.shape, bool)
        for tp, (m, _, _) in les.items():
            lesu |= m > 0.1
        if not lesu.any():
            continue
        dist = ndi.distance_transform_edt(~lesu, sampling=2.0)
        vent = labs["vent"] > 0.5
        dvent = ndi.distance_transform_edt(~vent, sampling=2.0) if vent.any() else np.full(dose.shape, 200.0)
        tissue = np.where(labs["gm"] > 0.5, 2, np.where(labs["wm"] > 0.5, 3, 0))
        sel = brain & (edge >= 4) & (tissue > 0) & (dist > a.margin) & (dist <= 30)
        ref = brain & (tissue > 0) & (dose < 1) & (dist >= 30)
        n_fx, d_fx = float(r["Number of Fractions"]), float(r["Dose/Fraction"])
        dates = visit_dates(r)
        rt_end = pd.Timestamp(r["Date of RT end"])
        post_op = "after OP" in str(r["Type & characteristics of intervention"]) if "Type & characteristics of intervention" in r else False
        for tp in tps:
            if tp == "baseline" or f"{tp}_logjac" not in z.files:
                continue
            k = int(tp.replace("fu", ""))
            wk = (dates[k] - rt_end).days / 7.0 if k in dates else np.nan
            d = {"dose": dose[sel], "dist": dist[sel], "tissue": tissue[sel], "pv_vent": np.exp(-dvent[sel] / 6.0),
                 "pv_edge": np.exp(-edge[sel] / 4.0), "logjac": z[f"{tp}_logjac"].astype(np.float32)[sel]}
            for mod, nm in (("fla", "flair"), ("t1", "t1")):
                if f"baseline_{mod}" in z.files and f"{tp}_{mod}" in z.files:
                    x0, x1 = z[f"baseline_{mod}"].astype(np.float32), z[f"{tp}_{mod}"].astype(np.float32)
                    r0, r1 = np.median(x0[ref]), np.median(x1[ref])
                    if r0 > 0 and r1 > 0:
                        dd = (x1 / r1 - x0 / r0)[sel]
                        d[nm] = np.where(np.isfinite(dd), dd, np.nan)
            v = pd.DataFrame(d)
            v["db"] = pd.cut(v.dose, DOSE_BINS, right=False).cat.codes
            v["gb"] = pd.cut(v.dist, DIST_BINS, right=False).cat.codes
            agg = {c: "mean" for c in v.columns if c not in ("db", "gb", "tissue")}
            g = v.groupby(["db", "gb", "tissue"]).agg(agg)
            g["n"] = v.groupby(["db", "gb", "tissue"]).size()
            g = g[g.n >= 10].reset_index().assign(id=pid, tp=tp)
            bins.append(g)
            l0 = les.get("baseline", (None, np.nan, np.nan))
            lk = les.get(tp, (None, np.nan, np.nan))
            scans.append({"id": pid, "tp": tp, "weeks_fixed": wk, "n_fx": n_fx, "presc": n_fx * d_fx, "post_op": post_op,
                          "excluded": EXCLUDE.get(pid, ""), "lesion_ml_t0": l0[1], "lesion_ml_tk": lk[1],
                          "et_ml_t0": l0[2], "et_ml_tk": lk[2], "shell_ml_ge5Gy": float((dose[sel] >= 5).sum() * 8e-3),
                          "shell_ml": float(sel.sum() * 8e-3)})
        print(pid, flush=True)
    b = pd.concat(bins, ignore_index=True)
    s = pd.DataFrame(scans)
    b.to_parquet(OUT / f"proteas_shell_bins_m{a.margin:g}.parquet", index=False)
    s.to_csv(OUT / "proteas_shell_scans.csv", index=False)
    b = b.merge(s, on=["id", "tp"])
    b["les_shrink"] = np.log((b.lesion_ml_tk + 0.5) / (b.lesion_ml_t0 + 0.5))
    res = []
    keep = b[b.excluded == ""]
    sets = {"all processed (no QC)": b, "QC-passed": keep, "QC-passed, no post-op cavity": keep[~keep.post_op],
            "QC-passed, lesion+oedema not growing": keep[keep.les_shrink <= 0],
            "QC-passed, >= 26 wk": keep[keep.weeks_fixed >= 26]}
    for sname, d in sets.items():
        for t, tn in ((2, "GM"), (3, "WM")):
            dd = d[d.tissue == t]
            for y in ("logjac", "flair", "t1"):
                res.append(summ(scan_slopes(dd, y), f"{y} {tn} | {sname}"))
                if y == "logjac":
                    res.append(summ(scan_slopes(dd, y, extra=("pv_vent", "pv_edge")), f"{y} {tn} | {sname} | + ventricle/edge covariates"))
    res = pd.DataFrame(res)
    res.to_csv(OUT / f"proteas_shell_slopes_m{a.margin:g}.csv", index=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # patient-level: does lesion/oedema shrinkage explain the shell log|J|?
    import statsmodels.formula.api as smf
    q = keep.groupby(["id", "tp"]).apply(lambda h: pd.Series({
        "lj_hi": np.average(h.logjac[h.dose >= 5], weights=h.n[h.dose >= 5]) if (h.dose >= 5).any() else np.nan,
        "lj_lo": np.average(h.logjac[h.dose < 2], weights=h.n[h.dose < 2]) if (h.dose < 2).any() else np.nan,
        "les_shrink": h.les_shrink.iloc[0], "wk": h.weeks_fixed.iloc[0], "post_op": h.post_op.iloc[0]}), include_groups=False).reset_index()
    q["contrast"] = q.lj_hi - q.lj_lo
    q = q.dropna(subset=["contrast", "les_shrink", "wk"])
    m = smf.ols("contrast ~ les_shrink + wk", data=q).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(q.id)[0]})
    print(m.summary().tables[1])
    with open(OUT / f"proteas_shell_lesion_model_m{a.margin:g}.txt", "w") as fh:
        fh.write("Per scan: log|J| contrast (>=5 Gy shell minus <2 Gy shell, GM+WM) ~ log lesion+oedema volume ratio + weeks\n")
        fh.write(f"n_scans={len(q)}, n_patients={q.id.nunique()}, mean contrast={q.contrast.mean():.4f}\n")
        fh.write(str(m.summary().tables[1]))
    q.to_csv(OUT / f"proteas_shell_contrast_m{a.margin:g}.csv", index=False)


if __name__ == "__main__":
    main()
