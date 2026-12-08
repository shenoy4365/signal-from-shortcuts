"""Shared helpers for the SAILOR confirmatory test (sailor_*.py). Protocol: SAILOR_PREREG.md (frozen).

Paths
  SAILOR_ROOT (env var; default <project>/data/sailor): staged data (sailor_02_stage.py)
      rawdata_BIDS/sub-XX/ses-XX/{anat,dwi,fmap}/...
      derivatives/mni2009c-n-s/sub-XX/{DoseMap.nii.gz, *.txt, ses-XX/...}
      meta/{missing.tsv, overview.tsv, add-intervals-days.sh, ...}
  SAILOR_DER  (env var; default <project>/data/derived_sailor): our derived files
  SAILOR_RES  (env var; default <project>/results/sailor): results (never part of the code release)

File names inside derivatives/mni2009c-n-s are not documented. They are matched with the glob lists in
PATTERNS below; sailor_03_inventory.py prints what matched so the lists can be fixed once the data are staged.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SAILOR = Path(os.environ.get("SAILOR_ROOT", ROOT / "data" / "sailor"))
DER = Path(os.environ.get("SAILOR_DER", ROOT / "data" / "derived_sailor"))
RES = Path(os.environ.get("SAILOR_RES", ROOT / "results" / "sailor"))
RAW = SAILOR / "rawdata_BIDS"
MNI = SAILOR / "derivatives" / "mni2009c-n-s"
META = SAILOR / "meta"

# ---- pre-registered constants (SAILOR_PREREG.md) -------------------------------------------------
AB = 2.0                 # alpha/beta (Gy)
VOX = 2.0                # analysis grid (mm)
CSF_MD = 1500.0          # baseline MD above this = CSF (1e-6 mm2/s)
MIN_CSF_MM, MIN_TUM_MM = 6.0, 10.0
MAX_PRESC_FRAC = 0.85
MD0_RANGE = (400.0, 1400.0)
MAX_ABS_DMD = 1000.0
SCAN_MED_MD = (600.0, 1100.0)
MIN_VOX = 500
MAX_WEEKS = 26
PLACEBO_EQD2 = 5.0       # borrowed-dose control uses own EQD2 < 5 Gy
INJECT_K = (37.0, 78.0)  # power check, 1e-6 mm2/s at 60 Gy EQD2
N_FLIP, N_BOOT_POWER = 200_000, 1000
MAX_B = 1100.0           # highest shell used for the tensor fit

# ---- file-name patterns in the MNI derivatives (first match wins; case-insensitive) ---------------
# RANO.txt holds undocumented numeric codes (1, 2, 3, 5). Code 1 is read as progressive disease (amendment 2):
# it is the usual terminal state and persists to the end of follow-up in most patients.
RANO_PD_CODES = {"1"}

PATTERNS = {
    "t1": [r"(^|[_-])t1w?(\.|_brain|_n4|_mni)", r"^t1\.nii", r"t1w\.nii"],
    "t1_exclude": [r"t1wc", r"ce-gd", r"t1c", r"look", r"t1wll", r"contrast", r"gd"],
    "brain": [r"brain.*mask", r"mask.*brain", r"^mask\.nii", r"brainmask"],
    "tumour": [r"\bcl\b|_cl[_.]|-cl[_.]", r"onco", r"tumou?r", r"necro", r"edema|oedema", r"enhanc", r"lesion"],
    "nawm": [r"nawm", r"normal.*white", r"wm.*normal"],
    "treatment": [r"^treatment\.txt$"],
    "rano": [r"rano"],
    "dose": [r"^dosemap\.nii(\.gz)?$", r"dose"],
}


def match(names, key):
    """Files from `names` (basenames) that match PATTERNS[key]; for t1 the exclusions are applied."""
    out = []
    for pat in PATTERNS[key]:
        for n in names:
            if re.search(pat, n, re.I) and n not in out:
                if key == "t1" and any(re.search(e, n, re.I) for e in PATTERNS["t1_exclude"]):
                    continue
                out.append(n)
    return out


def nii_files(d):
    return sorted(p.name for p in Path(d).glob("*.nii*")) if Path(d).is_dir() else []


# ---- dose ------------------------------------------------------------------------------------------
def eqd2(dose, n_fx, ab=AB):
    dose = np.clip(np.asarray(dose, np.float32), 0, None)
    return dose * (dose / n_fx + ab) / (2.0 + ab)


def prescription(dose):
    """98th percentile of the dose inside the region receiving >= 90% of the maximum."""
    d = np.asarray(dose)
    hi = d[d >= 0.9 * d.max()]
    return float(np.percentile(hi, 98)) if hi.size else float(d.max())


def n_fractions(presc):
    """Pre-registered: 30 unless the prescription implies another standard schedule."""
    for p, n in ((60.0, 30), (59.4, 33), (54.0, 30), (50.0, 25), (40.05, 15), (34.0, 10), (25.0, 5)):
        if abs(presc - p) <= 0.05 * p:
            return n
    return 30


def delivered_fraction(days, n_fx):
    return float(np.clip(np.asarray(days, float) * (5.0 / 7.0) / n_fx, 0.0, 1.0))


# ---- statistics ------------------------------------------------------------------------------------
def partial_spearman(y, x, z=None):
    """Spearman correlation of y and x, optionally adjusted for z (partial correlation of ranks)."""
    ry, rx = rankdata(y), rankdata(x)
    if z is not None:
        rz = rankdata(z)
        Z = np.column_stack([np.ones_like(rz), rz])
        ry = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        rx = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ry, rx = ry - ry.mean(), rx - rx.mean()
    den = np.sqrt((ry ** 2).sum() * (rx ** 2).sum())
    return float((ry * rx).sum() / den) if den > 0 else np.nan


def semipartial_spearman(y, x, z):
    """Pre-registered primary statistic: remove a linear term in z (= exp(-distance to tumour / 15 mm)) and an
    intercept from y by least squares, then take the Spearman correlation of the residual with x (planned EQD2).
    A rank-on-rank adjustment would remove most of the dose signal, because dose falls off monotonically with
    distance from the tumour."""
    Z = np.column_stack([np.ones_like(z), z])
    r = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return partial_spearman(r, x)


def signflip_p(x, groups=None, n=N_FLIP, seed=0):
    """Two-sided sign-flip test of mean(x) = 0. Flips are drawn independently per patient, so stratifying by
    schedule (groups) leaves the null distribution of the overall mean unchanged; groups is accepted so the
    stratified call in the protocol is explicit and checked."""
    x = np.asarray(x, float)
    if groups is not None:
        assert len(groups) == len(x)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    cnt, done = 0, 0
    while done < n:
        k = min(20000, n - done)
        s = rng.choice((-1.0, 1.0), size=(k, len(x)))
        cnt += int((np.abs((s * x).mean(1)) >= obs - 1e-12).sum())
        done += k
    return (cnt + 1) / (n + 1)


def patient_summary(T, groups=None, label="", boot=2000, seed=0, n_flip=N_FLIP):
    T = np.asarray(T, float)
    ok = np.isfinite(T)
    T = T[ok]
    groups = None if groups is None else np.asarray(groups)[ok]
    if len(T) < 3:
        return {"set": label, "n_patients": len(T)}
    rng = np.random.default_rng(seed)
    bm = [rng.choice(T, len(T)).mean() for _ in range(boot)]
    pos = int((T > 0).sum())
    return {"set": label, "n_patients": len(T), "n_positive": pos, "mean": float(T.mean()),
            "ci_lo": float(np.percentile(bm, 2.5)), "ci_hi": float(np.percentile(bm, 97.5)),
            "median": float(np.median(T)), "signflip_p": signflip_p(T, groups, n=n_flip),
            "wilcoxon_p": float(wilcoxon(T).pvalue) if len(T) > 5 else np.nan,
            "sign_test_p": float(binomtest(pos, len(T)).pvalue)}


def weighted_T(rho, f):
    rho, f = np.asarray(rho, float), np.asarray(f, float)
    ok = np.isfinite(rho) & (f > 0)
    return float((f[ok] * rho[ok]).sum() / f[ok].sum()) if ok.any() else np.nan


# ---- metadata parsing --------------------------------------------------------------------------------
def intervals_from_code(path):
    """Parse add-intervals-days.sh (curation code) -> {sub: [days between consecutive raw sessions]}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"echo\s+(-?\d+)\s*>>?\s*\S*/(sub-\d+)/intervals-days\.txt", line.strip())
        if m:
            out.setdefault(m.group(2), []).append(int(m.group(1)))
    return out


def read_text_label(p):
    try:
        return Path(p).read_text().strip().splitlines()[0].strip()
    except Exception:
        return None


# ---- assembled patient data (sailor_05_register.py) --------------------------------------------------
def load_patient(sub, presc=None, n_fx=None, shift_days=0.0, roles=("followup",)):
    """Arrays on the 2 mm MNI grid plus derived masks. Returns dict with: eqd2, dose, presc, n_fx, dist_tum,
    dist_csf, csf0, md0, scans = [(ses, f, brain_s, dmd)], mirror (flat index of the left-right mirror voxel or -1)."""
    from scipy import ndimage as ndi
    z = np.load(DER / "patients" / f"{sub}.npz", allow_pickle=True)
    sess = [tuple(x) for x in z["sessions"]]
    base = [s for s, role, _ in sess if role == "baseline"]
    if not base or f"md_{base[0]}" not in z.files:
        return None
    b = base[0]
    dose = z["dose"].astype(np.float32)
    presc = prescription(dose) if presc is None else presc
    n_fx = n_fractions(presc) if n_fx is None else n_fx
    md0 = z[f"md_{b}"]
    brain0 = z[f"brain_{b}"]
    tum = z["tumour"]
    csf0 = brain0 & (md0 > CSF_MD)
    sp = tuple(float(x) for x in z["spacing"])
    dist_tum = ndi.distance_transform_edt(~tum, sampling=sp) if tum.any() else np.full(dose.shape, 200.0)
    dist_csf = ndi.distance_transform_edt(~csf0, sampling=sp) if csf0.any() else np.full(dose.shape, 200.0)
    scans = []
    for s, role, days in sess:
        if role not in roles or f"md_{s}" not in z.files:
            continue
        f = delivered_fraction(days + shift_days, n_fx)
        if f <= 0:
            continue
        scans.append((s, f, z[f"brain_{s}"], z[f"md_{s}"] - md0))
    # left-right mirror: physical x -> -x (MNI 2009c symmetric template, origin on the midline)
    o, d = np.asarray(z["origin"]), np.asarray(z["direction"]).reshape(3, 3)
    idx = np.indices(dose.shape).reshape(3, -1).T.astype(float)
    phys = o + (idx * np.asarray(sp)) @ d.T
    phys[:, 0] *= -1
    mi = np.rint(np.linalg.solve(d, (phys - o).T).T / np.asarray(sp)).astype(int)
    inside = np.all((mi >= 0) & (mi < np.asarray(dose.shape)), axis=1)
    mirror = np.full(len(mi), -1, np.int64)
    mirror[inside] = np.ravel_multi_index(mi[inside].T, dose.shape)
    return {"sub": sub, "dose": dose, "eqd2": eqd2(dose, n_fx), "presc": presc, "n_fx": n_fx, "md0": md0,
            "brain0": brain0, "csf0": csf0, "dist_tum": dist_tum, "dist_csf": dist_csf, "tumour": tum,
            "nawm": z["nawm"] if "nawm" in z.files else None, "scans": scans, "mirror": mirror.reshape(dose.shape)}


def parenchyma(p, brain_s, dmd, nawm=False):
    """Pre-registered primary tissue (SAILOR_PREREG.md); nawm=True is the pre-registered sensitivity analysis."""
    m = p["brain0"] & brain_s & (p["dist_tum"] >= MIN_TUM_MM) & (p["dose"] < MAX_PRESC_FRAC * p["presc"])
    m &= (p["md0"] >= MD0_RANGE[0]) & (p["md0"] <= MD0_RANGE[1]) & np.isfinite(dmd) & (np.abs(dmd) < MAX_ABS_DMD)
    if nawm:
        return m & p["nawm"] if p["nawm"] is not None else None
    return m & ~p["csf0"] & (p["dist_csf"] >= MIN_CSF_MM)
