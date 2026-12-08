"""SAILOR step 6: scan quality control, decided without looking at any dose correlation.

Pre-registered scan QC (SAILOR_PREREG.md): median parenchymal MD (dose criterion not applied here, to stay blind)
in [600, 1100] x 1e-6 mm^2/s; normalised mutual information of registered b0 vs MNI T1 within 3 median absolute
deviations (x 1.4826) below the cohort median; >= 500 voxels. Writes SAILOR_RES/qc.csv and a montage per patient for visual
review (SAILOR_RES/qc_png/).

  python code/sailor_06_qc.py            # compute QC and montages, print the exclusion list
  python code/sailor_06_qc.py --freeze   # after reviewing the montages: freeze QC; sailor_07 refuses to run without it
Flags starting "review:" (low registration NMI) are candidates only: list the scans that look misaligned in the
montages in SAILOR_RES/qc_manual_exclude.csv (columns sub,ses) before freezing. Other flags exclude automatically.
"""
import argparse
import hashlib
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402


def montage(p, out):
    k = p["md0"].shape[2] // 2
    n = 1 + len(p["scans"])
    fig, ax = plt.subplots(1, n, figsize=(2.2 * n, 2.6))
    ax = np.atleast_1d(ax)
    ax[0].imshow(np.rot90(p["md0"][:, :, k]), cmap="gray", vmin=0, vmax=2500)
    ax[0].contour(np.rot90(p["tumour"][:, :, k]), [0.5], colors="r", linewidths=0.6)
    ax[0].set_title("baseline MD", fontsize=7)
    edge = np.rot90(p["csf0"][:, :, k])          # baseline CSF outline on every panel: misalignment shows as a shift
    ax[0].contour(edge, [0.5], colors="c", linewidths=0.4)
    for a, (s, f, _, dmd) in zip(ax[1:], p["scans"]):
        a.imshow(np.rot90(p["md0"][:, :, k] + dmd[:, :, k]), cmap="gray", vmin=0, vmax=2500)
        a.contour(edge, [0.5], colors="c", linewidths=0.4)
        a.set_title(f"{s} f={f:.2f}", fontsize=7)
    for a in ax:
        a.axis("off")
    fig.suptitle(p["sub"], fontsize=8)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    (L.RES / "qc_png").mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(L.DER / "registration_qc.csv")
    rows = []
    for f in sorted((L.DER / "patients").glob("sub-*.npz")):
        p = L.load_patient(f.stem)
        if p is None:
            rows.append({"sub": f.stem, "ses": "", "flag": "no baseline MD"})
            continue
        montage(p, L.RES / "qc_png" / f"{p['sub']}.png")
        for s, fr, brain_s, dmd in p["scans"]:
            m = p["brain0"] & brain_s & ~p["csf0"] & (p["dist_csf"] >= L.MIN_CSF_MM) & (p["dist_tum"] >= L.MIN_TUM_MM)
            rows.append({"sub": p["sub"], "ses": s, "f": fr, "n_vox": int(m.sum()),
                         "median_md_scan": float(np.median((p["md0"] + dmd)[m])) if m.any() else np.nan,
                         "median_md_base": float(np.median(p["md0"][m])) if m.any() else np.nan})
    q = pd.DataFrame(rows).merge(reg[["sub", "ses", "nmi_b0_t1"]], on=["sub", "ses"], how="left")
    base_nmi = reg[reg.role == "baseline"][["sub", "nmi_b0_t1"]].rename(columns={"nmi_b0_t1": "nmi_base"})
    q = q.merge(base_nmi, on="sub", how="left")
    allv = pd.concat([reg.nmi_b0_t1]).dropna()
    med, mad = allv.median(), (allv - allv.median()).abs().median()
    lo, hi = L.SCAN_MED_MD

    def flag(r):
        out = []
        if "flag" in r and isinstance(r.get("flag"), str):
            return r["flag"]
        if not lo <= r.median_md_scan <= hi:
            out.append("median MD (scan)")
        if not lo <= r.median_md_base <= hi:
            out.append("median MD (baseline)")
        for c in ("nmi_b0_t1", "nmi_base"):
            if np.isfinite(r[c]) and r[c] < med - 3 * 1.4826 * mad:      # one-sided: only poor alignment
                out.append(f"review: low NMI {c}")
        if r.n_vox < L.MIN_VOX:
            out.append("too few voxels")
        return "; ".join(out)
    q["flag"] = q.apply(flag, axis=1)
    q.to_csv(L.RES / "qc.csv", index=False)
    ex = q[q.flag.ne("")]
    print(f"{q['sub'].nunique()} patients, {len(q)} follow-up scans; flagged {len(ex)}:")
    print(ex[["sub", "ses", "flag"]].to_string(index=False) if len(ex) else "  none")
    print(f"montages: {L.RES / 'qc_png'}")
    if a.freeze:
        # objective flags exclude automatically; "review:" flags only if listed in qc_manual_exclude.csv (sub,ses),
        # written by the person who reviewed the montages
        man = L.RES / "qc_manual_exclude.csv"
        mx = set(map(tuple, pd.read_csv(man)[["sub", "ses"]].values)) if man.exists() else set()
        objective = ex.flag.str.split("; ").apply(lambda fl: any(not x.startswith("review:") for x in fl))
        ex = ex[objective | ex.apply(lambda r: (r["sub"], r["ses"]) in mx, axis=1)]
        txt = ex[["sub", "ses", "flag"]].to_csv(index=False)
        h = hashlib.sha256(txt.encode()).hexdigest()
        (L.RES / "qc_frozen.txt").write_text(f"# QC frozen {date.today()} sha256={h}\n" + txt)
        print(f"QC frozen -> {L.RES / 'qc_frozen.txt'}")


if __name__ == "__main__":
    main()
