"""SAILOR step 3: inventory and session selection (metadata only; no outcome data are read).

For every raw session: days since the first session (exact intervals from the curation code), the matching MNI
session (raw-mni-link.tsv), treatment status and RANO label (if provided), and which inputs exist. Then applies the
pre-registered baseline / follow-up rules (SAILOR_PREREG.md, "Sessions and timing").

Outputs (SAILOR_DER): sessions.csv, patients.csv, inventory_report.txt (also printed).
"""
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402

rep = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    rep.append(s)


def raw_mni_link():
    """{(sub, raw_ses): mni_ses}. Column names are undocumented: detect them, else assume identity."""
    p = L.MNI / "raw-mni-link.tsv"
    if not p.exists():
        say("raw-mni-link.tsv not found: assuming MNI session = raw session")
        return None
    t = pd.read_csv(p, sep="\t", dtype=str)
    say("raw-mni-link.tsv columns:", list(t.columns), "| first rows:\n" + t.head(4).to_string(index=False))
    cols = {c.lower(): c for c in t.columns}
    sub = next((cols[c] for c in cols if "sub" in c), None)
    rc = next((cols[c] for c in cols if "raw" in c or "src" in c or "source" in c), None)
    mc = next((cols[c] for c in cols if "mni" in c), None)
    if not (sub and rc and mc):
        say("  could not identify columns: edit raw_mni_link() before continuing")
        return None
    norm = lambda s, pre: s if str(s).startswith(pre) else f"{pre}{int(float(s)):02d}"
    return {(norm(r[sub], "sub-"), norm(r[rc], "ses-")): norm(r[mc], "ses-")
            for _, r in t.iterrows() if pd.notna(r[rc]) and pd.notna(r[mc]) and str(r[mc]).strip().lower() not in ("", "-", "na", "no", "none")}


def status_of(label):
    if label is None:
        return "missing"
    s = label.lower()
    if "crt" in s or "radio" in s or s.startswith("rt"):
        return "CRT"
    if "tmz" in s or "temo" in s:
        return "TMZ"
    if s in ("no", "none", "pre", "0"):
        return "no"
    return "unknown"


def main():
    L.DER.mkdir(parents=True, exist_ok=True)
    iv = L.intervals_from_code(L.META / "add-intervals-days.sh")
    link = raw_mni_link()
    rows = []
    mni_names = set()
    for sd in sorted(L.RAW.glob("sub-*")):
        sub = sd.name
        days = np.concatenate([[0], np.cumsum(iv.get(sub, []))])
        sess = sorted(p.name for p in sd.glob("ses-*"))
        for i, ses in enumerate(sess):
            dwi = sorted((sd / ses / "dwi").glob("*acq-dti*_dwi.nii.gz"))
            bval = dwi[0].with_name(dwi[0].name.replace(".nii.gz", ".bval")) if dwi else None
            t1 = sorted((sd / ses / "anat").glob("*_T1w.nii.gz"))
            ms = link.get((sub, ses)) if link is not None else ses
            md = L.MNI / sub / ms if ms else None
            names = L.nii_files(md) if md is not None else []
            mni_names.update(names)
            lab = L.read_text_label(md / "treatment.txt") if md is not None and (md / "treatment.txt").exists() else None
            rano_f = [p for p in (md.glob("*") if md is not None and md.is_dir() else []) if re.search("rano", p.name, re.I)]
            rano = L.read_text_label(rano_f[0]) if rano_f else None
            rows.append({"sub": sub, "ses": ses, "idx": i, "day": float(days[i]) if i < len(days) else np.nan,
                         "mni_ses": ms, "treat_label": lab, "status": status_of(lab), "rano": rano,
                         "dti": str(dwi[0]) if dwi else "", "has_bval": bool(bval and bval.exists()),
                         "t1": str(t1[0]) if t1 else "",
                         "mni_t1": ";".join(L.match(names, "t1")), "mni_brain": ";".join(L.match(names, "brain")),
                         "mni_tumour": ";".join(L.match(names, "tumour")), "mni_nawm": ";".join(L.match(names, "nawm"))})
    s = pd.DataFrame(rows)
    say(f"\n{s['sub'].nunique()} patients, {len(s)} raw sessions; with DTI+bval {int((s.dti.ne('') & s.has_bval).sum())}; "
        f"with T1 {int(s.t1.ne('').sum())}; with an MNI session {int(s.mni_ses.notna().sum())}")
    say("treatment labels seen:", s.treat_label.value_counts(dropna=False).to_dict())
    say("RANO labels seen:", s.rano.value_counts(dropna=False).to_dict())
    say("\ndistinct MNI image names (sub/ses stripped):")
    for n in sorted({re.sub(r"sub-\d+_?|ses-\d+_?", "", x) for x in mni_names}):
        say("   ", n)
    say("pattern matches (first session):", s.iloc[0][["mni_t1", "mni_brain", "mni_tumour", "mni_nawm"]].to_dict())

    # patients: dose map
    prow = []
    for sub in sorted(s["sub"].unique()):
        cand = [p for p in (L.MNI / sub).glob("*") if re.search(r"dose", p.name, re.I) and ".nii" in p.name]
        if not cand:
            prow.append({"sub": sub, "dose": ""})
            continue
        d = nib.load(str(cand[0])).get_fdata(dtype=np.float32)
        pr = L.prescription(d)
        prow.append({"sub": sub, "dose": str(cand[0]), "dose_max": float(d.max()), "presc": pr, "n_fx": L.n_fractions(pr)})
    P = pd.DataFrame(prow)
    say(f"\ndose maps: {int(P.dose.ne('').sum())}/{len(P)}")
    if "presc" in P:
        say("prescriptions (Gy):", P.presc.round(1).value_counts().to_dict(), "| n_fx:", P.n_fx.value_counts().to_dict())

    # pre-registered selection
    s["role"] = ""
    s["days_since_base"] = np.nan
    ok = s.dti.ne("") & s.has_bval & s.mni_ses.notna()        # registration target is the session's MNI T1
    for sub, g in s.groupby("sub"):
        g = g.sort_values("idx")
        crt = g[g.status == "CRT"]
        if len(crt):
            dc = crt.day.min()
            pre = g[ok[g.index] & (g.idx >= 1) & (g.day < dc) & (g.day >= dc - 21)]
            first_crt = crt.index[0]
            if len(pre):
                base, rule = pre.index[-1], "latest DTI within 21 d before first CRT"
            elif ok[first_crt] and s.loc[first_crt, "idx"] >= 1:
                base, rule = first_crt, "first CRT session (week 0 labelled CRT)"
            else:
                base, rule = None, "none"
        else:
            post = g[ok[g.index] & (g.idx >= 2)]
            base = post.index[0] if len(post) else None
            rule = "fallback: first DTI from session 3"
        if base is None:
            continue
        s.loc[base, "role"] = "baseline"
        s.loc[g.index, "base_rule"] = rule
        d0 = s.loc[base, "day"]
        for i in g.index:
            ds = s.loc[i, "day"] - d0
            s.loc[i, "days_since_base"] = ds
            if i != base and ok[i] and 0 < ds <= L.MAX_WEEKS * 7:
                s.loc[i, "role"] = "followup"
        rr = g.rano.fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        pd_idx = g[rr.isin(L.RANO_PD_CODES) | rr.str.contains(r"\bPD\b|progress", case=False, regex=True)].idx
        if len(pd_idx):
            s.loc[g.index[(g.idx >= pd_idx.min()) & (s.loc[g.index, "role"] == "followup")], "role"] = "followup_afterPD"
    has_dose = set(P[P.dose.ne("")]["sub"])
    s.loc[~s["sub"].isin(has_dose) & s.role.ne(""), "role"] = s.role + "_nodose"
    nb = s[s.role == "followup"].groupby("sub").size()
    elig = sorted(set(nb.index) & has_dose & set(s[s.role == "baseline"]["sub"]))
    say(f"\neligible patients (dose map + baseline + >=1 follow-up): {len(elig)}; follow-up scans: "
        f"{int(s[s['sub'].isin(elig) & (s.role == 'followup')].shape[0])}")
    say("baseline rule used:", s.drop_duplicates("sub").base_rule.value_counts().to_dict())
    say("follow-up timing (days since baseline):",
        s[s.role == "followup"].days_since_base.describe().round(0).to_dict())
    s["eligible"] = s["sub"].isin(elig)
    nb_any = s[s.role.isin(["followup", "followup_afterPD"])].groupby("sub").size()
    elig_any = sorted(set(nb_any.index) & has_dose & set(s[s.role == "baseline"]["sub"]))
    s["eligible_any"] = s["sub"].isin(elig_any)             # also processed: sensitivity without the PD exclusion
    say(f"follow-ups at or after a RANO PD label (sensitivity only): {int((s.role == 'followup_afterPD').sum())}; "
        f"patients incl. those: {len(elig_any)}")
    s.to_csv(L.DER / "sessions.csv", index=False)
    P.to_csv(L.DER / "patients.csv", index=False)
    (L.DER / "inventory_report.txt").write_text("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
