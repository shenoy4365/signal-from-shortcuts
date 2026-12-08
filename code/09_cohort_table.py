"""Cohort characteristics (Table 1 of the paper) from the CFB-GBM metadata and derived tables.

Columns: all dose-map patients / patients with >= 1 analysable follow-up / ADC sub-cohort.
Output: results/paper/table1_cohort.csv and table1_cohort.tex
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "cfb_gbm_metadata"
DER = ROOT / "data" / "derived"
OUT = ROOT / "results" / "paper"


def tsv(name):
    return pd.DataFrame(list(csv.DictReader(open(META / name), delimiter="\t")))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clin = tsv("CFB-GBM_clinical_data_v03_20260619.tsv")
    tx = tsv("CFB-GBM_treatment_data_v02_20260129.tsv")
    d = clin.merge(tx, on="id_patient")
    d["id"] = d.id_patient.astype(int)
    dose_ids = sorted(int(p.stem) for p in (ROOT / "data" / "cfb_gbm_2mm").glob("*.npz"))
    d = d[d.id.isin(dose_ids)].copy()
    for c in ("age_at_t0 (years)", "who_performance_status", "survival (weeks)", "dose (Gy)", "fractions_number",
              "delay_t0_to_radiotherapy (weeks)"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    s = pd.read_csv(DER / "scans.csv")
    b = pd.read_parquet(DER / "bins.parquet")
    fu_ids = set(s.id)
    adc_ids = set(b[(b.adc_count >= 30) & b.tissue0.isin([2]) & (b.dose_mean < 0.85 * b.dose_presc)
                    & (b.dist_gtv_mean >= 10)].id)
    cohorts = {"All with dose map": d, "≥1 analysable follow-up": d[d.id.isin(fu_ids)],
               "ADC sub-cohort": d[d.id.isin(adc_ids)]}

    def arm(r):
        if r["fractions_number"] == 30 and abs(r["dose (Gy)"] - 60) < 0.5:
            return "60 Gy / 30 fx"
        if r["fractions_number"] == 15 and abs(r["dose (Gy)"] - 40.05) < 0.5:
            return "40.05 Gy / 15 fx"
        return "other"

    rows = []
    for name, g in cohorts.items():
        g = g.copy()
        g["arm"] = g.apply(arm, axis=1)
        ss = s[s.id.isin(g.id)]
        if name == "ADC sub-cohort":
            ss = ss[ss.has_adc]
        q = lambda x: f"{np.nanmedian(x):.0f} ({np.nanpercentile(x, 25):.0f}–{np.nanpercentile(x, 75):.0f})"
        rows.append({
            "cohort": name, "patients": len(g),
            "age, median (IQR)": q(g["age_at_t0 (years)"]),
            "female, n (%)": f"{(g.gender == 'F').sum()} ({100 * (g.gender == 'F').mean():.0f}%)",
            "WHO PS 0–1, n (%)": f"{(g.who_performance_status <= 1).sum()} ({100 * (g.who_performance_status <= 1).mean():.0f}%)",
            "60 Gy/30 fx": int((g.arm == "60 Gy / 30 fx").sum()),
            "40.05 Gy/15 fx": int((g.arm == "40.05 Gy / 15 fx").sum()),
            "other schedule": int((g.arm == "other").sum()),
            "survival, weeks, median (IQR)": q(g["survival (weeks)"]),
            "follow-up scans analyzed": len(ss) if len(ss) else "",
            "weeks from RT end to scan, median (IQR)": q(ss.weeks_since_rt_end) if len(ss) else "",
            "scanner change at follow-up, n scans": int(ss.scanner_change.sum()) if len(ss) else "",
        })
    t = pd.DataFrame(rows).set_index("cohort").T
    t.to_csv(OUT / "table1_cohort.csv")
    with open(OUT / "table1_cohort.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * t.shape[1] + "}\n\\toprule\n")
        f.write(" & " + " & ".join(t.columns) + " \\\\\n\\midrule\n")
        for k, r in t.iterrows():
            f.write(k.replace("%", "\\%").replace("≥", "$\\geq$") + " & "
                    + " & ".join(str(v).replace("%", "\\%").replace("–", "--") for v in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(t.to_string())


if __name__ == "__main__":
    main()
