"""Is the between-patient variation in the dose slope explained by dose-geometry confounding?

Per patient (primary analysed voxels: SyN, GM-like at t0, >=10 mm from GTV, <85% prescription), compute
  rho_dose_csf : Spearman correlation of EQD2 with distance to baseline CSF (negative = high-dose voxels sit
                 closer to CSF, where post-RT ventricular/sulcal enlargement leaks CSF into the voxel)
  rho_dose_logjac : Spearman of EQD2 with log|J| (local shrinkage co-located with dose)
  frac_near_csf_hi : fraction of >=30 Gy EQD2 voxels within 4 mm of CSF
and the patient slope recomputed on voxels >= 6 mm from CSF (data/derived_syn/bins_csf6.parquet).
Then: do the baseline predictors of the slope (GTV volume, midline distance, PS) act through these?
Output: results/investigations/stats/confound_patient.csv, confound_summary.json
"""
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("isl", ROOT / "code" / "inv_stats_slopes.py")
isl = importlib.util.module_from_spec(spec); spec.loader.exec_module(isl)

f = pd.read_csv(OUT / "outcomes_patient_table.csv")
rows = []
for pid in f.id:
    v = pd.read_parquet(ROOT / "data" / "derived_syn" / "voxels" / f"{pid:03d}.parquet")
    v = v[(v.tissue0 == 2) & (v.dist_gtv >= 10) & v.adc.notna()]
    sc = pd.read_csv(ROOT / "data" / "derived_syn" / "scans.csv")
    presc = sc[sc.id == pid].dose_presc.iloc[0]
    v = v[v.dose < 0.85 * presc]
    v0 = v[v.tp == v.tp.iloc[0]]
    hi = v0[v0.eqd2 >= 30]
    rows.append({"id": pid, "rho_dose_csf": spearmanr(v0.eqd2, v0.dist_csf)[0],
                 "rho_dose_logjac": spearmanr(v.eqd2, v.logjac)[0] if v.logjac.notna().any() else np.nan,
                 "frac_near_csf_hi": float((hi.dist_csf <= 4).mean()) if len(hi) else np.nan,
                 "frac_near_csf_all": float((v0.dist_csf <= 4).mean())})
c = pd.DataFrame(rows)
b6 = pd.read_parquet(ROOT / "data" / "derived_syn" / "bins_csf6.parquet")
b6 = b6[(b6.tissue0 == 2) & (b6.dist_gtv_mean >= 10) & (b6.adc_count >= 30) & (b6.dose_mean < 0.85 * b6.dose_presc)].copy()
b6["eqd2"] = b6.dose_mean * (b6.dose_mean / b6.n_fx + 2) / 4
_, s6 = isl.patient_slopes(b6)
c["slope_csf6"] = c.id.map(s6)
f = f.merge(c, on="id")
f.to_csv(OUT / "confound_patient.csv", index=False)
res = {"slope_csf6_test": isl.tests(f.slope_csf6.dropna().values)}
res["spearman_with_slope"] = {k: list(spearmanr(f[k], f.slope, nan_policy="omit")) for k in
                              ("rho_dose_csf", "rho_dose_logjac", "frac_near_csf_hi", "frac_near_csf_all")}
res["spearman_geometry_vs_predictors"] = {k: {p: round(spearmanr(f[k], f[p], nan_policy="omit")[0], 3) for p in
                                              ("log_gtv_ml", "gtv_abs_midline_mm", "who_ps")} for k in ("rho_dose_csf", "rho_dose_logjac", "frac_near_csf_hi")}
res["predictors_vs_slope_csf6"] = {p: list(spearmanr(f[p], f.slope_csf6, nan_policy="omit")) for p in ("log_gtv_ml", "gtv_abs_midline_mm", "who_ps", "hypofx_40_15", "age")}
# rank-based regression: do predictors survive adjustment for geometry?
d = f.copy()
for k in ("slope", "slope_ancova", "slope_csf6", "log_gtv_ml", "gtv_abs_midline_mm", "who_ps", "rho_dose_csf", "rho_dose_logjac", "frac_near_csf_hi", "age", "hypofx_40_15"):
    d["r_" + k] = d[k].rank() / len(d)
for y in ("r_slope", "r_slope_ancova", "r_slope_csf6"):
    for form in ("{y} ~ r_log_gtv_ml + r_gtv_abs_midline_mm + r_who_ps",
                 "{y} ~ r_log_gtv_ml + r_gtv_abs_midline_mm + r_who_ps + r_rho_dose_csf + r_rho_dose_logjac + r_frac_near_csf_hi",
                 "{y} ~ r_log_gtv_ml + r_gtv_abs_midline_mm + r_who_ps + r_age + r_hypofx_40_15"):
        m = smf.ols(form.format(y=y), data=d).fit(cov_type="HC3")
        res[form.format(y=y)] = {k: [round(m.params[k], 3), round(m.pvalues[k], 4)] for k in m.params.index if k != "Intercept"}
json.dump(res, open(OUT / "confound_summary.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
