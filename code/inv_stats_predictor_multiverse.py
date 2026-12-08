"""Do the two-stage predictor associations (WHO PS, GTV volume, tumour centrality) survive across slope definitions?
For each slope specification of the multiverse (SyN, primary filters), Spearman rho of the patient slope with
who_ps, log_gtv_ml, gtv_abs_midline_mm, age, hypofx. Output: results/investigations/stats/predictor_multiverse.csv"""
import importlib.util, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("isl", ROOT / "code" / "inv_stats_slopes.py")
isl = importlib.util.module_from_spec(spec); spec.loader.exec_module(isl)
f = pd.read_csv(OUT / "outcomes_patient_table.csv").set_index("id")
rows = []
for md, npd in itertools.product([10.0, 20.0], [False, True]):
    b = isl.load(min_dist=md, no_pd=npd)
    for stat, dist_, agg in itertools.product(["gamma=0.6", "gamma=1.0", "spearman", "partial_spearman"], ["exp15", "none", "bands"], ["count", "first"]):
        if stat == "spearman" and dist_ != "exp15":
            continue
        kw = dict(rank=stat) if "spearman" in stat else dict(gamma=float(stat.split("=")[1]))
        _, p = isl.patient_slopes(b, dist=dist_, agg=agg, **kw)
        r = {"min_dist": md, "excl_pd": npd, "stat": stat, "dist_adj": dist_, "agg": agg}
        for c in ("who_ps", "log_gtv_ml", "gtv_abs_midline_mm", "age", "hypofx_40_15", "contra_flair_z3_frac"):
            ok = pd.concat([p, f[c]], axis=1, join="inner").dropna()
            r[c] = spearmanr(ok.iloc[:, 0], ok[c])[0]; r[c + "_p"] = spearmanr(ok.iloc[:, 0], ok[c])[1]
        rows.append(r)
d = pd.DataFrame(rows); d.to_csv(OUT / "predictor_multiverse.csv", index=False)
for c in ("who_ps", "log_gtv_ml", "gtv_abs_midline_mm", "age", "hypofx_40_15", "contra_flair_z3_frac"):
    print(f"{c:22s} rho median {d[c].median():+.2f} range [{d[c].min():+.2f},{d[c].max():+.2f}]  frac p<0.05 {np.mean(d[c+'_p']<0.05):.2f}")
