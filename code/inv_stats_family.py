"""Multiplicity across the endpoint x tissue family of Table 2 (conventional slopes), with the paper's statistic and robust ones.
For the six SyN endpoint x tissue sets (ADC, FLAIR, log|J| x GM-like, WM-like): patient-level Wilcoxon p for
(a) the paper's WLS slope, (b) per-scan Spearman, (c) per-scan partial Spearman (distance-adjusted),
(d) equal-weight WLS slope; Holm and BH within each statistic.
Output: results/investigations/stats/family_multiplicity.csv"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("isl", ROOT / "code" / "inv_stats_slopes.py"); isl = importlib.util.module_from_spec(spec); spec.loader.exec_module(isl)

def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); h = np.empty(m)
    h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (m - np.arange(m)))); return h
def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); q = np.empty(m)
    q[o] = np.minimum(1, np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]); return q
rows = []
for outcome in ("adc", "flair", "logjac"):
    for tissue, tn in (((2,), "GM"), ((3,), "WM")):
        b = isl.load(outcome=outcome, tissue=tissue)
        for lab, kw in (("paper_wls", {}), ("spearman", dict(rank="spearman")), ("partial_spearman", dict(rank="partial_spearman")), ("wls_equal", dict(weight="equal"))):
            _, p = isl.patient_slopes(b, outcome=outcome, **kw)
            rows.append({"endpoint": f"{outcome} {tn}", "stat": lab, "n": len(p), "n_pos": int((p > 0).sum()), "wilcoxon_p": wilcoxon(p).pvalue})
d = pd.DataFrame(rows)
d["holm6"] = d.groupby("stat").wilcoxon_p.transform(holm); d["bh6"] = d.groupby("stat").wilcoxon_p.transform(bh)
d.to_csv(ROOT / "results/investigations/stats/family_multiplicity.csv", index=False)
print(d.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
