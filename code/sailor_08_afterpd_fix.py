"""SAILOR step 8 (post-run correction, labelled as such): the Amendment-2 sensitivity analysis on all 22 patients.

sailor_07_test.py computed T_with_afterPD only for the 19 patients with at least one pre-progression follow-up, so the
3 patients whose only follow-ups are at or after a progression label were left out, although Amendment 2 specifies
22 patients. This script recomputes that sensitivity analysis exactly as sailor_07 does (same statistic, weights,
QC exclusions and test), over every patient with any follow-up. It does not change the primary analysis or the decision.
Output: SAILOR_RES/afterpd_22.csv (patient values) and SAILOR_RES/afterpd_22_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402
from sailor_07_test import rho_primary  # noqa: E402


def main():
    q = pd.read_csv(L.RES / "qc_frozen.txt", comment="#")
    excl = {(r["sub"], r["ses"]) for _, r in q.iterrows()}
    rows = []
    for f in sorted((L.DER / "patients").glob("sub-*.npz")):
        pa = L.load_patient(f.stem, roles=("followup", "followup_afterPD"))
        if pa is None:
            continue
        pa["scans"] = [x for x in pa["scans"] if (f.stem, x[0]) not in excl and x[0] != ""]
        if not pa["scans"]:
            continue
        r = [rho_primary(pa, b, dmd)[0] for _, _, b, dmd in pa["scans"]]
        rows.append({"sub": f.stem, "n_fx": pa["n_fx"], "n_scans": len(r), "T": L.weighted_T(r, [x[1] for x in pa["scans"]])})
    T = pd.DataFrame(rows)
    T.to_csv(L.RES / "afterpd_22.csv", index=False)
    s = pd.DataFrame([L.patient_summary(T["T"].values, T.n_fx.values, "T_with_afterPD_all")])
    s.to_csv(L.RES / "afterpd_22_summary.csv", index=False)
    print(f"{len(T)} patients, {T.n_scans.sum()} scans")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
