"""SAILOR step 9: post hoc checks requested by the internal audit (labelled post hoc; the decision is unchanged).

1. Protocol-literal borrowed-dose control. The frozen sailor_07 code also required donor voxels to be < 85% of the
   donor's prescription and >= 10 mm from the donor's tumour (as in the CFB-GBM control); the protocol text names only
   own planned EQD2 < 5 Gy. Recomputed here with own EQD2 < 5 Gy only, so the real and borrowed statistics use the
   same voxels.
2. sub-14 with 30 fractions. Its resampled prescription (57.0 Gy) fell just outside the 5% band around 60 Gy, so the
   code assigned 33 fractions; the inventory and Amendment 1 say 30.
3. Power under other time courses of the effect (k = 37 and 78, x 1e-6 mm^2/s at 60 Gy): proportional to delivered
   fraction (pre-registered), constant from baseline, present only after the end of RT (day >= 42), present only
   from day 70.
4. Follow-up timing.
Output: SAILOR_RES/posthoc.csv, posthoc_power.csv, posthoc_timing.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402
from sailor_07_test import patient_stats, power, rho_primary  # noqa: E402


def main():
    q = pd.read_csv(L.RES / "qc_frozen.txt", comment="#")
    excl = {(r["sub"], r["ses"]) for _, r in q.iterrows()}
    sess = pd.read_csv(L.DER / "sessions.csv").set_index(["sub", "ses"])
    P = {}
    for f in sorted((L.DER / "patients").glob("sub-*.npz")):
        p = L.load_patient(f.stem)
        if p is None:
            continue
        p["scans"] = [x for x in p["scans"] if (f.stem, x[0]) not in excl and x[0] != ""]
        if p["scans"]:
            P[f.stem] = p
    rows = []
    for sub, p in P.items():
        f = [x[1] for x in p["scans"]]
        low = p["eqd2"] < L.PLACEBO_EQD2
        r5 = [rho_primary(p, b, dmd, extra=low)[0] for _, _, b, dmd in p["scans"]]
        tp = []
        for dsub, d in P.items():
            if dsub == sub or d["eqd2"].shape != p["eqd2"].shape:
                continue
            rr = [rho_primary(p, b, dmd, eq=d["eqd2"], dist=d["dist_tum"], extra=low)[0] for _, _, b, dmd in p["scans"]]
            tp.append(L.weighted_T(rr, f))
        row = {"sub": sub, "n_fx": p["n_fx"], "T_real5": L.weighted_T(r5, f), "T_placebo_literal": float(np.nanmean(tp))}
        if sub == "sub-14":
            p30 = L.load_patient(sub, n_fx=30)
            p30["scans"] = [x for x in p30["scans"] if (sub, x[0]) not in excl]
            row["T_n30"] = L.weighted_T([rho_primary(p30, b, dmd)[0] for _, _, b, dmd in p30["scans"]],
                                        [x[1] for x in p30["scans"]])
        rows.append(row)
    T = pd.DataFrame(rows)
    T["real5_minus_placebo_literal"] = T.T_real5 - T.T_placebo_literal
    g = T.n_fx.values
    summ = [L.patient_summary(T[c].values, g, c) for c in ["T_placebo_literal", "real5_minus_placebo_literal"]]
    prim = pd.read_csv(L.RES / "patients.csv").set_index("sub")["T"]
    t30 = prim.copy()
    t30["sub-14"] = T.set_index("sub").loc["sub-14", "T_n30"]
    summ.append(L.patient_summary(t30.values, np.full(len(t30), 30), "T_sub14_n30"))
    pd.DataFrame(summ).to_csv(L.RES / "posthoc.csv", index=False)
    print(pd.DataFrame(summ).to_string(index=False))

    # timing and power under other time courses
    day = {(sub, x[0]): float(sess.loc[(sub, x[0]), "days_since_base"]) for sub, p in P.items() for x in p["scans"]}
    dd = np.array(list(day.values()))
    txt = (f"follow-up days since baseline: median {np.median(dd):.0f}, max {dd.max():.0f}; scans after day 42: "
           f"{(dd >= 42).sum()} in {len({k[0] for k, v in day.items() if v >= 42})} patients; after day 70: "
           f"{(dd >= 70).sum()} in {len({k[0] for k, v in day.items() if v >= 70})} patients; total {len(dd)}\n")
    (L.RES / "posthoc_timing.txt").write_text(txt)
    print(txt)
    shapes = {"delivered_fraction": lambda sub, ses, f: f, "constant": lambda sub, ses, f: 1.0,
              "after_rt_end": lambda sub, ses, f: float(day[(sub, ses)] >= 42),
              "from_day70": lambda sub, ses, f: float(day[(sub, ses)] >= 70)}
    pw = []
    for name, gfun in shapes.items():
        for k in L.INJECT_K:
            Tk, Tm = [], []
            for sub, p in P.items():
                s = np.clip(p["eqd2"] / 60.0, 0, None) ** 0.6
                sc = [(ses, f, b, dmd + k * gfun(sub, ses, f) * s) for ses, f, b, dmd in p["scans"]]
                a, m = patient_stats(p, sc)
                Tk.append(a), Tm.append(m)
            pw.append({"time_course": name, "k": k, "power_primary": power(Tk, 1000), "power_mirror": power(Tm, 1000, seed=1),
                       "mean_T": float(np.nanmean(Tk)), "mean_Tmirror": float(np.nanmean(Tm))})
            print(pw[-1], flush=True)
    pd.DataFrame(pw).to_csv(L.RES / "posthoc_power.csv", index=False)


if __name__ == "__main__":
    main()
