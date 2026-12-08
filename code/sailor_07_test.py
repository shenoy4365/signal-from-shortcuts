"""SAILOR step 7: the pre-registered confirmatory test, controls, power check and decision (SAILOR_PREREG.md).

Refuses to run unless QC has been frozen (sailor_06_qc.py --freeze). Writes to SAILOR_RES:
  scans.csv          per follow-up scan: rho (primary), rho_mirror, rho on <5 Gy voxels, f, n voxels
  patients.csv       per patient: T (primary), T_mirror, T_real5, T_placebo (mean over donors), sensitivity values
  summary.csv        patient-level tests for every pre-registered statistic
  power.csv          injected-signal power, k = 37 and 78 (1e-6 mm^2/s at 60 Gy)
  decision.txt       the pre-registered decision, with the numbers it rests on
Usage: python code/sailor_07_test.py [--power-boot 1000] [--allow-unfrozen (testing on mock data only)]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import sailor_lib as L  # noqa: E402


def rho_primary(p, brain_s, dmd, eq=None, dist=None, extra=None, nawm=False, adjust=True):
    m = L.parenchyma(p, brain_s, dmd, nawm=nawm)
    if m is None:
        return np.nan, 0
    if extra is not None:
        m = m & extra
    if m.sum() < L.MIN_VOX:
        return np.nan, int(m.sum())
    eq = p["eqd2"] if eq is None else eq
    dist = p["dist_tum"] if dist is None else dist
    if not adjust:
        return L.partial_spearman(dmd[m], eq[m]), int(m.sum())
    return L.semipartial_spearman(dmd[m], eq[m], np.exp(-dist[m] / 15.0)), int(m.sum())


def rho_mirror(p, brain_s, dmd):
    m = L.parenchyma(p, brain_s, dmd)
    M = p["mirror"]
    x = np.flatnonzero(m & (M >= 0))
    mx = M.ravel()[x]
    ok = m.ravel()[mx] & (p["eqd2"].ravel()[x] > p["eqd2"].ravel()[mx])
    x, mx = x[ok], mx[ok]
    if len(x) < L.MIN_VOX:
        return np.nan, len(x)
    d, e = dmd.ravel(), p["eqd2"].ravel()
    return L.partial_spearman(d[x] - d[mx], e[x] - e[mx]), len(x)


def inject(p, scans, k):
    s = np.clip(p["eqd2"] / 60.0, 0, None) ** 0.6
    return [(ses, f, b, dmd + k * f * s) for ses, f, b, dmd in scans]


def patient_stats(p, scans):
    r, rm, f = [], [], []
    for ses, fr, b, dmd in scans:
        r.append(rho_primary(p, b, dmd)[0])
        rm.append(rho_mirror(p, b, dmd)[0])
        f.append(fr)
    return L.weighted_T(r, f), L.weighted_T(rm, f)


def power(Ts, n_boot, seed=0):
    Ts = np.asarray([t for t in Ts if np.isfinite(t)])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_boot):
        x = rng.choice(Ts, len(Ts))
        hits += (L.signflip_p(x, n=5000, seed=int(rng.integers(1 << 30))) < 0.05) and x.mean() > 0
    return hits / n_boot


REVIEW = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power-boot", type=int, default=L.N_BOOT_POWER)
    ap.add_argument("--allow-unfrozen", action="store_true")
    a = ap.parse_args()
    frozen = L.RES / "qc_frozen.txt"
    if not frozen.exists() and not a.allow_unfrozen:
        raise SystemExit("QC is not frozen: run sailor_06_qc.py, review the montages, then sailor_06_qc.py --freeze")
    excl = set()
    if frozen.exists():
        q = pd.read_csv(frozen, comment="#")
        excl = {(r["sub"], r["ses"]) for _, r in q.iterrows()}
    global REVIEW
    qa = pd.read_csv(L.RES / "qc.csv")
    REVIEW = qa[qa.flag.fillna("").str.contains("review:")][["sub", "ses"]].values.tolist()
    pats = pd.read_csv(L.DER / "patients.csv").set_index("sub")
    subs = sorted(f.stem for f in (L.DER / "patients").glob("sub-*.npz"))
    P = {}
    for sub in subs:
        p = L.load_patient(sub)
        if p is None:
            continue
        p["scans"] = [x for x in p["scans"] if (sub, x[0]) not in excl and x[0] != ""]
        if p["scans"]:
            P[sub] = p
    print(f"{len(P)} patients, {sum(len(p['scans']) for p in P.values())} follow-up scans after QC")

    scan_rows, pat_rows = [], []
    for sub, p in P.items():
        r, rm, r5, f = [], [], [], []
        for ses, fr, b, dmd in p["scans"]:
            rho, n = rho_primary(p, b, dmd)
            rhom, nm = rho_mirror(p, b, dmd)
            rho5, n5 = rho_primary(p, b, dmd, extra=p["eqd2"] < L.PLACEBO_EQD2)
            r.append(rho), rm.append(rhom), r5.append(rho5), f.append(fr)
            scan_rows.append({"sub": sub, "ses": ses, "f": fr, "rho": rho, "n": n, "rho_mirror": rhom, "n_pairs": nm,
                              "rho_real5": rho5, "n5": n5})
        row = {"sub": sub, "n_fx": p["n_fx"], "presc": p["presc"], "n_scans": len(f), "T": L.weighted_T(r, f),
               "T_mirror": L.weighted_T(rm, f), "T_real5": L.weighted_T(r5, f)}
        # borrowed dose: every other patient's planned EQD2 and tumour distance, own EQD2 < 5 Gy
        tp = []
        for dsub, q in P.items():
            if dsub == sub or q["eqd2"].shape != p["eqd2"].shape:
                continue
            extra = (p["eqd2"] < L.PLACEBO_EQD2) & (q["dose"] < L.MAX_PRESC_FRAC * q["presc"]) & (q["dist_tum"] >= L.MIN_TUM_MM)
            rr = [rho_primary(p, b, dmd, eq=q["eqd2"], dist=q["dist_tum"], extra=extra)[0] for _, _, b, dmd in p["scans"]]
            tp.append(L.weighted_T(rr, f))
        row["T_placebo"] = float(np.nanmean(tp)) if np.isfinite(tp).any() else np.nan
        row["n_donors"] = int(np.isfinite(tp).sum())
        # secondary: dose accrual (slope of rho on f during RT, >= 2 scans with f < 1)
        fa, ra = np.asarray(f), np.asarray(r)
        d = (fa < 1) & np.isfinite(ra)
        row["accrual_slope"] = float(np.polyfit(fa[d], ra[d], 1)[0]) if d.sum() >= 2 and np.ptp(fa[d]) > 0 else np.nan
        # sensitivity: RT start +/- 7 days (weights change; scans with f = 0 drop), NAWM tissue
        for sh in (-7, 7):
            ps = L.load_patient(sub, shift_days=sh)
            ps["scans"] = [x for x in ps["scans"] if (sub, x[0]) not in excl]
            fr_s = {x[0]: x[1] for x in ps["scans"]}
            row[f"T_shift{sh:+d}"] = L.weighted_T([rr for (ses, *_), rr in zip(p["scans"], r) if ses in fr_s],
                                                  [fr_s[ses] for ses, *_ in p["scans"] if ses in fr_s])
        rn = [rho_primary(p, b, dmd, nawm=True)[0] for _, _, b, dmd in p["scans"]]
        row["T_nawm"] = L.weighted_T(rn, f)
        pa = L.load_patient(sub, roles=("followup", "followup_afterPD"))   # amendment 2 sensitivity
        pa["scans"] = [x for x in pa["scans"] if (sub, x[0]) not in excl]
        row["T_with_afterPD"] = L.weighted_T([rho_primary(pa, b, dmd)[0] for _, _, b, dmd in pa["scans"]], [x[1] for x in pa["scans"]])
        rev = set(map(tuple, REVIEW))                       # amendment 6: drop scans flagged for review but kept
        keep = [ses not in {x[1] for x in rev if x[0] == sub} for ses, *_ in p["scans"]]
        row["T_excl_review"] = L.weighted_T([x for x, k in zip(r, keep) if k], [x for x, k in zip(f, keep) if k]) if any(keep) else np.nan
        row["T_unadjusted"] = L.weighted_T([rho_primary(p, b, dmd, adjust=False)[0] for _, _, b, dmd in p["scans"]], f)
        pat_rows.append(row)
        print(f"  {sub}: T={row['T']:+.3f} mirror={row['T_mirror']:+.3f} placebo={row['T_placebo']:+.3f}")
    S, T = pd.DataFrame(scan_rows), pd.DataFrame(pat_rows)
    L.RES.mkdir(parents=True, exist_ok=True)
    S.to_csv(L.RES / "scans.csv", index=False)
    T.to_csv(L.RES / "patients.csv", index=False)

    g = T.n_fx.values
    T["real5_minus_placebo"] = T.T_real5 - T.T_placebo
    summ = [L.patient_summary(T[c].values, g, c) for c in
            ["T", "T_placebo", "T_real5", "real5_minus_placebo", "T_mirror", "accrual_slope", "T_shift-7", "T_shift+7", "T_nawm", "T_unadjusted", "T_with_afterPD", "T_excl_review"]]
    ex26 = T["sub"].ne("sub-26").values                     # amendment 1: sensitivity without the rescaled dose map
    summ.append(L.patient_summary(T["T"].values[ex26], g[ex26], "T_excl_sub26"))
    summ = pd.DataFrame(summ)
    summ.to_csv(L.RES / "summary.csv", index=False)
    print("\n" + summ.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    pw = []
    for k in L.INJECT_K:
        Tk, Tmk = zip(*[patient_stats(p, inject(p, p["scans"], k)) for p in P.values()])
        pw.append({"k": k, "power_primary": power(Tk, a.power_boot), "power_mirror": power(Tmk, a.power_boot, seed=1),
                   "mean_T_injected": float(np.nanmean(Tk)), "mean_Tmirror_injected": float(np.nanmean(Tmk))})
    pw = pd.DataFrame(pw)
    pw.to_csv(L.RES / "power.csv", index=False)
    print("\n" + pw.to_string(index=False))

    sm = summ.set_index("set")
    prim, plac, diff = sm.loc["T"], sm.loc["T_placebo"], sm.loc["real5_minus_placebo"]
    p37 = pw.set_index("k").loc[37.0]
    plac_pos = plac.signflip_p < 0.05 and plac["mean"] > 0     # a shortcut shows up as a POSITIVE placebo association
    if prim.signflip_p < 0.05 and prim["mean"] > 0 and not plac_pos and diff["mean"] > 0:
        verdict = "CONFIRMED"
    elif prim.signflip_p >= 0.05 and p37.power_primary >= 0.8:
        verdict = "NOT CONFIRMED (adequately powered: evidence against an effect of the CFB-GBM size)"
    else:
        verdict = "INCONCLUSIVE"
    mir = "counts toward the decision" if p37.power_mirror >= 0.8 else "descriptive only (power < 80% for k = 37)"
    txt = (f"Decision: {verdict}\n"
           f"primary: mean T = {prim['mean']:+.4f} (95% CI {prim.ci_lo:+.4f} to {prim.ci_hi:+.4f}), sign-flip p = {prim.signflip_p:.4g}, "
           f"{int(prim.n_positive)}/{int(prim.n_patients)} positive\n"
           f"borrowed dose: mean = {plac['mean']:+.4f}, p = {plac.signflip_p:.4g}; real (<5 Gy) minus borrowed = {diff['mean']:+.4f}\n"
           f"mirror: mean = {sm.loc['T_mirror','mean']:+.4f}, p = {sm.loc['T_mirror','signflip_p']:.4g}; {mir}\n"
           f"power (k = 37 / 78): primary {p37.power_primary:.2f} / {pw.set_index('k').loc[78.0].power_primary:.2f}, "
           f"mirror {p37.power_mirror:.2f} / {pw.set_index('k').loc[78.0].power_mirror:.2f}\n")
    (L.RES / "decision.txt").write_text(txt)
    print("\n" + txt)


if __name__ == "__main__":
    main()
