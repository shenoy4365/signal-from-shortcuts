"""Cross-validation designs for the kinetics investigation.

paper_cv(b, y, specs)      : the paper's design (07_model_comparison.py): 5-fold patient-grouped CV,
                             held-out patients get z ~ N(0,1), per-scan offsets re-estimated.
next_scan_cv(b, y, specs)  : 'predict the other scan of a known patient'. Only patients with two
                             follow-ups are test patients (5 folds). For each fold and direction
                             (forward: hold out fu2, keep fu1; backward: hold out fu1, keep fu2), the
                             model is fitted on all data except the held-out scans, and the held-out
                             scan is predicted with that patient's posterior z_i (estimated from the
                             other scan) and K(t) at the held-out time. This is where a time course
                             should matter: the patient's amplitude is known up to noise, so the
                             remaining error is the change of amplitude between the two times.
specs: list of dicts {name, ktype, amp, [gamma_fixed]}; 'pop' in name -> use z ~ N(0,1) instead.
Returns per-fold rows with sse, sse0 (no-dose), lppd.
"""
import numpy as np
import pandas as pd

import inv_kinetics_common as C


def _fit_predict(tr, te, y_tr, y_te, spec, scale, seed, warmup, samples, personal):
    kw = C.arrays(tr)
    mk = {k: spec[k] for k in ("ktype", "amp", "gamma_fixed", "scan_re") if k in spec}
    m = C.fit(kw, y_tr, scale, seed=seed, warmup=warmup, samples=samples, **mk)
    s = C.samples(m)
    z_te = None
    if personal:
        # map each test patient to its training index
        tr_idx = dict(zip(tr.id, tr.pid_idx))
        te_ids = te.drop_duplicates("pid_idx").sort_values("pid_idx").id.values
        z_te = s["z"][:, [tr_idx[i] for i in te_ids]]
    mus, sds, nus = C.predict_draws(s, te, spec["ktype"], spec.get("amp", "lognormal"), z_te=z_te,
                                    rng=np.random.default_rng(seed), gamma_fixed=spec.get("gamma_fixed"))
    return C.score(te, y_te, mus, sds, nus), s


def paper_cv(b, y, specs, folds=5, seed=0, warmup=500, samples=500):
    b = b.copy()
    b["_y"] = y
    scale = float(np.nanstd(y))
    pids = np.array(sorted(b.id.unique()))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(pids), np.arange(len(pids)) % folds))
    b["fold"] = b.id.map(fold_of)
    rows = []
    for f in range(folds):
        tr, te = C.reindex(b[b.fold != f]), C.reindex(b[b.fold == f])
        for sp in specs:
            sc, _ = _fit_predict(tr, te, tr._y.values, te._y.values, sp, scale, seed * 100 + f, warmup, samples, False)
            rows.append({"design": "paper", "fold": f, "model": sp["name"], **sc})
    return pd.DataFrame(rows)


def next_scan_cv(b, y, specs, folds=5, seed=0, warmup=500, samples=500, directions=("forward", "backward")):
    b = b.copy()
    b["_y"] = y
    scale = float(np.nanstd(y))
    nsc = b.groupby("id").scan.nunique()
    pair_ids = np.array(sorted(nsc[nsc == 2].index))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(pair_ids), np.arange(len(pair_ids)) % folds))
    rows = []
    for d in directions:
        hold_tp = "t2" if d == "forward" else "t1"
        for f in range(folds):
            test_ids = [i for i, ff in fold_of.items() if ff == f]
            is_te = b.id.isin(test_ids) & (b.tp == hold_tp)
            tr, te = C.reindex(b[~is_te]), b[is_te].copy()
            # test pid_idx must be consistent for z mapping: index test patients 0..n-1
            te = te.reset_index(drop=True)
            te["pid_idx"] = pd.factorize(te.id)[0]
            te["scan_idx"] = pd.factorize(te.scan)[0]
            for sp in specs:
                personal = "pop" not in sp["name"]
                sc, _ = _fit_predict(tr, te, tr._y.values, te._y.values, sp, scale, seed * 100 + f, warmup, samples, personal)
                rows.append({"design": f"next_{d}", "fold": f, "model": sp["name"], **sc})
    return pd.DataFrame(rows)


def summarise(r):
    """Pool folds: R2_within = 1 - sum(sse)/sum(sse0); lppd summed. Per design and model."""
    g = r.groupby(["design", "model"]).agg(sse=("sse", "sum"), sse0=("sse0", "sum"), lppd=("lppd", "sum")).reset_index()
    g["r2_within"] = 1 - g.sse / g.sse0
    return g
