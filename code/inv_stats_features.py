"""Baseline (pre-RT) patient features for the sensitivity analysis, computed from existing 2 mm data.

For every patient in the primary ADC GM-like SyN design (60 patients) we compute
  clinical: age, female, who_ps, hypofx_40_15, bmi, delay_to_rt_wk
  tumour  : gtv_ml_t0, gtv laterality (side of GTV centroid vs brain centroid, binary), |offset from
            midline| (mm), superior-inferior and anterior-posterior centroid (mm, brain-centred),
            dist_gtv_ventricle_mm (min distance GTV -> deep CSF), edema_ml (FLAIR-hyperintense class
            within 30 mm of GTV, outside GTV)
  brain   : brain_ml, csf_frac (CSF class / brain), deep_csf_frac (CSF >= 10 mm from brain edge,
            ventricle proxy), sulcal_csf_frac (CSF < 10 mm from edge, cortical atrophy proxy)
  WM lesions (proxy): contra_hyp_frac (FLAIR-hyperintense class in the hemisphere without the GTV,
            >= 30 mm from GTV, / contralateral brain), contra_flair_z3_frac (contralateral voxels with
            N4-FLAIR > WM median + 3 MAD)
  dose    : mean_brain_dose (brain outside GTV, Gy), v20_brain, v30_brain (fraction >= 20/30 Gy),
            mean_eqd2_analysed (mean EQD2 of analysed GM-like voxels, from bins), eqd2_range_analysed
  ADC     : adc_normal_t0 (median ADC in GM/WM-like tissue <5 Gy, as 10_sensitivity_predictors),
            adc_gm_t0 (median baseline ADC in GM-like tissue >= 10 mm from GTV)
  design  : n_scans, mean_weeks (follow-up timing), n_bins
Field strength: every ADC patient was scanned on the 1.5 T AERA at baseline (no variation, not testable).
Output: results/investigations/stats/features_baseline.csv
"""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "stats"
OUT.mkdir(parents=True, exist_ok=True)
META = ROOT / "data" / "cfb_gbm_metadata"
VOX = 2.0


def tsv(name):
    return pd.DataFrame(list(csv.DictReader(open(META / name), delimiter="\t")))


def clinical(ids):
    clin = tsv("CFB-GBM_clinical_data_v03_20260619.tsv").merge(tsv("CFB-GBM_treatment_data_v02_20260129.tsv"), on="id_patient")
    clin["id"] = clin.id_patient.astype(int)
    d = clin[clin.id.isin(ids)].copy()
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    return pd.DataFrame({"id": d.id, "age": num("age_at_t0 (years)"), "female": (d.gender == "F").astype(float),
                         "who_ps": num("who_performance_status"), "hypofx_40_15": (num("fractions_number") == 15).astype(float),
                         "bmi": num("weight (kg)") / (num("height (cm)") / 100) ** 2,
                         "delay_to_rt_wk": num("delay_t0_to_radiotherapy (weeks)"),
                         "survival_weeks": num("survival (weeks)")})


def image_features(pid):
    z = np.load(ROOT / "data" / "cfb_gbm_2mm" / f"{pid:03d}.npz")
    zp = np.load(ROOT / "data" / "cfb_gbm_2mm_proc" / f"{pid:03d}.npz")
    brain = z["t0_brain_mask"] >= 128
    gtv = z["t0_gtv"] > 127
    seg = zp["t0_seg"]
    dose = z["rtdose"].astype(np.float32)
    f = {"id": pid}
    f["brain_ml"] = brain.sum() * 8 / 1000
    f["gtv_ml_t0"] = gtv.sum() * 8 / 1000
    edge = ndi.distance_transform_edt(brain, sampling=VOX)
    csf = (seg == 1) & brain
    f["csf_frac"] = csf.sum() / brain.sum()
    deep = csf & (edge >= 10)
    f["deep_csf_frac"] = deep.sum() / brain.sum()
    f["sulcal_csf_frac"] = (csf & (edge < 10)).sum() / brain.sum()
    dg = ndi.distance_transform_edt(~gtv, sampling=VOX) if gtv.any() else np.full(brain.shape, 200.0)
    # geometry (axis 0 ~ left-right, axis 1 ~ anterior-posterior, axis 2 ~ inferior-superior; 2 mm grid)
    bc = np.array(ndi.center_of_mass(brain))
    gc = np.array(ndi.center_of_mass(gtv)) if gtv.any() else bc
    off = (gc - bc) * VOX
    f["gtv_side_axis0_pos"] = float(off[0] > 0)
    f["gtv_abs_midline_mm"] = abs(off[0])
    f["gtv_ap_mm"] = off[1]
    f["gtv_si_mm"] = off[2]
    f["dist_gtv_ventricle_mm"] = float(dg[deep].min()) if deep.any() else np.nan
    hyp = (seg == 4) & brain
    f["edema_ml"] = (hyp & (dg < 30) & ~gtv).sum() * 8 / 1000
    # contralateral hemisphere
    ax0 = np.arange(brain.shape[0])[:, None, None] * np.ones(brain.shape)
    contra = brain & ((ax0 < bc[0]) if off[0] > 0 else (ax0 > bc[0])) & (dg >= 30)
    f["contra_hyp_frac"] = (hyp & contra).sum() / max(contra.sum(), 1)
    fl = zp["t0_flair_n4"].astype(np.float32) if "t0_flair_n4" in zp.files else None
    wm = (seg == 3) & contra & (edge >= 4)
    if fl is None or int(zp["t0_seg_quality"]) == 0:
        f["contra_hyp_frac"] = np.nan          # T1Gd-only segmentation: no FLAIR-hyperintense class
        f["contra_flair_z3_frac"] = np.nan
    elif wm.sum() > 200 and np.isfinite(fl[wm]).all():
        med = np.median(fl[wm]); mad = np.median(np.abs(fl[wm] - med)) * 1.4826
        f["contra_flair_z3_frac"] = ((fl > med + 3 * mad) & contra & (edge >= 4) & (seg != 1)).sum() / max((contra & (edge >= 4)).sum(), 1)
    else:
        f["contra_flair_z3_frac"] = np.nan
    nb = brain & ~gtv
    f["mean_brain_dose"] = float(dose[nb].mean())
    f["v20_brain"] = float((dose[nb] >= 20).mean())
    f["v30_brain"] = float((dose[nb] >= 30).mean())
    adc = z["t0_adc"].astype(np.float32)
    ok = np.isin(seg, (2, 3)) & (dose < 5) & (z["t0_brain_mask"] >= 230)
    f["adc_normal_t0"] = float(np.median(adc[ok])) if ok.sum() > 500 else np.nan
    gm = (seg == 2) & (dg >= 10) & (edge >= 4)
    f["adc_gm_t0"] = float(np.median(adc[gm])) if gm.sum() > 500 else np.nan
    return f


def main():
    spec = importlib.util.spec_from_file_location("km", ROOT / "code" / "04_kinetic_model.py")
    km = importlib.util.module_from_spec(spec); spec.loader.exec_module(km)
    b = km.load_design("adc", exclude_target=True, tissue=(2,), der=ROOT / "data" / "derived_syn")
    ids = list(pd.factorize(b.id)[1].values)
    d = clinical(ids)
    im = pd.DataFrame([image_features(int(p)) for p in ids])
    b["eqd2"] = b.dose_mean * (b.dose_mean / b.n_fx + 2) / 4
    des = b.groupby("id").apply(lambda g: pd.Series({
        "n_scans": g.tp.nunique(), "mean_weeks": g.drop_duplicates("tp").weeks_since_rt_end.mean(), "n_bins": len(g),
        "mean_eqd2_analysed": np.average(g.eqd2, weights=g.adc_count), "eqd2_range_analysed": g.eqd2.max() - g.eqd2.min()}),
        include_groups=False).reset_index()
    rano = b.drop_duplicates(["id", "tp"]).groupby("id").rano_t0_to_tk.apply(lambda s: float((s == "Progressive Disease (PD)").any())).rename("any_pd")
    f = d.merge(im, on="id").merge(des, on="id").merge(rano.reset_index(), on="id")
    f["order"] = f.id.map({p: i for i, p in enumerate(ids)})
    f = f.sort_values("order").drop(columns="order").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_csv(OUT / "features_baseline.csv", index=False)
    print(f.describe().T.to_string())


if __name__ == "__main__":
    main()
