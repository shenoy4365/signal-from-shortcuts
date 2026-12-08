"""Mirror investigation step 1: mid-sagittal homologue map M(x) for each ADC patient.

For each of the 60 patients with ADC, the skull-stripped baseline N4 T1Gd (and, as a check,
FLAIR) is rigidly registered (ANTs 'Rigid', Mattes MI) to its own left-right flipped copy:
  fixed  = original I,  moving = flipped copy F(I) (axis 0 = left-right)
Both metric masks exclude the GTV dilated by 10 mm, so the tumour does not drive the fit.
The forward transform T maps a fixed-space point x into flipped space; the voxel of the flipped
copy at T(x) is the original voxel F(T(x)). Hence M(x) = F(T(x)) is the contralateral homologue of
x. M is evaluated exactly by warping coordinate images (linear interpolation of a linear field).
Both the T1Gd- and FLAIR-derived maps are computed; the one giving the higher mean symmetry
correlation over both modalities is kept as 'M' (primary). QC per patient: brain-masked correlation of I(x) with I(M(x)) for the registered map, a flip about
the array centre and a flip about the brain-mask centroid; inverse consistency |M(M(x)) - x|;
disagreement between the T1Gd-based and FLAIR-based maps; rotation angles / translation.
Outputs: data/derived_inv_mirror/<id>.npz (int16 map 'M' (3,X,Y,Z) in voxel indices, -1 = outside
FOV; 'M_flair' likewise), results/investigations/mirror/register_qc.csv, qc_mirror_<id>.png
Usage: python code/inv_mirror_01_register.py [ids ...]   (one ITK thread and seed 1, so reruns are identical)
"""
import os
import sys
from pathlib import Path

os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"   # with the fixed seed: deterministic
os.environ.setdefault("ANTS_RANDOM_SEED", "1")

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cfb_gbm_2mm"
PROC = ROOT / "data" / "cfb_gbm_2mm_proc"
OUTD = ROOT / "data" / "derived_inv_mirror"
OUTD.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "investigations" / "mirror"
RES.mkdir(parents=True, exist_ok=True)
QC_IDS = 6


def adc_ids():
    s = pd.read_csv(ROOT / "data" / "derived_syn" / "scans.csv")
    return sorted(s[s.has_adc].id.unique().tolist())


def corr(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def mirror_map(ants, img, metric_mask):
    """Rigid registration of the flipped image to the original; returns M (3,...) float, valid."""
    sh = img.shape
    mk = lambda a: ants.from_numpy(np.ascontiguousarray(a, dtype=np.float32), spacing=(2.0, 2.0, 2.0))
    fixed, moving = mk(img), mk(img[::-1])
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="Rigid",
                            mask=mk(metric_mask), moving_mask=mk(metric_mask[::-1]),
                            aff_metric="mattes", aff_sampling=32, aff_random_sampling_rate=0.5,
                            aff_iterations=(2000, 1000, 500, 100), aff_shrink_factors=(6, 4, 2, 1),
                            aff_smoothing_sigmas=(3, 2, 1, 0), verbose=False)
    fwd = reg["fwdtransforms"]
    ii = np.indices(sh).astype(np.float32)
    # coordinate images defined in flipped space; value = ORIGINAL voxel index of that voxel
    coords = [sh[0] - 1 - ii[0], ii[1], ii[2]]
    M = np.stack([ants.apply_transforms(fixed, mk(c), fwd, interpolator="linear", defaultvalue=-1e4).numpy()
                  for c in coords])
    valid = (M > -0.5).all(0) & (M[0] <= sh[0] - 0.5) & (M[1] <= sh[1] - 0.5) & (M[2] <= sh[2] - 0.5)
    tx = ants.read_transform(fwd[0])
    par = np.array(tx.parameters)
    for p in fwd:
        if os.path.exists(p) and p.startswith(("/tmp", "/var", "/private")):
            try:
                os.remove(p)
            except OSError:
                pass
    return M, valid, par


def sample_nn(a, Mi, valid):
    out = np.full(a.shape, np.nan, np.float32)
    out[valid] = a[Mi[0][valid], Mi[1][valid], Mi[2][valid]]
    return out


def one(pid, qc_png=False):
    import ants
    from ants_seeded import fix_seed
    fix_seed(ants)
    zr, zp = np.load(SRC / f"{pid:03d}.npz"), np.load(PROC / f"{pid:03d}.npz")
    m0 = zr["t0_brain_mask"] >= 128
    gtv = zr["t0_gtv"] > 127 if "t0_gtv" in zr.files else np.zeros(m0.shape, bool)
    excl = ndi.distance_transform_edt(~gtv, sampling=2.0) < 10 if gtv.any() else np.zeros(m0.shape, bool)
    metric_mask = (m0 & ~excl).astype(np.float32)
    row = {"id": pid}
    maps = {}
    for mod in ("t1gd", "flair"):
        key = f"t0_{mod}_n4"
        if key not in zp.files:
            continue
        im = np.asarray(zp[key], np.float32) * m0
        im /= np.percentile(im[m0], 99)
        M, valid, par = mirror_map(ants, im, metric_mask)
        Mi = np.rint(np.where(valid[None], M, 0)).astype(np.int16)
        Mi = np.clip(Mi, 0, np.array(m0.shape)[:, None, None, None] - 1).astype(np.int16)
        Mi[:, ~valid] = -1
        maps[mod] = (M, Mi, valid, im)
        row[f"{mod}_params"] = " ".join(f"{p:.4f}" for p in par)
        if mod == "t1gd":
            # rotation angles from the 3x3 matrix (ITK AffineTransform/Euler: first 9 params = matrix)
            if len(par) >= 12:
                R = par[:9].reshape(3, 3)
                row["rot_deg_max"] = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            ev = m0 & valid & ~excl
            # symmetry correlations
            mir_reg = sample_nn(im, Mi, valid)
            row["corr_reg"] = corr(im, np.nan_to_num(mir_reg), ev)
            row["corr_flip_centre"] = corr(im, im[::-1], m0 & ~excl)
            ix = np.indices(m0.shape)[0]
            mid = float(ix[m0].mean())
            src = np.clip(np.rint(2 * mid - np.arange(m0.shape[0])).astype(int), 0, m0.shape[0] - 1)
            row["corr_flip_centroid"] = corr(im, im[src], m0 & ~excl)
            # inverse consistency M(M(x)) vs x
            ok = ev.copy()
            ok[ev] &= valid[Mi[0][ev], Mi[1][ev], Mi[2][ev]]
            pts = np.argwhere(ok)
            Mx = M[:, ok]                      # continuous M(x)
            # M is affine, so trilinear interpolation of M at the continuous point M(x) is exact
            MMx = np.stack([ndi.map_coordinates(M[c], Mx, order=1, mode="nearest") for c in range(3)])
            err = np.linalg.norm(MMx - pts.T, axis=0) * 2.0
            row["inv_consistency_median_mm"] = float(np.median(err))
            row["inv_consistency_p95_mm"] = float(np.percentile(err, 95))
            # mid-sagittal plane: points x with M(x)=x; report mean x-index of the midpoint (x+M(x))/2
            row["midplane_index_mean"] = float(((pts[:, 0] + Mx[0]) / 2).mean())
            row["mask_centroid_index"] = mid
            row["valid_frac"] = float(valid[m0].mean())
    if "flair" in maps and "t1gd" in maps:
        Mt, _, vt, _ = maps["t1gd"]
        Mf, _, vf, _ = maps["flair"]
        ev = m0 & vt & vf & ~excl
        d = np.linalg.norm((Mt[:, ev] - Mf[:, ev]), axis=0) * 2.0
        row["t1gd_vs_flair_median_mm"] = float(np.median(d))
        row["t1gd_vs_flair_p95_mm"] = float(np.percentile(d, 95))
        # choose the map that makes BOTH modalities most symmetric (mean of the two correlations)
        imt, imf = maps["t1gd"][3], maps["flair"][3]
        score = {}
        for cand in ("t1gd", "flair"):
            _, Mi_c, v_c, _ = maps[cand]
            e = m0 & v_c & ~excl
            ct = corr(imt, np.nan_to_num(sample_nn(imt, Mi_c, v_c)), e)
            cf = corr(imf, np.nan_to_num(sample_nn(imf, Mi_c, v_c)), e)
            row[f"map_{cand}_corr_t1gd"], row[f"map_{cand}_corr_flair"] = ct, cf
            score[cand] = (ct + cf) / 2
        chosen = max(score, key=score.get)
    else:
        chosen = "t1gd"
    row["chosen"] = chosen
    OUTD.mkdir(parents=True, exist_ok=True)
    save = {"M": maps[chosen][1], "M_t1gd": maps["t1gd"][1]}
    if "flair" in maps:
        save["M_flair"] = maps["flair"][1]
    np.savez_compressed(OUTD / f"{pid:03d}.npz", **save)
    if qc_png:
        qc_figure(pid, maps[chosen], m0, gtv, chosen)
    return row


def qc_figure(pid, mp, m0, gtv, chosen="t1gd"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M, Mi, valid, im = mp
    mir = np.nan_to_num(sample_nn(im, Mi, valid))
    ix = np.indices(m0.shape)[0]
    mid = float(ix[m0].mean())
    src = np.clip(np.rint(2 * mid - np.arange(m0.shape[0])).astype(int), 0, m0.shape[0] - 1)
    naive = im[src]
    zc = int(np.argmax(m0.sum((0, 1))))  # largest axial section
    if gtv.any():
        zc = int(np.round(np.argwhere(gtv)[:, 2].mean()))
    yc = int(np.round(np.argwhere(m0)[:, 1].mean()))
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.6))
    for r, (sl, name) in enumerate(((lambda a: a[:, :, zc].T, f"axial z={zc}"), (lambda a: a[:, yc, :].T, f"coronal y={yc}"))):
        clip = lambda a: np.clip(a, 0, 1)
        ax[r, 0].imshow(clip(sl(im)), cmap="gray", origin="lower")
        ax[r, 0].contour(sl(gtv.astype(float)), [0.5], colors="y", linewidths=0.8)
        ax[r, 0].set_title(f"{pid:03d} original ({name})", fontsize=9)
        ax[r, 1].imshow(clip(sl(mir)), cmap="gray", origin="lower")
        ax[r, 1].set_title(f"mirrored I(M(x)), map from {chosen}", fontsize=9)
        rgb = np.stack([clip(sl(im)), clip(sl(mir)), np.zeros_like(sl(im))], -1)
        ax[r, 2].imshow(rgb, origin="lower")
        ax[r, 2].set_title("overlay: red=orig, green=mirrored", fontsize=9)
        rgb2 = np.stack([clip(sl(im)), clip(sl(naive)), np.zeros_like(sl(im))], -1)
        ax[r, 3].imshow(rgb2, origin="lower")
        ax[r, 3].set_title("overlay with naive centroid flip", fontsize=9)
        # midpoint plane trace (x + M(x))/2 on this slice
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(RES / f"qc_mirror_{pid:03d}.png", dpi=90)
    plt.close(fig)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    ids = [int(a) for a in sys.argv[1:]] or adc_ids()
    qc_set = set(ids[:: max(1, len(ids) // QC_IDS)][:QC_IDS])
    rows = []
    for pid in ids:
        try:
            r = one(pid, qc_png=pid in qc_set)
        except Exception as e:  # report, do not hide
            print(f"{pid:03d} FAILED {e}", flush=True)
            continue
        rows.append(r)
        print(f"{pid:03d} corr reg {r.get('corr_reg', np.nan):.3f} | centre {r.get('corr_flip_centre', np.nan):.3f} | "
              f"centroid {r.get('corr_flip_centroid', np.nan):.3f} | invcons {r.get('inv_consistency_median_mm', np.nan):.2f} mm | "
              f"T1Gd-vs-FLAIR {r.get('t1gd_vs_flair_median_mm', np.nan):.2f} mm | rot {r.get('rot_deg_max', np.nan):.1f} deg | {r.get('chosen')}", flush=True)
        pd.DataFrame(rows).to_csv(RES / "register_qc.csv", index=False)


if __name__ == "__main__":
    main()
