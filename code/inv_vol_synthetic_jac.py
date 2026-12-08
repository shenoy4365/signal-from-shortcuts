"""Investigation (volume): does the SyN log-Jacobian of 08_syn_register.py recover a known deformation?

We take a real baseline (N4 T1Gd, 2 mm, skull-stripped, as in 08_syn_register.py), impose a known
smooth forward map phi(x) = x + w(x) (baseline point x -> follow-up position), build the synthetic
follow-up I1 = I0 o phi^{-1} (+ independent noise in both images), register exactly as in
08_syn_register.py, and compare the recovered log|J| with the truth log det(I + Dw).
Scenarios
  global3   : uniform 3% linear expansion about the brain centre (truth log|J| = +0.089)
  ventricle : ventricles expand (+0.30 inside) with a compressed periventricular shell (field = gradient
              of a Gaussian potential); checks sign and how far the expansion leaks into tissue
  wm_shrink : local WM shrinkage (oedema resolution / atrophy-like, truth ~ -0.10 at the centre)
  intensity : NO deformation; a smooth 15% intensity drop in a WM blob (e.g. resolving oedema or
              enhancement change) -> any log|J| there is spurious
  null      : no deformation, noise only
Also repeats 'ventricle' with a less-regularised SyN (flow_sigma=1.5) to see how leakage depends on it.
Output: results/investigations/volume_proteas/synthetic_jacobian.csv and figs/synthetic_jacobian.png
Usage: python code/inv_vol_synthetic_jac.py [patient id, default 3]
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "3")
import ants
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "investigations" / "volume_proteas"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figs").mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def jac_true(w):
    """log det(I + Dw), w in voxel units, shape (3, X, Y, Z)."""
    g = [np.gradient(w[i]) for i in range(3)]
    J = np.empty(w.shape[1:] + (3, 3))
    for i in range(3):
        for j in range(3):
            J[..., i, j] = g[i][j] + (i == j)
    return np.log(np.clip(np.linalg.det(J), 1e-6, None))


def invert(w, n=30):
    """psi = phi^{-1}: v(y) = -w(y + v(y)) by fixed-point iteration (voxel units)."""
    grid = np.indices(w.shape[1:]).astype(np.float32)
    v = -w.copy()
    for _ in range(n):
        c = grid + v
        v = -np.stack([ndi.map_coordinates(w[i], c, order=1, mode="nearest") for i in range(3)])
    return v


def warp(img, v):
    grid = np.indices(img.shape).astype(np.float32)
    return ndi.map_coordinates(img, grid + v, order=3, mode="constant")


def register(f, m, flow_sigma=3):
    img = lambda a: ants.from_numpy(np.asarray(a, np.float32), spacing=(2.0, 2.0, 2.0))
    fi, mi = img(f), img(m)
    reg = ants.registration(fixed=fi, moving=mi, type_of_transform="SyNOnly", syn_metric="mattes",
                            reg_iterations=(60, 40, 20), flow_sigma=flow_sigma, verbose=False)
    jac = ants.create_jacobian_determinant_image(fi, reg["fwdtransforms"][0], do_log=True).numpy()
    for p in reg["fwdtransforms"] + reg["invtransforms"]:
        if os.path.exists(p) and p.startswith(("/tmp", "/var", "/private")):
            try:
                os.remove(p)
            except OSError:
                pass
    return jac


def main(pid=3):
    zr = np.load(ROOT / "data" / "cfb_gbm_2mm" / f"{pid:03d}.npz")
    zp = np.load(ROOT / "data" / "cfb_gbm_2mm_proc" / f"{pid:03d}.npz")
    m0 = zr["t0_brain_mask"] >= 128
    I0 = np.asarray(zp["t0_t1gd_n4"], np.float32) * m0
    I0 /= np.percentile(I0[m0], 99)
    seg = zp["t0_seg"]
    gtv = zr["t0_gtv"] > 127
    edge = ndi.distance_transform_edt(m0)          # voxels
    csf = (seg == 1) & m0
    vent = csf & (edge > 12)                        # deep CSF ~ ventricles
    lab, n = ndi.label(vent)
    if n:
        sizes = ndi.sum(vent, lab, range(1, n + 1))
        vent = np.isin(lab, 1 + np.argsort(sizes)[-2:])
    dist_csf = ndi.distance_transform_edt(~csf) * 2.0
    dist_vent = ndi.distance_transform_edt(~vent) * 2.0
    wm = (seg == 3) & m0 & (edge > 6) & ~gtv & (dist_csf >= 6)
    shp = I0.shape
    grid = np.indices(shp).astype(np.float32)
    c = np.array(ndi.center_of_mass(m0))[:, None, None, None]
    scen = {}
    scen["global3"] = (0.03 * (grid - c)) * m0.astype(np.float32)[None] * 0 + 0.03 * (grid - c)
    # ventricle: smooth potential; div(grad G) > 0 inside the ventricles, < 0 in a shell
    # outward field w = -grad(G): expansion where G is concave (inside), compression just outside
    G = ndi.gaussian_filter(vent.astype(np.float32), 2.0)
    wv = -np.stack(np.gradient(G))
    lj = jac_true(wv * 0.1)
    wv *= 0.1 * 0.30 / np.mean(lj[vent])
    assert np.isfinite(jac_true(wv)).all() and np.exp(jac_true(wv)).min() > 0.2
    scen["ventricle"] = wv
    # WM shrinkage blob: choose a WM voxel far from the tumour and ventricles
    cand = np.argwhere(wm & (ndi.distance_transform_edt(~gtv) * 2 > 40) & (dist_vent > 20))
    p0 = cand[len(cand) // 2]
    r2 = ((grid - p0[:, None, None, None]) ** 2).sum(0)
    blob = np.exp(-r2 / (2 * 4.0 ** 2))                  # sigma 4 voxels = 8 mm
    ws = np.stack(np.gradient(blob))
    lj = jac_true(ws)
    ws *= -0.10 / lj[tuple(p0)]
    scen["wm_shrink"] = ws
    scen["intensity"] = np.zeros((3,) + shp, np.float32)
    scen["intensity_up"] = np.zeros((3,) + shp, np.float32)
    scen["null"] = np.zeros((3,) + shp, np.float32)
    rows, maps = [], {}
    only = [a for a in sys.argv[2:]]
    todo = list(scen.items()) + [("ventricle_fs1.5", scen["ventricle"])]
    if only:
        todo = [t for t in todo if t[0] in only]
    for name, w in todo:
        w = w.astype(np.float32)
        truth = jac_true(w)
        v = invert(w)
        I1 = warp(I0, v)
        m1 = warp(m0.astype(np.float32), v) > 0.5
        if name == "intensity":
            I1 = I1 * (1 - 0.15 * blob)
        if name == "intensity_up":
            I1 = I1 * (1 + 0.15 * blob)
        f = I0 + rng.normal(0, 0.02, shp) * m0
        mv = (I1 + rng.normal(0, 0.02, shp)) * m1
        est = register(f, mv, flow_sigma=1.5 if name.endswith("fs1.5") else 3)
        maps[name] = (truth, est)
        tis = m0 & np.isin(seg, (2, 3)) & ~gtv & (edge >= 2)
        def summ(mask, lab):
            if mask.sum() == 0:
                return
            e, t = est[mask], truth[mask]
            rows.append({"scenario": name, "region": lab, "n": int(mask.sum()), "truth_mean": float(t.mean()),
                         "est_mean": float(e.mean()), "bias": float((e - t).mean()), "rmse": float(np.sqrt(((e - t) ** 2).mean())),
                         "corr": float(np.corrcoef(e, t)[0, 1]) if t.std() > 1e-6 else np.nan})
        summ(m0, "brain")
        summ(vent, "ventricles")
        for lo, hi in ((0, 2.1), (2.1, 4.1), (4.1, 6.1), (6.1, 10.1), (10.1, 20.1), (20.1, 999)):
            summ(tis & (dist_vent > lo) & (dist_vent <= hi), f"GM/WM {lo:g}-{hi:g} mm from ventricles")
        summ(r2 <= 4, "blob centre (r<=2 vox)")
        summ((r2 > 4) & (r2 <= 36), "blob ring (2-6 vox)")
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    f = OUT / "synthetic_jacobian.csv"
    if only and f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[~old.scenario.isin(only)], df], ignore_index=True)
    if os.environ.get("SYNJAC_FIG_ONLY") != "1":   # SYNJAC_FIG_ONLY=1: redraw the figure, keep the canonical CSV
        df.to_csv(f, index=False)
    print(df.round(4).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zc = int(np.argwhere(vent)[:, 2].mean())
    pretty = {"global3": "3% global expansion", "ventricle": "Ventricular enlargement",
              "wm_shrink": "Focal shrinkage", "intensity": "Intensity \u221215%, no motion",
              "intensity_up": "Intensity +15%, no motion", "null": "Null (noise only)",
              "ventricle_fs1.5": "Ventricular enlargement,\nweaker regularization"}
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(2, len(maps), figsize=(2.4 * len(maps) + 0.8, 5.0), squeeze=False)
    for j, (name, (t, e)) in enumerate(maps.items()):
        z = zc if "vent" in name or name in ("global3", "null") else int(p0[2])
        for i, a in enumerate((t, e)):
            im = ax[i, j].imshow(np.rot90(np.where(m0[:, :, z], a[:, :, z], np.nan)), cmap="RdBu_r", vmin=-0.3, vmax=0.3)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)
        ax[0, j].set_title(pretty.get(name, name), fontsize=9)
    ax[0, 0].set_ylabel("true log|J|"); ax[1, 0].set_ylabel("SyN estimate")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="log|J|")
    stem = "synthetic_jacobian" + ("_" + "_".join(only) if only else "")
    fig.savefig(OUT / "figs" / (stem + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "figs" / (stem + ".pdf"), bbox_inches="tight")
    np.savez_compressed(OUT / "figs" / (stem + "_maps.npz"), **{f"{k}_{w}": v[:, :, zc if "vent" in k or k in ("global3", "null") else int(p0[2])]
                                                                 for k, (t, e) in maps.items() for w, v in (("truth", t), ("est", e))})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
