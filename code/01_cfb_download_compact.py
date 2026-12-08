"""Download the CFB-GBM files needed for Aim 1 and store them compactly.

For each patient with an RT dose map this script:
  1. lists the patient's folders in the TCIA Faspex package (ascli browse),
  2. downloads only T1Gd, FLAIR, ADC, GTV, brain mask (t0/t1/t2) and RTDOSE (t0),
  3. block-averages from the native 0.5x0.5x1 mm grid to 2 mm isotropic,
  4. saves data/cfb_gbm_2mm/<id>.npz (float16 images, uint8 mask fractions),
  5. deletes the raw NIfTI files.

All CFB-GBM volumes share one grid that is already co-registered to the t0 T1Gd,
so no registration is done here (verified on patient 006).

Usage:  python code/01_cfb_download_compact.py [--ids 6 8 13] [--workers 4]
Requires: ascli (gem install aspera-cli; ascli config transferd install), nibabel.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "cfb_gbm_metadata"
OUT = ROOT / "data" / "cfb_gbm_2mm"
RAW = ROOT / "data" / "raw_tmp"
LOG = ROOT / "data" / "cfb_download_log.tsv"

# Public TCIA Faspex link for CFB-GBM v4 (package 1345), from the TCIA collection page.
URL = ("https://faspex.cancerimagingarchive.net/?context=eyJyZXNvdXJjZSI6InBhY2thZ2VzIiwidHlwZSI6"
       "ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6IjEzNDUiLCJwYXNzY29kZSI6IjE5YzRiZTU4YmJjZmU4N2E3"
       "Y2IyMGRjMDZjMTMzNDQ5MmE2MzU2MGIiLCJwYWNrYWdlX2lkIjoiMTM0NSIsImVtYWlsIjoiaGVscEBjYW5jZXJpbWFn"
       "aW5nYXJjaGl2ZS5uZXQifQ==")
WANT = {"t1gd", "flair", "adc", "gtv", "brain_mask", "rtdose"}
FACTOR = (4, 4, 2)  # 0.5x0.5x1 mm -> 2 mm isotropic

ENV = dict(os.environ)
ENV["PATH"] = "/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin:" + ENV.get("PATH", "")


def ascli(*args, retries=3):
    for k in range(retries):
        p = subprocess.run(["ascli", "faspex5", "packages", *args, f"--url={URL}"],
                           capture_output=True, text=True, env=ENV)
        if p.returncode == 0:
            return p.stdout
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"ascli {' '.join(args[:2])} failed: {p.stderr[-400:]}")


def browse(path):
    out = ascli("browse", path, "--format=csv", "--fields=path")
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def block_mean(a, f=FACTOR):
    sx, sy, sz = (s - s % k for s, k in zip(a.shape, f))
    a = a[:sx, :sy, :sz]
    return a.reshape(sx // f[0], f[0], sy // f[1], f[1], sz // f[2], f[2]).mean(axis=(1, 3, 5))


def process(pid):
    pdir = f"/CFB-GBM/{pid:03d}"
    files = []
    for tdir in browse(pdir):
        for f in browse(tdir):
            name = Path(f).name  # e.g. 6_t0_flair.nii.gz
            tp, mod = name.split("_", 2)[1], name.split("_", 2)[2].replace(".nii.gz", "")
            if mod in WANT:
                files.append((tp, mod, f))
    if not any(m == "rtdose" for _, m, _ in files):
        return pid, "no_rtdose", 0
    raw = RAW / f"{pid:03d}"
    raw.mkdir(parents=True, exist_ok=True)
    ts = {"paths": [{"source": f} for _, _, f in files]}
    ascli("receive", f"--to-folder={raw}", "--sources=@ts", f"--ts=@json:{json.dumps(ts)}")

    arrays, affine, shape = {}, None, None
    for tp, mod, f in files:
        fp = raw / Path(f).name
        im = nib.load(fp)
        a = np.asarray(im.dataobj, dtype=np.float32)
        if affine is None:
            affine, shape = im.affine, im.shape
        elif im.shape != shape or not np.allclose(im.affine, affine, atol=1e-3):
            raise RuntimeError(f"{fp.name}: grid differs from reference")
        key = "rtdose" if mod == "rtdose" else f"{tp}_{mod}"
        if mod in ("gtv", "brain_mask"):
            arrays[key] = np.round(block_mean((a > 0.5).astype(np.float32)) * 255).astype(np.uint8)
        else:
            arrays[key] = block_mean(a).astype(np.float16)
    scale = np.diag([FACTOR[0], FACTOR[1], FACTOR[2], 1.0])
    arrays["affine_2mm"] = (affine @ scale).astype(np.float64)
    arrays["native_shape"] = np.array(shape)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{pid:03d}.npz", **arrays)
    shutil.rmtree(raw)
    return pid, "ok", len(files)


def dose_ids():
    rows = csv.DictReader(open(META / "CFB-GBM_treatment_imaging_availability_v03_20260619.tsv"), delimiter="\t")
    return sorted({int(r["id_patient"]) for r in rows if r["temporality"] == "t0" and r["rtdose"] == "1"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ids = args.ids or dose_ids()
    done = {int(p.stem) for p in OUT.glob("*.npz")}
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} requested, {len(done & set(ids))} already done, {len(todo)} to process", flush=True)
    new = not LOG.exists()
    with open(LOG, "a") as log, ThreadPoolExecutor(args.workers) as ex:
        if new:
            log.write("id\tstatus\tn_files\n")
        futs = {ex.submit(process, i): i for i in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                pid, status, n = fut.result()
            except Exception as e:  # keep going; failures are logged and can be re-run
                pid, status, n = i, f"error: {str(e)[:200]}", 0
            log.write(f"{pid}\t{status}\t{n}\n")
            log.flush()
            print(f"[{k}/{len(todo)}] {pid:03d} {status}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
