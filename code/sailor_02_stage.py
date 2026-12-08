"""SAILOR step 2: copy the files the pre-registered analysis needs from the unpacked archives into data/sailor.

  rawdata_BIDS: anat/*_T1w, *_FLAIR (not Look-Locker, not contrast-enhanced), dwi/*acq-dti*, fmap/*acq-dti*
  derivatives/mni2009c-n-s: everything except perfusion (dce/dsc/cbv/cbf/ktrans) and 4-D DTI/DSC series
  meta: the small EBRAINS files (ebrain/) and the curation code's add-intervals-days.sh

Usage: python code/sailor_02_stage.py --src <unpacked folder> [--dst data/sailor] [--dry-run]
Prints a size summary of what was copied and what was skipped, by file name pattern.
"""
import argparse
import re
import shutil
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DER = re.compile(r"dce|dsc|cbv|cbf|ktrans|perf|dti|dwi|trace|t1wll|looklocker", re.I)
KEEP_RAW = re.compile(r"(anat/.*_(T1w|FLAIR)\.(nii\.gz|json)$)|(dwi/.*acq-dti.*)|(fmap/.*acq-dti.*)")
SKIP_RAW = re.compile(r"looklocker|ce-Gd", re.I)
SIDECAR = (".json", ".tsv", ".txt")


def keep_raw(rel):
    """Raw files to stage: T1w/FLAIR and DTI images, plus every small metadata sidecar. The sidecars matter: the
    inventory numbers sessions by their folders, and a session whose only raw file is a metadata sidecar (e.g. a
    contrast T1 that is not staged) must still exist, or every later session's interval shifts by one."""
    name = rel.rsplit("/", 1)[-1]
    return (bool(KEEP_RAW.search(rel)) and not SKIP_RAW.search(name)) or name.endswith(SIDECAR)


def find_dir(src, name):
    hits = [p for p in src.rglob(name) if p.is_dir()]
    if not hits:
        raise SystemExit(f"no '{name}' folder under {src}")
    return min(hits, key=lambda p: len(p.parts))


def stem_kind(name):
    n = re.sub(r"sub-\d+|ses-\d+", "", name)
    return re.sub(r"\d+", "#", n)


def copy(src_file, dst_file, dry):
    if dst_file.exists() and dst_file.stat().st_size == src_file.stat().st_size:
        return
    if not dry:
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", default=ROOT / "data" / "sailor", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    kept, skipped = Counter(), Counter()

    raw = find_dir(a.src, "rawdata_BIDS")
    for f in raw.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(raw)
        k = stem_kind(f.name)
        if keep_raw(rel.as_posix()):
            copy(f, a.dst / "rawdata_BIDS" / rel, a.dry_run)
            kept["raw " + k] += f.stat().st_size
        else:
            skipped["raw " + k] += f.stat().st_size

    mni = find_dir(a.src, "mni2009c-n-s")
    for f in mni.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(mni)
        k = stem_kind(f.name)
        if f.suffix in (".txt", ".tsv", ".json") or not SKIP_DER.search(f.name) or re.search(r"dose", f.name, re.I):
            copy(f, a.dst / "derivatives" / "mni2009c-n-s" / rel, a.dry_run)
            kept["mni " + k] += f.stat().st_size
        else:
            skipped["mni " + k] += f.stat().st_size

    meta = a.dst / "meta"
    for f in (ROOT / "ebrain").glob("*"):
        if f.is_file() and f.suffix in (".tsv", ".txt", ".yaml", ".pdf", ".tar"):
            copy(f, meta / f.name, a.dry_run)
    code_tar = ROOT / "ebrain" / "code.tar"
    if code_tar.exists() and not a.dry_run:
        with tarfile.open(code_tar) as t:
            m = [x for x in t.getmembers() if x.name.endswith("add-intervals-days.sh")]
            if m:
                meta.mkdir(parents=True, exist_ok=True)
                (meta / "add-intervals-days.sh").write_bytes(t.extractfile(m[0]).read())

    gb = lambda c: sum(c.values()) / 1e9
    print(f"copied {gb(kept):.1f} GB, skipped {gb(skipped):.1f} GB  ->  {a.dst}")
    print("\nkept (by file-name pattern):")
    for k, v in kept.most_common():
        print(f"  {v / 1e6:9.1f} MB  {k}")
    print("\nskipped:")
    for k, v in skipped.most_common(40):
        print(f"  {v / 1e6:9.1f} MB  {k}")


if __name__ == "__main__":
    main()
