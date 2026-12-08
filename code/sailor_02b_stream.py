"""SAILOR step 2 (low-disk variant): stage the needed files straight out of the downloaded archives, without unpacking.

Reads a .tar.bz2 archive as a stream and writes only the files the pre-registered analysis needs (same selection
rules as sailor_02_stage.py) into data/sailor. Every member's name and size is logged to
data/sailor/meta/<kind>_listing.tsv. Stops if free disk space drops below --min-free-gb.

  python code/sailor_02b_stream.py --tar derivatives.tar.bz2 --kind der
  python code/sailor_02b_stream.py --tar rawdata_BIDS.tar.bz2 --kind raw
Like sailor_02_stage.py, it also copies the EBRAINS metadata in ebrain/ (README.txt, SHA512.txt, overview.tsv,
missing.tsv, src-to-raw.yaml, code.tar) to data/sailor/meta/ and extracts add-intervals-days.sh from code.tar.
"""
import argparse
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sailor_02_stage import SKIP_DER, keep_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def keep(kind, rel):
    name = rel.rsplit("/", 1)[-1]
    if kind == "raw":
        return keep_raw(rel)
    return name.endswith((".txt", ".tsv", ".json")) or not SKIP_DER.search(name) or "dose" in name.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True, type=Path)
    ap.add_argument("--kind", choices=["raw", "der"], required=True)
    ap.add_argument("--dst", default=ROOT / "data" / "sailor", type=Path)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    a = ap.parse_args()
    anchor = "rawdata_BIDS/" if a.kind == "raw" else "mni2009c-n-s/"
    out_root = a.dst / ("rawdata_BIDS" if a.kind == "raw" else "derivatives/mni2009c-n-s")
    (a.dst / "meta").mkdir(parents=True, exist_ok=True)
    log = open(a.dst / "meta" / f"{a.kind}_listing.tsv", "w")
    log.write("path\tbytes\tkept\n")
    kept = skipped = 0
    with tarfile.open(a.tar, mode="r|bz2") as t:
        for m in t:
            if not m.isfile():
                continue
            i = m.name.find(anchor)
            rel = m.name[i + len(anchor):] if i >= 0 else None
            k = rel is not None and keep(a.kind, rel)
            log.write(f"{m.name}\t{m.size}\t{int(k)}\n")
            if not k:
                skipped += m.size
                continue
            if shutil.disk_usage(a.dst).free < a.min_free_gb * 1e9:
                log.close()
                raise SystemExit(f"stopped: less than {a.min_free_gb} GB free (at {m.name})")
            p = out_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as src, open(p, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            kept += m.size
            if kept // 2e9 != (kept - m.size) // 2e9:
                print(f"kept {kept / 1e9:.1f} GB, skipped {skipped / 1e9:.1f} GB", flush=True)
    log.close()
    print(f"done: kept {kept / 1e9:.2f} GB, skipped {skipped / 1e9:.2f} GB -> {out_root}")
    stage_meta(a.dst / "meta")


def stage_meta(meta):
    """Copy the EBRAINS metadata and the curators' interval script (same as sailor_02_stage.py)."""
    for f in (ROOT / "ebrain").glob("*"):
        if f.is_file() and f.suffix in (".tsv", ".txt", ".yaml", ".pdf", ".tar"):
            shutil.copy(f, meta / f.name)
    code_tar = ROOT / "ebrain" / "code.tar"
    if not code_tar.exists():
        sys.exit("ebrain/code.tar is missing: download it from the SAILOR EBRAINS page (see data/README.md)")
    with tarfile.open(code_tar) as t:
        m = [x for x in t.getmembers() if x.name.endswith("add-intervals-days.sh")]
        (meta / "add-intervals-days.sh").write_bytes(t.extractfile(m[0]).read())


if __name__ == "__main__":
    main()
