#!/bin/zsh
# SAILOR step 1: verify and unpack the two archives on the external drive, then stage only the files the
# pre-registered analysis needs (SAILOR_PREREG.md) into data/sailor/.
#
# Usage:  zsh code/sailor_01_unpack.sh /Volumes/<drive>/<folder-with-the-.tar.bz2-files>
#
# The archives are unpacked ON THE EXTERNAL DRIVE (<folder>/extracted/), because the internal disk cannot hold
# them. Only T1w/FLAIR, DTI and its fieldmaps, and the MNI derivatives minus perfusion are copied into the project.
# Data-use agreement: data/ is excluded from the code release (.gitignore); never copy it elsewhere.
set -e
cd "$(dirname "$0")/.."
EXT=${1:?give the folder on the external drive that holds rawdata_BIDS.tar.bz2 and derivatives.tar.bz2}
SUMS=ebrain/SHA512.txt
OUT=$EXT/extracted
mkdir -p "$OUT"

for a in rawdata_BIDS derivatives; do
  f=$EXT/$a.tar.bz2
  [[ -f $f ]] || { echo "missing $f"; exit 1; }
  if [[ ! -f $OUT/.$a.verified ]]; then
    echo "verifying $a.tar.bz2 (SHA-512; takes a few minutes)..."
    want=$(grep " $a.tar.bz2\$" $SUMS | awk '{print $1}')
    got=$(shasum -a 512 "$f" | awk '{print $1}')
    [[ $want == $got ]] || { echo "CHECKSUM MISMATCH for $a.tar.bz2: re-download it"; exit 1; }
    touch "$OUT/.$a.verified"; echo "  ok"
  fi
  if [[ ! -f $OUT/.$a.extracted ]]; then
    echo "extracting $a.tar.bz2 to $OUT (bzip2 is single-threaded: expect ~10 min per 10 GB)..."
    tar -xjf "$f" -C "$OUT"
    touch "$OUT/.$a.extracted"; echo "  done"
  fi
done

[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
python code/sailor_02_stage.py --src "$OUT" --dst data/sailor
