#!/bin/zsh
# Run the SAILOR pipeline (steps 3-7). Real data:  zsh code/sailor_run.sh
# Synthetic test:  zsh code/sailor_run.sh --mock <dir> <k> [confound]   (mock with effect k, optional shortcut)
# Step 7 on real data needs frozen QC: run up to step 6, review results/sailor/qc_png, then
#   python code/sailor_06_qc.py --freeze && python code/sailor_07_test.py
set -e
cd "$(dirname "$0")/.."
[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
if [[ $1 == --mock ]]; then
  M=$2; K=${3:-80}; C=${4:-0}
  rm -rf "$M"; python code/sailor_mock.py --out "$M" --k $K --confound $C
  export SAILOR_ROOT=$M/sailor SAILOR_DER=$M/derived SAILOR_RES=$M/results
  python code/sailor_03_inventory.py
  python code/sailor_04_md.py --jobs 6
  python code/sailor_05_register.py --jobs 6
  python code/sailor_06_qc.py --freeze
  python code/sailor_07_test.py --power-boot 200
else
  python code/sailor_03_inventory.py
  python code/sailor_04_md.py --jobs 6
  python code/sailor_05_register.py --jobs 4
  python code/sailor_06_qc.py
  echo "Now review results/sailor/qc_png, then: python code/sailor_06_qc.py --freeze && python code/sailor_07_test.py"
fi
