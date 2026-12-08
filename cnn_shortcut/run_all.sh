#!/bin/zsh
# Train every (model, injection, fold) combination, two processes at a time on the GPU. ~3-4 h on an M-series Mac.
cd "$(dirname "$0")"
PY=${VENV:-~/.venvs/mri_ode}/bin/python; [[ -x $PY ]] || PY=python   # set VENV, or use python on PATH
jobs=()
for k in 0 0.05; do for m in dose anat borrow; do for f in 0 1 2 3 4; do
  [[ -f runs/${m}_k${k}_s0/fold$f.npz ]] || jobs+=("$m $k $f")
done; done; done
mkdir -p logs
i=0
for j in "${jobs[@]}"; do
  set -- ${=j}
  $PY train.py --model $1 --inject $2 --fold $3 > logs/$1_k$2_f$3.log 2>&1 &
  (( ++i % 2 == 0 )) && wait
done
wait
$PY classes.py && $PY evaluate.py
