#!/bin/zsh
# Waits for the PROTEAS download to finish, then processes all patients (14_proteas.py).
cd "$(dirname "$0")/.."
[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
while pgrep -f "xargs -P 4" > /dev/null; do sleep 60; done
python code/14_proteas.py --workers 3 > results/overnight_logs/proteas.log 2>&1
echo "proteas done $(date)" >> results/overnight_logs/chain.txt
