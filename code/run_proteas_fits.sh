#!/bin/zsh
# PROTEAS external-cohort fits (log-Jacobian and FLAIR; power kinetic and static) + CV.
cd "$(dirname "$0")/.."
[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
L=results/overnight_logs; mkdir -p $L
for o in logjac flair; do for t in gm wm; do for sh in power static; do
  python code/04_kinetic_model.py --outcome $o --exclude-target --ab 2 --tissue $t --shape $sh --der data/derived_proteas > $L/proteas_fit_${o}_${t}_${sh}.log 2>&1
done; done; done
python code/07_model_comparison.py --outcome logjac --tissue gm --der data/derived_proteas --tag-suffix _proteas > $L/cv_logjac_gm_proteas.log 2>&1
python code/07_model_comparison.py --outcome flair --tissue gm --der data/derived_proteas --tag-suffix _proteas > $L/cv_flair_gm_proteas.log 2>&1
echo "proteas fits done $(date)" >> $L/chain.txt
