#!/bin/zsh
# Overnight chain (2026-11-25): runs after 08_syn_register.py finishes. Logs in results/overnight_logs/.
cd "$(dirname "$0")/.."
[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
L=results/overnight_logs; mkdir -p $L
while pgrep -f 08_syn_register.py > /dev/null; do sleep 30; done
echo "SyN done $(date)" >> $L/chain.txt

python code/02_voxel_tables.py --syn > $L/voxel_tables_syn.log 2>&1
echo "syn tables done $(date)" >> $L/chain.txt

# main fits (power dose response, alpha/beta fixed at 2 Gy), rigid and SyN
for t in gm wm; do
  python code/04_kinetic_model.py --outcome adc --exclude-target --ab 2 --tissue $t --shape power > $L/fit_adc_$t.log 2>&1
  python code/04_kinetic_model.py --outcome adc --exclude-target --ab 2 --tissue $t --shape power --der data/derived_syn > $L/fit_adc_${t}_syn.log 2>&1
  python code/04_kinetic_model.py --outcome logjac --exclude-target --ab 2 --tissue $t --shape power --der data/derived_syn > $L/fit_logjac_${t}_syn.log 2>&1
  python code/04_kinetic_model.py --outcome flair --exclude-target --ab 2 --tissue $t --shape power --der data/derived_syn > $L/fit_flair_${t}_syn.log 2>&1
done
echo "fits done $(date)" >> $L/chain.txt
python code/06_response_surface_plot.py adc_notarget_gm_power adc_notarget_wm_power adc_notarget_gm_power_syn adc_notarget_wm_power_syn > $L/plots.log 2>&1
python code/10_sensitivity_predictors.py adc_notarget_gm_power > $L/predictors_gm.log 2>&1
python code/10_sensitivity_predictors.py adc_notarget_gm_power_syn --der data/derived_syn > $L/predictors_gm_syn.log 2>&1

# sensitivity analyses on SyN data + WM
python code/11_sensitivity.py --outcome adc --tissue gm --shape power --only syn,syn_csf6,syn_no_pd > $L/sens_adc_gm_syn.log 2>&1
python code/11_sensitivity.py --outcome logjac --tissue gm --shape power > $L/sens_logjac_gm.log 2>&1
python code/11_sensitivity.py --outcome adc --tissue wm --shape power > $L/sens_adc_wm.log 2>&1
echo "sensitivity done $(date)" >> $L/chain.txt

# cross-validation on SyN data
python code/07_model_comparison.py --outcome adc --tissue gm --der data/derived_syn > $L/cv_adc_gm_syn.log 2>&1
python code/07_model_comparison.py --outcome logjac --tissue gm --der data/derived_syn > $L/cv_logjac_gm_syn.log 2>&1
python code/07_model_comparison.py --outcome adc --tissue wm --der data/derived_syn > $L/cv_adc_wm_syn.log 2>&1
echo "cv done $(date)" >> $L/chain.txt
