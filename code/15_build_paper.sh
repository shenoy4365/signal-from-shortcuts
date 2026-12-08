#!/bin/zsh
# Rebuild paper figures/numbers from results and compile paper/main.pdf.
set -e   # stop at the first failing step (a missing input must not produce a silently stale paper)
cd "$(dirname "$0")/.."
[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
python code/09_cohort_table.py > /dev/null && cp results/paper/table1_cohort.tex paper/
python code/12_paper_figures.py fig1 fig2 fig4
python code/16_patient_slopes.py > /dev/null          # patient-level slope tests (sign-flip, Holm)
python code/17_paper_controls_figure.py               # negative-control figure (needs results/investigations/)
R=results
cp $R/aim1_alpha_beta/profile_hyp_new.png paper/figures/figS1_alpha_beta.png           # alpha/beta profiles (05_alpha_beta_profile.py)
cp $R/aim1_alpha_beta/profile_flair_notarget.png paper/figures/figS1b_alpha_beta.png
cp $R/investigations/volume_proteas/figs/synthetic_jacobian_ventricle_intensity_up_ventricle_fs1.5.pdf paper/figures/figS_jacobian.pdf   # inv_vol_synthetic_jac.py (SYNJAC_FIG_ONLY=1 redraws without touching the CSV)
cp $R/investigations/kinetics/design_times.png paper/figures/figS_design_times.png
python code/13_paper_numbers.py
python code/18_paper_cnn_sailor.py                    # CNN + SAILOR numbers and Figure 6 (needs cnn_shortcut/results, results/sailor; writes results/sailor_aggregate)
python code/19_paper_numbers_inv.py                   # numbers from the negative-control investigations (reads results/sailor_aggregate)
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 || { echo "LaTeX failed: see paper/build.log"; exit 1; }
grep "Output written" main.log
