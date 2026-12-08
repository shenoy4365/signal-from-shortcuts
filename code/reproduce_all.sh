#!/bin/zsh
# Reproduce every result and the paper from the raw data, in order (the commands of REPRODUCE.md).
#
#   zsh code/reproduce_all.sh                     # CFB-GBM + PROTEAS + CNN + paper (SAILOR from released summaries)
#   SAILOR_DER_TAR=<derivatives.tar.bz2> SAILOR_RAW_TAR=<rawdata_BIDS.tar.bz2> zsh code/reproduce_all.sh   # also SAILOR
#
# Before running: put the CFB-GBM metadata TSVs in data/cfb_gbm_metadata/, the PROTEAS zips and clinical .xlsx in
# data/proteas_raw/, and (for SAILOR) the EBRAINS metadata files in ebrain/ (see data/README.md).
# Each step logs to logs/repro/<step>.log. Finished steps are skipped, so the script can be stopped and restarted.
# WORKERS (default 6) sets the number of parallel processes for the heavy steps.
set -e
cd "$(dirname "$0")/.."
[[ -f ${VENV:-~/.venvs/mri_ode}/bin/activate ]] && source ${VENV:-~/.venvs/mri_ode}/bin/activate   # optional: set VENV
W=${WORKERS:-6}
L=logs/repro; mkdir -p $L

step() {
  local name=$1; shift
  if [[ -f $L/$name.done ]]; then echo "skip  $name"; return 0; fi
  echo "$(date '+%F %T') start $name"
  if ! ( "$@" ) > $L/$name.log 2>&1; then echo "$(date '+%F %T') FAILED $name (see $L/$name.log)"; exit 1; fi
  touch $L/$name.done
  echo "$(date '+%F %T') done  $name"
}
py() { python "$@"; }

# ---- 1. CFB-GBM preprocessing ---------------------------------------------------------------------------------
step 01_download      py code/01_cfb_download_compact.py --workers 4
step 02a_n4_tissue    py code/02a_n4_tissue.py --workers $W
step 08_syn           py code/08_syn_register.py --workers $W
step 02_tables_rigid  py code/02_voxel_tables.py

# ---- 2. Conventional models ------------------------------------------------------------------------------------
step run_overnight    zsh code/run_overnight.sh
step 11_sens_all      py code/11_sensitivity.py --outcome adc --tissue gm --shape power
step 07_cv_rigid_gm   py code/07_model_comparison.py --outcome adc --tissue gm
step 07_cv_rigid_wm   py code/07_model_comparison.py --outcome adc --tissue wm
step 05_alpha_beta    py code/05_alpha_beta_profile.py
step 16_slopes        py code/16_patient_slopes.py

# ---- 3a. White-matter ADC / FLAIR family -----------------------------------------------------------------------
step inv_wm_01        py code/inv_wm_01_build.py --workers 3
for s in 02_strata 03_tissue_qc 04_anat 05_mechanism 06_field_recovery 08_placebo 09_placebo_cross 10_anatadj; do
  step inv_wm_$s      py code/inv_wm_$s.py
done
step inv_wm_09_logjac        py code/inv_wm_09_placebo_cross.py --logjac
step inv_wm_10_inject        py code/inv_wm_10_anatadj.py --inject
step inv_wm_10_geom          py code/inv_wm_10_anatadj.py --features geom
step inv_wm_10_csf           py code/inv_wm_10_anatadj.py --features csf
step inv_wm_10_csf_inject    py code/inv_wm_10_anatadj.py --features csf --inject
step inv_wm_11_figures       py code/inv_wm_11_figures.py
step inv_wm_12_logjac_real   py code/inv_wm_12_logjac_real.py
step inv_wm_13_recovery      py code/inv_wm_13_inject_recovery.py

# ---- 3b. Mirror family -----------------------------------------------------------------------------------------
step inv_mirror_01    py code/inv_mirror_01_register.py
step inv_mirror_02    py code/inv_mirror_02_pairs.py --workers 3
step inv_mirror_03    py code/inv_mirror_03_summary.py
step inv_mirror_04    py code/inv_mirror_04_contrast.py

# ---- 3c. Kinetics / design family ------------------------------------------------------------------------------
kin() { source results/investigations/kinetics/env.sh && python "$@"; }
step inv_kin_01       kin code/inv_kinetics_01_design.py
step inv_kin_02       kin code/inv_kinetics_02_realcv.py
step inv_kin_03_fit   kin code/inv_kinetics_03_sim.py --truth fitted --reps 6
step inv_kin_03_stat  kin code/inv_kinetics_03_sim.py --truth static --reps 6
step inv_kin_04       kin code/inv_kinetics_04_alphabeta.py
step inv_kin_05       kin code/inv_kinetics_05_ceiling.py

# ---- 3d. Statistical-review family -----------------------------------------------------------------------------
step inv_stats_features   py code/inv_stats_features.py
step inv_stats_baseline   py code/inv_stats_baseline.py
for v in base n4 n16 n1 scanre cov_norm cov_hs add add_cov add_scanre add_n16; do
  step inv_stats_run_$v   py code/inv_stats_run.py $v --full --cv --warmup 800 --samples 800
done
step inv_stats_boot_base  py code/inv_stats_bootstrap.py base --B 50
step inv_stats_boot_add   py code/inv_stats_bootstrap.py add --B 50
step inv_stats_ppc        py code/inv_stats_ppc.py
step inv_stats_figures    py code/inv_stats_figures.py
step inv_stats_arm_fit    py code/inv_stats_arm_fit.py
step inv_stats_outcomes   py code/inv_stats_outcomes.py
step inv_stats_confound   py code/inv_stats_confound.py
step inv_stats_predmulti  py code/inv_stats_predictor_multiverse.py
step inv_stats_slopes     py code/inv_stats_slopes.py
step inv_stats_family     py code/inv_stats_family.py
step inv_stats_by_arm     py code/inv_stats_by_arm.py
step inv_stats_model_tab  py code/inv_stats_model_table.py

# ---- 3e. Volume family, CFB-GBM part ---------------------------------------------------------------------------
step inv_vol_features     py code/inv_vol_cfb_features.py --workers 3
step inv_vol_analysis     py code/inv_vol_cfb_analysis.py
step inv_vol_depth        py code/inv_vol_cfb_depth.py
step inv_vol_adc_depth    py code/inv_vol_cfb_adc_depth.py
step inv_vol_intensity    py code/inv_vol_cfb_intensity.py
step inv_vol_hemi         py code/inv_vol_cfb_hemi.py
step inv_vol_global       py code/inv_vol_cfb_global.py
step inv_vol_synjac       py code/inv_vol_synthetic_jac.py 3
step inv_vol_synjac_fig   py code/inv_vol_synthetic_jac.py 3 ventricle intensity_up ventricle_fs1.5

# ---- 4. PROTEAS ------------------------------------------------------------------------------------------------
step 14_proteas           py code/14_proteas.py --workers 3
step proteas_fits         zsh code/run_proteas_fits.sh
step inv_vol_proteas_qc   py code/inv_vol_proteas_qc.py --workers 3
step inv_vol_shell_m2     py code/inv_vol_proteas_shell.py --margin 2
step inv_vol_shell_m6     py code/inv_vol_proteas_shell.py --margin 6
step inv_vol_tissue_agree py code/inv_vol_proteas_tissue_agree.py

# ---- 5. CNN shortcut experiment --------------------------------------------------------------------------------
step cnn_prep             py cnn_shortcut/prep.py
step cnn_train_eval       zsh cnn_shortcut/run_all.sh

# ---- 6. SAILOR (only with your own EBRAINS access) -------------------------------------------------------------
if [[ -n $SAILOR_DER_TAR && -n $SAILOR_RAW_TAR ]]; then
  step sailor_stage_der   py code/sailor_02b_stream.py --tar $SAILOR_DER_TAR --kind der
  step sailor_stage_raw   py code/sailor_02b_stream.py --tar $SAILOR_RAW_TAR --kind raw
  step sailor_fix_dose    py code/sailor_02c_fix_dose.py
  step sailor_03_06       zsh code/sailor_run.sh
  # QC decision (Amendment 6): both flagged scans were kept, so the frozen exclusion list is empty.
  sailor_qc() { mkdir -p results/sailor && echo "sub,ses" > results/sailor/qc_manual_exclude.csv && python code/sailor_06_qc.py --freeze; }
  step sailor_qc_freeze   sailor_qc
  step sailor_07          py code/sailor_07_test.py
  step sailor_08          py code/sailor_08_afterpd_fix.py
  step sailor_09          py code/sailor_09_posthoc.py
else
  echo "SAILOR archives not given: the paper uses the released cohort-level summaries (results/sailor_aggregate/)"
fi

# ---- 7. Paper --------------------------------------------------------------------------------------------------
step paper                zsh code/15_build_paper.sh
n=$(cat paper/numbers.tex paper/numbers_ext.tex paper/numbers_inv.tex | grep -c 'tbd{pending}' || true)
[[ $n == 0 ]] || { echo "ERROR: $n numbers are pending (missing inputs); see the logs"; exit 1; }
echo "all done: paper/main.pdf"
