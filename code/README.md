# Code index

All scripts are run from the repository root (for example `python code/02_voxel_tables.py`). They find the
repository through their own location, so the working directory does not matter. Each script's docstring gives
its inputs, outputs and options.

## A. CFB-GBM: conventional dose-response analysis (numbered pipeline)

| Step | Script | What it does |
|---|---|---|
| 1 | `01_cfb_download_compact.py` | download the needed CFB-GBM files from TCIA and store them at 2 mm |
| 2 | `02a_n4_tissue.py` | N4 bias correction and 4-class tissue segmentation (CSF / GM-like / WM-like / hyperintense) |
| 3 | `08_syn_register.py` | deformable (SyN) registration of each follow-up to baseline; log-Jacobian maps |
| 4 | `02_voxel_tables.py` | voxel- and bin-level tables of MRI change against local dose (`--syn` for SyN data) |
| 5 | `03_descriptive.py` | descriptive dose-time-response curves |
| 6 | `04_kinetic_model.py` | Bayesian population kinetic dose-time-response model (NumPyro) |
| 7 | `05_alpha_beta_profile.py` | alpha/beta profile from the two fractionation arms |
| 8 | `06_response_surface_plot.py` | fitted response surface against the data |
| 9 | `07_model_comparison.py` | patient-grouped cross-validation of dose-response shapes and baselines |
| 10 | `10_sensitivity_predictors.py` | can baseline features predict a patient's sensitivity? (exploratory ML) |
| 11 | `11_sensitivity.py` | sensitivity analyses of the kinetic model (one refit per analysis choice) |
| 12 | `16_patient_slopes.py` | model-free patient-level dose-slope tests (sign-flip, Holm) |
| 13 | `14_proteas.py` | external cohort (PROTEAS, radiosurgery): volume and FLAIR endpoints |

## B. Negative controls and diagnostic investigations (`inv_*`)

These analyses decide which of the conventional associations survive. The prefix shows the family; the
number shows the order within a family.

| Family | Scripts | Question |
|---|---|---|
| White-matter ADC / FLAIR | `inv_wm_01` to `inv_wm_13`, `inv_wm_lib.py` | where do the associations live (strata, distance to CSF); borrowed-dose (cross-patient placebo) and mirrored-dose controls; anatomy adjustment with a power check (injected signal); figures |
| Mirror (homologous voxels) | `inv_mirror_01` to `inv_mirror_04`, `inv_mirror_lib.py` | geometry-matched test: compare each voxel with its contralateral homologue |
| Volume (log-Jacobian) | `inv_vol_*` | does the SyN log-Jacobian recover a known deformation; which geometric covariate absorbs the volume association; PROTEAS checks |
| Kinetics / alpha-beta | `inv_kinetics_*` | can a two-follow-up design identify the time course or alpha/beta at all (design analysis, simulation) |
| Statistical review | `inv_stats_*` | cluster bootstrap, posterior-predictive checks, multiplicity across the endpoint family, robustness of the predictor associations |

## C. Paper build

| Script | Output |
|---|---|
| `09_cohort_table.py` | Table 1 (`paper/table1_cohort.tex`) |
| `12_paper_figures.py` | Figures 2, 3 and 5 (`paper/figures/fig1_example`, `fig2_descriptive`, `fig4_cv`; file names predate the cohort-flow Figure 1) |
| `17_paper_controls_figure.py` | Figure 4 (`fig3_controls.pdf`) and the tissue-class supplement (`figS_classes.pdf`) |
| `13_paper_numbers.py` | `paper/numbers.tex`: every number quoted in the text, read from result files |
| `18_paper_cnn_sailor.py` | `paper/numbers_ext.tex` and Figure 6 (`fig5_cnn_sailor.pdf`): CNN and SAILOR numbers; creates `results/sailor_aggregate/` (the confirmatory run) and never overwrites it unless given `--refresh-aggregate`: a later SAILOR rerun is compared with it in `results/sailor/rerun_aggregate/` |
| `19_paper_numbers_inv.py` | `paper/numbers_inv.tex`: negative-control and running-text numbers (modules in `paper_numbers/`) |
| `15_build_paper.sh` | runs all of the above, copies the supplementary figures, compiles `paper/main.pdf` |

## D. SAILOR: pre-registered confirmatory test (protocol: `../SAILOR_PREREG.md`)

| Step | Script | What it does |
|---|---|---|
| 1 | `sailor_01_unpack.sh` or `sailor_02b_stream.py` (`sailor_02_stage.py` holds the selection rules) | verify the archives (SHA-512); stage only the files the protocol needs |
| 2c | `sailor_02c_fix_dose.py` | rescale the one unscaled dose map (Amendment 1) |
| 3 | `sailor_03_inventory.py` | session table and baseline / follow-up selection (metadata only) |
| 4 | `sailor_04_md.py` | mean diffusivity from DTI in native space |
| 5 | `sailor_05_register.py` | map MD into each patient's MNI space |
| 6 | `sailor_06_qc.py` | scan QC and dose-free review montages; `--freeze` locks the exclusion list |
| 7 | `sailor_07_test.py` | primary test, controls, sensitivity analyses, power check, decision; refuses to run before QC is frozen |
| all | `sailor_run.sh` | runs steps 3 to 6 (`--mock` runs steps 3 to 7 on synthetic data) |
| test | `sailor_mock.py` | synthetic SAILOR-shaped dataset with a known effect or a known confounder |
| 8 | `sailor_08_afterpd_fix.py` | post-run correction: post-progression sensitivity analysis on all 22 patients |
| 9 | `sailor_09_posthoc.py` | post hoc audit checks: protocol-literal borrowed dose, fraction fix, power under other time courses |

`sailor_lib.py` and `sailor_03` to `sailor_07` are covered by the SHA-256 hashes in the pre-registration log
(`../docs/preregistration_log.md`). Any change to them must be logged as a dated amendment in `SAILOR_PREREG.md`.

## E. Batch drivers and helpers

`reproduce_all.sh` runs the whole pipeline in order, from the raw data to the paper (see `../REPRODUCE.md`).
`ants_seeded.py` makes ANTs registration and Atropos segmentation deterministic.


`run_overnight.sh` (rigid and SyN fits, sensitivity and cross-validation in sequence) and `run_proteas.sh`.
Each shell script activates the virtual environment named by `$VENV` (default `~/.venvs/mri_ode`) if it exists.
