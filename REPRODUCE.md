# Reproducing every result from scratch

This is the complete, ordered command list, from an empty `data/` folder to `paper/main.pdf`. **One command runs
all of it:**

```sh
zsh code/reproduce_all.sh                    # CFB-GBM, PROTEAS, CNN, paper (SAILOR numbers from released summaries)
SAILOR_DER_TAR=<derivatives.tar.bz2> SAILOR_RAW_TAR=<rawdata_BIDS.tar.bz2> zsh code/reproduce_all.sh   # also SAILOR
```

The driver logs each step to `logs/repro/<step>.log`, skips finished steps (so it can be restarted) and stops at
the first failure. The sections below list the same commands step by step.

- Run every command from the repository root.
- Each script's docstring lists its inputs and outputs, and `code/README.md` indexes the scripts.
- Set up the environment first, as described under Installation in `README.md`.

**Shell note:** the `.sh` drivers use zsh, which is the default on macOS. On Linux, install it with
`apt install zsh` or similar.

**Compute time** of the full run on an Apple-silicon laptop (`WORKERS=5`), about 12 hours in all:
- CFB-GBM download and resampling: about 3 hours (network-bound).
- Preprocessing and SyN registration: about 25 minutes.
- Conventional models: about 50 minutes.
- Negative controls and investigations (steps 3a-3e): about 3 hours; the kinetics simulations are the slowest.
- PROTEAS: about 15 minutes.
- CNN experiment: about 3.7 hours.
- SAILOR: about 40 minutes, most of it streaming the archives.

**Two ways to check the paper:**
- **From the released results.** `results/`, `cnn_shortcut/results/` and `results/sailor_aggregate/` hold the
  outputs behind every number. The LaTeX sources compile directly (`cd paper && latexmk -pdf main.tex`).
- **From the raw data.** Follow steps 0 to 7 below.

---

## 0. Data

Get the data as described in `data/README.md`:
- **CFB-GBM:** download the metadata TSVs into `data/cfb_gbm_metadata/` first; step 1 needs them.
- **PROTEAS:** zip files plus the clinical `.xlsx` go in `data/proteas_raw/`.
- **SAILOR:** only if you have your own EBRAINS access under its data-use agreement.

## 1. CFB-GBM preprocessing

```sh
python code/01_cfb_download_compact.py --workers 4   # TCIA download (Aspera), 2 mm resampling
python code/02a_n4_tissue.py --workers 6             # N4 + 4-class tissue labels
python code/08_syn_register.py --workers 5           # SyN registration, log-Jacobian
python code/02_voxel_tables.py                       # voxel/bin tables, rigid
```

The SyN tables (`02_voxel_tables.py --syn`) are built by `run_overnight.sh` in step 2.

## 2. Conventional models

```sh
zsh code/run_overnight.sh          # SyN tables; kinetic fits (rigid + SyN); predictors; sensitivity; SyN CV
python code/11_sensitivity.py --outcome adc --tissue gm --shape power   # all configurations (base, csf6, no_pd, dist20, ab3, syn, ...)
python code/07_model_comparison.py --outcome adc --tissue gm            # rigid cross-validation (Figure 5a)
python code/07_model_comparison.py --outcome adc --tissue wm
python code/05_alpha_beta_profile.py
python code/16_patient_slopes.py                                         # patient-level slopes, sign-flip, Holm
```

## 3. Negative controls and investigations

### 3a. White-matter ADC / FLAIR family

```sh
python code/inv_wm_01_build.py --workers 3
for s in 02_strata 03_tissue_qc 04_anat 05_mechanism 06_field_recovery 08_placebo 09_placebo_cross \
         10_anatadj; do python code/inv_wm_$s.py; done
python code/inv_wm_09_placebo_cross.py --logjac            # borrowed dose for the volume endpoint (Figure 4c)
python code/inv_wm_10_anatadj.py --inject                  # power check of the anatomy adjustment
python code/inv_wm_10_anatadj.py --features geom
python code/inv_wm_10_anatadj.py --features csf
python code/inv_wm_10_anatadj.py --features csf --inject
python code/inv_wm_11_figures.py
python code/inv_wm_12_logjac_real.py
python code/inv_wm_13_inject_recovery.py    # recovery ratios of the injected effect
```

- `inv_wm_05`, `06` and `08` are diagnostics that the paper does not cite. They are kept for completeness.
- `inv_wm_07_kinetic.py` (stratum-wise kinetic fits) is optional. It is not cited in the paper. To run it:
  `XLA_FLAGS=--xla_force_host_platform_device_count=3 python code/inv_wm_07_kinetic.py DEEP:adc DEEP:fl_orig DEEP_N:adc GMlike:adc WMlike:adc`

### 3b. Mirror (homologous-voxel) family

```sh
python code/inv_mirror_01_register.py
python code/inv_mirror_02_pairs.py --workers 3
python code/inv_mirror_03_summary.py
python code/inv_mirror_04_contrast.py
```

### 3c. Kinetics / design family (needs the SyN ADC posterior from step 2)

```sh
source results/investigations/kinetics/env.sh        # thread settings used for the released runs
python code/inv_kinetics_01_design.py
python code/inv_kinetics_02_realcv.py
python code/inv_kinetics_03_sim.py --truth fitted --reps 6
python code/inv_kinetics_03_sim.py --truth static --reps 6
python code/inv_kinetics_04_alphabeta.py
python code/inv_kinetics_05_ceiling.py
```

`inv_kinetics_06_scanre.py` and `inv_kinetics_07_gamma_amp.py` are exploratory. They were not run for the paper.

### 3d. Statistical-review family (order matters)

```sh
python code/inv_stats_features.py
python code/inv_stats_baseline.py
for v in base n4 n16 n1 scanre cov_norm cov_hs add add_cov add_scanre add_n16; do
  python code/inv_stats_run.py $v --full --cv --warmup 800 --samples 800
done
python code/inv_stats_bootstrap.py base --B 50
python code/inv_stats_bootstrap.py add --B 50
python code/inv_stats_ppc.py
python code/inv_stats_figures.py
python code/inv_stats_arm_fit.py
python code/inv_stats_outcomes.py            # must run after "inv_stats_run.py add --full"
python code/inv_stats_confound.py            # needs data/derived_syn/bins_csf6.parquet (from step 2)
python code/inv_stats_predictor_multiverse.py
python code/inv_stats_slopes.py              # needs 16_patient_slopes.py output
python code/inv_stats_family.py
python code/inv_stats_by_arm.py              # per-arm slope tests (stats/by_arm.txt)
python code/inv_stats_model_table.py         # model-variant summary (stats/model_comparison_table.csv)
```

### 3e. Volume family, CFB-GBM part

```sh
python code/inv_vol_cfb_features.py --workers 3
python code/inv_vol_cfb_analysis.py
python code/inv_vol_cfb_depth.py
python code/inv_vol_cfb_adc_depth.py
python code/inv_vol_cfb_intensity.py
python code/inv_vol_cfb_hemi.py
python code/inv_vol_cfb_global.py            # needs inv_vol_cfb_hemi.py output
python code/inv_vol_synthetic_jac.py 3
python code/inv_vol_synthetic_jac.py 3 ventricle intensity_up ventricle_fs1.5   # must come second (appendix figure)
```

## 4. PROTEAS (external cohort) and its volume checks

```sh
python code/14_proteas.py --workers 3
zsh code/run_proteas_fits.sh                 # kinetic fits and CV for the PROTEAS endpoints
python code/inv_vol_proteas_qc.py --workers 3
python code/inv_vol_proteas_shell.py --margin 2
python code/inv_vol_proteas_shell.py --margin 6
python code/inv_vol_proteas_tissue_agree.py
```

## 5. Deep-learning shortcut experiment

```sh
python cnn_shortcut/prep.py
zsh cnn_shortcut/run_all.sh                  # 3 models x 2 conditions x 5 folds; then classes.py and evaluate.py
```

## 6. SAILOR confirmatory test (needs your own EBRAINS access)

```sh
zsh code/sailor_run.sh --mock /tmp/sailor_mock 37   # optional self-test on synthetic data (expect "CONFIRMED")
python code/sailor_02b_stream.py --tar <path>/derivatives.tar.bz2 --kind der   # or: zsh code/sailor_01_unpack.sh <folder>
python code/sailor_02b_stream.py --tar <path>/rawdata_BIDS.tar.bz2 --kind raw
python code/sailor_02c_fix_dose.py
zsh code/sailor_run.sh                              # inventory, MD, registration, QC montages
# review results/sailor/qc_png/ (no dose shown); list misaligned scans in results/sailor/qc_manual_exclude.csv
python code/sailor_06_qc.py --freeze
python code/sailor_07_test.py                       # confirmatory test; refuses to run unless QC is frozen
python code/sailor_08_afterpd_fix.py                # post-run correction (post-progression scans, 22 patients)
python code/sailor_09_posthoc.py                    # post hoc checks
```

## 7. Paper

```sh
zsh code/15_build_paper.sh
grep -c 'tbd{pending}' paper/numbers*.tex   # must print 0 for each file (reproduce_all.sh checks this)
```

- **Why the grep:** `13_paper_numbers.py` turns a missing input into a red "pending" in the PDF instead of
  stopping. `15_build_paper.sh` stops at any failing step, and the driver fails if any number is pending.
- **Without SAILOR access:** `18_paper_cnn_sailor.py` reads the released cohort-level summaries in
  `results/sailor_aggregate/`.

---

## How the numbers in the paper are produced

Every result number in the paper text, tables and captions is a LaTeX macro written by code. None is typed in by
hand.

| Macro file | Written by | Contents |
|---|---|---|
| `paper/numbers.tex` | `code/13_paper_numbers.py` | conventional models, cohort, PROTEAS counts |
| `paper/numbers_inv.tex` | `code/19_paper_numbers_inv.py` (modules in `code/paper_numbers/`) | negative controls, mirror, statistics review, kinetics, volume, and the numbers quoted in the running text |
| `paper/numbers_ext.tex` | `code/18_paper_cnn_sailor.py` | CNN experiment and SAILOR |

Each generator reads only result files (and, for a few values, the voxel tables in `data/`), and fails loudly if
an input is missing. The only numbers left as literals are design constants (prescriptions, thresholds, injected
effect sizes, numbers of resamples), the frozen SAILOR protocol constants (k = 37 and 78), and dataset facts
stated by the data providers (e.g. 264 CFB-GBM patients).

## Determinism

The pipeline gives bit-identical results when rerun on the same platform:

- **ANTs registration:**
  - SyN (`SyNOnly`, Mattes metric, dense sampling) is deterministic as configured.
  - Rigid and affine registrations sample the metric at random points. In `inv_mirror_01` and `sailor_05` they
    run with a fixed seed (`code/ants_seeded.py`) on one ITK thread.
    - With a seed alone, a multithreaded run still varies.
    - A `random_seed=` keyword to `ants.registration()` is silently ignored by antspyx 0.6.3.
- **Atropos segmentation:** `02a_n4_tissue.py` and `14_proteas.py` use `code/ants_seeded.py`, which passes
  Atropos's fixed-seed option. `ants.atropos()` seeds from the clock and drops that option for multi-image input.
- **NumPy, JAX, scikit-learn and PyTorch:** all seeded. CNN training on Apple MPS was checked to be repeatable.

Across platforms (another CPU architecture, a GPU instead of MPS, a different BLAS), floating-point results can
differ in the last digits. Use `requirements-lock.txt` to pin every package.

The SAILOR confirmatory result is the original run of 2026-11-27, which used unseeded registration and a QC review
by eye. Amendment 7 in `SAILOR_PREREG.md` adds the fixed seed for reruns and reports the seeded rerun, which gives
the same decision. The paper's SAILOR numbers always come from the released confirmatory aggregate
(`results/sailor_aggregate/`). A rerun with SAILOR access does not overwrite it: `18_paper_cnn_sailor.py` writes
the rerun's aggregate and a side-by-side comparison to `results/sailor/rerun_aggregate/` instead.
