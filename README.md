# Separating Signal from Shortcuts

**Negative controls for learning dose–response from brain MRI after glioblastoma radiotherapy**

Arnav Shenoy (University of Illinois Urbana-Champaign) · Ricky Savjani (Department of Radiation Oncology,
University of California, Los Angeles)

- **Paper:** [`paper/main.pdf`](paper/main.pdf) (arXiv link to be added)
- **Repository:** <https://github.com/shenoy4365/signal-from-shortcuts>
- **Code license:** MIT ([`LICENSE`](LICENSE))
- **Data:** open (CFB-GBM, PROTEAS) or under a data-use agreement (SAILOR). No data are redistributed here.

---

## Contents

1. [What this paper is about](#what-this-paper-is-about)
2. [Main findings](#main-findings)
3. [Repository layout](#repository-layout)
4. [Quick start: check the paper without any data](#quick-start-check-the-paper-without-any-data)
5. [Installation](#installation)
6. [Data access](#data-access)
7. [Reproducing the results](#reproducing-the-results)
8. [Where each figure and table comes from](#where-each-figure-and-table-comes-from)
9. [The pre-specified SAILOR test and how to verify it](#the-pre-specified-sailor-test-and-how-to-verify-it)
10. [Reproducibility notes](#reproducibility-notes)
11. [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

---

## What this paper is about

Follow-up MRI after brain radiotherapy (RT) is hard to read, because treatment itself changes the image. A
voxel-wise model of the "expected" normal-tissue change at a given local dose could serve as a reference against
which unexpected change, such as tumor growth, is judged. Several studies learn such dose–response relationships
from routine imaging.

In glioblastoma (GBM) this is risky. The dose is highest deep in the brain, around the tumor and near the
ventricles, so local dose is correlated with depth, distance to cerebrospinal fluid (CSF), laterality and distance
to the resection cavity. Many changes unrelated to radiation vary along exactly these axes:

- partial volume at CSF boundaries,
- ventricular enlargement and relief of mass effect,
- registration error near the ventricles and the cavity,
- residual intensity non-uniformity.

A regression model or a neural network can therefore learn a dose–response that is really anatomy. In machine
learning this is called *shortcut learning*; in spatial statistics, *spatial confounding*. Patient-level
inference and patient-grouped cross-validation protect against pseudo-replication and overfitting, but **not**
against this confounding.

This repository contains an open, reproducible pipeline that fits conventional dose–response models and then
tests each association with **negative controls**:

| Control | Idea | What a genuine dose effect must do |
|---|---|---|
| **Borrowed dose** | Regress each patient's change on *other* patients' dose maps, using only tissue that received < 5 Gy | Vanish: a borrowed plan shares the typical GBM dose shape but not this patient's radiation |
| **Mirror (contralateral homolog) pairs** | Compare each voxel with its left–right twin, which shares depth, height and distance from the midline | Survive the geometry matching |
| **Anatomy-pattern subtraction** | Remove what anatomy alone predicts (gradient boosting, or a CNN with no dose input), learned from other patients' low-dose tissue | Survive |
| **Injected-signal power checks** | Add a known synthetic effect and rerun the control | Be recovered, which shows that a null after the control is informative |
| **CSF restriction** | Repeat the test ≥ 6 mm from CSF | Persist away from fluid boundaries |
| **Synthetic deformations** | Apply known deformations to a real brain and rerun the registration | Be recovered without spurious volume change |
| **Tissue-class audit** | Check what the segmentation classes actually contain | – |

The conventional models are patient-level dose slopes with sign-flip permutation tests, and a Bayesian population
kinetic model of dose and time (NumPyro).

## Main findings

**CFB-GBM (open; 144 patients, 241 follow-up scans; ADC in 60 patients)**

- Conventional models find dose associations for **FLAIR**, **local volume** (log-Jacobian) and **ADC**. All
  survive Holm correction with the primary sign-flip test.
- The tissue-class audit shows that the k-means classes are not gray and white matter. Class **P** is mostly
  deep parenchyma; class **B** is a CSF-boundary partial-volume class.
- **FLAIR (class B):** a CSF partial-volume artifact.
  - It is confined to voxels within 6 mm of CSF.
  - Borrowed dose maps reproduce dose-shaped FLAIR structure.
  - A CSF-proximity adjustment removes it completely, while still detecting an injected effect.
- **Local volume (class B):** most likely registration behavior at CSF boundaries.
  - It is confined to within 6 mm of CSF.
  - It disappears with single depth or ventricle covariates.
  - In a synthetic test, the registration reports tissue that shrinks next to enlarging ventricles as expanding,
    and turns a pure intensity change into apparent volume change.
- **ADC (class P):** the one candidate effect.
  - It passes the borrowed-dose control.
  - Geometry matching attenuates it: the mirror-pair estimate is +41 (95% CI −15 to 99) against +78 ×10⁻⁶ mm²/s
    conventionally. The difference is not significant, so the effect is neither confirmed nor excluded on
    CFB-GBM alone.
- **Design analysis:** one or two follow-ups per patient cannot identify the time course, α/β, or predictors of
  between-patient sensitivity.

**PROTEAS (external audit; open)**

- An audit of this public radiosurgery cohort found misplaced dose maps, mixed treatment courses and swapped
  dates.
- After correction, the FLAIR, T1 and volume endpoints were null or borderline.

**Deep-learning shortcut experiment ([`cnn_shortcut/`](cnn_shortcut/README.md))**

- A 3D U-Net trained to predict FLAIR change learns the same shortcut.
- A network that **never sees dose** reproduces the FLAIR dose slope (−0.036 against −0.034 observed). After its
  prediction is subtracted, nothing is left (+0.001, 95% CI −0.008 to +0.011).
- The subtraction keeps about 69% of a known injected effect.
- The network given the real dose map learns a dependence on it that adds no predictive skill.
- Neither held-out skill nor attribution to the dose input separates the shortcut from a real effect. Only the
  anatomy-only negative control, together with its power check, does.

**SAILOR (pre-specified confirmatory test; EBRAINS)**

- Tests the candidate ADC effect as mean diffusivity (MD) in an independent, densely sampled glioma cohort: 19
  patients, 78 follow-ups.
- **Decision: not confirmed, with evidence against an effect of the CFB-GBM size.**
  - Primary statistic −0.002 (95% CI −0.026 to +0.022), sign-flip p = 0.88.
  - Mirror test −0.011 (p = 0.28).
- **Power for an effect of +37 ×10⁻⁶ mm²/s depends on when the effect appears:**
  - 99% if it builds with the delivered dose (pre-specified);
  - 87% if it is present only after RT ends (post hoc);
  - 18% if it appears only from day 70 (post hoc).
- An effect of that size during or soon after RT is therefore unlikely. A late effect is not excluded.

## Repository layout

```
.
├── README.md                  this file
├── REPRODUCE.md               complete ordered command list, from raw data to the PDF
├── SAILOR_PREREG.md           frozen protocol of the confirmatory test, with dated amendments
├── LICENSE                    MIT (code only)
├── CITATION.cff               citation metadata
├── requirements.txt           direct Python dependencies (pinned)
├── requirements-lock.txt      every installed package, exact versions
├── code/                      analysis pipeline; code/README.md indexes every script
│   ├── 01_ … 19_              CFB-GBM pipeline, PROTEAS, paper build
│   ├── inv_*                  negative controls and diagnostic investigations
│   ├── sailor_*               SAILOR confirmatory pipeline
│   └── paper_numbers/         modules that turn result files into LaTeX number macros
├── cnn_shortcut/              self-contained deep-learning shortcut experiment (see its README)
│   └── results/               per-scan metrics and summaries behind the CNN numbers
├── data/README.md             how to obtain each dataset (no data are included)
├── docs/
│   └── preregistration_log.md SHA-256 fingerprints of the SAILOR protocol and code at each stage
├── paper/                     LaTeX sources, figures, generated tables/number macros and main.pdf
└── results/                   summary outputs written by the pipeline (CSV, JSON, figures)
    ├── aim1_*                 conventional models: kinetic fits, α/β profiles, sensitivity, cross-validation
    ├── investigations/        negative controls (volume, mirror, white-matter/FLAIR, kinetics, statistics)
    ├── paper/                 Table 1 source
    └── sailor_aggregate/      cohort-level SAILOR summaries only (no patient-level values)
```

The `aim1_` prefix is a historical folder name for the conventional dose–response models.

## Quick start: check the paper without any data

Every number in the paper is a LaTeX macro generated from the result files in this repository. Nothing is typed
in by hand. The figures and generated tables are committed, so the paper compiles with no data and no Python:

```sh
git clone https://github.com/shenoy4365/signal-from-shortcuts.git
cd signal-from-shortcuts/paper
latexmk -pdf main.tex
```

To trace a number, search for its macro in `paper/numbers.tex`, `paper/numbers_inv.tex` or
`paper/numbers_ext.tex`. Then look up the script that writes it (see
[Where each figure and table comes from](#where-each-figure-and-table-comes-from)). That script names the result
file it reads.

## Installation

The analyses were developed and run on macOS (Apple silicon) with Python 3.12. Linux works the same way once zsh
is installed; the `.sh` drivers use zsh.

```sh
python3.12 -m venv ~/.venvs/mri_ode
source ~/.venvs/mri_ode/bin/activate
pip install -r requirements.txt          # or requirements-lock.txt for the exact environment
```

- ANTs registration and segmentation come from `antspyx`; no separate ANTs installation is needed.
- The CFB-GBM download needs the IBM Aspera CLI: `gem install aspera-cli && ascli config transferd install`.
- Building the paper needs a TeX distribution with `latexmk`.
- The shell drivers activate `$VENV` (default `~/.venvs/mri_ode`) if it exists.
- The CNN experiment runs on CUDA, Apple MPS or CPU.

## Data access

No imaging data are included. [`data/README.md`](data/README.md) explains how to obtain each cohort, which
metadata files are needed, and which script writes which folder.

| Cohort | Role | Source | Access |
|---|---|---|---|
| **CFB-GBM** v4 | main cohort | TCIA, DOI [10.7937/V9PN-2F72](https://doi.org/10.7937/V9PN-2F72) | open, CC BY 4.0 |
| **PROTEAS** | external audit | Zenodo record 23171182 | open, CC BY 4.0 |
| **SAILOR** | pre-specified confirmatory test | EBRAINS, DOI [10.25493/D948-J3P](https://doi.org/10.25493/D948-J3P) | data-use agreement |

Every CFB-GBM and PROTEAS result, including the CNN experiment, can be reproduced from openly downloadable data
without any access request.

**SAILOR data-use agreement.** No SAILOR image, derived array or patient-level result is included in this
repository, and none may be committed. `.gitignore` excludes `data/`, `ebrain/` and `results/sailor/`.
`results/sailor_aggregate/` holds only the cohort-level numbers quoted in the paper (means, confidence intervals,
p-values, counts and power). With them the paper builds without SAILOR access.

## Reproducing the results

**[`REPRODUCE.md`](REPRODUCE.md) is the complete, ordered command list**, including every option variant the
paper uses. One driver runs all of it:

```sh
zsh code/reproduce_all.sh      # CFB-GBM, PROTEAS, CNN, paper (SAILOR numbers from the released summaries)
SAILOR_DER_TAR=<derivatives.tar.bz2> SAILOR_RAW_TAR=<rawdata_BIDS.tar.bz2> zsh code/reproduce_all.sh   # also SAILOR
```

The driver logs each step to `logs/repro/`, skips finished steps (so it can be restarted) and stops at the first
failure. Run every command from the repository root. The main stages are:

### 1. CFB-GBM preprocessing

```sh
python code/01_cfb_download_compact.py --workers 4   # TCIA download, 2 mm block averaging
python code/02a_n4_tissue.py --workers 6             # N4 bias correction, 4-class tissue segmentation
python code/08_syn_register.py --workers 5           # SyN deformable registration, log-Jacobian
python code/02_voxel_tables.py                       # voxel and bin tables, rigid alignment
python code/02_voxel_tables.py --syn                 # voxel and bin tables, deformable registration
```

### 2. Conventional dose–response models

```sh
python code/03_descriptive.py
python code/04_kinetic_model.py --outcome adc --exclude-target --ab 2 --tissue gm --shape power
python code/05_alpha_beta_profile.py
python code/16_patient_slopes.py
zsh code/run_overnight.sh    # all outcome × tissue fits (rigid and SyN), sensitivity analyses, cross-validation
```

In the code, tissue `gm` is class P and `wm` is class B. These are the original labels, which the tissue-class
audit showed to be wrong.

### 3. Negative controls

```sh
# white-matter / FLAIR family: strata, mechanism, field recovery, borrowed dose, anatomy adjustment
python code/inv_wm_01_build.py --workers 3
for s in 02_strata 03_tissue_qc 04_anat 05_mechanism 06_field_recovery 08_placebo 09_placebo_cross \
         10_anatadj 11_figures 12_logjac_real; do python code/inv_wm_$s.py; done
# mirror (contralateral homolog) family
python code/inv_mirror_01_register.py && python code/inv_mirror_02_pairs.py --workers 3
python code/inv_mirror_03_summary.py && python code/inv_mirror_04_contrast.py
```

The volume (`inv_vol_*`), kinetics (`inv_kinetics_*`) and statistical-review (`inv_stats_*`) families are
independent of each other. Each script's docstring lists its inputs and outputs.

### 4. External cohort

```sh
python code/14_proteas.py --workers 3
```

### 5. Deep-learning shortcut experiment

```sh
python cnn_shortcut/prep.py          # builds cnn_shortcut/cache/ from the CFB-GBM arrays
python cnn_shortcut/classes.py       # adds each analysis voxel's baseline tissue class
zsh cnn_shortcut/run_all.sh          # 3 models × 2 conditions × 5 folds, then evaluate.py
```

This takes about 4 hours on an M-series Mac with two runs in parallel. Results are written to
`cnn_shortcut/results/`.

### 6. SAILOR confirmatory test (needs the data-use agreement)

```sh
zsh code/sailor_run.sh --mock /tmp/sailor_mock 37   # optional: whole chain on synthetic data with a known effect
python code/sailor_02c_fix_dose.py                  # after staging (see data/README.md)
zsh code/sailor_run.sh                              # inventory, MD, registration, dose-free QC montages
# review results/sailor/qc_png/; list misaligned scans in results/sailor/qc_manual_exclude.csv
python code/sailor_06_qc.py --freeze
python code/sailor_07_test.py                       # refuses to run unless the QC list is frozen
python code/sailor_08_afterpd_fix.py                # post-run correction: post-progression analysis, 22 patients
python code/sailor_09_posthoc.py                    # post hoc checks quoted in the paper
```

### 7. Paper

```sh
zsh code/15_build_paper.sh     # tables, figures and number macros, then latexmk -> paper/main.pdf
```

This step needs the processed data, because Figures 2 and 3 are drawn from the imaging arrays. To compile the
paper without data, see the [Quick start](#quick-start-check-the-paper-without-any-data).

**Compute.** The full run took about 12 hours on an Apple-silicon laptop. The slowest steps were the CFB-GBM
download (about 3 hours, limited by the network), the negative-control investigations (about 3 hours) and the CNN
experiment (about 3.7 hours).

## Where each figure and table comes from

Figure and table numbers are those of `paper/main.pdf`. Some figure file names predate the cohort-flow figure
and are off by one.

| Paper item | File | Produced by |
|---|---|---|
| Figure 1 (cohort flow) | drawn in `paper/main.tex` (TikZ) | counts from `13_paper_numbers.py` |
| Figure 2 (analysis design, one patient) | `paper/figures/fig1_example.pdf` | `12_paper_figures.py` |
| Figure 3 (change vs local EQD2) | `paper/figures/fig2_descriptive.pdf` | `12_paper_figures.py` |
| Figure 4 (negative controls) | `paper/figures/fig3_controls.pdf` | `17_paper_controls_figure.py` |
| Figure 5 (cross-validation) | `paper/figures/fig4_cv.pdf` | `12_paper_figures.py` |
| Figure 6 (CNN experiment, SAILOR test) | `paper/figures/fig5_cnn_sailor.pdf` | `18_paper_cnn_sailor.py` |
| Figure 7 (tissue-class audit) | `paper/figures/figS_classes.pdf` | `17_paper_controls_figure.py` |
| Figure 8 (synthetic Jacobian) | `paper/figures/figS_jacobian.pdf` | `inv_vol_synthetic_jac.py` |
| Figure 9 (follow-up timing) | `paper/figures/figS_design_times.png` | `inv_kinetics_01_design.py` |
| Figure 10 (α/β profiles) | `paper/figures/figS1_alpha_beta.png`, `figS1b_alpha_beta.png` | `05_alpha_beta_profile.py` |
| Table 1 (cohort) | `paper/table1_cohort.tex` | `09_cohort_table.py` |
| Table 2 (conventional slopes) | `paper/table3_slopes.tex` | `13_paper_numbers.py` (from `16_patient_slopes.py`) |
| Table 9 (kinetic-model parameters) | `paper/table2_params.tex` | `13_paper_numbers.py` |
| Tables 3–8, 10 | in `paper/results.tex`, `paper/appendix_results.tex`, `paper/main.tex` | values are macros from the scripts below |

The number macros come from three scripts:

- `numbers.tex` is written by `13_paper_numbers.py` (cohort, conventional models, design analysis);
- `numbers_inv.tex` is written by `19_paper_numbers_inv.py` (negative controls and running text; modules in
  `code/paper_numbers/`);
- `numbers_ext.tex` is written by `18_paper_cnn_sailor.py` (CNN experiment and SAILOR).

`code/15_build_paper.sh` runs them in the right order.

## The pre-specified SAILOR test and how to verify it

- **The protocol.** [`SAILOR_PREREG.md`](SAILOR_PREREG.md) contains the outcome, tissue, primary statistic,
  controls, power check and a three-way decision rule (confirmed / not confirmed / inconclusive). It was written,
  validated on synthetic data and frozen before any SAILOR image was downloaded.
- **Amendments and deviations.** Every amendment is dated in that file and says whether it was made before
  outcome data were read or before any dose correlation was computed. Deviations found after the run are
  disclosed in the paper (Appendix D) and in [`docs/preregistration_log.md`](docs/preregistration_log.md).
- **Fingerprints.** The log records SHA-256 fingerprints of the protocol and the analysis code at each stage. To
  check that the released files match the final recorded stage (Amendment 7):

```sh
shasum -a 256 SAILOR_PREREG.md
# expected: 18bde494752aa1d9bc96f5a741cef39ccba6482dacc092e67010500bc156c1da
cat code/sailor_lib.py code/sailor_0[3-7]*.py | shasum -a 256
# expected: 5d3c6327dc31a4949544a1bbfa18a387cf71adeb1be3a4271e6a4932b83b7b7b
```

- **Blinding.** Visual QC used montages without dose, and `sailor_07_test.py` refuses to run until the QC list is
  frozen and fingerprinted.
- **Limitation.** The fingerprints were recorded in the authors' dated project log, not deposited with a third
  party such as OSF, so the timeline rests on our own records. The paper says so.

## Reproducibility notes

- **End-to-end rerun.** `code/reproduce_all.sh` was run in a fresh copy of the repository, with a fresh
  environment and only the raw data. The released results are from that run.
- **Determinism.** Every random step is seeded, including ANTs registration and Atropos segmentation (via
  `code/ants_seeded.py`) and MCMC (paper Appendix B). Recomputing each random step (tissue labels, SyN, mirror
  and SAILOR registration, PROTEAS preprocessing, MCMC) on the same platform gave bit-identical outputs. `requirements-lock.txt` pins
  every package.
- **Unit of inference.** All tests use the patient as the unit. All cross-validation and CNN folds split by
  patient, never by scan or voxel.
- **Exploratory vs confirmatory.** All CFB-GBM analyses are exploratory. Some controls were designed after the
  first results were seen. The SAILOR test is the only pre-specified analysis.
- **Known limitations.** These are listed in the paper's Discussion: 2 mm resolution, non-anatomical tissue
  classes, a one-patient synthetic registration test, a CNN experiment with one architecture and one seed, and a
  small confirmatory cohort sampled mainly during and just after RT.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{shenoy2026shortcuts,
  title   = {Separating Signal from Shortcuts: Negative Controls for Learning Dose--Response from Brain {MRI}
             After Glioblastoma Radiotherapy},
  author  = {Shenoy, Arnav and Savjani, Ricky},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/shenoy4365/signal-from-shortcuts}
}
```

Please also cite the datasets you use: CFB-GBM (TCIA), PROTEAS (Zenodo) and SAILOR (EBRAINS). Their full
references are in `paper/refs.bib`. Citation metadata for GitHub is in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

We thank the teams behind the CFB-GBM, PROTEAS and SAILOR collections for making their imaging, dose and
clinical data available, and The Cancer Imaging Archive, Zenodo and EBRAINS for hosting them. This research
received no specific external funding.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The datasets keep their own licenses and
terms of use: CFB-GBM and PROTEAS are CC BY 4.0, and SAILOR is under the EBRAINS data-use agreement.

Questions and issues: please open a GitHub issue, or contact Arnav Shenoy (ashenoy5@illinois.edu).
