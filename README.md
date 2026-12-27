# Separating Signal from Shortcuts

**Negative controls for learning dose–response from brain MRI after glioblastoma radiotherapy**

Arnav Shenoy (University of Illinois Urbana-Champaign) · Ricky Savjani (Department of Radiation Oncology,
University of California, Los Angeles)

[![arXiv](https://img.shields.io/badge/arXiv-2612.14068-b31b1b.svg)](https://arxiv.org/abs/2612.14068)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

In glioblastoma, local radiation dose is highest deep in the brain, near the ventricles and the resection cavity,
so dose is correlated with anatomy. A regression model or neural network can learn a "dose–response" from
follow-up MRI that is really partial volume, registration error or ventricular change. This repository fits
conventional dose–response models on open data and tests every association with **negative controls**, such as
regressing each patient's change on *another* patient's dose map, which no radiation effect can explain.

<p align="center">
  <img src="paper/figures/fig3_controls.png" width="900" alt="Negative controls: per-patient dose slopes against the patient's own dose map versus another patient's dose map">
</p>

<sub><b>Negative controls (paper Figure 4).</b> (a–c) Median per-patient dose slope against the patient's own dose
(blue) and against another patient's dose map in tissue that received &lt; 5 Gy (orange). FLAIR fails this
control; ADC passes it; the volume association is confined to &lt; 6 mm from CSF. (d) Geometry-matched mirror
pairs attenuate the ADC effect.</sub>

## Key findings

- **CFB-GBM (144 patients, 241 follow-ups).** Conventional models find dose associations for FLAIR, local volume
  and ADC, all surviving Holm correction.
- **FLAIR and volume are shortcuts.** Both are confined to voxels within 6 mm of CSF. Borrowed dose maps reproduce
  the FLAIR effect, and in a synthetic test registration reports tissue shrinking next to enlarging ventricles as
  expanding.
- **ADC is the one candidate.** It passes the borrowed-dose control, but geometry matching attenuates it
  (+41, 95% CI −15 to 99, vs +78 ×10⁻⁶ mm²/s conventionally).
- **A CNN learns the same shortcut.** A 3D U-Net that never sees dose reproduces the FLAIR dose slope (−0.036 vs
  −0.034 observed). Held-out skill and attribution cannot tell this apart from a real effect; the anatomy-only
  control with a power check can.
- **Pre-specified test on SAILOR (19 patients, 78 follow-ups): not confirmed.** Primary statistic −0.002 (95% CI
  −0.026 to +0.022), p = 0.88. An ADC effect of the CFB-GBM size during or soon after RT is unlikely; a late
  effect is not excluded.

An audit of the public PROTEAS cohort found misplaced dose maps and swapped dates; after correction its endpoints
were null or borderline.

## Quick start

Every number in the paper is a LaTeX macro generated from the committed result files, so the paper builds with no
data and no Python:

```sh
git clone https://github.com/shenoy4365/signal-from-shortcuts.git
cd signal-from-shortcuts/paper && latexmk -pdf main.tex
```

To rerun the analysis (Python 3.12; about 12 hours on an Apple-silicon laptop):

```sh
pip install -r requirements.txt     # or requirements-lock.txt for the exact environment
zsh code/reproduce_all.sh           # CFB-GBM, PROTEAS, CNN experiment, paper
```

[`REPRODUCE.md`](REPRODUCE.md) lists every command in order, including the SAILOR pipeline and how each number in
the paper is produced.

## Repository layout

```
code/           analysis pipeline (code/README.md indexes every script)
  01_…19_       CFB-GBM pipeline, PROTEAS, paper build
  inv_*         negative controls and diagnostics
  sailor_*      SAILOR confirmatory pipeline
cnn_shortcut/   deep-learning shortcut experiment (see its README)
results/        summary outputs (CSV, JSON); SAILOR is cohort-level only
paper/          LaTeX source, figures, generated tables and main.pdf
data/README.md  how to obtain each dataset
SAILOR_PREREG.md, docs/preregistration_log.md   frozen protocol, amendments and SHA-256 fingerprints
```

## Data

No imaging data are included.

| Cohort | Role | Source | Access |
|---|---|---|---|
| CFB-GBM v4 | main cohort | TCIA, [10.7937/V9PN-2F72](https://doi.org/10.7937/V9PN-2F72) | open, CC BY 4.0 |
| PROTEAS | external audit | Zenodo record 23171182 | open, CC BY 4.0 |
| SAILOR | pre-specified confirmatory test | EBRAINS, [10.25493/D948-J3P](https://doi.org/10.25493/D948-J3P) | data-use agreement |

All CFB-GBM and PROTEAS results, including the CNN experiment, reproduce from openly downloadable data. Only
cohort-level SAILOR summaries are released (`results/sailor_aggregate/`), as the data-use agreement requires.

## Citation

```bibtex
@article{shenoy2026shortcuts,
  title   = {Separating Signal from Shortcuts: Negative Controls for Learning Dose--Response from Brain {MRI}
             After Glioblastoma Radiotherapy},
  author  = {Shenoy, Arnav and Savjani, Ricky},
  journal = {arXiv preprint arXiv:2612.14068},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.14068}
}
```

Please also cite the datasets you use (full references in `paper/refs.bib`).

## License

Code: MIT ([`LICENSE`](LICENSE)). Datasets keep their own terms: CFB-GBM and PROTEAS are CC BY 4.0; SAILOR is
under the EBRAINS data-use agreement. Questions: open an issue or email ashenoy5@illinois.edu.
