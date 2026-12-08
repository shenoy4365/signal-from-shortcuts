# CNN shortcut experiment (self-contained; delete this folder to remove it)

Question: does a deep network trained to predict follow-up FLAIR change from baseline MRI plus the dose map "learn a
dose effect", and do the paper's controls expose it as a shortcut?

Data: CFB-GBM, the same FLAIR follow-ups and analysis voxels as the paper (data/derived_inv_wm). Nothing outside
this folder is modified (except two lines in the root .gitignore).

Models (3D U-Net, patient-grouped 5-fold CV, same architecture and training for all):
- `dose`: baseline FLAIR, T1Gd, brain mask, exp(-dist_GTV/15), own planned EQD2
- `anat`: the same without dose (anatomy only)
- `borrow`: the same, with another patient's plan in the dose channel (borrowed-dose control)
Each is trained on the real targets and again with a known effect of +0.05 x (EQD2/60)^0.6 injected (power check).

Readouts (evaluate.py): held-out skill; the paper's conventional dose-slope test applied to observed change, to each
model's prediction, and to observed minus the anatomy-only prediction; and the "dose-channel effect"
(prediction minus prediction with the dose channel zeroed) for the own-dose and borrowed-dose models.

Run: `zsh cnn_shortcut/run_all.sh` (prep.py first if cache/ is empty). Results: `cnn_shortcut/results/`.

## Results (137 patients, 227 follow-ups, 30 runs; paper Table 4 and Figure 6a)

Numbers come from `results/RESULTS.txt` (seeded rerun used in the paper). Slopes are patient means of the per-scan
slope on (EQD2/60)^0.6, with patient-bootstrap 95% CIs and sign-flip p. The headline tissue is classes P and B,
the paper's analysis tissue (`pb*` rows in `RESULTS.txt`).

| readout (classes P and B) | real data (k = 0) | known effect injected (k = 0.05) |
|---|---|---|
| observed dose slope | −0.034 (95% CI −0.049 to −0.020) | shifted by the injected effect |
| anatomy-only CNN prediction slope | −0.036 (−0.047 to −0.025) | absorbs about 31% of the effect |
| observed minus anatomy-only prediction | +0.001 (−0.008 to +0.011), p = 0.81 | +0.036 (+0.027 to +0.046), p < 1e-4: 69% recovered (63 to 75%) |
| dose-network prediction slope | −0.052 (−0.063 to −0.042) | |
| borrowed-plan network prediction slope | −0.041 (−0.052 to −0.031) | |
| dose-channel effect, own plan | −0.0096 (−0.0112 to −0.0080) | +0.0432 (+0.0415 to +0.0451), a shift of about 106% of the effect |
| dose-channel effect, borrowed plan | −0.0014 (−0.0020 to −0.0009) | about 0 |
| skill r: dose model minus anatomy model | −0.0117 (0.674 vs 0.686) | −0.0152 |

By distance from CSF (real data, observed minus anatomy-only): within 6 mm +0.002 (−0.010 to +0.013, p = 0.76);
beyond 6 mm −0.003 (−0.013 to +0.009, p = 0.64).

With the baseline FLAIR-hyperintense class included (class 4, about 21% of training voxels): observed −0.021,
anatomy-only −0.022, residual +0.001 (−0.007 to +0.009, p = 0.83). Within class 4 alone the residual is +0.025
(+0.004 to +0.049, p = 0.026), which is exploratory and not corrected for multiplicity.

Reading:
1. A network that never sees dose reproduces the FLAIR "dose-response" (−0.036 vs −0.034 observed). After its
   prediction is removed, nothing is left.
2. The adjustment has power: it keeps 69% of a known +0.05 effect, so the null residual is informative. Scaled by
   this recovery, the real-data residual is compatible with FLAIR effects between about −0.011 and +0.015 at
   60 Gy EQD2 (upper bound 0.017 at the lower limit of the recovery). This bound rests on one network and one seed.
3. Given its own plan, the dose network learns a dose dependence that adds no predictive skill and that the
   anatomy adjustment says is not a real effect: a shortcut. Both plan-receiving networks predict steeper slopes
   than the data, so part of the excess is not specific to the patient's own dose.
4. Neither readout used routinely in machine learning separates a shortcut from a real effect. Attribution to the
   dose input responds to both. The skill comparison misses even the injected effect (the dose model stays below
   the anatomy model). "Dose adds no predictive skill" is therefore not evidence of no effect.
