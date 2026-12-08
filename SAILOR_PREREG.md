# SAILOR confirmatory test: pre-registration

Frozen 2026-11-26, before any SAILOR image was downloaded. At freezing time only the small metadata files had been
read (README, data descriptor, overview.tsv, missing.tsv, src-to-raw.yaml, SHA512.txt, the curation code). The
SHA-256 of this file is recorded in OVERNIGHT.md. Any later change is listed under "Amendments" at the bottom,
with its date and whether it was made before or after outcome data were seen.

## Question

Does the parenchymal ADC increase that survived the borrowed-dose control in CFB-GBM (median per-patient slope
+49 x 10^-6 mm^2/s at 60 Gy EQD2; geometry-matched mirror estimate +37, 95% CI -16 to 94) appear in an
independent cohort?

## Data

SAILOR v1 (EBRAINS, doi 10.25493/D948-J3P), used under its data-use agreement. Only these archives are used:
`rawdata_BIDS` (native T1w, FLAIR, DTI with bval/bvec) and `derivatives` (`mni2009c-n-s`: per-patient
`DoseMap.nii.gz`, masks, per-session `treatment.txt`, `raw-mni-link.tsv`). Inter-scan intervals come from the
source/raw versions, which the data descriptor says are exact. The data stay on the user's machine and are never
added to the code release or shared.

## Outcome

Scanner ADC maps exist in only 38 of 337 sessions, almost all before RT. The outcome is therefore **mean
diffusivity (MD)** from DTI. MD is the trace of the diffusion tensor divided by 3, which is the DTI equivalent of
ADC. It is computed per session with dipy, using a weighted-least-squares tensor fit on the b = 0 volumes and the
highest shell up to b = 1100 s/mm^2. MD is reported in 10^-6 mm^2/s. No susceptibility-distortion correction is
applied in the primary analysis. The same protocol is used at every session, so the distortion is shared by the
baseline and follow-up scans.

## Sessions and timing

- **Baseline:** normally the "week 0" scan. It is chosen by the first rule below that applies; patients
  without a baseline are excluded.
  1. The latest session with DTI that is not session 1 (pre-operative), is dated strictly before the first
     session labelled CRT in `treatment.txt`, and is no more than 21 days before it.
  2. If there is none, the first CRT-labelled session itself, if it has DTI. This covers a week-0 scan that is
     labelled CRT.
  3. If no session is labelled CRT, the first session with DTI from session 3 onward.
- **RT start:** taken as the baseline date.
- **Delivered fraction of the prescription at scan s:** f_s = min(1, d_s x (5/7) / N), where d_s is the days
  since baseline and N is the number of fractions. N = 30 unless the dose map's prescription implies another
  schedule; the prescription is the 98th percentile of dose inside the highest-dose region.
- **Delivered EQD2 at a voxel:** f_s x EQD2_plan(v), with alpha/beta = 2 Gy. This identity holds for equal
  fractions.
- **Follow-up scans:** every DTI session after baseline with f_s > 0, up to 26 weeks after baseline. Scans at or
  after the first RANO "progressive disease" label are excluded, if RANO labels are available.

## Space, registration and tissue

- **Analysis space:** the provided per-patient MNI space (`mni2009c-n-s`), resampled to 2 mm. The dose map and
  masks are already in this space.
- **Registration:** native MD is mapped to the session's MNI T1. The b0 image is registered rigidly (mutual
  information) to the native T1, and the native T1 is registered affinely to that session's MNI T1. The two
  transforms are composed into a single resampling (linear interpolation).
- **Brain:** voxels inside the brain mask at baseline and at the scan.
- **CSF:** baseline MD > 1500 x 10^-6 mm^2/s.
- **Parenchyma (primary tissue):** brain voxels that are not CSF, are at least 6 mm from CSF, are at least 10 mm
  from the union of all provided tumour, oedema, necrosis and enhancing masks over all included sessions, and have
  planned dose below 85% of the prescription.
- **Voxel QC:** baseline MD between 400 and 1400; |delta MD| < 1000.
- **Scan QC:** median parenchymal MD between 600 and 1100. The registered b0 and the MNI T1 must have normalised
  mutual information no more than 3 robust SDs (1.4826 x median absolute deviation) below the cohort median.
  - A low NMI marks a scan for visual review rather than excluding it automatically.
  - In the review montage, the baseline CSF outline is drawn over each follow-up. A scan is excluded if it is
    visibly misaligned against that outline.
  - The montages show no dose information.
  - The other criteria exclude scans automatically.
- **Exclusions:** scans failing QC are excluded and listed, and QC is decided without looking at dose
  correlations. Patients without a dose map, without a baseline, or without at least one follow-up are excluded.
  At least 500 voxels are required per scan.

## Primary statistic and test

For each follow-up scan s of patient i:

- **rho_is:** the distance-adjusted Spearman correlation between delta MD (scan minus baseline) and planned EQD2.
  - First, an intercept and a linear term in exp(-distance to tumour / 15 mm) are removed from delta MD by least
    squares (the same distance term as in the CFB-GBM model).
  - rho_is is then the Spearman correlation of the residual with planned EQD2.
  - A rank-on-rank adjustment is not used: dose falls off monotonically with distance from the tumour, so it would
    remove most of the dose signal. A synthetic test showed this.
- **Equivalence of dose scales:** within a scan, the delivered EQD2 is f_s times the planned EQD2. Spearman is
  scale-invariant, so rho_is is the same for planned and delivered dose.
- **Per-patient value:** T_i = sum_s f_s rho_is / sum_s f_s. Scans with little delivered dose get little weight.
- **Test:** two-sided sign-flip permutation test of mean(T_i) = 0, with 200,000 flips and alpha = 0.05.
  - The flips are stratified by schedule: patients are grouped by N, and flips are applied within groups. With one
    schedule this is the ordinary sign-flip test.
  - Reported alongside: the Wilcoxon test, the sign test, and a patient bootstrap 95% CI of the mean.

## Pre-specified controls and power check

1. **Borrowed dose:**
   - For each patient, the primary statistic is recomputed with each other patient's planned EQD2 (and that
     patient's tumour distance) in place of the patient's own.
   - It is computed only on voxels whose own planned EQD2 is < 5 Gy.
   - Per patient, the result is the mean over donors, tested as above.
   - The real statistic is also recomputed on the same < 5 Gy voxels, for comparison.
2. **Mirror:**
   - The MNI 2009c template is symmetric, so each voxel x is paired with its left-right mirror M(x). Both voxels
     must be in parenchyma and EQD2(x) > EQD2(M(x)).
   - Per scan, rho is the Spearman correlation between delta MD(x) - delta MD(M(x)) and EQD2(x) - EQD2(M(x)),
     aggregated and tested as in the primary analysis.
3. **Power:**
   - A known effect is added: delta MD += k x f_s x (EQD2_plan / 60 Gy)^0.6, with k = 37 and k = 78
     (x 10^-6 mm^2/s at 60 Gy), matching the CFB-GBM mirror and conventional estimates.
   - The primary and mirror tests are recomputed on 1,000 patient bootstrap resamples. Power is the fraction with
     p < 0.05 and the correct sign.

## Decision rule

- **Confirmed:** all three of the following hold.
  - The primary test is positive with p < 0.05.
  - The borrowed-dose statistic is not significantly positive. A shortcut through the shape of the dose
    distribution produces a positive placebo association. A real effect can leak into a negative one, because a
    patient's own low-dose tissue lies on the side where a donor with an opposite-side tumour gives high dose.
    A synthetic test with a pure true effect showed this.
  - The real statistic on the < 5 Gy voxels exceeds the borrowed-dose statistic.

  The mirror test is reported in every case. It counts toward confirmation if its power for k = 37 is at least
  80%; otherwise it is descriptive.
- **Not confirmed, with evidence against an effect of the CFB-GBM size:** the primary test has p >= 0.05 and the
  power for k = 37 is at least 80%.
- **Inconclusive:** everything else, including a significantly positive borrowed-dose statistic.

## Secondary and exploratory analyses (labelled as such)

- **Dose accrual:** the slope of rho_is on f_s within patients, for scans during RT (f_s < 1). A radiation effect
  predicts a positive slope; a static spatial confounder predicts none. A confounder that grows over the same
  weeks can also produce a positive slope (shown with synthetic data), so this analysis is supportive only.
- **Sensitivity:**
  - RT start shifted by +/- 7 days;
  - parenchyma defined by the provided normal-appearing white-matter mask instead of the MD-based definition;
  - susceptibility-distortion correction with the AP/PA pre-scans, if feasible;
  - Spearman correlation without the distance adjustment.
- **Exploratory:** FLAIR change, and the same controls applied to FLAIR.

## Implementation and testing before freezing

- **Code:** `code/sailor_*.py`. The whole chain was run end to end on synthetic SAILOR-shaped data
  (`code/sailor_mock.py`) before freezing.
- **Changes made because of those runs:** the baseline rule (an earlier wording could select the week-2 scan),
  the semi-partial distance adjustment, the one-sided borrowed-dose
  criterion, and registration QC that is one-sided and decided by visual review (an automatic rule
  excluded up to a third of the well-registered synthetic scans). No SAILOR image had been downloaded at that point.

## Amendments

1. **2026-11-27, before any outcome (DTI/MD) data were read: sub-26 dose scale.**
   - **What the data show:** the curators' `history.txt` says sub-26's dose map is unscaled (`DoseMap_unscaled`, maximum about 32,400). sub-19 has no dose map and is excluded by the existing rule.
   - **What was read:** only the dose maps (the exposure) and file listings. The other 25 maps are standard plans, with estimated prescriptions of 56-64 Gy (median 62.0) at 30 fractions.
   - **Change:** sub-26's map is multiplied by median(other prescriptions) / prescription(sub-26) = 0.0019608 (`code/sailor_02c_fix_dose.py`). The original is kept in `data/sailor/meta/`.
   - **Effect:** the primary statistic is a Spearman correlation and does not depend on this scale. The scale affects only the < 5 Gy borrowed-dose voxel set and the injected-effect sizes.
   - **Added sensitivity analysis:** the primary test with sub-26 excluded.
2. **2026-11-27, before any outcome (DTI/MD) data were read: RANO coding and the MNI-session requirement.**
   - **The problem:** `RANO.txt` holds undocumented numeric codes (1, 2, 3, 5), so the progression rule ("first RANO progressive disease label") needs a coding.
   - **Decision:** code 1 = progressive disease. Two observations support this. First, it is the terminal state in almost every patient who has follow-up until death. Second, patients first labelled 1 early in RT (days 14-28) died 4-13 months after week 0, while patients never labelled 1 had a median overall survival of about 3.5 years from week 0, against about 1.2 years for those with a 1.
   - **Effect:** with this coding, 19 patients and 78 follow-up scans are eligible. 23 scans at or after a progression label are excluded.
   - **Added sensitivity analysis:** the primary test including those scans (22 patients). The tumour union is still taken over included sessions only.
   - **Implementation detail made explicit:** a session must have a matching MNI session (`raw-mni-link.tsv`), because the registration target is that session's MNI T1. This removes 8 DTI sessions that have no MNI counterpart.
3. **2026-11-27, before any dose correlation was computed on SAILOR: known bias of the primary statistic (documentation only; no rule changes).**
   - **Synthetic test, no true effect** (10 patients, 40 follow-ups, low noise):
     - primary T = -0.046 (sign-flip p = 0.002);
     - borrowed-dose T = -0.041;
     - unadjusted Spearman = +0.007;
     - mirror = -0.002.
   - **Same test with k = 37:** primary +0.228, mirror +0.341. Both were detected.
   - **Cause:** the negative lean comes from the distance adjustment, not from the image resampling. Smoothing baseline and follow-up equally did not remove it (-0.038), so equal smoothing was considered and not adopted.
   - **Interpretation, fixed in advance:**
     - The primary test is conservative against a positive effect.
     - A significantly negative primary T is not evidence that radiation lowers MD unless the mirror test is also significantly negative.
     - Under the existing rules it yields "inconclusive".
4. **2026-11-27, at the QC stage, before any dose correlation was computed: registration initialisation (implementation fix; the protocol is unchanged).**
   - **Problem:** the first registration run misplaced MD in MNI space (median MD in the brain mask about 0). Cause: the rigid and affine fits were initialised from intensity centres of mass, and the native T1 includes skull and neck while the MNI T1 is brain-extracted.
   - **Fix:** the b0-to-T1 rigid fit now starts from identity (same-session scanner coordinates). The native T1 is skull-stripped with the mapped b0 mask before the affine fit.
   - **Unchanged:** the transforms (rigid, then affine, composed) and the interpolation are as pre-registered.
   - **Basis for the decision:** median MD in the brain and visual overlays only. No dose information was used.
5. **2026-11-27, at the QC stage, before any dose correlation was computed: empty MNI T1 files.**
   - **Problem:** sub-23's MNI T1 for MNI sessions 1-2 (raw sessions 3-4, including the baseline) is empty in the release (under 0.05% non-zero voxels). No other MNI T1 is affected.
   - **Fix:** if a session's MNI T1 is empty, the registration target is the nearest MNI session's T1 and brain mask of the same patient. All of a patient's MNI sessions share one longitudinally co-registered space. Without this fallback, sub-23 (5 follow-ups) would be lost to an objective QC failure.
   - **Logged:** both affected sessions appear in `registration_qc.csv` as "ok (MNI T1 of ses-03)".
6. **2026-11-27, at the QC stage, before any dose correlation was computed: manual review of the two flagged scans.**
   - **Review:** two scans were flagged for review by low NMI (sub-18 ses-04, sub-24 ses-08). The reviewer (A.S.) and the analyst both judged that the baseline ventricle outline sits on the follow-up ventricles in both. Neither is visibly misaligned, so neither is excluded. In sub-18 ses-04 the frontal brain-edge outline extends a few mm past the follow-up's brain edge, which makes it borderline.
   - **Added sensitivity analysis:** the primary test with both flagged scans excluded (`T_excl_review`). The decision rule is unchanged and uses the primary analysis.
   - **Basis for the decision:** the dose-free montages only.
7. **2026-11-28, after the confirmatory run (reproducibility only; the confirmatory result is unchanged).**
   - **Problem:** the rigid and affine registrations in `code/sailor_05_register.py` sample the metric at random points. They ran multithreaded without a fixed seed, so a rerun does not give bit-identical MD maps. (A `random_seed=` keyword to `ants.registration()` is silently ignored by antspyx 0.6.3.)
   - **Change:** these registrations now use a fixed seed (`ants.config._random_seed = 1`) on one ITK thread, so reruns are bit-identical. Transforms, metrics, interpolation and every analysis rule are unchanged.
   - **Status of the result:** the confirmatory result remains the single run of 2026-11-27 with its QC review (Amendment 6). The seeded rerun below is a reproducibility check, not a second test.
   - **Seeded rerun from the archives (2026-11-29):** decision **NOT CONFIRMED (adequately powered)**, as before.
     - Same inputs: staged files byte-identical to the original staging; the same 19 patients and 78 follow-up scans.
     - Primary −0.0026 (95% CI −0.0250 to +0.0206), p = 0.83, 7 of 19 positive.
     - Mirror −0.013, p = 0.23. Borrowed dose +0.022, p = 0.061.
     - Power at k = 37: primary 0.99, mirror 0.92.
     - QC: no scan was flagged for review by low NMI, against two in the original run. The flag depends on the registration, which changed with the seed.
