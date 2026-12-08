# SAILOR pre-registration log

The confirmatory SAILOR analysis follows the protocol in `SAILOR_PREREG.md`. It was frozen on 2026-11-26,
before any SAILOR image was downloaded. Every later change is a dated amendment at the bottom of that file, and
each one says whether it was made before outcome data were read or before any dose correlation was computed.

This log records the SHA-256 fingerprints of the protocol and the analysis code at each stage. (The protocol calls
this record "OVERNIGHT.md", the project's working log; this file is its public extract.)

To check them:

```sh
shasum -a 256 SAILOR_PREREG.md
cat code/sailor_lib.py code/sailor_0[3-7]*.py | shasum -a 256
```

| Stage (all 2026) | `SAILOR_PREREG.md` | analysis code |
|---|---|---|
| Frozen, Nov 26, before download | `2d7fdb6dada0493936e1adb8800101dae65b4c23a67ae935fc74cd03fab4c182` | `b0dc7f10fdff756e1433538b5897b9fc3e028f09b3b69a622363fcd91fcd55b4` |
| Amendment 1 (sub-26 dose scale), Nov 27, before outcome data | `89b95d328d28d84a0731eea904144238d9a9f1c043ba81560a59d955243e9e60` | `8a4717086d3aeebec0d055f1e7bbd28cddb81622b610df110db881a4a95b35e3` |
| Amendment 2 (RANO coding, post-progression sensitivity), before outcome data | `9e35f361baf0d94a7d3e1958c2af2aba3c94bca0ce68826aa84c5fcf7f210bd6` | `c64990c3d668eebec42a420ac3d39f1b49137825a476399035097052616f0ab8` |
| Amendments 3-4 (synthetic-null lean documented; registration initialisation), before any dose correlation | `32e8f56ccb9b9b1c3f7e4a354396c2484fc598701d29bbebef43dabd0b1303a4` | `c44ac50a84128568aaad9ff3e8b0c300bf59bf723a14149465655aa1c0257364` |
| Amendment 5 (empty MNI T1 fallback), before any dose correlation | `1e6bf7685cd42420993f46d0680986c72f8b0e3cbb476899433beb5517ed693a` | `c37463f627127241a9f317a8067b942be0000bce77ff9db95a830332fa156b7b` |
| Amendment 6 (manual QC review; sensitivity without the two reviewed scans), QC frozen, before the test was run | `bdd209e678405da00d2fc9b75e486516a75cc17b10da5642e5e82b6af933fe48` | `053999ce84844049f46863e4f25f286e5bdef9adde16be457e539d39a17e4dd1` |
| Amendment 7 (fixed registration seed for reruns), Nov 28, after the run; reproducibility only | `18bde494752aa1d9bc96f5a741cef39ccba6482dacc092e67010500bc156c1da` | `5d3c6327dc31a4949544a1bbfa18a387cf71adeb1be3a4271e6a4932b83b7b7b` |

The frozen QC exclusion list (`results/sailor/qc_frozen.txt`; not released under the DUA) has SHA-256
`0a5250cdb1f7a646f792e4d4232384d79690fe7623dd68667070879e00a9915e` over its table. No scan was excluded.

**Run record.** The confirmatory test (`code/sailor_07_test.py`) was first started by mistake with a different
Python installation from the pinned environment. It was stopped during its power simulation; its log was deleted
and its output files were overwritten by the confirmatory run, without either being inspected. The reported result
is the single run in the pinned environment.

**Verifiability.** The fingerprints above were recorded in the project's dated working log. They were not deposited
with a third party (e.g. OSF), so the timeline rests on the authors' records.

**Result (2026-11-27, single run in the pinned environment):** decision **NOT CONFIRMED (adequately powered)**.
- **Primary:** mean T = −0.0018 (95% CI −0.0256 to +0.0218), sign-flip p = 0.88, 8 of 19 patients positive.
- **Mirror:** −0.0115, p = 0.28.
- **Borrowed dose:** +0.022, p = 0.08 (not significantly positive). Real (<5 Gy) minus borrowed: +0.0001.
- **Power at the CFB-GBM effect size (k = 37):** primary 0.99, mirror 0.94.
- **Sensitivity analyses** (RT start ±7 days, post-progression scans, without sub-26, without the two reviewed
  scans, unadjusted): all null.
- **Normal-appearing white-matter subset:** −0.034, p = 0.014. Under Amendment 3, a negative primary-type
  statistic is not evidence of a decrease unless the mirror test is also significantly negative, and it is not.

**Post-run correction (2026-11-27).** Amendment 2 specifies the "including post-progression scans" sensitivity
analysis for 22 patients. `sailor_07_test.py` computed it only for the 19 primary patients, leaving out three
patients whose only follow-ups are at or after progression (19 patients: −0.005, p = 0.71). It was recomputed for
all 22 patients (101 scans) with the same statistic and test (`code/sailor_08_afterpd_fix.py`): −0.004 (95% CI
−0.026 to +0.017), p = 0.76. The primary analysis and the decision are unaffected.

**Internal audit of code against protocol (2026-11-27, after the run).** Four deviations were found; none changes
the decision. Post hoc checks are in `code/sailor_09_posthoc.py`.
1. **Borrowed-dose control:** the frozen code also required donor voxels to be < 85% of the donor's prescription
   and ≥ 10 mm from the donor's tumour; the protocol text states only own EQD2 < 5 Gy.
   - As coded: +0.022, p = 0.084.
   - Protocol-literal: −0.002, p = 0.88.
2. **Decision rule:** the mirror condition (counts toward confirmation if its power is ≥ 80%) was not
   implemented. It matters only for a positive primary result.
3. **Fractions:** sub-14's resampled prescription (57.0 Gy) fell outside the 5% band around 60 Gy, so 33
   fractions were assigned instead of 30. Recomputed with 30, the primary result is unchanged (p = 0.88).
4. **Post-progression sensitivity analysis:** computed for 19 instead of 22 patients (see above). The
   post-progression scans also did not go through scan QC.

**Also noted:**
- The power check used 5000 sign flips per bootstrap resample.
- Post hoc power for a +37 effect with other time courses: 87% if present only after the end of RT; 18% if
  present only from day 70.

**Seeded rerun (Amendment 7, 2026-11-29).** The full pipeline was rerun from the archives with the seeded
registration (`code/reproduce_all.sh`). Decision: **NOT CONFIRMED (adequately powered)**, as in the confirmatory
run. Primary −0.0026 (95% CI −0.0250 to +0.0206), p = 0.83, 7 of 19 positive; mirror −0.013, p = 0.23; power at
k = 37: primary 0.99, mirror 0.92. The paper reports the confirmatory run (`results/sailor_aggregate/`).
