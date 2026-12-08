# Data

No imaging data are included in this repository. Everything under `data/` except this file is ignored by git.
Each dataset is downloaded by the user from its original source. The scripts then write their outputs into the
folders listed below.

## 1. CFB-GBM (main cohort; open)

- **Source:** The Cancer Imaging Archive (TCIA), collection CFB-GBM, version 4. DOI:
  [10.7937/V9PN-2F72](https://doi.org/10.7937/V9PN-2F72). Please cite the collection and TCIA as their data-usage
  policy requires.
- **What is used:** for every patient with an RT dose map, the T1Gd, FLAIR, ADC, GTV and brain mask at the
  pre-RT, first and second follow-up timepoints, the planned RT dose, and the clinical / treatment / RANO tables.
- **Download:** `python code/01_cfb_download_compact.py --workers 4`. This needs the IBM Aspera CLI:
  `gem install aspera-cli && ascli config transferd install`. The script downloads only the files listed
  above, averages them to 2 mm isotropic and deletes the raw NIfTI files. The end result takes a few GB.
- **Metadata:** download the collection's tables from the TCIA page *before* step 01 (step 01 already reads
  them) and put them in `data/cfb_gbm_metadata/`. The scripts read these files by name:
  - `CFB-GBM_treatment_imaging_availability_v03_20260619.tsv`
  - `CFB-GBM_mri_availability_v02_20260129.tsv`
  - `CFB-GBM_clinical_data_v03_20260619.tsv`
  - `CFB-GBM_treatment_data_v02_20260129.tsv`
  - `CFB-GBM_rano_criteria_v04_20260909.tsv`

  If TCIA has released newer versions, rename them or update the file names in the scripts.

| Folder | Written by | Contents |
|---|---|---|
| `cfb_gbm_2mm/` | `01_cfb_download_compact.py` | one `<id>.npz` per patient: 2 mm images, masks, dose |
| `cfb_gbm_2mm_proc/` | `02a_n4_tissue.py` | N4-corrected images and 4-class tissue labels |
| `cfb_gbm_2mm_syn/` | `08_syn_register.py` | SyN-registered follow-ups and log-Jacobian maps |
| `derived/`, `derived_syn/` | `02_voxel_tables.py` | voxel- and bin-level tables (rigid / SyN) |
| `derived_inv_wm/`, `derived_inv_mirror/`, `derived_inv_vol/` | `inv_*.py` | tables for the negative-control analyses |

## 2. PROTEAS (external check; open)

- **Source:** Zenodo record 23171182 (CC BY 4.0). Brain metastases treated with radiosurgery; planned dose and
  co-registered follow-up MRI.
- **Use:** place the per-patient zip files (`P*.zip`) and `PROTEAS-Clinical_and_demographic_data.xlsx` in
  `data/proteas_raw/`, then run `python code/14_proteas.py --workers 3`.
  Outputs go to `data/proteas_2mm/` and `data/derived_proteas/`.

## 3. SAILOR (pre-registered confirmatory cohort; data-use agreement)

- **Source:** EBRAINS, DOI [10.25493/D948-J3P](https://doi.org/10.25493/D948-J3P). Access needs a free EBRAINS
  account and acceptance of the dataset's data-use agreement (DUA).
- **The DUA applies to every SAILOR file and everything derived from it.** Do not copy SAILOR data, derived arrays
  or patient-level results outside your own institution, and never commit them. `.gitignore` excludes `data/`,
  `ebrain/` and `results/sailor/` for this reason.
- **Archives needed:** `rawdata_BIDS.tar.bz2` and `derivatives.tar.bz2`.
- **Metadata needed:** download these small files from the same EBRAINS page into `ebrain/`. Staging copies them
  to `data/sailor/meta/`, and `sailor_03` needs `add-intervals-days.sh` from `code.tar`.
  - `SHA512.txt`
  - `code.tar`
  - `overview.tsv`
  - `missing.tsv`
  - `README.txt`
  - `src-to-raw.yaml`
- **Staging:** run one of the following:
  - `zsh code/sailor_01_unpack.sh <folder with the archives>`, to unpack on an external drive;
  - `python code/sailor_02b_stream.py --tar <archive> --kind raw|der`, to stream without unpacking.

  Either one copies only the files the pre-registered analysis needs into `data/sailor/`.
- **Then:** `python code/sailor_02c_fix_dose.py` rescales the one unscaled dose map (protocol Amendment 1).

| Folder | Written by | Contents |
|---|---|---|
| `sailor/rawdata_BIDS/` | staging | T1w and DTI (+ bval/bvec) per session |
| `sailor/derivatives/mni2009c-n-s/` | staging | per-patient MNI-space T1, FLAIR, masks, dose, RANO, intervals |
| `derived_sailor/` | `sailor_03` to `sailor_05` | session table, native MD, registered per-patient arrays |

## 4. Burdenko-GBM (candidate cohort; not used in any analysis)

`burdenko/Burdenko-GBM-clinical-data_20230410.csv` (not included) is the clinical table of the TCIA Burdenko-GBM collection. It
was used only to judge whether that collection has enough early follow-up scans to be worth downloading.
