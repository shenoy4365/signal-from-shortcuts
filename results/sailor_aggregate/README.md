# SAILOR: cohort-level summaries only

These files hold the cohort-level SAILOR results quoted in the paper: means, confidence intervals, p-values,
patient counts and power. They contain no images and no patient-level values. They are copied here by
`code/18_paper_cnn_sailor.py` from the private `results/sailor/` folder, which stays local under the SAILOR
data-use agreement. With them, the paper builds without SAILOR access.

They are the preregistered confirmatory run of 2026-11-27. To rerun the analysis from the data, you need your own
SAILOR access through EBRAINS (see `data/README.md`). Then run the SAILOR steps in `REPRODUCE.md`. A rerun does not
replace these files: `18_paper_cnn_sailor.py` writes the rerun's summaries and a side-by-side comparison with these
to `results/sailor/rerun_aggregate/`. Registration is now seeded (Amendment 7 in `SAILOR_PREREG.md`), so a rerun is
repeatable but can differ slightly from the original unseeded run; the seeded rerun gives the same decision.
