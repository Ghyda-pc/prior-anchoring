# Analytic prior correction after class balancing

Code and per-task metric tables for

> Alhyasat, G.; Damer, N. *Analytic Prior Correction After Class Balancing: Learner-Dependent Reliability Across Seven Clinical Datasets.* Submitted to *BioMedInformatics* (MDPI), 2026.

The study fits 10,565 tasks (seven public clinical datasets, six balancing arms and a control, five classifiers, repeated five-fold cross-validation with a calibration slice held out before balancing) and evaluates calibration before and after analytic, intercept, Platt and isotonic correction.

## Contents

| Path | What it is |
|---|---|
| `code/harness_v3.py` | Experimental harness: data loading, splits, balancing arms, classifiers, prediction store (main grid, prevalence, fixed-positives and representation experiments) |
| `code/harness_v4.py` | Same harness with patient-grouped folds for `diabetes130` (`StratifiedGroupKFold` on `patient_nbr`) |
| `code/run_grouped_v6.py` | Server script that re-ran `diabetes130` with patient-grouped folds |
| `code/audit_diabetes130_v6.py` | Patient-overlap audit of the original `diabetes130` folds |
| `code/analysis_v5.py` | Metrics, corrections and all statistics of the paper |
| `code/analysis_v6.py` | Merges the grouped `diabetes130` rerun with the other six datasets |
| `code/analysis_v9.py` | Defaults used in the v9 manuscript (legacy test-fold intercept and SMOTEENN excluded) |
| `code/reproduce_tables.py` | Prints every results table and in-text statistic from the metric tables |
| `code/paper_tables.py` | Recomputes every results table of the paper and, with `--check`, compares each printed number with the LaTeX source |
| `code/intercept_by_arm_learner.py` | The table of E:O after the held-out intercept, by arm and learner |
| `notebooks/` | Colab notebooks used to run the experiments and draw the figures |
| `results/per_task_metrics_v6.parquet` | One row per task and correction state (58,500 rows) |
| `results/per_task_metrics_fixedpos_v6.parquet` | Fixed-positives experiment (8,640 rows) |

## Reproduce the tables

```bash
pip install -r requirements.txt
python code/reproduce_tables.py
python code/paper_tables.py                  # results tables and in-text numbers
python code/paper_tables.py --check paper.tex  # compare with the manuscript source
```

No model is refitted. Re-running the experiments themselves requires the datasets (identifiers in the paper's dataset table) and the notebooks in `notebooks/`; set `CALIB_ROOT` to the project folder.

## Names in the code and in the paper

| Code | Paper |
|---|---|
| `experiment="main"` | main grid |
| `experiment="prevalence"` | prevalence experiment |
| `design="fixedpos"`, `per_task_metrics_fixedpos_v6.parquet` | fixed-positives experiment |
| `experiment="autoencoder"` | representation experiment |
| `recalibration="intercept_cal"` | held-out intercept correction (estimated on the calibration slice) |
| `recalibration="analytic"` | analytic prior correction |
| `recalibration="platt"`, `"iso"` | Platt scaling, isotonic regression |
| `recalibration="intercept"` | earlier diagnostic estimated on the evaluation fold; excluded by default |
| `method="smote_enn"` | SMOTEENN, run on five datasets only; excluded by default |

## Version history

| Version | Date | Change |
|---|---|---|
| v2 | 6 Nov 2026 | Paired seeding across arms, folds and learners; all experiments re-run |
| v3 | 8 Nov 2026 | Held-out (calibration-slice) intercept; fixed-positives experiment |
| v4–v5 | 9–11 Nov 2026 | Inference with datasets as units (paired t, Holm, exact sign-flip); `reproduce_paper()`, `paper_numbers()` |
| v6 | 25–26 Nov 2026 | `diabetes130` re-run with patient-grouped folds; dataset-level geometric mean as headline E:O |
| v9 | 5–6 Dec 2026 | Manuscript restructured for MDPI; legacy intercept excluded by default; arm-by-learner intercept table |
| v11 | 6 Dec 2026 | `paper_tables.py`: all results tables recomputed from the metric tables and checked against the manuscript (715 numbers, no mismatch) |

## Licence

Code: MIT (see `LICENSE`). Metric tables: CC BY 4.0. The datasets keep their original licences.
