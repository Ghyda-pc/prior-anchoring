# Analytic prior correction after class balancing

Code and per-task metric tables for

> Alhyasat, G.; Damer, N. *Analytic Prior Correction After Class Balancing: Learner-Dependent Reliability Across Six Clinical Datasets.* Submitted to *BioMedInformatics* (MDPI), 2026.

The study fits 9,690 tasks (six public clinical datasets, six balancing arms and a control, five classifiers, repeated five-fold cross-validation with a calibration slice held out before balancing) and evaluates calibration before and after analytic, intercept, Platt and isotonic correction.

## Contents

| Path | What it is |
|---|---|
| `code/harness_v3.py` | Experimental harness that produced the results for six datasets (all except `diabetes130`): data loading, splits, balancing arms, classifiers, prediction store |
| `code/harness_v4.py` | The same harness with patient-grouped folds; produced every `diabetes130` result |
| `code/run_grouped_v6.py` | Server script that ran `harness_v4.py` on `diabetes130` |
| `code/audit_diabetes130_v6.py` | Patient-overlap audit of the earlier, encounter-split `diabetes130` folds |
| `code/analysis_v5.py` | Metrics, corrections, statistics and plotting functions |
| `code/analysis_v6.py` | Builds the two metric tables from the prediction store (grouped `diabetes130` rerun + the other six datasets) |
| `code/analysis_v9.py` | Analysis defaults up to v11 (legacy test-fold intercept and SMOTEENN excluded) |
| `code/analysis_v12.py` | Analysis defaults of the paper: as v9, and the Kaggle `stroke` dataset excluded (see below) |
| `code/paper_tables.py` | Recomputes every results table and in-text statistic of the paper; with `--check` compares each printed number with the manuscript source |
| `code/reproduce_tables.py` | Earlier, longer printout of the same tables (kept for continuity) |
| `code/intercept_by_arm_learner.py` | Table 10 on its own |
| `code/make_figures.py` | Figures 2–4 from the prediction store |
| `notebooks/` | Colab notebooks used to run the experiments (`Calibration_Study_v5`, `_v6`) and to draw the figures (`Figures_v6`); they mount Google Drive and are kept as run records |
| `results/per_task_metrics_v6.parquet` | One row per task and correction state (58,500 rows) |
| `results/per_task_metrics_fixedpos_v6.parquet` | Fixed-positives experiment (8,640 rows) |
| `requirements.txt`, `requirements-lock.txt` | Version floors; the exact environment in which the tables were reproduced (Python 3.13) |

## Reproduce the tables

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt          # or requirements.txt
python code/paper_tables.py                    # every results table and in-text number
python code/paper_tables.py --check paper.tex  # compare with the manuscript source
```

No model is refitted; this takes about a minute.

| Paper | Source |
|---|---|
| Tables 3–22 and the statistics quoted in Sections 1–5 | `paper_tables.py` (Table 10 also `intercept_by_arm_learner.py`; further statistics in `reproduce_tables.py`) |
| Tables 1–2 (datasets, classifier settings) | `harness_v3.py` / `harness_v4.py`: `DATASETS`, `get_classifier` |
| Figure 1 (pipeline) | drawn in the manuscript source (TikZ) |
| Figures 2–4 | `make_figures.py`, which needs the prediction store |

## Prediction store

The figures, and any metric not in the two exported tables, are computed from the stored per-task predictions (`.npz`, one file per task, with labels, raw and recalibrated probabilities, calibration-slice predictions and task metadata). The store is not in this repository because of its size; it is available from the corresponding author on request. With it:

```bash
python code/make_figures.py --store results_v2 --grouped results_v4_grouped --out figs
```

## Re-running the experiments

Set `CALIB_ROOT` to a working folder. Five datasets are downloaded by the harness (OpenML ids 37, 38, 310; UCI ids 296 and 383 via `ucimlrepo`). One is distributed only through Kaggle and must be placed in `$CALIB_ROOT/data/` by hand: `diabetes_binary_health_indicators_BRFSS2015.csv` ("Diabetes Health Indicators Dataset").

## Excluded dataset: `stroke`

The original grid also contained the Kaggle "Stroke Prediction Dataset" (`healthcare-dataset-stroke-data.csv`). Its origin is undocumented, and Gibson et al. (BMC Medicine, 2026, doi:10.1186/s12916-026-04981-y) could not verify its authenticity. From v12 it is excluded from every analysis by `analysis_v12.py`; its tasks remain in the exported metric tables, and `clean(df, include_excluded_datasets=True)` keeps them. With it included, every balancing arm still exceeds the control in every dataset, and the analytic correction still over-corrects random forest and extremely randomised trees in every dataset.

The autoencoder tranche also needs `torch`. The harness writes one `.npz` file per task; `analysis_v6.collect_v6()` turns the store into the two metric tables. Results under other library versions may differ in the last digits (Section 2.4 of the paper).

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
| `classifier="mlp"` | available in the harness, not used in the paper |
| `hierarchical_model()` | mixed-effects model of earlier versions; disabled in `analysis_v9.py`, not used in the paper |

## Version history

| Version | Date | Change |
|---|---|---|
| v2 | 6 Nov 2026 | Paired seeding across arms, folds and learners; all experiments re-run |
| v3 | 8 Nov 2026 | Held-out (calibration-slice) intercept; fixed-positives experiment |
| v4–v5 | 9–11 Nov 2026 | Inference with datasets as units (paired t, Holm, exact sign-flip); `reproduce_paper()`, `paper_numbers()` |
| v6 | 25–26 Nov 2026 | `diabetes130` re-run with patient-grouped folds; dataset-level geometric mean as headline E:O |
| v9 | 5–6 Dec 2026 | Manuscript restructured for MDPI; legacy intercept excluded by default; arm-by-learner intercept table |
| v12 | 6 Dec 2026 | `stroke` excluded (`analysis_v12.py`); every table and in-text statistic recomputed on six datasets; `paper_tables.py --rewrite` writes recomputed tables into the manuscript |
| v11 | 6 Dec 2026 | `paper_tables.py` recomputes every results table and in-text statistic and checks them against the manuscript (715 table numbers, no mismatch); `make_figures.py`; lock file; import-time `pip install` and global warning filter removed from the harnesses (no effect on any result) |

## Licence

Code: MIT (see `LICENSE`). Metric tables: CC BY 4.0. No dataset is redistributed here; each must be obtained from its source and keeps that source's licence and terms of use. The two Kaggle datasets are listed as follows (checked 6 Dec 2026):

| Dataset | Kaggle page | Licence stated there |
|---|---|---|
| `brfss` | alexteboul/diabetes-health-indicators-dataset | CC0: Public Domain |
| `stroke` (excluded) | fedesoriano/stroke-prediction-dataset | "Data files © Original Authors" (no open licence; the original source is not documented) |

For the OpenML and UCI datasets see the licence on each source page (identifiers in the paper's Table 1).
