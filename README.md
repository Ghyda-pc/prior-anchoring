# Analytic prior correction after class balancing

Code and per-task metric tables for

> Alhyasat, G.; Damer, N. *Analytic Prior Correction After Class Balancing: Learner-Dependent Reliability Across Six Clinical Datasets.* Submitted to *BioMedInformatics* (MDPI), 2026.

The study fits 9,690 tasks (six public clinical datasets, six balancing arms and a control, five classifiers, repeated five-fold cross-validation with a calibration slice held out before balancing) and evaluates calibration before and after analytic, intercept, Platt and isotonic correction.

## Contents

| Path | What it is |
|---|---|
| `code/harness.py` | Experimental harness: data loading, splits, balancing arms, classifiers, prediction store |
| `code/run_server.py` | Server script that ran `diabetes130` with patient-grouped folds |
| `code/audit_patient_overlap.py` | Patient-overlap audit of the earlier, encounter-level `diabetes130` folds |
| `code/analysis.py` | Metrics, corrections, statistics and plotting functions; its defaults match the paper |
| `code/export_metrics.py` | Builds the two metric tables in `results/` from the prediction store |
| `code/paper_tables.py` | Recomputes every results table and in-text statistic of the paper; `--check` compares each printed number with the manuscript source |
| `code/reproduce_tables.py` | Longer printout of the same statistics, in paper order |
| `code/make_figures.py` | Figures 2–4 from the prediction store |
| `results/per_task_metrics.parquet` | One row per task and correction state (58,500 rows) |
| `results/per_task_metrics_fixedpos.parquet` | Fixed-positives experiment (8,640 rows) |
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
| Tables 3–22 and the statistics quoted in Sections 1–5 | `paper_tables.py` (further statistics in `reproduce_tables.py`) |
| Tables 1–2 (datasets, classifier settings) | `harness.py`: `DATASETS`, `get_classifier` |
| Figure 1 (pipeline) | drawn in the manuscript source (TikZ) |
| Figures 2–4 | `make_figures.py`, which needs the prediction store |

## Prediction store

The figures, and any metric not in the two exported tables, are computed from the stored per-task predictions (`.npz`, one file per task, with labels, raw and recalibrated probabilities, calibration-slice predictions and task metadata). The store is not in this repository because of its size; it is available from the corresponding author on request. With it:

```bash
python code/make_figures.py --store results_v2 --grouped results_v4_grouped --out figs
```

## Re-running the experiments

Set `CALIB_ROOT` to a working folder. Five datasets are downloaded by the harness (OpenML ids 37, 38, 310; UCI ids 296 and 383 via `ucimlrepo`). One is distributed only through Kaggle and must be placed in `$CALIB_ROOT/data/` by hand: `diabetes_binary_health_indicators_BRFSS2015.csv` ("Diabetes Health Indicators Dataset"). The representation experiment also needs `torch`.

The results were produced in two runs of the harness, selected with the environment variable `CALIB_RUN` before `harness.py` is imported:

- `CALIB_RUN=original`: every dataset except `diabetes130`, with encounter-level folds (`results_v2/`, `results_v3_fixedpos/`, config version `v2`). In this setting `harness.py` reproduces the original run exactly; the config version enters every random seed, so it must be `v2` for the draws to match.
- `CALIB_RUN=grouped` (default): `diabetes130`, which has repeat patients, with patient-grouped folds (`results_v4_grouped/`, `results_v4_grouped_fixedpos/`, config version `v4g`).

`export_metrics.collect_all()` (run in the default setting) combines the two stores into the tables in `results/`. Results under other library versions may differ in the last digits (Section 2.4 of the paper).

The files exactly as they were run, under their original names, are kept on the [`archive/v12-run-code`](https://github.com/Ghyda-pc/prior-anchoring/tree/archive/v12-run-code) branch.

## Excluded dataset: `stroke`

The original grid also contained the Kaggle "Stroke Prediction Dataset" (`healthcare-dataset-stroke-data.csv`). Its origin is undocumented, and Gibson et al. (BMC Medicine, 2026, doi:10.1186/s12916-026-04981-y) could not verify its authenticity. It is excluded from every analysis (`analysis.EXCLUDED_DATASETS`); its tasks remain in the exported metric tables, and `analysis.clean(df, include_excluded_datasets=True)` keeps them. With it included, every balancing arm still exceeds the control in every dataset, and the analytic correction still over-corrects random forest and extremely randomised trees in every dataset.

## Names in the code and in the paper

| Code | Paper |
|---|---|
| `experiment="main"` | main grid |
| `experiment="prevalence"` | prevalence experiment |
| `design="fixedpos"`, `per_task_metrics_fixedpos.parquet` | fixed-positives experiment |
| `experiment="autoencoder"` | representation experiment |
| `recalibration="intercept_cal"` | held-out intercept correction (estimated on the calibration slice) |
| `recalibration="analytic"` | analytic prior correction |
| `recalibration="platt"`, `"iso"` | Platt scaling, isotonic regression |
| `recalibration="intercept"` | earlier diagnostic estimated on the evaluation fold; excluded by default |
| `method="smote_enn"` | SMOTEENN, run on a subset of datasets only; excluded by default |
| `classifier="mlp"` | available in the harness, not used in the paper |

## Licence

Code: MIT (see `LICENSE`). Metric tables: CC BY 4.0. No dataset is redistributed here; each must be obtained from its source and keeps that source's licence and terms of use. The two Kaggle datasets are listed as follows (checked 6 Dec 2026):

| Dataset | Kaggle page | Licence stated there |
|---|---|---|
| `brfss` | alexteboul/diabetes-health-indicators-dataset | CC0: Public Domain |
| `stroke` (excluded) | fedesoriano/stroke-prediction-dataset | "Data files © Original Authors" (no open licence; the original source is not documented) |

For the OpenML and UCI datasets see the licence on each source page (identifiers in the paper's Table 1).
