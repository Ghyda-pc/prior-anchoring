"""Table: E:O after the held-out intercept correction, main grid, by arm and
learner (dataset-level geometric mean over the six datasets; stroke excluded).

Usage: python intercept_by_arm_learner.py results/per_task_metrics_v6.parquet
"""
import sys
import numpy as np
import pandas as pd

ARMS = ["none", "borderline_smote", "smote", "ros", "adasyn", "class_weight", "rus"]
LEARNERS = ["logreg", "random_forest", "extra_trees", "xgboost", "lightgbm"]

d = pd.read_parquet(sys.argv[1])
m = d[d.prevalence.isna() & (d.representation == "raw")
      & (d.method != "smote_enn") & (d.recalibration == "intercept_cal")
      & (d.dataset != "stroke")]
m = m.drop_duplicates(["dataset", "method", "classifier", "repeat", "fold"])
ds = np.log(m.eo_ratio).groupby([m.method, m.classifier, m.dataset]).mean()
gm = np.exp(ds.groupby(level=[0, 1]).mean()).unstack().loc[ARMS, LEARNERS]
print(gm.T.round(3).to_string())
print("range of dataset-level GM:", round(gm.values.min(), 3), "to", round(gm.values.max(), 3))
cell = np.exp(ds)
print("range over single dataset-arm-learner cells:", round(cell.min(), 3), "to", round(cell.max(), 3))
