"""Print every results table and in-text statistic of the paper from the
exported metric tables. No model is refitted.

Usage (from the repository root):
    python code/reproduce_tables.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("CALIB_ROOT", ROOT)

import analysis_v12 as A  # noqa: E402

main = pd.read_parquet(os.path.join(ROOT, "results", "per_task_metrics_v6.parquet"))
fp = pd.read_parquet(os.path.join(ROOT, "results", "per_task_metrics_fixedpos_v6.parquet"))
A.reproduce_paper(main, fp)
A.paper_numbers(main, fp)
print("\n== Intercept correction by arm and learner (Table: intercept by arm and learner) ==")
os.system(f'"{sys.executable}" "{os.path.join(HERE, "intercept_by_arm_learner.py")}" '
          f'"{os.path.join(ROOT, "results", "per_task_metrics_v6.parquet")}"')
