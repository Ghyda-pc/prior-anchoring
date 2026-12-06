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

import analysis as A  # noqa: E402

main = pd.read_parquet(os.path.join(ROOT, "results", "per_task_metrics.parquet"))
fp = pd.read_parquet(os.path.join(ROOT, "results", "per_task_metrics_fixedpos.parquet"))
A.reproduce_paper(main, fp)   # ends with paper_numbers()
# Table 10 (intercept by arm and learner) is printed by paper_tables.py.
