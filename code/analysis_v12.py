"""analysis_v12.py -- analysis defaults matching the v12 manuscript.

Builds on analysis_v9 (legacy test-fold intercept and SMOTEENN excluded) and
additionally excludes the Kaggle `stroke` dataset from every analysis. Its
provenance cannot be established (Gibson et al., BMC Medicine 2026), so the
v12 manuscript reports six datasets. The stroke tasks remain in the exported
metric tables; pass include_excluded_datasets=True to clean() to keep them.
"""
from __future__ import annotations

import analysis_v9 as V9
import analysis_v5 as A

EXCLUDED_DATASETS = ("stroke",)


def clean(df, include_smoteenn: bool = False, include_legacy: bool = False,
          include_excluded_datasets: bool = False):
    d = V9.clean(df, include_smoteenn=include_smoteenn, include_legacy=include_legacy)
    if not include_excluded_datasets and "dataset" in d.columns:
        d = d[~d["dataset"].isin(EXCLUDED_DATASETS)]
    return d


A.clean = clean

reproduce_paper = A.reproduce_paper
paper_numbers = A.paper_numbers
