"""analysis_v9.py -- analysis defaults matching the v9 manuscript.

Wraps analysis_v5 without changing it:
  * the legacy test-fold intercept (recalibration == "intercept") is excluded
    by default, like SMOTEENN; pass include_legacy=True to keep it;
  * reproduce_paper() no longer prints the exploratory hierarchical model,
    which was removed from the paper in v9.
"""
from __future__ import annotations

import analysis_v5 as A

LEGACY_STRATEGIES = ("intercept",)   # offset solved on the evaluation fold
_clean_v5 = A.clean


def clean(df, include_smoteenn: bool = False, include_legacy: bool = False):
    d = _clean_v5(df, include_smoteenn=include_smoteenn)
    if not include_legacy and "recalibration" in d.columns:
        d = d[~d["recalibration"].isin(LEGACY_STRATEGIES)]
    return d


class _Skipped:
    def summary(self):
        return "(hierarchical model omitted since v9)"


A.clean = clean
A.hierarchical_model = lambda *a, **k: _Skipped()
A.hierarchical_contrast = lambda *a, **k: "omitted"

reproduce_paper = A.reproduce_paper
paper_numbers = A.paper_numbers
