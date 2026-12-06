"""
analysis_v6.py -- assemble the v6 metric tables.

v6 replaces every diabetes130 result with the patient-grouped rerun
(harness_v4.py, results_v4_grouped*/). All other datasets keep their v2/v3
results unchanged. Metrics are computed exactly as in analysis_v5.collect().

Usage in Colab (after the notebook's first cell):
    import analysis_v6 as A6
    main, fp = A6.collect_v6()
Writes per_task_metrics_v6.parquet and per_task_metrics_fixedpos_v6.parquet
to the project folder.
"""
from __future__ import annotations

import os

import pandas as pd

import analysis_v5 as A
import harness_v3 as H3
import harness_v4 as H4

GROUPED = ("diabetes130",)


def _collect(results_dir: str, version: str) -> pd.DataFrame:
    old = A.CONFIG_VERSION
    A.CONFIG_VERSION = version
    try:
        return A.collect(results_dir=results_dir)
    finally:
        A.CONFIG_VERSION = old


def _merge(old_dir: str, new_dir: str, name: str) -> pd.DataFrame:
    old = _collect(old_dir, H3.CONFIG_VERSION)
    new = _collect(new_dir, H4.CONFIG_VERSION)
    keep = lambda df, inside: df if df.empty else df[df.dataset.isin(GROUPED) == inside]
    new = keep(new, True)
    out = pd.concat([keep(old, False), new], ignore_index=True)
    if out.empty:
        raise RuntimeError(f"no results found in {old_dir} or {new_dir}")
    out["grouped_folds"] = out.dataset.isin(GROUPED)
    path = os.path.join(H3.ROOT, name)
    out.to_parquet(path, index=False)
    A.log(f"{name}: {len(out)} rows ({len(new)} from the grouped rerun) -> {path}")
    return out


def collect_v6():
    main = _merge(H3.RESULTS_DIR, H4.RESULTS_DIR, "per_task_metrics_v6.parquet")
    fp = _merge(H3.RESULTS_DIR_FIXEDPOS, H4.RESULTS_DIR_FIXEDPOS,
                "per_task_metrics_fixedpos_v6.parquet")
    return main, fp
