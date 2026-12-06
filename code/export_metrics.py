"""
export_metrics.py -- build the two metric tables in results/ from the
prediction store.

diabetes130 comes from the patient-grouped run (harness.RESULTS_DIR*,
CONFIG_VERSION "v4g"); every other dataset from the encounter-level run
(harness.RESULTS_DIR_ORIGINAL*, CONFIG_VERSION "v2"). Metrics are computed by
analysis.collect().

Usage:
    import export_metrics
    main, fp = export_metrics.collect_all()
Writes per_task_metrics.parquet and per_task_metrics_fixedpos.parquet to
harness.ROOT. The tables keep the excluded stroke tasks; analysis.clean()
removes them.
"""
from __future__ import annotations

import os

import pandas as pd

import analysis as A
import harness as H

GROUPED = ("diabetes130",)


def _collect(results_dir: str, version: str) -> pd.DataFrame:
    old = A.CONFIG_VERSION
    A.CONFIG_VERSION = version
    try:
        return A.collect(results_dir=results_dir)
    finally:
        A.CONFIG_VERSION = old


def _merge(original_dir: str, grouped_dir: str, name: str) -> pd.DataFrame:
    old = _collect(original_dir, H.CONFIG_VERSION_ORIGINAL)
    new = _collect(grouped_dir, H.CONFIG_VERSION)
    keep = lambda df, inside: df if df.empty else df[df.dataset.isin(GROUPED) == inside]
    new = keep(new, True)
    out = pd.concat([keep(old, False), new], ignore_index=True)
    if out.empty:
        raise RuntimeError(f"no results found in {original_dir} or {grouped_dir}")
    out["grouped_folds"] = out.dataset.isin(GROUPED)
    path = os.path.join(H.ROOT, name)
    out.to_parquet(path, index=False)
    A.log(f"{name}: {len(out)} rows ({len(new)} from the grouped run) -> {path}")
    return out


def collect_all():
    main = _merge(H.RESULTS_DIR_ORIGINAL, H.RESULTS_DIR, "per_task_metrics.parquet")
    fp = _merge(H.RESULTS_DIR_FIXEDPOS_ORIGINAL, H.RESULTS_DIR_FIXEDPOS,
                "per_task_metrics_fixedpos.parquet")
    return main, fp


if __name__ == "__main__":
    collect_all()
