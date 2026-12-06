"""Draw the three data figures of the paper from the per-task prediction store.

The figures pool the stored predictions (y_true, p_raw) of every XGBoost task
in an experiment, so they need the .npz prediction store, which is not part of
this repository (see README, "Prediction store"). The metric tables, and every
results table of the paper, do not need it.

Usage (from the repository root):
    python code/make_figures.py --store STORE --grouped GROUPED --out figs

    STORE    folder with the .npz files of the original runs (results_v2/)
    GROUPED  folder with the .npz files of the patient-grouped diabetes130
             rerun (results_v4_grouped/); its diabetes130 files replace those
             in STORE, as in the paper
    figs     output folder

Writes fig2_calibration.png (Figure 2), fig3_decision_curve.png (Figure 3)
and fig4_calibration_ae.png (Figure 4). Figure 1 is a TikZ diagram in the
manuscript source.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CALIB_ROOT", os.path.dirname(HERE))

import analysis_v5 as A  # noqa: E402


def link_tasks(store, grouped, dest, classifier="xgboost", representation="raw"):
    """Symlink the tasks of one experiment into dest: diabetes130 from the
    grouped rerun, every other dataset from the original store. Returns the
    number of files linked per source."""
    counts = {"store": 0, "grouped": 0}
    for src, keep, key in ((store, lambda d: d != "diabetes130", "store"),
                           (grouped, lambda d: d == "diabetes130", "grouped")):
        if not src:
            continue
        for fn in os.listdir(src):
            if not fn.endswith(".npz"):
                continue
            r = A.load_result(os.path.join(src, fn))
            m = json.loads(str(r["meta"]))
            if (m["classifier"] == classifier and m.get("prevalence") is None
                    and m.get("representation", "raw") == representation
                    and m["dataset"] != "stroke"          # excluded since v12
                    and keep(m["dataset"])):
                os.symlink(os.path.join(src, fn), os.path.join(dest, fn))
                counts[key] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--grouped", default=None)
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with tempfile.TemporaryDirectory() as raw_dir:
        n = link_tasks(args.store, args.grouped, raw_dir)
        print("main grid, XGBoost tasks linked:", n)
        A.RESULTS_DIR = raw_dir   # plot_decision_curve reads A.RESULTS_DIR
        A.plot_calibration_curves(df_files_dir=raw_dir,
                                  save=os.path.join(args.out, "fig2_calibration.png"))
        A.plot_decision_curve(save=os.path.join(args.out, "fig3_decision_curve.png"))

    with tempfile.TemporaryDirectory() as ae_dir:
        n = link_tasks(args.store, None, ae_dir, representation="autoencoder")
        print("representation experiment, XGBoost tasks linked:", n)
        A.plot_calibration_curves(df_files_dir=ae_dir, representation="autoencoder",
                                  save=os.path.join(args.out, "fig4_calibration_ae.png"))
    print("saved to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
