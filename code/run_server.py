"""
run_server.py -- the server run of diabetes130 with patient-grouped folds.

Reruns ONLY diabetes130 with patient-grouped folds (harness.py) for the
main grid, the prevalence experiment and the fixed-positives experiment.

Folder layout expected (CALIB_ROOT, default ./calibration_study):
    calibration_study/
        harness.py
        run_server.py
        data/diabetes130.parquet          (from Drive: calibration_study/data/)
        data/diabetes130__groups.npy      (from Drive, if present; otherwise
                                           fetched via ucimlrepo, needs internet)

Run:
    python run_server.py [CALIB_ROOT] [n_jobs]
    e.g.  nohup python run_server.py ./calibration_study -1 > run.log 2>&1 &

Safe to stop and restart: finished tasks are skipped.
When it ends, send back the two folders
    results_v4_grouped/   and   results_v4_grouped_fixedpos/
"""
import os
import sys

root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath("calibration_study")
n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else -1
os.environ["CALIB_ROOT"] = root            # must be set before importing the harness
sys.path.insert(0, root)

import numpy as np
import harness as H4

assert H4.ensure_dependencies(), "core dependencies missing"
H4.ensure_dirs()
print("root:", H4.ROOT, "| CPU cores:", os.cpu_count(), "| n_jobs:", n_jobs)

for mod in ["sklearn", "imblearn", "xgboost", "lightgbm", "numpy", "pandas"]:
    try:
        print(f"  {mod:10s}", __import__(mod).__version__)
    except Exception as exc:
        print(f"  {mod:10s} MISSING ({exc})")

# ---- check: patient groups and one grouped split --------------------------
X, y = H4.load_dataset("diabetes130")
g = H4.load_groups("diabetes130")
print(f"{len(y):,} encounters, {len(np.unique(g)):,} patients, prevalence {y.mean():.4f}")
assert len(y) == 101766, "unexpected diabetes130 size"
tr, te = H4._grouped_outer(H4.TaskSpec("diabetes130", "none", "logreg", 0, 0), y, g, 5)
overlap = len(set(g[tr]) & set(g[te]))
print("patients in both train and test:", overlap)
assert overlap == 0, "grouping failed"

# ---- the three grids ---------------------------------------------------------
clf_all = ["logreg", "random_forest", "extra_trees", "xgboost", "lightgbm"]
clf3 = ["logreg", "xgboost", "lightgbm"]
arms4 = ["none", "smote", "rus", "class_weight"]
cfgs = {
    "main": H4.GridConfig(
        datasets=["diabetes130"],
        methods=["none", "smote", "borderline_smote", "adasyn", "rus", "ros", "class_weight"],
        classifiers=clf_all, repeats=5, n_splits=5),
    "prevalence": H4.GridConfig(
        datasets=["diabetes130"], methods=arms4, classifiers=clf3,
        repeats=3, n_splits=5, prevalences=[0.01, 0.02, 0.05, 0.10]),
    "fixedpos": H4.GridConfig(
        datasets=["diabetes130"], methods=arms4, classifiers=clf3,
        repeats=3, n_splits=5, prevalences=[0.01, 0.02, 0.05, 0.10], design="fixedpos"),
}
for name, cfg in cfgs.items():
    p, t = H4.pending_count(cfg)
    print(f"\n=== {name}: {p} pending of {t} ===", flush=True)
    H4.run_grid(cfg, n_jobs=n_jobs)

print("\n--- final check (every line must read 0 pending) ---")
for name, cfg in cfgs.items():
    p, t = H4.pending_count(cfg)
    print(f"{name}: {p} pending of {t}")
print(H4.check_pairing(H4.RESULTS_DIR)[["test", "cal", "fit"]].max().to_dict(), "<- all must be 1")
print("Send back:", H4.RESULTS_DIR, "and", H4.RESULTS_DIR_FIXEDPOS)
