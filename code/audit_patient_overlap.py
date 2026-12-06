"""
audit_patient_overlap.py -- patient independence in the earlier,
encounter-level diabetes130 folds (the reason diabetes130 was rerun with
patient-grouped folds).

Nothing is refitted. The outer folds and the calibration slice are fully
determined by y and the recorded seeds, so they are rebuilt here and checked
against the row fingerprints stored in every result file (rows_test_sha,
rows_fit_sha, rows_cal_sha). Each test encounter is then linked to
patient_nbr and flagged "overlap" if the same patient also appears in that
fold's model-training partition.

Outputs (in CALIB_ROOT/audit/):
  diabetes130_overlap_by_fold.csv   share of test encounters with overlap
  diabetes130_task_groups.csv       E:O per task, per group, per correction
  diabetes130_audit_summary.csv     arm-vs-control and corrected E:O by group
and a printed verdict.

Usage (CALIB_ROOT set, encounter-level store in CALIB_ROOT/results_v2/):
  import audit_patient_overlap as AU; AU.run()
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import harness as H
from analysis import analytic_correction, calslice_intercept_correction

DATASET = "diabetes130"
OUT_DIR = os.path.join(H.ROOT, "audit")
PRIMARY = [("class_weight", "random_forest"), ("class_weight", "extra_trees"),
           ("ros", "random_forest"), ("ros", "extra_trees")]


# --------------------------------------------------------------------------
def patient_ids(y_harness: np.ndarray) -> np.ndarray:
    """patient_nbr for every row, in the harness row order, with a check that
    the order really is the same (target vector must match exactly)."""
    from ucimlrepo import fetch_ucirepo
    repo = fetch_ucirepo(id=296)
    ids = repo.data.ids
    if ids is None or "patient_nbr" not in ids.columns:
        raise RuntimeError("ucimlrepo did not return patient_nbr; "
                           f"ids columns: {None if ids is None else list(ids.columns)}")
    y_repo = (repo.data.targets.iloc[:, 0].astype(str).str.strip() == "<30") \
        .astype(int).to_numpy()
    if len(y_repo) != len(y_harness) or not np.array_equal(y_repo, y_harness):
        raise RuntimeError("Row order of ucimlrepo differs from the cached "
                           "harness data; patient link is not valid.")
    return ids["patient_nbr"].to_numpy()


def partitions(y: np.ndarray, repeat: int, fold: int, split_seed: int,
               n_splits: int = 5, cal_frac: float = 0.2):
    """Rebuild test / fit / cal row ids exactly as run_task() does."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    rows = np.arange(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                          random_state=1000 + repeat)
    X_dummy = np.zeros((len(y), 1))
    train_idx, test_idx = list(skf.split(X_dummy, y))[fold]
    rows_tr = rows[train_idx]
    rows_fit, rows_cal = train_test_split(
        rows_tr, test_size=cal_frac, stratify=y[train_idx],
        random_state=split_seed)
    return rows[test_idx], rows_fit, rows_cal


def _eo(p, y):
    s = y.sum()
    return float(p.sum() / s) if s > 0 else np.nan


# --------------------------------------------------------------------------
def run(results_dir: str | None = None, verbose: bool = True) -> pd.DataFrame:
    os.makedirs(OUT_DIR, exist_ok=True)
    rd = results_dir or H.RESULTS_DIR_ORIGINAL
    X, y = H.load_dataset(DATASET)
    y = np.asarray(y).astype(int)
    pid = patient_ids(y)
    print(f"{DATASET}: {len(y):,} encounters, {len(np.unique(pid)):,} patients")

    cache, fold_rows, task_rows, mismatches = {}, [], [], 0
    files = sorted(f for f in os.listdir(rd) if f.endswith(".npz"))
    for fn in files:
        r = H.load_result(os.path.join(rd, fn))
        m = json.loads(str(r["meta"]))
        if (m.get("dataset") != DATASET or m.get("prevalence") is not None
                or m.get("representation", "raw") != "raw"
                or m.get("design", "standard") != "standard"
                or m.get("config_version") != H.CONFIG_VERSION_ORIGINAL):
            continue
        key = (m["repeat"], m["fold"])
        if key not in cache:
            te, fit, cal = partitions(y, m["repeat"], m["fold"], m["split_seed"])
            ok = (H._rows_sha(te) == m["rows_test_sha"]
                  and H._rows_sha(fit) == m["rows_fit_sha"]
                  and H._rows_sha(cal) == m["rows_cal_sha"])
            fit_p = set(pid[fit]); any_p = fit_p | set(pid[cal])
            ov_fit = np.array([p in fit_p for p in pid[te]])
            ov_any = np.array([p in any_p for p in pid[te]])
            cache[key] = (te, ov_fit, ok)
            fold_rows.append(dict(repeat=key[0], fold=key[1], fingerprint_ok=ok,
                                  n_test=len(te),
                                  share_overlap_fit=ov_fit.mean(),
                                  share_overlap_fit_or_cal=ov_any.mean()))
        te, ov, ok = cache[key]
        if not ok:
            mismatches += 1
            continue
        yt = r["y_true"].astype(int)
        if len(yt) != len(te) or not np.array_equal(yt, y[te]):
            mismatches += 1
            continue
        prior = m.get("prev_fit_effective", m["prev_fit_after"])
        preds = {
            "raw": np.asarray(r["p_raw"], float),
            "analytic": analytic_correction(r["p_raw"], prior, m["prev_cal"]),
            "intercept_cal": calslice_intercept_correction(
                r["p_raw"], r["p_cal"], r["y_cal"]),
        }
        for corr, p in preds.items():
            for grp, mask in (("all", np.ones_like(ov)), ("overlap", ov),
                              ("no_overlap", ~ov)):
                task_rows.append(dict(
                    method=m["method"], classifier=m["classifier"],
                    repeat=m["repeat"], fold=m["fold"], correction=corr,
                    group=grp, n=int(mask.sum()), events=int(yt[mask].sum()),
                    eo=_eo(p[mask], yt[mask])))

    folds = pd.DataFrame(fold_rows).sort_values(["repeat", "fold"])
    tasks = pd.DataFrame(task_rows)
    folds.to_csv(os.path.join(OUT_DIR, "diabetes130_overlap_by_fold.csv"), index=False)
    tasks.to_csv(os.path.join(OUT_DIR, "diabetes130_task_groups.csv"), index=False)
    if tasks.empty:
        raise RuntimeError("No diabetes130 main-grid results matched; "
                           f"fingerprint/label mismatches: {mismatches}")

    # ---- summaries ------------------------------------------------------
    tasks["log_eo"] = np.log(tasks["eo"])
    gm = (tasks.groupby(["correction", "group", "method", "classifier"])["log_eo"]
          .mean().apply(np.exp).rename("gm_eo").reset_index())

    raw = tasks[tasks.correction == "raw"]
    ctrl = raw[raw.method == "none"][["classifier", "repeat", "fold", "group", "log_eo"]] \
        .rename(columns={"log_eo": "log_ctrl"})
    arm = raw[raw.method != "none"].merge(ctrl, on=["classifier", "repeat", "fold", "group"])
    arm["log_ratio"] = arm["log_eo"] - arm["log_ctrl"]
    ratio = (arm.groupby(["group", "method", "classifier"])["log_ratio"].mean()
             .apply(np.exp).rename("ratio_vs_control").reset_index())

    gm.to_csv(os.path.join(OUT_DIR, "diabetes130_audit_summary.csv"), index=False)
    ratio.to_csv(os.path.join(OUT_DIR, "diabetes130_ratio_vs_control.csv"), index=False)

    # ---- verdict --------------------------------------------------------
    print(f"\nFolds rebuilt: {len(folds)}; fingerprint check passed in "
          f"{int(folds.fingerprint_ok.sum())}/{len(folds)}; task mismatches: {mismatches}")
    print(f"Test encounters whose patient is also in model-training: "
          f"{folds.share_overlap_fit.mean():.1%} on average "
          f"(range {folds.share_overlap_fit.min():.1%}-{folds.share_overlap_fit.max():.1%})")

    piv = ratio.pivot_table(index=["method", "classifier"], columns="group",
                            values="ratio_vs_control")
    piv["rel_diff"] = piv["overlap"] / piv["no_overlap"] - 1
    sign_flip = ((piv["overlap"] > 1) != (piv["no_overlap"] > 1)).sum()
    print("\nArm vs control (raw E:O ratio), overlap vs no-overlap:")
    print(piv.round(3).to_string())

    # Absolute E:O can differ between the groups without any leakage, because
    # patients with repeat encounters are a different (sicker) population.
    # The 7.1 conclusion is therefore judged on the corrected arm relative to
    # the raw control in the same group and fold: over-correction means < 1.
    an_t = tasks[(tasks.correction == "analytic") & (tasks.method != "none")] \
        .merge(ctrl, on=["classifier", "repeat", "fold", "group"])
    an_t["log_rel"] = an_t["log_eo"] - an_t["log_ctrl"]
    an_rel = (an_t.groupby(["group", "method", "classifier"])["log_rel"].mean()
              .apply(np.exp).rename("corrected_vs_control").reset_index())
    an_rel.to_csv(os.path.join(OUT_DIR, "diabetes130_corrected_vs_control.csv"), index=False)
    an = an_rel.pivot_table(index=["method", "classifier"], columns="group",
                            values="corrected_vs_control")
    prim = an.loc[[k for k in PRIMARY if k in an.index]]
    absol = gm[gm.correction == "analytic"].pivot_table(
        index=["method", "classifier"], columns="group", values="gm_eo")
    print("\nAnalytic-corrected E:O, Section 7.1 primary cells (absolute, descriptive):")
    print(absol.loc[prim.index].round(3).to_string())
    print("\nSame cells relative to the raw control in the same group (decisive):")
    print(prim.round(3).to_string())
    prim_same = ((prim["overlap"] < 1) == (prim["no_overlap"] < 1)).all()

    ic = gm[gm.correction == "intercept_cal"].pivot_table(
        index="group", values="gm_eo", aggfunc=["min", "max"])
    print("\nintercept_cal E:O range by group:")
    print(ic.round(4).to_string())

    material = (sign_flip > 0) or (not prim_same) or \
        (piv["rel_diff"].abs().max() > 0.10)
    print("\nVERDICT:",
          "MATERIAL - conclusions differ between groups; rerun diabetes130 "
          "with patient-grouped folds." if material else
          "NOT MATERIAL - same direction and same 7.1 conclusion in both "
          "groups; disclose the overlap share and proceed.")
    print(f"(sign flips: {sign_flip}; primary cells agree: {prim_same}; "
          f"max relative difference in arm/control ratio: "
          f"{piv['rel_diff'].abs().max():.1%})")
    print("Files written to", OUT_DIR)
    return piv
