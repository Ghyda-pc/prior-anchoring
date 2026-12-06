"""
harness.py -- experimental harness (data, splits, balancing arms, classifiers,
prediction store).

The results in the paper come from two runs, selected with the environment
variable CALIB_RUN before this module is imported:

* CALIB_RUN=original -- the encounter-level run that produced every dataset
  except diabetes130: encounter-level splits, results_v2/ and
  results_v3_fixedpos/, CONFIG_VERSION "v2". In this setting the harness
  reproduces that run exactly; the configuration version enters every random
  seed (TaskSpec._s), so it must be "v2" for the draws to match.
* CALIB_RUN=grouped (default) -- the rerun of diabetes130, which has repeat
  patients, with patient-grouped folds (StratifiedGroupKFold for the outer
  folds, a group-wise calibration slice, and an assertion that no patient
  crosses fit / cal / test): results_v4_grouped/ and
  results_v4_grouped_fixedpos/, CONFIG_VERSION "v4g". Running other datasets
  in this setting gives valid results, but with different random draws from
  those in the paper.

The files exactly as they were run are kept on the archive/v12-run-code
branch of the repository (harness_v3.py and harness_v4.py).

Study: "Analytic Prior Correction After Class Balancing: Learner-Dependent
Reliability Across Six Clinical Datasets". The harness can also load the
Kaggle stroke dataset, which was part of the original grid and is excluded
from every analysis (see analysis.EXCLUDED_DATASETS).

Design principles
-----------------
1. A run is thousands of small independent tasks, never one large experiment.
   A task is the tuple (dataset, method, classifier, repeat, fold). Each task
   writes its own result file the moment it finishes. Session termination
   therefore costs at most the task in progress.

2. Every task persists RAW PREDICTED PROBABILITIES and TRUE LABELS, not
   computed metrics. Any metric -- including one a reviewer asks for months
   from now -- can then be derived without retraining a single model.

3. No leakage. Imputation, scaling, resampling and calibration fitting all
   happen strictly inside the training partition. The test fold is touched
   exactly once, for prediction.

4. The calibration slice is held out for EVERY method, including 'none', so
   that all arms see the same amount of training data. The calibration slice
   is never resampled: it must retain the natural prevalence.

Author-facing entry points:
    ensure_dependencies()    -- install what is missing (call this first)
    check_dependencies()     -- report only, installs nothing
    list_datasets()          -- what is available right now
    load_dataset(name)       -- (X, y)
    smoke_test()             -- ~1 minute, proves the pipeline works
    run_grid(cfg)            -- the whole study, resumable
    pending_count(cfg)       -- how much is left
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, asdict, field
from typing import Callable, Dict, List, Optional, Tuple


# numpy and pandas are required at import time; install them from
# requirements.txt. (The runs that produced the paper used an import-time
# pip bootstrap and a global warning filter here; both were removed in the
# public release because they change the caller's environment. Neither
# affects any prediction or metric.)
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

ROOT = os.environ.get("CALIB_ROOT", os.path.abspath("calibration_study"))
DATA_DIR = os.path.join(ROOT, "data")
# Patient-grouped run (diabetes130); see the module docstring.
RESULTS_DIR = os.path.join(ROOT, "results_v4_grouped")
RESULTS_DIR_FIXEDPOS = os.path.join(ROOT, "results_v4_grouped_fixedpos")
# Encounter-level run of the other datasets (CONFIG_VERSION_ORIGINAL).
RESULTS_DIR_ORIGINAL = os.path.join(ROOT, "results_v2")
RESULTS_DIR_FIXEDPOS_ORIGINAL = os.path.join(ROOT, "results_v3_fixedpos")
# Experiment IIb holds the number of positives at the count Experiment II
# used at this prevalence (its lowest level, which keeps every negative).
FIXEDPOS_REF_PREV = 0.01
LOG_DIR = os.path.join(ROOT, "logs")

# Bump this when anything that changes numerical results changes.
# Results carrying an older version are ignored, not silently reused.
# v2 (Nov 2026): seeding made paired. In v1 a single task seed, derived from
# every field of the task including method and classifier, drove the
# Experiment II subsample, the calibration slice and the model. Different
# arms were therefore trained -- and in Experiment II also evaluated -- on
# different rows. v2 derives each random draw from only the fields it should
# depend on; see TaskSpec below.
CONFIG_VERSION = "v4g"            # patient-grouped run (see the module docstring)
CONFIG_VERSION_ORIGINAL = "v2"    # encounter-level run of the other datasets

# Which run to reproduce; see the module docstring.
RUN = os.environ.get("CALIB_RUN", "grouped")
if RUN not in ("grouped", "original"):
    raise ValueError("CALIB_RUN must be 'grouped' or 'original'")
if RUN == "original":
    RESULTS_DIR = RESULTS_DIR_ORIGINAL
    RESULTS_DIR_FIXEDPOS = RESULTS_DIR_FIXEDPOS_ORIGINAL
    CONFIG_VERSION = CONFIG_VERSION_ORIGINAL


def ensure_dirs() -> None:
    for d in (ROOT, DATA_DIR, RESULTS_DIR, RESULTS_DIR_FIXEDPOS, LOG_DIR):
        os.makedirs(d, exist_ok=True)


def log(msg: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    try:
        ensure_dirs()
        with open(os.path.join(LOG_DIR, "run.log"), "a") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


# ==========================================================================
# 0. DEPENDENCIES
# ==========================================================================
# Declared here rather than left to the notebook so that the harness can be
# run on a bare machine in October, after the subscription lapses, without
# anyone having to remember what Colab happened to preinstall in September.
#
# Version floors, not pins. Colab already ships recent numpy, pandas,
# scikit-learn and torch; pinning exact versions would force pip to
# uninstall and rebuild them on every fresh session, which costs minutes of
# a window that is the binding constraint of this study. Floors keep what is
# already there when it is new enough.

# (import name, pip spec, tier, what it is for)
#   core       -- nothing runs without it
#   experiment -- one tranche needs it; the rest of the study proceeds
#   optional   -- there is a working fallback in the code
DEPENDENCIES: List[Tuple[str, str, str, str]] = [
    ("numpy",            "numpy>=1.24",              "core",
     "arrays, the saved probability store"),
    ("pandas",           "pandas>=2.0",              "core",
     "dataset frames, result aggregation"),
    ("sklearn",          "scikit-learn>=1.3",        "core",
     "pipeline, CV, logistic regression, isotonic, metrics"),
    ("imblearn",         "imbalanced-learn>=0.11",   "core",
     "SMOTE family, RUS/ROS, SMOTEENN"),
    ("joblib",           "joblib>=1.3",              "core",
     "parallel task execution"),
    ("scipy",            "scipy>=1.10",              "core",
     "Friedman test"),
    ("xgboost",          "xgboost>=2.0",             "core",
     "one of the five main-grid classifiers"),
    ("lightgbm",         "lightgbm>=4.0",            "core",
     "one of the five main-grid classifiers"),
    ("ucimlrepo",        "ucimlrepo>=0.0.7",         "core",
     "fetches cervical and diabetes130"),
    ("statsmodels",      "statsmodels>=0.14",        "core",
     "mixed-effects models (optional; not used in the paper)"),
    ("matplotlib",       "matplotlib>=3.7",          "core",
     "Figures 1 and 2"),
    ("torch",            "torch>=2.0",               "experiment",
     "autoencoder tranche (Section 4) only"),
    ("pyarrow",          "pyarrow>=14.0",            "optional",
     "parquet dataset cache; falls back to pickle"),
    ("scikit_posthocs",  "scikit-posthocs>=0.8",     "optional",
     "Nemenyi post-hoc table; Friedman still runs without it"),
]

# torch is multiple gigabytes and is preinstalled on Colab. Installing it
# here would silently burn a large part of the compute window on a download,
# so its absence is reported and never fixed automatically.
NEVER_AUTO_INSTALL = {"torch"}


def _in_worker() -> bool:
    """True inside a loky/multiprocessing worker.

    This matters. _run_one imports this module in every worker, so if
    installation ran on import -- or ran unguarded -- then run_grid with
    n_jobs=-1 would launch one pip process per core against the same
    site-packages at the same time. That race can leave a half-written
    package behind and take the whole environment down mid-grid.
    """
    try:
        import multiprocessing as mp
        return mp.parent_process() is not None
    except Exception:
        return False


def check_dependencies(verbose: bool = True) -> "pd.DataFrame":
    """Report what is importable. Installs nothing. Safe to call anywhere."""
    import importlib
    rows = []
    for mod, spec, tier, purpose in DEPENDENCIES:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "?")
            rows.append(dict(module=mod, status="ok", version=ver,
                             tier=tier, pip=spec, purpose=purpose))
        except Exception:
            rows.append(dict(module=mod, status="MISSING", version=None,
                             tier=tier, pip=spec, purpose=purpose))
    df = pd.DataFrame(rows)
    if verbose:
        for r in rows:
            mark = "ok  " if r["status"] == "ok" else "MISS"
            ver = f" {r['version']}" if r["version"] else ""
            log(f"  {mark} {r['module']:16s}{ver:12s} [{r['tier']}]")
    return df


def ensure_dependencies(install: bool = True, verbose: bool = True,
                        include_optional: bool = True) -> bool:
    """Install whatever is missing, once, from the parent process.

    Call this from notebook cell 2 before anything else. It is idempotent:
    a second call on a satisfied environment does nothing and costs the
    price of a few imports.

    Returns True when every 'core' dependency is importable afterwards.
    A missing 'experiment' or 'optional' package is reported and does not
    make this return False -- the study is designed so that those tranches
    can be absent without invalidating the rest.
    """
    if _in_worker():
        # A worker must never install. See _in_worker().
        return True

    before = check_dependencies(verbose=False)
    missing = before[before.status == "MISSING"]
    if not include_optional:
        missing = missing[missing.tier != "optional"]

    blocked = missing[missing.module.isin(NEVER_AUTO_INSTALL)]
    installable = missing[~missing.module.isin(NEVER_AUTO_INSTALL)]

    if len(installable):
        specs = installable.pip.tolist()
        if not install:
            log(f"missing (not installing): {', '.join(specs)}")
        else:
            log(f"installing {len(specs)}: {', '.join(specs)}")
            import subprocess
            base = [sys.executable, "-m", "pip", "install", "-q"]
            try:
                proc = subprocess.run(base + specs, capture_output=True,
                                      text=True, timeout=1800)
                # Debian/Ubuntu 23+ and recent Colab images mark the system
                # interpreter externally-managed and refuse to install into
                # it. The flag that overrides this does not exist on older
                # pip, so it is used only as a retry, never up front.
                if (proc.returncode != 0
                        and "externally-managed-environment" in
                            ((proc.stderr or "") + (proc.stdout or ""))):
                    log("  externally-managed environment; retrying")
                    proc = subprocess.run(
                        base + ["--break-system-packages"] + specs,
                        capture_output=True, text=True, timeout=1800)
                if proc.returncode != 0:
                    log("pip failed:\n" + (proc.stderr or "")[-2000:])
                else:
                    log("pip finished")
            except Exception as exc:
                log(f"pip could not be run: {type(exc).__name__}: {exc}")
            # importlib caches a failed import, so a package installed just
            # now stays invisible to this process without this.
            import importlib
            importlib.invalidate_caches()

    for _, r in blocked.iterrows():
        log(f"MISSING {r['module']} -- not installed automatically "
            f"({r['purpose']}). Install it yourself if you need that "
            f"tranche: pip install {r['pip']}")

    after = check_dependencies(verbose=verbose)
    core_missing = after[(after.tier == "core") & (after.status == "MISSING")]
    ok = len(core_missing) == 0

    if ok:
        log("all core dependencies satisfied")
    else:
        log("CORE DEPENDENCIES MISSING: "
            + ", ".join(core_missing.module.tolist())
            + " -- fix before running anything")

    # A GPU note here rather than in the notebook, so that a run started
    # from the command line in October reports the same thing.
    try:
        import torch
        log(f"  torch {torch.__version__} | CUDA "
            f"{'available: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT available (Section 4 will be slow)'}")
    except Exception:
        pass
    return ok


# ==========================================================================
# 1. DATASETS
# ==========================================================================
# Each entry declares how to obtain the data and how to derive a binary
# target. Loaders that need no manual download are marked curation="none".
# A loader that fails does not abort the run; the dataset is reported
# unavailable and the grid proceeds without it.


@dataclass
class DatasetSpec:
    name: str
    loader: Callable[[], Tuple[pd.DataFrame, np.ndarray]]
    source: str
    curation: str          # none | low | moderate | high
    expected_n: int
    expected_prev: str
    note: str = ""


def _openml(data_id: int, target: str, positive: str):
    """Fetch from OpenML by numeric id. No account, no credentialing."""
    def _load():
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        df = bunch.frame.copy()
        y_raw = df[target].astype(str).str.strip()
        y = (y_raw == positive).astype(int).to_numpy()
        X = df.drop(columns=[target])
        return X, y
    return _load


def _load_pima():
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=37, as_frame=True, parser="auto")
    df = b.frame.copy()
    y = (df["class"].astype(str) == "tested_positive").astype(int).to_numpy()
    X = df.drop(columns=["class"])
    # In Pima a recorded zero is a missing value for these five fields.
    # Encoding them as NaN is a documented methodological judgement, not a
    # convenience: leaving them as zero fabricates physiologically
    # impossible patients and distorts every downstream probability.
    for col in ["plas", "pres", "skin", "insu", "mass"]:
        if col in X.columns:
            X[col] = X[col].replace(0, np.nan)
    return X, y


def _load_sick():
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=38, as_frame=True, parser="auto")
    df = b.frame.copy()
    y = (df["Class"].astype(str) == "sick").astype(int).to_numpy()
    X = df.drop(columns=["Class"])
    # TBG is missing for essentially every record.
    X = X.drop(columns=[c for c in ["TBG", "TBG_measured"] if c in X.columns])
    return X, y


def _load_mammography():
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=310, as_frame=True, parser="auto")
    df = b.frame.copy()
    tgt = df.columns[-1]
    vals = df[tgt].astype(str).str.strip().str.replace("'", "")
    y = (vals == "1").astype(int).to_numpy()
    X = df.drop(columns=[tgt]).astype(float)
    return X, y


def _load_uci(uci_id: int, target: str, positive_fn, drop: List[str] = ()):
    """Load a UCI dataset through ucimlrepo.

    `drop` removes columns from X after the target has been taken out. It
    exists for leakage, not for tidiness -- see the cervical entry below.
    """
    def _load():
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=uci_id)
        X = repo.data.features.copy()
        ydf = repo.data.targets

        if ydf is None or len(getattr(ydf, "columns", [])) == 0:
            # Not every UCI entry designates a target in its metadata. When
            # none is designated, ucimlrepo returns targets=None and leaves
            # the label in features as an ordinary column -- which is why
            # `repo.data.targets.copy()` raised AttributeError on 'NoneType'
            # for id 383. Take the named column out of X instead of failing.
            if target not in X.columns:
                raise KeyError(
                    f"UCI {uci_id} designates no target and '{target}' is not "
                    f"among its columns: {list(X.columns)}")
            y = positive_fn(X[target]).astype(int).to_numpy()
            X = X.drop(columns=[target])
        else:
            ydf = ydf.copy()
            col = target if target in ydf.columns else ydf.columns[0]
            y = positive_fn(ydf[col]).astype(int).to_numpy()

        X = X.drop(columns=[c for c in drop if c in X.columns])
        return X, y
    return _load


def _local_csv(filename: str, target: str, positive_fn, drop: List[str] = ()):
    """For datasets distributed only through Kaggle. Place the CSV in
    DATA_DIR by hand; the loader reports clearly if it is absent."""
    def _load():
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{filename} not found in {DATA_DIR}. This dataset is "
                f"distributed through Kaggle and must be downloaded manually."
            )
        df = pd.read_csv(path)
        y = positive_fn(df[target]).astype(int).to_numpy()
        X = df.drop(columns=[target] + [c for c in drop if c in df.columns])
        return X, y
    return _load


DATASETS: Dict[str, DatasetSpec] = {
    # --- zero curation cost: fetched programmatically, run today -----------
    "pima": DatasetSpec(
        "pima", _load_pima, "OpenML id 37", "none", 768, "34.9%",
        "Smallest and cleanest. Use for all pipeline development."),
    "thyroid_sick": DatasetSpec(
        "thyroid_sick", _load_sick, "OpenML id 38", "none", 3772, "6.1%",
        "Mixed numeric/categorical with genuine missingness."),
    "mammography": DatasetSpec(
        "mammography", _load_mammography, "OpenML id 310", "none", 11183,
        "2.3%", "Severe imbalance, fully numeric. Carries the low-prevalence "
                "end of the argument on its own."),
    # --- low curation cost -------------------------------------------------
    # Biopsy is the outcome. Hinselmann, Schiller and Citology are the three
    # OTHER screening results recorded on the same visit; they are not risk
    # factors but near-duplicates of the label, and leaving them in X drives
    # AUROC towards 1 for every arm at once. That would flatten the very
    # discrimination axis this study needs, so they are dropped.
    "cervical": DatasetSpec(
        "cervical",
        _load_uci(383, "Biopsy",
                  lambda s: pd.to_numeric(s, errors="coerce").fillna(0) > 0,
                  drop=["Hinselmann", "Schiller", "Citology"]),
        "UCI id 383 (ucimlrepo)", "low", 858, "6.4%",
        "Heavy missingness in the sexual-history fields; '?' becomes NaN. "
        "Co-recorded screening results are dropped as leakage."),
    # --- moderate to high curation cost -----------------------------------
    "diabetes130": DatasetSpec(
        "diabetes130",
        _load_uci(296, "readmitted", lambda s: s.astype(str).str.strip() == "<30"),
        "UCI id 296 (ucimlrepo)", "high", 101766, "11.2%",
        "Large. Irregular categorical encodings and non-obvious missingness "
        "conventions. High-RAM runtime recommended."),
    # --- Kaggle-only: manual download, optional ----------------------------
    "stroke": DatasetSpec(
        "stroke",
        _local_csv("healthcare-dataset-stroke-data.csv", "stroke",
                   lambda s: pd.to_numeric(s, errors="coerce") > 0, drop=["id"]),
        "Kaggle (manual CSV into data/)", "low", 5110, "4.9%",
        "Kaggle only: place the CSV in data/ by hand."),
    "brfss": DatasetSpec(
        "brfss",
        _local_csv("diabetes_binary_health_indicators_BRFSS2015.csv",
                   "Diabetes_binary",
                   lambda s: pd.to_numeric(s, errors="coerce") > 0),
        "Kaggle (manual CSV into data/)", "moderate", 253680, "13.9%",
        "Kaggle only: place the CSV in data/ by hand. Largest dataset."),
}

_CACHE: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}


def _cache_read(name: str) -> Optional[pd.DataFrame]:
    """Parquet where available, pickle otherwise. Colab has pyarrow; a bare
    laptop may not, and the harness must run in both places unchanged."""
    pq = os.path.join(DATA_DIR, f"{name}.parquet")
    pk = os.path.join(DATA_DIR, f"{name}.pkl")
    if os.path.exists(pq):
        try:
            return pd.read_parquet(pq)
        except Exception:
            pass
    if os.path.exists(pk):
        return pd.read_pickle(pk)
    return None


def _cache_write(name: str, df: pd.DataFrame) -> None:
    try:
        df.to_parquet(os.path.join(DATA_DIR, f"{name}.parquet"), index=False)
    except Exception:
        try:
            df.to_pickle(os.path.join(DATA_DIR, f"{name}.pkl"))
        except Exception as exc:
            log(f"  (could not cache {name}: {exc})")


# Datasets whose rows are encounters of repeat patients. Maps the dataset to
# a function returning one group id per row, in the harness row order.
def _diabetes130_groups(y_harness):
    from ucimlrepo import fetch_ucirepo
    repo = fetch_ucirepo(id=296)
    ids = repo.data.ids
    y_repo = (repo.data.targets.iloc[:, 0].astype(str).str.strip() == "<30") \
        .astype(int).to_numpy()
    if len(y_repo) != len(y_harness) or not np.array_equal(y_repo, y_harness):
        raise RuntimeError("diabetes130: ucimlrepo row order differs from the "
                           "cached data; patient groups would be misaligned")
    return ids["patient_nbr"].to_numpy()


GROUP_LOADERS = {"diabetes130": _diabetes130_groups}
if RUN == "original":
    GROUP_LOADERS = {}   # the original run used encounter-level splits throughout
_GROUP_CACHE: Dict[str, Optional[np.ndarray]] = {}


def load_groups(name: str) -> Optional[np.ndarray]:
    """Patient id per row, or None for datasets without one. Cached to
    DATA_DIR so that workers read a file instead of refetching."""
    if name in _GROUP_CACHE:
        return _GROUP_CACHE[name]
    if name not in GROUP_LOADERS:
        _GROUP_CACHE[name] = None
        return None
    path = os.path.join(DATA_DIR, f"{name}__groups.npy")
    if os.path.exists(path):
        g = np.load(path, allow_pickle=False)
    else:
        _, y = load_dataset(name)
        g = np.asarray(GROUP_LOADERS[name](np.asarray(y).astype(int)))
        ensure_dirs()
        np.save(path, g)
    _GROUP_CACHE[name] = g
    return g


def load_dataset(name: str, use_cache: bool = True):
    if use_cache and name in _CACHE:
        return _CACHE[name]
    df = _cache_read(name)
    if df is not None:
        y = df["__target__"].to_numpy().astype(int)
        X = df.drop(columns=["__target__"])
    else:
        spec = DATASETS[name]
        X, y = spec.loader()
        X = X.reset_index(drop=True)
        y = np.asarray(y).astype(int)
        ensure_dirs()
        out = X.copy()
        out["__target__"] = y
        _cache_write(name, out)
    _CACHE[name] = (X, y)
    return X, y


def list_datasets(verbose: bool = True) -> pd.DataFrame:
    """Attempt every loader and report what is actually available.
    Run this FIRST. It is the cheapest way to find out what the study
    can be built from today."""
    ensure_dirs()
    rows = []
    for name, spec in DATASETS.items():
        try:
            t0 = time.time()
            X, y = load_dataset(name)
            rows.append(dict(
                dataset=name, status="OK", n=len(y),
                positives=int(y.sum()),
                prevalence=f"{100 * y.mean():.2f}%",
                features=X.shape[1], seconds=round(time.time() - t0, 1),
                curation=spec.curation, source=spec.source))
        except Exception as exc:
            rows.append(dict(
                dataset=name, status=f"UNAVAILABLE: {type(exc).__name__}",
                n=None, positives=None, prevalence=None, features=None,
                seconds=None, curation=spec.curation, source=spec.source))
            if verbose:
                log(f"{name}: unavailable -- {exc}")
    return pd.DataFrame(rows)


# ==========================================================================
# 2. PREPROCESSING
# ==========================================================================


def make_preprocessor(X: pd.DataFrame):
    """Numeric: median impute then standardise. Categorical: most-frequent
    impute then one-hot. Fitted on the training partition only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                            min_frequency=10)
    except TypeError:                       # scikit-learn < 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("sc", StandardScaler())]), num),
         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                           ("oh", ohe)]), cat)],
        remainder="drop", sparse_threshold=0)


def coerce_frame(X: pd.DataFrame) -> pd.DataFrame:
    """UCI files use '?' for missing and store numbers as object columns."""
    X = X.copy()
    for c in X.columns:
        if X[c].dtype == object:
            s = X[c].replace({"?": np.nan, "": np.nan, "NA": np.nan})
            num = pd.to_numeric(s, errors="coerce")
            # If nearly everything parses as a number, it is a number.
            if num.notna().sum() >= 0.95 * s.notna().sum() and s.notna().sum() > 0:
                X[c] = num
            else:
                X[c] = s.astype(str)
    return X


# ==========================================================================
# 3. IMBALANCE METHODS
# ==========================================================================
# Two distinct mechanisms live here. Resamplers alter the training
# distribution; class weighting alters the loss. Both are in scope, but NOT
# because one shifts the prior and the other does not -- they both do.
# Balanced class weighting equalises the total weight carried by each class,
# which is importance weighting towards a balanced prior and is therefore
# the continuous analogue of random over-sampling. Empirically the two are
# indistinguishable: on a 10% prevalence problem both land at E:O ~ 3.4.
#
# The distinction that IS the result is a different one. Resampling and
# weighting both shift the prior by a factor that is known in closed form,
# so both are correctable for free -- provided the correction is given the
# model's EFFECTIVE training prior rather than the nominal prevalence of the
# training matrix. For a resampler those coincide; for class weighting they
# do not, because the rows are untouched and only their weights change.
# prior_after() below returns the effective prior for both mechanisms, and
# it is what the analytic correction in analysis.py consumes.


def get_sampler(method: str, seed: int):
    from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTEENN

    if method in ("none", "class_weight"):
        return None
    if method == "smote":
        return SMOTE(random_state=seed, k_neighbors=5)
    if method == "borderline_smote":
        return BorderlineSMOTE(random_state=seed, k_neighbors=5)
    if method == "adasyn":
        return ADASYN(random_state=seed, n_neighbors=5)
    if method == "ros":
        return RandomOverSampler(random_state=seed)
    if method == "rus":
        return RandomUnderSampler(random_state=seed)
    if method == "smote_enn":
        return SMOTEENN(random_state=seed)
    raise ValueError(f"unknown imbalance method: {method}")


ALL_METHODS = ["none", "smote", "borderline_smote", "adasyn",
               "rus", "ros", "smote_enn", "class_weight"]


def prior_after(method: str, y_resampled: np.ndarray) -> float:
    """The prior the fitted model has effectively been trained towards.

    For every resampler this is just the prevalence of the resampled
    training matrix. For 'class_weight' the matrix is unchanged, so that
    number would be the NATURAL prevalence and would imply no shift at all
    -- which is wrong, and is why an analytic correction driven by the
    nominal prevalence leaves the class-weighted arm completely uncorrected.

    Balanced weighting assigns w_c = n / (k * n_c), so the total weight
    carried by each class is n / k: exactly equal. The effective prior is
    therefore 0.5, the same target a balanced resampler reaches. The same
    holds for XGBoost's scale_pos_weight = n_neg / n_pos.
    """
    if method == "class_weight":
        return 0.5
    return float(np.mean(y_resampled))


# ==========================================================================
# 4. CLASSIFIERS
# ==========================================================================
# Documented defaults throughout. Extensive hyperparameter search is
# excluded by methodological decision, not by time pressure: the research
# question concerns the relative behaviour of imbalance-handling strategies
# under a fixed modelling configuration, not maximal absolute performance.
# This is the prepared answer to the reviewer who asks.


def get_classifier(name: str, seed: int, balanced: bool, pos_weight: float = 1.0):
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            max_iter=2000, C=1.0, solver="lbfgs",
            class_weight="balanced" if balanced else None, random_state=seed)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=1,
            class_weight="balanced" if balanced else None, random_state=seed)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=1,
            class_weight="balanced" if balanced else None, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            tree_method="hist", n_jobs=1, random_state=seed,
            scale_pos_weight=pos_weight if balanced else 1.0)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=300, num_leaves=31, learning_rate=0.1,
            n_jobs=1, random_state=seed, verbose=-1,
            class_weight="balanced" if balanced else None)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                             early_stopping=True, random_state=seed)
    raise ValueError(f"unknown classifier: {name}")


ALL_CLASSIFIERS = ["logreg", "random_forest", "extra_trees",
                   "xgboost", "lightgbm", "mlp"]
# 'mlp' does not accept class weights; the class_weight arm skips it.
SUPPORTS_CLASS_WEIGHT = {"logreg", "random_forest", "extra_trees",
                         "xgboost", "lightgbm"}


# ==========================================================================
# 5. TASK IDENTITY AND PERSISTENCE
# ==========================================================================


@dataclass(frozen=True)
class TaskSpec:
    dataset: str
    method: str
    classifier: str
    repeat: int
    fold: int
    prevalence: Optional[float] = None    # Experiment II only
    representation: str = "raw"           # raw | autoencoder
    design: str = "standard"              # v3: standard | fixedpos

    def key(self) -> str:
        parts = [CONFIG_VERSION, self.dataset, self.method, self.classifier,
                 str(self.repeat), str(self.fold), str(self.prevalence),
                 self.representation]
        # v3: appended only for the new design, so every standard task keeps
        # the task id it had in v2.
        if self.design != "standard":
            parts.append(self.design)
        return "__".join(parts)

    def task_id(self) -> str:
        return hashlib.sha1(self.key().encode()).hexdigest()[:16]

    def seed(self) -> int:
        """Task-level seed. Recorded in the metadata only; no random draw
        uses it, because it depends on the method and the classifier."""
        return _hash_seed(self.key())

    # ---- Paired seeding (v2) ----------------------------------------------
    # Each random draw depends only on what it should depend on, so that every
    # arm and every classifier sees the same rows:
    #   subsample   dataset, prevalence, repeat       (Experiment II)
    #   split       dataset, prevalence, repeat, fold (calibration slice)
    #   autoencoder dataset, prevalence, repeat, fold (Experiment III)
    #   sampler     + method       -> same resampled matrix for every classifier
    #   model       + classifier   -> same learner seed under every arm
    def _s(self, *parts) -> int:
        return _hash_seed("__".join([CONFIG_VERSION, *map(str, parts)]))

    def subsample_seed(self) -> int:
        if self.design == "fixedpos":
            # Independent of the prevalence on purpose: the same permutation
            # of positives and of negatives is used at every level, so the
            # levels of one repeat are nested and share the same positives.
            return self._s("subsample_fixedpos", self.dataset, self.repeat)
        return self._s("subsample", self.dataset, self.prevalence, self.repeat)

    def split_seed(self) -> int:
        return self._s("split", self.dataset, self.prevalence, self.repeat, self.fold)

    def ae_seed(self) -> int:
        return self._s("ae", self.dataset, self.prevalence, self.repeat, self.fold)

    def sampler_seed(self) -> int:
        return self._s("sampler", self.dataset, self.prevalence, self.repeat,
                       self.fold, self.representation, self.method)

    def model_seed(self) -> int:
        return self._s("model", self.dataset, self.prevalence, self.repeat,
                       self.fold, self.representation, self.classifier)


def _rows_sha(r) -> str:
    return hashlib.sha1(np.sort(np.asarray(r, dtype=np.int64)).tobytes()).hexdigest()[:16]


def _hash_seed(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) % (2**31)


def results_dir_for(spec: TaskSpec) -> str:
    return RESULTS_DIR_FIXEDPOS if spec.design == "fixedpos" else RESULTS_DIR


def result_path(spec: TaskSpec) -> str:
    return os.path.join(results_dir_for(spec), f"{spec.task_id()}.npz")


def completed_ids() -> set:
    ensure_dirs()
    out = set()
    for d in (RESULTS_DIR, RESULTS_DIR_FIXEDPOS):
        out |= {f[:-4] for f in os.listdir(d) if f.endswith(".npz")}
    return out


def save_result(spec: TaskSpec, payload: dict) -> None:
    """Atomic: write to a temporary name, then rename. A killed session can
    leave a .tmp file behind but never a half-written result."""
    ensure_dirs()
    final = result_path(spec)
    tmp = final + ".tmp"
    # Write through a file handle: np.savez_compressed would otherwise
    # append '.npz' to a name that does not already end in it.
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **payload)
    os.replace(tmp, final)


def load_result(path: str) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


# ==========================================================================
# 6. THE PIPELINE  (one task)
# ==========================================================================


def _subsample_to_prevalence(y: np.ndarray, target_prev: float, rng) -> np.ndarray:
    """Return indices giving the requested positive prevalence by dropping
    positives (never by duplicating), so the negative class is untouched."""
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    # n_pos / (n_pos + len(neg)) = target  ->  n_pos = target*len(neg)/(1-target)
    n_pos = int(round(target_prev * len(neg) / (1 - target_prev)))
    if n_pos > len(pos):
        return None                       # cannot reach this prevalence
    keep_pos = rng.choice(pos, size=max(n_pos, 5), replace=False)
    idx = np.concatenate([keep_pos, neg])
    rng.shuffle(idx)
    return idx


def _subsample_fixed_positives(y: np.ndarray, target_prev: float, rng,
                               ref_prev: float = FIXEDPOS_REF_PREV):
    """v3, Experiment IIb. Keep a FIXED number of positives and reach the
    target prevalence by dropping negatives.

    n_pos is the number of positives Experiment II keeps at ref_prev (all
    negatives retained), so the ref_prev level is the same design as in
    Experiment II and every higher level has the same positive count with
    fewer negatives. The rng is seeded without the prevalence, so the
    positives are identical across levels and the negatives are nested.
    Returns (indices, n_pos) or (None, n_pos) if unreachable.
    """
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = int(round(ref_prev * len(neg) / (1 - ref_prev)))
    pos_perm = rng.permutation(pos)
    neg_perm = rng.permutation(neg)
    n_neg = int(round(n_pos * (1 - target_prev) / target_prev))
    if target_prev >= ref_prev:
        # At the reference level the rounding of n_pos can ask for a few
        # more negatives than exist; that level keeps every negative.
        n_neg = min(n_neg, len(neg))
    if n_pos > len(pos) or n_neg > len(neg) or n_pos < 5:
        return None, n_pos
    idx = np.concatenate([pos_perm[:n_pos], neg_perm[:n_neg]])
    rng.shuffle(idx)
    return idx, n_pos


_OUTER_CACHE: Dict[tuple, list] = {}


def _grouped_outer(spec: TaskSpec, y: np.ndarray, grp: np.ndarray,
                   n_splits: int):
    """StratifiedGroupKFold outer split, cached per (dataset, prevalence,
    design, repeat) because it is costly on ~70k patients and identical for
    every arm, classifier and fold of the repeat."""
    from sklearn.model_selection import StratifiedGroupKFold
    key = (spec.dataset, spec.prevalence, spec.design, spec.repeat, len(y),
           int(y.sum()))
    if key not in _OUTER_CACHE:
        sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                   random_state=1000 + spec.repeat)
        _OUTER_CACHE[key] = list(sgk.split(np.zeros(len(y)), y, grp))
    return _OUTER_CACHE[key][spec.fold]


def run_task(spec: TaskSpec, X: pd.DataFrame, y: np.ndarray,
             cal_frac: float = 0.2, n_splits: int = 5,
             groups: Optional[np.ndarray] = None) -> dict:
    """Execute one (dataset, method, classifier, repeat, fold) task.

    Order of operations, which is the whole point:
        outer split  ->  calibration slice carved from TRAIN only
        ->  preprocessor fitted on model-train only
        ->  resampling applied to model-train only
        ->  classifier fitted
        ->  Platt / isotonic fitted on the untouched calibration slice
        ->  predict once on the test fold
    """
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    t0 = time.time()
    seed = spec.seed()
    X = coerce_frame(X)
    rows = np.arange(len(y))          # original row ids, persisted for audit
    grp = None if groups is None else np.asarray(groups)

    # ---- Experiment IIb (v3): fixed positives, negatives dropped ----------
    fixedpos_info = {}
    if spec.design == "fixedpos":
        if spec.prevalence is None:
            raise ValueError("fixedpos needs a prevalence")
        rng = np.random.default_rng(spec.subsample_seed())
        idx, n_pos_fixed = _subsample_fixed_positives(y, spec.prevalence, rng)
        if idx is None:
            raise ValueError(f"fixedpos prevalence {spec.prevalence} unreachable")
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
        rows = rows[idx]
        grp = None if grp is None else grp[idx]
        fixedpos_info = dict(n_pos_fixed=n_pos_fixed, n_subsample=int(len(y)),
                             fixedpos_ref_prev=FIXEDPOS_REF_PREV)

    # ---- Experiment II: induce a controlled prevalence -------------------
    elif spec.prevalence is not None:
        # One subsample per (dataset, prevalence, repeat): every arm, every
        # classifier and every fold of the repeat share it, so the five folds
        # are a true partition of one dataset.
        rng = np.random.default_rng(spec.subsample_seed())
        idx = _subsample_to_prevalence(y, spec.prevalence, rng)
        if idx is None:
            raise ValueError(f"prevalence {spec.prevalence} unreachable")
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
        rows = rows[idx]
        grp = None if grp is None else grp[idx]

    # ---- outer fold -------------------------------------------------------
    if grp is None:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=1000 + spec.repeat)
        train_idx, test_idx = list(skf.split(X, y))[spec.fold]
    else:
        # Grouped datasets: whole patients go to one fold. Splits depend only on y, the
        # groups and the seed, so they are cached per subsample.
        train_idx, test_idx = _grouped_outer(spec, y, grp, n_splits)
    X_tr_all, y_tr_all = X.iloc[train_idx], y[train_idx]
    X_te, y_te = X.iloc[test_idx], y[test_idx]

    # ---- calibration slice, held out for EVERY arm ------------------------
    rows_tr = rows[train_idx]
    if grp is None:
        X_fit, X_cal, y_fit, y_cal, rows_fit, rows_cal = train_test_split(
            X_tr_all, y_tr_all, rows_tr, test_size=cal_frac, stratify=y_tr_all,
            random_state=spec.split_seed())
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        g_tr = grp[train_idx]
        k = int(round(1 / cal_frac))
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True,
                                   random_state=spec.split_seed())
        fit_pos, cal_pos = next(sgk.split(np.zeros(len(y_tr_all)), y_tr_all, g_tr))
        X_fit, X_cal = X_tr_all.iloc[fit_pos], X_tr_all.iloc[cal_pos]
        y_fit, y_cal = y_tr_all[fit_pos], y_tr_all[cal_pos]
        rows_fit, rows_cal = rows_tr[fit_pos], rows_tr[cal_pos]
        g_te, g_fit, g_cal = set(grp[test_idx]), set(g_tr[fit_pos]), set(g_tr[cal_pos])
        if (g_te & g_fit) or (g_te & g_cal) or (g_fit & g_cal):
            raise RuntimeError("patient overlap between fit/cal/test partitions")

    # ---- preprocessing fitted on the model-training partition alone -------
    pre = make_preprocessor(X_fit)
    Z_fit = pre.fit_transform(X_fit)
    Z_cal = pre.transform(X_cal)
    Z_te = pre.transform(X_te)

    prev_fit_before = float(np.mean(y_fit))

    # ---- optional autoencoder representation ------------------------------
    ae_info = {}
    if spec.representation == "autoencoder":
        Z_fit, Z_cal, Z_te, ae_info = autoencoder_transform(
            Z_fit, Z_cal, Z_te, seed=spec.ae_seed())

    # ---- resampling: training partition only ------------------------------
    sampler = get_sampler(spec.method, spec.sampler_seed())
    if sampler is not None:
        try:
            Z_res, y_res = sampler.fit_resample(Z_fit, y_fit)
        except ValueError:
            # e.g. too few minority neighbours for SMOTE at extreme
            # prevalence. Record the failure rather than silently
            # substituting a different method.
            raise
    else:
        Z_res, y_res = Z_fit, y_fit

    prev_fit_after = float(np.mean(y_res))
    # The nominal prevalence above describes the training MATRIX; the
    # effective prior describes what the model was actually trained
    # towards. They differ for class weighting, and the analytic
    # correction needs the latter. See prior_after().
    prev_fit_effective = prior_after(spec.method, y_res)

    # ---- classifier -------------------------------------------------------
    balanced = (spec.method == "class_weight")
    pos_weight = ((len(y_res) - y_res.sum()) / max(y_res.sum(), 1)) if balanced else 1.0
    clf = get_classifier(spec.classifier, spec.model_seed(), balanced, pos_weight)
    clf.fit(Z_res, y_res)

    p_te = clf.predict_proba(Z_te)[:, 1]
    p_cal = clf.predict_proba(Z_cal)[:, 1]

    # ---- recalibration fitted on the natural-prevalence slice -------------
    eps = 1e-6
    lg = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))

    try:
        platt = LogisticRegression(max_iter=1000)
        platt.fit(lg(p_cal).reshape(-1, 1), y_cal)
        p_platt = platt.predict_proba(lg(p_te).reshape(-1, 1))[:, 1]
    except Exception:
        p_platt = np.full_like(p_te, np.nan)

    try:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        iso.fit(p_cal, y_cal)
        p_iso = iso.predict(p_te)
    except Exception:
        p_iso = np.full_like(p_te, np.nan)

    # The calibration slice is persisted too. It costs a few kilobytes and
    # it means any future recalibration strategy -- including one invented
    # after the subscription expires -- can be fitted and evaluated without
    # retraining a single model.
    payload = dict(
        y_true=y_te.astype(np.int8),

        p_raw=p_te.astype(np.float32),
        p_platt=np.asarray(p_platt, dtype=np.float32),
        p_iso=np.asarray(p_iso, dtype=np.float32),
        y_cal=np.asarray(y_cal, dtype=np.int8),
        p_cal=np.asarray(p_cal, dtype=np.float32),
        meta=json.dumps(dict(
            **asdict(spec),
            task_id=spec.task_id(), seed=seed,
            subsample_seed=spec.subsample_seed(), split_seed=spec.split_seed(),
            # Fingerprints of the original row ids in each partition. In v2
            # they are identical across arms and classifiers for the same
            # (dataset, prevalence, repeat, fold); check_pairing() verifies it.
            rows_test_sha=_rows_sha(rows[test_idx]),
            rows_cal_sha=_rows_sha(rows_cal),
            rows_fit_sha=_rows_sha(rows_fit),
            grouped=grp is not None,
            sampler_seed=spec.sampler_seed(), model_seed=spec.model_seed(),
            n_fit=int(len(y_fit)), n_cal=int(len(y_cal)), n_test=int(len(y_te)),
            prev_fit_before=prev_fit_before,
            prev_fit_after=prev_fit_after,
            prev_fit_effective=prev_fit_effective,
            prev_cal=float(np.mean(y_cal)),
            prev_test=float(np.mean(y_te)),
            n_features=int(Z_te.shape[1]),
            fit_seconds=round(time.time() - t0, 2),
            config_version=CONFIG_VERSION,
            **fixedpos_info,
            **ae_info)))
    return payload


# ==========================================================================
# 7. AUTOENCODER  (the GPU-bound tranche)
# ==========================================================================


def autoencoder_transform(Z_fit, Z_cal, Z_te, seed: int,
                          latent_ratio: float = 0.5, epochs: int = 100,
                          batch: int = 256, patience: int = 10):
    """Dense autoencoder fitted on the model-training partition ONLY,
    then used to encode all three partitions. Fitting it on anything else
    would leak the test distribution into the representation."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d_in = Z_fit.shape[1]
    d_lat = max(2, int(round(d_in * latent_ratio)))
    d_hid = max(d_lat + 1, int(round(d_in * 0.75)))

    enc = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                        nn.Linear(d_hid, d_lat))
    dec = nn.Sequential(nn.Linear(d_lat, d_hid), nn.ReLU(),
                        nn.Linear(d_hid, d_in))
    model = nn.Sequential(enc, dec).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()

    Xt = torch.tensor(np.asarray(Z_fit), dtype=torch.float32)
    n_val = max(1, int(0.1 * len(Xt)))
    perm = torch.randperm(len(Xt))
    val, tr = Xt[perm[:n_val]].to(dev), Xt[perm[n_val:]].to(dev)

    best, best_state, bad, n_epochs = float("inf"), None, 0, 0
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr), batch):
            b = tr[idx[i:i + batch]]
            opt.zero_grad()
            loss = lossf(model(b), b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = lossf(model(val), val).item()
        n_epochs = ep + 1
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: p.detach().clone() for k, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    def _enc(Z):
        with torch.no_grad():
            t = torch.tensor(np.asarray(Z), dtype=torch.float32).to(dev)
            return enc(t).cpu().numpy()

    info = dict(ae_latent_dim=d_lat, ae_input_dim=d_in,
                ae_epochs=n_epochs, ae_val_mse=round(float(best), 6),
                ae_device=dev)
    return _enc(Z_fit), _enc(Z_cal), _enc(Z_te), info


# ==========================================================================
# 8. GRID AND RUNNER
# ==========================================================================


# Combinations that are not worth their wall-clock cost. SMOTEENN applies
# edited nearest neighbours to the ALREADY oversampled matrix, so on
# diabetes130 it runs a neighbour search over roughly 180k rows for every
# one of the 25 folds, for every classifier. That single cell would run for
# days and displace Experiments II and III, which cannot be recovered after
# the window closes. SMOTEENN is still reported -- on the five datasets
# where it is affordable -- and the omission is a stated limitation rather
# than a silent gap.
DEFAULT_EXCLUSIONS: List[Tuple[str, str]] = [
    ("diabetes130", "smote_enn"),
    ("brfss", "smote_enn"),
]


@dataclass
class GridConfig:
    datasets: List[str]
    methods: List[str] = field(default_factory=lambda: ALL_METHODS[:])
    classifiers: List[str] = field(default_factory=lambda: ALL_CLASSIFIERS[:])
    repeats: int = 5
    n_splits: int = 5
    prevalences: Optional[List[float]] = None   # Experiment II
    representation: str = "raw"
    design: str = "standard"                    # v3: "fixedpos" = Experiment IIb
    # (dataset, method) pairs to skip. Defaults to DEFAULT_EXCLUSIONS;
    # pass [] to force the full cross-product.
    exclude: Optional[List[Tuple[str, str]]] = None


def natural_prevalence(dataset: str) -> Optional[float]:
    """The dataset's own positive rate, from its DatasetSpec, as a fraction.

    Read from the declared `expected_prev` string rather than by loading the
    data, because enumerate_grid runs on every pending_count call and must
    stay cheap. The declared value is rounded, so callers should treat it as
    a bound and not as an exact figure.
    """
    spec = DATASETS.get(dataset)
    if spec is None:
        return None
    try:
        return float(str(spec.expected_prev).strip().rstrip("%")) / 100.0
    except ValueError:
        return None


def prevalence_reachable(dataset: str, target: Optional[float]) -> bool:
    """Whether Experiment II can induce `target` on this dataset.

    _subsample_to_prevalence only ever DROPS positives -- duplicating them
    would be covert over-sampling and would contaminate the very comparison
    this study makes. Dropping positives can lower the positive rate but
    never raise it, so any target at or above the natural rate is
    unreachable by construction.

    Requesting one is what produced 900 ValueErrors: mammography is 2.3%
    positive, so 5%, 10% and 20% cannot exist for it, and diabetes130 at
    11.2% and brfss at 13.9% cannot reach 20%. Those combinations are
    skipped here rather than enumerated, attempted and logged as failures.
    """
    if target is None:
        return True
    nat = natural_prevalence(dataset)
    if nat is None:
        return True                      # unknown: let the task try and report
    return target < nat


def prevalence_plan(cfg: GridConfig) -> pd.DataFrame:
    """Which induced prevalences each dataset can actually supply.

    Worth printing before Experiment II: the gradient is deliberately
    ragged, since each dataset contributes only the levels below its own
    positive rate, and the paper should say so rather than imply a full
    rectangle was run.
    """
    rows = []
    for ds in cfg.datasets:
        nat = natural_prevalence(ds)
        for pv in (cfg.prevalences or []):
            rows.append(dict(dataset=ds, natural=nat, target=pv,
                             reachable=prevalence_reachable(ds, pv)))
    return pd.DataFrame(rows)


def enumerate_grid(cfg: GridConfig) -> List[TaskSpec]:
    out = []
    prevs = cfg.prevalences if cfg.prevalences else [None]
    excl = set(DEFAULT_EXCLUSIONS if cfg.exclude is None else cfg.exclude)
    for ds in cfg.datasets:
        for m in cfg.methods:
            if (ds, m) in excl:
                continue
            for c in cfg.classifiers:
                if m == "class_weight" and c not in SUPPORTS_CLASS_WEIGHT:
                    continue
                for pv in prevs:
                    if cfg.design == "fixedpos":
                        # Negatives are dropped, so any level at or above
                        # the reference is reachable whenever the dataset's
                        # own rate exceeds the reference.
                        nat = natural_prevalence(ds)
                        if pv is None or pv < FIXEDPOS_REF_PREV or (
                                nat is not None and nat <= FIXEDPOS_REF_PREV):
                            continue
                    elif not prevalence_reachable(ds, pv):
                        continue
                    for r in range(cfg.repeats):
                        for f in range(cfg.n_splits):
                            out.append(TaskSpec(ds, m, c, r, f, pv,
                                                cfg.representation,
                                                cfg.design))
    return out


def pending(cfg: GridConfig) -> List[TaskSpec]:
    """The set difference that makes this resumable. Called at the start of
    every run; a terminated session simply picks up here."""
    done = completed_ids()
    return [t for t in enumerate_grid(cfg) if t.task_id() not in done]


def pending_count(cfg: GridConfig) -> Tuple[int, int]:
    allt = enumerate_grid(cfg)
    done = completed_ids()
    return sum(1 for t in allt if t.task_id() not in done), len(allt)


# A single append to failures.jsonl is only atomic if it reaches the kernel
# as one write() of at most PIPE_BUF bytes. Buffered Python file objects
# give neither guarantee, so with n_jobs workers appending concurrently the
# records interleave: one logical failure is torn across several physical
# lines and the line count stops meaning anything. Keeping every record
# under this budget, and writing it with a single os.write() on an O_APPEND
# descriptor, makes each line whole.
_FAILURE_LINE_BUDGET = 3500


def log_failure(record: dict) -> None:
    """Append one JSON record to failures.jsonl atomically.

    The traceback is trimmed until the encoded line fits the budget, so a
    long trace costs detail rather than costing the integrity of the file.
    """
    ensure_dirs()
    trace = record.get("trace", "")
    line = json.dumps(record) + "\n"
    while len(line.encode()) > _FAILURE_LINE_BUDGET and len(trace) > 120:
        trace = trace[len(trace) // 2:]
        record = dict(record, trace="...(truncated)" + trace)
        line = json.dumps(record) + "\n"
    if len(line.encode()) > _FAILURE_LINE_BUDGET:
        record = dict(record, trace="...(dropped)")
        line = json.dumps(record) + "\n"

    path = os.path.join(LOG_DIR, "failures.jsonl")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode())
    finally:
        os.close(fd)


def read_failures(path: Optional[str] = None) -> pd.DataFrame:
    """Parse failures.jsonl, tolerating damage from older concurrent runs.

    Lines that do not parse are counted separately rather than raising, so
    a log written before log_failure() existed can still be read.
    """
    path = path or os.path.join(LOG_DIR, "failures.jsonl")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["id", "dataset", "method", "classifier",
                                     "prevalence", "representation", "error"])
    rows, damaged = [], 0
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                damaged += 1
                continue
            t = rec.get("task", {})
            rows.append(dict(
                id=rec.get("id"), dataset=t.get("dataset"),
                method=t.get("method"), classifier=t.get("classifier"),
                prevalence=t.get("prevalence"),
                representation=t.get("representation"),
                error=(rec.get("error") or "").split(":")[0]))
    df = pd.DataFrame(rows)
    df.attrs["damaged_lines"] = damaged
    return df


def failure_report(cfg: Optional[GridConfig] = None) -> pd.DataFrame:
    """What actually failed, and whether it still matters.

    A failure is only outstanding if no result file for that task exists;
    a task that failed once and succeeded on a later run is history, not a
    problem. That distinction is why a raw line count of failures.jsonl
    overstates the damage, often by a lot.
    """
    df = read_failures()
    damaged = df.attrs.get("damaged_lines", 0)
    if damaged:
        log(f"{damaged} unparseable lines (torn by concurrent appends "
            f"before log_failure(); they are not extra failures)")
    if df.empty:
        log("no parseable failures logged")
        return df
    done = completed_ids()
    df = df.copy()
    df["resolved"] = df["id"].isin(done)

    # A task that asked for an unreachable prevalence has no result and
    # never will, because it is no longer enumerated. Counting it as an
    # outstanding failure would make a permanently clean run look broken
    # forever, so it is classified as retired instead.
    df["retired"] = [
        not prevalence_reachable(d, p)
        for d, p in zip(df["dataset"], df["prevalence"])]

    uniq = df.drop_duplicates("id")
    outstanding = int((~uniq.resolved & ~uniq.retired).sum())
    log(f"{len(df)} records, {len(uniq)} distinct tasks: "
        f"{int(uniq.resolved.sum())} later succeeded, "
        f"{int(uniq.retired.sum())} retired as unreachable by design, "
        f"{outstanding} genuinely outstanding")
    if outstanding == 0:
        log("nothing outstanding -- this log is history; archiving it is safe")
    return df


def _run_one(spec: TaskSpec, n_splits: int) -> str:
    try:
        X, y = load_dataset(spec.dataset)
        payload = run_task(spec, X, y, n_splits=n_splits,
                           groups=load_groups(spec.dataset))
        save_result(spec, payload)
        return "ok"
    except Exception as exc:
        log_failure(dict(task=asdict(spec), id=spec.task_id(),
                         error=f"{type(exc).__name__}: {exc}",
                         trace=traceback.format_exc()[-1500:]))
        return f"FAIL {type(exc).__name__}"


def run_grid(cfg: GridConfig, n_jobs: int = -1, limit: Optional[int] = None,
             verbose_every: int = 25) -> dict:
    """Run everything outstanding. Safe to interrupt and safe to re-run:
    completed tasks are skipped, never recomputed."""
    from joblib import Parallel, delayed

    ensure_dirs()
    todo = pending(cfg)
    if limit:
        todo = todo[:limit]
    if not todo:
        log("nothing pending -- grid complete")
        return dict(ran=0, failed=0)

    # Preload datasets once in the parent so workers do not each refetch.
    for ds in sorted({t.dataset for t in todo}):
        load_dataset(ds)
        load_groups(ds)          # writes the group cache before workers start

    log(f"running {len(todo)} tasks on {n_jobs} workers")
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0,
                       batch_size=1)(
        delayed(_run_one)(t, cfg.n_splits) for t in todo)
    failed = sum(1 for r in results if r != "ok")
    dt = time.time() - t0
    log(f"done: {len(todo) - failed} ok, {failed} failed, "
        f"{dt/60:.1f} min ({dt/max(len(todo),1):.2f} s/task)")
    return dict(ran=len(todo) - failed, failed=failed, seconds=round(dt, 1))


def check_pairing(results_dir: Optional[str] = None) -> pd.DataFrame:
    """Audit that every arm and classifier saw the same rows. Groups saved
    results by (dataset, prevalence, representation, repeat, fold) and counts
    distinct row fingerprints per partition; every count must be 1."""
    rd = results_dir or RESULTS_DIR
    recs = []
    for fn in os.listdir(rd):
        if not fn.endswith(".npz"):
            continue
        m = json.loads(str(load_result(os.path.join(rd, fn))["meta"]))
        if m.get("config_version") != CONFIG_VERSION:
            continue
        recs.append(m)
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs)
    keys = ["dataset", "prevalence", "representation", "repeat", "fold"]
    out = (df.groupby(keys, dropna=False)
             .agg(tasks=("task_id", "size"),
                  test=("rows_test_sha", "nunique"),
                  cal=("rows_cal_sha", "nunique"),
                  fit=("rows_fit_sha", "nunique"))
             .reset_index())
    bad = out[(out[["test", "cal", "fit"]] != 1).any(axis=1)]
    log(f"check_pairing: {len(out)} groups, {len(bad)} unpaired")
    return out


# ==========================================================================
# 9. SMOKE TEST
# ==========================================================================


def smoke_test(dataset: str = "pima") -> bool:
    """Under a minute. Proves the pipeline runs, that resampling actually
    moves the training prevalence, and that results land on disk."""
    ensure_dirs()
    log(f"smoke test on {dataset}")
    X, y = load_dataset(dataset)
    log(f"  loaded: n={len(y)}, prevalence={100*y.mean():.2f}%, "
        f"features={X.shape[1]}")
    ok = True
    for method in ["none", "smote", "rus", "class_weight"]:
        spec = TaskSpec(dataset, method, "logreg", 0, 0)
        payload = run_task(spec, X, y)
        meta = json.loads(payload["meta"])
        save_result(spec, payload)
        exists = os.path.exists(result_path(spec))
        log(f"  {method:16s} train prev {meta['prev_fit_before']:.3f} "
            f"-> {meta['prev_fit_after']:.3f} "
            f"(effective {meta['prev_fit_effective']:.3f}) | "
            f"mean p(test) {payload['p_raw'].mean():.3f} | "
            f"test prev {meta['prev_test']:.3f} | "
            f"{meta['fit_seconds']}s | saved={exists}")
        ok = ok and exists
    log(f"smoke test {'PASSED' if ok else 'FAILED'}")
    return ok


def verify_resumption(dataset: str = "pima") -> bool:
    """Prove the resume logic instead of assuming it.

    Runs half of a small grid, confirms the pending count falls, completes
    it, then runs once more and confirms that nothing is recomputed. The
    entire schedule rests on a killed session costing at most the task in
    progress, so that property is tested before any real training starts.
    """
    ensure_dirs()
    log(f"resumption test on {dataset}")
    cfg = GridConfig(datasets=[dataset], methods=["none", "smote"],
                     classifiers=["logreg"], repeats=1, n_splits=5)

    before, total = pending_count(cfg)
    if before == 0:
        # A previous run already finished this grid, so the test would
        # measure nothing. Remove only these tasks' results.
        for t in enumerate_grid(cfg):
            p = result_path(t)
            if os.path.exists(p):
                os.remove(p)
        before, total = pending_count(cfg)
        log("  (cleared results from a previous resumption test)")
    log(f"  before partial run:  {before}/{total} pending")

    run_grid(cfg, n_jobs=2, limit=max(1, before // 2))
    mid, _ = pending_count(cfg)
    log(f"  after partial run: {mid}/{total} pending")
    run_grid(cfg, n_jobs=2)
    after, _ = pending_count(cfg)
    log(f"  after completing:  {after}/{total} pending")
    again = run_grid(cfg, n_jobs=2)
    ok = (mid < before) and (after == 0) and (again["ran"] == 0)
    log(f"resumption {'VERIFIED' if ok else 'FAILED'} "
        f"(re-run recomputed {again['ran']} tasks; must be 0)")
    return ok


if __name__ == "__main__":
    ensure_dirs()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "deps":
        sys.exit(0 if ensure_dependencies() else 1)
    elif cmd == "check":
        print(check_dependencies(verbose=False).to_string(index=False))
    elif cmd == "datasets":
        print(list_datasets().to_string(index=False))
    elif cmd == "smoke":
        sys.exit(0 if smoke_test() else 1)
    elif cmd == "resume":
        sys.exit(0 if verify_resumption() else 1)
    else:
        print(f"unknown command: {cmd}\n"
              "usage: python harness.py [deps|check|datasets|smoke|resume]")
        sys.exit(2)
