"""
analysis_v5.py
===========
v5 (11 Nov 2026) = analysis_v4.py plus, after the second audit: Holm-adjusted
exact sign-flip p-values with the intersection-union reading
(arms_vs_control_v5), per dataset x classifier differences between the two
prevalence designs (fixedpos_cell_differences, replacing the bootstrap), and
paper_numbers(), which together with reproduce_paper() regenerates every
results table and the statistics quoted in the Results section.

v4 (9 Nov 2026) = analysis_v3.py plus the changes requested in the audit of
8 Nov 2026. Everything in v3 is kept; v4 changes only what is listed here.

  1. Duplicates. collect() and clean() drop duplicate metric rows (same task
     and correction). The export of 8 Nov held 12 such rows (two tasks of
     diabetes130 / none / LightGBM / prevalence 0.02 / repeat 2, read twice);
     their metrics were identical, so no reported number changes.
  2. SMOTEENN. Every seven-arm comparison excludes SMOTEENN by default
     (EXCLUDED_ARMS); pass include_smoteenn=True for diagnostics.
  3. Intercept correction. The correction reported in the paper is the
     calibration-slice estimator "intercept_cal". The earlier transductive
     estimator ("intercept", offset solved on the test predictions) is kept in
     the store for traceability but is labelled "intercept_test" and left out
     of every default table.
  4. Inference unit. Datasets (n = 7) are the primary unit of inference:
     paired t-tests on dataset means with Holm correction, exact sign-flip
     p-values, and t intervals. A hierarchical model on dataset x classifier
     cell means (random dataset, dataset:method and dataset:classifier
     effects) is the sensitivity analysis. The 35 dataset-classifier blocks
     are no longer treated as independent.
  5. reproduce_paper() prints every statistic quoted in the paper from the
     exported parquet files, and export() writes export_v4/.

Everything downstream of training. Nothing here touches a model.

This module reads the saved predicted probabilities and derives metrics from
them. That separation is the reason the subscription deadline is not a cliff:
once the .npz files exist, every number in the paper -- including any metric
a reviewer requests in December -- is produced by re-running this file on a
laptop in under a minute.

Metrics implemented
-------------------
Discrimination : AUROC, AUPRC
Overall        : Brier score, and its Murphy decomposition into
                 reliability - resolution + uncertainty
Calibration    : calibration-in-the-large (intercept), calibration slope,
                 expected and maximum calibration error, E:O ratio
Clinical       : net benefit / decision-curve analysis

Recalibration strategies compared
---------------------------------
raw       : the model as fitted
platt     : logistic recalibration, fitted during training on a held-out
            slice at natural prevalence
isotonic  : non-parametric, same slice
analytic  : closed-form prior correction derived here from the recorded
            training prevalence. Computationally free, which is the point:
            if it recovers most of the calibration lost to resampling, the
            practical recommendation of the paper writes itself.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from harness_v3 import (RESULTS_DIR, RESULTS_DIR_FIXEDPOS, LOG_DIR,
                        CONFIG_VERSION, load_result, log)

EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


# `_clip` bounds every probability to [1e-6, 1-1e-6], so logit(p) never leaves
# +/-13.8. An offset beyond +/-40 would therefore have to be pushing an already
# saturated probability further into saturation, which no finite amount of data
# can justify; it is the signature of a diverging solver, not of a real effect.
_OFFSET_BOUND = 40.0


def _solve_offset(lo, target):
    """Solve  sum(sigmoid(lo + a)) = target  for the scalar a.

    Used both to recalibrate probabilities to an observed rate and to compute
    calibration-in-the-large. The left-hand side is strictly increasing in a,
    so bisection on a fixed bracket converges for every input, always, in a
    fixed number of steps.

    This replaces a Newton iteration that was correct in theory and unsafe in
    practice. Newton's step is g/h with h = -sum(mu*(1-mu)); when the
    probabilities saturate -- exactly what the analytic prior correction
    produces on an aggressively oversampled model -- h collapses towards zero
    while still clearing any small guard, the step explodes, and the next
    iteration drives h to exactly zero and breaks the loop *after* the damage,
    returning values on the order of 1e8. Bisection cannot do this: the answer
    is confined to the bracket by construction.

    Returns NaN when no solution exists inside the bracket, which happens when
    the target is unreachable -- an all-negative or all-positive outcome slice,
    where the maximum-likelihood offset is genuinely infinite.
    """
    lo = np.asarray(lo, dtype=float)
    lo = lo[np.isfinite(lo)]
    if lo.size == 0 or not np.isfinite(target):
        return np.nan

    def f(a):
        return float(np.sum(1.0 / (1.0 + np.exp(-(lo + a))))) - float(target)

    if f(-_OFFSET_BOUND) > 0.0 or f(_OFFSET_BOUND) < 0.0:
        return np.nan

    a_lo, a_hi = -_OFFSET_BOUND, _OFFSET_BOUND
    for _ in range(200):
        a_mid = 0.5 * (a_lo + a_hi)
        if f(a_mid) < 0.0:
            a_lo = a_mid
        else:
            a_hi = a_mid
        if a_hi - a_lo < 1e-12:
            break
    return 0.5 * (a_lo + a_hi)


# ==========================================================================
# Analytic prior correction
# ==========================================================================


def analytic_correction(p, prev_train_resampled: float, prev_target: float):
    """Undo the prior shift that resampling induces.

    Resampling to a prevalence pi_r while the population prevalence is pi_0
    multiplies the predicted odds by

        (pi_r / (1 - pi_r)) / (pi_0 / (1 - pi_0))

    Dividing the odds by that factor restores the original prior. At a 5%
    population prevalence and a balanced resampled training set the factor
    is 19: an actual 4% risk is reported as 44%, roughly eleven times too
    large. Nothing in AUROC or F1 reveals this, because the transformation
    is monotone and both metrics are invariant to monotone transformations.
    That invariance is why the field has not noticed.
    """
    pr, p0 = float(prev_train_resampled), float(prev_target)
    if not (0 < pr < 1 and 0 < p0 < 1):
        return np.asarray(p, dtype=float)
    factor = (pr / (1 - pr)) / (p0 / (1 - p0))
    odds = _clip(p) / (1 - _clip(p))
    corrected = odds / factor
    return corrected / (1 + corrected)


def empirical_intercept_correction(p, mean_observed: float):
    """A one-parameter alternative to the analytic correction.

    Shift the predicted log-odds by the single constant that makes the mean
    predicted probability match the observed event rate. This is Platt
    scaling with the slope fixed at one: one scalar, no refitting, no model.

    It exists because the analytic correction assumes the model's effective
    prior is the one recorded at training time. For random over- and
    under-sampling, and for class weighting, that assumption is close to
    exact. For SMOTE it is not:
    synthetic minority points alter the decision geometry as well as the
    prior, so the realised shift is smaller than the nominal one and the
    analytic correction overshoots. Reporting both corrections, and the gap
    between them, is a result in its own right -- it is direct evidence that
    SMOTE does something beyond reweighting the classes.
    """
    p = _clip(p)
    o = float(mean_observed)
    if not (0 < o < 1):
        return np.asarray(p, dtype=float)
    lo = logit(p)
    n = len(lo)
    a = _solve_offset(lo, n * o)          # mean(sigmoid(logit(p)+a)) = o
    if not np.isfinite(a):
        # No offset inside the bracket reaches the observed rate. Return the
        # predictions untouched rather than a silently mangled vector; the
        # caller's E:O will then show the uncorrected value, which is honest.
        return _clip(p)
    z = np.exp(lo + a)
    return z / (1 + z)


# ==========================================================================
# Metrics
# ==========================================================================


def calibration_intercept(y, p) -> float:
    """Calibration-in-the-large: logistic regression of the outcome on
    logit(p) with the slope fixed at one. Ideal value 0. Positive means
    systematic under-prediction, negative means over-prediction.

    Fixing the slope at one reduces the fit to a single scalar offset, and the
    maximum-likelihood condition for that offset is exactly
    sum(sigmoid(logit(p) + a)) = sum(y), which `_solve_offset` solves by
    bisection. NaN is returned when the outcome slice is all one class, where
    the maximum-likelihood offset is infinite and any finite number reported
    in its place would be an artefact.
    """
    y = np.asarray(y, dtype=float)
    if y.size == 0 or len(np.unique(y)) < 2:
        return np.nan
    a = _solve_offset(logit(p), float(np.sum(y)))
    return float(a) if np.isfinite(a) else np.nan


def calibration_slope(y, p) -> float:
    """Regression of the outcome on logit(p). Ideal value 1. Below one means
    predictions are too extreme at both ends -- the classic overfitting
    signature, and also what aggressive oversampling produces."""
    from sklearn.linear_model import LogisticRegression
    x = logit(p).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return np.nan
    try:
        lr = LogisticRegression(penalty=None, max_iter=1000)
    except TypeError:
        lr = LogisticRegression(penalty="none", max_iter=1000)
    try:
        lr.fit(x, y)
        return float(lr.coef_[0][0])
    except Exception:
        return np.nan


def ece_mce(y, p, n_bins: int = 10, strategy: str = "quantile"):
    """Expected and maximum calibration error. Equal-frequency bins by
    default: with 2% prevalence, equal-width bins leave most bins empty and
    the statistic becomes unstable."""
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    if len(edges) < 3:
        return np.nan, np.nan
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    ece, mce, n = 0.0, 0.0, len(p)
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        gap = abs(y[m].mean() - p[m].mean())
        ece += (m.sum() / n) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def brier_decomposition(y, p, n_bins: int = 10):
    """Murphy decomposition: Brier = reliability - resolution + uncertainty.
    Reliability is the calibration component and should fall to zero;
    resolution is the discrimination component and should be large."""
    y = np.asarray(y, dtype=float)
    p = _clip(p)
    base = y.mean()
    brier = float(np.mean((p - y) ** 2))
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return brier, np.nan, np.nan, float(base * (1 - base))
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    rel = res = 0.0
    n = len(p)
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        nk, ok, pk = m.sum(), y[m].mean(), p[m].mean()
        rel += nk * (pk - ok) ** 2
        res += nk * (ok - base) ** 2
    return brier, float(rel / n), float(res / n), float(base * (1 - base))


def net_benefit(y, p, threshold: float) -> float:
    """Decision-curve analysis. Net benefit of treating everyone whose
    predicted risk exceeds the threshold, expressed in true positives per
    patient after penalising false positives at the odds of the threshold.
    This is where miscalibration becomes a clinical harm rather than a
    statistical curiosity: a model that inflates risk crosses the treatment
    threshold for patients who should not cross it."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(y)
    treat = p >= threshold
    tp = float(np.sum((treat == 1) & (y == 1)))
    fp = float(np.sum((treat == 1) & (y == 0)))
    w = threshold / (1 - threshold)
    return (tp / n) - (fp / n) * w


def evaluate(y, p, thresholds=(0.05, 0.10, 0.20)) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(y).astype(int)
    p = _clip(p)
    out = {}
    if len(np.unique(y)) > 1:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = out["auprc"] = np.nan
    b, rel, res, unc = brier_decomposition(y, p)
    out.update(brier=b, reliability=rel, resolution=res, uncertainty=unc)
    out["cal_intercept"] = calibration_intercept(y, p)
    out["cal_slope"] = calibration_slope(y, p)
    e, m = ece_mce(y, p)
    out.update(ece=e, mce=m)
    out["mean_pred"] = float(p.mean())
    out["obs_rate"] = float(y.mean())
    out["eo_ratio"] = float(p.mean() / y.mean()) if y.mean() > 0 else np.nan
    for t in thresholds:
        out[f"nb@{t:g}"] = net_benefit(y, p, t)
    return out


# ==========================================================================
# Aggregation over saved results
# ==========================================================================


def calslice_intercept_correction(p_test, p_cal, y_cal):
    """Intercept correction estimated on the calibration slice ALONE and then
    applied, unchanged, to the evaluation fold.

    The offset a solves  sum(sigmoid(logit(p_cal) + a)) = sum(y_cal),  which
    is the maximum-likelihood calibration intercept on the calibration slice
    (slope fixed at one). Nothing from the evaluation fold -- neither its
    labels nor its predictions -- enters the estimate, so the corrected E:O on
    the evaluation fold is a genuine out-of-sample result rather than one that
    holds by construction (contrast empirical_intercept_correction, which
    matches the mean of the evaluation-fold predictions to the slice rate).

    Returns the uncorrected predictions if the slice holds a single class or
    no finite offset exists, so the caller sees the honest uncorrected value.
    """
    p_cal = _clip(p_cal)
    y_cal = np.asarray(y_cal, dtype=float)
    if y_cal.size == 0 or len(np.unique(y_cal)) < 2:
        return _clip(p_test)
    a = _solve_offset(logit(p_cal), float(np.sum(y_cal)))
    if not np.isfinite(a):
        return _clip(p_test)
    z = np.exp(logit(p_test) + a)
    return z / (1 + z)


def collect(strategies=("raw", "platt", "iso", "analytic", "intercept",
                        "intercept_cal"),
            results_dir: Optional[str] = None,
            progress_every: int = 500) -> pd.DataFrame:
    """Walk every saved result and produce one row per
    (task, recalibration strategy)."""
    rd = results_dir or RESULTS_DIR
    files = sorted(f for f in os.listdir(rd) if f.endswith(".npz"))
    rows = []
    for i, fn in enumerate(files):
        try:
            r = load_result(os.path.join(rd, fn))
            meta = json.loads(str(r["meta"]))
            # Never mix results from different harness versions.
            if meta.get("config_version", "v1") != CONFIG_VERSION:
                continue
            y = r["y_true"]
            for strat in strategies:
                if strat == "analytic":
                    # prev_fit_effective, not prev_fit_after: for class
                    # weighting the training matrix is untouched, so the
                    # nominal prevalence implies a factor of 1 and the
                    # correction silently does nothing. See prior_after()
                    # in harness_v2.py. The fallback keeps results written
                    # before that field existed readable.
                    #
                    # prev_cal, not prev_test: the natural prevalence is
                    # estimated from training data. Using the test rate
                    # here would be leakage.
                    prior = meta.get("prev_fit_effective",
                                     meta["prev_fit_after"])
                    p = analytic_correction(
                        r["p_raw"], prior, meta["prev_cal"])
                elif strat == "intercept":
                    p = empirical_intercept_correction(
                        r["p_raw"], meta["prev_cal"])
                elif strat == "intercept_cal":
                    # Fitted on the calibration slice only; see
                    # calslice_intercept_correction().
                    if "p_cal" not in r or "y_cal" not in r:
                        continue
                    p = calslice_intercept_correction(
                        r["p_raw"], r["p_cal"], r["y_cal"])
                else:
                    key = {"raw": "p_raw", "platt": "p_platt", "iso": "p_iso"}[strat]
                    if key not in r:
                        continue
                    p = r[key]
                if not np.isfinite(p).all():
                    continue
                row = dict(
                    dataset=meta["dataset"], method=meta["method"],
                    classifier=meta["classifier"], repeat=meta["repeat"],
                    fold=meta["fold"],
                    prevalence=meta.get("prevalence"),
                    representation=meta.get("representation", "raw"),
                    recalibration=strat,
                    prev_train_before=meta["prev_fit_before"],
                    prev_train_after=meta["prev_fit_after"],
                    prev_train_effective=meta.get("prev_fit_effective",
                                                  meta["prev_fit_after"]),
                    prev_test=meta["prev_test"],
                    fit_seconds=meta.get("fit_seconds"))
                row.update(evaluate(y, p))
                rows.append(row)
        except Exception as exc:
            log(f"collect: skipping {fn} -- {type(exc).__name__}: {exc}")
        if progress_every and (i + 1) % progress_every == 0:
            log(f"collect: {i+1}/{len(files)} files")
    return dedupe(pd.DataFrame(rows))


# ---- v4: duplicates, exclusions, labels ----------------------------------
KEYS = ["dataset", "method", "classifier", "repeat", "fold", "prevalence",
        "representation", "recalibration"]
EXCLUDED_ARMS = ("smote_enn",)
ARMS = ("none", "borderline_smote", "smote", "ros", "adasyn",
        "class_weight", "rus")
# What each stored strategy is called in the paper. "intercept" in the store
# is the v2 transductive estimator; the paper's intercept is intercept_cal.
PAPER_LABEL = {"raw": "raw", "analytic": "analytic", "intercept_cal": "intercept",
               "platt": "Platt", "iso": "isotonic",
               "intercept": "intercept_test"}
PAPER_STRATEGIES = ("raw", "analytic", "intercept_cal", "platt", "iso")


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate (task, correction) rows, keeping the first."""
    if df.empty:
        return df
    keys = [k for k in KEYS if k in df.columns]
    n = int(df.duplicated(keys).sum())
    if n:
        log(f"dedupe: dropped {n} duplicate metric rows")
    return df.drop_duplicates(keys).reset_index(drop=True)


def clean(df: pd.DataFrame, include_smoteenn: bool = False) -> pd.DataFrame:
    """dedupe() and, unless asked otherwise, drop SMOTEENN."""
    keys = [k for k in KEYS if k in df.columns]
    d = df.drop_duplicates(keys)
    if not include_smoteenn:
        d = d[~d["method"].isin(EXCLUDED_ARMS)]
    return d


EXPERIMENTS = ("main", "prevalence", "autoencoder", "all")


def select_experiment(df: pd.DataFrame, experiment: str = "main",
                      prevalence: Optional[float] = None) -> pd.DataFrame:
    """Isolate one experiment before aggregating. THIS IS NOT OPTIONAL.

    collect() walks the whole results directory, and all three experiments
    write into it. Without this filter, groupby('method') averages the main
    grid together with the autoencoder tranche and with every induced
    prevalence level at once -- producing a Table 1 that describes no
    experiment that was actually run.

        main        Experiment I   -- raw features, natural prevalence
        prevalence  Experiment II  -- raw features, induced prevalence
        autoencoder Experiment III -- learned representation
        all         no filter (diagnostics only, never for a paper table)

    `prevalence` narrows Experiment II to a single induced level.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {EXPERIMENTS}")
    d = df.copy()
    if experiment == "all":
        return d
    if "prevalence" not in d.columns:
        d["prevalence"] = np.nan
    if "representation" not in d.columns:
        d["representation"] = "raw"
    induced = d["prevalence"].notna()
    if experiment == "main":
        d = d[(d["representation"] == "raw") & ~induced]
    elif experiment == "prevalence":
        d = d[(d["representation"] == "raw") & induced]
        if prevalence is not None:
            d = d[np.isclose(d["prevalence"].astype(float), prevalence)]
    else:
        d = d[d["representation"] == "autoencoder"]
    if d.empty:
        log(f"select_experiment: no rows for experiment='{experiment}'"
            + (f", prevalence={prevalence}" if prevalence is not None else ""))
    return d


def headline(df: pd.DataFrame, experiment: str = "main") -> pd.DataFrame:
    """The table the paper is built around: for each imbalance method, what
    happened to discrimination versus what happened to calibration.

    Defaults to Experiment I. Pass experiment='autoencoder' or
    'prevalence' for the others; never aggregate across them.
    """
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration == "raw"]
    g = d.groupby("method").agg(
        auroc=("auroc", "mean"),
        auprc=("auprc", "mean"),
        cal_intercept=("cal_intercept", "mean"),
        cal_slope=("cal_slope", "mean"),
        ece=("ece", "mean"),
        brier=("brier", "mean"),
        reliability=("reliability", "mean"),
        mean_pred=("mean_pred", "mean"),
        obs_rate=("obs_rate", "mean"),
        eo_ratio=("eo_ratio", "mean"),
        n=("auroc", "size"))
    # v4: ratio of means (mean prediction / mean observed rate), which is
    # not inflated by averaging fold-level ratios.
    g["eo_ratio_of_means"] = g["mean_pred"] / g["obs_rate"]
    return g.round(4).sort_values("eo_ratio")


def recalibration_table(df: pd.DataFrame,
                        experiment: str = "main") -> pd.DataFrame:
    """Does the free fix work? Compares the recalibration strategies within
    each imbalance method, for one experiment at a time."""
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration.isin(PAPER_STRATEGIES)].copy()
    d["recalibration"] = d["recalibration"].map(PAPER_LABEL)
    return (d.groupby(["method", "recalibration"])
              .agg(auroc=("auroc", "mean"),
                   cal_intercept=("cal_intercept", "mean"),
                   cal_slope=("cal_slope", "mean"),
                   ece=("ece", "mean"),
                   eo_ratio=("eo_ratio", "mean"),
                   brier=("brier", "mean"))
              .round(4))


def mixed_effects(df: pd.DataFrame, outcome: str = "cal_intercept",
                  reference: str = "none", experiment: str = "main"):
    """Linear mixed-effects model with dataset as a random effect, which is
    the correct treatment: folds within a dataset are not independent
    observations, and pooling them as if they were inflates significance.

    Fitted on one experiment. Pooling experiments here would be worse than
    in a descriptive table: it adds a large unmodelled source of variance
    and biases the standard errors.
    """
    import statsmodels.formula.api as smf
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration == "raw"].copy()
    d = d[np.isfinite(d[outcome])]
    d["method"] = pd.Categorical(
        d["method"],
        categories=[reference] + [m for m in d["method"].unique() if m != reference])
    model = smf.mixedlm(f"{outcome} ~ C(method) + C(classifier)", d,
                        groups=d["dataset"])
    return model.fit()


def friedman_nemenyi(df: pd.DataFrame, outcome: str = "ece",
                     experiment: str = "main"):
    """Friedman test across methods with datasets as blocks, then Nemenyi
    post-hoc. Non-parametric, which suits metrics that are not normally
    distributed across heterogeneous datasets. One experiment at a time:
    the blocking structure assumes each block is one dataset-classifier
    pair, which stops being true if experiments are pooled."""
    from scipy.stats import friedmanchisquare
    sel = select_experiment(clean(df), experiment)
    d = (sel[sel.recalibration == "raw"]
         .groupby(["dataset", "classifier", "method"])[outcome]
         .mean().reset_index())
    wide = d.pivot_table(index=["dataset", "classifier"],
                         columns="method", values=outcome).dropna()
    stat, pval = friedmanchisquare(*[wide[c].values for c in wide.columns])
    ranks = wide.rank(axis=1).mean().sort_values()
    out = dict(statistic=float(stat), p_value=float(pval),
               n_blocks=len(wide), mean_ranks=ranks)
    try:
        import scikit_posthocs as sp
        out["nemenyi"] = sp.posthoc_nemenyi_friedman(wide.values)
    except ImportError:
        out["nemenyi"] = "pip install scikit-posthocs for the post-hoc table"
    return out


# ==========================================================================
# Figures
# ==========================================================================


def _keep_meta(meta: dict, classifier: str, dataset: Optional[str],
               representation: str, prevalence: Optional[float]) -> bool:
    """Shared file-level filter for the figures. The figures read the .npz
    store directly rather than the collected frame, so they need the same
    experiment isolation that select_experiment() gives the tables."""
    if meta["classifier"] != classifier:
        return False
    if dataset and meta["dataset"] != dataset:
        return False
    if meta.get("representation", "raw") != representation:
        return False
    mp = meta.get("prevalence")
    if prevalence is None:
        return mp is None
    return mp is not None and abs(float(mp) - prevalence) < 1e-9


def plot_calibration_curves(df_files_dir: Optional[str] = None,
                            dataset: str = None, classifier: str = "xgboost",
                            methods=("none", "smote", "rus", "class_weight"),
                            n_bins: int = 10, save: Optional[str] = None,
                            representation: str = "raw",
                            prevalence: Optional[float] = None):
    """Figure 1 of the paper: flexible calibration curves per method, pooled
    across folds within a single experiment. The diagonal is perfect
    calibration; resampled curves are expected to sit well below it.

    Defaults to Experiment I. Pass representation='autoencoder' or a
    `prevalence` to draw the other experiments.
    """
    import matplotlib.pyplot as plt
    rd = df_files_dir or RESULTS_DIR
    pooled: Dict[str, List] = {m: [[], []] for m in methods}
    for fn in os.listdir(rd):
        if not fn.endswith(".npz"):
            continue
        r = load_result(os.path.join(rd, fn))
        meta = json.loads(str(r["meta"]))
        if not _keep_meta(meta, classifier, dataset, representation, prevalence):
            continue
        if meta["method"] not in pooled:
            continue
        pooled[meta["method"]][0].append(r["y_true"])
        pooled[meta["method"]][1].append(r["p_raw"])

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for m, (ys, ps) in pooled.items():
        if not ys:
            continue
        y = np.concatenate(ys)
        p = np.concatenate(ps)
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            continue
        idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
        xs, os_ = [], []
        for b in range(len(edges) - 1):
            msk = idx == b
            if msk.sum() < 10:
                continue
            xs.append(p[msk].mean())
            os_.append(y[msk].mean())
        ax.plot(xs, os_, "o-", ms=4, label=m)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Calibration — {classifier}" + (f" — {dataset}" if dataset else ""))
    ax.legend(frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    return fig


def plot_decision_curve(dataset: str = None, classifier: str = "xgboost",
                        methods=("none", "smote", "class_weight"),
                        save: Optional[str] = None,
                        representation: str = "raw",
                        prevalence: Optional[float] = None):
    """Figure 2: net benefit against threshold. Translates the calibration
    failure into the language a clinical reviewer uses. Same experiment
    isolation as Figure 1."""
    import matplotlib.pyplot as plt
    rd = RESULTS_DIR
    pooled: Dict[str, List] = {m: [[], []] for m in methods}
    for fn in os.listdir(rd):
        if not fn.endswith(".npz"):
            continue
        r = load_result(os.path.join(rd, fn))
        meta = json.loads(str(r["meta"]))
        if meta["method"] not in pooled:
            continue
        if not _keep_meta(meta, classifier, dataset, representation, prevalence):
            continue
        pooled[meta["method"]][0].append(r["y_true"])
        pooled[meta["method"]][1].append(r["p_raw"])

    ts = np.linspace(0.01, 0.5, 50)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m, (ys, ps) in pooled.items():
        if not ys:
            continue
        y = np.concatenate(ys); p = np.concatenate(ps)
        ax.plot(ts, [net_benefit(y, p, t) for t in ts], label=m)
    if any(pooled[m][0] for m in pooled):
        m0 = next(m for m in pooled if pooled[m][0])
        y = np.concatenate(pooled[m0][0])
        ax.plot(ts, [y.mean() - (1 - y.mean()) * (t / (1 - t)) for t in ts],
                "k:", lw=1, label="treat all")
        ax.axhline(0, color="k", lw=1, ls="--", label="treat none")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"Decision curve - {classifier}")
    ax.legend(frameon=False)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300)
    return fig


def export(df: pd.DataFrame, outdir: Optional[str] = None) -> str:
    """Freeze the analysis. The per-task frame is the durable artefact:
    with it, the study survives the subscription expiring."""
    outdir = outdir or os.path.join(os.path.dirname(RESULTS_DIR), "export_v4")
    os.makedirs(outdir, exist_ok=True)
    df = dedupe(df)
    try:
        df.to_parquet(os.path.join(outdir, "per_task_metrics_v4.parquet"),
                      index=False)
    except Exception as exc:
        log(f"export: parquet unavailable ({exc}); CSV written instead")
    df.to_csv(os.path.join(outdir, "per_task_metrics_v4.csv"), index=False)

    # One pair of tables per experiment. The per-task frame keeps the
    # representation and prevalence columns, so any other cut can be taken
    # later from the CSV alone, on a laptop, with no subscription.
    for exp in ("main", "prevalence", "autoencoder"):
        sub = select_experiment(df, exp)
        if sub.empty:
            continue
        headline(df, experiment=exp).to_csv(
            os.path.join(outdir, f"table1_headline_{exp}.csv"))
        recalibration_table(df, experiment=exp).to_csv(
            os.path.join(outdir, f"table2_recalibration_{exp}.csv"))
        log(f"  {exp}: {len(sub)} rows")
    log(f"exported {len(df)} rows to {outdir}")
    return outdir


# ==========================================================================
# v4: inference with datasets as the unit
# ==========================================================================


def _holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm step-down adjustment."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, prev, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        adj = min(1.0, max(prev, (m - i) * pvals[k]))
        out[k] = adj
        prev = adj
    return out


def _signflip_exact(d: np.ndarray) -> float:
    """Exact two-sided sign-flip (randomisation) p-value for a mean of n
    paired differences; with n = 7 the smallest attainable value is 1/64."""
    import itertools
    d = np.asarray(d, float)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= obs - 1e-12))


def _transform(d: pd.DataFrame, outcome: str) -> pd.Series:
    if outcome == "log_eo":
        return np.log(d["eo_ratio"])
    return d[outcome]


def dataset_means(df: pd.DataFrame, outcome: str = "log_eo",
                  experiment: str = "main", recalibration: str = "raw") -> pd.DataFrame:
    """dataset x method table of means. Each dataset contributes the mean over
    its classifiers and folds, so every dataset carries equal weight."""
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration == recalibration].copy()
    d["_y"] = _transform(d, outcome)
    return d.pivot_table(index="dataset", columns="method", values="_y",
                         aggfunc="mean")


def paired_dataset_test(df, arm_a, arm_b, outcome="log_eo",
                        experiment="main", recalibration="raw") -> dict:
    """Paired comparison of two arms with datasets as the unit: mean
    difference (a - b), t interval, paired t-test, exact sign-flip test and
    the number of datasets in which a exceeds b."""
    from scipy import stats
    t = dataset_means(df, outcome, experiment, recalibration)
    d = (t[arm_a] - t[arm_b]).dropna().values
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1)
    return dict(a=arm_a, b=arm_b, outcome=outcome, n=n, mean=float(d.mean()),
                ci=(float(d.mean() - tq * se), float(d.mean() + tq * se)),
                p_t=float(stats.ttest_1samp(d, 0.0).pvalue),
                p_signflip=_signflip_exact(d), n_a_higher=int((d > 0).sum()))


def contrasts(df, pairs, outcome="log_eo", experiment="main",
              recalibration="raw") -> pd.DataFrame:
    """Several paired dataset-level contrasts, Holm-adjusted together."""
    rows = [paired_dataset_test(df, a, b, outcome, experiment, recalibration)
            for a, b in pairs]
    adj = _holm({f"{r['a']}-{r['b']}": r["p_t"] for r in rows})
    for r in rows:
        r["p_holm"] = adj[f"{r['a']}-{r['b']}"]
    return pd.DataFrame(rows)


def arms_vs_control(df, outcome="log_eo", experiment="main",
                    recalibration="raw") -> pd.DataFrame:
    return contrasts(df, [(a, "none") for a in ARMS if a != "none"],
                     outcome, experiment, recalibration)


def weighting_vs_oversamplers(df, outcome="log_eo", experiment="main") -> pd.DataFrame:
    return contrasts(df, [("class_weight", a) for a in
                          ("borderline_smote", "smote", "ros", "adasyn")],
                     outcome, experiment)


def headline_ci(df, outcomes=("eo_ratio", "auroc", "ece"),
                experiment="main") -> pd.DataFrame:
    """Mean over tasks with a 95% t interval over the seven dataset means.
    The design is balanced (every dataset has the same number of tasks per
    arm), so the mean of dataset means equals the mean over tasks."""
    from scipy import stats
    rows = []
    for m in ARMS:
        rec = dict(method=m)
        for oc in outcomes:
            v = dataset_means(df, oc, experiment)[m].dropna().values
            se = v.std(ddof=1) / np.sqrt(len(v))
            tq = stats.t.ppf(0.975, len(v) - 1)
            rec[oc] = v.mean()
            rec[oc + "_lo"], rec[oc + "_hi"] = v.mean() - tq * se, v.mean() + tq * se
        rows.append(rec)
    return pd.DataFrame(rows).set_index("method")


def hierarchical_model(df, outcome="log_eo", experiment="main",
                       reference="none"):
    """Sensitivity analysis: outcome ~ method + classifier on dataset x
    classifier x method cell means, with random effects for dataset,
    dataset:method and dataset:classifier."""
    import statsmodels.formula.api as smf
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration == "raw"].copy()
    d["_y"] = _transform(d, outcome)
    c = d.groupby(["dataset", "classifier", "method"])["_y"].mean().reset_index()
    c["method"] = pd.Categorical(c["method"], categories=[reference] +
                                 [m for m in ARMS if m != reference])
    model = smf.mixedlm("_y ~ C(method) + C(classifier)", c, groups="dataset",
                        re_formula="1",
                        vc_formula={"dm": "0 + C(method)",
                                    "dc": "0 + C(classifier)"})
    return model.fit(reml=True)


def hierarchical_contrast(res, arm_a, arm_b) -> dict:
    """Difference of two method coefficients from hierarchical_model()."""
    from scipy import stats
    names = res.fe_params.index
    v = np.zeros(len(names))
    for arm, sgn in ((arm_a, 1.0), (arm_b, -1.0)):
        key = f"C(method)[T.{arm}]"
        if key in names:
            v[list(names).index(key)] = sgn
    est = float(v @ res.fe_params.values)
    se = float(np.sqrt(v @ res.cov_params().loc[names, names].values @ v))
    return dict(estimate=est, se=se, p=float(2 * stats.norm.sf(abs(est / se))))


def friedman_datasets(df, outcome="ece", experiment="main") -> dict:
    """Friedman test with the seven datasets as blocks."""
    from scipy.stats import friedmanchisquare
    t = dataset_means(df, outcome, experiment).dropna()
    stat, p = friedmanchisquare(*[t[c].values for c in t.columns])
    return dict(statistic=float(stat), p_value=float(p), n_blocks=len(t),
                mean_ranks=t.rank(axis=1).mean().sort_values())


def net_benefit_flips(df, threshold="nb@0.2", margin=0.005,
                      experiment="main") -> pd.DataFrame:
    """Dataset-classifier blocks in which the control has positive net
    benefit and the arm negative (descriptive counts), also requiring the
    control to exceed `margin`."""
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration == "raw"]
    t = d.pivot_table(index=["dataset", "classifier"], columns="method",
                      values=threshold, aggfunc="mean")
    rows = []
    for a in ARMS[1:]:
        f = (t["none"] > 0) & (t[a] < 0)
        g = (t["none"] > margin) & (t[a] < 0)
        rows.append(dict(method=a, flips=int(f.sum()), flips_margin=int(g.sum()),
                         negative=int((t[a] < 0).sum()),
                         datasets=sorted(set(i[0] for i in f[f].index))))
    return pd.DataFrame(rows).set_index("method")


def analytic_by_learner(df, experiment="main") -> pd.DataFrame:
    """Mean E:O after the analytic prior correction, learner x arm."""
    d = select_experiment(clean(df), experiment)
    d = d[d.recalibration == "analytic"]
    return d.pivot_table(index="classifier", columns="method",
                         values="eo_ratio", aggfunc="mean")[list(ARMS)]


def intercept_residual(df, outcomes=("ece", "brier", "nb@0.2"),
                       experiment="main") -> pd.DataFrame:
    """After the calibration-slice intercept, each arm minus the control on
    the same correction, datasets as the unit."""
    rows = []
    for oc in outcomes:
        r = contrasts(df, [(a, "none") for a in ARMS[1:]], oc, experiment,
                      recalibration="intercept_cal")
        r["outcome"] = oc
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


# ---- prevalence experiments ----------------------------------------------
PREV_DATASETS = ("diabetes130", "brfss")


def _slope(x, y):
    b, a = np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)
    yy = np.log(np.asarray(y, float))
    r2 = 1 - ((yy - (a + b * np.log(np.asarray(x, float)))) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    return float(b), float(r2)


def prevalence_frame(df, fixed_positives: bool = False):
    d = clean(df)
    if not fixed_positives:
        d = select_experiment(d, "prevalence")
    d = d[(d.recalibration == "raw") & d.dataset.isin(PREV_DATASETS)]
    return d


def exponents(df, fixed_positives: bool = False) -> pd.DataFrame:
    """Exponent of log E:O on log prevalence. Reported three ways: per
    dataset x classifier (the primary result), pooled on the arithmetic
    mean E:O, and pooled on the geometric mean E:O."""
    d = prevalence_frame(df, fixed_positives)
    rows = []
    for (m, ds, c), g in d.groupby(["method", "dataset", "classifier"]):
        e = g.groupby("prevalence").eo_ratio.mean()
        rows.append(dict(method=m, dataset=ds, classifier=c,
                         beta=_slope(e.index, e.values)[0]))
    cell = pd.DataFrame(rows)
    out = cell.pivot_table(index="method", columns=["classifier", "dataset"],
                           values="beta")
    pooled = {}
    for m, g in d.groupby("method"):
        a = g.groupby("prevalence").eo_ratio.mean()
        geo = g.assign(l=np.log(g.eo_ratio)).groupby("prevalence").l.mean()
        b, r2 = _slope(a.index, a.values)
        pooled[m] = dict(pooled_arith=b, r2=r2,
                         pooled_geo=_slope(geo.index, np.exp(geo.values))[0],
                         cell_min=cell[cell.method == m].beta.min(),
                         cell_max=cell[cell.method == m].beta.max())
    return out, pd.DataFrame(pooled).T


def fixedpos_difference(df, df_fp, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Pooled exponent (arithmetic mean E:O) in the prevalence experiment
    minus the fixed-positives experiment, with a cluster bootstrap over
    dataset x repeat clusters (six clusters, so the interval is crude)."""
    a = prevalence_frame(df).assign(cl=lambda x: x.dataset + "|" + x.repeat.astype(str))
    b = prevalence_frame(df_fp, True).assign(cl=lambda x: x.dataset + "|" + x.repeat.astype(str))
    rng = np.random.default_rng(seed)
    cls = sorted(set(a.cl) & set(b.cl))
    rows = []
    for m in ("none", "smote", "class_weight", "rus"):
        am, bm = a[a.method == m], b[b.method == m]
        def beta(x, pick):
            g = pd.concat([x[x.cl == c] for c in pick])
            e = g.groupby("prevalence").eo_ratio.mean()
            return _slope(e.index, e.values)[0]
        ba, bb = beta(am, cls), beta(bm, cls)
        draws = []
        for _ in range(n_boot):
            pick = list(rng.choice(cls, len(cls), replace=True))
            draws.append(beta(am, pick) - beta(bm, pick))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append(dict(method=m, prevalence=ba, fixed_positives=bb,
                         diff=ba - bb, lo=lo, hi=hi))
    return pd.DataFrame(rows).set_index("method")


def ece_vs_eo(df, arm="rus") -> dict:
    """How much ECE and E:O change across the prevalence gradient for one
    arm, as max/min factors (symmetric in the choice of reference)."""
    d = prevalence_frame(df)
    d = d[d.method == arm]
    e = d.groupby("prevalence")[["ece", "eo_ratio"]].mean()
    return dict(ece=e.ece.to_dict(), eo=e.eo_ratio.to_dict(),
                ece_factor=float(e.ece.max() / e.ece.min()),
                eo_factor=float(e.eo_ratio.max() / e.eo_ratio.min()))


def reproduce_paper(df: pd.DataFrame, df_fp: Optional[pd.DataFrame] = None):
    """Print every statistic quoted in the paper (v4), in paper order."""
    pd.set_option("display.width", 200)
    print("rows after dedupe / SMOTEENN exclusion:", len(clean(df)))
    print("\n== Main grid: headline (Table 3) ==")
    print(headline(df).loc[list(ARMS)].round(4).to_string())
    print("\n== Main grid: 95% t intervals over the seven dataset means ==")
    print(headline_ci(df).round(4).to_string())
    print("\n== Each arm vs control, log E:O, datasets as unit (Holm over 6) ==")
    print(arms_vs_control(df).round(4).to_string())
    print("\n== Class weighting vs oversamplers, log E:O (Holm over 4) ==")
    print(weighting_vs_oversamplers(df).round(4).to_string())
    print("\n== Class weighting vs RUS, log E:O ==")
    print(paired_dataset_test(df, "class_weight", "rus"))
    print("\n== Class weighting vs SMOTE, calibration intercept ==")
    print(paired_dataset_test(df, "class_weight", "smote", "cal_intercept"))
    print("\n== Hierarchical model (exploratory, no significance claims), log E:O ==")
    res = hierarchical_model(df)
    print(res.summary())
    for a in ("borderline_smote", "smote", "ros", "adasyn", "rus"):
        print("  class_weight -", a, hierarchical_contrast(res, "class_weight", a))
    print("\n== Friedman on ECE, datasets as blocks ==")
    fr = friedman_datasets(df)
    print(fr["statistic"], fr["p_value"], fr["n_blocks"]); print(fr["mean_ranks"])
    print("\n== Net benefit at t = 0.20 ==")
    print(net_benefit_flips(df).to_string())
    print(arms_vs_control(df, "nb@0.2").round(4).to_string())
    print("\n== Recalibration (Table 18) ==")
    print(recalibration_table(df).round(4).to_string())
    print("\n== Analytic correction by learner ==")
    print(analytic_by_learner(df).round(2).to_string())
    print("\n== After the intercept: arm minus control, datasets as unit ==")
    print(intercept_residual(df).round(4).to_string())
    print("\n== Prevalence experiment: exponents ==")
    cell, pooled = exponents(df)
    print(cell.round(2).to_string()); print(pooled.round(3).to_string())
    print("\n== ECE vs E:O across prevalence (RUS) ==")
    print(ece_vs_eo(df))
    if df_fp is not None:
        print("\n== Fixed-positives experiment: exponents ==")
        cell, pooled = exponents(df_fp, True)
        print(cell.round(2).to_string()); print(pooled.round(3).to_string())
        print("\n== Prevalence minus fixed-positives exponent (pooled) ==")
        _, pa = exponents(df); _, pb = exponents(df_fp, True)
        print((pa["pooled_arith"] - pb["pooled_arith"]).round(3).to_string())
    paper_numbers(df, df_fp)


# ==========================================================================
# v5 (11 Nov 2026): second audit
# ==========================================================================


def arms_vs_control_v5(df, outcome="log_eo", experiment="main",
                       recalibration="raw") -> pd.DataFrame:
    """arms_vs_control() plus Holm-adjusted exact sign-flip p-values and the
    intersection-union reading. The conclusion that EVERY balancing arm
    exceeds the control is an intersection-union hypothesis: it is rejected
    at level alpha when each component test is rejected at alpha, with no
    multiplicity adjustment. Statements about individual arms need Holm."""
    r = arms_vs_control(df, outcome, experiment, recalibration)
    adj = _holm({a: p for a, p in zip(r["a"], r["p_signflip"])})
    r["p_signflip_holm"] = [adj[a] for a in r["a"]]
    r.attrs["iut_p_t"] = float(r["p_t"].max())
    r.attrs["iut_p_signflip"] = float(r["p_signflip"].max())
    return r


def fixedpos_cell_differences(df, df_fp) -> pd.DataFrame:
    """Prevalence-experiment exponent minus fixed-positives exponent for each
    dataset x classifier (descriptive; no interval, since two datasets cannot
    support inference across datasets)."""
    a, _ = exponents(df)
    b, _ = exponents(df_fp, True)
    return (a - b)


def _block(df, experiment="main", recalibration="raw"):
    d = select_experiment(clean(df), experiment)
    return d[d.recalibration == recalibration]


def paper_numbers(df, df_fp=None) -> None:
    """Everything reproduce_paper() does not already print: the tables and
    in-text numbers of the Results section, in paper order."""
    from scipy import stats
    pd.set_option("display.width", 220)
    raw = _block(df)
    print("\n== Table 6: main grid without pima ==")
    print(headline(df[df.dataset != "pima"]).loc[list(ARMS), ["auroc", "ece", "eo_ratio"]].round(4).to_string())
    print("\n== Each arm vs control: exact sign-flip with Holm, intersection-union ==")
    r = arms_vs_control_v5(df)
    print(r[["a", "p_t", "p_holm", "p_signflip", "p_signflip_holm", "n_a_higher"]].round(4).to_string())
    print("IUT p (t):", round(r.attrs["iut_p_t"], 4), " IUT p (sign-flip):", round(r.attrs["iut_p_signflip"], 4))
    print("blocks in which every arm exceeds control:",
          {a: int((raw[raw.method == a].groupby(["dataset", "classifier"]).eo_ratio.mean()
                   > raw[raw.method == "none"].groupby(["dataset", "classifier"]).eo_ratio.mean()).sum())
              for a in ARMS[1:]})
    # prevalence experiment
    pv = prevalence_frame(df)
    print("\n== Prevalence experiment: E:O, mean prediction, ECE (Tables 8, 9, 16) ==")
    for v in ("eo_ratio", "mean_pred", "ece"):
        print(v); print(pv.pivot_table(index="method", columns="prevalence", values=v).round(4).to_string())
    allp = select_experiment(clean(df), "prevalence"); allp = allp[allp.recalibration == "raw"]
    print("\n== Table 10: E:O by dataset ==")
    print(allp.pivot_table(index=["dataset", "method"], columns="prevalence", values="eo_ratio").round(2).to_string())
    print("\n== Table 13: exponent by dataset ==")
    rows = {}
    for (m, ds), g in pv.groupby(["method", "dataset"]):
        e = g.groupby("prevalence").eo_ratio.mean(); rows[(m, ds)] = _slope(e.index, e.values)[0]
    t13 = pd.Series(rows).unstack(); t13["abs_diff"] = (t13["diabetes130"] - t13["brfss"]).abs()
    print(t13.round(3).to_string())
    print("\n== Logistic regression: median calibration intercept by prevalence ==")
    print(pv[pv.classifier == "logreg"].pivot_table(index="method", columns="prevalence",
          values="cal_intercept", aggfunc="median").round(2).to_string())
    print("\n== AUROC by prevalence and dataset (prevalence experiment) ==")
    print(pv.pivot_table(index="dataset", columns="prevalence", values="auroc").round(3).to_string())
    if df_fp is not None:
        fp = prevalence_frame(df_fp, True)
        print("\n== Fixed-positives: E:O by prevalence; AUROC by dataset ==")
        print(fp.pivot_table(index="method", columns="prevalence", values="eo_ratio").round(3).to_string())
        print(fp.pivot_table(index="dataset", columns="prevalence", values="auroc").round(3).to_string())
        print("\n== Table 14: prevalence minus fixed-positives exponent, per dataset x classifier ==")
        print(fixedpos_cell_differences(df, df_fp).round(3).to_string())
    print("\n== ECE ranks arms as E:O at each prevalence ==")
    e = pv.pivot_table(index="method", columns="prevalence", values="eo_ratio")
    c = pv.pivot_table(index="method", columns="prevalence", values="ece")
    print({p: list(e[p].rank()) == list(c[p].rank()) for p in e.columns})
    print("\n== Table 17: representation experiment ==")
    ae = select_experiment(clean(df), "autoencoder")
    t = ae[ae.recalibration == "raw"].groupby("method")[["auroc", "ece", "brier", "eo_ratio"]].mean()
    for rec in ("analytic", "intercept_cal"):
        g = ae[ae.recalibration == rec].groupby("method")
        t[f"eo_{rec}"] = g.eo_ratio.mean(); t[f"ece_{rec}"] = g.ece.mean(); t[f"brier_{rec}"] = g.brier.mean()
    print(t.round(4).to_string())
    print("\n== Table 18: net benefit, raw (intercept-corrected) ==")
    nb = ["nb@0.05", "nb@0.1", "nb@0.2"]
    a = raw.groupby("method")[nb].mean().loc[list(ARMS)]
    b = _block(df, recalibration="intercept_cal").groupby("method")[nb].mean().loc[list(ARMS)]
    print(a.round(4).to_string()); print(b.round(4).to_string())
    print("\n== Net benefit at 0.20: negative blocks, flips ==")
    t = raw.pivot_table(index=["dataset", "classifier"], columns="method", values="nb@0.2")
    print("negative blocks:", {m: int((t[m] < 0).sum()) for m in ARMS})
    print(net_benefit_flips(df).to_string())
    ic = _block(df, recalibration="intercept_cal")
    print("\n== Intercept correction, task level ==")
    print("E:O SD", round(ic.eo_ratio.std(), 3),
          ic.groupby("method").eo_ratio.apply(lambda s: ((s > 0.9) & (s < 1.1)).mean()).round(3).to_dict())
    print("\n== stroke ==")
    print(raw[raw.dataset == "stroke"].groupby("method")[["auroc", "eo_ratio"]].mean().round(3).to_string())


if __name__ == "__main__":
    d = collect()
    for exp in ("main", "prevalence", "autoencoder"):
        sub = select_experiment(d, exp)
        if sub.empty:
            continue
        print(f"\n===== experiment: {exp} =====")
        print(headline(d, experiment=exp).to_string())
        print()
        print(recalibration_table(d, experiment=exp).to_string())
    export(d)
