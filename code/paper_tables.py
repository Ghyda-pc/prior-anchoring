"""Recompute every results table of the paper from the exported metric
tables, and optionally check them against the LaTeX source.

Nothing here is typed in from the paper: every value is computed from
results/per_task_metrics_v6.parquet and results/per_task_metrics_fixedpos_v6.parquet.
In --check mode the numbers printed in each LaTeX table are read from the .tex
file and compared with the recomputed values, rounded to the number of
decimals the paper prints.

Usage (from the repository root):
    python code/paper_tables_v10.py                       # print tables and in-text numbers
    python code/paper_tables_v10.py --check paper.tex     # also compare with the paper
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("CALIB_ROOT", ROOT)
import analysis_v12  # noqa: E402,F401  (patches analysis_v5: legacy intercept, SMOTEENN and stroke excluded)
import analysis_v5 as A  # noqa: E402

ARMS = list(A.ARMS)
LEARNERS = ["logreg", "random_forest", "extra_trees", "xgboost", "lightgbm"]
DATASETS = ["pima", "brfss", "diabetes130", "cervical", "thyroid_sick", "mammography"]
ARM_LABEL = {"none": "none", "borderline_smote": "borderline-SMOTE", "smote": "SMOTE",
             "ros": "Random oversampling", "adasyn": "ADASYN",
             "class_weight": "Class weighting", "rus": "Random undersampling"}
SHORT = {"class_weight": "CW", "ros": "ROS"}
LEARNER_LABEL = {"logreg": "Logistic regression", "random_forest": "Random forest",
                 "extra_trees": "Extra trees", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
REC_LABEL = {"raw": "raw", "analytic": "analytic", "intercept_cal": "intercept",
             "platt": "Platt", "iso": "isotonic"}


def tci(v):
    """Mean and 95% t interval over the values in v."""
    v = np.asarray(v, float)
    se = v.std(ddof=1) / np.sqrt(len(v))
    q = stats.t.ppf(0.975, len(v) - 1)
    return v.mean(), v.mean() - q * se, v.mean() + q * se


def gm_ci(logs):
    m, lo, hi = tci(logs)
    return np.exp(m), np.exp(lo), np.exp(hi)


def block(df, rec="raw", experiment="main"):
    d = A.select_experiment(A.clean(df), experiment)
    return d[d.recalibration == rec]


def compute(main, fp):
    T, X = {}, {}   # T: tables {name: {row label: [values]}}; X: in-text numbers
    raw = block(main)
    # ---- headline table
    h = A.headline(main).loc[ARMS]
    ld = A.dataset_means(main, "log_eo")
    T["headline"] = {}
    for a in ARMS:
        g = gm_ci(ld[a].values)
        T["headline"][ARM_LABEL[a]] = list(h.loc[a, ["auroc", "auprc", "cal_intercept", "cal_slope", "ece",
                                                       "brier", "reliability", "mean_pred", "eo_ratio"]]) + list(g)
    X["auroc_range"] = h.auroc.max() - h.auroc.min()
    X["obs_rate"] = h.obs_rate.unique()
    # ---- each arm vs control
    r = A.arms_vs_control_v5(main)
    T["ci"] = {ARM_LABEL[x.a]: [np.exp(x["mean"]), np.exp(x.ci[0]), np.exp(x.ci[1]), x.n_a_higher, len(DATASETS),
                                x.p_t, x.p_holm, x.p_signflip, x.p_signflip_holm] for _, x in r.iterrows()}
    X["iut_p_t"], X["iut_p_sf"] = r.attrs["iut_p_t"], r.attrs["iut_p_signflip"]
    # ---- class weighting vs oversamplers
    w = A.weighting_vs_oversamplers(main)
    T["paired"] = {ARM_LABEL[x.b]: [np.exp(x["mean"]), np.exp(x.ci[0]), np.exp(x.ci[1]), x.n_a_higher, len(DATASETS),
                                    x.p_t, x.p_holm] for _, x in w.iterrows()}
    # ---- without pima
    np_ = A.headline(main[main.dataset != "pima"]).loc[ARMS]
    T["nopima"] = {ARM_LABEL[a]: list(np_.loc[a, ["auroc", "ece", "eo_ratio"]]) for a in ARMS}
    # ---- recalibration
    rt = {}
    for rec in REC_LABEL:
        g = block(main, rec).groupby("method")[["eo_ratio", "ece", "cal_slope", "brier"]].mean()
        for a in ARMS:
            rt[(ARM_LABEL[a], REC_LABEL[rec])] = list(g.loc[a])
    T["recal"] = rt
    # ---- analytic correction, by dataset (CW, ROS)
    an = block(main, "analytic")
    T["analytic-ds"] = {}
    for a in ("class_weight", "ros"):
        for c in LEARNERS:
            s = an[(an.method == a) & (an.classifier == c)]
            ds = np.log(s.eo_ratio).groupby(s.dataset).mean().loc[DATASETS]
            T["analytic-ds"][(SHORT[a], LEARNER_LABEL[c])] = (
                list(np.exp(ds)) + list(gm_ci(ds.values)) + [int((np.exp(ds) < 0.90).sum()), len(DATASETS)])
    T["analytic-clf"] = {LEARNER_LABEL[c]: list(A.analytic_by_learner(main).loc[c, ARMS]) for c in LEARNERS}
    # in-text: controls and boosting, per dataset (geometric mean over folds)
    def ds_gm(d, arm, learners):
        s = d[(d.method == arm) & d.classifier.isin(learners)]
        return np.exp(np.log(s.eo_ratio).groupby([s.classifier, s.dataset]).mean())
    X["rf_et_control_raw_range"] = (ds_gm(raw, "none", ["random_forest", "extra_trees"]).min(),
                                    ds_gm(raw, "none", ["random_forest", "extra_trees"]).max())
    three = ["cervical", "mammography"]   # small, low-prevalence datasets with miscalibrated boosting controls
    four = ["pima", "brfss", "diabetes130", "thyroid_sick"]
    bc = ds_gm(raw, "none", ["xgboost", "lightgbm"])
    X["boost_control_on_three"] = (bc.loc[:, three].min(), bc.loc[:, three].max())
    b = pd.concat([ds_gm(an, a, ["xgboost", "lightgbm"]) for a in ("class_weight", "ros")])
    X["boost_corrected_on_four"] = (b[b.index.get_level_values(1).isin(four)].min(),
                                    b[b.index.get_level_values(1).isin(four)].max())
    X["boost_corrected_on_three"] = (b[b.index.get_level_values(1).isin(three)].min(),
                                     b[b.index.get_level_values(1).isin(three)].max())
    lr = pd.concat([ds_gm(an, a, ["logreg"]) for a in ("class_weight", "ros")])
    X["logreg_analytic_max_dev_cw_ros"] = (lr - 1).abs().max()
    X["analytic_cw_ros_rf_et_gm_range"] = (
        min(T["analytic-ds"][(s, l)][len(DATASETS)] for s in ("CW", "ROS") for l in ("Random forest", "Extra trees")),
        max(T["analytic-ds"][(s, l)][len(DATASETS)] for s in ("CW", "ROS") for l in ("Random forest", "Extra trees")))
    # ---- intercept correction by arm and learner
    ic = block(main, "intercept_cal")
    l = np.log(ic.eo_ratio).groupby([ic.method, ic.classifier, ic.dataset]).mean()
    gm = np.exp(l.groupby(level=[0, 1]).mean()).unstack()
    T["intercept-clf"] = {LEARNER_LABEL[c]: list(gm.loc[ARMS, c]) for c in LEARNERS}
    X["intercept_gm_range"] = (gm.values.min(), gm.values.max())
    cell = np.exp(l)   # geometric mean over folds, per dataset x arm x learner
    X["intercept_cell_gm_range"] = (cell.min(), cell.max())
    s0 = raw.groupby(["method", "classifier"]).cal_slope.mean()
    s1 = ic.groupby(["method", "classifier"]).cal_slope.mean()
    X["slope_max_abs_diff"] = (s1 - s0).abs().max()
    X["intercept_mean_eo_range_arms"] = (ic.groupby("method").eo_ratio.mean().min(),
                                         ic.groupby("method").eo_ratio.mean().max())
    X["intercept_task_sd"] = ic.eo_ratio.std()
    X["intercept_task_within_0.9_1.1"] = ic.groupby("method").eo_ratio.apply(
        lambda s: ((s > 0.9) & (s < 1.1)).mean()).agg(["min", "max"]).tolist()
    # ---- net benefit
    nb = ["nb@0.05", "nb@0.1", "nb@0.2"]
    a0 = raw.groupby("method")[nb].mean()
    a1 = ic.groupby("method")[nb].mean()
    T["nb"] = {ARM_LABEL[a]: [v for k in nb for v in (a0.loc[a, k], a1.loc[a, k])] for a in ARMS}
    T["nb-ds"] = {}
    for d in DATASETS:
        row = []
        for a in ("none", "smote", "class_weight", "rus"):
            v = raw[(raw.dataset == d) & (raw.method == a)]["nb@0.2"].values
            row.append(v.mean())   # descriptive: folds share patients, no interval
        T["nb-ds"][d] = row
    # ---- prevalence experiment
    pv = A.prevalence_frame(main)
    four_arms = ["none", "smote", "class_weight", "rus"]
    for name, col in (("prev-eo", "eo_ratio"), ("prev-meanpred", "mean_pred"), ("prev-ece", "ece")):
        t = pv.pivot_table(index="method", columns="prevalence", values=col)
        T[name] = {ARM_LABEL[a]: list(t.loc[a]) for a in four_arms}
    allp = block(main, experiment="prevalence")
    t = allp.pivot_table(index=["dataset", "method"], columns="prevalence", values="eo_ratio")
    T["prev-eo-ds"] = {(d, ARM_LABEL[a]): [v for v in t.loc[(d, a)] if not np.isnan(v)]
                       for d in ("diabetes130", "brfss", "mammography") for a in four_arms}
    cellx, pooled = A.exponents(main)
    T["slopes"] = {ARM_LABEL[a]: [pooled.loc[a, "pooled_arith"], pooled.loc[a, "r2"],
                                  1 + pooled.loc[a, "pooled_arith"], pooled.loc[a, "pooled_geo"]] for a in four_arms}
    order = [(c, d) for c in ("logreg", "xgboost", "lightgbm") for d in ("diabetes130", "brfss")]
    T["slopes-clf"] = {ARM_LABEL[a]: [cellx.loc[a, k] for k in order] for a in four_arms}
    rows = {}
    for (m, ds), g in pv.groupby(["method", "dataset"]):
        e = g.groupby("prevalence").eo_ratio.mean()
        rows[(m, ds)] = A._slope(e.index, e.values)[0]
    t13 = pd.Series(rows).unstack()
    T["confound"] = {ARM_LABEL[a]: [t13.loc[a, "diabetes130"], t13.loc[a, "brfss"],
                                    abs(t13.loc[a, "diabetes130"] - t13.loc[a, "brfss"])] for a in four_arms}
    cfp, pfp = A.exponents(fp, True)
    diff = A.fixedpos_cell_differences(main, fp)
    T["fixedpos"] = {ARM_LABEL[a]: [pooled.loc[a, "pooled_arith"], pfp.loc[a, "pooled_arith"]]
                     + [diff.loc[a, k] for k in order] for a in four_arms}
    T["fixedpos-clf"] = {ARM_LABEL[a]: [cfp.loc[a, k] for k in order] for a in four_arms}
    # ---- representation experiment
    ae = A.select_experiment(A.clean(main), "autoencoder")
    t = ae[ae.recalibration == "raw"].groupby("method")[["auroc", "ece", "eo_ratio"]].mean()
    t["eo_an"] = ae[ae.recalibration == "analytic"].groupby("method").eo_ratio.mean()
    T["ae"] = {ARM_LABEL[a]: list(t.loc[a]) for a in four_arms}
    # ---- other in-text numbers
    xg = raw[(raw.classifier == "xgboost") & (raw.method == "smote")]
    X["fig2_smote_xgb_eo"] = xg.eo_ratio.mean()
    # Section 3.1.2: training rows under undersampling vs weighting on the five
    # smaller datasets. Model-training partition = 80% (outer CV) x 80% (slice
    # held out) of n; undersampling keeps twice its positives. n is the dataset
    # size recorded in the harness, the prevalence the observed event rate.
    import harness_v3 as H3
    small = ["pima", "cervical", "thyroid_sick", "mammography"]
    prev = raw[raw.method == "none"].groupby("dataset").obs_rate.mean()
    n_fit = {d: H3.DATASETS[d].expected_n * 0.8 * 0.8 for d in small}
    X["rows_weighting_small"] = (min(n_fit.values()), max(n_fit.values()))
    X["rows_rus_small"] = (min(2 * prev[d] * n_fit[d] for d in small),
                           max(2 * prev[d] * n_fit[d] for d in small))
    # Section 3.4.1: SMOTE under the two boosting learners, prevalence
    # experiment, E:O per learner x dataset x prevalence.
    sm = pv[(pv.method == "smote") & pv.classifier.isin(["xgboost", "lightgbm"])]
    e = sm.groupby(["classifier", "dataset", "prevalence"]).eo_ratio.mean()
    X["smote_boosting_prev_eo_range"] = (e.min(), e.max())
    # Section 4.2: median calibration intercept of logistic regression,
    # prevalence experiment, pooled over diabetes130 and brfss.
    lr = pv[pv.classifier == "logreg"].pivot_table(index="method", columns="prevalence",
                                                   values="cal_intercept", aggfunc="median")
    for a in ("rus", "smote", "class_weight", "none"):
        X[f"logreg_median_intercept_{a}_1%_10%"] = (lr.loc[a, 0.01], lr.loc[a, 0.10])
    # Section 4.4: main-grid E:O of the boosting learners per dataset.
    bo = raw[raw.classifier.isin(["xgboost", "lightgbm"])]
    eb = bo.groupby(["dataset", "classifier", "method"]).eo_ratio.mean()
    two = eb[eb.index.get_level_values(0).isin(["brfss", "diabetes130"])]
    fam = two[two.index.get_level_values(2).isin(["smote", "borderline_smote", "adasyn"])]
    ros = two[two.index.get_level_values(2) == "ros"]
    X["smote_family_boosting_brfss_diab_eo_range"] = (fam.min(), fam.max())
    X["ros_boosting_brfss_diab_eo_range"] = (ros.min(), ros.max())
    X["smote_boosting_mammography_eo_lgbm_xgb"] = (eb.loc[("mammography", "lightgbm", "smote")],
                                                   eb.loc[("mammography", "xgboost", "smote")])
    # Section 1: mammography, AUROC and E:O by arm (random undersampling vs control).
    mm = raw[raw.dataset == "mammography"].groupby("method")[["auroc", "eo_ratio"]].mean()
    X["mammography_rus_auroc_eo"] = tuple(mm.loc["rus"])
    X["mammography_none_auroc_eo"] = tuple(mm.loc["none"])
    X["mammography_rus_highest_auroc"] = float(mm.auroc.idxmax() == "rus")
    # Section 3.1.2: class weighting against random undersampling.
    cr = A.paired_dataset_test(main, "class_weight", "rus")
    X["cw_vs_rus_ratio_ci_p"] = (np.exp(cr["mean"]), np.exp(cr["ci"][0]), np.exp(cr["ci"][1]), cr["p_t"])
    # Section 3.5: ECE and E:O under class weighting, 5% and 1%.
    X["cw_ece_5%_1%"] = (T["prev-ece"]["Class weighting"][2], T["prev-ece"]["Class weighting"][0])
    X["cw_eo_5%_1%"] = (T["prev-eo"]["Class weighting"][2], T["prev-eo"]["Class weighting"][0])
    return T, X


# --------------------------------------------------------------------------- check
NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:/\d+)?")


def tex_tables(path):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    out = {}
    for m in re.finditer(r"\\label\{tab:([\w-]+)\}(.*?)\\end\{tabular\}", src, re.S):
        body = m.group(2).split("\\midrule", 1)[-1]
        rows = []
        for line in body.split("\\\\"):
            line = line.replace("$-$", "-").replace("$+", "$").replace("\\phantom{-}", "")
            line = line.replace("\\midrule", "")
            line = re.sub(r"\\(texttt|multicolumn)\{", "{", line).strip()
            if not line or line.startswith("\\bottomrule") or "&" not in line:
                continue
            cells = [c.strip() for c in line.split("&")]
            rows.append(cells)
        out[m.group(1)] = rows
    return out


def tokens(cells):
    toks = []
    for c in cells:
        for t in NUM.findall(c.replace("{,}", "")):
            if "/" in t:
                k, n = t.split("/")
                toks += [(float(k), 0), (float(n), 0)]
            else:
                toks.append((float(t), len(t.split(".")[1]) if "." in t else 0))
    return toks


def norm(s):
    return re.sub(r"[{}\\$\s_]", "", s).lower()


def check(T, path):
    tex = tex_tables(path)
    bad, n = [], 0
    for name, comp in T.items():
        if name not in tex:
            bad.append((name, "-", "table not found in tex")); continue
        keys = {tuple(norm(x) for x in (k if isinstance(k, tuple) else (k,))): v for k, v in comp.items()}
        last0 = ""
        for cells in tex[name]:
            first = norm(cells[0]) or last0
            last0 = first
            label_cells = 2 if any(len(k) == 2 for k in keys) else 1
            lab = (first,) if label_cells == 1 else (first, norm(cells[1]))
            lab = tuple(x.replace("diab130", "diabetes130") for x in lab)
            match = [k for k in keys if all(a == b or (a == "none" and b == "none") for a, b in zip(k, lab))]
            if not match:
                bad.append((name, cells[0], "row has no recomputed counterpart")); continue
            vals = keys[match[0]]
            tt = tokens(cells[label_cells:])
            tt = [t for t in tt]
            if len(tt) != len(vals):
                bad.append((name, " | ".join(lab), f"{len(tt)} numbers in tex vs {len(vals)} recomputed")); continue
            for (v, dec), c in zip(tt, vals):
                n += 1
                if round(float(c), dec) != round(v, dec) and abs(float(c) - v) > 0.5 * 10 ** -dec + 1e-12:
                    bad.append((name, " | ".join(lab), f"tex {v} vs code {c:.6g}"))
    return n, bad


RAW_NUM = re.compile(r"(?P<pre>\$-\$|[-+])?(?<![\w.])(?P<num>\d+(?:\.\d+)?)(?:/(?P<den>\d+))?(?![\w])")


def _fmt(v, dec, pre, in_math, plus_style):
    """Format v like the token it replaces: same decimals, same sign markup."""
    body = f"{abs(v):.{dec}f}" if dec else f"{int(round(abs(v)))}"
    if round(v, dec) < 0 or (round(v, dec) == 0 and v < 0 and pre in ("-", "$-$")):
        return ("-" if in_math else "$-$") + body
    if pre == "+" or (plus_style and in_math and pre == "-"):
        return "+" + body
    return body


def rewrite(T, path_in, path_out):
    """Write a copy of the manuscript in which every number in every results
    table is replaced by its recomputed value, with the decimals and sign
    markup of the number it replaces. Row labels and layout are untouched."""
    with open(path_in, encoding="utf-8") as fh:
        src = fh.read()
    for name, comp in T.items():
        m = re.search(r"\\label\{tab:" + re.escape(name) + r"\}(.*?)\\end\{tabular\}", src, re.S)
        if not m:
            continue
        start = m.start(1)
        body = m.group(1)
        mid = body.find("\\midrule")
        head, rows = (body[:mid + 8], body[mid + 8:]) if mid >= 0 else ("", body)
        keys = {tuple(norm(x) for x in (k if isinstance(k, tuple) else (k,))): v for k, v in comp.items()}
        two = any(len(k) == 2 for k in keys)
        plus_style = "$+" in rows
        out, last0 = [], ""
        for line in rows.split("\\\\"):
            cl = line.replace("\\midrule", "")
            if "&" not in cl:
                out.append(line); continue
            cells = line.split("&")
            first = norm(re.sub(r"\\(texttt|multicolumn)\{", "{", cells[0].replace("\\midrule", ""))) or last0
            last0 = first
            lab = (first,) if not two else (first, norm(re.sub(r"\\texttt\{", "{", cells[1])))
            lab = tuple(x.replace("diab130", "diabetes130") for x in lab)
            match = [k for k in keys if k == lab]
            if not match:
                out.append(line); continue
            vals = iter(keys[match[0]])
            nl = 2 if two else 1
            new_cells = cells[:nl]
            for c in cells[nl:]:
                res, pos = [], 0
                for mm in RAW_NUM.finditer(c):
                    in_math = c[:mm.start()].count("$") % 2 == 1
                    if mm.group("pre") == "$-$":
                        in_math = False
                    res.append(c[pos:mm.start()])
                    num = mm.group("num")
                    dec = len(num.split(".")[1]) if "." in num else 0
                    if mm.group("den"):
                        k_, n_ = next(vals), next(vals)
                        res.append(f"{int(k_)}/{int(n_)}")
                    else:
                        res.append(_fmt(float(next(vals)), dec, mm.group("pre"), in_math, plus_style))
                    pos = mm.end()
                res.append(c[pos:])
                new_cells.append("".join(res))
            out.append("&".join(new_cells))
        src = src[:start] + head + "\\\\".join(out) + src[m.end(1):]
    with open(path_out, "w", encoding="utf-8") as fh:
        fh.write(src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="TEX")
    ap.add_argument("--rewrite", nargs=2, metavar=("TEX_IN", "TEX_OUT"),
                    help="write a copy of TEX_IN with every results-table number recomputed")
    args = ap.parse_args()
    main = pd.read_parquet(os.path.join(ROOT, "results", "per_task_metrics_v6.parquet"))
    fp = pd.read_parquet(os.path.join(ROOT, "results", "per_task_metrics_fixedpos_v6.parquet"))
    T, X = compute(main, fp)
    pd.set_option("display.width", 220)
    for name, rows in T.items():
        print(f"\n== tab:{name} ==")
        for k, v in rows.items():
            print(f"  {k}: " + ", ".join(f"{x:.4f}" for x in v))
    print("\n== In-text numbers ==")
    for k, v in X.items():
        print(f"  {k}: {np.round(v, 4)}")
    if args.rewrite:
        rewrite(T, *args.rewrite)
        print("rewrote tables ->", args.rewrite[1])
    if args.check:
        n, bad = check(T, args.check)
        print(f"\n== Check against {os.path.basename(args.check)}: {n} numbers compared, {len(bad)} mismatches ==")
        for b in bad:
            print("  ", b)
        sys.exit(1 if bad else 0)
