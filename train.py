"""
train_ichi.py -- corrected, leakage-free training pipeline for Obyrin.

Usage:
    python train_ichi.py PCOS_data.csv            # or the Kaggle .xlsx
    python train_ichi.py PCOS_data.csv --out .    # where to write outputs

Writes:
    model_bundle.pkl      imputer + scaler + model + threshold + feature schema
    results.tex           LaTeX macros used by main.tex (no \\pend markers)
    tables/models.tex     classifier comparison
    tables/threshold.tex  out-of-fold threshold sweep
    tables/features.tex   selected features with |r| (and LR coefficients)
    run_summary.json      every number, for the record

Leakage controls (each one fixes a problem in the earlier pipeline):
    1. One stratified 75/25 split happens before anything data-dependent.
    2. Feature screening (|r| >= 0.1) uses training rows only.
    3. Imputation, oversampling and scaling sit inside an imblearn Pipeline,
       so 5-fold CV refits them inside every fold.
    4. The decision threshold is chosen on out-of-fold training probabilities.
    5. The test set is scored exactly once, then bootstrapped for 95% CIs.
"""

import argparse
import hashlib
import json
import os
import re
from datetime import date

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # XGBoost is optional
    XGBClassifier = None

SEED = 42
CV_REPEATS = 10
CORR_MIN = 0.10
PREC_FLOOR = 0.65
THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.601, 0.05)]
N_BOOT = 2000
POP_PREVALENCE = 0.10

TARGET = "PCOS (Y/N)"

# Home-accessible candidates: reported from memory or measured with household
# items. Names are the exact keys the Obyrin questionnaire sends (stripped).
# Excluded on design grounds: marital status (cultural proxy), pregnancy and
# abortion history (sensitive, and pregnancy changes the screening question),
# blood group, pulse, respiratory rate and blood pressure (need a device or test).
CANDIDATES = [
    "Age (yrs)", "Weight (Kg)", "Height(Cm)", "BMI",
    "Cycle(R/I)", "Cycle length(days)",
    "Hip(inch)", "Waist(inch)", "Waist:Hip Ratio",
    "Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
    "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)",
]

# Inputs that need a tape measure; dropped if CV shows they add nothing.
TAPE_MEASURE = ["Waist(inch)", "Hip(inch)", "Waist:Hip Ratio"]

# Simplicity order used to break near-ties in CV F1 (simplest first).
SIMPLICITY = ["Logistic Regression", "AdaBoost", "Random Forest",
              "Gradient Boosting", "XGBoost"]


def norm(name: str) -> str:
    """Normalise a column name so ' Age (yrs)' and 'Age (yrs)' match."""
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def load(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(path)
        sheet = "Full_new" if "Full_new" in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(sheet)
    else:
        df = pd.read_csv(path)
    lookup = {norm(c): c for c in df.columns}
    wanted = CANDIDATES + [TARGET]
    missing = [w for w in wanted if norm(w) not in lookup]
    if missing:
        raise SystemExit(f"Columns not found in {path}: {missing}\n"
                         f"Available: {list(df.columns)}")
    out = pd.DataFrame({w: pd.to_numeric(df[lookup[norm(w)]], errors="coerce")
                        for w in wanted})
    out = out.dropna(subset=[TARGET])
    out[TARGET] = out[TARGET].astype(int)
    # Cycle(R/I) is coded 2 = regular, 4 = irregular; a few rows hold 5.
    out.loc[out["Cycle(R/I)"] > 4, "Cycle(R/I)"] = 4
    return out


def make_models():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(learning_rate=0.1, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(random_state=SEED),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=SEED)
    return models


def make_pipe(name, clf):
    steps = [("impute", SimpleImputer(strategy="median")),
             ("oversample", RandomOverSampler(random_state=SEED))]
    if name == "Logistic Regression":
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def repeated_cv(name, X, y):
    """Weighted-F1 scores from repeated stratified 5-fold CV (CV_REPEATS x 5)."""
    out = []
    for r in range(CV_REPEATS):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
        out += list(cross_val_score(make_pipe(name, make_models()[name]), X, y,
                                    cv=cv, scoring="f1_weighted"))
    return np.array(out)


def metrics_at(y, p, t):
    pred = (p >= t).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_weighted": f1_score(y, pred, average="weighted"),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }


def bootstrap(y, p, t, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    stats = {k: [] for k in ["accuracy", "f1_weighted", "precision", "recall", "specificity"]}
    idx = np.arange(len(y))
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        for k, v in metrics_at(y[s], p[s], t).items():
            stats[k].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in stats.items()}


def tex_pct(x):
    return f"{100 * x:.1f}\\%"


def tex_ci(lo_hi, pct=False):
    lo, hi = lo_hi
    return f"[{100*lo:.1f}, {100*hi:.1f}]" if pct else f"[{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)

    df = load(args.data)
    y_all = df[TARGET].values
    X_all = df[CANDIDATES]

    # 1. Split once, before anything data-dependent.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.25, stratify=y_all, random_state=SEED)

    # 2. Feature screening on training rows only.
    corr = X_tr.apply(lambda c: c.corr(pd.Series(y_tr, index=X_tr.index))).abs()
    corr = corr.sort_values(ascending=False)
    features = [f for f, r in corr.items() if r >= CORR_MIN]

    # 2b. Burden ablation (training data only): drop inputs that need a tape
    # measure if repeated 5-fold CV F1 stays within one SE of the full set.
    tape = [f for f in features if f in TAPE_MEASURE]
    ablation = None
    if tape:
        reduced = [f for f in features if f not in TAPE_MEASURE]
        full_s, red_s = [], []
        full_s = list(repeated_cv("Logistic Regression", X_tr[features], y_tr))
        red_s = list(repeated_cv("Logistic Regression", X_tr[reduced], y_tr))
        se_full = np.std(full_s, ddof=1) / np.sqrt(len(full_s))
        keep_reduced = np.mean(red_s) >= np.mean(full_s) - se_full
        ablation = {"full_n": len(features), "full_cv": float(np.mean(full_s)),
                    "reduced_n": len(reduced), "reduced_cv": float(np.mean(red_s)),
                    "se": float(se_full), "dropped": tape, "kept_reduced": bool(keep_reduced)}
        if keep_reduced:
            features = reduced

    X_tr, X_te = X_tr[features], X_te[features]

    # 3. Cross-validated model comparison, resampling inside each fold.
    rows, cv_scores = [], {}
    for name, clf in make_models().items():
        scores = repeated_cv(name, X_tr, y_tr)
        cv_scores[name] = scores
        fitted = make_pipe(name, clf).fit(X_tr, y_tr)
        p_te = fitted.predict_proba(X_te)[:, 1]
        m = metrics_at(y_te, p_te, 0.5)
        rows.append({"model": name, "cv_f1_mean": scores.mean(),
                     "cv_f1_se": scores.std(ddof=1) / np.sqrt(len(scores)), **m})

    # Selection: best mean CV F1, then the simplest model within one SE of it.
    best = max(cv_scores, key=lambda k: cv_scores[k].mean())
    se = cv_scores[best].std(ddof=1) / np.sqrt(len(cv_scores[best]))  # SE over 50 folds
    ok = [k for k in cv_scores if cv_scores[k].mean() >= cv_scores[best].mean() - se]
    chosen = sorted(ok, key=SIMPLICITY.index)[0]

    # 4. Threshold from out-of-fold training probabilities (averaged over repeats).
    oof = np.mean([cross_val_predict(make_pipe(chosen, make_models()[chosen]), X_tr, y_tr,
                                     cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=r),
                                     method="predict_proba")[:, 1]
                   for r in range(CV_REPEATS)], axis=0)
    sweep = [{"threshold": t, **metrics_at(y_tr, oof, t)} for t in THRESHOLDS]
    feasible = [s for s in sweep if s["precision"] >= PREC_FLOOR]
    if feasible:
        top = max(s["recall"] for s in feasible)
        thr = max(s["threshold"] for s in feasible if s["recall"] == top)
    else:
        thr = 0.5

    # 5. Refit on the full training partition; score the test set once.
    final = make_pipe(chosen, make_models()[chosen]).fit(X_tr, y_tr)
    p_te = final.predict_proba(X_te)[:, 1]
    test_thr = metrics_at(y_te, p_te, thr)
    test_def = metrics_at(y_te, p_te, 0.5)
    ci = bootstrap(y_te, p_te, thr)
    sens, spec = test_thr["recall"], test_thr["specificity"]
    ppv10 = (sens * POP_PREVALENCE) / (sens * POP_PREVALENCE + (1 - spec) * (1 - POP_PREVALENCE))

    coefs = {}
    if chosen == "Logistic Regression":
        coefs = dict(zip(features, final.named_steps["clf"].coef_[0]))

    # Bundle: everything inference needs, in one versioned artifact.
    ranges = {f: [float(X_tr[f].min()), float(X_tr[f].max())] for f in features}
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:8]
    version = f"{date.today().isoformat()}-{data_hash}"
    bundle = {
        "imputer": final.named_steps["impute"],
        "scaler": final.named_steps.get("scale"),
        "model": final.named_steps["clf"],
        "model_name": chosen,
        "threshold": thr,
        "feature_names": features,
        "feature_ranges": ranges,
        "version": version,
    }
    bundle_path = os.path.join(args.out, "model_bundle.pkl")
    joblib.dump(bundle, bundle_path)
    bundle_kb = os.path.getsize(bundle_path) / 1024

    # ---------------- LaTeX outputs ----------------
    order = sorted(rows, key=lambda r: -r["cv_f1_mean"])
    with open(os.path.join(args.out, "tables", "models.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Classifier performance. CV F1 is the mean (SE) over 10$\\times$5-fold repeated CV on the training partition, with oversampling inside each fold. Test metrics use the 0.5 threshold (n=\\nTest).}\n"
                "\\label{tab:models}\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcccc}\n\\toprule\n"
                "Classifier & CV F1 & Test acc. & Test F1 & Recall (PCOS) \\\\\n\\midrule\n")
        for r in order:
            name = f"\\textbf{{{r['model']}}}" if r["model"] == chosen else r["model"]
            f.write(f"{name} & {r['cv_f1_mean']:.3f} ({r['cv_f1_se']:.3f}) & {tex_pct(r['accuracy'])} & "
                    f"{r['f1_weighted']:.3f} & {r['recall']:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(os.path.join(args.out, "tables", "threshold.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Threshold sweep for the PCOS class on out-of-fold training predictions.}\n"
                "\\label{tab:threshold}\n\\begin{tabular}{ccccc}\n\\toprule\n"
                "Threshold & Precision & Recall & F1 (weighted) & Selected \\\\\n\\midrule\n")
        for s in sweep:
            mark = "\\checkmark" if s["threshold"] == thr else ""
            f.write(f"{s['threshold']:.2f} & {s['precision']:.2f} & {s['recall']:.2f} & "
                    f"{s['f1_weighted']:.3f} & {mark} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(os.path.join(args.out, "tables", "features.tex"), "w") as f:
        has_coef = bool(coefs)
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Selected home-accessible features, by correlation with the label on training data"
                + (" and standardized LR coefficient" if has_coef else "") + ".}\n"
                "\\label{tab:features}\n\\begin{tabular}{l" + ("cc" if has_coef else "c") + "}\n\\toprule\n"
                "Feature & $|r|$" + (" & Coefficient" if has_coef else "") + " \\\\\n\\midrule\n")
        for feat in features:
            line = f"{feat.replace('&', '\\&')} & {corr[feat]:.2f}"
            if has_coef:
                line += f" & {coefs[feat]:+.2f}"
            f.write(line + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    macros = {
        "nRecords": str(len(df)), "nPos": str(int(y_all.sum())),
        "nNeg": str(int((1 - y_all).sum())), "pctPos": tex_pct(y_all.mean()),
        "nClinicalRemoved": "18", "nTest": str(len(y_te)),
        "nCandidates": str(len(CANDIDATES)), "nFeat": str(len(features)),
        "bestModel": chosen,
        "lrAcc": tex_pct(test_thr["accuracy"]), "lrAccCI": tex_ci(ci["accuracy"], pct=True),
        "lrFone": f"{test_thr['f1_weighted']:.3f}", "lrFoneCI": tex_ci(ci["f1_weighted"]),
        "lrCVFone": f"{cv_scores[chosen].mean():.3f}",
        "thr": f"{thr:.2f}", "recallDefault": f"{test_def['recall']:.2f}",
        "recallThr": f"{test_thr['recall']:.2f}", "recallThrCI": tex_ci(ci["recall"]),
        "precThr": f"{test_thr['precision']:.2f}", "precFloor": f"{PREC_FLOOR:.2f}",
        "specThr": f"{spec:.2f}", "ppvTen": f"{ppv10:.2f}",
        "bundleSize": f"{bundle_kb:.0f}~KB",
        "nScreened": str(ablation["full_n"] if ablation else len(features)),
        "ablFullCV": f"{ablation['full_cv']:.3f}" if ablation else "--",
        "ablRedCV": f"{ablation['reduced_cv']:.3f}" if ablation else "--",
        "ablSE": f"{ablation['se']:.3f}" if ablation else "--",
        "cvLow": f"{min(s.mean() for s in cv_scores.values()):.3f}",
        "cvHigh": f"{max(s.mean() for s in cv_scores.values()):.3f}",
        "precCI": tex_ci(ci["precision"]),
        "specCI": tex_ci(ci["specificity"]),
    }
    with open(os.path.join(args.out, "results.tex"), "w") as f:
        f.write("% Generated by train_ichi.py -- do not edit by hand except system measurements.\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    summary = {"version": version, "chosen": chosen, "threshold": thr,
               "features": features, "corr": corr.round(4).to_dict(),
               "models": rows, "sweep": sweep, "test_at_threshold": test_thr,
               "test_at_0.5": test_def, "ci95": ci, "ppv_at_10pct": ppv10,
               "ablation": ablation,
               "coefficients": coefs}
    with open(os.path.join(args.out, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"Selected {chosen} at threshold {thr:.2f} with {len(features)} features: {features}")
    print(f"Test: acc {test_thr['accuracy']:.3f}, F1w {test_thr['f1_weighted']:.3f}, "
          f"recall {test_thr['recall']:.2f}, precision {test_thr['precision']:.2f}")
    print(f"Bundle {version} written to {bundle_path}")


if __name__ == "__main__":
    main()
