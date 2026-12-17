"""
train_ichi.py -- leakage-controlled training pipeline for Obyrin (v4).

Usage:
    python train_ichi.py PCOS_data.csv --out . [--git-sha <commit>]

v4 changes (after review):
    * no oversampling (it miscalibrated the probabilities and did not improve AUC);
    * model selection by cross-validated ROC-AUC (threshold- and prevalence-free);
    * decision threshold = highest threshold whose out-of-fold sensitivity
      reaches SENS_TARGET (prevalence-free, matches the screening aim);
    * exact categorical domains and an 18-48 age bound stored in the bundle;
    * added: full-feature comparison, nested CV, calibration with CIs,
      decision curve, robustness to self-report error, subgroups.

Writes model_bundle.pkl, results.tex, tables/*.tex, figures/eval.{pdf,png},
run_summary.json.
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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

SEED = 42
CV_REPEATS = 10
CORR_MIN = 0.10
CORR_GRID = [0.05, 0.10, 0.15, 0.20]
SENS_TARGET = 0.85
SENS_GRID = [0.80, 0.85, 0.90]
THR_GRID = np.round(np.arange(0.05, 0.801, 0.01), 2)
N_BOOT = 2000
N_PERTURB = 500
OVERSAMPLE = False
AGE_BOUNDS = (18, 48)
# Physiological plausibility bounds for API input validation (not the training range).
PLAUSIBLE = {"Weight (Kg)": (25.0, 200.0), "BMI": (10.0, 70.0), "Cycle length(days)": (0.0, 15.0)}
HEIGHT_BOUNDS = (1.30, 2.10)
TARGET = "PCOS (Y/N)"

CANDIDATES = [
    "Age (yrs)", "Weight (Kg)", "Height(Cm)", "BMI",
    "Cycle(R/I)", "Cycle length(days)",
    "Hip(inch)", "Waist(inch)", "Waist:Hip Ratio",
    "Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
    "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)",
]
TAPE_MEASURE = ["Waist(inch)", "Hip(inch)", "Waist:Hip Ratio"]
BINARY = ["Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
          "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)"]
ID_COLS = ["Sl. No", "Patient File No."]
SIMPLICITY = ["Logistic Regression", "AdaBoost", "Random Forest",
              "Gradient Boosting", "XGBoost"]


class CorrSelector(BaseEstimator, TransformerMixin):
    """Keep columns whose |Pearson r| with the label is >= threshold (fold-local)."""

    def __init__(self, threshold=CORR_MIN):
        self.threshold = threshold

    def fit(self, X, y):
        X = pd.DataFrame(X)
        ys = pd.Series(np.asarray(y), index=X.index)
        self.corr_ = X.apply(lambda c: c.corr(ys)).abs().fillna(0.0)
        self.selected_ = [c for c in X.columns if self.corr_[c] >= self.threshold]
        if not self.selected_:
            self.selected_ = [self.corr_.idxmax()]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.selected_]


def norm(name):
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def load(path, columns=None):
    raw = pd.read_csv(path)
    lookup = {norm(c): c for c in raw.columns}
    cols = columns or CANDIDATES
    out = pd.DataFrame({w: pd.to_numeric(raw[lookup[norm(w)]], errors="coerce")
                        for w in cols + [TARGET]})
    out = out.dropna(subset=[TARGET])
    out[TARGET] = out[TARGET].astype(int)
    if "Cycle(R/I)" in out:
        out.loc[out["Cycle(R/I)"] > 4, "Cycle(R/I)"] = 4  # 2 = regular, 4 = irregular
    return out


def all_predictors(path):
    raw = pd.read_csv(path)
    return [re.sub(r"\s+", " ", c).strip() for c in raw.columns
            if c.strip() not in ID_COLS and norm(c) != norm(TARGET) and not c.startswith("Unnamed")]


def make_models():
    m = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(learning_rate=0.1, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(random_state=SEED),
    }
    if XGBClassifier is not None:
        m["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1)
    return m


def make_pipe(name, corr_min=CORR_MIN, oversample=OVERSAMPLE):
    steps = [("select", CorrSelector(corr_min)), ("impute", SimpleImputer(strategy="median"))]
    if oversample:
        steps.append(("oversample", RandomOverSampler(random_state=SEED)))
    if name == "Logistic Regression":
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", make_models()[name]))
    return Pipeline(steps)


def repeated_oof(name, X, y, corr_min=CORR_MIN, repeats=CV_REPEATS, seed0=0, oversample=OVERSAMPLE):
    """Repeated stratified 5-fold CV: fold AUC/F1, per-record OOF probability
    averaged over repeats, single-repeat OOF vectors, selection frequency."""
    aucs, f1s, reps, picks, n = [], [], [], {c: 0 for c in X.columns}, 0
    for r in range(repeats):
        p = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(X, y):
            pipe = make_pipe(name, corr_min, oversample).fit(X.iloc[tr], y[tr])
            pv = pipe.predict_proba(X.iloc[va])[:, 1]
            p[va] = pv
            aucs.append(roc_auc_score(y[va], pv))
            f1s.append(f1_score(y[va], (pv >= 0.5).astype(int), average="weighted"))
            for c in pipe.named_steps["select"].selected_:
                picks[c] += 1
            n += 1
        reps.append(p)
    return {"auc": np.array(aucs), "f1": np.array(f1s), "oof": np.mean(reps, axis=0),
            "reps": reps, "freq": {c: v / n for c, v in picks.items()}}


def se(a):
    return float(np.std(a, ddof=1) / np.sqrt(len(a)))


def metrics_at(y, p, t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"accuracy": accuracy_score(y, pred),
            "f1_weighted": f1_score(y, pred, average="weighted"),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
            "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def pick_threshold(y, p, target=SENS_TARGET):
    """Highest threshold whose sensitivity on (y, p) is >= target."""
    ok = [t for t in THR_GRID if metrics_at(y, p, t)["recall"] >= target]
    return float(max(ok)) if ok else float(THR_GRID[0])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib(y, p):
    """Calibration-in-the-large (slope fixed at 1) and calibration slope."""
    lp = logit(p)
    a = 0.0
    for _ in range(60):
        q = 1 / (1 + np.exp(-(a + lp)))
        a += (y - q).sum() / (q * (1 - q)).sum()
    slope = LogisticRegression(C=1e6, max_iter=2000).fit(lp.reshape(-1, 1), y).coef_[0][0]
    return float(a), float(slope)


def boot(y, p, thr, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    keys = ["recall", "specificity", "precision", "accuracy", "f1_weighted"]
    st = {k: [] for k in keys + ["auc", "prauc", "brier", "citl", "slope"]}
    for _ in range(n):
        s = rng.choice(len(y), size=len(y), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        m = metrics_at(y[s], p[s], thr)
        for k in keys:
            st[k].append(m[k])
        st["auc"].append(roc_auc_score(y[s], p[s]))
        st["prauc"].append(average_precision_score(y[s], p[s]))
        st["brier"].append(brier_score_loss(y[s], p[s]))
        a, b = calib(y[s], p[s])
        st["citl"].append(a); st["slope"].append(b)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in st.items()}


def paired_auc_diff(y, p1, p2, n=N_BOOT):
    rng = np.random.default_rng(SEED); d = []
    for _ in range(n):
        s = rng.choice(len(y), size=len(y), replace=True)
        if len(np.unique(y[s])) == 2:
            d.append(roc_auc_score(y[s], p1[s]) - roc_auc_score(y[s], p2[s]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def net_benefit(y, p, pts):
    n = len(y)
    out = []
    for pt in pts:
        pred = p >= pt
        tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
        out.append(tp / n - fp / n * pt / (1 - pt))
    return np.array(out)


def select_and_threshold(X, y, repeats, seed0):
    cvr = {n: repeated_oof(n, X, y, repeats=repeats, seed0=seed0) for n in make_models()}
    best = max(cvr, key=lambda k: cvr[k]["auc"].mean())
    within = [k for k in cvr if cvr[k]["auc"].mean() >= cvr[best]["auc"].mean() - se(cvr[best]["auc"])]
    chosen = sorted(within, key=SIMPLICITY.index)[0]
    return chosen, pick_threshold(y, cvr[chosen]["oof"])


def nested(X, y, outer_repeats=2, inner_repeats=10):
    res = []
    for r in range(outer_repeats):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, y):
            chosen, thr = select_and_threshold(X.iloc[tr], y[tr], inner_repeats, 1000 + r)
            p = make_pipe(chosen).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
            res.append({"model": chosen, "thr": thr, "auc": float(roc_auc_score(y[va], p)),
                        **metrics_at(y[va], p, thr)})
    return res


def perturb(Xte, height, rng, w_sd=0.0, w_bias=0.0, flip=0.0, cyc=0):
    X = Xte.copy()
    if w_sd or w_bias:
        X["Weight (Kg)"] = X["Weight (Kg)"] + w_bias + rng.uniform(-w_sd, w_sd, len(X))
        X["BMI"] = X["Weight (Kg)"] / (height / 100) ** 2
    if flip:
        for c in [b for b in BINARY if b in X]:
            m = rng.random(len(X)) < flip
            X.loc[m, c] = 1 - X.loc[m, c]
        m = rng.random(len(X)) < flip
        X.loc[m, "Cycle(R/I)"] = 6 - X.loc[m, "Cycle(R/I)"]
    if cyc:
        X["Cycle length(days)"] = (X["Cycle length(days)"] + rng.integers(-cyc, cyc + 1, len(X))).clip(lower=0)
    return X


def tci(lo_hi, pct=False, d=2):
    lo, hi = lo_hi
    return f"[{100*lo:.1f}, {100*hi:.1f}]" if pct else f"[{lo:.{d}f}, {hi:.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--git-sha", default=os.environ.get("GIT_SHA", ""))
    args = ap.parse_args()
    O = args.out
    os.makedirs(os.path.join(O, "tables"), exist_ok=True)
    os.makedirs(os.path.join(O, "figures"), exist_ok=True)

    df = load(args.data)
    y_all = df[TARGET].values
    X_all = df[CANDIDATES]
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.25, stratify=y_all, random_state=SEED)
    X_tr, X_te, y_tr, y_te = X_all.iloc[idx_tr], X_all.iloc[idx_te], y_all[idx_tr], y_all[idx_te]

    # Burden ablation (paired folds).
    pool_red = [c for c in CANDIDATES if c not in TAPE_MEASURE]
    full = repeated_oof("Logistic Regression", X_tr[CANDIDATES], y_tr)
    red = repeated_oof("Logistic Regression", X_tr[pool_red], y_tr)
    d = red["auc"] - full["auc"]
    keep_red = red["auc"].mean() >= full["auc"].mean() - se(full["auc"])
    pool = pool_red if keep_red else CANDIDATES
    abl = {"full_auc": float(full["auc"].mean()), "red_auc": float(red["auc"].mean()),
           "diff": float(d.mean()), "diff_se": se(d), "kept_reduced": bool(keep_red)}
    Xp_tr, Xp_te = X_tr[pool], X_te[pool]

    # Second burden ablation: do weight, height, BMI and hair loss earn their questions?
    ABL2_DROP = ["Weight (Kg)", "Height(Cm)", "BMI", "Hair loss(Y/N)"]
    pool2 = [c for c in pool if c not in ABL2_DROP]
    base_lr = repeated_oof("Logistic Regression", Xp_tr, y_tr)
    red2 = repeated_oof("Logistic Regression", X_tr[pool2], y_tr)
    d2 = red2["auc"] - base_lr["auc"]
    thr2 = pick_threshold(y_tr, red2["oof"])
    f2 = make_pipe("Logistic Regression").fit(X_tr[pool2], y_tr)
    p2 = f2.predict_proba(X_te[pool2])[:, 1]
    abl2 = {"drop": ABL2_DROP, "base_auc": float(base_lr["auc"].mean()), "red_auc": float(red2["auc"].mean()),
            "diff": float(d2.mean()), "diff_se": se(d2), "thr": thr2, "n_feat": len(f2.named_steps["select"].selected_),
            "test_auc": float(roc_auc_score(y_te, p2)), "test": None}

    corr_sens = {cm: float(repeated_oof("Logistic Regression", Xp_tr, y_tr, cm)["auc"].mean()) for cm in CORR_GRID}

    # Model comparison (CV only).
    cv = {n: repeated_oof(n, Xp_tr, y_tr) for n in make_models()}
    rows = {n: {"cv_auc": float(r["auc"].mean()), "cv_auc_se": se(r["auc"]),
                "cv_f1": float(r["f1"].mean()), "cv_f1_se": se(r["f1"])} for n, r in cv.items()}
    best = max(cv, key=lambda k: cv[k]["auc"].mean())
    within = [k for k in cv if cv[k]["auc"].mean() >= cv[best]["auc"].mean() - se(cv[best]["auc"])]
    chosen = sorted(within, key=SIMPLICITY.index)[0]

    # Threshold from averaged OOF probabilities; variability across single repeats.
    oof = cv[chosen]["oof"]
    thr = pick_threshold(y_tr, oof)
    thr_reps = [pick_threshold(y_tr, p) for p in cv[chosen]["reps"]]
    thr_sens = {s: pick_threshold(y_tr, oof, s) for s in SENS_GRID}
    oof_m = metrics_at(y_tr, oof, thr)
    oof_auc = float(roc_auc_score(y_tr, oof))

    # Oversampling comparison (CV, same folds).
    os_cv = repeated_oof(chosen, Xp_tr, y_tr, oversample=True)
    os_oof_citl = calib(y_tr, os_cv["oof"])[0]
    no_oof_citl = calib(y_tr, oof)[0]

    # Nested CV around selection + threshold.
    nest = nested(Xp_tr, y_tr)
    nsum = {k: (float(np.mean([r[k] for r in nest])), float(np.min([r[k] for r in nest])),
                float(np.max([r[k] for r in nest]))) for k in ["recall", "specificity", "precision", "auc"]}
    nthr = sorted(r["thr"] for r in nest)
    nmodels = {m: sum(r["model"] == m for r in nest) for m in set(r["model"] for r in nest)}

    abl2["test"] = metrics_at(y_te, p2, abl2["thr"])

    # Final model, test set.
    final = make_pipe(chosen).fit(Xp_tr, y_tr)
    features = list(final.named_steps["select"].selected_)
    corr_full = final.named_steps["select"].corr_
    p_te = final.predict_proba(Xp_te)[:, 1]
    t = metrics_at(y_te, p_te, thr)
    ci = boot(y_te, p_te, thr)
    auc, prauc, brier = float(roc_auc_score(y_te, p_te)), float(average_precision_score(y_te, p_te)), float(brier_score_loss(y_te, p_te))
    citl, slope = calib(y_te, p_te)
    sens, spec = t["recall"], t["specificity"]
    ppv = lambda prev: sens * prev / (sens * prev + (1 - spec) * (1 - prev))

    # Full clinical feature model under the same protocol (RQ1).
    allp = all_predictors(args.data)
    dfa = load(args.data, allp)
    Xa = dfa[allp]
    Xa_tr, Xa_te = Xa.iloc[idx_tr], Xa.iloc[idx_te]
    cva = repeated_oof("Logistic Regression", Xa_tr, y_tr)
    thr_a = pick_threshold(y_tr, cva["oof"])
    fa = make_pipe("Logistic Regression").fit(Xa_tr, y_tr)
    pa = fa.predict_proba(Xa_te)[:, 1]
    ta = metrics_at(y_te, pa, thr_a)
    ci_a = boot(y_te, pa, thr_a)
    dauc = paired_auc_diff(y_te, pa, p_te)
    full_model = {"n_predictors": len(allp), "n_selected": len(fa.named_steps["select"].selected_),
                  "selected": fa.named_steps["select"].selected_, "cv_auc": float(cva["auc"].mean()),
                  "test_auc": float(roc_auc_score(y_te, pa)), "test_auc_ci": ci_a["auc"], "thr": thr_a,
                  "test": ta, "ci": ci_a, "auc_diff": dauc}

    # Robustness to self-report error (test set).
    rng = np.random.default_rng(SEED)
    height = X_te["Height(Cm)"].values
    base_pred = (p_te >= thr)
    scen = [("Weight $\\pm$2.3 kg (5 lb)", dict(w_sd=2.27)),
            ("Weight under-reported 2 kg", dict(w_bias=-2.0)),
            ("Cycle length $\\pm$1 day", dict(cyc=1)),
            ("Yes/no answers flipped, 5\\%", dict(flip=0.05)),
            ("Yes/no answers flipped, 10\\%", dict(flip=0.10)),
            ("All three combined (5\\% flips)", dict(w_sd=2.27, flip=0.05, cyc=1))]
    robust = []
    for lab, kw in scen:
        aucs, se_, sp_, chg = [], [], [], []
        for _ in range(N_PERTURB):
            Xq = perturb(X_te, height, rng, **kw)[pool]
            q = final.predict_proba(Xq)[:, 1]
            m = metrics_at(y_te, q, thr)
            aucs.append(roc_auc_score(y_te, q)); se_.append(m["recall"]); sp_.append(m["specificity"])
            chg.append(((q >= thr) != base_pred).mean())
        robust.append({"scenario": lab, "auc": float(np.mean(aucs)), "sens": float(np.mean(se_)),
                       "spec": float(np.mean(sp_)), "changed": float(np.mean(chg))})

    # Directional self-report error (test set): symptoms misreported in one direction only.
    def directional(Xd, rng, under_hirs=0.0, over=0.0):
        Xq = Xd.copy()
        yes = (Xq["hair growth(Y/N)"] == 1).values
        Xq.loc[yes & (rng.random(len(Xq)) < under_hirs), "hair growth(Y/N)"] = 0
        for c in ["Pimples(Y/N)", "Weight gain(Y/N)"]:
            no = (Xq[c] == 0).values
            Xq.loc[no & (rng.random(len(Xq)) < over), c] = 1
        return Xq
    for lab, kw in [("Hair growth under-reported, 50\\%", dict(under_hirs=0.5)),
                    ("Acne, weight gain over-reported, 20\\%", dict(over=0.2))]:
        aucs, se_, sp_, chg = [], [], [], []
        for _ in range(N_PERTURB):
            q = final.predict_proba(directional(X_te, rng, **kw)[pool])[:, 1]
            m = metrics_at(y_te, q, thr)
            aucs.append(roc_auc_score(y_te, q)); se_.append(m["recall"]); sp_.append(m["specificity"])
            chg.append(((q >= thr) != base_pred).mean())
        robust.append({"scenario": lab, "auc": float(np.mean(aucs)), "sens": float(np.mean(se_)),
                       "spec": float(np.mean(sp_)), "changed": float(np.mean(chg)), "directional": True})

    # Calibration of the full clinical model; decision-curve comparison; question-wording check.
    cal_full = calib(y_te, pa)
    dpts = np.round(np.arange(0.02, 0.81, 0.01), 2)
    nb_m = net_benefit(y_te, p_te, dpts)
    nb_a = y_te.mean() - (1 - y_te.mean()) * dpts / (1 - dpts)
    short = np.maximum(nb_a, 0) - nb_m
    dca = {"below": [float(x) for x in dpts[short > 0]], "max_short": float(max(short.max(), 0)),
           "nb_thr": float(net_benefit(y_te, p_te, np.array([thr]))[0]),
           "nb_all_thr": float(y_te.mean() - (1 - y_te.mean()) * thr / (1 - thr))}
    Xc = X_te.copy(); Xc["Cycle length(days)"] = 28
    pc = final.predict_proba(Xc[pool])[:, 1]
    Xc_all = X_all.copy(); Xc_all["Cycle length(days)"] = 28
    p_all = final.predict_proba(X_all[pool])[:, 1]; pc_all = final.predict_proba(Xc_all[pool])[:, 1]
    cyc28 = {"test_pos": int(y_te.sum()), "test_flag": int(((p_te >= thr) & (y_te == 1)).sum()),
             "test_flag28": int(((pc >= thr) & (y_te == 1)).sum()),
             "all_pos": int(y_all.sum()), "all_flag": int(((p_all >= thr) & (y_all == 1)).sum()),
             "all_flag28": int(((pc_all >= thr) & (y_all == 1)).sum())}

    # Subgroups (out-of-fold, training partition).
    bmi = X_tr["BMI"].values; age = X_tr["Age (yrs)"].values
    groups = [("BMI $<$23", bmi < 23), ("BMI 23--27.4", (bmi >= 23) & (bmi < 27.5)), ("BMI $\\geq$27.5", bmi >= 27.5),
              ("Age 20--29", age < 30), ("Age 30--39", (age >= 30) & (age < 40)), ("Age 40--48", age >= 40)]
    subg = []
    for lab, m in groups:
        yy, pp = y_tr[m], oof[m]
        mm = metrics_at(yy, pp, thr)
        subg.append({"group": lab, "n": int(m.sum()), "pos": int(yy.sum()), "tp": int(mm["tp"]),
                     "auc": float(roc_auc_score(yy, pp)) if 0 < yy.sum() < len(yy) else float("nan"),
                     "sens": mm["recall"], "spec": mm["specificity"]})

    # The missed cases aged 40-48: would the irregular-cycle + hair-growth notice have fired?
    old = (age >= 40) & (y_tr == 1)
    missed = old & (oof < thr)
    Xm = X_tr[missed]
    older = {"pos": int(old.sum()), "detected": int((old & (oof >= thr)).sum()), "missed": int(missed.sum()),
             "missed_notice": int(((Xm["Cycle(R/I)"] == 4) & (Xm["hair growth(Y/N)"] == 1)).sum()),
             "missed_regular": int((Xm["Cycle(R/I)"] == 2).sum()),
             "missed_records": Xm[features].assign(oof=oof[missed]).to_dict("records")}

    # Sensitivity check: the one recoded cycle value.
    raw = pd.read_csv(args.data)
    rec5 = int((pd.to_numeric(raw["Cycle(R/I)"], errors="coerce") == 5).sum())
    keep = ~np.isin(idx_tr, np.where((pd.to_numeric(raw["Cycle(R/I)"], errors="coerce") == 5).values)[0])
    p5 = make_pipe(chosen).fit(Xp_tr[keep], y_tr[keep]).predict_proba(Xp_te)[:, 1]
    auc_drop5 = float(roc_auc_score(y_te, p5))

    # Bundle.
    domains = {}
    for c in features:
        if c in BINARY:
            domains[c] = {"type": "categorical", "values": [0, 1]}
        elif c == "Cycle(R/I)":
            domains[c] = {"type": "categorical", "values": [2, 4]}
        elif c == "Age (yrs)":
            domains[c] = {"type": "numeric", "min": AGE_BOUNDS[0], "max": AGE_BOUNDS[1]}
        else:
            lo, hi = PLAUSIBLE[c]
            domains[c] = {"type": "numeric", "min": lo, "max": hi,
                          "train_min": float(Xp_tr[c].min()), "train_max": float(Xp_tr[c].max())}
    # Weight and BMI must agree on a plausible adult height (catches lb-entered-as-kg).
    domains["_implied_height_m"] = {"min": HEIGHT_BOUNDS[0], "max": HEIGHT_BOUNDS[1]}
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:8]
    code_hash = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:7]
    version = f"{date.today().isoformat()}-d{data_hash}-c{(args.git_sha or code_hash)[:7]}"
    bundle = {"imputer": final.named_steps["impute"], "scaler": final.named_steps.get("scale"),
              "model": final.named_steps["clf"], "model_name": chosen, "threshold": thr,
              "feature_names": features, "feature_domains": domains, "version": version}
    bpath = os.path.join(O, "model_bundle.pkl")
    joblib.dump(bundle, bpath)

    # ---------------- Figure: calibration, decision curve, OOF sweep ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
    order = np.argsort(p_te); bins = np.array_split(order, 5)
    mp = [p_te[b].mean() for b in bins]; ob = [y_te[b].mean() for b in bins]
    def wilson(k, n, z=1.96):
        ph = k / n; den = 1 + z * z / n
        c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        return c - h, c + h
    lohi = [wilson(y_te[b].sum(), len(b)) for b in bins]
    err = np.array([[o - lo, hi - o] for o, (lo, hi) in zip(ob, lohi)]).T.clip(min=0)
    ax[0].plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
    ax[0].errorbar(mp, ob, yerr=err, fmt="o", ms=3.5, color="#1f4e79", capsize=2, lw=0.9)
    ax[0].set(xlabel="Mean predicted probability", ylabel="Observed proportion", xlim=(0, 1), ylim=(0, 1),
              title="(a) Calibration (test, quintiles)")
    pts = np.round(np.arange(0.05, 0.61, 0.01), 2)
    prev = y_te.mean()
    ax[1].plot(pts, net_benefit(y_te, p_te, pts), color="#1f4e79", lw=1.4, label="Obyrin model")
    ax[1].plot(pts, prev - (1 - prev) * pts / (1 - pts), color="#c0504d", lw=1, ls="--", label="Refer all")
    ax[1].axhline(0, color="0.4", lw=0.8, label="Refer none")
    ax[1].axvline(thr, color="0.5", lw=0.6, ls=":")
    ax[1].set(xlabel="Threshold probability", ylabel="Net benefit", ylim=(-0.05, prev + 0.03),
              title="(b) Decision curve (test)")
    ax[1].legend(frameon=False, fontsize=6.5, loc="upper right")
    sw = [metrics_at(y_tr, oof, tt) for tt in THR_GRID]
    ax[2].plot(THR_GRID, [s["recall"] for s in sw], color="#1f4e79", lw=1.4, label="Sensitivity")
    ax[2].plot(THR_GRID, [s["specificity"] for s in sw], color="#e07b00", lw=1.4, ls="--", label="Specificity")
    ax[2].axhline(SENS_TARGET, color="0.6", lw=0.6, ls=":")
    ax[2].axvline(thr, color="0.5", lw=0.6, ls=":")
    ax[2].set(xlabel="Threshold", ylabel="Out-of-fold rate", ylim=(0, 1.02), xlim=(0.05, 0.8),
              title="(c) Threshold choice (training, OOF)")
    ax[2].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(O, "figures", "eval.pdf")); fig.savefig(os.path.join(O, "figures", "eval.png"), dpi=300)

    # ---------------- Tables ----------------
    T = os.path.join(O, "tables")
    with open(os.path.join(T, "models.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Classifier comparison on the training partition: mean (SE) over 10$\\times$5-fold repeated CV, with screening and imputation refitted in each fold. F1 is weighted F1 at threshold 0.5. Only the selected model is evaluated on the test set.}\n"
                "\\label{tab:models}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lcc}\n\\toprule\n"
                "Classifier & CV ROC-AUC & CV weighted F1 \\\\\n\\midrule\n")
        for n in sorted(rows, key=lambda k: -rows[k]["cv_auc"]):
            r = rows[n]; name = f"\\textbf{{{n}}}" if n == chosen else n
            f.write(f"{name} & {r['cv_auc']:.3f} ({r['cv_auc_se']:.3f}) & {r['cv_f1']:.3f} ({r['cv_f1_se']:.3f}) \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(os.path.join(T, "screening.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Home-input model and full clinical-feature model under the same protocol. Nested: mean (range) over 2$\\times$5 outer folds of the training partition. Test: held-out set (n=\\nTest), bootstrap 95\\% CIs, each model at the threshold chosen by the same rule on its training data.}\n"
                "\\label{tab:screening}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lccc}\n\\toprule\n"
                f" & Home, nested & Home, test & Full clinical, test \\\\\n\\midrule\n")
        f.write(f"Threshold & {nthr[0]:.2f}--{nthr[-1]:.2f} & {thr:.2f} & {thr_a:.2f} \\\\\n")
        for k, lab in [("auc", "ROC-AUC"), ("recall", "Sensitivity"), ("specificity", "Specificity"), ("precision", "Precision")]:
            nv = (f"{nsum[k][0]:.3f} ({nsum[k][1]:.3f}--{nsum[k][2]:.3f})" if k == "auc"
                  else f"{nsum[k][0]:.2f} ({nsum[k][1]:.2f}--{nsum[k][2]:.2f})")
            hv = (f"{auc:.3f} {tci(ci['auc'])}" if k == "auc" else f"{t[k]:.2f} {tci(ci[k])}")
            fv = (f"{full_model['test_auc']:.3f} {tci(ci_a['auc'])}" if k == "auc" else f"{ta[k]:.2f} {tci(ci_a[k])}")
            f.write(f"{lab} & {nv} & {hv} & {fv} \\\\\n")
        f.write(f"TP/FN/FP/TN & -- & {t['tp']}/{t['fn']}/{t['fp']}/{t['tn']} & {ta['tp']}/{ta['fn']}/{ta['fp']}/{ta['tn']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    freq = cv[chosen]["freq"]
    with open(os.path.join(T, "features.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Deployed features. $|r|$ is computed on the full training partition and is descriptive only. ``Kept'' is the share of the 50 CV folds in which fold-local screening retained the feature. Coefficients are standardized.}\n"
                "\\label{tab:features}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccc}\n\\toprule\n"
                "Feature & $|r|$ & Kept & Coefficient \\\\\n\\midrule\n")
        coefs = dict(zip(features, final.named_steps["clf"].coef_[0])) if chosen == "Logistic Regression" else {}
        for c in features:
            f.write(f"{c} & {corr_full[c]:.2f} & {100*freq[c]:.0f}\\% & {coefs.get(c, float('nan')):+.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(os.path.join(T, "robust.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                f"\\caption{{Robustness to simulated self-report error on the test set ({N_PERTURB} draws per scenario). ``Changed'' is the share of women whose result band differs from the unperturbed answer. Combined: weight $\\pm$2.3 kg, 5\\% flips, and cycle length $\\pm$1 day together. The last two rows change answers in one direction only.}}\n"
                "\\label{tab:robust}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcccc}\n\\toprule\n"
                "Scenario & AUC & Sens. & Spec. & Changed \\\\\n\\midrule\n")
        f.write(f"None (reported answers) & {auc:.3f} & {sens:.2f} & {spec:.2f} & -- \\\\\n")
        for r in robust:
            f.write(f"{r['scenario']} & {r['auc']:.3f} & {r['sens']:.2f} & {r['spec']:.2f} & {100*r['changed']:.1f}\\% \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    with open(os.path.join(T, "subgroups.tex"), "w") as f:
        f.write("% Generated by train_ichi.py\n\\begin{table}[t]\n\\centering\n"
                "\\caption{Subgroups, out-of-fold predictions on the training partition at the deployed threshold, which was chosen from these same predictions, so the estimates are mildly optimistic. BMI bands follow WHO cut-offs for Asian populations. Detected: cases flagged / cases in the group.}\n"
                "\\label{tab:subgroups}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccccc}\n\\toprule\n"
                "Group & n & Detected & AUC & Sens. & Spec. \\\\\n\\midrule\n")
        for s in subg:
            f.write(f"{s['group']} & {s['n']} & {s['tp']}/{s['pos']} & {s['auc']:.2f} & {s['sens']:.2f} & {s['spec']:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    from collections import Counter
    tc = Counter(nthr)
    macros = {
        "nRecords": str(len(df)), "nPos": str(int(y_all.sum())), "pctPos": f"{100*y_all.mean():.1f}\\%",
        "nTest": str(len(y_te)), "nTrain": str(len(y_tr)), "nTestPos": str(int(y_te.sum())),
        "nPredictors": str(len(allp)), "nCandidates": str(len(CANDIDATES)), "nFeat": str(len(features)),
        "bestModel": chosen, "thr": f"{thr:.2f}", "sensTarget": f"{SENS_TARGET:.2f}",
        "ageMin": f"{X_tr['Age (yrs)'].min():.0f}", "ageMax": f"{X_tr['Age (yrs)'].max():.0f}",
        "ageLo": str(AGE_BOUNDS[0]), "ageHi": str(AGE_BOUNDS[1]),
        "rocAuc": f"{auc:.3f}", "rocAucCI": tci(ci["auc"]), "prAuc": f"{prauc:.3f}", "prAucCI": tci(ci["prauc"]),
        "brier": f"{brier:.3f}", "brierCI": tci(ci["brier"], d=3),
        "calItl": f"{citl:+.2f}", "calItlCI": tci(ci["citl"]), "calSlope": f"{slope:.2f}", "calSlopeCI": tci(ci["slope"]),
        "meanPred": f"{p_te.mean():.2f}", "obsRate": f"{y_te.mean():.2f}",
        "sensT": f"{sens:.2f}", "sensTCI": tci(ci["recall"]), "specT": f"{spec:.2f}", "specTCI": tci(ci["specificity"]),
        "precT": f"{t['precision']:.2f}", "precTCI": tci(ci["precision"]),
        "fnT": str(t["fn"]), "fpT": str(t["fp"]), "tpT": str(t["tp"]), "tnT": str(t["tn"]),
        "ppvSix": f"{ppv(0.06):.2f}", "ppvTen": f"{ppv(0.10):.2f}", "ppvTwenty": f"{ppv(0.20):.2f}",
        "oofSens": f"{oof_m['recall']:.2f}", "oofSpec": f"{oof_m['specificity']:.2f}", "oofAuc": f"{oof_auc:.3f}",
        "thrRepsLo": f"{min(thr_reps):.2f}", "thrRepsHi": f"{max(thr_reps):.2f}",
        "thrSensGrid": "/".join(f"{thr_sens[s]:.2f}" for s in SENS_GRID),
        "cvAucLow": f"{min(r['cv_auc'] for r in rows.values()):.3f}", "cvAucHigh": f"{max(r['cv_auc'] for r in rows.values()):.3f}",
        "lrCvAuc": f"{rows[chosen]['cv_auc']:.3f}", "lrCvAucSE": f"{rows[chosen]['cv_auc_se']:.3f}",
        "withinOneSE": ", ".join(k for k in within if k != chosen) or "none",
        "osCvAuc": f"{os_cv['auc'].mean():.3f}", "osCitl": f"{os_oof_citl:+.2f}", "noCitl": f"{no_oof_citl:+.2f}",
        "nestSens": f"{nsum['recall'][0]:.2f}", "nestSpec": f"{nsum['specificity'][0]:.2f}",
        "nestPrec": f"{nsum['precision'][0]:.2f}", "nestAuc": f"{nsum['auc'][0]:.3f}",
        "nestThrDist": ", ".join(f"{k:.2f} ({v})" for k, v in sorted(tc.items())),
        "nestModels": ", ".join(f"{m} in {c}" for m, c in nmodels.items()),
        "ablFullAuc": f"{abl['full_auc']:.3f}", "ablRedAuc": f"{abl['red_auc']:.3f}",
        "ablDiff": f"{abl['diff']:+.3f}", "ablDiffSE": f"{abl['diff_se']:.3f}",
        "corrSens": "/".join(f"{v:.3f}" for v in corr_sens.values()),
        "fullN": str(full_model["n_selected"]), "fullAuc": f"{full_model['test_auc']:.3f}",
        "fullAucCI": tci(ci_a["auc"]), "fullCvAuc": f"{full_model['cv_auc']:.3f}",
        "aucDiff": f"{dauc[0]:.3f}", "aucDiffCI": f"[{dauc[1]:.3f}, {dauc[2]:.3f}]",
        "fullSpec": f"{ta['specificity']:.2f}", "fullSens": f"{ta['recall']:.2f}",
        "robCombChanged": f"{100*robust[-3]['changed']:.1f}\\%", "robCombAuc": f"{robust[-3]['auc']:.3f}",
        "robMaxChanged": f"{100*max(r['changed'] for r in robust):.1f}\\%",
        "nRecodeFive": str(rec5), "aucDropFive": f"{auc_drop5:.3f}",
        "bundleSize": f"{os.path.getsize(bpath)/1024:.0f}~KB",
        "ablTwoBase": f"{abl2['base_auc']:.3f}", "ablTwoAuc": f"{abl2['red_auc']:.3f}",
        "ablTwoDiff": f"{abl2['diff']:+.3f}", "ablTwoSE": f"{abl2['diff_se']:.3f}", "ablTwoN": str(abl2["n_feat"]),
        "ablTwoTestAuc": f"{abl2['test_auc']:.3f}",
        "ablTwoCounts": f"{abl2['test']['tp']}/{abl2['test']['fn']}/{abl2['test']['fp']}/{abl2['test']['tn']}",
        "dirHirsSens": f"{robust[-2]['sens']:.2f}", "dirHirsSpec": f"{robust[-2]['spec']:.2f}", "dirHirsChg": f"{100*robust[-2]['changed']:.1f}\\%",
        "dirOverSens": f"{robust[-1]['sens']:.2f}", "dirOverSpec": f"{robust[-1]['spec']:.2f}", "dirOverChg": f"{100*robust[-1]['changed']:.1f}\\%",
        "fullCitl": f"{cal_full[0]:+.2f}", "fullSlope": f"{cal_full[1]:.2f}",
        "dcaBelow": (f"{min(dca['below']):.2f}--{max(dca['below']):.2f}" if dca["below"] else "none"),
        "dcaShort": f"{dca['max_short']:.3f}", "nbThr": f"{dca['nb_thr']:.3f}", "nbAllThr": f"{dca['nb_all_thr']:.3f}",
        "prevTest": f"{100*y_te.mean():.0f}\\%",
        "cycTestPos": str(cyc28["test_pos"]), "cycTestFlag": str(cyc28["test_flag"]), "cycTestFlagTwentyEight": str(cyc28["test_flag28"]),
        "cycAllPos": str(cyc28["all_pos"]), "cycAllFlag": str(cyc28["all_flag"]), "cycAllFlagTwentyEight": str(cyc28["all_flag28"]),
        "oldPos": str(older["pos"]), "oldDet": str(older["detected"]), "oldMissed": str(older["missed"]),
        "oldMissedNotice": str(older["missed_notice"]), "oldMissedRegular": str(older["missed_regular"]),
    }
    with open(os.path.join(O, "results.tex"), "w") as f:
        f.write("% Generated by train_ichi.py -- do not edit by hand.\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    summary = {"version": version, "chosen": chosen, "within_1se": within, "threshold": thr, "thr_reps": thr_reps,
               "thr_by_target": thr_sens, "pool": pool, "features": features, "ablation": abl,
               "corr_sensitivity": corr_sens, "models": rows, "oof_at_thr": oof_m, "oof_auc": oof_auc,
               "oversampled_cv_auc": float(os_cv["auc"].mean()), "oversampled_oof_citl": os_oof_citl,
               "nested": nest, "nested_summary": nsum, "test": t, "ci95": ci, "roc_auc": auc, "pr_auc": prauc,
               "brier": brier, "citl": citl, "slope": slope, "full_model": full_model, "robustness": robust,
               "subgroups": subg, "recode5_n": rec5, "auc_drop5": auc_drop5, "domains": domains,
               "coefficients": {c: float(v) for c, v in coefs.items()},
               "ablation2": abl2, "full_calibration": cal_full, "dca": dca, "cycle28": cyc28, "older_missed": older}
    with open(os.path.join(O, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps({k: summary[k] for k in ["version", "chosen", "within_1se", "threshold", "thr_reps", "thr_by_target",
                                              "features", "ablation", "models", "test", "roc_auc", "citl", "slope",
                                              "nested_summary", "robustness", "subgroups", "auc_drop5"]},
                     indent=1, default=float))
    print("full model:", {k: v for k, v in full_model.items() if k not in ("ci", "selected")})
    print("macros:", {k: macros[k] for k in ["osCvAuc", "osCitl", "noCitl", "nestThrDist", "calItlCI", "calSlopeCI", "aucDiffCI"]})


if __name__ == "__main__":
    main()
