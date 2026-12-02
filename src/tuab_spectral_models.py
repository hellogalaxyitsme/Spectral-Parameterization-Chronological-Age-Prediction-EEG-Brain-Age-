"""Train TUAB normative tabular models, 5-fold CV, DeLong tests, permutation controls, and non-BAG baselines."""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    WORKSPACE_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR,
    TUAB_RAW_CACHE_DIR, TUAB_ORIG120_CSV,
    TDBRAIN_ROOT, TDBRAIN_META_XLSX, LEMON_FIF_DIR, LEMON_META_TSV,
)


import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import OneClassSVM
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

RANDOM_STATE = 20260613

CANONICAL_21 = [
    "fp1", "fp2", "f3", "f4", "c3", "c4", "p3", "p4", "o1", "o2",
    "f7", "f8", "t3", "t4", "t5", "t6", "fz", "cz", "pz", "a1", "a2",
]
STD_19 = CANONICAL_21[:19]  # excludes a1, a2
STD_18 = [c for c in STD_19 if c != "t3"]  # excludes t3 (T7) for LEMON

PERIODIC_SUFFIXES = [
    "delta_cf", "delta_amp", "delta_bw",
    "theta_cf", "theta_amp", "theta_bw",
    "alpha_cf", "alpha_amp", "alpha_bw",
    "beta_cf", "beta_amp", "beta_bw",
    "gamma_cf", "gamma_amp", "gamma_bw",
]
BANDPOWER_SUFFIXES = [
    "logbp_delta", "logbp_theta", "logbp_alpha", "logbp_beta", "logbp_gamma",
    "relbp_delta", "relbp_theta", "relbp_alpha", "relbp_beta", "relbp_gamma",
    "logbp_total", "spec_entropy", "sef50", "sef90", "tbr", "dar",
]
PSD_BIN_SUFFIXES = [f"psd_bin_{i:02d}" for i in range(1, 23)]
AP_FIXED_SUFFIXES = ["aperiodic_offset", "aperiodic_exponent"]
AP_KNEE_SUFFIXES = ["knee_offset", "knee_param", "knee_freq", "knee_exponent"]


def get_feature_cols(df: pd.DataFrame, family: str, channels: list[str] = CANONICAL_21) -> list[str]:
    if family == "ap_fixed":
        sufs = AP_FIXED_SUFFIXES
    elif family == "ap_knee":
        sufs = AP_KNEE_SUFFIXES
    elif family == "per":
        sufs = PERIODIC_SUFFIXES
    elif family == "ap_per":
        sufs = AP_FIXED_SUFFIXES + PERIODIC_SUFFIXES
    elif family == "ap_knee_per":
        sufs = AP_KNEE_SUFFIXES + PERIODIC_SUFFIXES
    elif family == "bandpower":
        sufs = BANDPOWER_SUFFIXES
    elif family == "psd_bins":
        sufs = PSD_BIN_SUFFIXES
    elif family == "ap_per_plus_bp":
        sufs = AP_FIXED_SUFFIXES + PERIODIC_SUFFIXES + BANDPOWER_SUFFIXES
    else:
        raise ValueError(f"Unknown family: {family}")

    cols = []
    col_set = set(df.columns)
    for ch in channels:
        for s in sufs:
            c = f"{ch}_{s}_mean"
            if c in col_set:
                cols.append(c)
    if not cols:
        raise ValueError(f"No columns found for family={family}")
    return cols


# --- Exact Sun & Xu (2014) fast DeLong test for paired correlated ROC AUCs ---
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j_end = i
        while j_end < n and z[j_end] == z[i]:
            j_end += 1
        t[i:j_end] = 0.5 * (i + j_end - 1) + 1
        i = j_end
    res = np.empty(n, dtype=float)
    res[j] = t
    return res


def _fast_delong(preds_sorted: np.ndarray, label_1_count: int):
    m = label_1_count
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_paired_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    order = np.argsort(-y)
    m = int(y.sum())
    preds = np.vstack([a[order], b[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        z, p = 0.0, 1.0
    else:
        z = diff / math.sqrt(var)
        p = float(2.0 * stats.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta_auc": diff, "se": math.sqrt(max(var, 0.0)), "z": float(z), "p": p}


def bootstrap_auc_ci(y_true: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = RANDOM_STATE) -> tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        vals.append(roc_auc_score(yb, s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc, float(lo), float(hi)


def bootstrap_delta_auc_ci(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, n_boot: int = 2000, seed: int = RANDOM_STATE) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    diff = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        vals.append(roc_auc_score(yb, a[idx]) - roc_auc_score(yb, b[idx]))
    arr = np.asarray(vals, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_boot = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return {"delta_auc": diff, "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": min(p_boot, 1.0)}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


class TrainClipper(BaseEstimator, TransformerMixin):
    """Fit-on-train Winsorizer [0.5%, 99.5%] to prevent extreme specparam knee outliers from exploding linear/MLP models."""
    def __init__(self, low_q: float = 0.5, high_q: float = 99.5):
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X_arr, self.low_q, axis=0)
        self.hi_ = np.nanpercentile(X_arr, self.high_q, axis=0)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lo_, self.hi_)


def make_reg_pipeline(est_name: str, n_jobs: int = 8) -> TransformedTargetRegressor:
    if est_name == "ridge":
        est = RidgeCV(alphas=np.logspace(-2, 4, 25))
    elif est_name == "elasticnet":
        est = ElasticNet(alpha=0.01, l1_ratio=0.1, max_iter=20000, random_state=RANDOM_STATE)
    elif est_name == "rf":
        est = RandomForestRegressor(n_estimators=300, min_samples_leaf=4, max_features="sqrt", n_jobs=n_jobs, random_state=RANDOM_STATE)
    elif est_name == "xgb":
        est = XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, reg_lambda=2.0, n_jobs=n_jobs, random_state=RANDOM_STATE, verbosity=0,
        )
    elif est_name == "mlp":
        est = MLPRegressor(
            hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-2,
            batch_size=64, learning_rate_init=1e-3, max_iter=300,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(est_name)

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("clipper", TrainClipper(0.5, 99.5)),
        ("scaler", StandardScaler()),
        ("estimator", est),
    ])
    return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())


def fit_bias_corrector(ages_fit: np.ndarray, bags_fit: np.ndarray, method: str = "linear"):
    a = np.asarray(ages_fit, dtype=float).reshape(-1, 1)
    y = np.asarray(bags_fit, dtype=float)
    if method == "linear":
        slope, intercept = np.polyfit(a.ravel(), y, 1)
        return lambda x: np.asarray(x, dtype=float) * slope + intercept, {"slope": float(slope), "intercept": float(intercept)}
    elif method == "quadratic":
        poly = Pipeline([("poly", PolynomialFeatures(degree=2)), ("lin", Ridge(alpha=1e-3))])
        poly.fit(a, y)
        return lambda x: poly.predict(np.asarray(x, dtype=float).reshape(-1, 1)), {"method": "quadratic"}
    elif method == "spline":
        sp = Pipeline([("spl", SplineTransformer(n_knots=4, degree=3, extrapolation="linear")), ("lin", Ridge(alpha=1.0))])
        sp.fit(a, y)
        return lambda x: sp.predict(np.asarray(x, dtype=float).reshape(-1, 1)), {"method": "spline_4knots"}
    elif method == "lowess":
        # Manual Gaussian kernel smoother (Nadaraya-Watson / local linear) with bandwidth 12 yr
        a_tr = a.ravel()
        def _pred(x):
            xq = np.asarray(x, dtype=float).ravel()
            out = np.empty_like(xq)
            for i, xi in enumerate(xq):
                w = np.exp(-0.5 * ((a_tr - xi) / 12.0) ** 2)
                w_sum = w.sum()
                if w_sum <= 1e-12:
                    out[i] = float(np.mean(y))
                else:
                    # local linear weighted regression
                    sw = np.sqrt(w)
                    X_loc = np.column_stack([np.ones_like(a_tr), a_tr - xi]) * sw[:, None]
                    y_loc = y * sw
                    coef, *_ = np.linalg.lstsq(X_loc, y_loc, rcond=None)
                    out[i] = float(coef[0])
            return out
        return _pred, {"method": "local_linear_bw12"}
    else:
        raise ValueError(method)


def aggregate_strict_subjects(df: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    # Exclude subjects with mixed normal/abnormal labels
    lbl_counts = df.groupby("subject_id")["label"].nunique()
    pure_subs = lbl_counts[lbl_counts == 1].index
    sub_df = df[df["subject_id"].isin(pure_subs)].copy()
    agg_dict = {"label": "first", "age": "mean", "sex": "first"}
    for c in score_cols:
        agg_dict[c] = "mean"
    return sub_df.groupby("subject_id", as_index=False).agg(agg_dict)


def cohens_d(x_abn: np.ndarray, x_norm: np.ndarray) -> tuple[float, float, float]:
    mu_diff = float(np.mean(x_abn) - np.mean(x_norm))
    s_norm = float(np.std(x_norm, ddof=1))
    s_abn = float(np.std(x_abn, ddof=1))
    pooled = math.sqrt(((len(x_abn) - 1) * s_abn**2 + (len(x_norm) - 1) * s_norm**2) / max(len(x_abn) + len(x_norm) - 2, 1))
    d = mu_diff / pooled if pooled > 0 else 0.0
    return d, mu_diff, pooled


def run_2x2_suite(df: pd.DataFrame, tag: str, families: list[str], estimators: list[str], n_jobs: int, model_out_dir: Path | None = None):
    tr_norm = df[(df["analysis_split"] == "train") & (df["label"] == "normal")].reset_index(drop=True)
    va_norm = df[(df["analysis_split"] == "val") & (df["label"] == "normal")].reset_index(drop=True)
    te_norm = df[(df["analysis_split"] == "test") & (df["label"] == "normal")].reset_index(drop=True)
    te_all = df[df["analysis_split"] == "test"].reset_index(drop=True)

    rows = []
    test_subject_scores = {}  # key -> Series indexed by subject_id (negative corrected BAG)
    test_record_preds = {}
    trained_models = {}

    for fam in families:
        cols = get_feature_cols(df, fam, CANONICAL_21)
        X_tr, y_tr = tr_norm[cols].to_numpy(float), tr_norm["age"].to_numpy(float)
        X_va, y_va = va_norm[cols].to_numpy(float), va_norm["age"].to_numpy(float)
        X_te_n, y_te_n = te_norm[cols].to_numpy(float), te_norm["age"].to_numpy(float)
        X_te_all = te_all[cols].to_numpy(float)
        y_te_all = te_all["age"].to_numpy(float)

        for est_name in estimators:
            pipe = make_reg_pipeline(est_name, n_jobs=n_jobs)
            pipe.fit(X_tr, y_tr)
            pred_va = pipe.predict(X_va)
            pred_te_n = pipe.predict(X_te_n)
            pred_te_all = pipe.predict(X_te_all)

            val_mae = float(mean_absolute_error(y_va, pred_va))
            val_r2 = float(r2_score(y_va, pred_va))
            test_mae = float(mean_absolute_error(y_te_n, pred_te_n))
            test_r2 = float(r2_score(y_te_n, pred_te_n))

            bag_va = pred_va - y_va
            bag_te = pred_te_all - y_te_all

            # Validation-fitted linear age-bias correction
            corr_fn, bparams = fit_bias_corrector(y_va, bag_va, method="linear")
            bag_te_corr = bag_te - corr_fn(y_te_all)

            tmp = te_all[["record_id", "subject_id", "label", "age", "sex"]].copy()
            tmp["bag_raw"] = bag_te
            tmp["bag_corr"] = bag_te_corr
            sub = aggregate_strict_subjects(tmp, ["bag_raw", "bag_corr"])
            y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()

            neg_auc, neg_lo, neg_hi = bootstrap_auc_ci(y_bin, -sub["bag_corr"].to_numpy(float))
            abs_auc, abs_lo, abs_hi = bootstrap_auc_ci(y_bin, np.abs(sub["bag_corr"].to_numpy(float)))
            r_age_post = float(stats.pearsonr(sub["bag_corr"], sub["age"])[0])
            d, mu_diff, pooled_sd = cohens_d(
                sub.loc[sub["label"] == "abnormal", "bag_corr"].to_numpy(float),
                sub.loc[sub["label"] == "normal", "bag_corr"].to_numpy(float),
            )
            sd_norm = float(np.std(sub.loc[sub["label"] == "normal", "bag_corr"].to_numpy(float), ddof=1))

            key = f"{fam}__{est_name}"
            test_subject_scores[key] = sub.set_index("subject_id")["bag_corr"]
            test_record_preds[key] = tmp
            trained_models[key] = (pipe, cols, bparams, val_mae)

            rows.append({
                "dataset_tag": tag,
                "family": fam,
                "estimator": est_name,
                "n_features": len(cols),
                "val_normal_mae": round(val_mae, 4),
                "val_normal_r2": round(val_r2, 4),
                "test_normal_mae": round(test_mae, 4),
                "test_normal_r2": round(test_r2, 4),
                "test_subj_neg_auc": round(neg_auc, 4),
                "test_subj_neg_ci_lo": round(neg_lo, 4),
                "test_subj_neg_ci_hi": round(neg_hi, 4),
                "test_subj_abs_auc": round(abs_auc, 4),
                "cohens_d": round(d, 4),
                "delta_mu_yr": round(mu_diff, 4),
                "pooled_sd_yr": round(pooled_sd, 4),
                "normal_sd_yr": round(sd_norm, 4),
                "post_corr_r_age": round(r_age_post, 4),
                "bias_slope": round(bparams["slope"], 4),
                "bias_intercept": round(bparams["intercept"], 4),
            })
            print(
                f"  [{tag}] {fam:15s} | {est_name:10s} | valMAE={val_mae:5.2f} testMAE={test_mae:5.2f} R2={test_r2:5.3f} "
                f"| negAUC={neg_auc:.3f} [{neg_lo:.3f},{neg_hi:.3f}] d={d:+.3f} (dmu={mu_diff:+.2f}, sdN={sd_norm:.2f})",
                flush=True,
            )

    res_df = pd.DataFrame(rows)
    if model_out_dir is not None:
        model_out_dir.mkdir(parents=True, exist_ok=True)
        for fam in families:
            fam_df = res_df[res_df["family"] == fam].sort_values("val_normal_mae")
            best_est = fam_df.iloc[0]["estimator"]
            pipe, cols, bparams, _ = trained_models[f"{fam}__{best_est}"]
            joblib.dump({"pipeline": pipe, "features": cols, "bias_params": bparams, "estimator": best_est}, model_out_dir / f"{tag}_{fam}_best.joblib")
    return res_df, test_subject_scores, test_record_preds, trained_models


def run_5fold_subject_cv(df: pd.DataFrame, families: list[str], estimators: list[str], n_jobs: int):
    # Subject-level stratified 5-fold CV across ALL 2,314 TUAB subjects (exclude mixed-label subjects for clean clinical AUC)
    sub_lbl = df.groupby("subject_id")["label"].nunique()
    pure_subs = sub_lbl[sub_lbl == 1].index
    df_pure = df[df["subject_id"].isin(pure_subs)].copy()
    sub_table = df_pure.groupby("subject_id", as_index=False).agg(label=("label", "first"), age=("age", "mean"))
    sub_table["y_bin"] = (sub_table["label"] == "abnormal").astype(int)
    # Stratify by label + age quartile
    age_q = pd.qcut(sub_table["age"], q=4, labels=False, duplicates="drop")
    strat_key = sub_table["y_bin"].astype(str) + "_" + age_q.astype(str)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    sub_to_fold = {}
    for fold, (_, te_idx) in enumerate(skf.split(sub_table, strat_key)):
        for sid in sub_table.iloc[te_idx]["subject_id"]:
            sub_to_fold[sid] = fold
    df_pure["cv_fold"] = df_pure["subject_id"].map(sub_to_fold)

    oof_rows = []
    oof_subject_scores = {}

    for fam in families:
        cols = get_feature_cols(df_pure, fam, CANONICAL_21)
        for est_name in estimators:
            oof_parts = []
            fold_maes = []
            fold_r2s = []
            for fold in range(5):
                tr_all = df_pure[df_pure["cv_fold"] != fold]
                te_fold = df_pure[df_pure["cv_fold"] == fold].copy()

                # Split normal train subjects 85/15 into inner-train and inner-val (strictly subject-level!)
                tr_norm_all = tr_all[tr_all["label"] == "normal"]
                norm_subs = np.sort(tr_norm_all["subject_id"].unique())
                rng = np.random.default_rng(RANDOM_STATE + fold)
                perm = rng.permutation(norm_subs)
                n_val = max(1, int(round(0.15 * len(perm))))
                val_subs = set(perm[:n_val])
                in_tr = tr_norm_all[~tr_norm_all["subject_id"].isin(val_subs)]
                in_va = tr_norm_all[tr_norm_all["subject_id"].isin(val_subs)]

                pipe = make_reg_pipeline(est_name, n_jobs=n_jobs)
                pipe.fit(in_tr[cols].to_numpy(float), in_tr["age"].to_numpy(float))

                va_pred = pipe.predict(in_va[cols].to_numpy(float))
                corr_fn, _ = fit_bias_corrector(in_va["age"].to_numpy(float), va_pred - in_va["age"].to_numpy(float), method="linear")

                te_pred = pipe.predict(te_fold[cols].to_numpy(float))
                te_bag = te_pred - te_fold["age"].to_numpy(float)
                te_fold["age_pred"] = te_pred
                te_fold["bag_raw"] = te_bag
                te_fold["bag_corr"] = te_bag - corr_fn(te_fold["age"].to_numpy(float))

                te_n = te_fold[te_fold["label"] == "normal"]
                fold_maes.append(mean_absolute_error(te_n["age"], te_n["age_pred"]))
                fold_r2s.append(r2_score(te_n["age"], te_n["age_pred"]))
                oof_parts.append(te_fold[["subject_id", "label", "age", "age_pred", "bag_raw", "bag_corr"]])

            oof_rec = pd.concat(oof_parts, ignore_index=True)
            oof_sub = oof_rec.groupby("subject_id", as_index=False).agg(
                label=("label", "first"), age=("age", "mean"),
                age_pred=("age_pred", "mean"), bag_raw=("bag_raw", "mean"), bag_corr=("bag_corr", "mean"),
            )
            y_bin = (oof_sub["label"] == "abnormal").astype(int).to_numpy()
            auc, lo, hi = bootstrap_auc_ci(y_bin, -oof_sub["bag_corr"].to_numpy(float))
            d, mu_diff, pooled_sd = cohens_d(
                oof_sub.loc[oof_sub["label"] == "abnormal", "bag_corr"].to_numpy(float),
                oof_sub.loc[oof_sub["label"] == "normal", "bag_corr"].to_numpy(float),
            )
            oof_norm = oof_rec[oof_rec["label"] == "normal"]
            key = f"{fam}__{est_name}"
            oof_subject_scores[key] = oof_sub.set_index("subject_id")[["label", "age", "bag_corr"]]
            oof_rows.append({
                "family": fam,
                "estimator": est_name,
                "n_subjects_oof": int(len(oof_sub)),
                "oof_normal_mae": round(float(mean_absolute_error(oof_norm["age"], oof_norm["age_pred"])), 4),
                "oof_normal_mae_fold_sd": round(float(np.std(fold_maes, ddof=1)), 4),
                "oof_normal_r2": round(float(r2_score(oof_norm["age"], oof_norm["age_pred"])), 4),
                "oof_subj_neg_auc": round(auc, 4),
                "oof_subj_neg_ci_lo": round(lo, 4),
                "oof_subj_neg_ci_hi": round(hi, 4),
                "oof_cohens_d": round(d, 4),
                "oof_delta_mu_yr": round(mu_diff, 4),
            })
            print(f"  [5-fold CV] {fam:15s} | {est_name:8s} | oofMAE={oof_rows[-1]['oof_normal_mae']:5.2f} | oofAUC={auc:.3f} [{lo:.3f},{hi:.3f}] (N={len(oof_sub)})", flush=True)

    return pd.DataFrame(oof_rows), oof_subject_scores


def run_nonlinear_bias_sensitivity(df: pd.DataFrame, trained_models: dict, raw_pred_csv: Path):
    va_norm = df[(df["analysis_split"] == "val") & (df["label"] == "normal")].reset_index(drop=True)
    te_all = df[df["analysis_split"] == "test"].reset_index(drop=True)
    raw_df = pd.read_csv(raw_pred_csv)

    models_to_check = [
        ("ap_per__rf", "m_ap_per (RF)"),
        ("ap_fixed__rf", "m_ap (RF)"),
        ("per__rf", "m_per (RF)"),
        ("bandpower__rf", "m_bandpower (RF)"),
        ("psd_bins__rf", "m_psd_bins (RF)"),
    ]
    rows = []
    for key, label in models_to_check:
        if key not in trained_models:
            continue
        pipe, cols, _, _ = trained_models[key]
        bag_va = pipe.predict(va_norm[cols].to_numpy(float)) - va_norm["age"].to_numpy(float)
        bag_te = pipe.predict(te_all[cols].to_numpy(float)) - te_all["age"].to_numpy(float)
        for method in ["linear", "quadratic", "spline", "lowess"]:
            fn, _ = fit_bias_corrector(va_norm["age"].to_numpy(float), bag_va, method=method)
            corr = bag_te - fn(te_all["age"].to_numpy(float))
            tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
            tmp["bag_corr"] = corr
            sub = aggregate_strict_subjects(tmp, ["bag_corr"])
            y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()
            auc, lo, hi = bootstrap_auc_ci(y_bin, -sub["bag_corr"].to_numpy(float))
            r_post = float(stats.pearsonr(sub["bag_corr"], sub["age"])[0])
            rows.append({
                "model": label, "bias_method": method,
                "test_subj_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "post_corr_r_age": round(r_post, 4),
            })

    # Also check raw CNN from baseline predictions
    va_r = raw_df[(raw_df["analysis_split"] == "val") & (raw_df["label"] == "normal")]
    te_r = raw_df[raw_df["analysis_split"] == "test"].copy()
    for method in ["linear", "quadratic", "spline", "lowess"]:
        fn, _ = fit_bias_corrector(va_r["age"].to_numpy(float), va_r["bag_m_raw"].to_numpy(float), method=method)
        te_r["bag_corr"] = te_r["bag_m_raw"].to_numpy(float) - fn(te_r["age"].to_numpy(float))
        sub = aggregate_strict_subjects(te_r, ["bag_corr"])
        y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()
        auc, lo, hi = bootstrap_auc_ci(y_bin, -sub["bag_corr"].to_numpy(float))
        r_post = float(stats.pearsonr(sub["bag_corr"], sub["age"])[0])
        rows.append({
            "model": "m_raw (Raw 1D-CNN)", "bias_method": method,
            "test_subj_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "post_corr_r_age": round(r_post, 4),
        })
    return pd.DataFrame(rows)


def run_supervised_and_anomaly_baselines(df: pd.DataFrame, families: list[str], n_jobs: int):
    tr_all = df[df["analysis_split"] == "train"].reset_index(drop=True)
    tr_norm = tr_all[tr_all["label"] == "normal"].reset_index(drop=True)
    te_all = df[df["analysis_split"] == "test"].reset_index(drop=True)
    y_tr_bin = (tr_all["label"] == "abnormal").astype(int).to_numpy()

    sup_rows = []
    anom_rows = []
    sup_scores = {}
    anom_scores = {}

    for fam in families:
        cols = get_feature_cols(df, fam, CANONICAL_21)
        X_tr_all = tr_all[cols].to_numpy(float)
        X_tr_norm = tr_norm[cols].to_numpy(float)
        X_te = te_all[cols].to_numpy(float)

        # --- Direct Supervised Classifiers ---
        for cname, clf in [
            ("logreg_l2", LogisticRegression(C=0.1, max_iter=2000, random_state=RANDOM_STATE)),
            ("rf_clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=4, max_features="sqrt", n_jobs=n_jobs, random_state=RANDOM_STATE)),
            ("xgb_clf", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, eval_metric="logloss", n_jobs=n_jobs, random_state=RANDOM_STATE, verbosity=0)),
        ]:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ])
            pipe.fit(X_tr_all, y_tr_bin)
            probs = pipe.predict_proba(X_te)[:, 1]
            tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
            tmp["score"] = probs
            sub = aggregate_strict_subjects(tmp, ["score"])
            y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()
            auc, lo, hi = bootstrap_auc_ci(y_bin, sub["score"].to_numpy(float))
            sup_scores[f"{fam}__{cname}"] = sub.set_index("subject_id")["score"]
            sup_rows.append({"family": fam, "classifier": cname, "n_features": len(cols), "test_subj_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
            print(f"  [Supervised] {fam:15s} | {cname:10s} | testAUC={auc:.3f} [{lo:.3f},{hi:.3f}]", flush=True)

        # --- Label-Free Normative Anomaly Detectors (fit strictly on train_normal) ---
        prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        Z_tr_n = prep.fit_transform(X_tr_norm)
        Z_te = prep.transform(X_te)

        # 1. Raw Mahalanobis (Ledoit-Wolf)
        lw = LedoitWolf().fit(Z_tr_n)
        m_dist = lw.mahalanobis(Z_te)

        # 2. Age-residualized Mahalanobis (regress out age linearly from each feature on train_normal!)
        a_tr = tr_norm["age"].to_numpy(float).reshape(-1, 1)
        a_te = te_all["age"].to_numpy(float).reshape(-1, 1)
        age_reg = Ridge(alpha=1.0).fit(a_tr, Z_tr_n)
        Z_tr_res = Z_tr_n - age_reg.predict(a_tr)
        Z_te_res = Z_te - age_reg.predict(a_te)
        lw_res = LedoitWolf().fit(Z_tr_res)
        m_dist_res = lw_res.mahalanobis(Z_te_res)

        # 3. Isolation Forest
        iso = IsolationForest(n_estimators=300, random_state=RANDOM_STATE, n_jobs=n_jobs).fit(Z_tr_n)
        iso_score = -iso.decision_function(Z_te)  # higher = more anomalous

        # 4. One-Class SVM
        ocsvm = OneClassSVM(kernel="rbf", nu=0.1).fit(Z_tr_n)
        oc_score = -ocsvm.decision_function(Z_te)

        # 5. PCA Reconstruction Error (90% variance)
        n_comp = min(20, Z_tr_n.shape[1] - 1)
        pca = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit(Z_tr_n)
        Z_rec = pca.inverse_transform(pca.transform(Z_te))
        pca_err = np.mean((Z_te - Z_rec) ** 2, axis=1)

        for aname, sc in [
            ("mahalanobis_lw", m_dist),
            ("mahalanobis_age_resid", m_dist_res),
            ("isolation_forest", iso_score),
            ("one_class_svm", oc_score),
            ("pca_recon_error", pca_err),
        ]:
            tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
            tmp["score"] = sc
            sub = aggregate_strict_subjects(tmp, ["score"])
            y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()
            auc, lo, hi = bootstrap_auc_ci(y_bin, sub["score"].to_numpy(float))
            anom_scores[f"{fam}__{aname}"] = sub.set_index("subject_id")["score"]
            anom_rows.append({"family": fam, "detector": aname, "n_features": len(cols), "test_subj_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
            print(f"  [Anomaly]    {fam:15s} | {aname:22s} | testAUC={auc:.3f} [{lo:.3f},{hi:.3f}]", flush=True)

    return pd.DataFrame(sup_rows), pd.DataFrame(anom_rows), sup_scores, anom_scores


def run_permutation_and_artifact_controls(df: pd.DataFrame, trained_models: dict, test_subject_scores: dict):
    """Evaluate feature-group permutation importance, post-hoc BAG ensembling,
    and artifact-proxy multivariable/stratified sensitivity."""
    va_norm = df[(df["analysis_split"] == "val") & (df["label"] == "normal")].reset_index(drop=True)
    te_all = df[df["analysis_split"] == "test"].reset_index(drop=True)
    te_norm = te_all[te_all["label"] == "normal"].reset_index(drop=True)

    pipe_comb, cols_comb, bparams_comb, _ = trained_models["ap_per__rf"]
    corr_fn_comb = lambda a: a * bparams_comb["slope"] + bparams_comb["intercept"]

    X_te = te_all[cols_comb].to_numpy(float)
    y_te = te_all["age"].to_numpy(float)
    base_pred = pipe_comb.predict(X_te)
    base_bag_corr = (base_pred - y_te) - corr_fn_comb(y_te)

    def eval_pred_vec(pred_vec):
        bc = (pred_vec - y_te) - corr_fn_comb(y_te)
        tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
        tmp["bc"] = bc
        sub = aggregate_strict_subjects(tmp, ["bc"])
        yb = (sub["label"] == "abnormal").astype(int).to_numpy()
        auc = float(roc_auc_score(yb, -sub["bc"].to_numpy(float)))
        d, dmu, psd = cohens_d(sub.loc[sub["label"] == "abnormal", "bc"].to_numpy(float), sub.loc[sub["label"] == "normal", "bc"].to_numpy(float))
        sd_n = float(np.std(sub.loc[sub["label"] == "normal", "bc"].to_numpy(float), ddof=1))
        mae_n = float(mean_absolute_error(te_norm["age"].to_numpy(float), pred_vec[te_all["label"] == "normal"]))
        return {"auc": auc, "d": d, "delta_mu": dmu, "pooled_sd": psd, "normal_sd": sd_n, "normal_mae": mae_n}

    base_stats = eval_pred_vec(base_pred)

    # Joint-block permutation: (1) all aperiodic (42), (2) ALL periodic together (315!), (3) each band individually
    groups = {
        "aperiodic_all": [i for i, c in enumerate(cols_comb) if c.endswith(("_aperiodic_offset_mean", "_aperiodic_exponent_mean"))],
        "periodic_ALL_315": [i for i, c in enumerate(cols_comb) if not c.endswith(("_aperiodic_offset_mean", "_aperiodic_exponent_mean"))],
    }
    for b in ["delta", "theta", "alpha", "beta", "gamma"]:
        groups[f"band_{b}"] = [i for i, c in enumerate(cols_comb) if f"_{b}_" in c]

    rng = np.random.default_rng(RANDOM_STATE)
    perm_rows = []
    for gname, gidx in groups.items():
        aucs, ds, dmus, sdns, maes = [], [], [], [], []
        for _ in range(100):
            Xp = X_te.copy()
            p_order = rng.permutation(len(Xp))
            Xp[:, gidx] = Xp[p_order][:, gidx]
            st = eval_pred_vec(pipe_comb.predict(Xp))
            aucs.append(st["auc"])
            ds.append(st["d"])
            dmus.append(st["delta_mu"])
            sdns.append(st["normal_sd"])
            maes.append(st["normal_mae"])
        perm_rows.append({
            "group": gname, "n_features": len(gidx),
            "base_auc": round(base_stats["auc"], 4),
            "perm_auc_mean": round(float(np.mean(aucs)), 4),
            "auc_drop_mean": round(float(base_stats["auc"] - np.mean(aucs)), 4),
            "auc_drop_ci_lo": round(float(base_stats["auc"] - np.percentile(aucs, 97.5)), 4),
            "auc_drop_ci_hi": round(float(base_stats["auc"] - np.percentile(aucs, 2.5)), 4),
            "base_delta_mu": round(base_stats["delta_mu"], 3),
            "perm_delta_mu_mean": round(float(np.mean(dmus)), 3),
            "base_normal_sd": round(base_stats["normal_sd"], 3),
            "perm_normal_sd_mean": round(float(np.mean(sdns)), 3),
            "mae_increase_mean": round(float(np.mean(maes) - base_stats["normal_mae"]), 3),
        })

    # Also test post-hoc linear ensemble of standalone BAG_ap + BAG_per vs joint m_ap+per
    s_ap = test_subject_scores["ap_fixed__rf"]
    s_per = test_subject_scores["per__rf"]
    s_comb = test_subject_scores["ap_per__rf"]
    common_ids = s_comb.index
    sub_meta = aggregate_strict_subjects(te_all, ["art_clip_frac", "art_emg_gamma_ratio", "art_eog_fp_delta_ratio", "art_high_mid_ratio"]).set_index("subject_id").loc[common_ids]
    y_bin = (sub_meta["label"] == "abnormal").astype(int).to_numpy()

    ens_rows = []
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        blended = w * s_ap.loc[common_ids].to_numpy(float) + (1.0 - w) * s_per.loc[common_ids].to_numpy(float)
        auc, lo, hi = bootstrap_auc_ci(y_bin, -blended)
        d, dmu, psd = cohens_d(blended[y_bin == 1], blended[y_bin == 0])
        ens_rows.append({"weight_ap": w, "test_subj_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "cohens_d": round(d, 4), "delta_mu": round(dmu, 3), "normal_sd": round(float(np.std(blended[y_bin == 0], ddof=1)), 3)})

    # Artifact-proxy logistic regression adjustment (Tröndle & Langer 2026)
    art_cols = ["art_clip_frac", "art_emg_gamma_ratio", "art_eog_fp_delta_ratio", "art_high_mid_ratio"]
    X_art = pd.DataFrame({
        "neg_bag_z": (-s_comb.loc[common_ids].to_numpy(float) - np.mean(-s_comb.loc[common_ids])) / np.std(-s_comb.loc[common_ids]),
        "age_z": (sub_meta["age"].to_numpy(float) - sub_meta["age"].mean()) / sub_meta["age"].std(),
        "sex_m": (sub_meta["sex"] == "M").astype(float).to_numpy(),
    })
    for ac in art_cols:
        v = sub_meta[ac].to_numpy(float)
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        X_art[ac + "_z"] = (v - np.mean(v)) / max(np.std(v), 1e-8)

    # Fit unpenalized logistic via scipy / statsmodels-free IRLS (Newton-Raphson) for exact Wald p-values
    def fit_logistic_wald(X_df, y):
        X = np.column_stack([np.ones(len(X_df)), X_df.to_numpy(float)])
        beta = np.zeros(X.shape[1])
        for _ in range(30):
            eta = np.clip(X @ beta, -20, 20)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = np.maximum(p * (1.0 - p), 1e-8)
            H = X.T @ (w[:, None] * X) + 1e-6 * np.eye(X.shape[1])
            g = X.T @ (y - p)
            step = np.linalg.solve(H, g)
            beta += step
            if np.max(np.abs(step)) < 1e-7:
                break
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
        z = beta / se
        pv = 2.0 * stats.norm.sf(np.abs(z))
        names = ["intercept"] + list(X_df.columns)
        return [
            {"term": n, "coef": round(float(b), 4), "or": round(float(math.exp(b)), 4), "se": round(float(s), 4), "z": round(float(zv), 3), "p": float(pvi)}
            for n, b, s, zv, pvi in zip(names, beta, se, z, pv)
        ]

    art_logreg_base = fit_logistic_wald(X_art[["neg_bag_z", "age_z", "sex_m"]], y_bin)
    art_logreg_full = fit_logistic_wald(X_art, y_bin)

    # Low vs High EMG & EOG median-split clinical AUC
    art_strat = []
    for ac in ["art_emg_gamma_ratio", "art_eog_fp_delta_ratio", "art_clip_frac"]:
        vals = sub_meta[ac].to_numpy(float)
        med = float(np.nanmedian(vals))
        for grp_name, mask in [("low_half", vals <= med), ("high_half", vals > med)]:
            if mask.sum() >= 30 and y_bin[mask].min() != y_bin[mask].max():
                auc, lo, hi = bootstrap_auc_ci(y_bin[mask], -s_comb.loc[common_ids].to_numpy(float)[mask])
                art_strat.append({"artifact_proxy": ac, "stratum": grp_name, "n_subj": int(mask.sum()), "neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})

    return pd.DataFrame(perm_rows), pd.DataFrame(ens_rows), {"base_age_sex": art_logreg_base, "full_with_artifacts": art_logreg_full, "stratified": art_strat}


def train_and_save_harmonized_models(df: pd.DataFrame, model_dir: Path, n_jobs: int):
    """Train 19-ch (TDBRAIN transfer) and 18-ch (LEMON transfer) TUAB normative models + validation-fitted bias params."""
    tr_norm = df[(df["analysis_split"] == "train") & (df["label"] == "normal")].reset_index(drop=True)
    va_norm = df[(df["analysis_split"] == "val") & (df["label"] == "normal")].reset_index(drop=True)
    te_norm = df[(df["analysis_split"] == "test") & (df["label"] == "normal")].reset_index(drop=True)
    te_all = df[df["analysis_split"] == "test"].reset_index(drop=True)

    rows = []
    for ch_tag, ch_list in [("19ch", STD_19), ("18ch", STD_18)]:
        for fam in ["ap_fixed", "per", "ap_per", "bandpower", "psd_bins"]:
            cols = get_feature_cols(df, fam, ch_list)
            for est_name in ["rf", "xgb", "ridge"]:
                pipe = make_reg_pipeline(est_name, n_jobs=n_jobs)
                pipe.fit(tr_norm[cols].to_numpy(float), tr_norm["age"].to_numpy(float))
                va_pred = pipe.predict(va_norm[cols].to_numpy(float))
                te_n_pred = pipe.predict(te_norm[cols].to_numpy(float))
                te_all_pred = pipe.predict(te_all[cols].to_numpy(float))
                corr_fn, bparams = fit_bias_corrector(va_norm["age"].to_numpy(float), va_pred - va_norm["age"].to_numpy(float), "linear")
                tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
                tmp["bag_corr"] = (te_all_pred - te_all["age"].to_numpy(float)) - corr_fn(te_all["age"].to_numpy(float))
                sub = aggregate_strict_subjects(tmp, ["bag_corr"])
                yb = (sub["label"] == "abnormal").astype(int).to_numpy()
                auc = float(roc_auc_score(yb, -sub["bag_corr"].to_numpy(float)))
                val_mae = float(mean_absolute_error(va_norm["age"], va_pred))
                test_mae = float(mean_absolute_error(te_norm["age"], te_n_pred))
                rows.append({"ch_set": ch_tag, "family": fam, "estimator": est_name, "val_mae": round(val_mae, 4), "test_mae": round(test_mae, 4), "test_auc": round(auc, 4)})
                if est_name == "rf":
                    joblib.dump(
                        {"pipeline": pipe, "features": cols, "bias_params": bparams, "channels": ch_list, "estimator": est_name},
                        model_dir / f"tuab_{ch_tag}_{fam}_rf.joblib",
                    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuab60", type=Path, default=(FEATURES_DIR / "tuab_aligned60s_wide.csv"))
    parser.add_argument("--tuab120", type=Path, default=TUAB_ORIG120_CSV)
    parser.add_argument("--raw-cnn-pred", type=Path, default=(RESULTS_DIR / "raw_cnn_predictions.csv"))
    parser.add_argument("--out-dir", type=Path, default=(RESULTS_DIR / "tuab_tabular"))
    parser.add_argument("--model-dir", type=Path, default=(MODELS_DIR / "tuab_tabular"))
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    df60 = pd.read_csv(args.tuab60)
    print(f"[TUAB-Tabular] Loaded TUAB aligned 60s: {df60.shape}", flush=True)

    # 1. 2x2 Factorial on aligned 60s
    fams60 = ["ap_fixed", "ap_knee", "per", "ap_per", "ap_knee_per", "bandpower", "psd_bins", "ap_per_plus_bp"]
    ests = ["ridge", "elasticnet", "rf", "xgb", "mlp"]
    print("\n=== 1. 2x2 FACTORIAL ON ALIGNED 60s TUAB ===", flush=True)
    res60, scores60, _, trained60 = run_2x2_suite(df60, "tuab60s", fams60, ests, args.n_jobs, args.model_dir)
    res60.to_csv(args.out_dir / "tuab_2x2_aligned60s.csv", index=False)

    # Also run 120s baseline features with all 5 estimators for exact window-length comparison
    if args.tuab120.exists():
        df120 = pd.read_csv(args.tuab120)
        print("\n=== 1b. 120s WINDOW-LENGTH SENSITIVITY ===", flush=True)
        res120, scores120, _, _ = run_2x2_suite(df120, "tuab120s", ["ap_fixed", "per", "ap_per"], ests, args.n_jobs, None)
        res120.to_csv(args.out_dir / "tuab_2x2_orig120s.csv", index=False)

    # 2. Paired DeLong tests on official test split (including baseline m_raw!)
    print("\n=== 2. PAIRED DELONG TESTS ON OFFICIAL TEST SPLIT (n=251) ===", flush=True)
    raw_df = pd.read_csv(args.raw_cnn_pred)
    va_r = raw_df[(raw_df["analysis_split"] == "val") & (raw_df["label"] == "normal")]
    te_r = raw_df[raw_df["analysis_split"] == "test"].copy()
    fn_r, _ = fit_bias_corrector(va_r["age"].to_numpy(float), va_r["bag_m_raw"].to_numpy(float), "linear")
    te_r["bag_corr"] = te_r["bag_m_raw"].to_numpy(float) - fn_r(te_r["age"].to_numpy(float))
    sub_r = aggregate_strict_subjects(te_r, ["bag_corr"]).set_index("subject_id")
    scores60["m_raw__spmb_cnn"] = sub_r["bag_corr"]

    te_sub_meta = aggregate_strict_subjects(df60[df60["analysis_split"] == "test"], ["age"]).set_index("subject_id")
    common_ids = te_sub_meta.index.intersection(sub_r.index)
    y_test_bin = (te_sub_meta.loc[common_ids, "label"] == "abnormal").astype(int).to_numpy()

    pairs = [
        ("ap_per__rf", "m_raw__spmb_cnn"),
        ("ap_per__rf", "ap_fixed__rf"),
        ("ap_per__rf", "per__rf"),
        ("ap_per__rf", "bandpower__rf"),
        ("ap_per__rf", "psd_bins__rf"),
        ("ap_fixed__rf", "per__rf"),
        ("ap_fixed__rf", "m_raw__spmb_cnn"),
        ("bandpower__rf", "m_raw__spmb_cnn"),
        ("ap_per__xgb", "m_raw__spmb_cnn"),
        ("ap_per__ridge", "m_raw__spmb_cnn"),
        ("ap_per__mlp", "m_raw__spmb_cnn"),
        ("ap_per__rf", "ap_knee_per__rf"),
    ]
    delong_rows = []
    for ma, mb in pairs:
        sa = -scores60[ma].loc[common_ids].to_numpy(float)
        sb = -scores60[mb].loc[common_ids].to_numpy(float)
        dl = delong_paired_test(y_test_bin, sa, sb)
        bt = bootstrap_delta_auc_ci(y_test_bin, sa, sb)
        delong_rows.append({
            "model_a": ma, "model_b": mb,
            "auc_a": round(dl["auc_a"], 4), "auc_b": round(dl["auc_b"], 4),
            "delta_auc": round(dl["delta_auc"], 4),
            "boot_ci_lo": round(bt["ci_lo"], 4), "boot_ci_hi": round(bt["ci_hi"], 4),
            "delong_z": round(dl["z"], 3), "delong_p": dl["p"], "boot_p": bt["p_boot"],
        })
    p_adj = holm_bonferroni([r["delong_p"] for r in delong_rows])
    for r, pa in zip(delong_rows, p_adj):
        r["delong_p_holm"] = pa
    dl_df = pd.DataFrame(delong_rows)
    dl_df.to_csv(args.out_dir / "tuab_delong_official_test.csv", index=False)
    print(dl_df[["model_a", "model_b", "auc_a", "auc_b", "delta_auc", "delong_p", "delong_p_holm"]].to_string(index=False), flush=True)

    # 3. 5-Fold Subject-Level CV across all 2,314 TUAB subjects
    print("\n=== 3. 5-FOLD SUBJECT-LEVEL CV (ALL TUAB SUBJECTS) ===", flush=True)
    cv_fams = ["ap_fixed", "ap_knee", "per", "ap_per", "bandpower", "psd_bins"]
    cv_df, oof_scores = run_5fold_subject_cv(df60, cv_fams, ["rf", "xgb", "ridge"], args.n_jobs)
    cv_df.to_csv(args.out_dir / "tuab_5fold_subject_cv.csv", index=False)

    # Paired DeLong on 5-fold OOF (N ~ 2,265 subjects!)
    oof_ids = oof_scores["ap_per__rf"].index
    y_oof = (oof_scores["ap_per__rf"].loc[oof_ids, "label"] == "abnormal").astype(int).to_numpy()
    oof_pairs = [
        ("ap_per__rf", "ap_fixed__rf"),
        ("ap_per__rf", "per__rf"),
        ("ap_per__rf", "bandpower__rf"),
        ("ap_per__rf", "psd_bins__rf"),
        ("ap_fixed__rf", "per__rf"),
        ("ap_per__xgb", "bandpower__xgb"),
        ("ap_per__rf", "ap_per__xgb"),
    ]
    oof_dl = []
    for ma, mb in oof_pairs:
        sa = -oof_scores[ma].loc[oof_ids, "bag_corr"].to_numpy(float)
        sb = -oof_scores[mb].loc[oof_ids, "bag_corr"].to_numpy(float)
        dl = delong_paired_test(y_oof, sa, sb)
        oof_dl.append({"model_a": ma, "model_b": mb, "n_subj": len(oof_ids), "auc_a": round(dl["auc_a"], 4), "auc_b": round(dl["auc_b"], 4), "delta_auc": round(dl["delta_auc"], 4), "delong_z": round(dl["z"], 3), "delong_p": dl["p"]})
    for r, pa in zip(oof_dl, holm_bonferroni([x["delong_p"] for x in oof_dl])):
        r["delong_p_holm"] = pa
    pd.DataFrame(oof_dl).to_csv(args.out_dir / "tuab_delong_5fold_oof.csv", index=False)
    print("\n5-Fold OOF DeLong:\n", pd.DataFrame(oof_dl).to_string(index=False), flush=True)

    # 4. Nonlinear age-bias correction sensitivity
    print("\n=== 4. NONLINEAR AGE-BIAS CORRECTION SENSITIVITY ===", flush=True)
    nl_df = run_nonlinear_bias_sensitivity(df60, trained60, args.raw_cnn_pred)
    nl_df.to_csv(args.out_dir / "tuab_nonlinear_bias_sensitivity.csv", index=False)
    print(nl_df.to_string(index=False), flush=True)

    # 5. Direct Supervised & Label-Free Normative Anomaly Baselines
    print("\n=== 5. SUPERVISED & NORMATIVE ANOMALY BASELINES ===", flush=True)
    sup_df, anom_df, _, _ = run_supervised_and_anomaly_baselines(df60, ["ap_fixed", "per", "ap_per", "bandpower", "psd_bins"], args.n_jobs)
    sup_df.to_csv(args.out_dir / "tuab_supervised_baselines.csv", index=False)
    anom_df.to_csv(args.out_dir / "tuab_normative_anomaly_baselines.csv", index=False)


    print("\n=== 6. FEATURE-GROUP PERMUTATION & ARTIFACT SENSITIVITY ===", flush=True)
    perm_df, ens_df, art_res = run_permutation_and_artifact_controls(df60, trained60, scores60)
    perm_df.to_csv(args.out_dir / "tuab_joint_permutation.csv", index=False)
    ens_df.to_csv(args.out_dir / "tuab_bag_ensemble.csv", index=False)
    (args.out_dir / "tuab_artifact_sensitivity.json").write_text(json.dumps(art_res, indent=2) + "\n")
    print("Joint Permutation Importance:\n", perm_df.to_string(index=False), flush=True)
    print("\nPost-Hoc BAG Ensemble:\n", ens_df.to_string(index=False), flush=True)

    # 7. Harmonized 19-ch and 18-ch models for external transfer
    print("\n=== 7. HARMONIZED 19-CH & 18-CH TUAB MODELS FOR TRANSFER ===", flush=True)
    harm_df = train_and_save_harmonized_models(df60, args.model_dir, args.n_jobs)
    harm_df.to_csv(args.out_dir / "tuab_harmonized_transfer_models.csv", index=False)
    print(harm_df.to_string(index=False), flush=True)

    summary = {"elapsed_sec": round(time.time() - t0, 2), "out_dir": str(args.out_dir)}
    (args.out_dir / "tuab_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[TUAB-Tabular] ALL DONE in {summary['elapsed_sec']/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
