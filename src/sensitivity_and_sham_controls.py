"""Class-specific knee identifiability, unified 5-fold sensitivity, direct spectral baselines, symmetric TDBRAIN matched checks, and sham-controlled 1/f whitening."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from scipy.signal import welch
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from config import TUAB_RAW_CACHE_DIR, WORKSPACE_DIR
from src.ablation_and_epoch_alignment import exact_sex_age_match
from src.external_cohort_validation import normalize_subtype
from src.raw_eeg_deep_models import SEEDS, build_model, whiten_aperiodic_segment
from src.tuab_spectral_models import (
    CANONICAL_21,
    RANDOM_STATE,
    STD_19,
    aggregate_strict_subjects,
    bootstrap_auc_ci,
    delong_paired_test,
    fit_bias_corrector,
    get_feature_cols,
    make_reg_pipeline,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_no_indicator_pipeline(est_name: str, n_jobs: int = 6) -> Pipeline:
    """Build regression pipeline without binary missingness indicators (add_indicator=False)."""
    if est_name == "ridge":
        est = RidgeCV(alphas=np.logspace(-2, 4, 25))
    elif est_name == "rf":
        est = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
        )
    else:
        raise ValueError(f"Unsupported estimator for no-indicator sensitivity: {est_name}")
    return Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=False)),
        ("sc", StandardScaler()),
        ("reg", est),
    ])


def pair_bootstrap_auc_ci(case_vals: np.ndarray, ctrl_vals: np.ndarray, n_boot: int = 2000, seed: int = 20260613):
    """Bootstrap 95% CI resampling matched pairs with replacement."""
    n = len(case_vals)
    y = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    s = np.concatenate([case_vals, ctrl_vals])
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sb = np.concatenate([case_vals[idx], ctrl_vals[idx]])
        boots[b] = roc_auc_score(y, sb)
    return auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_delta_auc_ci(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, n_boot: int = 2000, seed: int = 20260613):
    """Stratified subject-level paired bootstrap 95% CI for AUC(a) - AUC(b)."""
    auc_a = float(roc_auc_score(y_true, score_a))
    auc_b = float(roc_auc_score(y_true, score_b))
    diff = auc_a - auc_b
    rng = np.random.default_rng(seed)
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ip = rng.choice(pos, size=len(pos), replace=True)
        in_ = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([ip, in_])
        boots[b] = roc_auc_score(y_true[idx], score_a[idx]) - roc_auc_score(y_true[idx], score_b[idx])
    return auc_a, auc_b, diff, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run_knee_identifiability_and_unified_5fold(df: pd.DataFrame, out_dir: Path, n_jobs: int = 6):
    """Quantify class-specific knee identifiability and run unified age+label-stratified 5-fold sensitivity checks."""
    kf_cols = [f"{ch}_knee_freq_mean" for ch in CANONICAL_21]
    kr2_cols = [f"{ch}_knee_r_squared_mean" for ch in CANONICAL_21]
    fr2_cols = [f"{ch}_fit_r_squared_mean" for ch in CANONICAL_21]

    def knee_stats(sub_df: pd.DataFrame) -> dict:
        kf = sub_df[kf_cols].to_numpy(float)
        kr2 = sub_df[kr2_cols].to_numpy(float)
        fr2 = sub_df[fr2_cols].to_numpy(float)
        fin = np.isfinite(kf)
        in_r = fin & (kf >= 1.0) & (kf <= 45.0)
        lt1 = fin & (kf < 1.0)
        gt45 = fin & (kf > 45.0)
        r85 = in_r & np.isfinite(kr2) & (kr2 >= 0.85)
        r90 = in_r & np.isfinite(kr2) & (kr2 >= 0.90)
        n_fin = max(int(fin.sum()), 1)
        return {
            "n_records": int(len(sub_df)),
            "n_rec_ch": int(kf.size),
            "pct_finite_of_all": round(100.0 * float(fin.mean()), 2),
            "pct_nan_of_all": round(100.0 * float((~fin).mean()), 2),
            "pct_in_1_45_of_all": round(100.0 * float(in_r.mean()), 2),
            "pct_below_1_of_all": round(100.0 * float(lt1.mean()), 2),
            "pct_above_45_of_all": round(100.0 * float(gt45.mean()), 2),
            "pct_in_1_45_of_finite": round(100.0 * float(in_r.sum() / n_fin), 2),
            "pct_below_1_of_finite": round(100.0 * float(lt1.sum() / n_fin), 2),
            "pct_above_45_of_finite": round(100.0 * float(gt45.sum() / n_fin), 2),
            "pct_inrange_r2ge085_of_all": round(100.0 * float(r85.mean()), 2),
            "pct_inrange_r2ge090_of_all": round(100.0 * float(r90.mean()), 2),
            "fixed_r2_mean_sd": [round(float(np.nanmean(fr2)), 4), round(float(np.nanstd(fr2)), 4)],
            "knee_r2_mean_sd": [round(float(np.nanmean(kr2)), 4), round(float(np.nanstd(kr2)), 4)],
            "median_fk_hz": round(float(np.median(kf[fin])), 3),
        }

    knee_summary = {
        "all": knee_stats(df),
        "normal": knee_stats(df[df["label"] == "normal"]),
        "abnormal": knee_stats(df[df["label"] == "abnormal"]),
    }

    sub_lbl = df.groupby("subject_id")["label"].nunique()
    pure_subs = sub_lbl[sub_lbl == 1].index
    df_pure = df[df["subject_id"].isin(pure_subs)].copy()
    sub_table = df_pure.groupby("subject_id", as_index=False).agg(label=("label", "first"), age=("age", "mean"))
    sub_table["y_bin"] = (sub_table["label"] == "abnormal").astype(int)
    age_q = pd.qcut(sub_table["age"], q=4, labels=False, duplicates="drop")
    strat_key = sub_table["y_bin"].astype(str) + "_" + age_q.astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    sub_to_fold = {}
    for fold, (_, te_idx) in enumerate(skf.split(sub_table, strat_key)):
        for sid in sub_table.iloc[te_idx]["subject_id"]:
            sub_to_fold[sid] = fold
    df_pure["cv_fold"] = df_pure["subject_id"].map(sub_to_fold)

    def make_masked_df(r2_min: float | None = None, in_range_only: bool = True):
        d2 = df_pure.copy()
        valid_total, all_total = 0, 0
        for ch in CANONICAL_21:
            kfc, kpc, kr2c = f"{ch}_knee_freq_mean", f"{ch}_knee_param_mean", f"{ch}_knee_r_squared_mean"
            mask_bad = np.zeros(len(d2), dtype=bool)
            if in_range_only:
                v = d2[kfc].to_numpy(float)
                mask_bad |= (~np.isfinite(v)) | (v < 1.0) | (v > 45.0)
            if r2_min is not None:
                r2v = d2[kr2c].to_numpy(float)
                mask_bad |= (~np.isfinite(r2v)) | (r2v < r2_min)
            d2.loc[mask_bad, [kfc, kpc]] = np.nan
            valid_total += int((~mask_bad).sum())
            all_total += len(d2)
        n_sub_valid = int(d2.loc[d2[kf_cols].notna().any(axis=1), "subject_id"].nunique())
        return d2, round(100.0 * valid_total / all_total, 2), n_sub_valid

    df_miss = df_pure.copy()
    miss_cols = []
    for ch in CANONICAL_21:
        mc = f"{ch}_knee_is_nan"
        df_miss[mc] = (~np.isfinite(df_miss[f"{ch}_knee_freq_mean"].to_numpy(float))).astype(float)
        miss_cols.append(mc)

    def eval_5fold(df_in: pd.DataFrame, cols: list[str], est_name: str, add_indicator: bool = True):
        parts, fold_aucs, fold_maes = [], [], []
        for fold in range(5):
            tr_all = df_in[df_in["cv_fold"] != fold]
            te_fold = df_in[df_in["cv_fold"] == fold].copy()
            tr_n = tr_all[tr_all["label"] == "normal"]
            nsubs = np.sort(tr_n["subject_id"].unique())
            perm = np.random.default_rng(RANDOM_STATE + fold).permutation(nsubs)
            vsubs = set(perm[: max(1, int(round(0.15 * len(perm))))])
            in_tr = tr_n[~tr_n["subject_id"].isin(vsubs)]
            in_va = tr_n[tr_n["subject_id"].isin(vsubs)]
            pipe = make_reg_pipeline(est_name, n_jobs=n_jobs) if add_indicator else make_no_indicator_pipeline(est_name, n_jobs=n_jobs)
            pipe.fit(in_tr[cols].to_numpy(float), in_tr["age"].to_numpy(float))
            va_bag = pipe.predict(in_va[cols].to_numpy(float)) - in_va["age"].to_numpy(float)
            fn, _ = fit_bias_corrector(in_va["age"].to_numpy(float), va_bag, "linear")
            te_pred = pipe.predict(te_fold[cols].to_numpy(float))
            te_fold["age_pred"] = te_pred
            te_fold["bag_corr"] = (te_pred - te_fold["age"].to_numpy(float)) - fn(te_fold["age"].to_numpy(float))
            parts.append(te_fold[["subject_id", "label", "age", "age_pred", "bag_corr"]])
            sub_f = te_fold.groupby("subject_id", as_index=False).agg(
                label=("label", "first"), age=("age", "mean"), age_pred=("age_pred", "mean"), bag_corr=("bag_corr", "mean")
            )
            yf = (sub_f["label"] == "abnormal").astype(int).to_numpy()
            fold_aucs.append(float(roc_auc_score(yf, -sub_f["bag_corr"].to_numpy(float))))
            nm = (sub_f["label"] == "normal").to_numpy()
            fold_maes.append(float(mean_absolute_error(sub_f["age"].to_numpy(float)[nm], sub_f["age_pred"].to_numpy(float)[nm])))

        oof_rec = pd.concat(parts, ignore_index=True)
        oof_sub = oof_rec.groupby("subject_id", as_index=False).agg(label=("label", "first"), age=("age", "mean"), bag_corr=("bag_corr", "mean"))
        yb = (oof_sub["label"] == "abnormal").astype(int).to_numpy()
        auc, lo, hi = bootstrap_auc_ci(yb, -oof_sub["bag_corr"].to_numpy(float), n_boot=2000)
        return {
            "oof_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "fold_auc_mean": round(float(np.mean(fold_aucs)), 4),
            "fold_auc_sd": round(float(np.std(fold_aucs, ddof=1)), 4),
            "fold_mae_mean": round(float(np.mean(fold_maes)), 2),
        }

    d_in, pct_in, nsub_in = make_masked_df(None, True)
    d_85, pct_85, nsub_85 = make_masked_df(0.85, True)
    d_90, pct_90, nsub_90 = make_masked_df(0.90, True)
    sub_vfrac = d_85.assign(vf=d_85[kf_cols].notna().mean(axis=1)).groupby("subject_id")["vf"].mean()
    keep_subs = set(sub_vfrac[sub_vfrac >= 0.50].index)
    d_85_strict = d_85[d_85["subject_id"].isin(keep_subs)].copy()

    knee_cols = get_feature_cols(df_pure, "ap_knee")
    knee_no_off = [c for c in knee_cols if not c.endswith("_knee_offset_mean")]
    fk_cols = [f"{ch}_knee_freq_mean" for ch in CANONICAL_21]

    rows = []
    for name, d_use, cols, est, pct_v, n_sub in [
        ("ap_knee__ridge_all", df_pure, knee_cols, "ridge", knee_summary["all"]["pct_finite_of_all"], 2260),
        ("ap_knee__ridge_inrange_1_45", d_in, knee_cols, "ridge", pct_in, nsub_in),
        ("ap_knee__ridge_inrange_r2ge085", d_85, knee_cols, "ridge", pct_85, nsub_85),
        ("ap_knee__ridge_inrange_r2ge090", d_90, knee_cols, "ridge", pct_90, nsub_90),
        ("ap_knee__ridge_strict_ge50pct_valid", d_85_strict, knee_cols, "ridge", pct_85, len(keep_subs)),
        ("knee_fk_only__ridge_all", df_pure, fk_cols, "ridge", knee_summary["all"]["pct_finite_of_all"], 2260),
        ("knee_fk_only__ridge_inrange_1_45", d_in, fk_cols, "ridge", pct_in, nsub_in),
        ("knee_fk_only__ridge_inrange_r2ge085", d_85, fk_cols, "ridge", pct_85, nsub_85),
        ("ap_knee_no_offset__ridge", df_pure, knee_no_off, "ridge", knee_summary["all"]["pct_finite_of_all"], 2260),
        ("knee_missingness_indicators_only__ridge", df_miss, miss_cols, "ridge", 100.0, 2260),
        ("ap_per__rf", df_pure, get_feature_cols(df_pure, "ap_per"), "rf", 100.0, 2260),
        ("ap_per_no_offset__rf", df_pure, [c for c in get_feature_cols(df_pure, "ap_per") if not c.endswith("_aperiodic_offset_mean")], "rf", 100.0, 2260),
        ("ap_fixed__rf", df_pure, get_feature_cols(df_pure, "ap_fixed"), "rf", 100.0, 2260),
        ("bandpower__rf", df_pure, get_feature_cols(df_pure, "bandpower"), "rf", 100.0, 2260),
        ("psd_bins__ridge", df_pure, get_feature_cols(df_pure, "psd_bins"), "ridge", 100.0, 2260),
    ]:
        r = eval_5fold(d_use, cols, est)
        r.update({"model": name, "pct_valid_ch": pct_v, "n_subj_with_valid": n_sub})
        rows.append(r)

    (out_dir / "class_knee_identifiability.json").write_text(json.dumps(knee_summary, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(out_dir / "unified_5fold_sensitivity.csv", index=False)

    ap_per_cols = get_feature_cols(df_pure, "ap_per")
    ap_per_no_off = [c for c in ap_per_cols if not c.endswith("_aperiodic_offset_mean")]
    tr_n_off = df[(df["analysis_split"] == "train") & (df["label"] == "normal")].copy()
    va_n_off = df[(df["analysis_split"] == "val") & (df["label"] == "normal")].copy()
    te_off = df[df["analysis_split"] == "test"].copy()

    def eval_test_noind(cols: list[str], est_name: str):
        pipe = make_no_indicator_pipeline(est_name, n_jobs=n_jobs).fit(tr_n_off[cols].to_numpy(float), tr_n_off["age"].to_numpy(float))
        bfn, _ = fit_bias_corrector(va_n_off["age"].to_numpy(float), pipe.predict(va_n_off[cols].to_numpy(float)) - va_n_off["age"].to_numpy(float), "linear")
        tp = pipe.predict(te_off[cols].to_numpy(float))
        tt = te_off[["subject_id", "label", "age", "sex"]].copy()
        tt["bag"] = (tp - te_off["age"].to_numpy(float)) - bfn(te_off["age"].to_numpy(float))
        sub = aggregate_strict_subjects(tt, ["bag"]).sort_values("subject_id")
        yb = (sub["label"] == "abnormal").astype(int).to_numpy()
        auc, lo, hi = bootstrap_auc_ci(yb, -sub["bag"].to_numpy(float), n_boot=2000)
        nm = (te_off["label"] == "normal").to_numpy()
        mae = float(mean_absolute_error(te_off["age"].to_numpy(float)[nm], tp[nm]))
        return round(mae, 2), round(auc, 4), round(lo, 4), round(hi, 4)

    noind_rows = []
    for name, d_use, cols, est, do_test in [
        ("ap_knee__ridge_all", df_pure, knee_cols, "ridge", True),
        ("ap_knee__ridge_inrange_1_45", d_in, knee_cols, "ridge", False),
        ("ap_knee__ridge_inrange_r2ge085", d_85, knee_cols, "ridge", False),
        ("ap_knee__ridge_strict_ge50pct_valid", d_85_strict, knee_cols, "ridge", False),
        ("knee_fk_only__ridge_all", df_pure, fk_cols, "ridge", True),
        ("knee_fk_only__ridge_inrange_r2ge085", d_85, fk_cols, "ridge", False),
        ("ap_knee_no_offset__ridge", df_pure, knee_no_off, "ridge", True),
        ("ap_per__rf", df_pure, ap_per_cols, "rf", True),
        ("ap_per_no_offset__rf", df_pure, ap_per_no_off, "rf", True),
    ]:
        r = eval_5fold(d_use, cols, est, add_indicator=False)
        r.update({"model": name, "n_features_exact": len(cols)})
        if do_test:
            t_mae, t_auc, t_lo, t_hi = eval_test_noind(cols, est)
            r.update({"test_mae_noind": t_mae, "test_auc_noind": t_auc, "test_lo": t_lo, "test_hi": t_hi})
        noind_rows.append(r)
    pd.DataFrame(noind_rows).to_csv(out_dir / "no_indicator_sensitivity.csv", index=False)


def run_direct_baselines_and_matched_demographics(df: pd.DataFrame, out_dir: Path):
    """Fit direct age-residualized spectral baselines strictly on training normals and compute matched demographic AUCs."""
    tr_all = df[df["analysis_split"] == "train"].copy()
    tr_norm = df[(df["analysis_split"] == "train") & (df["label"] == "normal")].copy()
    te_all = df[df["analysis_split"] == "test"].copy()

    sub_te = aggregate_strict_subjects(te_all, []).sort_values("subject_id").reset_index(drop=True)
    y_te = (sub_te["label"] == "abnormal").astype(int).to_numpy()
    sub_tr = aggregate_strict_subjects(tr_all, [])
    y_tr = (sub_tr["label"] == "abnormal").astype(int).to_numpy()

    pairs = exact_sex_age_match(sub_te, (sub_te["label"] == "abnormal").to_numpy(), (sub_te["label"] == "normal").to_numpy(), caliper=5.0)
    ci_t, ni_t = [p[0] for p in pairs], [p[1] for p in pairs]
    sub_te_idx = sub_te.set_index("subject_id")

    rows = []
    Xtr_d = np.column_stack([sub_tr["age"].to_numpy(float), (sub_tr["sex"] == "M").astype(float)])
    Xte_d = np.column_stack([sub_te["age"].to_numpy(float), (sub_te["sex"] == "M").astype(float)])
    lr = LogisticRegression().fit(Xtr_d, y_tr)
    p_as = pd.Series(lr.predict_proba(Xte_d)[:, 1], index=sub_te["subject_id"])

    for name, s_series in [("age_only", sub_te_idx["age"]), ("age_plus_sex_logreg", p_as)]:
        u_auc, u_lo, u_hi = bootstrap_auc_ci(y_te, s_series.loc[sub_te["subject_id"]].to_numpy(float))
        m_auc, m_lo, m_hi = pair_bootstrap_auc_ci(s_series.loc[ci_t].to_numpy(float), s_series.loc[ni_t].to_numpy(float))
        rows.append({
            "model": name, "unmatched_auc": round(u_auc, 4), "u_lo": round(u_lo, 4), "u_hi": round(u_hi, 4),
            "matched_auc": round(m_auc, 4), "m_lo": round(m_lo, 4), "m_hi": round(m_hi, 4),
        })

    exp_cols = [f"{ch}_aperiodic_exponent_mean" for ch in CANONICAL_21]
    fk_cols = [f"{ch}_knee_freq_mean" for ch in CANONICAL_21]
    for feat_name, col_list, log_tf, sign in [
        ("direct_trainfit_resid_mean_chi", exp_cols, False, +1.0),
        ("direct_trainfit_resid_mean_log10_fk", fk_cols, True, -1.0),
    ]:
        tr_v = tr_norm[col_list].to_numpy(float)
        te_v = te_all[col_list].to_numpy(float)
        if log_tf:
            tr_v = np.where((tr_v >= 1.0) & (tr_v <= 45.0), np.log10(tr_v), np.nan)
            te_v = np.where((te_v >= 1.0) & (te_v <= 45.0), np.log10(te_v), np.nan)
        tr_m, te_m = np.nanmean(tr_v, axis=1), np.nanmean(te_v, axis=1)
        ok_tr = np.isfinite(tr_m)
        slope, intercept = np.polyfit(tr_norm["age"].to_numpy(float)[ok_tr], tr_m[ok_tr], 1)
        tr_med_resid = float(np.nanmedian(tr_m[ok_tr] - (slope * tr_norm["age"].to_numpy(float)[ok_tr] + intercept)))

        te_tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
        resid = te_m - (slope * te_all["age"].to_numpy(float) + intercept)
        te_tmp["score"] = sign * np.where(np.isfinite(resid), resid, tr_med_resid)
        sub_s = aggregate_strict_subjects(te_tmp, ["score"]).set_index("subject_id")
        u_auc, u_lo, u_hi = bootstrap_auc_ci(y_te, sub_s.loc[sub_te["subject_id"], "score"].to_numpy(float))
        m_auc, m_lo, m_hi = pair_bootstrap_auc_ci(sub_s.loc[ci_t, "score"].to_numpy(float), sub_s.loc[ni_t, "score"].to_numpy(float))
        rows.append({
            "model": feat_name, "slope": round(float(slope), 6), "intercept": round(float(intercept), 4),
            "unmatched_auc": round(u_auc, 4), "u_lo": round(u_lo, 4), "u_hi": round(u_hi, 4),
            "matched_auc": round(m_auc, 4), "m_lo": round(m_lo, 4), "m_hi": round(m_hi, 4),
        })

    pd.DataFrame(rows).to_csv(out_dir / "direct_baselines_trainfit.csv", index=False)


def run_tdbrain_symmetric_matched(td_feat_csv: Path, out_dir: Path, n_jobs: int = 6):
    """Run 1-model symmetric TDBRAIN 5-fold CV matched-pair checks across clinical subgroups."""
    if not td_feat_csv.exists():
        return
    df = pd.read_csv(td_feat_csv)
    df["diag_group"] = [normalize_subtype(i, f) for i, f in zip(df["indication"], df["formal_status"])]
    df = df.sort_values(["subject_id", "condition", "session"]).drop_duplicates(subset=["subject_id", "condition"], keep="first").reset_index(drop=True)
    cdf = df[df["condition"] == "restEC"].reset_index(drop=True)
    hc = cdf[cdf["diag_group"] == "HEALTHY"].reset_index(drop=True)
    cases = cdf[cdf["diag_group"].isin(["MDD", "ADHD", "SMC", "OCD", "PARKINSON", "INSOMNIA", "TINNITUS", "OTHER_CLINICAL"])].reset_index(drop=True)

    age_q = pd.qcut(hc["age"], q=4, labels=False, duplicates="drop")
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(hc, age_q))
    case_strat = cases["diag_group"].astype(str) + "_" + pd.qcut(cases["age"], q=3, labels=False, duplicates="drop").astype(str)
    vc = case_strat.value_counts()
    case_strat = case_strat.where(case_strat.map(vc) >= 5, cases["diag_group"].astype(str))
    case_splits = [te_i for _, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(cases, case_strat)]

    cols = get_feature_cols(cdf, "ap_fixed", STD_19)
    hc_oof_bag, case_oof_bag = np.zeros(len(hc)), np.zeros(len(cases))
    for fi, (tr_val_i, te_i) in enumerate(splits):
        perm = np.random.default_rng(RANDOM_STATE + fi).permutation(tr_val_i)
        n_val = max(15, int(round(0.20 * len(perm))))
        va_i, tr_i = perm[:n_val], perm[n_val:]
        pipe = make_reg_pipeline("ridge", n_jobs=n_jobs)
        pipe.fit(hc.iloc[tr_i][cols].to_numpy(float), hc.iloc[tr_i]["age"].to_numpy(float))
        va_bag = pipe.predict(hc.iloc[va_i][cols].to_numpy(float)) - hc.iloc[va_i]["age"].to_numpy(float)
        fn, _ = fit_bias_corrector(hc.iloc[va_i]["age"].to_numpy(float), va_bag, "linear")
        hc_oof_bag[te_i] = (pipe.predict(hc.iloc[te_i][cols].to_numpy(float)) - hc.iloc[te_i]["age"].to_numpy(float)) - fn(hc.iloc[te_i]["age"].to_numpy(float))
        ci = case_splits[fi]
        case_oof_bag[ci] = (pipe.predict(cases.iloc[ci][cols].to_numpy(float)) - cases.iloc[ci]["age"].to_numpy(float)) - fn(cases.iloc[ci]["age"].to_numpy(float))

    comb = pd.concat([
        hc[["subject_id", "diag_group", "age", "sex"]].assign(bag_corr=hc_oof_bag),
        cases[["subject_id", "diag_group", "age", "sex"]].assign(bag_corr=case_oof_bag),
    ], ignore_index=True)

    res = {}
    for grp in ["ALL_CLINICAL", "MDD", "ADHD", "SMC", "OCD", "PARKINSON"]:
        sub = comb.copy() if grp == "ALL_CLINICAL" else comb[comb["diag_group"].isin(["HEALTHY", grp])].reset_index(drop=True)
        is_case = (sub["diag_group"] != "HEALTHY").to_numpy() if grp == "ALL_CLINICAL" else (sub["diag_group"] == grp).to_numpy()
        pairs = exact_sex_age_match(sub, is_case, (sub["diag_group"] == "HEALTHY").to_numpy(), caliper=5.0)
        sub_idx = sub.set_index("subject_id")
        vc_ = -sub_idx.loc[[p[0] for p in pairs], "bag_corr"].to_numpy(float)
        vh_ = -sub_idx.loc[[p[1] for p in pairs], "bag_corr"].to_numpy(float)
        auc, lo, hi = pair_bootstrap_auc_ci(vc_, vh_)
        _, wp = stats.wilcoxon(vc_ - vh_)
        res[grp] = {"n_pairs": len(pairs), "matched_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "wilcoxon_p": float(wp)}
    (out_dir / "tdbrain_symmetric_matched.json").write_text(json.dumps(res, indent=2) + "\n")


def matched_rms_sham_segment(x: np.ndarray, sfreq: float = 100.0, rng_seed: int = 0) -> np.ndarray:
    """Magnitude-matched zero-slope spectral perturbation matched per channel to 1/f whitening centered RMS."""
    C, T = x.shape
    freqs = np.fft.rfftfreq(T, d=1.0 / sfreq)
    X = np.fft.rfft(x, axis=1)
    mask = (freqs >= 1.0) & (freqs <= 45.0)
    log_f = np.log10(freqs[mask])
    lf_c = log_f - np.mean(log_f)
    lf_norm = (log_f - log_f[0]) / (log_f[-1] - log_f[0])

    rng = np.random.default_rng(rng_seed)
    phase = rng.uniform(0, 2 * np.pi)
    base_wave = np.sin(2.0 * np.pi * lf_norm + phase)
    base_wave = base_wave - np.mean(base_wave)
    base_wave = base_wave - (np.dot(base_wave, lf_c) / np.dot(lf_c, lf_c)) * lf_c
    base_rms = float(np.sqrt(np.mean(base_wave ** 2)))
    unit_wave = base_wave / max(base_rms, 1e-8)

    X_out = X.copy()
    for c in range(C):
        mag2 = np.maximum(np.abs(X[c, mask]) ** 2, 1e-12)
        log_p = np.log10(mag2)
        slope, _ = np.polyfit(log_f, log_p, 1)
        target_rms = float(np.sqrt(np.mean((slope * lf_c) ** 2)))
        mod_log10_power = target_rms * unit_wave
        X_out[c, mask] = X[c, mask] * (10.0 ** (0.5 * mod_log10_power))
    return np.fft.irfft(X_out, n=T, axis=1).astype(np.float32)


class PerturbedMemmapDataset(Dataset):
    def __init__(self, cache_path: Path, shape, indices, ages, ch_mean, ch_std, t_mean, t_std, mode: str = "intact"):
        self.cache_path = str(cache_path)
        self.shape = shape
        self.indices = np.asarray(indices, dtype=np.int64)
        self.ages = np.asarray(ages, dtype=np.float32)
        self.ch_mean = ch_mean.astype(np.float32)[:, None]
        self.ch_std = ch_std.astype(np.float32)[:, None]
        self.t_mean = float(t_mean)
        self.t_std = float(t_std)
        self.mode = mode
        self._mm = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = np.memmap(self.cache_path, mode="r", dtype="float32", shape=self.shape)
        sidx = int(self.indices[i])
        x = np.array(self._mm[sidx], dtype=np.float32)
        if self.mode == "whiten":
            x = whiten_aperiodic_segment(x, sfreq=100.0)
        elif self.mode == "sham":
            x = matched_rms_sham_segment(x, sfreq=100.0, rng_seed=20260613 + sidx)
        x = (x - self.ch_mean) / self.ch_std
        y = (self.ages[i] - self.t_mean) / self.t_std
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


def run_paired_whitening_and_sham(tuab_feat_csv: Path, cache_dir: Path, out_dir: Path, device: torch.device):
    """Quantify Welch PSD/peak preservation and run direct paired intact/whitened/matched-sham epoch-2 comparisons."""
    meta = json.loads((cache_dir / "tuab_raw_cache_metadata.json").read_text())
    shape = tuple(meta["shape"])
    cache_path = cache_dir / "tuab_raw_segments_float32.dat"
    seg_df = pd.read_csv(cache_dir / "tuab_segment_index.csv")

    tr_idx = np.where((seg_df["analysis_split"] == "train") & (seg_df["label"] == "normal"))[0]
    va_idx = np.where((seg_df["analysis_split"] == "val") & (seg_df["label"] == "normal"))[0]
    te_idx = np.where(seg_df["analysis_split"] == "test")[0]
    ages = seg_df["age"].to_numpy(np.float32)
    t_mean, t_std = float(ages[tr_idx].mean()), float(ages[tr_idx].std())

    mm = np.memmap(cache_path, mode="r", dtype="float32", shape=shape)
    rng = np.random.default_rng(20260613)
    samp_idx = rng.choice(te_idx, size=min(120, len(te_idx)), replace=False)

    p_orig, p_whit, p_sham = [], [], []
    perch_rms_w, perch_rms_s, chavg_rms_w, chavg_rms_s = [], [], [], []
    slopes_o, slopes_w, slopes_s = [], [], []
    ao, aw, bo, bw = [], [], [], []
    for sidx in samp_idx:
        x0 = np.array(mm[sidx], dtype=np.float32)
        xw = whiten_aperiodic_segment(x0, 100.0)
        xs = matched_rms_sham_segment(x0, 100.0, rng_seed=20260613 + int(sidx))
        f, po = welch(x0, fs=100.0, nperseg=400, noverlap=200, axis=1)
        _, pw = welch(xw, fs=100.0, nperseg=400, noverlap=200, axis=1)
        _, ps = welch(xs, fs=100.0, nperseg=400, noverlap=200, axis=1)
        m = (f >= 1.0) & (f <= 45.0)
        fm, lf = f[m], np.log10(f[m])
        lo_c = np.log10(np.maximum(po[:, m], 1e-12))
        lw_c = np.log10(np.maximum(pw[:, m], 1e-12))
        ls_c = np.log10(np.maximum(ps[:, m], 1e-12))
        lo_cc = lo_c - lo_c.mean(axis=1, keepdims=True)
        lw_cc = lw_c - lw_c.mean(axis=1, keepdims=True)
        ls_cc = ls_c - ls_c.mean(axis=1, keepdims=True)
        perch_rms_w.append(float(np.mean(np.sqrt(np.mean((lw_cc - lo_cc) ** 2, axis=1)))))
        perch_rms_s.append(float(np.mean(np.sqrt(np.mean((ls_cc - lo_cc) ** 2, axis=1)))))

        lo, lw, ls = lo_c.mean(axis=0), lw_c.mean(axis=0), ls_c.mean(axis=0)
        p_orig.append(lo); p_whit.append(lw); p_sham.append(ls)
        chavg_rms_w.append(float(np.sqrt(np.mean(((lw - lw.mean()) - (lo - lo.mean())) ** 2))))
        chavg_rms_s.append(float(np.sqrt(np.mean(((ls - ls.mean()) - (lo - lo.mean())) ** 2))))
        slopes_o.append(float(-np.polyfit(lf, lo, 1)[0]))
        slopes_w.append(float(-np.polyfit(lf, lw, 1)[0]))
        slopes_s.append(float(-np.polyfit(lf, ls, 1)[0]))
        for bl, bh, out_o, out_w in [(8.0, 13.0, ao, aw), (13.0, 30.0, bo, bw)]:
            bm = (fm >= bl) & (fm <= bh)
            out_o.append(float(np.max((lo - np.polyval(np.polyfit(lf, lo, 1), lf))[bm])))
            out_w.append(float(np.max((lw - np.polyval(np.polyfit(lf, lw, 1), lf))[bm])))

    pd.DataFrame({
        "freq_hz": f[m], "orig_log10_psd": np.mean(p_orig, axis=0),
        "whitened_log10_psd": np.mean(p_whit, axis=0), "matched_sham_log10_psd": np.mean(p_sham, axis=0),
    }).to_csv(out_dir / "psd_whitening_verification.csv", index=False)
    (out_dir / "spectral_quantification.json").write_text(json.dumps({
        "n_segments": int(len(samp_idx)),
        "perch_rms_centered_whiten": round(float(np.mean(perch_rms_w)), 4),
        "perch_rms_centered_matched_sham": round(float(np.mean(perch_rms_s)), 4),
        "chavg_rms_centered_whiten": round(float(np.mean(chavg_rms_w)), 4),
        "chavg_rms_centered_matched_sham": round(float(np.mean(chavg_rms_s)), 4),
        "mean_slope_orig": round(float(np.mean(slopes_o)), 3),
        "mean_slope_whiten": round(float(np.mean(slopes_w)), 3),
        "mean_slope_matched_sham": round(float(np.mean(slopes_s)), 3),
        "alpha_prominence_whiten_corr": round(float(stats.pearsonr(ao, aw)[0]), 4),
        "beta_prominence_whiten_corr": round(float(stats.pearsonr(bo, bw)[0]), 4),
    }, indent=2) + "\n")

    ch_stats = {}
    for mode in ["intact", "whiten", "sham"]:
        sub_tr = tr_idx[::max(1, len(tr_idx) // 1200)]
        s1, s2, cnt = np.zeros(21, dtype=np.float64), np.zeros(21, dtype=np.float64), 0
        for sidx in sub_tr:
            x = np.array(mm[sidx], dtype=np.float32)
            if mode == "whiten":
                x = whiten_aperiodic_segment(x, 100.0)
            elif mode == "sham":
                x = matched_rms_sham_segment(x, 100.0, rng_seed=20260613 + int(sidx))
            x64 = x.astype(np.float64)
            s1 += x64.sum(axis=1); s2 += (x64 * x64).sum(axis=1); cnt += x64.shape[1]
        mu = s1 / cnt
        ch_stats[mode] = (mu.astype(np.float32), np.sqrt(np.maximum(s2 / cnt - mu * mu, 1e-6)).astype(np.float32))

    if "sex" not in seg_df.columns:
        sex_lu = pd.read_csv(tuab_feat_csv, usecols=["subject_id", "sex"]).groupby("subject_id")["sex"].first()
        seg_df["sex"] = seg_df["subject_id"].map(sex_lu).fillna("U")
    te_seg_meta = seg_df.iloc[te_idx][["subject_id", "record_id", "label", "age", "sex"]].reset_index(drop=True)
    va_seg_meta = seg_df.iloc[va_idx][["subject_id", "record_id", "label", "age"]].reset_index(drop=True)

    paired_rows = []
    for arch in ["compact_cnn", "resnet_tcn"]:
        ens_bags = {}
        for mode in ["intact", "whiten", "sham"]:
            mu, sd = ch_stats[mode]
            tr_dl = DataLoader(PerturbedMemmapDataset(cache_path, shape, tr_idx, ages[tr_idx], mu, sd, t_mean, t_std, mode), batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
            va_dl = DataLoader(PerturbedMemmapDataset(cache_path, shape, va_idx, ages[va_idx], mu, sd, t_mean, t_std, mode), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
            te_dl = DataLoader(PerturbedMemmapDataset(cache_path, shape, te_idx, ages[te_idx], mu, sd, t_mean, t_std, mode), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
            seed_sub_bags = []
            for seed in SEEDS:
                set_seed(seed)
                model = build_model(arch, 21).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
                loss_fn = nn.SmoothL1Loss(beta=0.5)
                for _ in range(2):
                    model.train()
                    for xb, yb in tr_dl:
                        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        loss = loss_fn(model(xb), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                model.eval()
                with torch.no_grad():
                    vp = np.concatenate([model(xb.to(device)).cpu().numpy() for xb, _ in va_dl]) * t_std + t_mean
                    tp = np.concatenate([model(xb.to(device)).cpu().numpy() for xb, _ in te_dl]) * t_std + t_mean
                va_rec = va_seg_meta.copy(); va_rec["pred"] = vp
                va_rec = va_rec.groupby("record_id").agg(age=("age", "first"), pred=("pred", "mean"))
                bfn, _ = fit_bias_corrector(va_rec["age"].to_numpy(float), va_rec["pred"].to_numpy(float) - va_rec["age"].to_numpy(float), method="linear")
                te_rec = te_seg_meta.copy(); te_rec["pred"] = tp
                te_rec = te_rec.groupby("record_id").agg(subject_id=("subject_id", "first"), label=("label", "first"), age=("age", "first"), sex=("sex", "first"), pred=("pred", "mean")).reset_index()
                te_rec["bag_corr"] = (te_rec["pred"].to_numpy(float) - te_rec["age"].to_numpy(float)) - bfn(te_rec["age"].to_numpy(float))
                sub = aggregate_strict_subjects(te_rec, ["bag_corr", "pred"]).set_index("subject_id")
                seed_sub_bags.append(sub["bag_corr"])
            ens_bags[mode] = sum(seed_sub_bags) / len(seed_sub_bags)
            y_ref = (sub["label"] == "abnormal").astype(int).to_numpy()

        for a_name, b_name in [("intact", "whiten"), ("intact", "sham"), ("sham", "whiten")]:
            aa, ab, df_, lo, hi = paired_delta_auc_ci(y_ref, -ens_bags[a_name].to_numpy(float), -ens_bags[b_name].to_numpy(float))
            dl = delong_paired_test(y_ref, -ens_bags[a_name].to_numpy(float), -ens_bags[b_name].to_numpy(float))
            paired_rows.append({
                "arch": arch, "comparison": f"{a_name}_minus_{b_name}",
                "auc_a": round(aa, 4), "auc_b": round(ab, 4),
                "delta_auc": round(df_, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "delong_z": round(dl["z"], 3), "delong_p": round(dl["p"], 5),
            })

    pd.DataFrame(paired_rows).to_csv(out_dir / "ep2_direct_paired_comparisons.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Run knee identifiability, unified 5-fold sensitivity, direct baselines, symmetric TDBRAIN checks, and sham whitening.")
    parser.add_argument("--tuab-feat-csv", type=Path, default=WORKSPACE_DIR / "features" / "tuab_aligned60s_wide.csv")
    parser.add_argument("--td-feat-csv", type=Path, default=WORKSPACE_DIR / "features" / "tdbrain_19ch_features_wide.csv")
    parser.add_argument("--cache-dir", type=Path, default=TUAB_RAW_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_DIR / "results" / "sensitivity_and_sham")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_csv(args.tuab_feat_csv)
    run_knee_identifiability_and_unified_5fold(df, args.out_dir, n_jobs=args.n_jobs)
    run_direct_baselines_and_matched_demographics(df, args.out_dir)
    run_tdbrain_symmetric_matched(args.td_feat_csv, args.out_dir, n_jobs=args.n_jobs)
    run_paired_whitening_and_sham(args.tuab_feat_csv, args.cache_dir, args.out_dir, torch.device(args.device))
    print(f"Sensitivity and sham-whitening analyses completed in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
