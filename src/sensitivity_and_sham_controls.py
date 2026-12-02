"""Knee-identifiability diagnostics, offset-invariant sensitivity, direct spectral baselines, and sham-controlled 1/f whitening."""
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
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from config import TUAB_RAW_CACHE_DIR, WORKDIR
from src.ablation_and_epoch_alignment import exact_sex_age_match
from src.external_cohort_validation import normalize_subtype
from src.raw_eeg_deep_models import SEEDS, build_model, whiten_aperiodic_segment
from src.tuab_spectral_models import (
    CANONICAL_21,
    TrainClipper,
    aggregate_strict_subjects,
    bootstrap_auc_ci,
    fit_bias_corrector,
    get_feature_cols,
    make_reg_pipeline,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def run_knee_identifiability_and_fold_cv(df: pd.DataFrame, out_dir: Path, n_jobs: int = 6):
    """Quantify knee-frequency identifiability, separate fit R^2, and 5-fold sensitivity."""
    kf_cols = [f"{ch}_knee_freq_mean" for ch in CANONICAL_21]
    kr2_cols = [f"{ch}_knee_r_squared_mean" for ch in CANONICAL_21]
    fr2_cols = [f"{ch}_fit_r_squared_mean" for ch in CANONICAL_21]

    kf = df[kf_cols].to_numpy(float)
    kr2 = df[kr2_cols].to_numpy(float)
    fr2 = df[fr2_cols].to_numpy(float)
    fin = np.isfinite(kf)
    in_range = fin & (kf >= 1.0) & (kf <= 45.0)
    below_1 = fin & (kf < 1.0)
    above_45 = fin & (kf > 45.0)

    kf_fin = kf[fin]
    kf_in = kf[in_range]
    norm_m = (df["label"] == "normal").to_numpy()
    abn_m = (df["label"] == "abnormal").to_numpy()

    rel = {
        "n_records": int(len(df)),
        "n_channel_estimates": int(kf.size),
        "pct_finite": round(100.0 * float(fin.mean()), 2),
        "pct_nan_invalid": round(100.0 * float((~fin).mean()), 2),
        "pct_in_1_45hz_of_all": round(100.0 * float(in_range.mean()), 2),
        "pct_in_1_45hz_of_finite": round(100.0 * float(in_range.sum() / max(fin.sum(), 1)), 2),
        "pct_below_1hz_of_all": round(100.0 * float(below_1.mean()), 2),
        "pct_above_45hz_of_all": round(100.0 * float(above_45.mean()), 2),
        "knee_freq_all_finite_median": round(float(np.median(kf_fin)), 3),
        "knee_freq_all_finite_iqr": [round(float(np.percentile(kf_fin, 25)), 3), round(float(np.percentile(kf_fin, 75)), 3)],
        "knee_freq_all_finite_p05_p95": [round(float(np.percentile(kf_fin, 5)), 3), round(float(np.percentile(kf_fin, 95)), 3)],
        "knee_freq_inrange_median": round(float(np.median(kf_in)), 3),
        "knee_freq_inrange_iqr": [round(float(np.percentile(kf_in, 25)), 3), round(float(np.percentile(kf_in, 75)), 3)],
        "fixed_r2_normal_mean_sd": [round(float(np.nanmean(fr2[norm_m])), 4), round(float(np.nanstd(fr2[norm_m])), 4)],
        "fixed_r2_abnormal_mean_sd": [round(float(np.nanmean(fr2[abn_m])), 4), round(float(np.nanstd(fr2[abn_m])), 4)],
        "knee_r2_normal_mean_sd": [round(float(np.nanmean(kr2[norm_m])), 4), round(float(np.nanstd(kr2[norm_m])), 4)],
        "knee_r2_abnormal_mean_sd": [round(float(np.nanmean(kr2[abn_m])), 4), round(float(np.nanstd(kr2[abn_m])), 4)],
        "pct_knee_r2_ge_085": round(100.0 * float(np.nanmean(kr2 >= 0.85)), 2),
        "pct_knee_r2_ge_090": round(100.0 * float(np.nanmean(kr2 >= 0.90)), 2),
    }

    subj_lbl = df.groupby("subject_id")["label"].nunique()
    pure_ids = subj_lbl[subj_lbl == 1].index
    df_pure = df[df["subject_id"].isin(pure_ids)].copy()
    sub_meta = df_pure.groupby("subject_id").agg(label=("label", "first"), age=("age", "mean")).reset_index()
    y_sub = (sub_meta["label"] == "abnormal").astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260613)
    folds = list(skf.split(sub_meta["subject_id"], y_sub))

    def eval_5fold(df_in: pd.DataFrame, cols: list[str], est_name: str):
        oof_bag = np.full(len(sub_meta), np.nan)
        oof_mae_norm = []
        fold_aucs = []
        for tr_idx, te_idx in folds:
            tr_ids = set(sub_meta.iloc[tr_idx]["subject_id"])
            te_ids = set(sub_meta.iloc[te_idx]["subject_id"])
            tr_norm = df_in[(df_in["subject_id"].isin(tr_ids)) & (df_in["label"] == "normal")]
            te_all = df_in[df_in["subject_id"].isin(te_ids)].copy()

            tr_norm_sids = tr_norm["subject_id"].unique()
            rng = np.random.default_rng(20260613)
            perm = rng.permutation(tr_norm_sids)
            n_val = max(int(round(0.15 * len(perm))), 30)
            va_sids = set(perm[:n_val])
            fit_df = tr_norm[~tr_norm["subject_id"].isin(va_sids)]
            va_df = tr_norm[tr_norm["subject_id"].isin(va_sids)]

            pipe = make_reg_pipeline(est_name, n_jobs=n_jobs)
            pipe.fit(fit_df[cols].to_numpy(float), fit_df["age"].to_numpy(float))

            va_pred = pipe.predict(va_df[cols].to_numpy(float))
            bfn, _ = fit_bias_corrector(va_df["age"].to_numpy(float), va_pred - va_df["age"].to_numpy(float), method="linear")
            te_pred = pipe.predict(te_all[cols].to_numpy(float))
            te_all["bag"] = (te_pred - te_all["age"].to_numpy(float)) - bfn(te_all["age"].to_numpy(float))
            te_all["pred"] = te_pred

            sub_te = te_all.groupby("subject_id").agg(bag=("bag", "mean"), pred=("pred", "mean"), age=("age", "mean"), label=("label", "first"))
            sub_te = sub_te.reindex(sub_meta.iloc[te_idx]["subject_id"])
            oof_bag[te_idx] = sub_te["bag"].to_numpy(float)
            y_f = (sub_te["label"] == "abnormal").astype(int).to_numpy()
            fold_aucs.append(float(roc_auc_score(y_f, -sub_te["bag"].to_numpy(float))))
            nm = (sub_te["label"] == "normal").to_numpy()
            oof_mae_norm.append(float(mean_absolute_error(sub_te["age"].to_numpy(float)[nm], sub_te["pred"].to_numpy(float)[nm])))

        auc, lo, hi = bootstrap_auc_ci(y_sub, -oof_bag)
        return {
            "oof_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "fold_auc_mean": round(float(np.mean(fold_aucs)), 4),
            "fold_auc_sd": round(float(np.std(fold_aucs, ddof=1)), 4),
            "fold_aucs": [round(x, 4) for x in fold_aucs],
            "fold_mae_mean": round(float(np.mean(oof_mae_norm)), 3),
        }

    def make_filtered_df(r2_min: float | None = None, in_range_only: bool = True):
        d2 = df_pure.copy()
        for ch in CANONICAL_21:
            kfc = f"{ch}_knee_freq_mean"
            kpc = f"{ch}_knee_param_mean"
            kr2c = f"{ch}_knee_r_squared_mean"
            mask_bad = np.zeros(len(d2), dtype=bool)
            if in_range_only:
                v = d2[kfc].to_numpy(float)
                mask_bad |= (~np.isfinite(v)) | (v < 1.0) | (v > 45.0)
            if r2_min is not None:
                r2v = d2[kr2c].to_numpy(float)
                mask_bad |= (~np.isfinite(r2v)) | (r2v < r2_min)
            d2.loc[mask_bad, [kfc, kpc]] = np.nan
        return d2

    knee_cols = get_feature_cols(df_pure, "ap_knee")
    fk_cols = [f"{ch}_knee_freq_mean" for ch in CANONICAL_21]
    knee_no_off = [c for c in knee_cols if not c.endswith("_knee_offset_mean")]

    sens_rows = []
    for name, df_use, cols, est in [
        ("ap_knee__ridge_all", df_pure, knee_cols, "ridge"),
        ("ap_knee__ridge_inrange_1_45", make_filtered_df(None, True), knee_cols, "ridge"),
        ("ap_knee__ridge_inrange_r2ge085", make_filtered_df(0.85, True), knee_cols, "ridge"),
        ("ap_knee__ridge_inrange_r2ge090", make_filtered_df(0.90, True), knee_cols, "ridge"),
        ("knee_fk_only__ridge_all", df_pure, fk_cols, "ridge"),
        ("knee_fk_only__ridge_inrange_1_45", make_filtered_df(None, True), fk_cols, "ridge"),
        ("knee_fk_only__ridge_inrange_r2ge085", make_filtered_df(0.85, True), fk_cols, "ridge"),
        ("ap_knee_no_offset__ridge", df_pure, knee_no_off, "ridge"),
        ("ap_per__rf", df_pure, get_feature_cols(df_pure, "ap_per"), "rf"),
        ("ap_per_no_offset__rf", df_pure, [c for c in get_feature_cols(df_pure, "ap_per") if not c.endswith("_aperiodic_offset_mean")], "rf"),
        ("ap_fixed__rf", df_pure, get_feature_cols(df_pure, "ap_fixed"), "rf"),
        ("ap_fixed_no_offset__rf", df_pure, [f"{ch}_aperiodic_exponent_mean" for ch in CANONICAL_21], "rf"),
        ("per__rf", df_pure, get_feature_cols(df_pure, "per"), "rf"),
        ("bandpower__rf", df_pure, get_feature_cols(df_pure, "bandpower"), "rf"),
        ("psd_bins__ridge", df_pure, get_feature_cols(df_pure, "psd_bins"), "ridge"),
    ]:
        res = eval_5fold(df_use, cols, est)
        res["model"] = name
        sens_rows.append(res)

    (out_dir / "knee_reliability.json").write_text(json.dumps(rel, indent=2) + "\n")
    pd.DataFrame(sens_rows).to_csv(out_dir / "fivefold_sensitivity_and_fold_sd.csv", index=False)


def run_direct_baselines_and_offset_invariance(df: pd.DataFrame, out_dir: Path, n_jobs: int = 6):
    """Evaluate age+sex baseline, direct age-residualized spectral baselines, and offset-invariant models."""
    tr_all = df[df["analysis_split"] == "train"].copy()
    tr_norm = df[(df["analysis_split"] == "train") & (df["label"] == "normal")].copy()
    va_norm = df[(df["analysis_split"] == "val") & (df["label"] == "normal")].copy()
    te_all = df[df["analysis_split"] == "test"].copy()

    sub_te_meta = aggregate_strict_subjects(te_all, []).sort_values("subject_id")
    y_te = (sub_te_meta["label"] == "abnormal").astype(int).to_numpy()
    sub_tr = aggregate_strict_subjects(tr_all, [])
    y_tr = (sub_tr["label"] == "abnormal").astype(int).to_numpy()

    rows = []
    auc_age, lo_a, hi_a = bootstrap_auc_ci(y_te, sub_te_meta["age"].to_numpy(float))
    rows.append({"model": "age_only_univariate", "test_auc": round(auc_age, 4), "ci_lo": round(lo_a, 4), "ci_hi": round(hi_a, 4)})

    Xtr_d = np.column_stack([sub_tr["age"].to_numpy(float), (sub_tr["sex"] == "M").astype(float)])
    Xte_d = np.column_stack([sub_te_meta["age"].to_numpy(float), (sub_te_meta["sex"] == "M").astype(float)])
    lr = LogisticRegression().fit(Xtr_d, y_tr)
    auc_as, lo_as, hi_as = bootstrap_auc_ci(y_te, lr.predict_proba(Xte_d)[:, 1])
    rows.append({"model": "age_plus_sex_logreg", "test_auc": round(auc_as, 4), "ci_lo": round(lo_as, 4), "ci_hi": round(hi_as, 4)})

    exp_cols = [f"{ch}_aperiodic_exponent_mean" for ch in CANONICAL_21]
    fk_cols = [f"{ch}_knee_freq_mean" for ch in CANONICAL_21]
    for feat_name, col_list, log_tf, sign in [
        ("direct_age_resid_mean_chi", exp_cols, False, +1.0),
        ("direct_age_resid_mean_log_fk", fk_cols, True, -1.0),
    ]:
        va_v = va_norm[col_list].to_numpy(float)
        te_v = te_all[col_list].to_numpy(float)
        if log_tf:
            va_v = np.where((va_v > 0.1) & (va_v < 100.0), np.log10(va_v), np.nan)
            te_v = np.where((te_v > 0.1) & (te_v < 100.0), np.log10(te_v), np.nan)
        va_m = np.nanmean(va_v, axis=1)
        te_m = np.nanmean(te_v, axis=1)
        ok_va = np.isfinite(va_m)
        slope, intercept = np.polyfit(va_norm["age"].to_numpy(float)[ok_va], va_m[ok_va], 1)
        te_tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
        te_tmp["score"] = sign * (te_m - (slope * te_all["age"].to_numpy(float) + intercept))
        sub_s = aggregate_strict_subjects(te_tmp, ["score"]).set_index("subject_id").reindex(sub_te_meta["subject_id"])
        sc = sub_s["score"].to_numpy(float)
        sc = np.where(np.isfinite(sc), sc, np.nanmedian(sc))
        auc_d, lo_d, hi_d = bootstrap_auc_ci(y_te, sc)
        rows.append({"model": feat_name, "test_auc": round(auc_d, 4), "ci_lo": round(lo_d, 4), "ci_hi": round(hi_d, 4)})

    k_cols = get_feature_cols(df, "ap_knee")
    imp_k = Pipeline([("imp", SimpleImputer(strategy="median")), ("clip", TrainClipper(0.5, 99.5)), ("sc", StandardScaler())])
    Xtr_k = imp_k.fit_transform(tr_norm[k_cols].to_numpy(float))
    Xte_k = imp_k.transform(te_all[k_cols].to_numpy(float))
    age_tr = tr_norm["age"].to_numpy(float)
    age_te = te_all["age"].to_numpy(float)
    Rtr = np.empty_like(Xtr_k)
    Rte = np.empty_like(Xte_k)
    for j in range(Xtr_k.shape[1]):
        sl, ic = np.polyfit(age_tr, Xtr_k[:, j], 1)
        Rtr[:, j] = Xtr_k[:, j] - (sl * age_tr + ic)
        Rte[:, j] = Xte_k[:, j] - (sl * age_te + ic)
    lw = LedoitWolf().fit(Rtr)
    te_tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
    te_tmp["score"] = lw.mahalanobis(Rte)
    sub_m = aggregate_strict_subjects(te_tmp, ["score"]).set_index("subject_id").reindex(sub_te_meta["subject_id"])
    auc_mk, lo_mk, hi_mk = bootstrap_auc_ci(y_te, sub_m["score"].to_numpy(float))
    rows.append({"model": "direct_mahalanobis_age_resid_ap_knee", "test_auc": round(auc_mk, 4), "ci_lo": round(lo_mk, 4), "ci_hi": round(hi_mk, 4)})

    for name, cols, est in [
        ("ap_per_no_offset__rf", [c for c in get_feature_cols(df, "ap_per") if not c.endswith("_aperiodic_offset_mean")], "rf"),
        ("ap_knee_no_offset__ridge", [c for c in get_feature_cols(df, "ap_knee") if not c.endswith("_knee_offset_mean")], "ridge"),
        ("ap_fixed_no_offset__rf", [f"{ch}_aperiodic_exponent_mean" for ch in CANONICAL_21], "rf"),
    ]:
        pipe = make_reg_pipeline(est, n_jobs=n_jobs).fit(tr_norm[cols].to_numpy(float), tr_norm["age"].to_numpy(float))
        va_pred = pipe.predict(va_norm[cols].to_numpy(float))
        bfn, _ = fit_bias_corrector(va_norm["age"].to_numpy(float), va_pred - va_norm["age"].to_numpy(float), method="linear")
        te_pred = pipe.predict(te_all[cols].to_numpy(float))
        te_tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
        te_tmp["bag"] = (te_pred - te_all["age"].to_numpy(float)) - bfn(te_all["age"].to_numpy(float))
        sub_s = aggregate_strict_subjects(te_tmp, ["bag"]).set_index("subject_id").reindex(sub_te_meta["subject_id"])
        auc_o, lo_o, hi_o = bootstrap_auc_ci(y_te, -sub_s["bag"].to_numpy(float))
        nm = (te_all["label"] == "normal").to_numpy()
        mae_n = float(mean_absolute_error(te_all["age"].to_numpy(float)[nm], te_pred[nm]))
        rows.append({"model": name, "test_normal_mae": round(mae_n, 2), "test_auc": round(auc_o, 4), "ci_lo": round(lo_o, 4), "ci_hi": round(hi_o, 4)})

    pd.DataFrame(rows).to_csv(out_dir / "direct_baselines_and_offset_invariance.csv", index=False)


def sham_spectral_segment(x: np.ndarray, sfreq: float = 100.0, rng_seed: int = 0) -> np.ndarray:
    """Matched-RMS zero-slope smooth spectral gain perturbation preserving the broadband 1/f slope."""
    C, T = x.shape
    freqs = np.fft.rfftfreq(T, d=1.0 / sfreq)
    X = np.fft.rfft(x, axis=1)
    mask = (freqs >= 1.0) & (freqs <= 45.0)
    log_f = np.log10(freqs[mask])
    lf_c = log_f - np.mean(log_f)
    rng = np.random.default_rng(rng_seed)
    X_out = X.copy()
    for c in range(C):
        phase = rng.uniform(0, 2 * np.pi)
        mod = 0.25 * np.sin(2.0 * np.pi * (log_f - log_f[0]) / (log_f[-1] - log_f[0]) + phase)
        mod = mod - np.mean(mod)
        mod = mod - (np.dot(mod, lf_c) / np.dot(lf_c, lf_c)) * lf_c
        X_out[c, mask] = X[c, mask] * (10.0 ** (0.5 * mod))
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
            x = sham_spectral_segment(x, sfreq=100.0, rng_seed=20260613 + sidx)
        x = (x - self.ch_mean) / self.ch_std
        y = (self.ages[i] - self.t_mean) / self.t_std
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


def run_paired_whitening_and_sham(tuab_feat_csv: Path, cache_dir: Path, out_dir: Path, device: torch.device):
    """Verify Welch PSD slopes and run paired epoch-2 1/f whitening vs. matched zero-slope sham controls."""
    meta = json.loads((cache_dir / "e6_raw_cache_metadata.json").read_text())
    shape = tuple(meta["shape"])
    cache_path = cache_dir / "e6_raw_segments_float32.dat"
    seg_df = pd.read_csv(cache_dir / "e6_segment_index.csv")

    tr_idx = np.where((seg_df["analysis_split"] == "train") & (seg_df["label"] == "normal"))[0]
    va_idx = np.where((seg_df["analysis_split"] == "val") & (seg_df["label"] == "normal"))[0]
    te_idx = np.where(seg_df["analysis_split"] == "test")[0]
    ages = seg_df["age"].to_numpy(np.float32)
    t_mean = float(ages[tr_idx].mean())
    t_std = float(ages[tr_idx].std())

    mm = np.memmap(cache_path, mode="r", dtype="float32", shape=shape)
    rng = np.random.default_rng(20260613)
    samp_idx = rng.choice(te_idx, size=min(120, len(te_idx)), replace=False)
    p_orig, p_whit, p_sham = [], [], []
    for sidx in samp_idx:
        x0 = np.array(mm[sidx], dtype=np.float32)
        xw = whiten_aperiodic_segment(x0, 100.0)
        xs = sham_spectral_segment(x0, 100.0, rng_seed=20260613 + int(sidx))
        f, po = welch(x0, fs=100.0, nperseg=400, noverlap=200, axis=1)
        _, pw = welch(xw, fs=100.0, nperseg=400, noverlap=200, axis=1)
        _, ps = welch(xs, fs=100.0, nperseg=400, noverlap=200, axis=1)
        m = (f >= 1.0) & (f <= 45.0)
        p_orig.append(np.mean(np.log10(np.maximum(po[:, m], 1e-12)), axis=0))
        p_whit.append(np.mean(np.log10(np.maximum(pw[:, m], 1e-12)), axis=0))
        p_sham.append(np.mean(np.log10(np.maximum(ps[:, m], 1e-12)), axis=0))
    pd.DataFrame({
        "freq_hz": f[m],
        "orig_log10_psd": np.mean(p_orig, axis=0),
        "whitened_log10_psd": np.mean(p_whit, axis=0),
        "sham_log10_psd": np.mean(p_sham, axis=0),
    }).to_csv(out_dir / "psd_whitening_verification.csv", index=False)

    ch_stats = {}
    for mode in ["intact", "whiten", "sham"]:
        sub_tr = tr_idx[::max(1, len(tr_idx) // 1200)]
        s1 = np.zeros(21, dtype=np.float64)
        s2 = np.zeros(21, dtype=np.float64)
        cnt = 0
        for sidx in sub_tr:
            x = np.array(mm[sidx], dtype=np.float32)
            if mode == "whiten":
                x = whiten_aperiodic_segment(x, 100.0)
            elif mode == "sham":
                x = sham_spectral_segment(x, 100.0, rng_seed=20260613 + int(sidx))
            x64 = x.astype(np.float64)
            s1 += x64.sum(axis=1)
            s2 += (x64 * x64).sum(axis=1)
            cnt += x64.shape[1]
        mu = s1 / cnt
        sd = np.sqrt(np.maximum(s2 / cnt - mu * mu, 1e-6))
        ch_stats[mode] = (mu.astype(np.float32), sd.astype(np.float32))

    if "sex" not in seg_df.columns:
        sex_lu = pd.read_csv(tuab_feat_csv, usecols=["subject_id", "sex"]).groupby("subject_id")["sex"].first()
        seg_df["sex"] = seg_df["subject_id"].map(sex_lu).fillna("U")
    te_seg_meta = seg_df.iloc[te_idx][["subject_id", "record_id", "label", "age", "sex"]].reset_index(drop=True)
    va_seg_meta = seg_df.iloc[va_idx][["subject_id", "record_id", "label", "age"]].reset_index(drop=True)

    summary_rows = []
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
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
                loss_fn = nn.HuberLoss(delta=5.0 / t_std)

                for _ in range(2):
                    model.train()
                    for xb, yb in tr_dl:
                        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        loss = loss_fn(model(xb), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()

                model.eval()
                with torch.no_grad():
                    vp = np.concatenate([model(xb.to(device)).cpu().numpy() for xb, _ in va_dl]) * t_std + t_mean
                    tp = np.concatenate([model(xb.to(device)).cpu().numpy() for xb, _ in te_dl]) * t_std + t_mean

                va_rec = va_seg_meta.copy()
                va_rec["pred"] = vp
                va_rec = va_rec.groupby("record_id").agg(age=("age", "first"), pred=("pred", "mean"))
                bfn, _ = fit_bias_corrector(va_rec["age"].to_numpy(float), va_rec["pred"].to_numpy(float) - va_rec["age"].to_numpy(float), method="linear")

                te_rec = te_seg_meta.copy()
                te_rec["pred"] = tp
                te_rec = te_rec.groupby("record_id").agg(subject_id=("subject_id", "first"), label=("label", "first"), age=("age", "first"), sex=("sex", "first"), pred=("pred", "mean")).reset_index()
                te_rec["bag_corr"] = (te_rec["pred"].to_numpy(float) - te_rec["age"].to_numpy(float)) - bfn(te_rec["age"].to_numpy(float))
                sub = aggregate_strict_subjects(te_rec, ["bag_corr", "pred"]).set_index("subject_id")
                y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()
                auc = float(roc_auc_score(y_bin, -sub["bag_corr"].to_numpy(float)))
                nm = (te_rec["label"] == "normal").to_numpy()
                mae = float(mean_absolute_error(te_rec["age"].to_numpy(float)[nm], te_rec["pred"].to_numpy(float)[nm]))
                summary_rows.append({"arch": arch, "mode": mode, "seed": seed, "test_normal_mae": round(mae, 3), "test_subj_neg_auc": round(auc, 4)})
                seed_sub_bags.append(sub["bag_corr"])

            ens_bags[mode] = sum(seed_sub_bags) / len(seed_sub_bags)
            y_ref = (sub["label"] == "abnormal").astype(int).to_numpy()

        for comp in ["whiten", "sham"]:
            aa, ab, df_, lo, hi = paired_delta_auc_ci(y_ref, -ens_bags["intact"].to_numpy(float), -ens_bags[comp].to_numpy(float))
            paired_rows.append({
                "arch": arch, "comparison": f"intact_vs_{comp}",
                "auc_intact": round(aa, 4), "auc_comp": round(ab, 4),
                "delta_auc": round(df_, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            })

    pd.DataFrame(summary_rows).to_csv(out_dir / "ep2_whiten_sham_runs.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out_dir / "ep2_paired_delta_ci.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Run knee-identifiability, offset-invariant, direct baseline, and sham whitening analyses.")
    parser.add_argument("--tuab-feat-csv", type=Path, default=WORKDIR / "features" / "tuab_aligned60s_wide.csv")
    parser.add_argument("--cache-dir", type=Path, default=TUAB_RAW_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=WORKDIR / "results" / "sensitivity_and_sham")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_csv(args.tuab_feat_csv)
    run_knee_identifiability_and_fold_cv(df, args.out_dir, n_jobs=args.n_jobs)
    run_direct_baselines_and_offset_invariance(df, args.out_dir, n_jobs=args.n_jobs)
    run_paired_whitening_and_sham(args.tuab_feat_csv, args.cache_dir, args.out_dir, torch.device(args.device))
    print(f"Sensitivity and sham-whitening analyses completed in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
