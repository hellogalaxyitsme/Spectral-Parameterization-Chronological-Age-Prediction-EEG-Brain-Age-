"""Evaluate zero-shot lifespan transfer, native TDBRAIN models, and EC/EO state stability."""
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
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold

from src.tuab_spectral_models import (
    RANDOM_STATE,
    STD_18,
    STD_19,
    TrainClipper,
    bootstrap_auc_ci,
    cohens_d,
    delong_paired_test,
    fit_bias_corrector,
    get_feature_cols,
    make_reg_pipeline,
)

warnings.filterwarnings("ignore")

TARGET_SUBTYPES = ["MDD", "ADHD", "SMC", "OCD", "PARKINSON", "INSOMNIA", "TINNITUS"]


def normalize_subtype(ind: str, fst: str) -> str:
    ind_u = str(ind).strip().upper()
    fst_u = str(fst).strip().upper()
    if ind_u == "HEALTHY" or fst_u == "HEALTHY":
        return "HEALTHY"
    for st in TARGET_SUBTYPES:
        if ind_u == st or fst_u == st:
            return st
    if ind_u in ("NAN", "UNKNOWN", "") and fst_u in ("NAN", "UNKNOWN", ""):
        return "UNKNOWN"
    return "OTHER_CLINICAL"


def eval_tdbrain_subtypes(sub_df: pd.DataFrame, bag_col: str, tag: str, fam: str, cond: str) -> list[dict]:
    hc = sub_df[sub_df["diag_group"] == "HEALTHY"]
    rows = []
    # Also evaluate pooled ALL_CLINICAL (known clinical diagnoses excluding UNKNOWN) vs HEALTHY
    groups_to_eval = [("ALL_CLINICAL", sub_df["diag_group"].isin(TARGET_SUBTYPES + ["OTHER_CLINICAL"]))]
    for st in TARGET_SUBTYPES:
        groups_to_eval.append((st, sub_df["diag_group"] == st))

    hc_vals = hc[bag_col].to_numpy(float)
    for gname, mask in groups_to_eval:
        grp = sub_df[mask]
        if len(grp) < 10 or len(hc) < 10:
            continue
        g_vals = grp[bag_col].to_numpy(float)
        y_bin = np.concatenate([np.zeros(len(hc_vals), dtype=int), np.ones(len(g_vals), dtype=int)])
        scores = np.concatenate([hc_vals, g_vals])
        auc_pos, pos_lo, pos_hi = bootstrap_auc_ci(y_bin, scores, n_boot=1000)
        auc_neg, neg_lo, neg_hi = bootstrap_auc_ci(y_bin, -scores, n_boot=1000)
        auc_abs, abs_lo, abs_hi = bootstrap_auc_ci(y_bin, np.abs(scores), n_boot=1000)
        d, dmu, psd = cohens_d(g_vals, hc_vals)
        u_stat, mw_p = stats.mannwhitneyu(g_vals, hc_vals, alternative="two-sided")
        rows.append({
            "mode": tag, "condition": cond, "family": fam, "subtype": gname,
            "n_hc": len(hc_vals), "n_case": len(g_vals),
            "hc_mean_age": round(float(hc["age"].mean()), 2),
            "case_mean_age": round(float(grp["age"].mean()), 2),
            "delta_mu_yr": round(dmu, 3),
            "cohens_d": round(d, 4),
            "mw_p": float(mw_p),
            "auc_pos_bag": round(auc_pos, 4), "pos_ci_lo": round(pos_lo, 4), "pos_ci_hi": round(pos_hi, 4),
            "auc_neg_bag": round(auc_neg, 4), "neg_ci_lo": round(neg_lo, 4), "neg_ci_hi": round(neg_hi, 4),
            "auc_abs_bag": round(auc_abs, 4),
        })
    return rows


def run_tdbrain(td_csv: Path, model_dir: Path, out_dir: Path, n_jobs: int):
    df = pd.read_csv(td_csv)
    df["diag_group"] = [normalize_subtype(i, f) for i, f in zip(df["indication"], df["formal_status"])]
    # Keep first session per subject-condition for clean subject-level analysis
    df = df.sort_values(["subject_id", "condition", "session"]).drop_duplicates(subset=["subject_id", "condition"], keep="first").reset_index(drop=True)
    print(f"[Stage:TDBRAIN] Loaded {len(df)} unique subject-condition rows; subjects={df['subject_id'].nunique()}", flush=True)
    print("  diag_group counts (restEC):", df[df["condition"] == "restEC"]["diag_group"].value_counts().to_dict(), flush=True)

    fams = ["ap_fixed", "per", "ap_per", "bandpower", "psd_bins"]
    zs_age_rows = []
    zs_sub_rows = []
    state_rows = []

    # --- A. ZERO-SHOT TRANSFER FROM TUAB 19-CH MODELS ---
    for fam in fams:
        bundle = joblib.load(model_dir / f"tuab_19ch_{fam}_rf.joblib")
        pipe = bundle["pipeline"]
        cols = bundle["features"]
        bparams = bundle["bias_params"]

        ec_df = df[df["condition"] == "restEC"].copy().reset_index(drop=True)
        eo_df = df[df["condition"] == "restEO"].copy().reset_index(drop=True)

        for cond_name, cdf in [("restEC", ec_df), ("restEO", eo_df)]:
            pred = pipe.predict(cdf[cols].to_numpy(float))
            age = cdf["age"].to_numpy(float)
            bag_raw = pred - age
            # Apply TUAB validation-fitted bias correction (strict zero-shot!)
            bag_tuab_corr = bag_raw - (bparams["slope"] * age + bparams["intercept"])
            # Also apply TDBRAIN-healthy linear recalibration (site-offset + slope calibration on HC only)
            hc_mask = cdf["diag_group"] == "HEALTHY"
            hc_corr_fn, _ = fit_bias_corrector(age[hc_mask], bag_raw[hc_mask], method="linear")
            bag_hc_corr = bag_raw - hc_corr_fn(age)

            cdf["age_pred"] = pred
            cdf["bag_raw"] = bag_raw
            cdf["bag_tuab_corr"] = bag_tuab_corr
            cdf["bag_hc_corr"] = bag_hc_corr

            hc = cdf[hc_mask]
            r_hc = float(stats.pearsonr(hc["age"], hc["age_pred"])[0])
            r_all = float(stats.pearsonr(cdf["age"], cdf["age_pred"])[0])
            zs_age_rows.append({
                "mode": "tuab_zeroshot", "condition": cond_name, "family": fam,
                "n_hc": int(len(hc)), "hc_mae": round(float(mean_absolute_error(hc["age"], hc["age_pred"])), 4),
                "hc_r": round(r_hc, 4), "hc_r2": round(float(r2_score(hc["age"], hc["age_pred"])), 4),
                "all_n": int(len(cdf)), "all_mae": round(float(mean_absolute_error(cdf["age"], cdf["age_pred"])), 4),
                "all_r": round(r_all, 4),
            })
            zs_sub_rows.extend(eval_tdbrain_subtypes(cdf, "bag_tuab_corr", "tuab_zeroshot_tuab_bias", fam, cond_name))
            zs_sub_rows.extend(eval_tdbrain_subtypes(cdf, "bag_hc_corr", "tuab_zeroshot_hc_recal", fam, cond_name))

        # Paired EC vs EO stability on subjects having both conditions
        m = ec_df[["subject_id", "diag_group", "age", "age_pred", "bag_tuab_corr"]].merge(
            eo_df[["subject_id", "age_pred", "bag_tuab_corr"]], on="subject_id", suffixes=("_ec", "_eo")
        )
        r_pred = float(stats.pearsonr(m["age_pred_ec"], m["age_pred_eo"])[0])
        r_bag = float(stats.pearsonr(m["bag_tuab_corr_ec"], m["bag_tuab_corr_eo"])[0])
        diff = m["bag_tuab_corr_eo"] - m["bag_tuab_corr_ec"]
        state_rows.append({
            "cohort": "TDBRAIN_zeroshot", "family": fam, "n_paired": int(len(m)),
            "ec_eo_pred_r": round(r_pred, 4), "ec_eo_bag_r": round(r_bag, 4),
            "eo_minus_ec_mean_yr": round(float(diff.mean()), 3),
            "eo_minus_ec_sd_yr": round(float(diff.std(ddof=1)), 3),
            "eo_minus_ec_mae_yr": round(float(np.abs(diff).mean()), 3),
        })

    # --- B. NATIVE TDBRAIN NORMATIVE TRAINING (trained on TDBRAIN HEALTHY only via 5-fold CV for HC + ensemble for cases) ---
    nat_age_rows = []
    nat_sub_rows = []
    for cond_name in ["restEC", "restEO"]:
        cdf = df[df["condition"] == cond_name].copy().reset_index(drop=True)
        hc_df = cdf[cdf["diag_group"] == "HEALTHY"].copy().reset_index(drop=True)
        case_df = cdf[cdf["diag_group"] != "HEALTHY"].copy().reset_index(drop=True)

        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        for fam in ["ap_fixed", "ap_knee", "per", "ap_per", "bandpower", "psd_bins"]:
            cols = get_feature_cols(cdf, fam, STD_19)
            for est_name in ["rf", "ridge", "xgb"]:
                hc_oof_pred = np.zeros(len(hc_df), dtype=float)
                case_fold_preds = np.zeros((5, len(case_df)), dtype=float)

                for fi, (tr_i, va_i) in enumerate(kf.split(hc_df)):
                    pipe = make_reg_pipeline(est_name, n_jobs=n_jobs)
                    pipe.fit(hc_df.iloc[tr_i][cols].to_numpy(float), hc_df.iloc[tr_i]["age"].to_numpy(float))
                    hc_oof_pred[va_i] = pipe.predict(hc_df.iloc[va_i][cols].to_numpy(float))
                    case_fold_preds[fi] = pipe.predict(case_df[cols].to_numpy(float))

                hc_bag_raw = hc_oof_pred - hc_df["age"].to_numpy(float)
                case_pred = case_fold_preds.mean(axis=0)
                case_bag_raw = case_pred - case_df["age"].to_numpy(float)

                # Fit linear age-bias correction strictly on HC out-of-fold BAGs
                corr_fn, _ = fit_bias_corrector(hc_df["age"].to_numpy(float), hc_bag_raw, method="linear")
                hc_eval = hc_df[["subject_id", "diag_group", "age", "sex"]].copy()
                hc_eval["bag_corr"] = hc_bag_raw - corr_fn(hc_df["age"].to_numpy(float))
                case_eval = case_df[["subject_id", "diag_group", "age", "sex"]].copy()
                case_eval["bag_corr"] = case_bag_raw - corr_fn(case_df["age"].to_numpy(float))
                comb = pd.concat([hc_eval, case_eval], ignore_index=True)

                mae = float(mean_absolute_error(hc_df["age"], hc_oof_pred))
                r2 = float(r2_score(hc_df["age"], hc_oof_pred))
                r_hc = float(stats.pearsonr(hc_df["age"], hc_oof_pred)[0])
                nat_age_rows.append({
                    "mode": f"tdbrain_native_{est_name}", "condition": cond_name, "family": fam,
                    "n_hc": len(hc_df), "hc_oof_mae": round(mae, 4), "hc_oof_r": round(r_hc, 4), "hc_oof_r2": round(r2, 4),
                })
                nat_sub_rows.extend(eval_tdbrain_subtypes(comb, "bag_corr", f"tdbrain_native_{est_name}", fam, cond_name))

    pd.DataFrame(zs_age_rows).to_csv(out_dir / "ext_tdbrain_zeroshot_age.csv", index=False)
    pd.DataFrame(zs_sub_rows).to_csv(out_dir / "ext_tdbrain_zeroshot_subtypes.csv", index=False)
    pd.DataFrame(nat_age_rows).to_csv(out_dir / "ext_tdbrain_native_age.csv", index=False)
    pd.DataFrame(nat_sub_rows).to_csv(out_dir / "ext_tdbrain_native_subtypes.csv", index=False)
    return state_rows


def run_lemon(lemon_csv: Path, model_dir: Path, out_dir: Path):
    df = pd.read_csv(lemon_csv)
    df = df[df["age"].notna()].copy().reset_index(drop=True)
    print(f"[Stage:LEMON] Loaded {len(df)} age-valid rows; subjects={df['subject_id'].nunique()}", flush=True)
    fams = ["ap_fixed", "per", "ap_per", "bandpower", "psd_bins"]
    age_rows = []
    state_rows = []

    for fam in fams:
        bundle = joblib.load(model_dir / f"tuab_18ch_{fam}_rf.joblib")
        pipe = bundle["pipeline"]
        cols = bundle["features"]
        bparams = bundle["bias_params"]

        cond_dfs = {}
        for cond in ["EC", "EO"]:
            cdf = df[df["condition"] == cond].copy().reset_index(drop=True)
            pred = pipe.predict(cdf[cols].to_numpy(float))
            age = cdf["age"].to_numpy(float)
            bag_raw = pred - age
            bag_corr = bag_raw - (bparams["slope"] * age + bparams["intercept"])
            cdf["age_pred"] = pred
            cdf["bag_raw"] = bag_raw
            cdf["bag_corr"] = bag_corr
            cond_dfs[cond] = cdf

            r_val = float(stats.pearsonr(age, pred)[0])
            rho_val = float(stats.spearmanr(age, pred)[0])
            mae = float(mean_absolute_error(age, pred))
            # Young (<40) vs Older (>=55) separation by predicted age
            yo = cdf[cdf["age_group"].isin(["young", "older"])]
            y_old = (yo["age_group"] == "older").astype(int).to_numpy()
            auc_yo, lo_yo, hi_yo = bootstrap_auc_ci(y_old, yo["age_pred"].to_numpy(float), n_boot=1000)
            age_rows.append({
                "cohort": "LEMON_zeroshot", "condition": cond, "family": fam, "n_subj": len(cdf),
                "mae_vs_bin_mid": round(mae, 4), "pearson_r": round(r_val, 4), "spearman_rho": round(rho_val, 4),
                "young_vs_older_auc": round(auc_yo, 4), "yo_ci_lo": round(lo_yo, 4), "yo_ci_hi": round(hi_yo, 4),
                "young_pred_mean": round(float(yo.loc[yo["age_group"] == "young", "age_pred"].mean()), 2),
                "older_pred_mean": round(float(yo.loc[yo["age_group"] == "older", "age_pred"].mean()), 2),
            })

        # Paired EC vs EO stability
        m = cond_dfs["EC"][["subject_id", "age_group", "age", "age_pred", "bag_corr"]].merge(
            cond_dfs["EO"][["subject_id", "age_pred", "bag_corr"]], on="subject_id", suffixes=("_ec", "_eo")
        )
        r_pred = float(stats.pearsonr(m["age_pred_ec"], m["age_pred_eo"])[0])
        r_bag = float(stats.pearsonr(m["bag_corr_ec"], m["bag_corr_eo"])[0])
        diff = m["bag_corr_eo"] - m["bag_corr_ec"]
        state_rows.append({
            "cohort": "LEMON_zeroshot", "family": fam, "n_paired": int(len(m)),
            "ec_eo_pred_r": round(r_pred, 4), "ec_eo_bag_r": round(r_bag, 4),
            "eo_minus_ec_mean_yr": round(float(diff.mean()), 3),
            "eo_minus_ec_sd_yr": round(float(diff.std(ddof=1)), 3),
            "eo_minus_ec_mae_yr": round(float(np.abs(diff).mean()), 3),
        })

    pd.DataFrame(age_rows).to_csv(out_dir / "ext_lemon_zeroshot_age.csv", index=False)
    return state_rows


def compute_tdbrain_state_only(td_csv: Path, model_dir: Path) -> list[dict]:
    df = pd.read_csv(td_csv)
    df = df.sort_values(["subject_id", "condition", "session"]).drop_duplicates(subset=["subject_id", "condition"], keep="first").reset_index(drop=True)
    state_rows = []
    for fam in ["ap_fixed", "per", "ap_per", "bandpower", "psd_bins"]:
        bundle = joblib.load(model_dir / f"tuab_19ch_{fam}_rf.joblib")
        pipe, cols, bparams = bundle["pipeline"], bundle["features"], bundle["bias_params"]
        ec_df = df[df["condition"] == "restEC"].copy().reset_index(drop=True)
        eo_df = df[df["condition"] == "restEO"].copy().reset_index(drop=True)
        for cdf in (ec_df, eo_df):
            pred = pipe.predict(cdf[cols].to_numpy(float))
            age = cdf["age"].to_numpy(float)
            cdf["age_pred"] = pred
            cdf["bag_tuab_corr"] = (pred - age) - (bparams["slope"] * age + bparams["intercept"])
        m = ec_df[["subject_id", "age_pred", "bag_tuab_corr"]].merge(
            eo_df[["subject_id", "age_pred", "bag_tuab_corr"]], on="subject_id", suffixes=("_ec", "_eo")
        )
        diff = m["bag_tuab_corr_eo"] - m["bag_tuab_corr_ec"]
        state_rows.append({
            "cohort": "TDBRAIN_zeroshot", "family": fam, "n_paired": int(len(m)),
            "ec_eo_pred_r": round(float(stats.pearsonr(m["age_pred_ec"], m["age_pred_eo"])[0]), 4),
            "ec_eo_bag_r": round(float(stats.pearsonr(m["bag_tuab_corr_ec"], m["bag_tuab_corr_eo"])[0]), 4),
            "eo_minus_ec_mean_yr": round(float(diff.mean()), 3),
            "eo_minus_ec_sd_yr": round(float(diff.std(ddof=1)), 3),
            "eo_minus_ec_mae_yr": round(float(np.abs(diff).mean()), 3),
        })
    return state_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tdbrain-csv", type=Path, default=(FEATURES_DIR / "tdbrain_19ch_features_wide.csv"))
    parser.add_argument("--lemon-csv", type=Path, default=(FEATURES_DIR / "lemon_18ch_features_wide.csv"))
    parser.add_argument("--model-dir", type=Path, default=(MODELS_DIR / "tuab_tabular"))
    parser.add_argument("--out-dir", type=Path, default=(RESULTS_DIR / "external_validation"))
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--finish-lemon-and-state", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_state = []
    if args.finish_lemon_and_state:
        if args.tdbrain_csv.exists():
            all_state.extend(compute_tdbrain_state_only(args.tdbrain_csv, args.model_dir))
    else:
        if args.tdbrain_csv.exists():
            all_state.extend(run_tdbrain(args.tdbrain_csv, args.model_dir, args.out_dir, args.n_jobs))
    if args.lemon_csv.exists():
        all_state.extend(run_lemon(args.lemon_csv, args.model_dir, args.out_dir))
    pd.DataFrame(all_state).to_csv(args.out_dir / "ext_ec_eo_state_stability.csv", index=False)
    print("\nEC vs EO State Stability:\n", pd.DataFrame(all_state).to_string(index=False), flush=True)
    print(f"\n[External-Val] ALL DONE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
