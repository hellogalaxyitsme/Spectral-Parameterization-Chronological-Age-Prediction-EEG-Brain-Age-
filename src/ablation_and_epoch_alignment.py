"""Run knee-parameter ablations, sex- and age-matched (+/-5 yr) pair tests, symmetric TDBRAIN CV, and epoch spectral alignment."""
from __future__ import annotations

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


import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tuab_spectral_models import (
    CANONICAL_21,
    RANDOM_STATE,
    STD_19,
    TrainClipper,
    aggregate_strict_subjects,
    bootstrap_auc_ci,
    bootstrap_delta_auc_ci,
    cohens_d,
    delong_paired_test,
    fit_bias_corrector,
    get_feature_cols,
    holm_bonferroni,
    make_reg_pipeline,
)
from src.external_cohort_validation import normalize_subtype
from src.raw_eeg_deep_models import (
    MemmapEEGDataset,
    SEEDS,
    build_model,
    compute_channel_stats,
)

warnings.filterwarnings("ignore")

BASE = WORKSPACE_DIR
OUT_DIR = BASE / "results" / "ablation_and_alignment"


def exact_sex_age_match(df_sub: pd.DataFrame, case_mask: np.ndarray, ctrl_mask: np.ndarray, caliper: float = 5.0):
    """Greedy nearest-neighbor 1:1 matching with exact sex and |age_case - age_ctrl| <= caliper."""
    cases = df_sub[case_mask].copy().reset_index(drop=True)
    ctrls = df_sub[ctrl_mask].copy().reset_index(drop=True)
    used_ctrl = set()
    pairs = []
    # Sort cases deterministically by subject_id
    cases = cases.sort_values("subject_id").reset_index(drop=True)
    ctrls = ctrls.sort_values("subject_id").reset_index(drop=True)
    for ci, crow in cases.iterrows():
        c_age, c_sex = float(crow["age"]), str(crow["sex"])
        best_j, best_diff = None, caliper + 1.0
        for j, hrow in ctrls.iterrows():
            if j in used_ctrl or str(hrow["sex"]) != c_sex:
                continue
            diff = abs(c_age - float(hrow["age"]))
            if diff <= caliper and diff < best_diff:
                best_diff = diff
                best_j = j
        if best_j is not None:
            used_ctrl.add(best_j)
            pairs.append((crow["subject_id"], ctrls.loc[best_j, "subject_id"]))
    return pairs


def fit_logistic_wald(X_df: pd.DataFrame, y: np.ndarray):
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


# ==============================================================================
# PART 1: EVALUATION OF ap_knee RIDGE + MATCHED PAIRS FOR ALL KEY TUAB MODELS
# ==============================================================================
def run_part1_tuab_ablation():
    print("\n================ PART 1: EVALUATION OF ap_knee RIDGE & TUAB MATCHED/DELONG ================", flush=True)
    df60 = pd.read_csv(BASE / "features" / "tuab_aligned60s_wide.csv")
    tr_norm = df60[(df60["analysis_split"] == "train") & (df60["label"] == "normal")].reset_index(drop=True)
    va_norm = df60[(df60["analysis_split"] == "val") & (df60["label"] == "normal")].reset_index(drop=True)
    te_all = df60[df60["analysis_split"] == "test"].reset_index(drop=True)
    te_norm = te_all[te_all["label"] == "normal"].reset_index(drop=True)

    # Fit key aligned 60s tabular models cleanly
    specs = [
        ("ap_knee__ridge", "ap_knee", "ridge"),
        ("ap_per__rf", "ap_per", "rf"),
        ("ap_fixed__rf", "ap_fixed", "rf"),
        ("per__rf", "per", "rf"),
        ("bandpower__rf", "bandpower", "rf"),
        ("psd_bins__rf", "psd_bins", "rf"),
        ("bandpower__ridge", "bandpower", "ridge"),
        ("psd_bins__ridge", "psd_bins", "ridge"),
    ]
    sub_scores = {}
    va_bags_map = {}
    te_bags_map = {}
    for key, fam, est in specs:
        cols = get_feature_cols(df60, fam, CANONICAL_21)
        pipe = make_reg_pipeline(est, n_jobs=6)
        pipe.fit(tr_norm[cols].to_numpy(float), tr_norm["age"].to_numpy(float))
        va_bag = pipe.predict(va_norm[cols].to_numpy(float)) - va_norm["age"].to_numpy(float)
        te_bag = pipe.predict(te_all[cols].to_numpy(float)) - te_all["age"].to_numpy(float)
        fn, _ = fit_bias_corrector(va_norm["age"].to_numpy(float), va_bag, "linear")
        tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
        tmp["bag_corr"] = te_bag - fn(te_all["age"].to_numpy(float))
        sub = aggregate_strict_subjects(tmp, ["bag_corr"]).set_index("subject_id")
        sub_scores[key] = sub["bag_corr"]
        va_bags_map[key] = va_bag
        te_bags_map[key] = te_bag

    # Load 3-seed ensembles of all 4 raw DL architectures
    dl_dir = BASE / "results" / "deep_models" / "subject_preds"
    for arch in ["compact_cnn", "eegnet", "shallow_fbcsp", "resnet_tcn"]:
        dfs = [pd.read_csv(dl_dir / f"{arch}_seed{sd}_test_subjects.csv").set_index("subject_id") for sd in SEEDS]
        sub_scores[f"raw_{arch}_ens"] = sum(d["bag_corr"] for d in dfs) / 3.0

    te_sub = aggregate_strict_subjects(
        te_all, ["art_clip_frac", "art_emg_gamma_ratio", "art_eog_fp_delta_ratio", "art_high_mid_ratio"]
    ).set_index("subject_id")
    common_ids = te_sub.index.intersection(sub_scores["raw_compact_cnn_ens"].index)
    te_sub = te_sub.loc[common_ids]
    y_bin = (te_sub["label"] == "abnormal").astype(int).to_numpy()

    # 1A. Official test paired DeLong (ap_knee__ridge and ap_per__rf vs all comparators)
    dl_pairs = [
        ("ap_knee__ridge", "raw_shallow_fbcsp_ens"),
        ("ap_knee__ridge", "raw_resnet_tcn_ens"),
        ("ap_knee__ridge", "raw_compact_cnn_ens"),
        ("ap_knee__ridge", "raw_eegnet_ens"),
        ("ap_knee__ridge", "ap_per__rf"),
        ("ap_knee__ridge", "ap_fixed__rf"),
        ("ap_knee__ridge", "per__rf"),
        ("ap_knee__ridge", "bandpower__rf"),
        ("ap_knee__ridge", "psd_bins__rf"),
        ("ap_per__rf", "raw_shallow_fbcsp_ens"),
        ("ap_per__rf", "raw_resnet_tcn_ens"),
        ("ap_per__rf", "raw_compact_cnn_ens"),
        ("ap_per__rf", "raw_eegnet_ens"),
    ]
    dl_rows = []
    for ma, mb in dl_pairs:
        sa = -sub_scores[ma].loc[common_ids].to_numpy(float)
        sb = -sub_scores[mb].loc[common_ids].to_numpy(float)
        dl = delong_paired_test(y_bin, sa, sb)
        bt = bootstrap_delta_auc_ci(y_bin, sa, sb, n_boot=2000)
        dl_rows.append({
            "model_a": ma, "model_b": mb, "auc_a": round(dl["auc_a"], 4), "auc_b": round(dl["auc_b"], 4),
            "delta_auc": round(dl["delta_auc"], 4), "ci_lo": round(bt["ci_lo"], 4), "ci_hi": round(bt["ci_hi"], 4),
            "delong_z": round(dl["z"], 3), "delong_p": dl["p"],
        })
    for r, pa in zip(dl_rows, holm_bonferroni([x["delong_p"] for x in dl_rows])):
        r["delong_p_holm"] = pa
    pd.DataFrame(dl_rows).to_csv(OUT_DIR / "part1_tuab_official_delong.csv", index=False)
    print(pd.DataFrame(dl_rows)[["model_a", "model_b", "auc_a", "auc_b", "delta_auc", "delong_p", "delong_p_holm"]].to_string(index=False), flush=True)

    # 1B. Exact-sex 5-yr age-matched official test for all key models
    pairs = exact_sex_age_match(te_sub.reset_index(), (te_sub["label"] == "abnormal").to_numpy(), (te_sub["label"] == "normal").to_numpy(), caliper=5.0)
    abn_ids = [p[0] for p in pairs]
    nor_ids = [p[1] for p in pairs]
    match_rows = []
    for k in ["ap_per__rf", "ap_knee__ridge", "ap_fixed__rf", "per__rf", "bandpower__rf", "psd_bins__rf",
              "raw_shallow_fbcsp_ens", "raw_resnet_tcn_ens", "raw_compact_cnn_ens", "raw_eegnet_ens"]:
        sa = sub_scores[k].loc[abn_ids].to_numpy(float)
        sn = sub_scores[k].loc[nor_ids].to_numpy(float)
        ym = np.concatenate([np.ones(len(sa), dtype=int), np.zeros(len(sn), dtype=int)])
        sm = np.concatenate([-sa, -sn])
        auc, lo, hi = bootstrap_auc_ci(ym, sm, n_boot=2000)
        diffs = sa - sn
        dz = float(diffs.mean() / max(diffs.std(ddof=1), 1e-8))
        _, wp = stats.wilcoxon(diffs)
        match_rows.append({"model": k, "n_pairs": len(pairs), "matched_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "mean_diff_yr": round(float(diffs.mean()), 3), "paired_dz": round(dz, 4), "wilcoxon_p": float(wp)})
    pd.DataFrame(match_rows).to_csv(OUT_DIR / "part1_tuab_matched_all.csv", index=False)
    print("\nTUAB Matched Pairs (n_pairs=" + str(len(pairs)) + "):\n", pd.DataFrame(match_rows).to_string(index=False), flush=True)

    # 1C. Nonlinear age-bias correction & Artifact-proxy sensitivity for ap_knee__ridge
    nl_rows = []
    for method in ["linear", "quadratic", "spline", "lowess"]:
        fn, _ = fit_bias_corrector(va_norm["age"].to_numpy(float), va_bags_map["ap_knee__ridge"], method=method)
        tmp = te_all[["subject_id", "label", "age", "sex"]].copy()
        tmp["bag_corr"] = te_bags_map["ap_knee__ridge"] - fn(te_all["age"].to_numpy(float))
        sub = aggregate_strict_subjects(tmp, ["bag_corr"])
        yb = (sub["label"] == "abnormal").astype(int).to_numpy()
        auc, lo, hi = bootstrap_auc_ci(yb, -sub["bag_corr"].to_numpy(float), n_boot=2000)
        r_post = float(stats.pearsonr(sub["bag_corr"], sub["age"])[0])
        nl_rows.append({"model": "ap_knee__ridge", "bias_method": method, "neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "post_r_age": round(r_post, 4)})
    pd.DataFrame(nl_rows).to_csv(OUT_DIR / "part1_ap_knee_nonlinear_bias.csv", index=False)

    s_knee = sub_scores["ap_knee__ridge"].loc[common_ids].to_numpy(float)
    X_art = pd.DataFrame({
        "neg_bag_z": (-s_knee - np.mean(-s_knee)) / np.std(-s_knee),
        "age_z": (te_sub["age"].to_numpy(float) - te_sub["age"].mean()) / te_sub["age"].std(),
        "sex_m": (te_sub["sex"] == "M").astype(float).to_numpy(),
    })
    for ac in ["art_clip_frac", "art_emg_gamma_ratio", "art_eog_fp_delta_ratio", "art_high_mid_ratio"]:
        v = te_sub[ac].to_numpy(float)
        v = np.where(np.isfinite(v), v, np.nanmedian(v))
        X_art[ac + "_z"] = (v - np.mean(v)) / max(np.std(v), 1e-8)
    art_out = {"base_age_sex": fit_logistic_wald(X_art[["neg_bag_z", "age_z", "sex_m"]], y_bin), "full_with_artifacts": fit_logistic_wald(X_art, y_bin)}
    (OUT_DIR / "part1_ap_knee_artifact_sensitivity.json").write_text(json.dumps(art_out, indent=2) + "\n")

    # 1D. 5-Fold OOF DeLong for ap_knee__ridge vs all others (N=2,260!) + Knee sub-parameter ablation!
    sub_lbl = df60.groupby("subject_id")["label"].nunique()
    pure_subs = sub_lbl[sub_lbl == 1].index
    df_pure = df60[df60["subject_id"].isin(pure_subs)].copy()
    sub_table = df_pure.groupby("subject_id", as_index=False).agg(label=("label", "first"), age=("age", "mean"))
    sub_table["y_bin"] = (sub_table["label"] == "abnormal").astype(int)
    age_q = pd.qcut(sub_table["age"], q=4, labels=False, duplicates="drop")
    strat_key = sub_table["y_bin"].astype(str) + "_" + age_q.astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    sub_to_fold = {sub_table.iloc[i]["subject_id"]: fold for fold, (_, te_i) in enumerate(skf.split(sub_table, strat_key)) for i in te_i}
    df_pure["cv_fold"] = df_pure["subject_id"].map(sub_to_fold)

    oof_specs = [
        ("ap_knee__ridge", get_feature_cols(df_pure, "ap_knee", CANONICAL_21), "ridge"),
        ("ap_per__rf", get_feature_cols(df_pure, "ap_per", CANONICAL_21), "rf"),
        ("ap_fixed__rf", get_feature_cols(df_pure, "ap_fixed", CANONICAL_21), "rf"),
        ("bandpower__rf", get_feature_cols(df_pure, "bandpower", CANONICAL_21), "rf"),
        ("psd_bins__rf", get_feature_cols(df_pure, "psd_bins", CANONICAL_21), "rf"),
        ("psd_bins__ridge", get_feature_cols(df_pure, "psd_bins", CANONICAL_21), "ridge"),
        # Knee parameter ablations (21 features each):
        ("knee_only_offset__ridge", [f"{c}_knee_offset_mean" for c in CANONICAL_21], "ridge"),
        ("knee_only_param__ridge", [f"{c}_knee_param_mean" for c in CANONICAL_21], "ridge"),
        ("knee_only_freq__ridge", [f"{c}_knee_freq_mean" for c in CANONICAL_21], "ridge"),
        ("knee_only_exp__ridge", [f"{c}_knee_exponent_mean" for c in CANONICAL_21], "ridge"),
        ("knee_exp_off__ridge", [f"{c}_{s}_mean" for c in CANONICAL_21 for s in ["knee_offset", "knee_exponent"]], "ridge"),
        ("knee_param_freq__ridge", [f"{c}_{s}_mean" for c in CANONICAL_21 for s in ["knee_param", "knee_freq"]], "ridge"),
    ]
    oof_map = {}
    ab_rows = []
    for key, cols, est in oof_specs:
        parts = []
        for fold in range(5):
            tr_all = df_pure[df_pure["cv_fold"] != fold]
            te_fold = df_pure[df_pure["cv_fold"] == fold].copy()
            tr_n = tr_all[tr_all["label"] == "normal"]
            nsubs = np.sort(tr_n["subject_id"].unique())
            perm = np.random.default_rng(RANDOM_STATE + fold).permutation(nsubs)
            vsubs = set(perm[: max(1, int(round(0.15 * len(perm))))])
            in_tr, in_va = tr_n[~tr_n["subject_id"].isin(vsubs)], tr_n[tr_n["subject_id"].isin(vsubs)]
            pipe = make_reg_pipeline(est, n_jobs=6)
            pipe.fit(in_tr[cols].to_numpy(float), in_tr["age"].to_numpy(float))
            va_bag = pipe.predict(in_va[cols].to_numpy(float)) - in_va["age"].to_numpy(float)
            fn, _ = fit_bias_corrector(in_va["age"].to_numpy(float), va_bag, "linear")
            te_pred = pipe.predict(te_fold[cols].to_numpy(float))
            te_fold["age_pred"] = te_pred
            te_fold["bag_corr"] = (te_pred - te_fold["age"].to_numpy(float)) - fn(te_fold["age"].to_numpy(float))
            parts.append(te_fold[["subject_id", "label", "age", "age_pred", "bag_corr"]])
        oof_rec = pd.concat(parts, ignore_index=True)
        oof_sub = oof_rec.groupby("subject_id", as_index=False).agg(label=("label", "first"), age=("age", "mean"), bag_corr=("bag_corr", "mean"))
        oof_n = oof_rec[oof_rec["label"] == "normal"]
        yb = (oof_sub["label"] == "abnormal").astype(int).to_numpy()
        auc, lo, hi = bootstrap_auc_ci(yb, -oof_sub["bag_corr"].to_numpy(float), n_boot=1000)
        d, dmu, _ = cohens_d(oof_sub.loc[oof_sub["label"] == "abnormal", "bag_corr"].to_numpy(float), oof_sub.loc[oof_sub["label"] == "normal", "bag_corr"].to_numpy(float))
        oof_map[key] = oof_sub.set_index("subject_id")
        ab_rows.append({"model": key, "n_features": len(cols), "oof_normal_mae": round(float(mean_absolute_error(oof_n["age"], oof_n["age_pred"])), 3), "oof_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "cohens_d": round(d, 4)})
    pd.DataFrame(ab_rows).to_csv(OUT_DIR / "part1_ap_knee_5fold_ablation.csv", index=False)
    print("\n5-Fold OOF Knee Ablation (N=2,260):\n", pd.DataFrame(ab_rows).to_string(index=False), flush=True)

    # DeLong on 5-fold OOF for ap_knee__ridge vs others
    oids = oof_map["ap_knee__ridge"].index
    yo = (oof_map["ap_knee__ridge"].loc[oids, "label"] == "abnormal").astype(int).to_numpy()
    odl = []
    for mb in ["ap_per__rf", "ap_fixed__rf", "bandpower__rf", "psd_bins__rf", "psd_bins__ridge"]:
        dl = delong_paired_test(yo, -oof_map["ap_knee__ridge"].loc[oids, "bag_corr"].to_numpy(float), -oof_map[mb].loc[oids, "bag_corr"].to_numpy(float))
        odl.append({"model_a": "ap_knee__ridge", "model_b": mb, "n_subj": len(oids), "auc_a": round(dl["auc_a"], 4), "auc_b": round(dl["auc_b"], 4), "delta_auc": round(dl["delta_auc"], 4), "delong_z": round(dl["z"], 3), "delong_p": dl["p"]})
    for r, pa in zip(odl, holm_bonferroni([x["delong_p"] for x in odl])):
        r["delong_p_holm"] = pa
    pd.DataFrame(odl).to_csv(OUT_DIR / "part1_ap_knee_5fold_delong.csv", index=False)
    print("\n5-Fold OOF DeLong (ap_knee__ridge vs comparators):\n", pd.DataFrame(odl).to_string(index=False), flush=True)

    return sub_scores  # returned for Part 3 spectral-alignment reference!


# ==============================================================================
# PART 2: TDBRAIN V3.1 FORMAL SYMMETRIC EVAL + AGE-MATCHING + DELONG + NATIVE RAW DL
# ==============================================================================
def run_part2_tdbrain_formal():
    print("\n================ PART 2: TDBRAIN V3.1 SYMMETRIC EVAL, AGE-MATCHING, DELONG & NATIVE RAW DL ================", flush=True)
    df = pd.read_csv(BASE / "features" / "tdbrain_19ch_features_wide.csv")
    df["diag_group"] = [normalize_subtype(i, f) for i, f in zip(df["indication"], df["formal_status"])]
    df = df.sort_values(["subject_id", "condition", "session"]).drop_duplicates(subset=["subject_id", "condition"], keep="first").reset_index(drop=True)

    sym_rows = []
    match_rows = []
    delong_rows = []

    for cond in ["restEC", "restEO"]:
        cdf = df[df["condition"] == cond].reset_index(drop=True)
        hc = cdf[cdf["diag_group"] == "HEALTHY"].reset_index(drop=True)
        cases = cdf[cdf["diag_group"].isin(["MDD", "ADHD", "SMC", "OCD", "PARKINSON", "INSOMNIA", "TINNITUS", "OTHER_CLINICAL"])].reset_index(drop=True)
        age_q = pd.qcut(hc["age"], q=4, labels=False, duplicates="drop")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        splits = list(skf.split(hc, age_q))

        # Store per-model subject-level pooled symmetric BAGs (HC gets held-out test fold BAG; cases get mean across the exact same 5 single-fold models AND we also report fold-mean ± SD!)
        # Even better: for strict apples-to-apples pooled AUC & DeLong, assign each case randomly (stratified by subtype+age) to one of the 5 folds so EVERY subject (both HC and Case) is predicted by ONE single fold model!
        case_strat = cases["diag_group"].astype(str) + "_" + pd.qcut(cases["age"], q=3, labels=False, duplicates="drop").astype(str)
        # Fallback if a small subtype has <5 in a stratum
        vc = case_strat.value_counts()
        case_strat = case_strat.where(case_strat.map(vc) >= 5, cases["diag_group"].astype(str))
        c_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        case_splits = [te_i for _, te_i in c_skf.split(cases, case_strat)]

        pooled_bags = {}
        models_spec = [
            ("ap_fixed__ridge", "ap_fixed", "ridge"),
            ("ap_knee__ridge", "ap_knee", "ridge"),
            ("per__ridge", "per", "ridge"),
            ("ap_per__ridge", "ap_per", "ridge"),
            ("ap_per__rf", "ap_per", "rf"),
            ("bandpower__ridge", "bandpower", "ridge"),
            ("psd_bins__ridge", "psd_bins", "ridge"),
        ]

        for mkey, fam, est in models_spec:
            cols = get_feature_cols(cdf, fam, STD_19)
            hc_oof_pred = np.zeros(len(hc))
            hc_oof_bag = np.zeros(len(hc))
            case_oof_bag = np.zeros(len(cases))
            fold_all_aucs = []

            for fi, (tr_val_i, te_i) in enumerate(splits):
                perm = np.random.default_rng(RANDOM_STATE + fi).permutation(tr_val_i)
                n_val = max(15, int(round(0.20 * len(perm))))
                va_i, tr_i = perm[:n_val], perm[n_val:]

                pipe = make_reg_pipeline(est, n_jobs=6)
                pipe.fit(hc.iloc[tr_i][cols].to_numpy(float), hc.iloc[tr_i]["age"].to_numpy(float))
                va_bag = pipe.predict(hc.iloc[va_i][cols].to_numpy(float)) - hc.iloc[va_i]["age"].to_numpy(float)
                fn, _ = fit_bias_corrector(hc.iloc[va_i]["age"].to_numpy(float), va_bag, "linear")

                p_hc = pipe.predict(hc.iloc[te_i][cols].to_numpy(float))
                hc_oof_pred[te_i] = p_hc
                hc_oof_bag[te_i] = (p_hc - hc.iloc[te_i]["age"].to_numpy(float)) - fn(hc.iloc[te_i]["age"].to_numpy(float))

                ci = case_splits[fi]
                p_ca = pipe.predict(cases.iloc[ci][cols].to_numpy(float))
                case_oof_bag[ci] = (p_ca - cases.iloc[ci]["age"].to_numpy(float)) - fn(cases.iloc[ci]["age"].to_numpy(float))

                y_f = np.concatenate([np.zeros(len(te_i), dtype=int), np.ones(len(ci), dtype=int)])
                s_f = np.concatenate([-hc_oof_bag[te_i], -case_oof_bag[ci]])
                fold_all_aucs.append(roc_auc_score(y_f, s_f))

            hc_mae = float(mean_absolute_error(hc["age"], hc_oof_pred))
            hc_r2 = float(r2_score(hc["age"], hc_oof_pred))

            comb = pd.concat([
                hc[["subject_id", "diag_group", "age", "sex"]].assign(bag_corr=hc_oof_bag),
                cases[["subject_id", "diag_group", "age", "sex"]].assign(bag_corr=case_oof_bag),
            ], ignore_index=True)
            pooled_bags[mkey] = comb.set_index("subject_id")["bag_corr"]

            for st in ["ALL_CLINICAL", "MDD", "ADHD", "SMC", "PARKINSON", "OCD"]:
                sub_g = comb if st == "ALL_CLINICAL" else comb[comb["diag_group"].isin(["HEALTHY", st])]
                yb = (sub_g["diag_group"] != "HEALTHY").astype(int).to_numpy()
                sc = -sub_g["bag_corr"].to_numpy(float)
                auc, lo, hi = bootstrap_auc_ci(yb, sc, n_boot=2000)
                d, dmu, _ = cohens_d(sub_g.loc[sub_g["diag_group"] != "HEALTHY", "bag_corr"].to_numpy(float), sub_g.loc[sub_g["diag_group"] == "HEALTHY", "bag_corr"].to_numpy(float))
                sym_rows.append({
                    "condition": cond, "model": mkey, "subtype": st,
                    "hc_mae": round(hc_mae, 3), "hc_r2": round(hc_r2, 3),
                    "n_hc": int((yb == 0).sum()), "n_case": int((yb == 1).sum()),
                    "neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                    "cohens_d": round(d, 4), "delta_mu_yr": round(dmu, 3),
                    "fold_all_auc_mean": round(float(np.mean(fold_all_aucs)), 4) if st == "ALL_CLINICAL" else None,
                    "fold_all_auc_sd": round(float(np.std(fold_all_aucs, ddof=1)), 4) if st == "ALL_CLINICAL" else None,
                })

            # Exact-sex 5-year age-matched pairs on TDBRAIN (restEC & restEO)
            for st in ["ALL_CLINICAL", "MDD", "ADHD", "SMC"]:
                c_mask = (comb["diag_group"] != "HEALTHY").to_numpy() if st == "ALL_CLINICAL" else (comb["diag_group"] == st).to_numpy()
                h_mask = (comb["diag_group"] == "HEALTHY").to_numpy()
                mpairs = exact_sex_age_match(comb, c_mask, h_mask, caliper=5.0)
                if len(mpairs) < 15:
                    continue
                comb_idx = comb.set_index("subject_id")
                sa = comb_idx.loc[[p[0] for p in mpairs], "bag_corr"].to_numpy(float)
                sn = comb_idx.loc[[p[1] for p in mpairs], "bag_corr"].to_numpy(float)
                ym = np.concatenate([np.ones(len(sa), dtype=int), np.zeros(len(sn), dtype=int)])
                auc, lo, hi = bootstrap_auc_ci(ym, np.concatenate([-sa, -sn]), n_boot=1000)
                diffs = sa - sn
                dz = float(diffs.mean() / max(diffs.std(ddof=1), 1e-8))
                _, wp = stats.wilcoxon(diffs)
                match_rows.append({
                    "condition": cond, "model": mkey, "subtype": st, "n_pairs": len(mpairs),
                    "matched_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                    "mean_diff_yr": round(float(diffs.mean()), 3), "paired_dz": round(dz, 4), "wilcoxon_p": float(wp),
                })

        # Native TDBRAIN 19-ch Raw DL (Compact1D-CNN & ResNet1D-TCN) on restEC using EXACT SAME 5-fold symmetric split!
        if cond == "restEC":
            print("  [Part 2B] Training native 19-ch Raw DL (Compact1D-CNN & ResNet1D-TCN) on TDBRAIN restEC HC...", flush=True)
            td_cache_dir = BASE / "features" / "tdbrain_19ch_raw_cache"
            meta = json.loads((td_cache_dir / "tdbrain_19ch_raw_cache_metadata.json").read_text())
            shape = tuple(int(v) for v in meta["shape"])
            cache_path = td_cache_dir / "tdbrain_19ch_raw_segments_float32.dat"
            seg_idx = pd.read_csv(td_cache_dir / "tdbrain_19ch_segment_index.csv")
            seg_idx["seg_row"] = np.arange(len(seg_idx), dtype=int)
            # Keep only exact record_ids present in cdf (first session restEC)
            valid_recs = set(cdf["record_id"])
            seg_ec = seg_idx[seg_idx["record_id"].isin(valid_recs)].copy().reset_index(drop=True)
            sub_to_diag = dict(zip(cdf["subject_id"], cdf["diag_group"]))
            seg_ec["diag_group"] = seg_ec["subject_id"].map(sub_to_diag)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ch19 = np.arange(19, dtype=np.int64)
            all_ages_seg = seg_idx["age"].to_numpy(np.float32)

            for arch in ["compact_cnn", "resnet_tcn"]:
                hc_oof_pred = np.zeros(len(hc))
                hc_oof_bag = np.zeros(len(hc))
                case_oof_bag = np.zeros(len(cases))
                for fi, (tr_val_i, te_i) in enumerate(splits):
                    torch.manual_seed(RANDOM_STATE + fi)
                    np.random.seed(RANDOM_STATE + fi)
                    perm = np.random.default_rng(RANDOM_STATE + fi).permutation(tr_val_i)
                    n_val = max(15, int(round(0.20 * len(perm))))
                    va_i, tr_i = perm[:n_val], perm[n_val:]

                    tr_subs = set(hc.iloc[tr_i]["subject_id"])
                    va_subs = set(hc.iloc[va_i]["subject_id"])
                    te_hc_subs = set(hc.iloc[te_i]["subject_id"])
                    te_ca_subs = set(cases.iloc[case_splits[fi]]["subject_id"])

                    tr_rows = seg_ec[seg_ec["subject_id"].isin(tr_subs)]["seg_row"].to_numpy(np.int64)
                    va_rows = seg_ec[seg_ec["subject_id"].isin(va_subs)]["seg_row"].to_numpy(np.int64)
                    eval_df = seg_ec[seg_ec["subject_id"].isin(te_hc_subs | te_ca_subs)].copy()
                    ev_rows = eval_df["seg_row"].to_numpy(np.int64)

                    t_mean = float(all_ages_seg[tr_rows].mean())
                    t_std = float(max(all_ages_seg[tr_rows].std(), 1.0))
                    ch_mean, ch_std = compute_channel_stats(cache_path, shape, tr_rows, ch19, whiten=False)

                    def mk_ld(idxs, shuf):
                        ds = MemmapEEGDataset(cache_path, shape, idxs, all_ages_seg[idxs], ch19, ch_mean, ch_std, t_mean, t_std, whiten=False)
                        return DataLoader(ds, batch_size=32, shuffle=shuf, num_workers=2, pin_memory=True)

                    tr_ld, va_ld, ev_ld = mk_ld(tr_rows, True), mk_ld(va_rows, False), mk_ld(ev_rows, False)
                    model = build_model(arch, 19).to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
                    loss_fn = nn.SmoothL1Loss(beta=0.5)
                    best_v, best_st, bad = float("inf"), None, 0
                    for ep in range(1, 51):
                        model.train()
                        for xb, yb in tr_ld:
                            opt.zero_grad(set_to_none=True)
                            loss_fn(model(xb.to(device)), yb.to(device)).backward()
                            opt.step()
                        model.eval()
                        vp, vt = [], []
                        with torch.no_grad():
                            for xb, yb in va_ld:
                                vp.append(model(xb.to(device)).cpu().numpy())
                                vt.append(yb.numpy())
                        vmae = float(mean_absolute_error(np.concatenate(vt) * t_std + t_mean, np.concatenate(vp) * t_std + t_mean))
                        if vmae < best_v:
                            best_v = vmae
                            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            bad = 0
                        else:
                            bad += 1
                            if bad >= 10:
                                break
                    if best_st is not None:
                        model.load_state_dict(best_st)
                    model.eval()
                    def pred_ld(ld):
                        ps = []
                        with torch.no_grad():
                            for xb, _ in ld:
                                ps.append(model(xb.to(device)).cpu().numpy())
                        return np.concatenate(ps) * t_std + t_mean

                    va_seg_df = seg_ec[seg_ec["subject_id"].isin(va_subs)].copy()
                    va_seg_df["pred"] = pred_ld(va_ld)
                    va_sub = va_seg_df.groupby("subject_id", as_index=False).agg(age=("age", "mean"), pred=("pred", "mean"))
                    fn, _ = fit_bias_corrector(va_sub["age"].to_numpy(float), (va_sub["pred"] - va_sub["age"]).to_numpy(float), "linear")

                    eval_df["pred"] = pred_ld(ev_ld)
                    ev_sub = eval_df.groupby("subject_id", as_index=False).agg(age=("age", "mean"), pred=("pred", "mean")).set_index("subject_id")
                    for idx_hc in te_i:
                        sid = hc.loc[idx_hc, "subject_id"]
                        p = float(ev_sub.loc[sid, "pred"])
                        a = float(hc.loc[idx_hc, "age"])
                        hc_oof_pred[idx_hc] = p
                        hc_oof_bag[idx_hc] = (p - a) - float(fn([a])[0])
                    for idx_ca in case_splits[fi]:
                        sid = cases.loc[idx_ca, "subject_id"]
                        p = float(ev_sub.loc[sid, "pred"])
                        a = float(cases.loc[idx_ca, "age"])
                        case_oof_bag[idx_ca] = (p - a) - float(fn([a])[0])

                hc_mae = float(mean_absolute_error(hc["age"], hc_oof_pred))
                hc_r2 = float(r2_score(hc["age"], hc_oof_pred))
                comb = pd.concat([
                    hc[["subject_id", "diag_group", "age", "sex"]].assign(bag_corr=hc_oof_bag),
                    cases[["subject_id", "diag_group", "age", "sex"]].assign(bag_corr=case_oof_bag),
                ], ignore_index=True)
                mkey = f"raw_{arch}__native"
                pooled_bags[mkey] = comb.set_index("subject_id")["bag_corr"]
                for st in ["ALL_CLINICAL", "MDD", "ADHD", "SMC", "PARKINSON", "OCD"]:
                    sub_g = comb if st == "ALL_CLINICAL" else comb[comb["diag_group"].isin(["HEALTHY", st])]
                    yb = (sub_g["diag_group"] != "HEALTHY").astype(int).to_numpy()
                    auc, lo, hi = bootstrap_auc_ci(yb, -sub_g["bag_corr"].to_numpy(float), n_boot=2000)
                    d, dmu, _ = cohens_d(sub_g.loc[sub_g["diag_group"] != "HEALTHY", "bag_corr"].to_numpy(float), sub_g.loc[sub_g["diag_group"] == "HEALTHY", "bag_corr"].to_numpy(float))
                    sym_rows.append({
                        "condition": cond, "model": mkey, "subtype": st,
                        "hc_mae": round(hc_mae, 3), "hc_r2": round(hc_r2, 3),
                        "n_hc": int((yb == 0).sum()), "n_case": int((yb == 1).sum()),
                        "neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                        "cohens_d": round(d, 4), "delta_mu_yr": round(dmu, 3),
                        "fold_all_auc_mean": None, "fold_all_auc_sd": None,
                    })
                # Matched pairs for native raw DL
                for st in ["ALL_CLINICAL", "MDD", "ADHD", "SMC"]:
                    c_mask = (comb["diag_group"] != "HEALTHY").to_numpy() if st == "ALL_CLINICAL" else (comb["diag_group"] == st).to_numpy()
                    mpairs = exact_sex_age_match(comb, c_mask, (comb["diag_group"] == "HEALTHY").to_numpy(), caliper=5.0)
                    if len(mpairs) < 15:
                        continue
                    cidx = comb.set_index("subject_id")
                    sa = cidx.loc[[p[0] for p in mpairs], "bag_corr"].to_numpy(float)
                    sn = cidx.loc[[p[1] for p in mpairs], "bag_corr"].to_numpy(float)
                    ym = np.concatenate([np.ones(len(sa), dtype=int), np.zeros(len(sn), dtype=int)])
                    auc, lo, hi = bootstrap_auc_ci(ym, np.concatenate([-sa, -sn]), n_boot=1000)
                    diffs = sa - sn
                    match_rows.append({
                        "condition": cond, "model": mkey, "subtype": st, "n_pairs": len(mpairs),
                        "matched_neg_auc": round(auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                        "mean_diff_yr": round(float(diffs.mean()), 3), "paired_dz": round(float(diffs.mean() / max(diffs.std(ddof=1), 1e-8)), 4),
                        "wilcoxon_p": float(stats.wilcoxon(diffs)[1]),
                    })
                print(f"  [TDBRAIN Native DL] {mkey:22s} HC_MAE={hc_mae:.2f} R2={hc_r2:.3f} ALL_CLINICAL negAUC={sym_rows[-6]['neg_auc']:.4f} [{sym_rows[-6]['ci_lo']:.3f},{sym_rows[-6]['ci_hi']:.3f}]", flush=True)

        # Paired DeLong on TDBRAIN ALL_CLINICAL
        all_ids = pooled_bags["ap_fixed__ridge"].index
        comb_lbl = pd.concat([hc[["subject_id", "diag_group"]], cases[["subject_id", "diag_group"]]]).set_index("subject_id").loc[all_ids]
        y_td = (comb_lbl["diag_group"] != "HEALTHY").astype(int).to_numpy()
        td_pairs = [
            ("ap_fixed__ridge", "ap_per__ridge"),
            ("ap_fixed__ridge", "per__ridge"),
            ("ap_fixed__ridge", "bandpower__ridge"),
            ("ap_fixed__ridge", "psd_bins__ridge"),
        ]
        if cond == "restEC":
            td_pairs.extend([
                ("ap_fixed__ridge", "raw_compact_cnn__native"),
                ("ap_fixed__ridge", "raw_resnet_tcn__native"),
                ("ap_per__ridge", "raw_compact_cnn__native"),
                ("ap_per__ridge", "raw_resnet_tcn__native"),
            ])
        cond_dl = []
        for ma, mb in td_pairs:
            dl = delong_paired_test(y_td, -pooled_bags[ma].loc[all_ids].to_numpy(float), -pooled_bags[mb].loc[all_ids].to_numpy(float))
            cond_dl.append({"condition": cond, "model_a": ma, "model_b": mb, "auc_a": round(dl["auc_a"], 4), "auc_b": round(dl["auc_b"], 4), "delta_auc": round(dl["delta_auc"], 4), "delong_z": round(dl["z"], 3), "delong_p": dl["p"]})
        for r, pa in zip(cond_dl, holm_bonferroni([x["delong_p"] for x in cond_dl])):
            r["delong_p_holm"] = pa
        delong_rows.extend(cond_dl)

    pd.DataFrame(sym_rows).to_csv(OUT_DIR / "part2_tdbrain_symmetric_formal.csv", index=False)
    pd.DataFrame(match_rows).to_csv(OUT_DIR / "part2_tdbrain_age_matched.csv", index=False)
    pd.DataFrame(delong_rows).to_csv(OUT_DIR / "part2_tdbrain_delong.csv", index=False)

    print("\nTDBRAIN restEC ALL_CLINICAL Summary:\n", pd.DataFrame(sym_rows).query("condition=='restEC' and subtype=='ALL_CLINICAL'")[["model", "hc_mae", "hc_r2", "neg_auc", "ci_lo", "ci_hi", "cohens_d"]].to_string(index=False), flush=True)
    print("\nTDBRAIN restEC Age-Matched Summary:\n", pd.DataFrame(match_rows).query("condition=='restEC'")[["model", "subtype", "n_pairs", "matched_neg_auc", "ci_lo", "ci_hi", "wilcoxon_p"]].to_string(index=False), flush=True)
    print("\nTDBRAIN DeLong Summary:\n", pd.DataFrame(delong_rows).to_string(index=False), flush=True)


# ==============================================================================
# PART 3: EPOCH-BY-EPOCH TRAINING TRAJECTORY & SPECTRAL ALIGNMENT (TUAB GPU)
# ==============================================================================
def run_part3_epoch_trajectory(tuab_sub_scores: dict):
    print("\n================ PART 3: EPOCH-BY-EPOCH SPECTRAL ALIGNMENT TRAJECTORY ================", flush=True)
    df60 = pd.read_csv(BASE / "features" / "tuab_aligned60s_wide.csv")
    te_all = df60[df60["analysis_split"] == "test"].copy()
    exp_cols = [f"{c}_aperiodic_exponent_mean" for c in CANONICAL_21]
    off_cols = [f"{c}_aperiodic_offset_mean" for c in CANONICAL_21]
    alp_cols = [f"{c}_alpha_cf_mean" for c in CANONICAL_21]
    te_all["mean_ap_exp"] = te_all[exp_cols].mean(axis=1)
    te_all["mean_ap_off"] = te_all[off_cols].mean(axis=1)
    te_all["mean_alpha_cf"] = te_all[alp_cols].mean(axis=1)
    te_phys = aggregate_strict_subjects(te_all, ["mean_ap_exp", "mean_ap_off", "mean_alpha_cf"]).set_index("subject_id")

    cache_dir = TUAB_RAW_CACHE_DIR
    meta = json.loads((cache_dir / "tuab_raw_cache_metadata.json").read_text())
    shape = tuple(int(v) for v in meta["shape"])
    cache_path = cache_dir / "tuab_raw_segments_float32.dat"
    seg_df = pd.read_csv(cache_dir / "tuab_segment_index.csv")
    ch21 = np.arange(21, dtype=np.int64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_idx = seg_df[(seg_df["analysis_split"] == "train") & (seg_df["label"] == "normal")].index.to_numpy(np.int64)
    va_idx = seg_df[(seg_df["analysis_split"] == "val") & (seg_df["label"] == "normal")].index.to_numpy(np.int64)
    te_idx = seg_df[seg_df["analysis_split"] == "test"].index.to_numpy(np.int64)
    ages = seg_df["age"].to_numpy(np.float32)
    t_mean, t_std = float(ages[tr_idx].mean()), float(max(ages[tr_idx].std(), 1.0))
    ch_mean, ch_std = compute_channel_stats(cache_path, shape, tr_idx, ch21, whiten=False)

    def mk_ld(idxs, shuf):
        ds = MemmapEEGDataset(cache_path, shape, idxs, ages[idxs], ch21, ch_mean, ch_std, t_mean, t_std, whiten=False)
        return DataLoader(ds, batch_size=64, shuffle=shuf, num_workers=4, pin_memory=True)

    tr_ld, va_ld, te_ld = mk_ld(tr_idx, True), mk_ld(va_idx, False), mk_ld(te_idx, False)
    snap_epochs = {1, 2, 4, 8, 12, 16, 24}

    def eval_snapshot(model, arch, seed, ep_label):
        model.eval()
        def pred(ld):
            ps = []
            with torch.no_grad():
                for xb, _ in ld:
                    ps.append(model(xb.to(device, non_blocking=True)).cpu().numpy())
            return np.concatenate(ps) * t_std + t_mean

        va_rec = seg_df.iloc[va_idx][["record_id", "subject_id", "label", "age", "sex"]].copy()
        va_rec["age_pred"] = pred(va_ld)
        va_rec = va_rec.groupby(["record_id", "subject_id", "label", "age", "sex"], as_index=False)["age_pred"].mean()
        va_rec["bag"] = va_rec["age_pred"] - va_rec["age"]

        te_rec = seg_df.iloc[te_idx][["record_id", "subject_id", "label", "age", "sex"]].copy()
        te_rec["age_pred"] = pred(te_ld)
        te_rec = te_rec.groupby(["record_id", "subject_id", "label", "age", "sex"], as_index=False)["age_pred"].mean()
        te_rec["bag"] = te_rec["age_pred"] - te_rec["age"]

        slope, intercept = np.polyfit(va_rec["age"].to_numpy(float), va_rec["bag"].to_numpy(float), 1)
        te_rec["bag_corr"] = te_rec["bag"] - (slope * te_rec["age"] + intercept)
        te_n = te_rec[te_rec["label"] == "normal"]
        mae = float(mean_absolute_error(te_n["age"], te_n["age_pred"]))
        r2 = float(r2_score(te_n["age"], te_n["age_pred"]))

        sub = aggregate_strict_subjects(te_rec, ["bag_corr"]).set_index("subject_id")
        ids = sub.index.intersection(te_phys.index)
        sub = sub.loc[ids]
        yb = (sub["label"] == "abnormal").astype(int).to_numpy()
        bc = sub["bag_corr"].to_numpy(float)
        auc = float(roc_auc_score(yb, -bc))
        d, dmu, _ = cohens_d(bc[yb == 1], bc[yb == 0])
        sd_n = float(np.std(bc[yb == 0], ddof=1))

        # Spectral alignment correlations on held-out test subjects
        r_ap_fixed = float(stats.pearsonr(bc, tuab_sub_scores["ap_fixed__rf"].loc[ids].to_numpy(float))[0])
        r_ap_knee = float(stats.pearsonr(bc, tuab_sub_scores["ap_knee__ridge"].loc[ids].to_numpy(float))[0])
        r_per = float(stats.pearsonr(bc, tuab_sub_scores["per__rf"].loc[ids].to_numpy(float))[0])
        r_ap_per = float(stats.pearsonr(bc, tuab_sub_scores["ap_per__rf"].loc[ids].to_numpy(float))[0])
        # Age-residualized correlation with raw physiological mean aperiodic exponent & alpha CF
        a_vec = te_phys.loc[ids, "age"].to_numpy(float)
        def partial_r(x, y, cov):
            m = np.isfinite(x) & np.isfinite(y) & np.isfinite(cov)
            rx = x[m] - np.polyval(np.polyfit(cov[m], x[m], 1), cov[m])
            ry = y[m] - np.polyval(np.polyfit(cov[m], y[m], 1), cov[m])
            return float(stats.pearsonr(rx, ry)[0])

        pr_exp = partial_r(bc, te_phys.loc[ids, "mean_ap_exp"].to_numpy(float), a_vec)
        pr_off = partial_r(bc, te_phys.loc[ids, "mean_ap_off"].to_numpy(float), a_vec)
        pr_alp = partial_r(bc, te_phys.loc[ids, "mean_alpha_cf"].to_numpy(float), a_vec)

        return {
            "arch": arch, "seed": seed, "epoch_label": str(ep_label),
            "test_normal_mae": round(mae, 3), "test_normal_r2": round(r2, 3),
            "test_subj_neg_auc": round(auc, 4), "cohens_d": round(d, 4),
            "delta_mu_yr": round(dmu, 3), "normal_sd_yr": round(sd_n, 3),
            "r_bag_ap_fixed": round(r_ap_fixed, 4), "r_bag_ap_knee": round(r_ap_knee, 4),
            "r_bag_per": round(r_per, 4), "r_bag_ap_per": round(r_ap_per, 4),
            "partial_r_ap_exp": round(pr_exp, 4), "partial_r_ap_off": round(pr_off, 4), "partial_r_alpha_cf": round(pr_alp, 4),
        }

    traj_rows = []
    for arch in ["compact_cnn", "resnet_tcn"]:
        for sd in SEEDS:
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = build_model(arch, 21).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
            loss_fn = nn.SmoothL1Loss(beta=0.5)
            best_v, best_st, bad, best_ep = float("inf"), None, 0, 0
            for ep in range(1, 61):
                model.train()
                for xb, yb in tr_ld:
                    opt.zero_grad(set_to_none=True)
                    loss_fn(model(xb.to(device, non_blocking=True)), yb.to(device, non_blocking=True)).backward()
                    opt.step()
                model.eval()
                vp, vt = [], []
                with torch.no_grad():
                    for xb, yb in va_ld:
                        vp.append(model(xb.to(device, non_blocking=True)).cpu().numpy())
                        vt.append(yb.numpy())
                vmae = float(mean_absolute_error(np.concatenate(vt) * t_std + t_mean, np.concatenate(vp) * t_std + t_mean))
                if vmae < best_v:
                    best_v = vmae
                    best_ep = ep
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1

                if ep in snap_epochs:
                    row = eval_snapshot(model, arch, sd, ep)
                    traj_rows.append(row)
                if bad >= 10:
                    break

            if best_st is not None:
                model.load_state_dict(best_st)
                row = eval_snapshot(model, arch, sd, "best_converged")
                row["best_epoch"] = best_ep
                traj_rows.append(row)

    tdf = pd.DataFrame(traj_rows)
    tdf.to_csv(OUT_DIR / "part3_epoch_spectral_alignment.csv", index=False)
    print("\nEpoch-by-Epoch Spectral Alignment (3-seed mean):")
    summary = tdf.groupby(["arch", "epoch_label"])[["test_normal_mae", "test_subj_neg_auc", "delta_mu_yr", "normal_sd_yr", "r_bag_ap_fixed", "r_bag_ap_knee", "r_bag_per", "partial_r_ap_exp", "partial_r_alpha_cf"]].mean().round(3)
    print(summary.to_string(), flush=True)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tuab_scores = run_part1_tuab_ablation()
    run_part2_tdbrain_formal()
    run_part3_epoch_trajectory(tuab_scores)
    (OUT_DIR / "ablation_done.flag").write_text(f"DONE in {(time.time()-t0)/60:.1f} min\n")
    print(f"\n[Ablation] ALL ABLATION AND ALIGNMENT EXPERIMENTS COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
