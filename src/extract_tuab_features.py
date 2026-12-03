"""Extract aligned 60 s fixed/knee spectral parameterization and undecomposed baselines on TUAB."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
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
from scipy.signal import welch
from specparam import SpectralModel

CANONICAL_CHANNELS = [
    "fp1", "fp2", "f3", "f4", "c3", "c4", "p3", "p4", "o1", "o2",
    "f7", "f8", "t3", "t4", "t5", "t6", "fz", "cz", "pz", "a1", "a2",
]

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

PSD_BIN_EDGES = [(float(f), float(f + 2)) for f in range(1, 45, 2)]  # 22 bins: [1,3), ..., [43,45)


def finite_or_nan(val) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else np.nan
    except Exception:
        return np.nan


def extract_spectrum_features(freqs: np.ndarray, psd: np.ndarray, do_knee: bool = True) -> dict[str, float]:
    out: dict[str, float] = {}
    p = np.maximum(np.asarray(psd, dtype=np.float64), 1e-30)
    mask_1_45 = (freqs >= 1.0) & (freqs <= 45.0)
    f_sub = freqs[mask_1_45]
    p_sub = p[mask_1_45]

    # --- Undecomposed conventional spectral features ---
    total_pow = float(np.trapezoid(p_sub, f_sub)) if hasattr(np, "trapezoid") else float(np.trapz(p_sub, f_sub))
    total_pow = max(total_pow, 1e-30)
    out["logbp_total"] = math.log10(total_pow)

    bp_abs = {}
    for bname, (lo, hi) in BANDS.items():
        bm = (f_sub >= lo) & (f_sub < hi if hi < 45.0 else f_sub <= hi)
        bp = float(np.trapezoid(p_sub[bm], f_sub[bm])) if hasattr(np, "trapezoid") else float(np.trapz(p_sub[bm], f_sub[bm]))
        bp = max(bp, 1e-30)
        bp_abs[bname] = bp
        out[f"logbp_{bname}"] = math.log10(bp)
        out[f"relbp_{bname}"] = bp / total_pow

    out["tbr"] = math.log10(bp_abs["theta"] / bp_abs["beta"])
    out["dar"] = math.log10(bp_abs["delta"] / bp_abs["alpha"])

    # Spectral entropy & spectral edge frequencies (SEF50, SEF90)
    p_norm = p_sub / max(float(p_sub.sum()), 1e-30)
    ent = -float(np.sum(p_norm * np.log2(np.maximum(p_norm, 1e-30)))) / math.log2(len(p_norm))
    out["spec_entropy"] = ent
    cdf = np.cumsum(p_norm)
    out["sef50"] = float(f_sub[min(int(np.searchsorted(cdf, 0.50)), len(f_sub) - 1)])
    out["sef90"] = float(f_sub[min(int(np.searchsorted(cdf, 0.90)), len(f_sub) - 1)])

    # 2 Hz binned log10-PSD
    for idx, (lo, hi) in enumerate(PSD_BIN_EDGES, start=1):
        bm = (f_sub >= lo) & (f_sub < hi if hi < 45.0 else f_sub <= hi)
        out[f"psd_bin_{idx:02d}"] = float(np.mean(np.log10(p_sub[bm]))) if bm.any() else np.nan

    # --- specparam fixed mode ---
    try:
        sm = SpectralModel(
            aperiodic_mode="fixed",
            peak_width_limits=(1.0, 8.0),
            max_n_peaks=6,
            min_peak_height=0.05,
            verbose=False,
        )
        sm.fit(f_sub, p_sub, [1.0, 45.0])
        ap = sm.get_params("aperiodic")
        peaks = sm.get_params("peak")
        out["aperiodic_offset"] = finite_or_nan(ap[0])
        out["aperiodic_exponent"] = finite_or_nan(ap[1])
        out["fit_r_squared"] = finite_or_nan(sm.get_metrics("gof", "rsquared"))
        out["fit_error_mae"] = finite_or_nan(sm.get_metrics("error", "mae"))
        if peaks is not None and peaks.ndim == 1 and peaks.size == 3:
            peaks = peaks.reshape(1, 3)
        n_peaks = 0 if (peaks is None or peaks.size == 0) else int(peaks.shape[0])
        out["n_peaks"] = float(n_peaks)

        for bname, (lo, hi) in BANDS.items():
            bpeaks = []
            if n_peaks > 0:
                for pk in peaks:
                    cf, amp, bw = finite_or_nan(pk[0]), finite_or_nan(pk[1]), finite_or_nan(pk[2])
                    if not (math.isnan(cf) or math.isnan(amp) or math.isnan(bw)) and (lo <= cf < hi):
                        bpeaks.append((cf, amp, bw))
            if bpeaks:
                cf, amp, bw = max(bpeaks, key=lambda x: x[1])
            else:
                cf, amp, bw = np.nan, np.nan, np.nan
            out[f"{bname}_cf"] = cf
            out[f"{bname}_amp"] = amp
            out[f"{bname}_bw"] = bw
    except Exception:
        for k in ["aperiodic_offset", "aperiodic_exponent", "fit_r_squared", "fit_error_mae", "n_peaks"]:
            out[k] = np.nan
        for bname in BANDS:
            out[f"{bname}_cf"] = np.nan
            out[f"{bname}_amp"] = np.nan
            out[f"{bname}_bw"] = np.nan

    # --- specparam knee mode ---
    if do_knee:
        try:
            smk = SpectralModel(
                aperiodic_mode="knee",
                peak_width_limits=(1.0, 8.0),
                max_n_peaks=6,
                min_peak_height=0.05,
                verbose=False,
            )
            smk.fit(f_sub, p_sub, [1.0, 45.0])
            apk = smk.get_params("aperiodic")
            k_off = finite_or_nan(apk[0])
            k_param = finite_or_nan(apk[1])
            k_exp = finite_or_nan(apk[2])
            k_freq = (k_param ** (1.0 / k_exp)) if (not math.isnan(k_param) and not math.isnan(k_exp) and k_param > 0 and k_exp > 0.1) else np.nan
            out["knee_offset"] = k_off
            out["knee_param"] = k_param
            out["knee_freq"] = finite_or_nan(k_freq)
            out["knee_exponent"] = k_exp
            out["knee_r_squared"] = finite_or_nan(smk.get_metrics("gof", "rsquared"))
            out["knee_error_mae"] = finite_or_nan(smk.get_metrics("error", "mae"))
        except Exception:
            for k in ["knee_offset", "knee_param", "knee_freq", "knee_exponent", "knee_r_squared", "knee_error_mae"]:
                out[k] = np.nan

    return out


_G_CACHE_PATH = None
_G_SHAPE = None
_G_SFREQ = 100.0
_G_DO_KNEE = True


def _init_worker(cache_path: str, shape: tuple[int, int, int], sfreq: float, do_knee: bool):
    global _G_CACHE_PATH, _G_SHAPE, _G_SFREQ, _G_DO_KNEE
    _G_CACHE_PATH = cache_path
    _G_SHAPE = shape
    _G_SFREQ = sfreq
    _G_DO_KNEE = do_knee


def _process_record_chunk(task):
    rec_meta, seg_indices = task
    mm = np.memmap(_G_CACHE_PATH, mode="r", dtype="float32", shape=_G_SHAPE)
    n_ch = _G_SHAPE[1]

    # Collect per-channel metric lists across segments
    ch_accum: list[dict[str, list[float]]] = [{} for _ in range(n_ch)]
    clip_fracs = []
    high_ratio_vals = []

    for sidx in seg_indices:
        x = np.asarray(mm[sidx], dtype=np.float64)  # (21, 6000)
        clip_fracs.append(float(np.mean(np.abs(x) >= 499.0)))
        freqs, psds = welch(x, fs=_G_SFREQ, nperseg=400, noverlap=200, axis=1)
        m_hi = (freqs >= 40.0) & (freqs <= 45.0)
        m_mid = (freqs >= 20.0) & (freqs <= 30.0)
        hi_r = float(np.mean(psds[:, m_hi]) / max(float(np.mean(psds[:, m_mid])), 1e-30))
        high_ratio_vals.append(hi_r)
        for ci in range(n_ch):
            feats = extract_spectrum_features(freqs, psds[ci], do_knee=_G_DO_KNEE)
            acc = ch_accum[ci]
            for k, v in feats.items():
                acc.setdefault(k, []).append(v)

    row = dict(rec_meta)
    row["art_clip_frac"] = float(np.mean(clip_fracs))
    row["art_high_mid_ratio"] = float(np.mean(high_ratio_vals))

    fp_deltas = []
    emg_gammas = []
    for ci, ch_name in enumerate(CANONICAL_CHANNELS):
        for k, vals in ch_accum[ci].items():
            arr = np.asarray(vals, dtype=np.float64)
            valid = arr[np.isfinite(arr)]
            val = float(np.mean(valid)) if valid.size > 0 else np.nan
            row[f"{ch_name}_{k}_mean"] = val
            if k == "relbp_delta" and ch_name in ("fp1", "fp2") and math.isfinite(val):
                fp_deltas.append(val)
            if k == "relbp_gamma" and math.isfinite(val):
                emg_gammas.append(val)

    row["art_eog_fp_delta_ratio"] = float(np.mean(fp_deltas)) if fp_deltas else np.nan
    row["art_emg_gamma_ratio"] = float(np.mean(emg_gammas)) if emg_gammas else np.nan
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=TUAB_RAW_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--result-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit-records", type=int, default=None)
    parser.add_argument("--no-knee", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    meta = json.loads((args.cache_dir / "tuab_raw_cache_metadata.json").read_text())
    shape = tuple(int(v) for v in meta["shape"])
    sfreq = float(meta["target_sfreq"])
    cache_path = str(args.cache_dir / "tuab_raw_segments_float32.dat")
    seg_df = pd.read_csv(args.cache_dir / "tuab_segment_index.csv")
    seg_df["seg_row_idx"] = np.arange(len(seg_df), dtype=int)

    tasks = []
    for rec_id, grp in seg_df.groupby("record_id", sort=False):
        first = grp.iloc[0]
        rec_meta = {
            "record_id": str(rec_id),
            "subject_id": str(first["subject_id"]),
            "analysis_split": str(first["analysis_split"]),
            "source_split": str(first["source_split"]) if ("source_split" in grp.columns and pd.notna(first["source_split"])) else ("eval" if str(first["analysis_split"]) == "test" else "train"),
            "label": str(first["label"]),
            "age": int(first["age"]),
            "sex": str(first["sex"]),
            "n_segments": int(len(grp)),
        }
        tasks.append((rec_meta, grp["seg_row_idx"].tolist()))

    if args.limit_records is not None:
        tasks = tasks[: args.limit_records]

    print(f"[TUAB-Extract] Processing {len(tasks)} TUAB records from {cache_path} (shape={shape}) with {args.workers} workers, knee={not args.no_knee}", flush=True)

    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(cache_path, shape, sfreq, not args.no_knee),
    ) as ex:
        for i, row in enumerate(ex.map(_process_record_chunk, tasks, chunksize=8), start=1):
            rows.append(row)
            if i % 200 == 0 or i == len(tasks):
                dt = time.time() - t0
                rate = i / max(dt, 1e-6)
                eta = (len(tasks) - i) / max(rate, 1e-6)
                print(f"[TUAB-Extract] {i}/{len(tasks)} records ({rate:.2f} rec/s, elapsed={dt/60:.1f}m, eta={eta/60:.1f}m)", flush=True)

    out_df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.result_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_smoke{args.limit_records}" if args.limit_records else ""
    csv_path = args.out_dir / f"tuab_aligned60s_wide{suffix}.csv"
    pq_path = args.out_dir / f"tuab_aligned60s_wide{suffix}.parquet"
    out_df.to_csv(csv_path, index=False)
    try:
        out_df.to_parquet(pq_path, index=False)
    except Exception as exc:
        print(f"[TUAB-Extract] parquet optional write skipped: {exc}", flush=True)

    r2_cols = [c for c in out_df.columns if c.endswith("_fit_r_squared_mean")]
    kr2_cols = [c for c in out_df.columns if c.endswith("_knee_r_squared_mean")]
    summary = {
        "n_records": int(len(out_df)),
        "n_subjects": int(out_df["subject_id"].nunique()),
        "n_columns": int(out_df.shape[1]),
        "fixed_mean_r2": float(np.nanmean(out_df[r2_cols].to_numpy(float))) if r2_cols else None,
        "knee_mean_r2": float(np.nanmean(out_df[kr2_cols].to_numpy(float))) if kr2_cols else None,
        "elapsed_sec": round(time.time() - t0, 2),
        "csv_path": str(csv_path),
    }
    (args.result_dir / f"tuab_aligned60s_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[TUAB-Extract] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
