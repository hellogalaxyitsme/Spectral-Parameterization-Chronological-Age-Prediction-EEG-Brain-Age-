"""Extract harmonized 60 s spectral features and raw waveform caches for TDBRAIN V3.1 and LEMON."""
from __future__ import annotations

import argparse
import glob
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


import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

from src.extract_tuab_features import extract_spectrum_features

# Exact TUAB canonical order for the 19 standard 10-20 scalp channels
# TUAB names: fp1, fp2, f3, f4, c3, c4, p3, p4, o1, o2, f7, f8, t3(t7), t4(t8), t5(p7), t6(p8), fz, cz, pz
STD19_TUAB_ORDER = [
    ("fp1", "Fp1"),
    ("fp2", "Fp2"),
    ("f3", "F3"),
    ("f4", "F4"),
    ("c3", "C3"),
    ("c4", "C4"),
    ("p3", "P3"),
    ("p4", "P4"),
    ("o1", "O1"),
    ("o2", "O2"),
    ("f7", "F7"),
    ("f8", "F8"),
    ("t3", "T7"),
    ("t4", "T8"),
    ("t5", "P7"),
    ("t6", "P8"),
    ("fz", "Fz"),
    ("cz", "Cz"),
    ("pz", "Pz"),
]

STD18_LEMON_ORDER = [pair for pair in STD19_TUAB_ORDER if pair[1] != "T7"]


def segment_starts(raw_duration_sec: float, seg_dur: float, n_segs: int) -> list[float]:
    if raw_duration_sec <= seg_dur:
        return [0.0]
    if n_segs == 2 and raw_duration_sec >= 2 * seg_dur:
        return [0.0, seg_dur]
    max_start = raw_duration_sec - seg_dur
    return [max_start * (i + 1) / (n_segs + 1) for i in range(n_segs)]


def _process_one_recording(task):
    item, ch_pairs, seg_dur, n_segs, target_sfreq, do_knee, is_fif = task
    tuab_names = [p[0] for p in ch_pairs]
    src_names = [p[1] for p in ch_pairs]
    n_samples = int(round(seg_dur * target_sfreq))

    try:
        if is_fif:
            raw = mne.io.read_raw_fif(item["path"], preload=False, verbose="ERROR")
        else:
            raw = mne.io.read_raw_bdf(item["path"], preload=False, verbose="ERROR")

        # Case-insensitive channel lookup; allow missing channels in FIF (bad-channel-dropped LEMON) -> NaN features
        ch_map = {c.lower(): c for c in raw.ch_names}
        present_pairs = [(t, ch_map[s.lower()]) for t, s in ch_pairs if s.lower() in ch_map]
        if len(present_pairs) < (len(ch_pairs) if not is_fif else len(ch_pairs) - 4):
            missing_s = [s for _, s in ch_pairs if s.lower() not in ch_map]
            return None, None, f"too many missing channels: {missing_s}"

        picked = [src for _, src in present_pairs]
        picked_t_idx = {t: idx for idx, (t, _) in enumerate(present_pairs)}
        raw.pick(picked)
        raw.reorder_channels(picked)
        raw.load_data(verbose="ERROR")
        raw.filter(l_freq=1.0, h_freq=45.0, verbose="ERROR")
        if abs(float(raw.info["sfreq"]) - target_sfreq) > 0.1:
            raw.resample(target_sfreq, npad="auto", verbose="ERROR")

        data_present = raw.get_data() * 1e6  # V -> uV
        if np.median(np.std(data_present, axis=1)) > 5000.0:
            data_present = raw.get_data()
        data_present = np.clip(data_present, -500.0, 500.0).astype(np.float32)

        # Map into full canonical channel array (zeros for missing channels in raw cache, NaN in spectral features)
        data_all = np.zeros((len(tuab_names), data_present.shape[1]), dtype=np.float32)
        present_mask = np.zeros(len(tuab_names), dtype=bool)
        for ci, tname in enumerate(tuab_names):
            if tname in picked_t_idx:
                data_all[ci] = data_present[picked_t_idx[tname]]
                present_mask[ci] = True

        dur_sec = data_all.shape[1] / target_sfreq
        starts = segment_starts(dur_sec, seg_dur, n_segs)

        segs_out = []
        ch_accum = [{} for _ in range(len(tuab_names))]
        clip_fracs = []
        high_ratios = []

        for s_start in starts:
            i0 = int(round(s_start * target_sfreq))
            seg = data_all[:, i0 : i0 + n_samples]
            if seg.shape[1] < n_samples:
                pad = np.zeros((seg.shape[0], n_samples - seg.shape[1]), dtype=np.float32)
                seg = np.concatenate([seg, pad], axis=1)
            segs_out.append(seg)

            x64 = seg.astype(np.float64)
            clip_fracs.append(float(np.mean(np.abs(x64[present_mask]) >= 499.0)))
            freqs, psds = welch(x64, fs=target_sfreq, nperseg=400, noverlap=200, axis=1)
            m_hi = (freqs >= 40.0) & (freqs <= 45.0)
            m_mid = (freqs >= 20.0) & (freqs <= 30.0)
            high_ratios.append(float(np.mean(psds[present_mask][:, m_hi]) / max(float(np.mean(psds[present_mask][:, m_mid])), 1e-30)))
            for ci in range(len(tuab_names)):
                if not present_mask[ci]:
                    continue
                feats = extract_spectrum_features(freqs, psds[ci], do_knee=do_knee)
                for k, v in feats.items():
                    ch_accum[ci].setdefault(k, []).append(v)

        row = dict(item)
        row["n_segments"] = len(segs_out)
        row["n_channels_present"] = int(present_mask.sum())
        row["orig_dur_sec"] = round(float(dur_sec), 2)
        row["art_clip_frac"] = float(np.mean(clip_fracs))
        row["art_high_mid_ratio"] = float(np.mean(high_ratios))

        # Ensure all canonical channel columns exist (NaN if missing)
        sample_keys = next((list(acc.keys()) for acc in ch_accum if acc), [])
        fp_deltas, emg_gammas = [], []
        for ci, tname in enumerate(tuab_names):
            acc = ch_accum[ci]
            for k in sample_keys:
                if k in acc:
                    arr = np.asarray(acc[k], dtype=np.float64)
                    valid = arr[np.isfinite(arr)]
                    val = float(np.mean(valid)) if valid.size > 0 else np.nan
                else:
                    val = np.nan
                row[f"{tname}_{k}_mean"] = val
                if k == "relbp_delta" and tname in ("fp1", "fp2") and math.isfinite(val):
                    fp_deltas.append(val)
                if k == "relbp_gamma" and math.isfinite(val):
                    emg_gammas.append(val)
        row["art_eog_fp_delta_ratio"] = float(np.mean(fp_deltas)) if fp_deltas else np.nan
        row["art_emg_gamma_ratio"] = float(np.mean(emg_gammas)) if emg_gammas else np.nan
        return row, np.stack(segs_out, axis=0), None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def build_tdbrain_items() -> list[dict]:
    meta_path = TDBRAIN_META_XLSX
    df = pd.read_excel(meta_path)
    df["sub_id"] = df["TDBRAIN_ID"].astype(str).str.strip()
    meta_map = {}
    for _, r in df.iterrows():
        sid = r["sub_id"]
        if sid not in meta_map:
            age = r["age"]
            if pd.isna(age):
                continue
            sex = "M" if str(r["gender"]).strip() in ("1", "1.0", "M") else ("F" if str(r["gender"]).strip() in ("0", "0.0", "F") else "U")
            ind = str(r["indication"]).strip() if pd.notna(r["indication"]) else "UNKNOWN"
            fst = str(r["formal_status"]).strip() if pd.notna(r["formal_status"]) else "UNKNOWN"
            meta_map[sid] = {
                "age": float(age),
                "sex": sex,
                "indication": ind,
                "formal_status": fst,
            }

    items = []
    root = TDBRAIN_ROOT
    for task_name in ["restEC", "restEO"]:
        files = sorted(glob.glob(str(root / "sub-*" / "ses-*" / "eeg" / f"*task-{task_name}_eeg.bdf")))
        for f in files:
            p = Path(f)
            sub_dir = p.parts[-4]  # sub-87957837
            ses_dir = p.parts[-3]  # ses-1
            raw_id = sub_dir.replace("sub-", "")
            m = meta_map.get(sub_dir) or meta_map.get(raw_id)
            if m is None:
                continue
            items.append(
                {
                    "record_id": f"{sub_dir}_{ses_dir}_{task_name}",
                    "subject_id": sub_dir,
                    "session": ses_dir,
                    "condition": task_name,
                    "age": m["age"],
                    "sex": m["sex"],
                    "indication": m["indication"],
                    "formal_status": m["formal_status"],
                    "path": f,
                }
            )
    return items


def build_lemon_items() -> list[dict]:
    meta = pd.read_csv(LEMON_META_TSV, sep="\t")
    meta_map = {}
    for _, r in meta.iterrows():
        sid = str(r["participant_id"]).strip()
        abin = str(r["age (5-year bins)"]).strip()
        parts = abin.split("-")
        age_mid = 0.5 * (float(parts[0]) + float(parts[1])) if len(parts) == 2 else np.nan
        meta_map[sid] = {
            "age_bin": abin,
            "age": age_mid,
            "age_group": "young" if age_mid < 40 else ("older" if age_mid >= 55 else "mid"),
            "sex": str(r["gender"]).strip(),
        }

    items = []
    fifs = sorted(sorted(str(p) for p in LEMON_FIF_DIR.glob("*.fif")))
    for f in fifs:
        bn = os.path.basename(f)
        sub_id = bn.split("_")[0]
        cond = "EC" if "_EC_" in bn else ("EO" if "_EO_" in bn else "UNK")
        if sub_id not in meta_map:
            continue
        m = meta_map[sub_id]
        items.append(
            {
                "record_id": f"{sub_id}_{cond}",
                "subject_id": sub_id,
                "condition": cond,
                "age": m["age"],
                "age_bin": m["age_bin"],
                "age_group": m["age_group"],
                "sex": m["sex"],
                "path": f,
            }
        )
    return items


def run_cohort(
    name: str,
    items: list[dict],
    ch_pairs: list[tuple[str, str]],
    seg_dur: float,
    n_segs: int,
    is_fif: bool,
    out_dir: Path,
    result_dir: Path,
    workers: int,
    do_knee: bool,
    limit: int | None,
):
    if limit is not None:
        items = items[:limit]
    t0 = time.time()
    n_ch = len(ch_pairs)
    target_sfreq = 100.0
    n_samples = int(round(seg_dur * target_sfreq))
    print(f"[Ext-Extract:{name}] Processing {len(items)} recordings ({n_ch}ch, {n_segs}x{seg_dur}s) with {workers} workers", flush=True)

    tasks = [(it, ch_pairs, seg_dur, n_segs, target_sfreq, do_knee, is_fif) for it in items]
    rows = []
    seg_arrays = []
    seg_index_rows = []
    failures = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (row, segs, err) in enumerate(ex.map(_process_one_recording, tasks, chunksize=4), start=1):
            if err is not None or row is None:
                failures.append({"record_id": items[i - 1]["record_id"], "error": err})
            else:
                rows.append(row)
                for si in range(segs.shape[0]):
                    seg_arrays.append(segs[si])
                    seg_index_rows.append(
                        {
                            "record_id": row["record_id"],
                            "subject_id": row["subject_id"],
                            "condition": row["condition"],
                            "age": row["age"],
                            "sex": row["sex"],
                            "segment_index": si,
                        }
                    )
            if i % 200 == 0 or i == len(items):
                dt = time.time() - t0
                rate = i / max(dt, 1e-6)
                eta = (len(items) - i) / max(rate, 1e-6)
                print(f"[Ext-Extract:{name}] {i}/{len(items)} ok={len(rows)} fail={len(failures)} ({rate:.2f}/s, elapsed={dt/60:.1f}m, eta={eta/60:.1f}m)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_smoke{limit}" if limit else ""

    feat_df = pd.DataFrame(rows)
    csv_path = out_dir / f"{name}_features_wide{suffix}.csv"
    feat_df.to_csv(csv_path, index=False)

    # Save raw memmap cache for DL transfer
    raw_dir = out_dir / f"{name}_raw_cache{suffix}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if seg_arrays:
        stacked = np.stack(seg_arrays, axis=0).astype(np.float32)
        dat_path = raw_dir / f"{name}_raw_segments_float32.dat"
        mm = np.memmap(dat_path, mode="w+", dtype="float32", shape=stacked.shape)
        mm[:] = stacked
        mm.flush()
        pd.DataFrame(seg_index_rows).to_csv(raw_dir / f"{name}_segment_index.csv", index=False)
        (raw_dir / f"{name}_raw_cache_metadata.json").write_text(
            json.dumps(
                {
                    "shape": list(stacked.shape),
                    "dtype": "float32",
                    "channels_tuab_order": [p[0] for p in ch_pairs],
                    "channels_src_order": [p[1] for p in ch_pairs],
                    "target_sfreq": target_sfreq,
                    "segment_duration_sec": seg_dur,
                },
                indent=2,
            )
            + "\n"
        )

    r2_cols = [c for c in feat_df.columns if c.endswith("_fit_r_squared_mean")]
    summary = {
        "cohort": name,
        "n_attempted": len(items),
        "n_ok": len(rows),
        "n_failed": len(failures),
        "n_subjects": int(feat_df["subject_id"].nunique()) if len(feat_df) else 0,
        "n_raw_segments": len(seg_arrays),
        "fixed_mean_r2": float(np.nanmean(feat_df[r2_cols].to_numpy(float))) if r2_cols and len(feat_df) else None,
        "elapsed_sec": round(time.time() - t0, 2),
        "sample_failures": failures[:10],
    }
    (result_dir / f"{name}_extraction_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[Ext-Extract:{name}] DONE:", json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["lemon", "tdbrain", "both"], default="both")
    parser.add_argument("--out-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--result-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-knee", action="store_true")
    args = parser.parse_args()

    if args.cohort in ("lemon", "both"):
        lemon_items = build_lemon_items()
        run_cohort(
            name="lemon_18ch",
            items=lemon_items,
            ch_pairs=STD18_LEMON_ORDER,
            seg_dur=60.0,
            n_segs=3,
            is_fif=True,
            out_dir=args.out_dir,
            result_dir=args.result_dir,
            workers=args.workers,
            do_knee=not args.no_knee,
            limit=args.limit,
        )

    if args.cohort in ("tdbrain", "both"):
        td_items = build_tdbrain_items()
        run_cohort(
            name="tdbrain_19ch",
            items=td_items,
            ch_pairs=STD19_TUAB_ORDER,
            seg_dur=60.0,
            n_segs=2,
            is_fif=False,
            out_dir=args.out_dir,
            result_dir=args.result_dir,
            workers=args.workers,
            do_knee=not args.no_knee,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
