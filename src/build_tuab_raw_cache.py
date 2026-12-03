"""Build harmonized 60 s 100 Hz 21-channel TUAB waveform cache from TUAB v3.0.1 EDF files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from config import TUAB_RAW_CACHE_DIR

CANONICAL_EDF_CHANNELS = [
    "EEG FP1-REF", "EEG FP2-REF", "EEG F3-REF", "EEG F4-REF", "EEG C3-REF", "EEG C4-REF",
    "EEG P3-REF", "EEG P4-REF", "EEG O1-REF", "EEG O2-REF", "EEG F7-REF", "EEG F8-REF",
    "EEG T3-REF", "EEG T4-REF", "EEG T5-REF", "EEG T6-REF", "EEG FZ-REF", "EEG CZ-REF",
    "EEG PZ-REF", "EEG A1-REF", "EEG A2-REF",
]


def safe_tmax(start_sec: float, duration_sec: float, sfreq: float) -> float:
    return max(start_sec, start_sec + duration_sec - (1.0 / sfreq))


def preprocess_tuab_segment(
    edf_path: str | Path,
    start_sec: float,
    duration_sec: float = 60.0,
    target_sfreq: float = 100.0,
) -> np.ndarray:
    """Apply 1-45 Hz zero-phase FIR bandpass prior to MNE FFT resampling to 100 Hz and [-500, 500] uV clipping."""
    n_samples = int(round(duration_sec * target_sfreq))
    raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
    missing = [ch for ch in CANONICAL_EDF_CHANNELS if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"Missing canonical channels: {missing}")
    raw.pick(CANONICAL_EDF_CHANNELS)
    sfreq = float(raw.info["sfreq"])
    raw.crop(tmin=start_sec, tmax=safe_tmax(start_sec, duration_sec, sfreq), include_tmax=True)
    raw.load_data(verbose="ERROR")
    raw.filter(l_freq=1.0, h_freq=45.0, verbose="ERROR")
    raw.resample(target_sfreq, npad="auto", verbose="ERROR")
    data = np.clip(raw.get_data() * 1e6, -500.0, 500.0).astype(np.float32)
    if data.shape[1] < n_samples:
        pad = np.zeros((data.shape[0], n_samples - data.shape[1]), dtype=np.float32)
        data = np.concatenate([data, pad], axis=1)
    elif data.shape[1] > n_samples:
        data = data[:, :n_samples]
    return data


def main():
    parser = argparse.ArgumentParser(description="Build TUAB 60 s harmonized float32 waveform cache.")
    parser.add_argument("--metadata-csv", type=Path, required=True, help="CSV with columns: record_id, subject_id, analysis_split, source_split (optional), label, age, sex, edf_path, duration_sec")
    parser.add_argument("--out-dir", type=Path, default=TUAB_RAW_CACHE_DIR)
    parser.add_argument("--n-segments", type=int, default=3)
    parser.add_argument("--segment-duration", type=float, default=60.0)
    parser.add_argument("--sfreq", type=float, default=100.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(args.metadata_csv)
    n_samples = int(round(args.segment_duration * args.sfreq))
    seg_arrays, seg_rows = [], []

    for rec in meta_df.to_dict("records"):
        dur = float(rec["duration_sec"])
        max_start = max(0.0, dur - args.segment_duration)
        starts = [max_start * (i + 1) / (args.n_segments + 1) for i in range(args.n_segments)]
        for s_idx, s_start in enumerate(starts):
            x = preprocess_tuab_segment(rec["edf_path"], s_start, args.segment_duration, args.sfreq)
            seg_arrays.append(x)
            seg_rows.append({
                "record_id": rec["record_id"],
                "subject_id": rec["subject_id"],
                "analysis_split": rec["analysis_split"],
                "source_split": str(rec["source_split"]) if pd.notna(rec.get("source_split")) else ("eval" if rec["analysis_split"] == "test" else "train"),
                "label": rec["label"],
                "age": rec["age"],
                "sex": rec["sex"],
                "segment_idx": s_idx,
                "start_sec": round(s_start, 2),
            })

    arr = np.stack(seg_arrays, axis=0).astype(np.float32)
    mm_path = args.out_dir / "tuab_raw_segments_float32.dat"
    mm = np.memmap(mm_path, mode="w+", dtype="float32", shape=arr.shape)
    mm[:] = arr
    mm.flush()

    pd.DataFrame(seg_rows).to_csv(args.out_dir / "tuab_segment_index.csv", index=False)
    (args.out_dir / "tuab_raw_cache_metadata.json").write_text(json.dumps({
        "shape": list(arr.shape),
        "dtype": "float32",
        "target_sfreq": args.sfreq,
        "segment_duration_sec": args.segment_duration,
        "segments_per_record": args.n_segments,
        "canonical_channels": CANONICAL_EDF_CHANNELS,
    }, indent=2) + "\n")
    print(f"Saved TUAB raw cache: shape={arr.shape} -> {mm_path}")


if __name__ == "__main__":
    main()
