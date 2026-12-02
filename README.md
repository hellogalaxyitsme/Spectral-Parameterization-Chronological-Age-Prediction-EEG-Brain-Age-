# Spectral Parameterization in EEG Brain-Age Modeling

Reproducible analysis code for investigating the dissociation between chronological age prediction accuracy and clinical discrimination across parameterized EEG power spectra, undecomposed spectral baselines, and raw-waveform deep neural networks.

## Repository Structure

```text
.
├── config.py                              # Environment-variable path configuration
├── requirements.txt                       # Python dependencies
└── src/
    ├── build_tuab_raw_cache.py            # Harmonized 60 s 100 Hz 21-channel TUAB waveform cache builder
    ├── extract_tuab_features.py           # Harmonized 60 s spectral parameterization (TUAB)
    ├── extract_external_cohorts.py        # Harmonized feature & raw cache extraction (TDBRAIN V3.1, LEMON)
    ├── tuab_spectral_models.py            # Tabular normative models, 5-fold CV, DeLong, permutation, anomaly & supervised baselines
    ├── external_cohort_validation.py      # Zero-shot lifespan transfer, native TDBRAIN validation, EC/EO stability
    ├── raw_eeg_deep_models.py             # Four raw-EEG deep architectures, 72-run training-regime perturbations, 1/f whitening
    ├── ablation_and_epoch_alignment.py    # Knee-parameter ablations, sex/age (+/-5 yr) matching, symmetric TDBRAIN CV, epoch alignment
    └── sensitivity_and_sham_controls.py   # Knee identifiability, no-indicator checks, direct spectral baselines, magnitude-matched sham whitening
```

## Public Datasets

This codebase operates on three publicly available resting-state EEG cohorts (downloaded independently under each repository's data-use agreement):

1. **TUAB v3.0.1** (Temple University Hospital Abnormal EEG Corpus, `01_tcp_ar` archive montage): `https://isip.piconepress.com/projects/tuh_eeg/`
2. **TDBRAIN V3.1** (Two Decades Brainclinics Research Archive for Insights in Neurophysiology, archive-distributed reference): `https://brainclinics.com/resources/`
3. **LEMON (MPI-Leipzig Mind-Brain-Body EEG)**: `http://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html` (preprocessed resting-state EEG derivatives, NEMAR `nm000179`, distributed as condition-separated `.fif` files after common-average referencing and ICA cleaning)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set dataset and workspace directories via environment variables (or pass explicit CLI flags to each script):

```bash
export EEG_BRAINAGE_WORKDIR=/path/to/workspace
export TUAB_RAW_CACHE_DIR=/path/to/tuab_raw_cache
export TDBRAIN_ROOT=/path/to/TDBRAIN_V3_1
export TDBRAIN_META_XLSX=/path/to/TDBRAIN_participants_V3.xlsx
export LEMON_FIF_DIR=/path/to/LEMON_preprocessed_fif
export LEMON_META_TSV=/path/to/lemon_participants.tsv
```

## Analysis Pipeline

Run each stage sequentially from the repository root:

```bash
# 0. Build harmonized 60 s 100 Hz TUAB waveform cache from TUAB v3.0.1 EDF files
#    tuab_metadata.csv indexes TUAB edf/{train,eval}/{normal,abnormal}/01_tcp_ar/*.edf with columns:
#    record_id, subject_id, analysis_split (train/val from subject-level 85/15 split of official train; test from official eval),
#    source_split (train/eval), label (normal/abnormal), age, sex (parsed from EDF headers), edf_path, duration_sec.
python -m src.build_tuab_raw_cache --metadata-csv /path/to/tuab_metadata.csv

# 1. Extract harmonized 60 s fixed/knee spectral features and undecomposed baselines on TUAB
python -m src.extract_tuab_features --workers 8

# 2. Extract harmonized spectral features and raw waveform caches on TDBRAIN V3.1 and LEMON
python -m src.extract_external_cohorts --cohorts tdbrain lemon --workers 6

# 3. Train TUAB tabular normative models, 5-fold CV, DeLong tests, permutation, and alternative baselines
python -m src.tuab_spectral_models --n-jobs 8

# 4. Run zero-shot healthy lifespan transfer, native TDBRAIN evaluation, and EC/EO state stability
python -m src.external_cohort_validation --n-jobs 8

# 5. Train four raw-EEG deep architectures (3 seeds each), 72-run training perturbations, and 1/f whitening (GPU recommended)
python -m src.raw_eeg_deep_models --device cuda

# 6. Run knee-parameter ablations, sex/age (+/-5 yr) matched-pair tests, symmetric TDBRAIN CV, and epoch alignment
python -m src.ablation_and_epoch_alignment --device cuda

# 7. Run knee-identifiability, no-indicator checks, direct spectral baselines, and magnitude-matched sham whitening
python -m src.sensitivity_and_sham_controls --device cuda
```

## Preprocessing and Modeling Summary

- **Signal harmonization:** Zero-phase FIR bandpass filtering (1--45 Hz) precedes MNE FFT resampling (`npad="auto"`) to 100 Hz (attenuating 50/60 Hz line power without a separate post-resampling notch), retaining each archive's distributed reference, followed by `[-500, 500]` uV clipping and 60 s segmentation across canonical 10--20 scalp channels (21 channels on TUAB, 19 shared for TUAB--TDBRAIN, 18 shared for LEMON). Missing channels (up to 4 in LEMON `.fif`) are zero-filled in raw waveform caches and stored as `NaN` (imputed from training-fold medians) in tabular spectral tables.
- **Spectral parameterization:** Welch PSDs (4 s Hann windows, 50% overlap) are parameterized per channel and 60 s segment over 1--45 Hz via `specparam` (`peak_width_limits=(1.0, 8.0)`, `max_n_peaks=6`, `min_peak_height=0.05`) in fixed and knee modes, then averaged per recording, alongside 16 conventional bandpower descriptors per channel (336 total) and 2 Hz log-PSD bins (462 total).
- **Validation hygiene:** All normative regressors, training-fold Winsorizers, feature imputers, and age-bias corrections are fit strictly on normal/healthy training and independent validation subjects with zero evaluation-subject overlap.
