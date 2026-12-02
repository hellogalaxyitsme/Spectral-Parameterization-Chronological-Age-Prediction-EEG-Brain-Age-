# Spectral Parameterization in EEG Brain-Age Modeling

Reproducible analysis code for investigating the dissociation between chronological age prediction accuracy and clinical discrimination across parameterized EEG power spectra, undecomposed spectral baselines, and raw-waveform deep neural networks.

## Repository Structure

```text
.
├── config.py                              # Environment-variable path configuration
├── requirements.txt                       # Python dependencies
└── src/
    ├── extract_tuab_features.py           # Harmonized 60 s spectral parameterization (TUAB)
    ├── extract_external_cohorts.py        # Harmonized feature & raw cache extraction (TDBRAIN V3.1, LEMON)
    ├── tuab_spectral_models.py            # Tabular normative models, 5-fold CV, DeLong, permutation, anomaly & supervised baselines
    ├── external_cohort_validation.py      # Zero-shot lifespan transfer, native TDBRAIN validation, EC/EO stability
    ├── raw_eeg_deep_models.py             # Four raw-EEG deep architectures, 72-run training-regime perturbations, 1/f whitening
    ├── ablation_and_epoch_alignment.py    # Knee-parameter ablations, sex/age (+/-5 yr) matching, symmetric TDBRAIN CV, epoch alignment
    └── sensitivity_and_sham_controls.py   # Knee identifiability, offset-invariant checks, direct spectral baselines, sham-controlled whitening
```

## Public Datasets

This codebase operates on three publicly available resting-state EEG cohorts (downloaded independently under each repository's data-use agreement):

1. **TUAB v3.0.1** (Temple University Hospital Abnormal EEG Corpus): `https://isip.piconepress.com/projects/tuh_eeg/`
2. **TDBRAIN V3.1** (Two Decades Brainclinics Research Archive for Insights in Neurophysiology): `https://brainclinics.com/resources/`
3. **LEMON (MPI-Leipzig Mind-Brain-Body EEG)**: `https://fcp-indi.github.io/docs/latest/user/lemon` (preprocessed EEG archive via MPI-Leipzig / NEMAR `nm000221`)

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

# 7. Run knee-identifiability checks, offset-invariant sensitivity, direct spectral baselines, and sham-controlled whitening
python -m src.sensitivity_and_sham_controls --device cuda
```

## Preprocessing and Modeling Summary

- **Signal harmonization:** 100 Hz resampling, average reference, 1--45 Hz zero-phase FIR bandpass filtering, standardized 60 s segments across canonical 10--20 scalp channels (21 channels on TUAB, 19 shared for TUAB--TDBRAIN, 18 shared for LEMON).
- **Spectral parameterization:** Welch PSD (4 s Hann windows, 50% overlap) parameterized over 1--45 Hz via `specparam` in both fixed mode (offset, exponent) and knee mode (offset, knee parameter, knee frequency, exponent), alongside periodic oscillatory peak descriptors and undecomposed bandpower and 2 Hz log-PSD baselines.
- **Leakage prevention:** All normative regressors, training-fold Winsorizers, feature imputers, and age-bias corrections are fit strictly on normal/healthy training and validation subjects with zero subject overlap across splits.
