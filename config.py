"""Centralized dataset and output path configuration via environment variables."""
from __future__ import annotations

import os
from pathlib import Path

WORKSPACE_DIR = Path(os.environ.get("EEG_BRAINAGE_WORKDIR", "./workspace")).resolve()
FEATURES_DIR = WORKSPACE_DIR / "features"
MODELS_DIR = WORKSPACE_DIR / "models"
RESULTS_DIR = WORKSPACE_DIR / "results"

TUAB_RAW_CACHE_DIR = Path(
    os.environ.get("TUAB_RAW_CACHE_DIR", str(FEATURES_DIR / "tuab_raw_cache"))
).resolve()
TUAB_ORIG120_CSV = Path(
    os.environ.get("TUAB_ORIG120_CSV", str(FEATURES_DIR / "tuab_120s_wide.csv"))
).resolve()
TDBRAIN_ROOT = Path(os.environ.get("TDBRAIN_ROOT", "./data/TDBRAIN_V3_1")).resolve()
TDBRAIN_META_XLSX = Path(
    os.environ.get("TDBRAIN_META_XLSX", "./data/TDBRAIN_participants_V3.xlsx")
).resolve()
LEMON_FIF_DIR = Path(os.environ.get("LEMON_FIF_DIR", "./data/LEMON_preprocessed_fif")).resolve()
LEMON_META_TSV = Path(
    os.environ.get("LEMON_META_TSV", "./data/lemon_participants.tsv")
).resolve()
