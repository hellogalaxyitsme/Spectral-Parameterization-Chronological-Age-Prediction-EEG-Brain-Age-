"""Train four raw-EEG deep architectures, 72-run training-regime perturbations, and 1/f spectral whitening."""
from __future__ import annotations

import argparse
import json
import math
import time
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
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEEDS = [20260613, 20260614, 20260615]


# --- Architectures ---
class CompactRawAgeCNN(nn.Module):
    def __init__(self, n_channels: int, width_mult: float = 1.0):
        super().__init__()
        c1 = max(8, int(round(32 * width_mult)))
        c2 = max(16, int(round(64 * width_mult)))
        c3 = max(16, int(round(96 * width_mult)))
        c4 = max(16, int(round(128 * width_mult)))
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, c1, kernel_size=25, stride=4, padding=12),
            nn.BatchNorm1d(c1), nn.GELU(), nn.Dropout(0.10),
            nn.Conv1d(c1, c2, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(c2), nn.GELU(), nn.Dropout(0.15),
            nn.Conv1d(c2, c3, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(c3), nn.GELU(), nn.Dropout(0.20),
            nn.Conv1d(c3, c4, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(c4), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(c4, max(16, c4 // 2)), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(max(16, c4 // 2), 1),
        )

    def forward(self, x):
        return self.head(self.net(x)).squeeze(-1)


class EEGNetReg(nn.Module):
    """EEGNet (Lawhern et al. 2018) adapted for 100Hz 60s continuous regression."""
    def __init__(self, n_channels: int, F1: int = 16, D: int = 2, F2: int = 32):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, 51), padding=(0, 25), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 15), padding=(0, 7), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 4))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(F2 * 4, 32), nn.ELU(), nn.Linear(32, 1))

    def forward(self, x):
        # x: (B, C, T) -> (B, 1, C, T)
        h = self.block2(self.block1(x.unsqueeze(1)))
        return self.head(self.pool(h)).squeeze(-1)


class ShallowFBCSPNetReg(nn.Module):
    """ShallowFBCSPNet (Schirrmeister et al. 2017) with squaring + log-mean-pool nonlinearity."""
    def __init__(self, n_channels: int, n_filters: int = 40):
        super().__init__()
        self.temporal = nn.Conv2d(1, n_filters, (1, 25), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(0.30)
        self.adapt = nn.AdaptiveAvgPool2d((1, 8))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n_filters * 8, 64), nn.ELU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))
        h = torch.log(torch.clamp(self.pool(h * h), min=1e-6))
        h = self.adapt(self.drop(h))
        return self.head(h).squeeze(-1)


class DilatedResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, stride: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False) if (in_ch != out_ch or stride != 1) else nn.Identity()

    def forward(self, x):
        h = self.drop(self.act(self.bn1(self.conv1(x))))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResNet1DTCN(nn.Module):
    """Multi-scale dilated residual TCN (Gemein et al. 2024 paradigm)."""
    def __init__(self, n_channels: int, base_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, base_ch, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_ch), nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock(base_ch, base_ch, kernel_size=7, dilation=1, stride=2),
            DilatedResBlock(base_ch, base_ch * 2, kernel_size=7, dilation=2, stride=2),
            DilatedResBlock(base_ch * 2, base_ch * 2, kernel_size=7, dilation=4, stride=2),
            DilatedResBlock(base_ch * 2, base_ch * 4, kernel_size=5, dilation=8, stride=2),
        )
        self.pool_avg = nn.AdaptiveAvgPool1d(1)
        self.pool_max = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 8, base_ch * 2), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(base_ch * 2, 1),
        )

    def forward(self, x):
        h = self.blocks(self.stem(x))
        feat = torch.cat([self.pool_avg(h), self.pool_max(h)], dim=1)
        return self.head(feat).squeeze(-1)


def build_model(arch: str, n_channels: int, width_mult: float = 1.0) -> nn.Module:
    if arch == "compact_cnn":
        return CompactRawAgeCNN(n_channels, width_mult=width_mult)
    elif arch == "eegnet":
        return EEGNetReg(n_channels)
    elif arch == "shallow_fbcsp":
        return ShallowFBCSPNetReg(n_channels)
    elif arch == "resnet_tcn":
        return ResNet1DTCN(n_channels, base_ch=max(16, int(round(32 * width_mult))))
    else:
        raise ValueError(arch)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def whiten_aperiodic_segment(x: np.ndarray, sfreq: float = 100.0) -> np.ndarray:
    """Flatten broadband 1/f log-linear trend per channel in FFT space (1-45 Hz) while preserving phase & periodic peaks."""
    C, T = x.shape
    freqs = np.fft.rfftfreq(T, d=1.0 / sfreq)
    X = np.fft.rfft(x, axis=1)
    mag = np.abs(X)
    mask = (freqs >= 1.0) & (freqs <= 45.0)
    log_f = np.log10(freqs[mask])
    X_out = X.copy()
    for c in range(C):
        log_p = np.log10(np.maximum(mag[c, mask] ** 2, 1e-12))
        slope, intercept = np.polyfit(log_f, log_p, 1)
        # Subtract fitted 1/f log-power slope (keep mean power scale)
        trend_amp = 10.0 ** (0.5 * (slope * log_f + intercept - np.mean(log_p)))
        X_out[c, mask] = X[c, mask] / np.maximum(trend_amp, 1e-6)
    return np.fft.irfft(X_out, n=T, axis=1).astype(np.float32)


class MemmapEEGDataset(Dataset):
    def __init__(self, cache_path: Path, shape: tuple[int, int, int], indices: np.ndarray, ages: np.ndarray,
                 ch_indices: np.ndarray, ch_mean: np.ndarray, ch_std: np.ndarray,
                 t_mean: float, t_std: float, whiten: bool = False):
        self.cache_path = str(cache_path)
        self.shape = shape
        self.indices = indices.astype(np.int64)
        self.ages = ages.astype(np.float32)
        self.ch_indices = ch_indices.astype(np.int64)
        self.ch_mean = ch_mean.astype(np.float32)[:, None]
        self.ch_std = ch_std.astype(np.float32)[:, None]
        self.t_mean = float(t_mean)
        self.t_std = float(t_std)
        self.whiten = whiten
        self._mm = None

    def _data(self):
        if self._mm is None:
            self._mm = np.memmap(self.cache_path, mode="r", dtype="float32", shape=self.shape)
        return self._mm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x = np.asarray(self._data()[self.indices[i]][self.ch_indices], dtype=np.float32)
        if self.whiten:
            x = whiten_aperiodic_segment(x, sfreq=100.0)
        x = (x - self.ch_mean) / self.ch_std
        y = (self.ages[i] - self.t_mean) / self.t_std
        return torch.from_numpy(x.copy()), torch.tensor(y, dtype=torch.float32)


def compute_channel_stats(cache_path: Path, shape: tuple[int, int, int], indices: np.ndarray, ch_indices: np.ndarray, whiten: bool = False):
    mm = np.memmap(cache_path, mode="r", dtype="float32", shape=shape)
    sums = np.zeros(len(ch_indices), dtype=np.float64)
    sumsqs = np.zeros(len(ch_indices), dtype=np.float64)
    cnt = 0
    for idx in indices:
        x = np.asarray(mm[int(idx)][ch_indices], dtype=np.float32)
        if whiten:
            x = whiten_aperiodic_segment(x, sfreq=100.0)
        x64 = x.astype(np.float64)
        sums += x64.sum(axis=1)
        sumsqs += (x64 * x64).sum(axis=1)
        cnt += x64.shape[1]
    mean = sums / cnt
    std = np.sqrt(np.maximum(sumsqs / cnt - mean * mean, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def bootstrap_auc_ci(y_true: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = 20260613):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc, float(lo), float(hi)


def train_and_eval_one(
    arch: str,
    cache_path: Path,
    shape: tuple[int, int, int],
    seg_df: pd.DataFrame,
    ch_indices: np.ndarray,
    seed: int,
    device: torch.device,
    train_frac: float = 1.0,
    max_epochs: int = 60,
    patience: int = 10,
    weight_decay: float = 1e-3,
    lr: float = 1e-3,
    width_mult: float = 1.0,
    whiten: bool = False,
    fixed_epochs: bool = False,
    batch_size: int = 64,
    num_workers: int = 4,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_mask = (seg_df["analysis_split"] == "train") & (seg_df["label"] == "normal")
    va_mask = (seg_df["analysis_split"] == "val") & (seg_df["label"] == "normal")
    te_mask = seg_df["analysis_split"] == "test"

    tr_df = seg_df[tr_mask].copy()
    if train_frac < 1.0:
        # Subsample at SUBJECT level cleanly
        subs = np.sort(tr_df["subject_id"].unique())
        rng = np.random.default_rng(seed)
        keep_n = max(20, int(round(len(subs) * train_frac)))
        keep_subs = set(rng.choice(subs, size=keep_n, replace=False))
        tr_df = tr_df[tr_df["subject_id"].isin(keep_subs)]

    tr_idx = tr_df.index.to_numpy(dtype=np.int64)
    va_idx = seg_df[va_mask].index.to_numpy(dtype=np.int64)
    te_idx = seg_df[te_mask].index.to_numpy(dtype=np.int64)
    ages = seg_df["age"].to_numpy(dtype=np.float32)

    t_mean = float(ages[tr_idx].mean())
    t_std = float(max(ages[tr_idx].std(), 1.0))
    ch_mean, ch_std = compute_channel_stats(cache_path, shape, tr_idx, ch_indices, whiten=whiten)

    def make_loader(idxs, shuffle):
        ds = MemmapEEGDataset(cache_path, shape, idxs, ages[idxs], ch_indices, ch_mean, ch_std, t_mean, t_std, whiten=whiten)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)

    tr_loader = make_loader(tr_idx, True)
    va_loader = make_loader(va_idx, False)
    te_loader = make_loader(te_idx, False)

    model = build_model(arch, len(ch_indices), width_mult=width_mult).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    best_val = float("inf")
    best_state = None
    bad = 0
    epochs_ran = 0

    for ep in range(1, max_epochs + 1):
        epochs_ran = ep
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                vp.append(model(xb.to(device, non_blocking=True)).cpu().numpy())
                vt.append(yb.numpy())
        vp = np.concatenate(vp) * t_std + t_mean
        vt = np.concatenate(vt) * t_std + t_mean
        vmae = float(mean_absolute_error(vt, vp))

        if fixed_epochs:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val = vmae
        else:
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    def predict(loader):
        model.eval()
        ps = []
        with torch.no_grad():
            for xb, _ in loader:
                ps.append(model(xb.to(device, non_blocking=True)).cpu().numpy())
        return np.concatenate(ps) * t_std + t_mean

    va_seg_pred = predict(va_loader)
    te_seg_pred = predict(te_loader)

    # Record-level aggregation
    va_rec = seg_df.iloc[va_idx][["record_id", "subject_id", "label", "age", "sex"]].copy()
    va_rec["age_pred"] = va_seg_pred
    va_rec = va_rec.groupby(["record_id", "subject_id", "label", "age", "sex"], as_index=False)["age_pred"].mean()
    va_rec["bag"] = va_rec["age_pred"] - va_rec["age"]

    te_rec = seg_df.iloc[te_idx][["record_id", "subject_id", "label", "age", "sex"]].copy()
    te_rec["age_pred"] = te_seg_pred
    te_rec = te_rec.groupby(["record_id", "subject_id", "label", "age", "sex"], as_index=False)["age_pred"].mean()
    te_rec["bag"] = te_rec["age_pred"] - te_rec["age"]

    # Validation-fitted linear age-bias correction
    slope, intercept = np.polyfit(va_rec["age"].to_numpy(float), va_rec["bag"].to_numpy(float), 1)
    te_rec["bag_corr"] = te_rec["bag"] - (slope * te_rec["age"] + intercept)

    te_norm = te_rec[te_rec["label"] == "normal"]
    test_mae = float(mean_absolute_error(te_norm["age"], te_norm["age_pred"]))
    test_r2 = float(r2_score(te_norm["age"], te_norm["age_pred"]))
    val_rec_mae = float(mean_absolute_error(va_rec["age"], va_rec["age_pred"]))

    # Strict subject-level test AUC (exclude mixed-label subjects)
    lbl_cnt = te_rec.groupby("subject_id")["label"].nunique()
    pure = lbl_cnt[lbl_cnt == 1].index
    sub = te_rec[te_rec["subject_id"].isin(pure)].groupby("subject_id", as_index=False).agg(
        label=("label", "first"), age=("age", "mean"), bag_corr=("bag_corr", "mean"), bag=("bag", "mean")
    )
    y_bin = (sub["label"] == "abnormal").astype(int).to_numpy()
    neg_auc, lo, hi = bootstrap_auc_ci(y_bin, -sub["bag_corr"].to_numpy(float), n_boot=2000, seed=seed)
    abs_auc, _, _ = bootstrap_auc_ci(y_bin, np.abs(sub["bag_corr"].to_numpy(float)), n_boot=500, seed=seed)

    abn_v = sub.loc[sub["label"] == "abnormal", "bag_corr"].to_numpy(float)
    nor_v = sub.loc[sub["label"] == "normal", "bag_corr"].to_numpy(float)
    dmu = float(abn_v.mean() - nor_v.mean())
    pooled = math.sqrt(((len(abn_v) - 1) * abn_v.var(ddof=1) + (len(nor_v) - 1) * nor_v.var(ddof=1)) / (len(abn_v) + len(nor_v) - 2))
    cohen_d = dmu / pooled if pooled > 0 else 0.0

    metrics = {
        "arch": arch, "n_channels": len(ch_indices), "n_params": n_params, "seed": seed,
        "train_frac": train_frac, "max_epochs": max_epochs, "epochs_ran": epochs_ran,
        "weight_decay": weight_decay, "width_mult": width_mult, "whiten": whiten,
        "val_normal_mae": round(val_rec_mae, 4), "test_normal_mae": round(test_mae, 4), "test_normal_r2": round(test_r2, 4),
        "test_subj_neg_auc": round(neg_auc, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "test_subj_abs_auc": round(abs_auc, 4), "cohens_d": round(cohen_d, 4),
        "delta_mu_yr": round(dmu, 3), "bias_slope": round(float(slope), 4), "bias_intercept": round(float(intercept), 4),
    }
    return metrics, sub, model, {"ch_mean": ch_mean, "ch_std": ch_std, "t_mean": t_mean, "t_std": t_std, "slope": float(slope), "intercept": float(intercept)}


def eval_dl_zeroshot_tdbrain(model: nn.Module, norm_stats: dict, td_cache_dir: Path, td_feat_csv: Path, device: torch.device):
    meta = json.loads((td_cache_dir / "tdbrain_19ch_raw_cache_metadata.json").read_text())
    shape = tuple(int(x) for x in meta["shape"])
    seg_idx = pd.read_csv(td_cache_dir / "tdbrain_19ch_segment_index.csv")
    feat_df = pd.read_csv(td_feat_csv)[["record_id", "indication", "formal_status", "session"]].drop_duplicates("record_id")
    seg_idx = seg_idx.merge(feat_df, on="record_id", how="left")

    ds = MemmapEEGDataset(
        td_cache_dir / "tdbrain_19ch_raw_segments_float32.dat", shape,
        np.arange(len(seg_idx), dtype=np.int64), seg_idx["age"].to_numpy(np.float32),
        np.arange(19, dtype=np.int64), norm_stats["ch_mean"], norm_stats["ch_std"],
        norm_stats["t_mean"], norm_stats["t_std"], whiten=False,
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device, non_blocking=True)).cpu().numpy())
    seg_idx["age_pred"] = np.concatenate(preds) * norm_stats["t_std"] + norm_stats["t_mean"]
    rec = seg_idx.groupby(["record_id", "subject_id", "condition", "age", "sex", "indication", "formal_status"], as_index=False)["age_pred"].mean()
    rec["bag_raw"] = rec["age_pred"] - rec["age"]
    rec["bag_tuab_corr"] = rec["bag_raw"] - (norm_stats["slope"] * rec["age"] + norm_stats["intercept"])
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=TUAB_RAW_CACHE_DIR)
    parser.add_argument("--td-cache-dir", type=Path, default=(FEATURES_DIR / "tdbrain_19ch_raw_cache"))
    parser.add_argument("--td-feat-csv", type=Path, default=(FEATURES_DIR / "tdbrain_19ch_features_wide.csv"))
    parser.add_argument("--out-dir", type=Path, default=(RESULTS_DIR / "deep_models"))
    parser.add_argument("--model-dir", type=Path, default=(MODELS_DIR / "tuab_dl"))
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Deep-Models] Using device={device}", flush=True)
    meta = json.loads((args.cache_dir / "tuab_raw_cache_metadata.json").read_text())
    shape = tuple(int(v) for v in meta["shape"])
    cache_path = args.cache_dir / "tuab_raw_segments_float32.dat"
    seg_df = pd.read_csv(args.cache_dir / "tuab_segment_index.csv")
    ch21 = np.arange(21, dtype=np.int64)
    ch19 = np.arange(19, dtype=np.int64)

    # --- PART A: 4 Standardized Raw Architectures x 3 Seeds (21-ch TUAB) ---
    print("\n=== PART A: 4 STANDARDIZED RAW ARCHITECTURES x 3 SEEDS ===", flush=True)
    arch_rows = []
    sub_preds_dir = args.out_dir / "subject_preds"
    sub_preds_dir.mkdir(parents=True, exist_ok=True)
    for arch in ["compact_cnn", "eegnet", "shallow_fbcsp", "resnet_tcn"]:
        for sd in SEEDS:
            m, sub, _, _ = train_and_eval_one(arch, cache_path, shape, seg_df, ch21, sd, device)
            m["experiment"] = "arch_benchmark"
            arch_rows.append(m)
            sub.to_csv(sub_preds_dir / f"{arch}_seed{sd}_test_subjects.csv", index=False)
            print(f"  [Arch] {arch:14s} seed={sd} params={m['n_params']:7d} testMAE={m['test_normal_mae']:5.2f} R2={m['test_normal_r2']:5.3f} negAUC={m['test_subj_neg_auc']:.3f} [{m['ci_lo']:.3f},{m['ci_hi']:.3f}]", flush=True)
    pd.DataFrame(arch_rows).to_csv(args.out_dir / "dl_partA_raw_architectures.csv", index=False)

    # --- Training-regime perturbations (72 runs across 2 architectures x 11 regimes x 3 seeds + converged) ---
    print("\n=== PART B: TRAINING-REGIME PERTURBATION ANALYSIS ===", flush=True)
    perturb_configs = [
        ("sub_50pct", dict(train_frac=0.50)),
        ("sub_25pct", dict(train_frac=0.25)),
        ("sub_12pct", dict(train_frac=0.12)),
        ("sub_06pct", dict(train_frac=0.06)),
        ("ep_02", dict(max_epochs=2, fixed_epochs=True)),
        ("ep_04", dict(max_epochs=4, fixed_epochs=True)),
        ("ep_08", dict(max_epochs=8, fixed_epochs=True)),
        ("wd_0.1", dict(weight_decay=0.1)),
        ("wd_0.5", dict(weight_decay=0.5)),
        ("width_0.25", dict(width_mult=0.25)),
        ("width_0.50", dict(width_mult=0.50)),
    ]
    perturb_rows = []
    for arch in ["compact_cnn", "resnet_tcn"]:
        for cname, cfg in perturb_configs:
            for sd in SEEDS:
                m, _, _, _ = train_and_eval_one(arch, cache_path, shape, seg_df, ch21, sd, device, **cfg)
                m["experiment"] = "training_perturbations"
                m["regime"] = cname
                perturb_rows.append(m)
                print(f"  [Perturb] {arch:11s} {cname:11s} sd={sd} testMAE={m['test_normal_mae']:5.2f} negAUC={m['test_subj_neg_auc']:.3f}", flush=True)
    pd.DataFrame(perturb_rows).to_csv(args.out_dir / "dl_partB_training_perturbations.csv", index=False)

    # --- PART C: APERIODIC-WHITENED (1/f-FLATTENED) RAW EEG MECHANISTIC CONTROL ---
    print("\n=== PART C: APERIODIC-WHITENED RAW EEG CONTROL ===", flush=True)
    whiten_rows = []
    for arch in ["compact_cnn", "resnet_tcn"]:
        for sd in SEEDS:
            m, sub, _, _ = train_and_eval_one(arch, cache_path, shape, seg_df, ch21, sd, device, whiten=True)
            m["experiment"] = "aperiodic_whitened"
            whiten_rows.append(m)
            sub.to_csv(sub_preds_dir / f"{arch}_whitened_seed{sd}_test_subjects.csv", index=False)
            print(f"  [Whiten] {arch:11s} sd={sd} testMAE={m['test_normal_mae']:5.2f} R2={m['test_normal_r2']:5.3f} negAUC={m['test_subj_neg_auc']:.3f} [{m['ci_lo']:.3f},{m['ci_hi']:.3f}]", flush=True)
    pd.DataFrame(whiten_rows).to_csv(args.out_dir / "dl_partC_aperiodic_whitened.csv", index=False)

    # --- PART D: 19-CH RAW DL ZERO-SHOT TRANSFER TO TDBRAIN V3.1 ---
    if args.td_cache_dir.exists() and args.td_feat_csv.exists():
        print("\n=== PART D: 19-CH RAW DL -> TDBRAIN V3.1 ZERO-SHOT TRANSFER ===", flush=True)
        td_rows = []
        for arch in ["compact_cnn", "resnet_tcn"]:
            m, _, model, nstats = train_and_eval_one(arch, cache_path, shape, seg_df, ch19, SEEDS[0], device)
            m["experiment"] = "tuab19_for_transfer"
            td_rows.append(m)
            torch.save({"state_dict": model.state_dict(), "norm_stats": nstats, "metrics": m}, args.model_dir / f"tuab19_{arch}.pt")
            rec_td = eval_dl_zeroshot_tdbrain(model, nstats, args.td_cache_dir, args.td_feat_csv, device)
            rec_td.to_csv(args.out_dir / f"dl_partD_tdbrain_zeroshot_{arch}.csv", index=False)
            print(f"  [Transfer] {arch:11s} TUAB19 testMAE={m['test_normal_mae']:5.2f} negAUC={m['test_subj_neg_auc']:.3f} -> saved {len(rec_td)} TDBRAIN preds", flush=True)
        pd.DataFrame(td_rows).to_csv(args.out_dir / "dl_partD_tuab19_summary.csv", index=False)

    print(f"\n[Deep-Models] ALL GPU EXPERIMENTS DONE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
