"""Generate raw mu/beta band-power and DTTA-response alignment figures.

The script supports BCI Competition IV-2a and IV-2b via --dataset. For each
selected subject, it saves a cue-aligned figure, the corresponding arrays, and
summary CSV/JSON files for temporal alignment analysis.

Example commands from /home/featurize/work/final:
  python plot_erd_dtta_alignment_2a.py --dataset 2a --data_dir ../conA/raw_data/BNCI2014001/splits --seed_dir results/batdnet_within_2a/seed0 --model_module models.conbmsta --output_dir figures_erd_dtta_2a
  python plot_erd_dtta_alignment_2a.py --dataset 2b --data_dir ../conA/raw_data/BNCI2014004/splits --seed_dir results/20260330_0125_crfnet-2b-within_ep1000_seed-01234/seed0 --model_module models.conbmsta --output_dir figures_erd_dtta_2b
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import spearmanr


# ---------------------------------------------------------------------
# Dataset constants
# ---------------------------------------------------------------------
FS = 250.0
N_SAMPLES = 1000
DURATION = N_SAMPLES / FS

CLASS_NAMES = {
    0: "Left hand",
    1: "Right hand",
    2: "Both feet",
    3: "Tongue",
}

# Standard BNCI2014_001 EEG channel order used by MOABB.
CHANNEL_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

# Representative sensorimotor channel per class.
# Left-hand MI is primarily inspected over the contralateral C4 region;
# right-hand MI over C3; feet/tongue over the midline Cz region.
CLASS_CHANNEL = {
    0: "C4",
    1: "C3",
    2: "Cz",
    3: "Cz",
}

BANDS = {
    "Mu (8-13 Hz)": (8.0, 13.0),
    "Beta (13-30 Hz)": (13.0, 30.0),
}

DATASET_CONFIGS = {
    "2a": {
        "dataset_name": "BNCI2014_001 / BCI Competition IV-2a",
        "title_name": "BCI IV-2a",
        "data_dir": Path("../conA/raw_data/BNCI2014001/splits"),
        "seed_dir": Path("results/within_2a/seed0"),
        "output_dir": Path("figures_erd_dtta_2a"),
        "class_names": CLASS_NAMES,
        "channel_names": CHANNEL_NAMES,
        "class_channel": CLASS_CHANNEL,
    },
    "2b": {
        "dataset_name": "BNCI2014_004 / BCI Competition IV-2b",
        "title_name": "BCI IV-2b",
        "data_dir": Path("../conA/raw_data/BNCI2014004/splits"),
        "seed_dir": Path("results/20260330_0125_crfnet-2b-within_ep1000_seed-01234/seed0"),
        "output_dir": Path("figures_erd_dtta_2b"),
        "class_names": {
            0: "Left hand",
            1: "Right hand",
        },
        "channel_names": ["C3", "Cz", "C4"],
        "class_channel": {
            0: "C4",
            1: "C3",
        },
    },
}

DATASET_NAME = DATASET_CONFIGS["2a"]["dataset_name"]
DATASET_TITLE = DATASET_CONFIGS["2a"]["title_name"]


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot cue-aligned raw mu/beta power and DTTA directional responses for BCI IV-2a/2b."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=sorted(DATASET_CONFIGS),
        default="2a",
        help="Dataset to process: 2a or 2b.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Directory containing Sxx_X_train.npy / Sxx_X_test.npy files.",
    )
    parser.add_argument(
        "--seed_dir",
        type=Path,
        default=None,
        help="Seed directory containing checkpoints/.",
    )
    parser.add_argument(
        "--model_module",
        type=str,
        default="models.ldtdnet",
        help="Python module that defines LDTDNet and BMSTAConfig.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output directory.",
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(range(1, 10)),
        help="Subjects to process, e.g. --subjects 1 2 3.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--power_smooth_ms",
        type=float,
        default=200.0,
        help="Gaussian smoothing scale for instantaneous band power, in ms.",
    )
    parser.add_argument(
        "--dtta_smooth_steps",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma for DTTA curves, in latent time steps.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="PNG resolution.",
    )
    args = parser.parse_args()
    dataset_cfg = DATASET_CONFIGS[args.dataset]
    if args.data_dir is None:
        args.data_dir = dataset_cfg["data_dir"]
    if args.seed_dir is None:
        args.seed_dir = dataset_cfg["seed_dir"]
    if args.output_dir is None:
        args.output_dir = dataset_cfg["output_dir"]
    return args


def ensure_3d_eeg(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3:
        raise ValueError(f"Expected EEG with shape (trials, channels, time), got {x.shape}.")
    if x.shape[1] != len(CHANNEL_NAMES):
        raise ValueError(
            f"Expected {len(CHANNEL_NAMES)} channels for BNCI2014_001, got {x.shape[1]}."
        )
    if x.shape[2] != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} time samples, got {x.shape[2]}.")
    return x.astype(np.float32, copy=False)


def load_subject_data(data_dir: Path, subject: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prefix = data_dir / f"S{subject:02d}"
    paths = {
        "x_train": Path(f"{prefix}_X_train.npy"),
        "y_train": Path(f"{prefix}_y_train.npy"),
        "x_test": Path(f"{prefix}_X_test.npy"),
        "y_test": Path(f"{prefix}_y_test.npy"),
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing data files:\n  " + "\n  ".join(missing))

    x_train = ensure_3d_eeg(np.load(paths["x_train"]))
    y_train = np.load(paths["y_train"]).astype(np.int64)
    x_test = ensure_3d_eeg(np.load(paths["x_test"]))
    y_test = np.load(paths["y_test"]).astype(np.int64)
    return x_train, y_train, x_test, y_test


def apply_training_zscore(x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """
    Match train(14).py: fit one mean/std per EEG channel using all training
    trials and time samples, then transform the test set.
    """
    mean = x_train.transpose(1, 0, 2).reshape(x_train.shape[1], -1).mean(axis=1)
    std = x_train.transpose(1, 0, 2).reshape(x_train.shape[1], -1).std(axis=1)
    std = np.where(std < 1e-8, 1.0, std)
    return ((x_test - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def mean_sem(values: np.ndarray, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    if values.shape[axis] == 0:
        raise ValueError("Cannot compute mean/SEM from an empty array.")
    mean = np.nanmean(values, axis=axis)
    n = np.sum(np.isfinite(values), axis=axis)
    std = np.nanstd(values, axis=axis, ddof=1 if values.shape[axis] > 1 else 0)
    sem = std / np.sqrt(np.maximum(n, 1))
    return mean, sem


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 4:
        return float("nan")
    aa = a[mask]
    bb = b[mask]
    if np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return float("nan")
    rho = spearmanr(aa, bb).statistic
    return float(rho)


# ---------------------------------------------------------------------
# Raw EEG band-power extraction
# ---------------------------------------------------------------------
def design_bandpass(low: float, high: float, fs: float = FS, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    if not (0 < low < high < nyq):
        raise ValueError(f"Invalid band [{low}, {high}] for fs={fs}.")
    return butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")


def instantaneous_band_power(
    trials: np.ndarray,
    channel_idx: int,
    low: float,
    high: float,
    smooth_ms: float,
) -> np.ndarray:
    """
    Return within-window z-scored instantaneous power for every trial.

    Input:
      trials: (N, C, 1000)
    Output:
      power_z: (N, 1000)
    """
    signal = trials[:, channel_idx, :].astype(np.float64)
    sos = design_bandpass(low, high)
    filtered = sosfiltfilt(sos, signal, axis=-1)
    analytic = hilbert(filtered, axis=-1)
    power = np.abs(analytic) ** 2

    sigma_samples = max((smooth_ms / 1000.0) * FS, 0.0)
    if sigma_samples > 0:
        power = gaussian_filter1d(power, sigma=sigma_samples, axis=-1, mode="nearest")

    # Within-window standardization for visualization.
    # This is NOT cue-prebaseline-referenced ERD/ERS.
    mean = power.mean(axis=-1, keepdims=True)
    std = power.std(axis=-1, keepdims=True)
    power_z = (power - mean) / np.maximum(std, 1e-8)
    return power_z.astype(np.float32)


def extract_raw_power_by_class(
    x_test_raw: np.ndarray,
    y_test: np.ndarray,
    smooth_ms: float,
) -> Dict[int, Dict[str, np.ndarray]]:
    result: Dict[int, Dict[str, np.ndarray]] = {}
    name_to_idx = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}

    for class_id in sorted(CLASS_NAMES):
        mask = y_test == class_id
        if not np.any(mask):
            raise ValueError(f"No test trials found for class {class_id}.")
        channel_name = CLASS_CHANNEL[class_id]
        channel_idx = name_to_idx[channel_name]
        class_trials = x_test_raw[mask]

        result[class_id] = {}
        for band_name, (low, high) in BANDS.items():
            result[class_id][band_name] = instantaneous_band_power(
                class_trials,
                channel_idx=channel_idx,
                low=low,
                high=high,
                smooth_ms=smooth_ms,
            )
    return result


# ---------------------------------------------------------------------
# Checkpoint/model loading
# ---------------------------------------------------------------------
def find_checkpoint(seed_dir: Path, subject: int) -> Path:
    ckpt_dir = seed_dir / "checkpoints"
    candidates = sorted(ckpt_dir.glob(f"sub{subject:02d}_best*.ckpt"))
    if not candidates:
        candidates = sorted(seed_dir.rglob(f"sub{subject:02d}_best*.ckpt"))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint matching sub{subject:02d}_best*.ckpt under {seed_dir}."
        )
    if len(candidates) > 1:
        print(f"[Warning] Multiple checkpoints for S{subject:02d}; using {candidates[0]}")
    return candidates[0]


def import_model_classes(module_name: str):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ImportError(
            f"Could not import '{module_name}'. Run the script from work/final "
            f"or add work/final to PYTHONPATH. Original error: {exc}"
        ) from exc

    if not hasattr(module, "LDTDNet") or not hasattr(module, "BMSTAConfig"):
        raise AttributeError(
            f"{module_name} must define LDTDNet and BMSTAConfig."
        )
    return module.LDTDNet, module.BMSTAConfig


def load_model_from_checkpoint(
    checkpoint_path: Path,
    model_module: str,
    device: torch.device,
):
    LDTDNet, BMSTAConfig = import_model_classes(model_module)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    hparams = ckpt.get("hyper_parameters", {})

    model_kwargs = hparams.get(
        "model_kwargs",
        {
            "n_channels": len(CHANNEL_NAMES),
            "n_classes": len(CLASS_NAMES),
            "time_sample_num": N_SAMPLES,
            "F1": 8,
            "D": 2,
            "kernel_lengths": (125, 63, 25),
            "p1": 4,
            "p2": 4,
            "ms_dropout": 0.3,
        },
    )
    cfg_dict = hparams.get(
        "bmsta_cfg_dict",
        {
            "stem_drop": 0.3,
            "sep_kernels": (7, 15, 31),
            "tcn_drop": 0.3,
            "tcn_dilations": (1, 2, 4, 8),
            "tcn_kernel": 5,
            "pos_emb_mode": "before_tcn",
            "use_tcn": True,
            "clf_drop": 0.5,
            "use_tda": True,
            "tda_lags": (1, 2, 4, 8, 16),
        },
    )

    # JSON/checkpoint serialization may turn tuples into lists.
    for key in ("kernel_lengths",):
        if key in model_kwargs:
            model_kwargs[key] = tuple(model_kwargs[key])
    for key in ("sep_kernels", "tcn_dilations", "tda_lags"):
        if key in cfg_dict and cfg_dict[key] is not None:
            cfg_dict[key] = tuple(cfg_dict[key])

    model = LDTDNet(**model_kwargs, cfg=BMSTAConfig(**cfg_dict))

    state_dict = ckpt.get("state_dict", ckpt)
    stripped = {}
    for key, value in state_dict.items():
        if key.startswith("model."):
            stripped[key[len("model."):]] = value
        else:
            stripped[key] = value

    missing, unexpected = model.load_state_dict(stripped, strict=False)

    ignored_missing = {
        "pooling.onset_gate",
        "pooling.rebound_gate",
        "pooling.alpha",
        "pooling.beta",
    }
    real_missing = [key for key in missing if key not in ignored_missing]

    if real_missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model mismatch.\n"
            f"Missing keys: {missing}\nUnexpected keys: {unexpected}"
        )

    if missing:
        print(
            "[Warning] Ignored missing DTTA pooling parameters in checkpoint: "
            f"{missing}"
        )

    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------
# Time-resolved DTTA response extraction
# ---------------------------------------------------------------------
def forward_to_dtta_input(model, x: torch.Tensor) -> torch.Tensor:
    """
    Reproduce LDTDNet.forward() up to the input of DTTA.
    Returns x after ln_out, shape (B, P, D).
    """
    xe = model.stem(x)
    z = xe.transpose(1, 2)

    if (
        getattr(model.cfg, "pos_emb_mode", None) == "before_tcn"
        and model.pos_embedding is not None
    ):
        z = z + model.pos_embedding

    if model.tcn is not None:
        z = model.tcn(z)

    if (
        getattr(model.cfg, "pos_emb_mode", None) == "after_tcn"
        and model.pos_embedding is not None
    ):
        z = z + model.pos_embedding

    z = model.ln_out(z)
    return z


def interpolate_trial_curves(
    values: np.ndarray,
    source_time: np.ndarray,
    target_time: np.ndarray,
) -> np.ndarray:
    out = np.empty((values.shape[0], target_time.size), dtype=np.float64)
    for i in range(values.shape[0]):
        out[i] = np.interp(
            target_time,
            source_time,
            values[i],
            left=np.nan,
            right=np.nan,
        )
    return out


def time_resolved_dtta(
    latent: torch.Tensor,
    tda_module,
    smooth_steps: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute time-resolved negative and positive DTTA evidence without changing
    the trained model. The original DTTA averages these maps over time; here
    we retain the time axis for interpretation.

    Returns:
      t_feature: (P,)
      negative:  (B, P)
      positive:  (B, P)
    """
    if tda_module is None:
        raise RuntimeError("The loaded model has no DTTA/TDA module.")

    latent_np_device = latent.device
    batch, p_len, feat_dim = latent.shape
    downsample_factor = N_SAMPLES / float(p_len)
    dt = downsample_factor / FS
    t_feature = (np.arange(p_len) + 0.5) * dt

    w_neg = torch.softmax(tda_module.onset_gate, dim=0).detach().cpu().numpy()
    w_pos = torch.softmax(tda_module.rebound_gate, dim=0).detach().cpu().numpy()

    neg_sum = np.zeros((batch, p_len), dtype=np.float64)
    pos_sum = np.zeros((batch, p_len), dtype=np.float64)
    neg_weight = np.zeros((batch, p_len), dtype=np.float64)
    pos_weight = np.zeros((batch, p_len), dtype=np.float64)

    for idx, lag in enumerate(tda_module.lags):
        if lag >= p_len:
            continue

        delta = latent[:, lag:, :] - latent[:, :-lag, :]
        neg_lag = torch.relu(-delta).mean(dim=-1).detach().cpu().numpy()
        pos_lag = torch.relu(delta).mean(dim=-1).detach().cpu().numpy()

        # The difference spans [t, t+lag]; place it at the interval midpoint.
        source_time = (np.arange(p_len - lag) + 0.5 + lag / 2.0) * dt

        neg_interp = interpolate_trial_curves(neg_lag, source_time, t_feature)
        pos_interp = interpolate_trial_curves(pos_lag, source_time, t_feature)

        valid_neg = np.isfinite(neg_interp)
        valid_pos = np.isfinite(pos_interp)
        neg_sum[valid_neg] += w_neg[idx] * neg_interp[valid_neg]
        pos_sum[valid_pos] += w_pos[idx] * pos_interp[valid_pos]
        neg_weight[valid_neg] += w_neg[idx]
        pos_weight[valid_pos] += w_pos[idx]

    negative = neg_sum / np.maximum(neg_weight, 1e-12)
    positive = pos_sum / np.maximum(pos_weight, 1e-12)

    if smooth_steps > 0:
        negative = gaussian_filter1d(negative, sigma=smooth_steps, axis=-1, mode="nearest")
        positive = gaussian_filter1d(positive, sigma=smooth_steps, axis=-1, mode="nearest")

    # Per-trial min-max scaling preserves temporal shape and allows averaging
    # across trials despite different absolute latent-response magnitudes.
    def normalize_rows(arr: np.ndarray) -> np.ndarray:
        mn = np.nanmin(arr, axis=1, keepdims=True)
        mx = np.nanmax(arr, axis=1, keepdims=True)
        return (arr - mn) / np.maximum(mx - mn, 1e-8)

    return t_feature, normalize_rows(negative), normalize_rows(positive)


@torch.no_grad()
def extract_dtta_by_class(
    model,
    x_test_model: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
    device: torch.device,
    smooth_steps: float,
) -> Tuple[np.ndarray, Dict[int, Dict[str, np.ndarray]]]:
    all_negative: List[np.ndarray] = []
    all_positive: List[np.ndarray] = []

    x_tensor = torch.from_numpy(x_test_model)
    for start in range(0, len(x_tensor), batch_size):
        xb = x_tensor[start:start + batch_size].to(device)
        latent = forward_to_dtta_input(model, xb)
        t_feature, negative, positive = time_resolved_dtta(
            latent,
            model.tda,
            smooth_steps=smooth_steps,
        )
        all_negative.append(negative)
        all_positive.append(positive)

    negative_all = np.concatenate(all_negative, axis=0)
    positive_all = np.concatenate(all_positive, axis=0)

    result: Dict[int, Dict[str, np.ndarray]] = {}
    for class_id in sorted(CLASS_NAMES):
        mask = y_test == class_id
        result[class_id] = {
            "negative": negative_all[mask],
            "positive": positive_all[mask],
        }
    return t_feature, result


# ---------------------------------------------------------------------
# Quantitative temporal-consistency calculation
# ---------------------------------------------------------------------
def raw_directional_change_on_feature_grid(
    mu_trials: np.ndarray,
    beta_trials: np.ndarray,
    t_raw: np.ndarray,
    t_feature: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert raw mu/beta power into negative/positive directional evidence.
    Curves are calculated per trial, then interpolated onto the DTTA time grid.
    """
    combined = 0.5 * (mu_trials + beta_trials)
    derivative = np.gradient(combined, t_raw, axis=-1)
    raw_negative = np.maximum(-derivative, 0.0)
    raw_positive = np.maximum(derivative, 0.0)

    raw_negative_grid = interpolate_trial_curves(raw_negative, t_raw, t_feature)
    raw_positive_grid = interpolate_trial_curves(raw_positive, t_raw, t_feature)

    # Normalize each trial for shape-based comparison.
    def normalize_rows(arr: np.ndarray) -> np.ndarray:
        mn = np.nanmin(arr, axis=1, keepdims=True)
        mx = np.nanmax(arr, axis=1, keepdims=True)
        return (arr - mn) / np.maximum(mx - mn, 1e-8)

    return normalize_rows(raw_negative_grid), normalize_rows(raw_positive_grid)


# ---------------------------------------------------------------------
# Plotting and output
# ---------------------------------------------------------------------
def plot_subject(
    subject: int,
    raw_power: Dict[int, Dict[str, np.ndarray]],
    t_feature: np.ndarray,
    dtta: Dict[int, Dict[str, np.ndarray]],
    output_dir: Path,
    dpi: int,
) -> List[Dict[str, float]]:
    t_raw = np.arange(N_SAMPLES) / FS
    class_ids = sorted(CLASS_NAMES)
    n_cols = len(class_ids)
    figsize = (15.2, 6.8) if n_cols == 4 else (8.4, 6.4)

    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=figsize,
        sharex=True,
        constrained_layout=True,
    )
    axes = np.asarray(axes).reshape(2, n_cols)

    stats_rows: List[Dict[str, float]] = []

    for col, class_id in enumerate(class_ids):
        class_name = CLASS_NAMES[class_id]
        channel_name = CLASS_CHANNEL[class_id]

        mu = raw_power[class_id]["Mu (8-13 Hz)"]
        beta = raw_power[class_id]["Beta (13-30 Hz)"]
        neg = dtta[class_id]["negative"]
        pos = dtta[class_id]["positive"]

        mu_mean, mu_sem = mean_sem(mu)
        beta_mean, beta_sem = mean_sem(beta)
        neg_mean, neg_sem = mean_sem(neg)
        pos_mean, pos_sem = mean_sem(pos)

        ax_top = axes[0, col]
        ax_top.plot(t_raw, mu_mean, label="Mu (8-13 Hz)", linewidth=1.6)
        ax_top.fill_between(t_raw, mu_mean - mu_sem, mu_mean + mu_sem, alpha=0.18)
        ax_top.plot(t_raw, beta_mean, label="Beta (13-30 Hz)", linewidth=1.6)
        ax_top.fill_between(t_raw, beta_mean - beta_sem, beta_mean + beta_sem, alpha=0.18)
        ax_top.axvline(0.0, linestyle="--", linewidth=0.9)
        ax_top.axhline(0.0, linewidth=0.7)
        ax_top.set_title(f"{class_name}\n{channel_name}, n={mu.shape[0]} trials")
        ax_top.set_xlim(0.0, DURATION)
        ax_top.grid(alpha=0.2)
        if col == 0:
            ax_top.set_ylabel("Within-window normalized\nband power (z-score)")
        if col == n_cols - 1:
            ax_top.legend(loc="upper right", fontsize=8, frameon=False)

        ax_bottom = axes[1, col]
        ax_bottom.plot(t_feature, neg_mean, label="DTTA negative response", linewidth=1.6)
        ax_bottom.fill_between(
            t_feature, neg_mean - neg_sem, neg_mean + neg_sem, alpha=0.18
        )
        ax_bottom.plot(t_feature, pos_mean, label="DTTA positive response", linewidth=1.6)
        ax_bottom.fill_between(
            t_feature, pos_mean - pos_sem, pos_mean + pos_sem, alpha=0.18
        )
        ax_bottom.axvline(0.0, linestyle="--", linewidth=0.9)
        ax_bottom.set_xlim(0.0, DURATION)
        ax_bottom.set_ylim(-0.05, 1.05)
        ax_bottom.set_xlabel("Time after cue onset (s)")
        ax_bottom.grid(alpha=0.2)
        if col == 0:
            ax_bottom.set_ylabel("Normalized DTTA\ndirectional response")
        if col == n_cols - 1:
            ax_bottom.legend(loc="upper right", fontsize=8, frameon=False)

        raw_neg, raw_pos = raw_directional_change_on_feature_grid(
            mu, beta, t_raw, t_feature
        )

        # Correlations are computed from class-level trial means.
        raw_neg_mean = np.nanmean(raw_neg, axis=0)
        raw_pos_mean = np.nanmean(raw_pos, axis=0)
        rho_neg = safe_spearman(raw_neg_mean, neg_mean)
        rho_pos = safe_spearman(raw_pos_mean, pos_mean)

        ax_bottom.text(
            0.02,
            0.95,
            rf"$\rho_{{neg}}$={rho_neg:.2f},  $\rho_{{pos}}$={rho_pos:.2f}",
            transform=ax_bottom.transAxes,
            va="top",
            fontsize=8.5,
        )

        stats_rows.append(
            {
                "subject": subject,
                "class_id": class_id,
                "class_name": class_name,
                "channel": channel_name,
                "n_trials": int(mu.shape[0]),
                "rho_negative": rho_neg,
                "rho_positive": rho_pos,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"S{subject:02d}_raw_power_DTTA_alignment.png"
    pdf_path = output_dir / f"S{subject:02d}_raw_power_DTTA_alignment.pdf"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    return stats_rows


def save_subject_arrays(
    subject: int,
    raw_power: Dict[int, Dict[str, np.ndarray]],
    t_feature: np.ndarray,
    dtta: Dict[int, Dict[str, np.ndarray]],
    output_dir: Path,
) -> None:
    arrays = {
        "time_raw_s": np.arange(N_SAMPLES) / FS,
        "time_dtta_s": t_feature,
    }
    for class_id in sorted(CLASS_NAMES):
        prefix = f"class{class_id}_{CLASS_NAMES[class_id].lower().replace(' ', '_')}"
        arrays[f"{prefix}_mu_trials"] = raw_power[class_id]["Mu (8-13 Hz)"]
        arrays[f"{prefix}_beta_trials"] = raw_power[class_id]["Beta (13-30 Hz)"]
        arrays[f"{prefix}_dtta_negative_trials"] = dtta[class_id]["negative"]
        arrays[f"{prefix}_dtta_positive_trials"] = dtta[class_id]["positive"]

    np.savez_compressed(output_dir / f"S{subject:02d}_alignment_data.npz", **arrays)


def main() -> None:
    args = parse_args()
    global CLASS_NAMES, CHANNEL_NAMES, CLASS_CHANNEL, DATASET_NAME, DATASET_TITLE
    dataset_cfg = DATASET_CONFIGS[args.dataset]
    CLASS_NAMES = dataset_cfg["class_names"]
    CHANNEL_NAMES = dataset_cfg["channel_names"]
    CLASS_CHANNEL = dataset_cfg["class_channel"]
    DATASET_NAME = dataset_cfg["dataset_name"]
    DATASET_TITLE = dataset_cfg["title_name"]

    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Raw mu/beta power - DTTA temporal alignment, {DATASET_TITLE}")
    print("=" * 80)
    print(f"Dataset        : {DATASET_NAME}")
    print(f"Data directory : {args.data_dir.resolve()}")
    print(f"Seed directory : {args.seed_dir.resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Device         : {device}")
    print()
    print(
        "[Note] The raw-power curves use cue-relative 0-4 s data and within-window\n"
        "       normalization. They are not classical pre-cue-baseline ERD/ERS percentages."
    )

    all_stats: List[Dict[str, float]] = []

    for subject in args.subjects:
        print(f"\n[S{subject:02d}] Loading data...")
        x_train_raw, _, x_test_raw, y_test = load_subject_data(args.data_dir, subject)
        x_test_model = apply_training_zscore(x_train_raw, x_test_raw)

        print(f"[S{subject:02d}] Extracting raw mu/beta power from {len(y_test)} test trials...")
        raw_power = extract_raw_power_by_class(
            x_test_raw,
            y_test,
            smooth_ms=args.power_smooth_ms,
        )

        checkpoint = find_checkpoint(args.seed_dir, subject)
        print(f"[S{subject:02d}] Loading checkpoint: {checkpoint}")
        model = load_model_from_checkpoint(
            checkpoint,
            model_module=args.model_module,
            device=device,
        )

        print(f"[S{subject:02d}] Extracting time-resolved DTTA responses...")
        t_feature, dtta = extract_dtta_by_class(
            model,
            x_test_model,
            y_test,
            batch_size=args.batch_size,
            device=device,
            smooth_steps=args.dtta_smooth_steps,
        )

        print(f"[S{subject:02d}] Plotting and saving...")
        subject_stats = plot_subject(
            subject,
            raw_power,
            t_feature,
            dtta,
            args.output_dir,
            dpi=args.dpi,
        )
        all_stats.extend(subject_stats)
        save_subject_arrays(
            subject,
            raw_power,
            t_feature,
            dtta,
            args.output_dir,
        )
        print(f"[S{subject:02d}] Done.")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(args.output_dir / "temporal_alignment_correlations.csv", index=False)

    summary = (
        stats_df.groupby("class_name")[["rho_negative", "rho_positive"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(args.output_dir / "temporal_alignment_summary_by_class.csv")

    metadata = {
        "dataset": DATASET_NAME,
        "dataset_key": args.dataset,
        "subjects": args.subjects,
        "channel_names": CHANNEL_NAMES,
        "class_names": CLASS_NAMES,
        "class_channel": CLASS_CHANNEL,
        "raw_window": "0-4 s relative to cue onset",
        "sampling_rate_hz": FS,
        "bands_hz": {key: list(value) for key, value in BANDS.items()},
        "normalization": "Within-trial z-score of instantaneous band power",
        "power_method": "4th-order Butterworth band-pass + Hilbert power + Gaussian smoothing",
        "dtta_mapping": "Time-resolved pre-mean directional maps, lag-weighted and midpoint aligned",
        "interpretation_warning": (
            "Temporal consistency supports an ERD/ERS-inspired interpretation but "
            "does not establish direct physiological equivalence."
        ),
    }
    (args.output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("Completed.")
    print(f"Figures:  {len(args.subjects)} PNG + {len(args.subjects)} PDF")
    print(f"Results:  {args.output_dir / 'temporal_alignment_correlations.csv'}")
    print(f"Summary:  {args.output_dir / 'temporal_alignment_summary_by_class.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
