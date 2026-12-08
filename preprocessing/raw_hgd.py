"""
=================================================
coding: utf-8
@File:      prepare_data_HGD.py
@Function:  从 raw_data/hgd_mne 的 Schirrmeister2017 HGD EDF 文件中
            提取运动想象 trial，并按被试 train/test 保存为 .npy 文件

@Session 划分协议：
    训练集：train/{subject}.edf
    测试集：test/{subject}.edf

@输出目录结构：
    ./raw_data/HGD_LR/
    └── splits/
        ├── S01_X_train.npy   (160, 128, 1000)
        ├── S01_y_train.npy   int {0=left,1=right}
        ├── S01_X_test.npy    (80, 128, 1000)
        └── split_info.json

    ./raw_data/HGD_4class/
    └── splits/
        ├── S01_X_train.npy   (320, 128, 1000)
        ├── S01_y_train.npy   int {0=left,1=right,2=feet,3=rest}
        ├── S01_X_test.npy    (160, 128, 1000)
        └── split_info.json

@预处理：
    通道    : 128 EEG channels，排除 EOG/EMG 命名通道
    滤波    : 0.5-100 Hz
    重采样  : 250 Hz
    时间窗  : cue 后 0.0-3.996 s，共 1000 点
=================================================
"""

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_HOME", "/tmp/mne-home")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ldtd-mpl-cache")
Path(os.environ["MNE_HOME"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import mne
import numpy as np
from scipy.signal import butter, resample, sosfiltfilt


HGD_ROOT = Path("./raw_data/hgd_mne/MNE-schirrmeister2017-data")
DATASET_SPECS = {
    "lr": {
        "out_name": "HGD_LR",
        "classes": ["left_hand", "right_hand"],
        "label_map": {"left_hand": 0, "right_hand": 1},
    },
    "4class": {
        "out_name": "HGD_4class",
        "classes": ["left_hand", "right_hand", "feet", "rest"],
        "label_map": {"left_hand": 0, "right_hand": 1, "feet": 2, "rest": 3},
    },
}

FMIN = 0.5
FMAX = 100.0
RESAMPLE = 250
ORIG_SFREQ = 500
TMIN = 0.0
TMAX = 3.996
N_SAMPLES = int(round((TMAX - TMIN) * RESAMPLE)) + 1
RAW_WINDOW_SAMPLES = int(round(4.0 * ORIG_SFREQ))


def save_json(path: Path, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def eeg_channel_names(raw):
    return [
        ch for ch in raw.ch_names
        if ch.startswith("EEG ") and not ch.startswith(("EOG ", "EMG "))
    ]


def load_subject_split(edf_path: Path, classes, label_map):
    if not edf_path.exists():
        raise FileNotFoundError(edf_path)

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    picks = eeg_channel_names(raw)
    if len(picks) != 128:
        raise RuntimeError(f"{edf_path} expected 128 EEG channels, got {len(picks)}")

    raw.pick(picks)
    sfreq = float(raw.info["sfreq"])
    if abs(sfreq - ORIG_SFREQ) > 1e-6:
        raise RuntimeError(f"{edf_path} expected {ORIG_SFREQ} Hz, got {sfreq}")

    sos = butter(4, (FMIN, FMAX), btype="bandpass", fs=sfreq, output="sos")
    X, y = [], []
    descriptions = np.asarray(raw.annotations.description, dtype=str)

    for ann_idx, label in enumerate(descriptions):
        if label not in label_map:
            continue

        onset = float(raw.annotations.onset[ann_idx])
        start = int(round((onset + TMIN) * sfreq))
        stop = start + RAW_WINDOW_SAMPLES
        if start < 0 or stop > raw.n_times:
            raise RuntimeError(
                f"{edf_path} annotation {ann_idx} ({label}) window out of bounds"
            )

        trial = raw.get_data(start=start, stop=stop)
        trial = sosfiltfilt(sos, trial, axis=1)
        trial = resample(trial, N_SAMPLES, axis=1).astype(np.float32)
        if trial.shape != (len(picks), N_SAMPLES):
            raise RuntimeError(f"{edf_path} bad trial shape: {trial.shape}")
        X.append(trial)
        y.append(label_map[label])

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    counts = {c: int((y == label_map[c]).sum()) for c in classes}
    del raw
    gc.collect()
    return X, y, picks, counts


def prepare_dataset(kind, data_root, force_resplit=False):
    spec = DATASET_SPECS[kind]
    raw_root = data_root / "hgd_mne" / "MNE-schirrmeister2017-data"
    out_base = data_root / spec["out_name"]
    splits_dir = out_base / "splits"
    info_path = splits_dir / "split_info.json"

    if info_path.exists() and not force_resplit:
        print(f"[Split] 已存在划分文件，跳过：{splits_dir}")
        verify_splits(splits_dir)
        return

    splits_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")

    subjects = sorted(int(p.stem) for p in (raw_root / "train").glob("*.edf"))
    split_info = {}
    channel_names = None

    print(f"\n[HGD] {kind} -> {splits_dir}")
    print(f"  classes : {spec['classes']}")
    print(f"  filter  : {FMIN}-{FMAX} Hz")
    print(f"  window  : {TMIN}-{TMAX} s @ {RESAMPLE} Hz = {N_SAMPLES} samples")
    print(f"  channels: 128 EEG")

    for sid in subjects:
        train_path = raw_root / "train" / f"{sid}.edf"
        test_path = raw_root / "test" / f"{sid}.edf"
        X_tr, y_tr, ch_tr, counts_tr = load_subject_split(
            train_path, spec["classes"], spec["label_map"]
        )
        X_te, y_te, ch_te, counts_te = load_subject_split(
            test_path, spec["classes"], spec["label_map"]
        )
        if ch_tr != ch_te:
            raise RuntimeError(f"S{sid:02d} train/test channel mismatch")
        if channel_names is None:
            channel_names = ch_tr
        elif channel_names != ch_tr:
            raise RuntimeError(f"S{sid:02d} channel order mismatch")

        prefix = splits_dir / f"S{sid:02d}"
        np.save(f"{prefix}_X_train.npy", X_tr)
        np.save(f"{prefix}_y_train.npy", y_tr)
        np.save(f"{prefix}_X_test.npy", X_te)
        np.save(f"{prefix}_y_test.npy", y_te)

        split_info[f"S{sid:02d}"] = dict(
            subject=int(sid),
            n_train=int(len(y_tr)),
            n_test=int(len(y_te)),
            label_dist_train=counts_tr,
            label_dist_test=counts_te,
            train_file=str(train_path),
            test_file=str(test_path),
        )
        print(
            f"  S{sid:02d} | train {X_tr.shape} {counts_tr} | "
            f"test {X_te.shape} {counts_te}",
            flush=True,
        )
        del X_tr, y_tr, X_te, y_te
        gc.collect()

    meta = dict(
        dataset="Schirrmeister2017_HGD",
        task=kind,
        classes=spec["classes"],
        label_map=spec["label_map"],
        raw_root=str(raw_root),
        fmin=FMIN,
        fmax=FMAX,
        resample=RESAMPLE,
        filter_method="scipy.signal.butter(order=4)+sosfiltfilt per trial",
        tmin=TMIN,
        tmax=TMAX,
        n_samples=N_SAMPLES,
        n_channels=len(channel_names or []),
        channel_names=channel_names,
        subjects=subjects,
        per_subject=split_info,
    )
    save_json(info_path, meta)
    print(f"\n[Split] 完成 -> {splits_dir}")
    verify_splits(splits_dir)


def _counts_from_y(y, classes, label_map):
    return {c: int((y == label_map[c]).sum()) for c in classes}


def _subject_info(sid, X_tr, y_tr, X_te, y_te, spec, train_path, test_path):
    return dict(
        subject=int(sid),
        n_train=int(len(y_tr)),
        n_test=int(len(y_te)),
        label_dist_train=_counts_from_y(y_tr, spec["classes"], spec["label_map"]),
        label_dist_test=_counts_from_y(y_te, spec["classes"], spec["label_map"]),
        train_file=str(train_path),
        test_file=str(test_path),
    )


def prepare_both_datasets(data_root, force_resplit=False):
    raw_root = data_root / "hgd_mne" / "MNE-schirrmeister2017-data"
    out_dirs = {
        kind: data_root / spec["out_name"] / "splits"
        for kind, spec in DATASET_SPECS.items()
    }
    info_paths = {kind: out_dirs[kind] / "split_info.json" for kind in out_dirs}

    if (
        all(path.exists() for path in info_paths.values())
        and not force_resplit
    ):
        for splits_dir in out_dirs.values():
            print(f"[Split] 已存在划分文件，跳过：{splits_dir}")
            verify_splits(splits_dir)
        return

    for splits_dir in out_dirs.values():
        splits_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("ERROR")

    subjects = sorted(int(p.stem) for p in (raw_root / "train").glob("*.edf"))
    split_infos = {"lr": {}, "4class": {}}
    channel_names = None
    spec4 = DATASET_SPECS["4class"]
    spec_lr = DATASET_SPECS["lr"]

    print("\n[HGD] lr + 4class shared preprocessing")
    print(f"  filter  : {FMIN}-{FMAX} Hz")
    print(f"  window  : {TMIN}-{TMAX} s @ {RESAMPLE} Hz = {N_SAMPLES} samples")
    print(f"  channels: 128 EEG")

    for sid in subjects:
        train_path = raw_root / "train" / f"{sid}.edf"
        test_path = raw_root / "test" / f"{sid}.edf"
        X_tr4, y_tr4, ch_tr, _ = load_subject_split(
            train_path, spec4["classes"], spec4["label_map"]
        )
        X_te4, y_te4, ch_te, _ = load_subject_split(
            test_path, spec4["classes"], spec4["label_map"]
        )
        if ch_tr != ch_te:
            raise RuntimeError(f"S{sid:02d} train/test channel mismatch")
        if channel_names is None:
            channel_names = ch_tr
        elif channel_names != ch_tr:
            raise RuntimeError(f"S{sid:02d} channel order mismatch")

        lr_tr_mask = np.isin(y_tr4, [0, 1])
        lr_te_mask = np.isin(y_te4, [0, 1])
        X_tr_lr, y_tr_lr = X_tr4[lr_tr_mask], y_tr4[lr_tr_mask]
        X_te_lr, y_te_lr = X_te4[lr_te_mask], y_te4[lr_te_mask]

        for kind, X_tr, y_tr, X_te, y_te, spec in [
            ("4class", X_tr4, y_tr4, X_te4, y_te4, spec4),
            ("lr", X_tr_lr, y_tr_lr, X_te_lr, y_te_lr, spec_lr),
        ]:
            prefix = out_dirs[kind] / f"S{sid:02d}"
            np.save(f"{prefix}_X_train.npy", X_tr)
            np.save(f"{prefix}_y_train.npy", y_tr.astype(np.int64))
            np.save(f"{prefix}_X_test.npy", X_te)
            np.save(f"{prefix}_y_test.npy", y_te.astype(np.int64))
            split_infos[kind][f"S{sid:02d}"] = _subject_info(
                sid, X_tr, y_tr, X_te, y_te, spec, train_path, test_path
            )

        print(
            f"  S{sid:02d} | 4class train {X_tr4.shape} "
            f"{split_infos['4class'][f'S{sid:02d}']['label_dist_train']} | "
            f"lr train {X_tr_lr.shape} "
            f"{split_infos['lr'][f'S{sid:02d}']['label_dist_train']}",
            flush=True,
        )
        del X_tr4, y_tr4, X_te4, y_te4, X_tr_lr, y_tr_lr, X_te_lr, y_te_lr
        gc.collect()

    for kind, spec in DATASET_SPECS.items():
        meta = dict(
            dataset="Schirrmeister2017_HGD",
            task=kind,
            classes=spec["classes"],
            label_map=spec["label_map"],
            raw_root=str(raw_root),
            fmin=FMIN,
            fmax=FMAX,
            resample=RESAMPLE,
            filter_method="scipy.signal.butter(order=4)+sosfiltfilt per trial",
            tmin=TMIN,
            tmax=TMAX,
            n_samples=N_SAMPLES,
            n_channels=len(channel_names or []),
            channel_names=channel_names,
            subjects=subjects,
            per_subject=split_infos[kind],
        )
        save_json(info_paths[kind], meta)
        print(f"\n[Split] 完成 -> {out_dirs[kind]}")
        verify_splits(out_dirs[kind])


def verify_splits(splits_dir: Path):
    info_path = splits_dir / "split_info.json"
    if not info_path.exists():
        print("[Verify] split_info.json 不存在，跳过验证")
        return

    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    per_subject = info.get("per_subject", info)
    total_train = sum(v["n_train"] for v in per_subject.values())
    total_test = sum(v["n_test"] for v in per_subject.values())

    print("\n[Verify] 数据划分摘要：")
    print(f"  {'Subject':<10} {'n_train':>8} {'n_test':>8}")
    print(f"  {'-' * 30}")
    for sid, v in per_subject.items():
        print(f"  {sid:<10} {v['n_train']:>8} {v['n_test']:>8}")
    print(f"  {'-' * 30}")
    print(f"  {'Total':<10} {total_train:>8} {total_test:>8}")
    print(f"  Grand total : {total_train + total_test}")

    first_sid = sorted(per_subject.keys())[0]
    X_tr = np.load(splits_dir / f"{first_sid}_X_train.npy")
    y_tr = np.load(splits_dir / f"{first_sid}_y_train.npy")
    X_te = np.load(splits_dir / f"{first_sid}_X_test.npy")
    y_te = np.load(splits_dir / f"{first_sid}_y_test.npy")
    print(f"\n[Verify] {first_sid} 文件抽查：")
    print(f"  X_train : {X_tr.shape}  y_train : {y_tr.shape}  classes : {np.unique(y_tr)}")
    print(f"  X_test  : {X_te.shape}  y_test  : {y_te.shape}  classes : {np.unique(y_te)}")


def main():
    parser = argparse.ArgumentParser(
        description="准备 HGD 左右手二分类/四分类 splits"
    )
    parser.add_argument("--data_root", type=Path, default=Path("./raw_data"))
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(DATASET_SPECS),
        default=["lr", "4class"],
    )
    parser.add_argument("--force_resplit", action="store_true", default=False)
    args = parser.parse_args()

    if set(args.tasks) == set(DATASET_SPECS):
        prepare_both_datasets(args.data_root, force_resplit=args.force_resplit)
    else:
        for task in args.tasks:
            prepare_dataset(task, args.data_root, force_resplit=args.force_resplit)


if __name__ == "__main__":
    main()
