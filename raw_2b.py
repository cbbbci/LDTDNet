"""
=================================================
coding: utf-8
@File:      prepare_data_BNCI2014004.py
@Function:  下载 BCI Competition IV 2b（BNCI2014_004）并按被试 / session
            切分为训练集和测试集，保存为每被试独立的 .npy 文件

@Session 划分协议：
    训练集：0train / 1train / 2train   （有反馈，Session 1-3）
    测试集：3test  / 4test             （无反馈，Session 4-5）

@输出目录结构：
    ./raw_data/BNCI2014004/
    ├── raw/
    │   ├── X.npy          (6520, 3, 1000)  全量原始数据
    │   ├── labels.npy     (6520,)          字符串标签
    │   └── meta.csv       (6520, 3)        subject / session / run
    └── splits/
        ├── S01_X_train.npy   (N_tr, 3, 1000)
        ├── S01_y_train.npy   (N_tr,)           int {0=left,1=right}
        ├── S01_X_test.npy    (N_te, 3, 1000)
        ├── S01_y_test.npy    (N_te,)
        ├── S02_X_train.npy
        │   ...
        └── split_info.json   每被试 trial 统计

@依赖：
    pip install moabb mne numpy pandas
=================================================
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path


# ── Session 划分定义 ─────────────────────────────────────────────────────────
TRAIN_SESSIONS = {"0train", "1train", "2train"}
TEST_SESSIONS  = {"3test",  "4test"}

# ── MOABB 范式参数 ───────────────────────────────────────────────────────────
MOABB_PARAMS = dict(
    events  = ["left_hand", "right_hand"],
    n_classes = 2,
    fmin    = 0.5,       # 带通下限 Hz
    fmax    = 100,      # 带通上限 Hz
    tmin    = 0.0,       # CUE 后起始 s
    tmax    = 3.996,     # CUE 后结束 s  → 4 s × 250 Hz = 1000 点
    resample= 250,       # 重采样 Hz
)


# ═══════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════
def label_to_int(y: np.ndarray) -> np.ndarray:
    """
    将字符串标签转为整数：left_hand → 0，right_hand → 1
    已为整数则直接返回。
    """
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.integer):
        return y.astype(np.int64)
    y_str = y.astype(str)
    return np.where(y_str == "left_hand", 0, 1).astype(np.int64)


def save_json(path: Path, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════════════
# Step 1：通过 MOABB 下载并缓存原始数据
# ═══════════════════════════════════════════════════════════════════════════
def download_raw(raw_dir: Path, force_redownload: bool = False):
    """
    使用 MOABB 下载 BNCI2014_004，保存到 raw_dir。
    若已存在且 force_redownload=False 则跳过下载直接返回。

    Returns:
        X    : (N, 3, 1000)  float32
        y    : (N,)          str
        meta : DataFrame     columns=[subject, session, run]
    """
    raw_dir.mkdir(parents=True, exist_ok=True)

    X_path    = raw_dir / "X.npy"
    y_path    = raw_dir / "labels.npy"
    meta_path = raw_dir / "meta.csv"

    if X_path.exists() and y_path.exists() and meta_path.exists() and not force_redownload:
        print(f"[Download] 已存在缓存，跳过下载：{raw_dir}")
        X    = np.load(X_path)
        y    = np.load(y_path, allow_pickle=True)
        meta = pd.read_csv(meta_path)
        return X, y, meta

    print("[Download] 通过 MOABB 下载 BNCI2014_004 …（首次运行需要几分钟）")
    from moabb.datasets import BNCI2014_004
    from moabb.paradigms import MotorImagery

    dataset  = BNCI2014_004()
    paradigm = MotorImagery(**MOABB_PARAMS)

    X, y, meta = paradigm.get_data(dataset=dataset)

    np.save(X_path,    X)
    np.save(y_path,    y)
    meta.to_csv(meta_path, index=False)

    print(f"[Download] 完成")
    print(f"  X shape    : {X.shape}")
    print(f"  labels     : {np.unique(y.astype(str))}")
    print(f"  meta head  :\n{meta.head()}")
    print(f"  → 保存到 {raw_dir}")

    return X, y, meta


# ═══════════════════════════════════════════════════════════════════════════
# Step 2：按被试 + session 划分并保存
# ═══════════════════════════════════════════════════════════════════════════
def split_and_save(X: np.ndarray,
                   y: np.ndarray,
                   meta: pd.DataFrame,
                   splits_dir: Path,
                   force_resplit: bool = False):
    """
    将全量数据按被试切分为训练集 / 测试集，每被试保存 4 个 .npy 文件。

    输出文件命名：
        S{id:02d}_X_train.npy  S{id:02d}_y_train.npy
        S{id:02d}_X_test.npy   S{id:02d}_y_test.npy
    """
    splits_dir.mkdir(parents=True, exist_ok=True)

    info_path = splits_dir / "split_info.json"
    if info_path.exists() and not force_resplit:
        print(f"[Split] 已存在划分文件，跳过：{splits_dir}")
        return

    y_int  = label_to_int(y)
    subjects = sorted(meta["subject"].unique())

    split_info = {}

    print(f"\n[Split] 共 {len(subjects)} 个被试，按 session 划分 …")
    print(f"  训练 sessions : {sorted(TRAIN_SESSIONS)}")
    print(f"  测试 sessions : {sorted(TEST_SESSIONS)}")
    print()

    for sid in subjects:
        mask_subj = (meta["subject"] == sid).values
        mask_tr   = mask_subj & meta["session"].isin(TRAIN_SESSIONS).values
        mask_te   = mask_subj & meta["session"].isin(TEST_SESSIONS).values

        X_tr = X[mask_tr].astype(np.float32)
        y_tr = y_int[mask_tr]
        X_te = X[mask_te].astype(np.float32)
        y_te = y_int[mask_te]

        prefix = splits_dir / f"S{sid:02d}"
        np.save(f"{prefix}_X_train.npy", X_tr)
        np.save(f"{prefix}_y_train.npy", y_tr)
        np.save(f"{prefix}_X_test.npy",  X_te)
        np.save(f"{prefix}_y_test.npy",  y_te)

        # 统计每个 session 的 trial 数
        per_session = (
            meta[mask_subj]
            .groupby("session")
            .size()
            .to_dict()
        )

        split_info[f"S{sid:02d}"] = dict(
            subject     = int(sid),
            n_train     = int(len(y_tr)),
            n_test      = int(len(y_te)),
            per_session = {k: int(v) for k, v in per_session.items()},
            label_dist_train = {
                "left_hand":  int((y_tr == 0).sum()),
                "right_hand": int((y_tr == 1).sum()),
            },
            label_dist_test  = {
                "left_hand":  int((y_te == 0).sum()),
                "right_hand": int((y_te == 1).sum()),
            },
        )

        print(
            f"  S{sid:02d} | "
            f"train {X_tr.shape}  "
            f"(L={split_info[f'S{sid:02d}']['label_dist_train']['left_hand']} "
            f"R={split_info[f'S{sid:02d}']['label_dist_train']['right_hand']}) | "
            f"test  {X_te.shape}  "
            f"(L={split_info[f'S{sid:02d}']['label_dist_test']['left_hand']} "
            f"R={split_info[f'S{sid:02d}']['label_dist_test']['right_hand']})"
        )

    save_json(info_path, split_info)
    print(f"\n[Split] 完成 → {splits_dir}")
    print(f"  split_info.json 已保存")


# ═══════════════════════════════════════════════════════════════════════════
# 验证：加载并打印摘要
# ═══════════════════════════════════════════════════════════════════════════
def verify_splits(splits_dir: Path):
    info_path = splits_dir / "split_info.json"
    if not info_path.exists():
        print("[Verify] split_info.json 不存在，跳过验证")
        return

    with open(info_path) as f:
        info = json.load(f)

    total_train = sum(v["n_train"] for v in info.values())
    total_test  = sum(v["n_test"]  for v in info.values())

    print("\n[Verify] 数据划分摘要：")
    print(f"  {'Subject':<10} {'n_train':>8} {'n_test':>7}")
    print(f"  {'-'*28}")
    for sid, v in info.items():
        print(f"  {sid:<10} {v['n_train']:>8} {v['n_test']:>7}")
    print(f"  {'-'*28}")
    print(f"  {'Total':<10} {total_train:>8} {total_test:>7}")
    print(f"  Grand total : {total_train + total_test}")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="下载 BNCI2014_004 并保存按被试 session 划分的 .npy 文件"
    )
    parser.add_argument("--data_root",       type=str, default="./raw_data",
                        help="数据根目录（默认 ./data）")
    parser.add_argument("--force_redownload",action="store_true", default=False,
                        help="强制重新下载，忽略已有缓存")
    parser.add_argument("--force_resplit",   action="store_true", default=False,
                        help="强制重新划分，忽略已有 splits")
    args, _ = parser.parse_known_args()


    base_dir   = Path(args.data_root) / "BNCI2014004"
    raw_dir    = base_dir / "raw"
    splits_dir = base_dir / "splits"

    # Step 1: 下载
    X, y, meta = download_raw(raw_dir, force_redownload=args.force_redownload)

    # Step 2: 划分并保存
    split_and_save(X, y, meta, splits_dir, force_resplit=args.force_resplit)

    # Step 3: 验证
    verify_splits(splits_dir)


if __name__ == "__main__":
    main()