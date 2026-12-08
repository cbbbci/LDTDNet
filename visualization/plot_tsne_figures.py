"""Generate standalone t-SNE visualizations for LDTDNet.

The script extracts only the t-SNE workflow from plot_conbmsta_figures.py.
It loads trained checkpoints, extracts intermediate features, and saves t-SNE
figures for BCI IV-2a and BCI IV-2b without generating other visualizations.
"""

import argparse
import glob
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CLASS_COLORS = ["#D62728", "#2CA02C", "#1F77B4", "#FF7F0E"]
CLASS_NAMES = ["Left Hand", "Right Hand", "Both Feet", "Tongue"]
CLASS_NAMES_2B = ["Left Hand", "Right Hand"]

COMPATIBLE_MISSING_KEYS = {
    "model.pooling.onset_gate",
    "model.pooling.rebound_gate",
    "model.pooling.alpha",
    "model.pooling.beta",
}


def setup_plt():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
    })


def save_figure(fig, save_dir, name):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        dpi = 300 if ext == "png" else 600
        fig.savefig(
            str(save_dir / f"{name}.{ext}"),
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.05,
        )
    plt.close(fig)
    print(f"  [Saved] {save_dir / (name + '.pdf')}")


def flatten_feat(feat):
    if feat is None:
        return None
    if feat.ndim == 2:
        return feat
    return feat.mean(axis=2) if feat.shape[1] < feat.shape[2] else feat.mean(axis=1)


def compute_tsne(feat_2d, perplexity=30, seed=42):
    from sklearn.manifold import TSNE

    p = min(perplexity, max(5, feat_2d.shape[0] - 1))
    try:
        return TSNE(
            n_components=2,
            perplexity=p,
            max_iter=1000,
            random_state=seed,
            init="pca",
            learning_rate="auto",
        ).fit_transform(feat_2d)
    except TypeError:
        return TSNE(
            n_components=2,
            perplexity=p,
            n_iter=1000,
            random_state=seed,
            init="pca",
            learning_rate="auto",
        ).fit_transform(feat_2d)


def load_checkpoint_compatible(CRFNetModule, ckpt_path, device):
    try:
        return CRFNetModule.load_from_checkpoint(ckpt_path, map_location=device)
    except RuntimeError as err:
        message = str(err)
        quoted_keys = set(re.findall(r'"([^"]+)"', message))
        is_only_compatible_missing = bool(quoted_keys) and quoted_keys.issubset(COMPATIBLE_MISSING_KEYS)
        if not is_only_compatible_missing or "size mismatch" in message:
            raise
        print(
            "  [Warning] Loaded checkpoint with strict=False because "
            f"DTTA pooling keys are absent: {sorted(quoted_keys)}"
        )
        return CRFNetModule.load_from_checkpoint(
            ckpt_path,
            map_location=device,
            strict=False,
        )


def load_model_and_data(exp_dir, data_dir, seed, subject, device="cpu"):
    exp_dir = Path(exp_dir)
    data_dir = Path(data_dir)
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, str(exp_dir.parent))

    from train import CRFNetModule, z_score_norm

    ckpts = sorted(glob.glob(str(exp_dir / f"seed{seed}/checkpoints/sub{subject:02d}_best*.ckpt")))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint for S{subject:02d} under {exp_dir}/seed{seed}/checkpoints/")

    print(f"  [Checkpoint] {ckpts[0]}")
    plm = load_checkpoint_compatible(CRFNetModule, ckpts[0], device)
    model = plm.model.to(device).eval()

    x_train = np.load(data_dir / f"S{subject:02d}_X_train.npy")
    x_test = np.load(data_dir / f"S{subject:02d}_X_test.npy")
    y_test = np.load(data_dir / f"S{subject:02d}_y_test.npy")

    _, x_test_norm = z_score_norm(x_train, x_test)
    return model, x_test_norm, y_test


def extract_features(model, x_data, y_data, device="cpu", batch_size=64):
    import torch

    model.eval()
    keys = ["stem_out", "tcn_out", "final_feat"]
    feats = {key: [] for key in keys}
    labels = []

    with torch.no_grad():
        for start in range(0, len(x_data), batch_size):
            end = min(start + batch_size, len(x_data))
            xb = torch.from_numpy(x_data[start:end]).float().to(device)
            _, _, _, feature_dict = model(xb, return_features=True)
            for key in keys:
                if key in feature_dict:
                    feats[key].append(feature_dict[key].detach().cpu().numpy())
            labels.append(y_data[start:end])

    result = {"labels": np.concatenate(labels)}
    for key, chunks in feats.items():
        if chunks:
            result[key] = np.concatenate(chunks)

    if "final_feat" in result:
        result["tda_feat"] = result["final_feat"]
    return result


def draw_tsne_stage(feat, labels, n_classes, class_colors, panel, stage_name, save_name, save_dir):
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 3.4))
    fig.subplots_adjust(left=.08, right=.98, bottom=.10, top=.98)

    feat_2d = flatten_feat(feat)
    if feat_2d is None:
        plt.close(fig)
        return

    if feat_2d.shape[1] > 50:
        from sklearn.decomposition import PCA
        feat_2d = PCA(n_components=50, random_state=42).fit_transform(feat_2d)

    perplexity = min(30, max(5, feat_2d.shape[0] // 5))
    embedding = compute_tsne(feat_2d, perplexity=perplexity)

    for cls_idx in range(min(n_classes, len(class_colors))):
        mask = labels == cls_idx
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=class_colors[cls_idx],
            s=18,
            alpha=.75,
            edgecolors="white",
            linewidths=.25,
            zorder=3,
            rasterized=True,
        )

    ax.text(
        .5,
        -.07,
        f"{panel} {stage_name}",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        transform=ax.transAxes,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#333333")

    save_figure(fig, save_dir, save_name)


def figure_tsne(feats, labels, n_classes, class_labels, save_dir):
    setup_plt()
    stage_keys = ["stem_out", "tcn_out", "final_feat"]
    stage_names = ["After RTSE", "After RTSE+DTCM", "Final"]
    panels = ["(a)", "(b)", "(c)"]
    save_names = ["Fig1_tSNE_stem", "Fig1_tSNE_dtcm", "Fig1_tSNE_final"]

    for key, name, panel, save_name in zip(stage_keys, stage_names, panels, save_names):
        feat = feats.get(key)
        if feat is not None:
            draw_tsne_stage(feat, labels, n_classes, CLASS_COLORS, panel, name, save_name, save_dir)


def figure_tsne_2b(feats, labels, save_dir):
    setup_plt()
    stage_keys = ["stem_out", "tcn_out", "final_feat"]
    stage_names = ["After RTSE", "After RTSE+DTCM", "Final"]
    panels = ["(a)", "(b)", "(c)"]
    save_names = [
        "Fig1_tSNE_2b_stem",
        "Fig1_tSNE_2b_dtcm",
        "Fig1_tSNE_2b_final",
    ]

    for key, name, panel, save_name in zip(stage_keys, stage_names, panels, save_names):
        feat = feats.get(key)
        if feat is not None:
            draw_tsne_stage(feat, labels, 2, CLASS_COLORS[:2], panel, name, save_name, save_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate standalone LDTDNet t-SNE figures.")
    parser.add_argument("--exp_dir_2a", type=str, default="results/batdnet_within_2a")
    parser.add_argument("--exp_dir_2b", type=str, default="results/20260330_0125_crfnet-2b-within_ep1000_seed-01234")
    parser.add_argument("--data_dir_2a", type=str, default="../conA/raw_data/BNCI2014001/splits")
    parser.add_argument("--data_dir_2b", type=str, default="../conA/raw_data/BNCI2014004/splits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--demo_subject", type=int, default=3)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save_dir", type=str, default="figures_tsne")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device in ("gpu", "GPU"):
        args.device = "cuda"

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[2a t-SNE] Subject S{args.demo_subject:02d}, seed={args.seed}")
    model_2a, x_2a, y_2a = load_model_and_data(
        args.exp_dir_2a,
        args.data_dir_2a,
        args.seed,
        args.demo_subject,
        args.device,
    )
    feats_2a = extract_features(model_2a, x_2a, y_2a, args.device)
    labels_2a = feats_2a.pop("labels")
    figure_tsne(feats_2a, labels_2a, len(CLASS_NAMES), CLASS_NAMES, save_dir)

    tsne_2b_dir = save_dir / "2b-tsne"
    tsne_2b_dir.mkdir(parents=True, exist_ok=True)

    for subject in args.subjects:
        print(f"[2b t-SNE] Subject S{subject:02d}, seed={args.seed}")
        model_2b, x_2b, y_2b = load_model_and_data(
            args.exp_dir_2b,
            args.data_dir_2b,
            args.seed,
            subject,
            args.device,
        )
        feats_2b = extract_features(model_2b, x_2b, y_2b, args.device)
        labels_2b = feats_2b.pop("labels")
        subject_dir = tsne_2b_dir / f"S{subject:02d}"
        subject_dir.mkdir(parents=True, exist_ok=True)
        figure_tsne_2b(feats_2b, labels_2b, subject_dir)

    print(f"[Done] t-SNE figures saved to {save_dir}/")


if __name__ == "__main__":
    main()