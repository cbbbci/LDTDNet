"""Generate LDTDNet CAT topography figures.

The BCI IV-2a panel keeps the original CAT logic from plot_cat_figures.py.
The BCI IV-2b panel uses the discriminative CAT logic from
plot_cat_2b_discriminative_1.py.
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
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.spatial import cKDTree


CLASS_NAMES = ["Left Hand", "Right Hand", "Both Feet", "Tongue"]
CLASS_NAMES_2B = ["Left Hand", "Right Hand"]
TOPO_CMAP = "RdBu_r"
TOPO_CMAP_2B = LinearSegmentedColormap.from_list(
    "cat_2b_style",
    ["#f7f2ee", "#f6d7c3", "#ef9b72", "#d24b3a", "#8b0015"],
)
HEAD_R = 0.52

CH_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
_CH_POS = {
    "Fz": (0, .35),
    "FC3": (-.27, .22), "FC1": (-.12, .22), "FCz": (0, .22),
    "FC2": (.12, .22), "FC4": (.27, .22),
    "C5": (-.42, 0), "C3": (-.27, 0), "C1": (-.12, 0), "Cz": (0, 0),
    "C2": (.12, 0), "C4": (.27, 0), "C6": (.42, 0),
    "CP3": (-.27, -.22), "CP1": (-.12, -.22), "CPz": (0, -.22),
    "CP2": (.12, -.22), "CP4": (.27, -.22),
    "P1": (-.12, -.36), "Pz": (0, -.36), "P2": (.12, -.36),
    "POz": (0, -.45),
}
CH_XY = np.array([_CH_POS[ch] for ch in CH_NAMES])

CH_NAMES_2B = ["C3", "Cz", "C4"]
_CH_POS_2B = {
    "C3": (-0.27, 0.00),
    "Cz": (0.00, 0.00),
    "C4": (0.27, 0.00),
}
CH_XY_2B = np.array([_CH_POS_2B[ch] for ch in CH_NAMES_2B])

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
    print(f"  [Saved] {name}.pdf")


def draw_head_outline(ax, r=HEAD_R, lw=1.0, c="#333333"):
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(r * np.cos(th), r * np.sin(th), color=c, lw=lw, solid_capstyle="round", zorder=5)
    ax.plot([-.06, 0, .06], [r, r + .07, r], color=c, lw=lw, solid_capstyle="round", zorder=5)
    ex = np.array([-r - .02, -r - .05, -r - .05, -r - .02])
    ey = np.array([.06, .03, -.03, -.06])
    ax.plot(ex, ey, color=c, lw=lw, solid_capstyle="round", zorder=5)
    ax.plot(-ex, ey, color=c, lw=lw, solid_capstyle="round", zorder=5)


def plot_topo(ax, vals, vmin=-1, vmax=1, res=200, show_channels=True):
    xi = np.linspace(-HEAD_R, HEAD_R, res)
    Xi, Yi = np.meshgrid(xi, xi)
    mask = Xi ** 2 + Yi ** 2 <= HEAD_R ** 2

    bt = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    bx, by = HEAD_R * .98 * np.cos(bt), HEAD_R * .98 * np.sin(bt)
    _, idx = cKDTree(CH_XY).query(np.c_[bx, by])
    bv = vals[idx] * .5

    ax_all = np.r_[CH_XY[:, 0], bx]
    ay_all = np.r_[CH_XY[:, 1], by]
    av_all = np.r_[vals, bv]
    Zi = CloughTocher2DInterpolator(np.c_[ax_all, ay_all], av_all)(Xi, Yi)
    Zi[~mask] = np.nan

    ax.pcolormesh(Xi, Yi, Zi, cmap=TOPO_CMAP, vmin=vmin, vmax=vmax,
                  shading="gouraud", rasterized=True, zorder=1)
    draw_head_outline(ax)
    try:
        ax.contour(Xi, Yi, Zi, levels=8, colors="#555555", linewidths=0.3, alpha=0.5, zorder=4)
    except Exception:
        pass

    if show_channels:
        ax.scatter(CH_XY[:, 0], CH_XY[:, 1], s=6, c="black", zorder=6, linewidths=0)
        for ch in ["C3", "Cz", "C4", "Fz", "POz"]:
            if ch in _CH_POS:
                cx, cy = _CH_POS[ch]
                ax.text(cx, cy + 0.04, ch, ha="center", va="bottom",
                        fontsize=5, fontweight="bold", color="#222222", zorder=7)

    ax.set_xlim(-.65, .65)
    ax.set_ylim(-.60, .68)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_topo_2b(ax, vals, vmin=0, vmax=1, res=200, show_channels=True):
    xi = np.linspace(-HEAD_R, HEAD_R, res)
    Xi, Yi = np.meshgrid(xi, xi)
    mask = Xi ** 2 + Yi ** 2 <= HEAD_R ** 2

    bt = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    bx = HEAD_R * 0.98 * np.cos(bt)
    by = HEAD_R * 0.98 * np.sin(bt)

    _, idx = cKDTree(CH_XY_2B).query(np.c_[bx, by])
    boundary_vals = vals[idx] * 0.35

    interp_x = np.r_[CH_XY_2B[:, 0], bx]
    interp_y = np.r_[CH_XY_2B[:, 1], by]
    interp_v = np.r_[vals, boundary_vals]

    Zi = CloughTocher2DInterpolator(np.c_[interp_x, interp_y], interp_v)(Xi, Yi)
    Zi[~mask] = np.nan

    ax.pcolormesh(
        Xi, Yi, Zi,
        cmap=TOPO_CMAP_2B,
        vmin=vmin,
        vmax=vmax,
        shading="gouraud",
        rasterized=True,
        zorder=1,
    )

    draw_head_outline(ax)

    try:
        ax.contour(
            Xi, Yi, Zi,
            levels=8,
            colors="#7a6a63",
            linewidths=0.22,
            alpha=0.30,
            zorder=4,
        )
    except Exception:
        pass

    if show_channels:
        ax.scatter(
            CH_XY_2B[:, 0],
            CH_XY_2B[:, 1],
            s=12,
            c="black",
            zorder=6,
            linewidths=0,
        )

        for ch in CH_NAMES_2B:
            cx, cy = _CH_POS_2B[ch]
            ax.text(
                cx,
                cy + 0.04,
                ch,
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
                color="#222222",
                zorder=7,
            )

    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(-0.60, 0.68)
    ax.set_aspect("equal")
    ax.axis("off")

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


def load_model_only(exp_dir, seed, subject, device="cpu"):
    exp_dir = Path(exp_dir)
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, str(exp_dir.parent))
    from train import CRFNetModule

    ckpts = sorted(glob.glob(str(exp_dir / f"seed{seed}/checkpoints/sub{subject:02d}_best*.ckpt")))
    if not ckpts:
        raise FileNotFoundError(
            f"No checkpoint for S{subject:02d} under {exp_dir}/seed{seed}/checkpoints/"
        )

    plm = load_checkpoint_compatible(CRFNetModule, ckpts[0], device)
    return plm.model.to(device).eval()


def compute_cat(model, device="cpu"):
    import torch
    model.eval()
    clf_weight = None
    for name, param in model.classifier.named_parameters():
        if "weight" in name and param.dim() == 2:
            clf_weight = param.detach().cpu()
            break
    if clf_weight is None:
        return None

    dw_weight = model.stem.dw.weight.detach().cpu()
    dw_weight = dw_weight.squeeze(1).squeeze(-1)

    cat_maps = torch.abs(clf_weight @ dw_weight).numpy()
    for k in range(cat_maps.shape[0]):
        cat_maps[k] /= (cat_maps[k].max() + 1e-8)

    return {
        "cat_maps": cat_maps,
        "n_classes": int(clf_weight.shape[0]),
        "n_channels": int(dw_weight.shape[1]),
    }


def compute_cat_2b(model, device="cpu"):
    model.eval()

    clf_weight = None
    for name, param in model.classifier.named_parameters():
        if "weight" in name and param.dim() == 2:
            clf_weight = param.detach().cpu()
            break

    if clf_weight is None:
        return None

    dw_weight = model.stem.dw.weight.detach().cpu()
    dw_weight = dw_weight.squeeze(1).squeeze(-1)

    if dw_weight.shape[1] != 3:
        raise RuntimeError(f"Expected 3 EEG channels for BCI IV-2b, but got {dw_weight.shape[1]}.")

    raw_maps = (clf_weight @ dw_weight).numpy()

    if raw_maps.shape[0] != 2:
        raise RuntimeError(f"Expected 2 classes for BCI IV-2b, but got {raw_maps.shape[0]}.")

    # Discriminative contrast from plot_cat_2b_discriminative_1.py.
    left_map = raw_maps[1] - raw_maps[0]
    right_map = raw_maps[0] - raw_maps[1]

    cat_maps = np.stack([left_map, right_map], axis=0)
    cat_maps = np.maximum(cat_maps, 0)

    for k in range(cat_maps.shape[0]):
        vmax = np.max(cat_maps[k]) + 1e-8
        cat_maps[k] = cat_maps[k] / vmax

    print("  [CAT values]")
    print(f"  Left  Hand: C3={cat_maps[0,0]:.3f}, Cz={cat_maps[0,1]:.3f}, C4={cat_maps[0,2]:.3f}")
    print(f"  Right Hand: C3={cat_maps[1,0]:.3f}, Cz={cat_maps[1,1]:.3f}, C4={cat_maps[1,2]:.3f}")

    return {
        "cat_maps": cat_maps,
        "n_classes": int(clf_weight.shape[0]),
        "n_channels": int(dw_weight.shape[1]),
    }

def figure_cat(cat_data, n_classes, class_labels, save_dir):
    setup_plt()
    cat_maps = cat_data["cat_maps"]

    fig, axes = plt.subplots(1, n_classes, figsize=(2.35 * n_classes, 2.8))
    axes = [axes] if n_classes == 1 else axes.flatten()
    panels = ["(a)", "(b)", "(c)", "(d)"]

    for c in range(n_classes):
        ax = axes[c]
        vals = cat_maps[c]
        vabs = np.max(np.abs(vals))
        vals_norm = vals / (vabs + 1e-8)
        plot_topo(ax, vals_norm, vmin=-1, vmax=1, show_channels=True)
        ax.text(
            0.5,
            -0.12,
            f"{panels[c]} {class_labels[c]}",
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            transform=ax.transAxes,
        )

    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.18, top=0.98, wspace=0.08)
    save_figure(fig, save_dir, "Fig8_CAT")


def figure_cat_2b(cat_data, n_classes, class_labels, save_dir):
    setup_plt()
    cat_maps = cat_data["cat_maps"]
    panels = ["(a)", "(b)"]

    fig, axes = plt.subplots(
        1,
        n_classes,
        figsize=(2.2 * n_classes + 0.8, 2.6),
    )
    axes = [axes] if n_classes == 1 else axes.flatten()

    for c in range(n_classes):
        ax = axes[c]
        plot_topo_2b(
            ax,
            cat_maps[c],
            vmin=0,
            vmax=1,
            show_channels=True,
        )
        ax.text(
            0.5,
            -0.12,
            f"{panels[c]} {class_labels[c]}",
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            transform=ax.transAxes,
        )

    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.22, top=0.95, wspace=0.20)
    save_figure(fig, save_dir, "Fig_CAT_2b")

def parse_args():
    parser = argparse.ArgumentParser(description="Generate LDTDNet CAT topography figures.")
    parser.add_argument("--exp_dir_2a", type=str, default="results/batdnet_within_2a")
    parser.add_argument("--exp_dir_2b", type=str, default="results/20260330_0125_crfnet-2b-within_ep1000_seed-01234")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subject", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save_dir", type=str, default="new_cat")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.device in ("gpu", "GPU"):
        args.device = "cuda"

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CAT] Loading BCI IV-2a subject S{args.subject:02d} ...")
    model_2a = load_model_only(args.exp_dir_2a, args.seed, args.subject, args.device)
    cat_data_2a = compute_cat(model_2a, args.device)
    if cat_data_2a is None:
        raise RuntimeError("Could not compute CAT for BCI IV-2a: classifier weight was not found.")
    n_classes_2a = cat_data_2a["n_classes"]
    figure_cat(cat_data_2a, n_classes_2a, CLASS_NAMES[:n_classes_2a], save_dir)

    print(f"[CAT] Loading BCI IV-2b subject S{args.subject:02d} ...")
    model_2b = load_model_only(args.exp_dir_2b, args.seed, args.subject, args.device)
    cat_data_2b = compute_cat_2b(model_2b, args.device)
    if cat_data_2b is None:
        raise RuntimeError("Could not compute CAT for BCI IV-2b: classifier weight was not found.")
    n_classes_2b = cat_data_2b["n_classes"]
    figure_cat_2b(cat_data_2b, n_classes_2b, CLASS_NAMES_2B[:n_classes_2b], save_dir)

    print(f"[Done] CAT figures saved to {save_dir}/")


if __name__ == "__main__":
    main()

