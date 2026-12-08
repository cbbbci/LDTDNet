"""TCN block-wise Grad-CAM heatmap.

Usage:
  python gradcam_tcn_heatmap.py --exp_dir results/xxx --seed 0
"""

import argparse, sys, glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T_PRIME   = 62
N_SECONDS = 4.0
TIME_STEP = N_SECONDS / T_PRIME

N_BLOCKS  = 4
DILATIONS = (1, 2, 4, 8)

HEAT_CMAP = "viridis"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "font.size": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9.5, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7,
})

def compute_block_gradcam(model, X, y, device="cpu", bs=32):
    """Compute temporal Grad-CAM saliency for each TCN depthwise Conv1d block."""
    import torch
    import torch.nn.functional as F

    model.eval()
    dw_conv_layers = []
    for layer in model.tcn.net:
        if isinstance(layer, torch.nn.Conv1d) and layer.groups == layer.in_channels:
            dw_conv_layers.append(layer)

    dw_conv_layers = dw_conv_layers[:N_BLOCKS]

    if len(dw_conv_layers) < N_BLOCKS:
        raise RuntimeError(
            f"Expected {N_BLOCKS} depthwise Conv1d layers, but found {len(dw_conv_layers)}."
        )

    activations = {f"block{i}": [] for i in range(1, N_BLOCKS + 1)}
    gradients   = {f"block{i}": [] for i in range(1, N_BLOCKS + 1)}
    all_labels, all_preds = [], []

    handles = []
    for bi, layer in enumerate(dw_conv_layers):
        li = bi + 1
        def mk_fwd(b):
            def fwd_hook(m, inp, out):
                activations[f"block{b}"].append(out.transpose(1, 2).detach())
            return fwd_hook
        def mk_bwd(b):
            def bwd_hook(m, gin, gout):
                gradients[f"block{b}"].append(gout[0].transpose(1, 2))
            return bwd_hook
        handles.append(layer.register_forward_hook(mk_fwd(li)))
        handles.append(layer.register_full_backward_hook(mk_bwd(li)))

    for s in range(0, len(X), bs):
        e = min(s + bs, len(X))
        xb = torch.from_numpy(X[s:e]).float().to(device).detach().requires_grad_(True)
        xe = model.stem(xb)
        x_seq = xe.transpose(1, 2)
        if model.cfg.pos_emb_mode == "before_tcn" and model.pos_embedding is not None:
            x_seq = x_seq + model.pos_embedding

        x_seq = model.tcn(x_seq)
        if model.cfg.pos_emb_mode == "after_tcn" and model.pos_embedding is not None:
            x_seq = x_seq + model.pos_embedding
            
        x_seq = model.ln_out(x_seq)
        feat  = model.tda(x_seq) if model.tda is not None else x_seq.mean(dim=1)
        logits = model.classifier(feat)
        preds = logits.argmax(1).cpu().numpy()
        all_labels.append(y[s:e])
        all_preds.append(preds)
        for i in range(xb.shape[0]):
            model.zero_grad()
            if xb.grad is not None:
                xb.grad.zero_()
            logits[i, preds[i]].backward(retain_graph=(i < xb.shape[0] - 1))
        for bi in range(1, N_BLOCKS + 1):
            acts  = activations[f"block{bi}"][-1]
            grads = gradients[f"block{bi}"][-1]
            w     = grads.mean(dim=-1, keepdim=True)      # (B, T, 1)
            sal   = F.relu((w * acts).sum(dim=-1))         # (B, T)
            sal   = sal / (sal.max(dim=-1, keepdim=True)[0] + 1e-8)  # per-trial norm
            activations[f"block{bi}"].append(sal.cpu())
        for bi in range(1, N_BLOCKS + 1):
            activations[f"block{bi}"] = activations[f"block{bi}"][-1:]
            gradients[f"block{bi}"]    = gradients[f"block{bi}"][-1:]

    for h in handles:
        h.remove()

    result = {}
    for bi in range(1, N_BLOCKS + 1):
        key = f"block{bi}"
        result[key] = torch.cat(activations[key], dim=0).numpy() \
            if activations[key] else np.zeros((len(X), T_PRIME))
    result["labels"] = np.concatenate(all_labels)
    result["preds"]  = np.concatenate(all_preds)
    return result

def load_model(exp_dir, seed, subject, data_dir, device="cpu"):
    sys.path.insert(0, str(Path(exp_dir).parent))
    from train import CRFNetModule, z_score_norm
    import torch

    ckpts = glob.glob(str(Path(exp_dir) / f"seed{seed}/checkpoints/sub{subject:02d}_best*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint for S{subject:02d}")

    try:
        plm = CRFNetModule.load_from_checkpoint(ckpts[0], map_location=device, strict=True)
    except RuntimeError as exc:
        message = str(exc)
        compatible_missing_keys = (
            "model.pooling.onset_gate",
            "model.pooling.rebound_gate",
            "model.pooling.alpha",
            "model.pooling.beta",
        )
        if all(key in message for key in compatible_missing_keys):
            print(
                "[Warning] Checkpoint is missing DTTA pooling gate parameters; "
                "loading with strict=False."
            )
            plm = CRFNetModule.load_from_checkpoint(ckpts[0], map_location=device, strict=False)
        else:
            raise
    model = plm.model.to(device).eval()

    data_dir = Path(data_dir)
    Xtr = np.load(data_dir / f"S{subject:02d}_X_train.npy")
    Xte = np.load(data_dir / f"S{subject:02d}_X_test.npy")
    yte = np.load(data_dir / f"S{subject:02d}_y_test.npy")

    _, Xte = z_score_norm(Xtr, Xte)
    return model, Xte, yte

def plot_heatmap(block_sal, save_dir, fname="GradCAM_TCNHeatmap", cmap=HEAT_CMAP, panel_label=None, show_block_labels=True, show_colorbar=False):
    
    time_ax = np.linspace(0, N_SECONDS, T_PRIME)

    block_means = []
    for bi in range(1, N_BLOCKS + 1):
        data = block_sal[f"block{bi}"].mean(axis=0)   # (T,)
        block_means.append(data)

    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    fig.subplots_adjust(left=0.10, right=0.79, bottom=0.24, top=0.88)

    heat_data = np.stack(block_means, axis=0)   # (4, 62)

    for i in range(N_BLOCKS):
        vmax = heat_data[i].max()
        if vmax > 0:
            heat_data[i] = heat_data[i] / vmax

    im = ax.imshow(
        heat_data,
        aspect="auto",
        cmap=cmap,
        vmin=0, vmax=1,
        origin="upper",
        interpolation="nearest"
    )
    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.ax.tick_params(labelsize=9)

    for i in range(1, N_BLOCKS):
        ax.axhline(i - 0.5, color="white", lw=1.5, zorder=5)

    n_x = 5
    xticks = np.linspace(0, T_PRIME - 1, n_x).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{time_ax[i]:.1f}" for i in xticks], fontsize=10)
    ax.set_xlim(-0.5, T_PRIME - 0.5)

    if show_block_labels:
        ax.set_yticks(range(N_BLOCKS))
        ax.set_yticklabels([f"Block {i+1}" for i in range(N_BLOCKS)], fontsize=10)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    ax.set_xlabel("Time (s)", fontsize=11, fontweight="bold")
    if panel_label is not None:
        fig.text(0.45, 0.03, panel_label, ha="center", va="center", fontsize=12, fontweight="normal", family="serif")

    '''
    ax.set_ylabel("TCN Block", fontsize=11, fontweight="bold")
    '''

    '''
    ax.set_title(
        "Temporal Saliency Map: TCN Block-wise Grad-CAM",
        fontsize=12, fontweight="bold", pad=8)
    '''

    for ext, dpi in [("pdf", 600), ("png", 300)]:
        out = save_dir / f"{fname}.{ext}"
        fig.savefig(str(out), dpi=dpi, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"  [Saved] {fname}.pdf  ({out})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir",   type=str,  required=True)
    ap.add_argument("--seed",      type=int,  default=0)
    ap.add_argument("--subject",  type=int,  default=3)
    ap.add_argument("--device",    type=str,  default="cpu")
    ap.add_argument("--data_dir", type=str, 
                    default="../conA/raw_data/BNCI2014001/splits", help="Path to dataset splits.")
    ap.add_argument("--save_dir", type=str,  default="figures_gradcam")
    ap.add_argument("--cmap",     type=str,  default=HEAT_CMAP,
                    choices=["viridis", "plasma", "magma", "inferno", "hot"])
    args = ap.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.device in ("gpu", "GPU"):
        args.device = "cuda"

    print(f"\n[Load] S{args.subject:02d} ...")
    model, Xte, yte = load_model(args.exp_dir, args.seed, args.subject, args.data_dir, args.device)
    block_sal = compute_block_gradcam(model, Xte, yte, args.device)
    n_ok = (block_sal["preds"] == block_sal["labels"]).sum()
    print(f"[Done] {n_ok}/{len(yte)} correct")
    if "2b" in args.exp_dir.lower():
        panel_label = "(b) BCI IV-2b"
        show_block_labels = False
        show_colorbar = True
    else:
        panel_label = "(a) BCI IV-2a"
        show_block_labels = True
        show_colorbar = False

    plot_heatmap(
        block_sal,
        save_dir,
        fname=f"GradCAM_TCNHeatmap_S{args.subject:02d}",
        cmap=args.cmap,
        panel_label=panel_label,
        show_block_labels=show_block_labels,
        show_colorbar=show_colorbar,
    )

    print(f"\nDone. Figures saved to {save_dir}/")

if __name__ == "__main__":
    main()
