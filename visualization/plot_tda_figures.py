"""Generate standalone TDA lag-weight and coefficient visualizations for LDTDNet.

This script extracts only Fig5_TDA_lags_compare and Fig6_TDA_coeffs from
plot_conbmsta_figures.py. It reads the saved TDA json files under
seed*/tda/ and does not generate other visualizations.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LAGS_MS = [64, 128, 256, 512, 1024]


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


def collect_tda_outputs(exp_dir, seed, subjects):
    outputs = []
    tda_dir = Path(exp_dir) / f"seed{seed}" / "tda"

    for subject in subjects:
        path = tda_dir / f"sub{subject:02d}_tda.json"
        if not path.exists():
            print(f"  [Skip] no TDA json: {path}")
            continue

        with path.open("r", encoding="utf-8") as fp:
            raw = json.load(fp)
        data = raw.get("best_ckpt", raw.get("final", raw.get("init", {})))

        if data:
            outputs.append({
                "alpha": data.get("alpha", 0),
                "beta": data.get("beta", 0),
                "lags_ms": data.get("lags_ms", LAGS_MS),
                "onset_weights": data.get("onset_weights", [0.2] * 5),
                "rebound_weights": data.get("rebound_weights", [0.2] * 5),
            })

    print(f"  Loaded {len(outputs)} subjects from {exp_dir}")
    return outputs


def figure_tda_lags_compare(tda_outputs_2a, tda_outputs_2b, save_dir):
    setup_plt()

    if len(tda_outputs_2a) == 0 or len(tda_outputs_2b) == 0:
        print("  [Skipped] No TDA data for lag comparison")
        return

    lags_ms = tda_outputs_2a[0]["lags_ms"]
    n_lags = len(lags_ms)

    on_2a = np.array([d["onset_weights"] for d in tda_outputs_2a])
    on_2a_mean = on_2a.mean(axis=0)
    on_2a_std = on_2a.std(axis=0)

    on_2b = np.array([d["onset_weights"] for d in tda_outputs_2b])
    on_2b_mean = on_2b.mean(axis=0)
    on_2b_std = on_2b.std(axis=0)

    x = np.arange(n_lags)
    w = 0.32

    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.2))
    fig.subplots_adjust(left=.16, right=.97, bottom=.20, top=.88)

    ax.bar(
        x - w / 2,
        on_2a_mean,
        yerr=on_2a_std,
        width=w,
        capsize=2.5,
        color="#E15759",
        alpha=0.82,
        edgecolor="gray",
        linewidth=0.4,
        label="BCI IV-2a",
        error_kw=dict(lw=0.7, capthick=0.7),
    )

    ax.bar(
        x + w / 2,
        on_2b_mean,
        yerr=on_2b_std,
        width=w,
        capsize=2.5,
        color="#4E79A7",
        alpha=0.82,
        edgecolor="gray",
        linewidth=0.4,
        label="BCI IV-2b",
        error_kw=dict(lw=0.7, capthick=0.7),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{ms:.0f}" for ms in lags_ms], fontsize=8)
    ax.set_xlabel("Lag (ms)", fontsize=9)
    ax.set_ylabel("Softmax weight", fontsize=9)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    dom_2a = int(np.argmax(on_2a_mean))
    dom_2b = int(np.argmax(on_2b_mean))

    ax.annotate(
        f"2a max: {lags_ms[dom_2a]:.0f}ms",
        xy=(dom_2a - w / 2, on_2a_mean[dom_2a]),
        xytext=(dom_2a + 0.5, on_2a_mean[dom_2a] + 0.10),
        fontsize=7,
        color="#E15759",
        arrowprops=dict(arrowstyle="->", color="#E15759", lw=0.8),
    )

    ax.annotate(
        f"2b max: {lags_ms[dom_2b]:.0f}ms",
        xy=(dom_2b + w / 2, on_2b_mean[dom_2b]),
        xytext=(dom_2b + 0.5, on_2b_mean[dom_2b] + 0.20),
        fontsize=7,
        color="#4E79A7",
        arrowprops=dict(arrowstyle="->", color="#4E79A7", lw=0.8),
    )

    save_figure(fig, save_dir, "Fig5_TDA_lags_compare")


def figure_tda_coeffs_single(tda_outputs, save_dir, dataset_name="2a", show_legend=True):
    setup_plt()

    if len(tda_outputs) == 0:
        print(f"  [Skipped] No TDA coefficient data for {dataset_name}")
        return

    alpha = np.array([d["alpha"] for d in tda_outputs])
    beta = np.array([d["beta"] for d in tda_outputs])

    alpha_mean = alpha.mean()
    beta_mean = beta.mean()

    print(f"[{dataset_name}] alpha mean = {alpha_mean:+.3f}")
    print(f"[{dataset_name}] beta mean  = {beta_mean:+.3f}")

    subjects = np.arange(1, len(alpha) + 1)

    color_alpha = "#E15759"
    color_beta = "#4E79A7"

    fig, ax_alpha = plt.subplots(1, 1, figsize=(4.6, 3.3))
    fig.subplots_adjust(left=0.15, right=0.82, bottom=0.18, top=0.88)

    ax_beta = ax_alpha.twinx()
    ax_beta.spines["right"].set_visible(True)
    ax_beta.spines["right"].set_linewidth(0.8)
    ax_beta.spines["right"].set_color(color_beta)

    s1 = ax_alpha.scatter(
        subjects,
        alpha,
        s=46,
        color=color_alpha,
        alpha=0.80,
        edgecolors="white",
        linewidths=0.6,
        marker="o",
        label=r"$\alpha$",
        zorder=3,
    )

    s2 = ax_beta.scatter(
        subjects,
        beta,
        s=50,
        color=color_beta,
        alpha=0.80,
        edgecolors="white",
        linewidths=0.6,
        marker="^",
        label=r"$\beta$",
        zorder=3,
    )

    ax_alpha.axhline(alpha.mean(), color=color_alpha, linestyle="--", linewidth=1.2, alpha=0.8)
    ax_beta.axhline(beta.mean(), color=color_beta, linestyle="--", linewidth=1.2, alpha=0.8)
    ax_alpha.axhline(0, color="gray", linestyle="-", linewidth=0.7, alpha=0.8)

    ax_alpha.set_xlabel("Subject", fontsize=10)
    ax_alpha.set_ylabel(r"$\alpha$ value", fontsize=10, color=color_alpha)
    ax_beta.set_ylabel(r"$\beta$ value", fontsize=10, color=color_beta)
    ax_alpha.set_xticks(subjects)
    ax_alpha.tick_params(axis="y", colors=color_alpha)
    ax_beta.tick_params(axis="y", colors=color_beta)
    ax_alpha.set_xlim(0.5, len(subjects) + 0.5)

    if show_legend:
        handles = [s1, s2]
        leg = ax_alpha.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.18, 0.5),
            frameon=True,
            fontsize=9,
        )
        leg.get_frame().set_edgecolor("#666666")
        leg.get_frame().set_linewidth(0.8)

    if dataset_name.lower() == "2a":
        panel_label = "(a) BCI IV-2a"
    else:
        panel_label = "(b) BCI IV-2b"
    ax_alpha.text(
        0.5,
        -0.23,
        panel_label,
        transform=ax_alpha.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="normal",
    )

    save_figure(fig, save_dir, f"Fig6_TDA_coeffs_{dataset_name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate standalone LDTDNet TDA visualizations.")
    parser.add_argument("--exp_dir_2a", type=str, default="results/batdnet_within_2a")
    parser.add_argument("--exp_dir_2b", type=str, default="results/20260330_0125_crfnet-2b-within_ep1000_seed-01234")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--save_dir", type=str, default="figures_tda")
    return parser.parse_args()


def main():
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("[Load] BCI IV-2a TDA outputs")
    tda_outputs_2a = collect_tda_outputs(args.exp_dir_2a, args.seed, args.subjects)

    print("[Load] BCI IV-2b TDA outputs")
    tda_outputs_2b = collect_tda_outputs(args.exp_dir_2b, args.seed, args.subjects)

    print("[Fig5] TDA lag-weight comparison")
    figure_tda_lags_compare(tda_outputs_2a, tda_outputs_2b, save_dir)

    print("[Fig6] TDA coefficients for BCI IV-2a")
    figure_tda_coeffs_single(tda_outputs_2a, save_dir, dataset_name="2a", show_legend=False)

    print("[Fig6] TDA coefficients for BCI IV-2b")
    figure_tda_coeffs_single(tda_outputs_2b, save_dir, dataset_name="2b", show_legend=True)

    print(f"[Done] TDA figures saved to {save_dir}/")


if __name__ == "__main__":
    main()