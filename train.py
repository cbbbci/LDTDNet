"""
train.py — Unified training script for CRFNet on BCI Competition IV 2a / 2b

CRFNet: Complementary Receptive Field Network for EEG Motor Imagery
  Contribution 1: CRF-Sep — Complementary Receptive Field Separable Convolution
  Contribution 2: TDA    — Temporal Dynamics Aggregation (ERD/ERS-aware pooling)

Datasets:
  2a (BNCI2014_001): 9 subjects, 22 channels, 4 classes, 250Hz, 1000 samples
  2b (BNCI2014_004): 9 subjects, 3 channels,  2 classes, 250Hz, 1000 samples

Evaluation protocols:
  within: Subject-dependent (train on session T, test on session E)
  loso:   Leave-One-Subject-Out (train on 8 subjects, test on 1)

Usage:
  # ── Main experiments ──
  python train.py --dataset 2a --protocol within --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2a --protocol loso   --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2b --protocol within --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2b --protocol loso   --gpu 0 --seeds 0 1 2 3 4

  # ── Ablation studies ──
  python train.py --dataset 2a --protocol within --ablation vanilla  --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2a --protocol within --ablation no_crf   --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2a --protocol within --ablation no_tda   --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2a --protocol within --ablation matching --gpu 0 --seeds 0 1 2 3 4
  python train.py --dataset 2a --protocol within --ablation uniform  --gpu 0 --seeds 0 1 2 3 4

  # ── Quick debug ──
  python train.py --dataset 2a --protocol within --gpu 0 --seeds 0 --subjects 1 --epochs 50
  python train.py --list_ablations
"""
import argparse, glob, json, math, os, random, time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
import pytorch_lightning as pl
import torch, torch.nn.functional as F
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from models.ldtdnet import LDTDNet, BMSTAConfig


# ═══════════════════════════════════════════════════════════════════
# Dataset / Protocol configurations
# ═══════════════════════════════════════════════════════════════════
DATASET_CFG = {
    "2a": {
        "data_dir": "../conA/raw_data/BNCI2014001/splits",
        "n_subjects": 9,
        "name": "BNCI2014_001",
    },
    "2b": {
        "data_dir": "../conA/raw_data/BNCI2014004/splits",
        "n_subjects": 9,
        "name": "BNCI2014_004",
    },
}

PROTOCOL_CFG = {
    "within": {
        "max_epochs": 1000, "patience": 1000, "batch_size": 64,
        "lr": 0.001, "warmup_epochs": 20,
        "bmsta_overrides": {"stem_drop": 0.3, "tcn_drop": 0.3, "clf_drop": 0.5},
        "num_workers": 0, "drop_last": False,
    },
    "loso": {
        "max_epochs": 200, "patience": 200, "batch_size": 256,
        "lr": 0.004, "warmup_epochs": 10,
        "bmsta_overrides": {"stem_drop": 0.2, "tcn_drop": 0.2, "clf_drop": 0.3},
        "num_workers": 4, "drop_last": True,
    },
}


# ═══════════════════════════════════════════════════════════════════
# Ablation presets — minimal but sufficient for SCI
#
# Paper Table layout:
#   Table 2: 2×2 factorial (CRF-Sep × TDA)
#            → vanilla, no_crf, no_tda, full
#   Table 3: CRF-Sep kernel assignment strategy
#            → full(7,15,31), matching(31,15,7), uniform(15,15,15)
#   Table 4: Component analysis (supplementary)
#            → no_tcn, no_pos
# ═══════════════════════════════════════════════════════════════════
ABLATION_PRESETS = {
    # ── Table 2: 2×2 factorial ablation ──
    "vanilla":  {"d": "Baseline: no CRF-Sep, no TDA",
                 "m": {}, "c": {"sep_kernels": None, "pooling": "gap", "use_tda": False}},
    "no_crf":   {"d": "+TDA only (uniform sep k=16)",
                 "m": {}, "c": {"sep_kernels": None}},
    "no_tda":   {"d": "+CRF-Sep only (mean pool)",
                 "m": {}, "c": {"pooling": "gap", "use_tda": False}},
    # full = default → CRF-Sep(7,15,31) + TDA

    # ── Table 3: CRF-Sep kernel assignment strategy ──
    "matching": {"d": "Matching (31,15,7): low→wide, beta→narrow",
                 "m": {}, "c": {"sep_kernels": (31, 15, 7)}},
    "uniform":  {"d": "Uniform  (15,15,15): same kernel, heterogeneous channels",
                 "m": {}, "c": {"sep_kernels": (15, 15, 15)}},
    "uniform_ts":{"d":"Uniform T&S: TK=(63,63,63), SK=(15,15,15)",
                 "m":{"kernel_lengths": (63, 63, 63)},
                 "c":{"sep_kernels": (15, 15, 15)}},
    "uniform_t":{"d":"Uniform T: TK=(63,63,63), SK=(7,15,31)",
                 "m":{"kernel_lengths": (63, 63, 63)},
                 "c":{"sep_kernels": (7, 15, 31)}},
    # full = Complementary (7,15,31): low→narrow, beta→wide → RF equalization

    # ── Table 4 (supplementary): component analysis ──
    "no_tcn":   {"d": "No TCN (stem → pool → classifier)",
                 "m": {}, "c": {"use_tcn": False}},
    "no_pos":   {"d": "No positional embedding",
                 "m": {}, "c": {"pos_emb_mode": "none"}},
}

POOLING_CHOICES = ("dtta", "gap", "attn", "learnable")


# ═══════════════════════════════════════════════════════════════════
# Base experiment config (shared across datasets/protocols)
# ═══════════════════════════════════════════════════════════════════
BASE_CONFIG = {
    "seeds": [0],
    "weight_decay": 0.01,
    "n_aug": 5,
    "use_zscore": True,
    "model": {
        "F1": 8, "D": 2,
        "kernel_lengths": (125, 63, 25),
        "p1": 4, "p2": 4,
        "ms_dropout": 0.3,
    },
    "bmsta_cfg": dict(
        stem_drop=0.3,
        sep_kernels=(7, 15, 31),          # CRF-Sep: complementary assignment
        tcn_drop=0.3,
        tcn_dilations=(1, 2, 4, 8),
        tcn_kernel=5,
        pos_emb_mode="before_tcn",
        use_tcn=True,
        clf_drop=0.5,
        pooling="dtta",
        use_tda=True,
        tda_lags=(1, 2, 4, 8, 16),
    ),
    "loss": {"label_smoothing": 0.1},
}


# ═══════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("medium")


def z_score_norm(Xtr, Xte):
    N, C, T = Xtr.shape
    tr2d = Xtr.transpose(1, 0, 2).reshape(C, -1).T
    te2d = Xte.transpose(1, 0, 2).reshape(C, -1).T
    sc = StandardScaler().fit(tr2d)
    def _t(X, n):
        return sc.transform(X).T.reshape(C, n, T).transpose(1, 0, 2).astype(np.float32)
    return _t(tr2d, N), _t(te2d, Xte.shape[0])


def interaug(bx, by, n_chunks=8, n_aug=5):
    """Segment-level inter-trial augmentation (SegAug)."""
    B, C, T = bx.shape
    cl = T // n_chunks; Tt = cl * n_chunks
    ax, ay = [], []
    for cls in torch.unique(by):
        xc = bx[by == cls]; Nc = xc.shape[0]
        if Nc == 0: continue
        chunks = xc[:, :, :Tt].reshape(Nc, C, n_chunks, cl).permute(0, 2, 1, 3)
        for _ in range(Nc * n_aug):
            pick = torch.randint(0, Nc, (n_chunks,), device=bx.device)
            s = chunks[pick, torch.arange(n_chunks, device=bx.device)] \
                .permute(1, 0, 2).reshape(C, Tt)
            ax.append(s); ay.append(cls)
    if not ax: return bx, by, B
    ax = torch.stack(ax); ay = torch.stack(ay)
    if Tt < T: ax = F.pad(ax, (0, T - Tt))
    return torch.cat([bx, ax], 0), torch.cat([by, ay], 0), B


def load_within_data(sub_id, data_dir):
    """Load within-subject split."""
    d = Path(data_dir)
    return (np.load(d / f"S{sub_id:02d}_X_train.npy"),
            np.load(d / f"S{sub_id:02d}_y_train.npy"),
            np.load(d / f"S{sub_id:02d}_X_test.npy"),
            np.load(d / f"S{sub_id:02d}_y_test.npy"))


def load_loso_data(target_sub, all_subjects, data_dir):
    """Load LOSO split: train on all sessions of N-1 subjects."""
    d = Path(data_dir)
    Xtr_l, ytr_l, Xte_l, yte_l = [], [], [], []
    for sub in all_subjects:
        Xa = np.concatenate([np.load(d / f"S{sub:02d}_X_train.npy"),
                             np.load(d / f"S{sub:02d}_X_test.npy")])
        ya = np.concatenate([np.load(d / f"S{sub:02d}_y_train.npy"),
                             np.load(d / f"S{sub:02d}_y_test.npy")])
        if sub == target_sub:
            Xte_l.append(Xa); yte_l.append(ya)
        else:
            Xtr_l.append(Xa); ytr_l.append(ya)
    return (np.concatenate(Xtr_l), np.concatenate(ytr_l),
            np.concatenate(Xte_l), np.concatenate(yte_l))


class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, opt, warm, total, eta=0.01):
        self.warm = warm; self.total = total; self.eta = eta
        super().__init__(opt)
    def get_lr(self):
        ep = self.last_epoch
        if ep < self.warm:
            sc = (ep + 1) / max(self.warm, 1)
        else:
            p = (ep - self.warm) / max(self.total - self.warm, 1)
            sc = self.eta + 0.5 * (1 - self.eta) * (1 + math.cos(math.pi * p))
        return [b * sc for b in self.base_lrs]


class _MetricLogger(Callback):
    def __init__(self):
        self.tl, self.ta, self.vl, self.va, self.lr_h = [], [], [], [], []
        self.best_val = 0.; self.best_ep = 0
    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        self.tl.append(float(m.get("train_loss", 0)))
        self.ta.append(float(m.get("orig_train_acc", 0)))
        self.lr_h.append(float(m.get("lr", 0)))
    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics; v = float(m.get("val_acc", 0))
        self.vl.append(float(m.get("val_loss", 0))); self.va.append(v)
        if v > self.best_val:
            self.best_val = v; self.best_ep = trainer.current_epoch
        pl_module.log("best_val", self.best_val, prog_bar=True)
        pl_module.log("best_ep", float(self.best_ep), prog_bar=True)
    def save_npz(self, path):
        n = min(len(self.tl), len(self.va))
        np.savez(path, train_loss=np.array(self.tl[:n]),
                 train_acc=np.array(self.ta[:n]),
                 val_loss=np.array(self.vl[:n]),
                 val_acc=np.array(self.va[:n]),
                 lr=np.array(self.lr_h[:n]),
                 best_val_acc=self.best_val, best_val_epoch=self.best_ep)


# ═══════════════════════════════════════════════════════════════════
# Lightning Module
# ═══════════════════════════════════════════════════════════════════
class CRFNetModule(pl.LightningModule):
    def __init__(self, model_kwargs, bmsta_cfg_dict, loss_cfg,
                 lr=1e-3, wd=0.01, we=20, na=5):
        super().__init__()
        self.save_hyperparameters()
        self.model = LDTDNet(**model_kwargs, cfg=BMSTAConfig(**bmsta_cfg_dict))
        self.lc = loss_cfg; self.na = na
        self.test_preds = []; self.test_targets = []; self.test_confmat = None

    def training_step(self, batch, _):
        x, y = batch
        xc, yc, ob = interaug(x, y, n_aug=self.na)
        lo, _, _ = self.model(xc)
        loss = F.cross_entropy(lo, yc,
                               label_smoothing=self.lc.get("label_smoothing", 0.1))
        oa = (lo[:ob].argmax(1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("orig_train_acc", oa, prog_bar=True, on_step=False, on_epoch=True)
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"],
                 prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        x, y = batch; lo, _, _ = self.model(x)
        self.log("val_loss", F.cross_entropy(lo, y), prog_bar=True)
        self.log("val_acc", (lo.argmax(1) == y).float().mean(), prog_bar=True)

    def on_test_epoch_start(self):
        self.test_preds = []; self.test_targets = []

    def test_step(self, batch, _):
        x, y = batch; lo, _, _ = self.model(x)
        self.test_preds.append(lo.argmax(1).cpu())
        self.test_targets.append(y.cpu())

    def on_test_epoch_end(self):
        p = torch.cat(self.test_preds).numpy()
        t = torch.cat(self.test_targets).numpy()
        cm = confusion_matrix(t, p, labels=list(range(self.model.n_classes)))
        self.log("test_acc", float((p == t).mean()))
        self.log("test_kappa", float(cohen_kappa_score(p, t)))
        self.test_confmat = cm

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                weight_decay=self.hparams.wd)
        sch = WarmupCosineScheduler(opt, self.hparams.we, self.trainer.max_epochs)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


# ═══════════════════════════════════════════════════════════════════
# Per-subject training loop (unified for within / LOSO)
# ═══════════════════════════════════════════════════════════════════
def run_subject(sub_id, all_subjects, exp_dir, config, seed, gpu_id,
                dataset_cfg, protocol):
    seed_everything(seed)
    log_lines = []
    log = lambda msg: (print(msg), log_lines.append(msg))

    tag = "LOSO" if protocol == "loso" else "Within"
    log(f"\n{'=' * 22} {tag} S{sub_id:02d} seed={seed} {'=' * 22}")

    data_dir = dataset_cfg["data_dir"]
    dirs = {k: exp_dir / f"seed{seed}" / k
            for k in ["checkpoints", "logs", "tda"]}
    for d in dirs.values(): d.mkdir(parents=True, exist_ok=True)
    for old in glob.glob(str(dirs["checkpoints"] / f"sub{sub_id:02d}_best*.ckpt")):
        os.remove(old)

    # ── Load data ──
    if protocol == "loso":
        Xtr, ytr, Xte, yte = load_loso_data(sub_id, all_subjects, data_dir)
    else:
        Xtr, ytr, Xte, yte = load_within_data(sub_id, data_dir)

    if config.get("use_zscore", True):
        Xtrn, Xten = z_score_norm(Xtr, Xte)
        norm_name = "z-score"
    else:
        Xtrn = Xtr.astype(np.float32, copy=False)
        Xten = Xte.astype(np.float32, copy=False)
        norm_name = "none"
        
    nc = int(len(np.unique(ytr)))
    nch = int(Xtr.shape[1])
    ts = int(Xtr.shape[2])
    log(f"  Data: {nch}ch {nc}cls | train={Xtr.shape[0]} test={Xte.shape[0]}")
    log(
        f"  Preprocess: normalization={norm_name} | "
        f"S&R n_aug={config['n_aug']}"
    )
    log(
        f"  DTCM dilation={config['bmsta_cfg']['tcn_dilations']}"
    )
    log(f"  Temporal pooling={config['bmsta_cfg'].get('pooling', 'dtta')}")


    pcfg = PROTOCOL_CFG[protocol]
    trl = DataLoader(EEGDataset(Xtrn, ytr), batch_size=config["batch_size"],
                     shuffle=True, num_workers=pcfg["num_workers"],
                     pin_memory=True, drop_last=pcfg["drop_last"])
    tel = DataLoader(EEGDataset(Xten, yte), batch_size=config["batch_size"],
                     shuffle=False, num_workers=pcfg["num_workers"],
                     pin_memory=True)

    model_kwargs = dict(n_channels=nch, n_classes=nc,
                        time_sample_num=ts, **config["model"])
    plm = CRFNetModule(model_kwargs, config["bmsta_cfg"], config["loss"],
                        config["lr"], config["weight_decay"],
                        config["warmup_epochs"], config["n_aug"])
    np_ = sum(p.numel() for p in plm.model.parameters() if p.requires_grad)
    log(f"  Params={np_:,}  emb={plm.model.emb_size}  "
        f"CRF={plm.model.stem.bc_mode}  "
        f"pooling={plm.model.cfg.pooling}  TDA={plm.model.tda is not None}")

    # ── TDA tracking ──
    tda_data = {}
    try: tda_data["init"] = plm.model.extract_tda_info()
    except: pass

    # ── Callbacks ──
    ckpt_cb = ModelCheckpoint(dirpath=str(dirs["checkpoints"]),
                              monitor="val_acc", mode="max", save_top_k=1,
                              filename=f"sub{sub_id:02d}_best")
    met_cb = _MetricLogger()
    es_cb = EarlyStopping(monitor="val_acc", mode="max",
                          patience=config["patience"], verbose=False)

    if torch.cuda.is_available():
        accelerator, devices = "gpu", [gpu_id]
    else:
        accelerator, devices = "cpu", "auto"

    trainer = pl.Trainer(
        max_epochs=config["max_epochs"],
        accelerator=accelerator, devices=devices,
        logger=False, enable_checkpointing=True,
        callbacks=[ckpt_cb, met_cb, es_cb],
        enable_progress_bar=True)

    t0 = time.perf_counter()
    trainer.fit(plm, trl, tel)
    tt = time.perf_counter() - t0

    ep_stop = trainer.current_epoch
    fo = met_cb.ta[-1] if met_cb.ta else 0.
    fv = met_cb.va[-1] if met_cb.va else 0.
    gap = fo - fv

    log(f"  Best val : {met_cb.best_val * 100:.2f}% @ ep{met_cb.best_ep}")
    log(f"  Final    : train={fo * 100:.2f}% val={fv * 100:.2f}% "
        f"gap={gap * 100:.1f}% {'⚠' if gap > 0.15 else '✓'}  "
        f"ep={ep_stop}  {tt / 60:.1f}min")
    met_cb.save_npz(str(dirs["logs"] / f"sub{sub_id:02d}_epoch_metrics.npz"))

    try: tda_data["final"] = plm.model.extract_tda_info()
    except: pass

    # ── Test with best checkpoint ──
    bm = CRFNetModule.load_from_checkpoint(ckpt_cb.best_model_path)
    trainer.test(bm, tel, verbose=False)
    cm = bm.test_confmat
    ta = float(cm.diagonal().sum() / cm.sum())
    kappa = float(trainer.callback_metrics["test_kappa"])
    log(f"  Test     : {ta * 100:.2f}%  kappa={kappa:.3f}\n  CM:\n{cm}")

    try: tda_data["best_ckpt"] = bm.model.extract_tda_info()
    except: pass
    if tda_data:
        (dirs["tda"] / f"sub{sub_id:02d}_tda.json").write_text(
            json.dumps(tda_data, indent=2))

    np.savez(str(dirs["logs"] / f"sub{sub_id:02d}_test_results.npz"),
             preds=torch.cat(bm.test_preds).numpy(),
             targets=torch.cat(bm.test_targets).numpy(),
             confmat=cm, test_acc=ta, test_kappa=kappa)

    np_ = sum(p.numel() for p in bm.model.parameters() if p.requires_grad)
    sub_log = {
        "subject": sub_id, "test_acc": ta, "test_kappa": kappa,
        "confmat": cm.tolist(),
        "best_val_acc": met_cb.best_val, "best_val_epoch": met_cb.best_ep,
        "overfitting_gap": gap, "n_params": np_,
        "train_time_min": round(tt / 60, 2),
        "epoch_stopped": ep_stop, "total_epochs": len(met_cb.va),
    }
    (dirs["logs"] / f"sub{sub_id:02d}.json").write_text(
        json.dumps(sub_log, indent=4))
    (dirs["logs"] / f"sub{sub_id:02d}.log").write_text("\n".join(log_lines))
    return sub_log


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
def main():
    pa = argparse.ArgumentParser(
        description="CRFNet — Unified training for BCI IV 2a/2b")
    pa.add_argument("--dataset", type=str, required=True,
                    choices=["2a", "2b"],
                    help="Dataset: 2a (22ch/4cls) or 2b (3ch/2cls)")
    pa.add_argument("--protocol", type=str, default="within",
                    choices=["within", "loso"],
                    help="Evaluation protocol")
    pa.add_argument("--gpu", type=int, default=0)
    pa.add_argument("--seeds", type=int, nargs="+", default=None)
    pa.add_argument("--subjects", type=int, nargs="+", default=None)
    pa.add_argument("--epochs", type=int, default=None)
    pa.add_argument("--patience", type=int, default=None)
    pa.add_argument("--lr", type=float, default=None)
    pa.add_argument("--batch_size", type=int, default=None)
    pa.add_argument("--n_aug", type=int, default=None)
    pa.add_argument(
        "--dilations",
        type=int,
        nargs="+",
        default=None,
        help="DTCM dilation rates, e.g. 1 2 4 8"
    )
    pa.add_argument(
        "--no_zscore",
        action="store_true",
        help="Disable channel-wise z-score normalization",
    )
    pa.add_argument("--tag", type=str, default=None)
    pa.add_argument("--ablation", type=str, default=None)
    pa.add_argument(
        "--pooling",
        type=str,
        default=None,
        choices=POOLING_CHOICES,
        help="Temporal aggregation after DTCM: dtta, gap, attn, or learnable",
    )
    pa.add_argument("--list_ablations", action="store_true")
    args = pa.parse_args()

    if args.list_ablations:
        print(f"\n  {'Name':<12} Description")
        print(f"  {'─' * 60}")
        for n, c in ABLATION_PRESETS.items():
            print(f"  {n:<12} {c['d']}")
        print(f"\n  (default = full model: CRF-Sep(7,15,31) + TDA)")
        return

    # ── Build config ──
    dataset_cfg = DATASET_CFG[args.dataset]
    pcfg = PROTOCOL_CFG[args.protocol]
    config = deepcopy(BASE_CONFIG)

    # Apply protocol-specific settings
    config["max_epochs"] = pcfg["max_epochs"]
    config["patience"] = pcfg["patience"]
    config["batch_size"] = pcfg["batch_size"]
    config["lr"] = pcfg["lr"]
    config["warmup_epochs"] = pcfg["warmup_epochs"]
    for k, v in pcfg["bmsta_overrides"].items():
        config["bmsta_cfg"][k] = v

    config["tag"] = f"crfnet-{args.dataset}-{args.protocol}"

    # Apply ablation
    if args.ablation:
        if args.ablation not in ABLATION_PRESETS:
            print(f"Unknown ablation: {args.ablation}")
            print("Use --list_ablations to see options.")
            return
        p = ABLATION_PRESETS[args.ablation]
        config["model"].update(p["m"])
        config["bmsta_cfg"].update(p["c"])
        config["tag"] = f"crfnet-{args.dataset}-{args.protocol}-abl-{args.ablation}"
        print(f"[Ablation] {args.ablation}: {p['d']}")

    if args.pooling:
        config["bmsta_cfg"]["pooling"] = args.pooling
        config["bmsta_cfg"]["use_tda"] = args.pooling == "dtta"
        config["tag"] = f"{config['tag']}-pool-{args.pooling}"
        print(f"[Pooling] {args.pooling}")

    # CLI overrides
    if args.tag: config["tag"] = args.tag
    if args.seeds: config["seeds"] = args.seeds
    if args.epochs: config["max_epochs"] = args.epochs
    if args.patience: config["patience"] = args.patience
    if args.lr: config["lr"] = args.lr
    if args.batch_size: config["batch_size"] = args.batch_size
    if args.n_aug is not None: config["n_aug"] = args.n_aug
    if args.dilations is not None: config["bmsta_cfg"]["tcn_dilations"] = tuple(args.dilations)
    if args.no_zscore: config["use_zscore"] = False

    all_subjects = list(range(1, dataset_cfg["n_subjects"] + 1))
    target_subjects = args.subjects or all_subjects

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    exp_dir = Path(f"results/{ts}_{config['tag']}_ep{config['max_epochs']}")
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(
        config, indent=4, ensure_ascii=False,
        default=lambda o: list(o) if isinstance(o, tuple) else str(o)))

    print(f"\n[Exp] {exp_dir}")
    print(f"[Set] {dataset_cfg['name']}  Protocol={args.protocol}")
    print(f"[GPU] {args.gpu}" if torch.cuda.is_available() else "[CPU]")

    all_sr = {}
    for seed in config["seeds"]:
        print(f"\n{'#' * 60}\n# Seed {seed}  {args.dataset} {args.protocol}\n{'#' * 60}")
        sr = [run_subject(s, all_subjects, exp_dir, config, seed, args.gpu,
                          dataset_cfg, args.protocol)
              for s in target_subjects]

        accs = [r["test_acc"] for r in sr]
        kappas = [r["test_kappa"] for r in sr]

        print(f"\n{'=' * 65}  Seed={seed}")
        for r in sr:
            flag = "⚠" if r["overfitting_gap"] > 0.15 else "✓"
            print(f"  S{r['subject']:02d}  {r['test_acc'] * 100:>7.2f}%  "
                  f"kappa={r['test_kappa']:.3f}  "
                  f"gap={r['overfitting_gap'] * 100:.1f}% {flag}")
        print(f"  Mean: {np.mean(accs) * 100:.2f}%±{np.std(accs) * 100:.2f}%  "
              f"Kappa: {np.mean(kappas):.3f}±{np.std(kappas):.3f}")

        all_sr[seed] = {
            "seed": seed, "per_subject": sr,
            "summary": {
                "avg_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "avg_kappa": float(np.mean(kappas)),
                "std_kappa": float(np.std(kappas)),
                "n_params": sr[0]["n_params"],
            }
        }
        sd = exp_dir / f"seed{seed}"; sd.mkdir(exist_ok=True)
        (sd / "results.json").write_text(json.dumps(all_sr[seed], indent=4))

    # ── Multi-seed summary ──
    if len(config["seeds"]) > 1:
        aa = [all_sr[s]["summary"]["avg_acc"] for s in config["seeds"]]
        ak = [all_sr[s]["summary"]["avg_kappa"] for s in config["seeds"]]
        print(f"\n  Multi-seed ({len(config['seeds'])} runs):")
        print(f"    Acc:   {np.mean(aa) * 100:.2f}%±{np.std(aa) * 100:.2f}%")
        print(f"    Kappa: {np.mean(ak):.3f}±{np.std(ak):.3f}")

    fi = all_sr[config["seeds"][0]]["summary"]
    print(f"\n[Done] {args.dataset}/{args.protocol}  "
          f"Acc:{fi['avg_acc'] * 100:.2f}%  Kappa:{fi['avg_kappa']:.3f}  "
          f"Params:{fi['n_params']:,}")


if __name__ == "__main__":
    main()
