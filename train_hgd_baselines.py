#!/usr/bin/env python3
"""Train comparison models on BNCI 2a/2b and HGD 4-class.

Models: EEGNet, Conformer, DBConformer, LMDA.
Settings mirror model/train.py, except:
  - n_aug fixed/default 1
  - within max_epochs 500
  - loso max_epochs 100
  - both best and final test metrics are recorded
"""
import argparse, glob, json, math, os, random, time
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

try:
    from model.train import (
        DATASET_CFG, PROTOCOL_CFG, EEGDataset, WarmupCosineScheduler,
        interaug, load_within_data, load_or_create_loso_norm, seed_everything,
        z_score_norm,
    )
except ImportError:
    from train import (
        DATASET_CFG, PROTOCOL_CFG, EEGDataset, WarmupCosineScheduler,
        interaug, load_within_data, load_or_create_loso_norm, seed_everything,
        z_score_norm,
    )

from models.baseline_wrappers import build_model

MODEL_ALIASES = {
    "eegnet": "eegnet",
    "conformer": "conformer",
    "dbconformer": "dbconformer",
    "lmda": "lmda",
    "lmda_model": "lmda",
}

BASE_CONFIG = {
    "dataset": None,
    "seeds": [0],
    "weight_decay": 0.01,
    "n_aug": 1,
    "loss": {"label_smoothing": 0.1},
}

BASELINE_PROTOCOL_CFG = {
    "within": {
        "max_epochs": 500,
        "patience": 500,
        "batch_size": 64,
        "lr": 0.001,
        "warmup_epochs": 20,
        "num_workers": 0,
        "drop_last": False,
    },
    "loso": {
        "max_epochs": 100,
        "patience": 100,
        "batch_size": 64,
        "lr": 0.004,
        "warmup_epochs": 10,
        "num_workers": 0,
        "drop_last": True,
    },
}


class MetricLogger(Callback):
    def __init__(self):
        self.tl, self.ta, self.vl, self.va, self.lr_h = [], [], [], [], []
        self.best_val = 0.0
        self.best_ep = 0

    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        self.tl.append(float(m.get("train_loss", 0)))
        self.ta.append(float(m.get("orig_train_acc", 0)))
        self.lr_h.append(float(m.get("lr", 0)))

    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        v = float(m.get("val_acc", 0))
        self.vl.append(float(m.get("val_loss", 0)))
        self.va.append(v)
        if v > self.best_val:
            self.best_val = v
            self.best_ep = trainer.current_epoch
        pl_module.log("best_val", self.best_val, prog_bar=True)
        pl_module.log("best_ep", float(self.best_ep), prog_bar=True)

    def save_npz(self, path):
        n = min(len(self.tl), len(self.va))
        np.savez(
            path,
            train_loss=np.array(self.tl[:n]),
            train_acc=np.array(self.ta[:n]),
            val_loss=np.array(self.vl[:n]),
            val_acc=np.array(self.va[:n]),
            lr=np.array(self.lr_h[:n]),
            best_val_acc=self.best_val,
            best_val_epoch=self.best_ep,
        )


class BaselineModule(pl.LightningModule):
    def __init__(self, model_name, n_channels, n_classes, time_sample_num,
                 lr=1e-3, wd=0.01, we=20, n_aug=1, loss_cfg=None):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model(model_name, n_channels, n_classes, time_sample_num)
        self.lc = loss_cfg or {"label_smoothing": 0.1}
        self.test_preds = []
        self.test_targets = []
        self.test_confmat = None

    def _logits(self, x):
        out = self.model(x)
        if isinstance(out, tuple):
            return out[0]
        return out

    def training_step(self, batch, _):
        x, y = batch
        xc, yc, ob = interaug(x, y, n_aug=self.hparams.n_aug)
        lo = self._logits(xc)
        loss = F.cross_entropy(
            lo, yc, label_smoothing=self.lc.get("label_smoothing", 0.1)
        )
        oa = (lo[:ob].argmax(1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("orig_train_acc", oa, prog_bar=True, on_step=False, on_epoch=True)
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"],
                 prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        lo = self._logits(x)
        self.log("val_loss", F.cross_entropy(lo, y), prog_bar=True)
        self.log("val_acc", (lo.argmax(1) == y).float().mean(), prog_bar=True)

    def on_test_epoch_start(self):
        self.test_preds = []
        self.test_targets = []

    def test_step(self, batch, _):
        x, y = batch
        lo = self._logits(x)
        self.test_preds.append(lo.argmax(1).cpu())
        self.test_targets.append(y.cpu())

    def on_test_epoch_end(self):
        p = torch.cat(self.test_preds).numpy()
        t = torch.cat(self.test_targets).numpy()
        cm = confusion_matrix(t, p, labels=list(range(self.hparams.n_classes)))
        self.log("test_acc", float((p == t).mean()))
        self.log("test_kappa", float(cohen_kappa_score(p, t)))
        self.test_confmat = cm

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                weight_decay=self.hparams.wd)
        sch = WarmupCosineScheduler(opt, self.hparams.we, self.trainer.max_epochs)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


def evaluate_model(trainer, module, dataloader):
    trainer.test(module, dataloader, verbose=False)
    cm = module.test_confmat
    acc = float(cm.diagonal().sum() / cm.sum())
    kappa = float(trainer.callback_metrics["test_kappa"])
    return acc, kappa, cm


def run_subject(sub_id, all_subjects, exp_dir, config, seed, gpu_id, dataset_cfg, protocol):
    seed_everything(seed)
    log_lines = []
    def log(msg):
        print(msg, flush=True)
        log_lines.append(str(msg))

    model_name = config["model_name"]
    tag = "LOSO" if protocol == "loso" else "Within"
    log(f"\n{'=' * 22} {model_name} {tag} S{sub_id:02d} seed={seed} {'=' * 22}")

    data_dir = dataset_cfg["data_dir"]
    dirs = {k: exp_dir / f"seed{seed}" / k for k in ["checkpoints", "logs"]}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for old in glob.glob(str(dirs["checkpoints"] / f"sub{sub_id:02d}_best*.ckpt")):
        os.remove(old)

    if protocol == "loso":
        Xtrn, ytr, Xten, yte = load_or_create_loso_norm(sub_id, all_subjects, data_dir, log)
    else:
        Xtr, ytr, Xte, yte = load_within_data(sub_id, data_dir)
        Xtrn, Xten = z_score_norm(Xtr, Xte)

    nc = int(len(np.unique(ytr)))
    nch = int(Xtrn.shape[1])
    ts = int(Xtrn.shape[2])
    log(f"  Data: {nch}ch {nc}cls | train={Xtrn.shape[0]} test={Xten.shape[0]}")

    pcfg = BASELINE_PROTOCOL_CFG[protocol]
    num_workers = dataset_cfg.get("num_workers", pcfg["num_workers"])
    trl = DataLoader(EEGDataset(Xtrn, ytr), batch_size=config["batch_size"],
                     shuffle=True, num_workers=num_workers,
                     pin_memory=True, drop_last=pcfg["drop_last"])
    tel = DataLoader(EEGDataset(Xten, yte), batch_size=config["batch_size"],
                     shuffle=False, num_workers=num_workers,
                     pin_memory=True)

    plm = BaselineModule(model_name, nch, nc, ts, config["lr"],
                         config["weight_decay"], config["warmup_epochs"],
                         config["n_aug"], config["loss"])
    n_params = sum(p.numel() for p in plm.model.parameters() if p.requires_grad)
    log(f"  Params={n_params:,}  n_aug={config['n_aug']}")

    ckpt_cb = ModelCheckpoint(dirpath=str(dirs["checkpoints"]),
                              monitor="val_acc", mode="max", save_top_k=1,
                              save_last=True, filename=f"sub{sub_id:02d}_best")
    met_cb = MetricLogger()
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
        enable_progress_bar=False,
    )

    t0 = time.perf_counter()
    trainer.fit(plm, trl, tel)
    train_min = (time.perf_counter() - t0) / 60
    ep_stop = trainer.current_epoch
    final_train_acc = met_cb.ta[-1] if met_cb.ta else 0.0
    final_val_acc = met_cb.va[-1] if met_cb.va else 0.0
    gap = final_train_acc - final_val_acc
    met_cb.save_npz(str(dirs["logs"] / f"sub{sub_id:02d}_epoch_metrics.npz"))

    final_test_acc, final_test_kappa, final_cm = evaluate_model(trainer, plm, tel)
    best_module = BaselineModule.load_from_checkpoint(ckpt_cb.best_model_path)
    best_test_acc, best_test_kappa, best_cm = evaluate_model(trainer, best_module, tel)

    log(f"  Best val   : {met_cb.best_val * 100:.2f}% @ ep{met_cb.best_ep}")
    log(f"  Final val  : {final_val_acc * 100:.2f}%  train={final_train_acc * 100:.2f}% gap={gap * 100:.1f}%")
    log(f"  Final test : {final_test_acc * 100:.2f}%  kappa={final_test_kappa:.3f}")
    log(f"  Best test  : {best_test_acc * 100:.2f}%  kappa={best_test_kappa:.3f}\n  Best CM:\n{best_cm}")

    np.savez(str(dirs["logs"] / f"sub{sub_id:02d}_test_results.npz"),
             best_preds=torch.cat(best_module.test_preds).numpy(),
             best_targets=torch.cat(best_module.test_targets).numpy(),
             best_confmat=best_cm,
             best_test_acc=best_test_acc,
             best_test_kappa=best_test_kappa,
             final_preds=torch.cat(plm.test_preds).numpy(),
             final_targets=torch.cat(plm.test_targets).numpy(),
             final_confmat=final_cm,
             final_test_acc=final_test_acc,
             final_test_kappa=final_test_kappa)

    sub_log = {
        "subject": sub_id,
        "model": model_name,
        "protocol": protocol,
        "best_val_acc": met_cb.best_val,
        "best_val_epoch": met_cb.best_ep,
        "final_val_acc": final_val_acc,
        "final_train_acc": final_train_acc,
        "final_test_acc": final_test_acc,
        "final_test_kappa": final_test_kappa,
        "final_confmat": final_cm.tolist(),
        "best_test_acc": best_test_acc,
        "best_test_kappa": best_test_kappa,
        "best_confmat": best_cm.tolist(),
        "overfitting_gap": gap,
        "n_params": n_params,
        "train_time_min": round(train_min, 2),
        "epoch_stopped": ep_stop,
        "total_epochs": len(met_cb.va),
        "best_checkpoint": ckpt_cb.best_model_path,
        "last_checkpoint": str(dirs["checkpoints"] / "last.ckpt"),
    }
    (dirs["logs"] / f"sub{sub_id:02d}.json").write_text(json.dumps(sub_log, indent=4))
    (dirs["logs"] / f"sub{sub_id:02d}.log").write_text("\n".join(log_lines))
    return sub_log


def main():
    pa = argparse.ArgumentParser(description="HGD 4-class baseline trainer")
    pa.add_argument("--model", required=True, choices=sorted(MODEL_ALIASES))
    pa.add_argument("--dataset", default="hgd_4class", choices=["2a", "2b", "hgd_4class"])
    pa.add_argument("--protocol", default="within", choices=["within", "loso"])
    pa.add_argument("--gpu", type=int, default=0)
    pa.add_argument("--seeds", type=int, nargs="+", default=None)
    pa.add_argument("--subjects", type=int, nargs="+", default=None)
    pa.add_argument("--epochs", type=int, default=None)
    pa.add_argument("--patience", type=int, default=None)
    pa.add_argument("--batch_size", type=int, default=None)
    pa.add_argument("--lr", type=float, default=None)
    pa.add_argument("--n_aug", type=int, default=1)
    pa.add_argument("--tag", type=str, default=None)
    args = pa.parse_args()

    model_name = MODEL_ALIASES[args.model.lower()]
    dataset_cfg = DATASET_CFG[args.dataset]
    config = deepcopy(BASE_CONFIG)
    config["dataset"] = args.dataset
    config.update(BASELINE_PROTOCOL_CFG[args.protocol])
    config["model_name"] = model_name
    config["tag"] = args.tag or f"{args.dataset}_{model_name}_{args.protocol}_seed0_aug{args.n_aug}"
    config["n_aug"] = args.n_aug
    if args.seeds: config["seeds"] = args.seeds
    if args.epochs: config["max_epochs"] = args.epochs
    if args.patience: config["patience"] = args.patience
    if args.batch_size: config["batch_size"] = args.batch_size
    if args.lr: config["lr"] = args.lr

    all_subjects = list(range(1, dataset_cfg["n_subjects"] + 1))
    target_subjects = args.subjects or all_subjects
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    exp_dir = Path(f"results/{ts}_{config['tag']}_ep{config['max_epochs']}")
    exp_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(config)
    payload["subjects"] = target_subjects
    payload["all_subjects"] = all_subjects
    payload["protocol"] = args.protocol
    payload["dataset_key"] = args.dataset
    (exp_dir / "config.json").write_text(json.dumps(payload, indent=4))

    print(f"\n[Exp] {exp_dir}", flush=True)
    print(f"[Set] model={model_name} dataset={dataset_cfg['name']} protocol={args.protocol} n_aug={config['n_aug']}", flush=True)
    print(f"[GPU] {args.gpu}" if torch.cuda.is_available() else "[CPU]", flush=True)

    all_sr = {}
    for seed in config["seeds"]:
        print(f"\n{'#' * 60}\n# Seed {seed} {model_name} {args.protocol}\n{'#' * 60}", flush=True)
        sr = [run_subject(s, all_subjects, exp_dir, config, seed, args.gpu,
                          dataset_cfg, args.protocol) for s in target_subjects]
        best_accs = [r["best_test_acc"] for r in sr]
        final_accs = [r["final_test_acc"] for r in sr]
        best_kappas = [r["best_test_kappa"] for r in sr]
        final_kappas = [r["final_test_kappa"] for r in sr]
        print(f"\n{'=' * 65} Seed={seed}", flush=True)
        for r in sr:
            print(f"  S{r['subject']:02d} best={r['best_test_acc'] * 100:>7.2f}% final={r['final_test_acc'] * 100:>7.2f}% "
                  f"best_val={r['best_val_acc'] * 100:>7.2f}%@{r['best_val_epoch']}", flush=True)
        summary = {
            "avg_best_acc": float(np.mean(best_accs)),
            "std_best_acc": float(np.std(best_accs)),
            "avg_final_acc": float(np.mean(final_accs)),
            "std_final_acc": float(np.std(final_accs)),
            "avg_best_kappa": float(np.mean(best_kappas)),
            "std_best_kappa": float(np.std(best_kappas)),
            "avg_final_kappa": float(np.mean(final_kappas)),
            "std_final_kappa": float(np.std(final_kappas)),
            "n_params": sr[0]["n_params"],
        }
        print(f"  Best : {summary['avg_best_acc'] * 100:.2f}%±{summary['std_best_acc'] * 100:.2f}%  Kappa={summary['avg_best_kappa']:.3f}", flush=True)
        print(f"  Final: {summary['avg_final_acc'] * 100:.2f}%±{summary['std_final_acc'] * 100:.2f}%  Kappa={summary['avg_final_kappa']:.3f}", flush=True)
        all_sr[seed] = {"seed": seed, "per_subject": sr, "summary": summary}
        sd = exp_dir / f"seed{seed}"
        sd.mkdir(exist_ok=True)
        (sd / "results.json").write_text(json.dumps(all_sr[seed], indent=4))

    fi = all_sr[config["seeds"][0]]["summary"]
    print(f"\n[Done] {model_name}/{args.protocol} best={fi['avg_best_acc'] * 100:.2f}% final={fi['avg_final_acc'] * 100:.2f}% params={fi['n_params']:,}", flush=True)


if __name__ == "__main__":
    main()
