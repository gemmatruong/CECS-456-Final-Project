"""Train one model and keep the checkpoint with the best validation macro-F1.

Usage
    python -m src.train --model small_cnn
    python -m src.train --model resnet18
Sanity check (tiny subset, 1 epoch, separate output folder):
    python -m src.train --model small_cnn --epochs 1 --limit-per-class 40 --out-dir outputs/sanity

Writes to outputs/<model>/: history.csv, best.pt, run_info.json
The test split is never loaded here.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.data import load_manifest, make_loader
from src.models import build_model, count_parameters
from src.utils import environment_info, get_device, load_config, project_path, save_json, set_seed


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None):
    """One pass over a loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(y)
            y_true.append(y.cpu())
            y_pred.append(logits.argmax(1).cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    return {
        "loss": total_loss / len(y_true),
        "acc": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def subsample(frame, per_class, seed):
    """Random subset of at most `per_class` images per class (reproducible)."""
    return frame.sample(frac=1.0, random_state=seed).groupby("label").head(per_class)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["small_cnn", "resnet18"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override config (sanity checks)")
    parser.add_argument("--limit-per-class", type=int, default=None, help="use a small subset (sanity checks)")
    parser.add_argument("--out-dir", default=None, help="default: outputs/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    epochs = args.epochs or cfg["train"]["epochs"]
    mcfg = cfg["models"][args.model]
    out_dir = project_path(args.out_dir or cfg["paths"]["outputs"]) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(cfg)
    train_df = manifest[manifest.split == "train"]
    val_df = manifest[manifest.split == "val"]
    if args.limit_per_class:
        train_df = subsample(train_df, args.limit_per_class, cfg["seed"])
        val_df = subsample(val_df, max(args.limit_per_class // 4, 5), cfg["seed"])

    train_loader = make_loader(cfg, train_df, train=True)
    val_loader = make_loader(cfg, val_df, train=False)

    model = build_model(args.model, len(cfg["classes"]), cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))

    print(f"Model {args.model}: {count_parameters(model):,} trainable parameters | device {device}")
    print(f"Train {len(train_df)} images, val {len(val_df)} images, {epochs} epochs, batch {cfg['train']['batch_size']}")

    history, best_f1, best_epoch = [], -1.0, -1
    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, device, criterion, optimizer, scheduler)
        t_train = time.perf_counter() - t0
        va = run_epoch(model, val_loader, device, criterion)
        t_epoch = time.perf_counter() - t0

        row = {"epoch": epoch, "lr": lr,
               "train_loss": tr["loss"], "train_acc": tr["acc"], "train_macro_f1": tr["macro_f1"],
               "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"],
               "train_seconds": t_train, "epoch_seconds": t_epoch}
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch = va["macro_f1"], epoch
            torch.save({"model": args.model, "state_dict": model.state_dict(), "epoch": epoch,
                        "val_macro_f1": best_f1, "classes": cfg["classes"]}, out_dir / "best.pt")
        print(f"epoch {epoch:2d}/{epochs} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} macro-F1 {va['macro_f1']:.4f} | "
              f"{t_epoch:.0f}s{'  *best*' if improved else ''}", flush=True)

    total = time.perf_counter() - t_start
    save_json({
        "model": args.model,
        "parameters": count_parameters(model),
        "epochs": epochs,
        "batch_size": cfg["train"]["batch_size"],
        "image_size": cfg["data"]["image_size"],
        "optimizer": "AdamW", "lr": mcfg["lr"], "weight_decay": mcfg["weight_decay"],
        "scheduler": "cosine (per step)",
        "selection_metric": "val_macro_f1",
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "n_train": len(train_df), "n_val": len(val_df),
        "limit_per_class": args.limit_per_class,
        "total_train_seconds": total,
        "mean_epoch_seconds": float(np.mean([h["epoch_seconds"] for h in history])),
        "seed": cfg["seed"],
        "environment": environment_info(),
    }, out_dir / "run_info.json")
    print(f"Done in {total / 60:.1f} min. Best val macro-F1 {best_f1:.4f} at epoch {best_epoch}. Saved {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
