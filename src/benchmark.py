"""Measure training and evaluation speed (images/second) on this machine.

Usage
    python -m src.benchmark --batches 20

Uses real training images and the real data pipeline; the timed batches come after
a few warm-up batches. Prints an estimated minutes-per-epoch for the full split.
"""
import argparse
import time

import torch
import torch.nn as nn

from src.data import load_manifest, make_loader
from src.models import build_model, count_parameters
from src.utils import get_device, load_config, set_seed


def time_batches(model, loader, device, n_batches, warmup, train):
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4) if train else None
    model.train(train)
    seen, t0 = 0, None
    it = iter(loader)
    for i in range(warmup + n_batches):
        if i == warmup:
            t0 = time.perf_counter()
        x, y, _ = next(it)
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train):
            loss = criterion(model(x), y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
        if i >= warmup:
            seen += len(y)
    return seen / (time.perf_counter() - t0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()

    m = load_manifest(cfg)
    n_train, n_val = (m.split == "train").sum(), (m.split == "val").sum()
    train_loader = make_loader(cfg, m[m.split == "train"], train=True)
    val_loader = make_loader(cfg, m[m.split == "val"], train=False)

    print(f"device={device} threads={torch.get_num_threads()} image_size={cfg['data']['image_size']} "
          f"batch={cfg['train']['batch_size']} workers={cfg['data']['num_workers']}")
    for name in ["small_cnn", "resnet18"]:
        model = build_model(name, len(cfg["classes"]), cfg).to(device)
        tr = time_batches(model, train_loader, device, args.batches, args.warmup, train=True)
        ev = time_batches(model, val_loader, device, args.batches, args.warmup, train=False)
        epoch_min = (n_train / tr + n_val / ev) / 60
        print(f"{name:10s} params={count_parameters(model):>10,} | train {tr:6.1f} img/s | eval {ev:6.1f} img/s"
              f" | est. {epoch_min:5.1f} min/epoch -> {epoch_min * cfg['train']['epochs']:6.1f} min for "
              f"{cfg['train']['epochs']} epochs")


if __name__ == "__main__":
    main()
