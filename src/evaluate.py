"""Evaluate the selected (best-validation) checkpoint on the held-out test split.

Usage
    python -m src.evaluate --model small_cnn
    python -m src.evaluate --model resnet18

Writes to outputs/<model>/:
    predictions.csv       one row per test image (true, predicted, confidence, all class probabilities)
    metrics.json          accuracy, macro-F1, per-class precision/recall/F1, timing
    confusion_matrix.csv  rows = true class, columns = predicted class
    confusion_matrix.png
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data import load_manifest, make_loader
from src.models import build_model
from src.style import apply_style, SEQ_CMAP, INK, INK2
from src.utils import get_device, load_config, project_path, save_json


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, idxs = [], []
    for x, _, idx in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
        idxs.append(idx)
    return torch.cat(probs).numpy(), torch.cat(idxs).numpy()


def plot_confusion(cm, names, title, path):
    apply_style()
    row_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(row_norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
    n = len(names)
    for i in range(n):
        for j in range(n):
            if cm[i, j] == 0:
                continue
            dark = row_norm[i, j] > 0.5
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="#ffffff" if dark else INK)
    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, loc="left")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Share of true class (row-normalised); cell text = image count", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["small_cnn", "resnet18"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default=None, help="default: outputs/")
    parser.add_argument("--split", default="test", choices=["test", "val"],
                        help="use val only for pipeline sanity checks; final results use test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    out_dir = project_path(args.out_dir or cfg["paths"]["outputs"]) / args.model
    classes = cfg["classes"]
    names = [cfg["display_names"][c] for c in classes]

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    assert ckpt["classes"] == classes, "checkpoint classes differ from config"
    model = build_model(args.model, len(classes), cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    test_df = load_manifest(cfg).query("split == @args.split").reset_index(drop=True)
    loader = make_loader(cfg, test_df, train=False)
    t0 = time.perf_counter()
    probs, idxs = predict(model, loader, device)
    seconds = time.perf_counter() - t0

    y_true = test_df["label"].to_numpy()[idxs]
    y_pred = probs.argmax(1)
    pred_df = pd.DataFrame({
        "path": test_df["path"].to_numpy()[idxs],
        "true_label": y_true,
        "true_class": [names[i] for i in y_true],
        "pred_label": y_pred,
        "pred_class": [names[i] for i in y_pred],
        "confidence": probs.max(1),
        "correct": y_true == y_pred,
    })
    for k, n in enumerate(names):
        pred_df[f"p_{n}"] = probs[:, k]
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    pd.DataFrame(cm, index=names, columns=names).to_csv(out_dir / "confusion_matrix.csv")
    metrics = {
        "model": args.model,
        "split": args.split,
        "checkpoint_epoch": ckpt["epoch"],
        "checkpoint_val_macro_f1": ckpt["val_macro_f1"],
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "n_errors": int((y_true != y_pred).sum()),
        "test_inference_seconds": seconds,
        "per_class": {names[k]: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                                 "support": int(s[k])} for k in range(len(classes))},
    }
    save_json(metrics, out_dir / "metrics.json")
    title = {"small_cnn": "SmallCNN", "resnet18": "ResNet18"}[args.model]
    plot_confusion(cm, names, f"{title}: {args.split}-set confusion matrix", out_dir / "confusion_matrix.png")

    print(f"{title} {args.split}: accuracy {metrics['accuracy']:.4f}, macro-F1 {metrics['macro_f1']:.4f}, "
          f"{metrics['n_errors']} errors / {len(y_true)} images (checkpoint epoch {ckpt['epoch']})")
    print(pd.DataFrame(metrics["per_class"]).T.round(4).to_string())
    print(f"Saved predictions, metrics and confusion matrix to {out_dir}")


if __name__ == "__main__":
    main()
