"""Figures and summary tables comparing the two models (run after train + evaluate).

Usage
    python -m src.figures

Writes to outputs/figures/:
    learning_curves.png               loss and accuracy per epoch, train vs validation, both models
    per_class_f1.png                  test F1 per class, both models
    examples_<model>_correct.png      one correctly classified test image per class
    examples_<model>_incorrect.png    the most confident test errors
and outputs/results_summary.md (tables to paste into the report).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.style import BAD, GOOD, INK, INK2, MINT, PINK, apply_style
from src.utils import PROJECT_ROOT, load_config, project_path

TITLES = {"small_cnn": "SmallCNN (from scratch)", "resnet18": "ResNet18 (ImageNet, fine-tuned)"}


def available_models(out):
    return [m for m in ["small_cnn", "resnet18"] if (out / m / "history.csv").exists()]


def learning_curves(out, models, fig_dir):
    fig, axes = plt.subplots(2, len(models), figsize=(5.2 * len(models), 6.4), squeeze=False, sharey="row")
    for c, m in enumerate(models):
        h = pd.read_csv(out / m / "history.csv")
        best = h.loc[h["val_macro_f1"].idxmax(), "epoch"]
        for r, (metric, label) in enumerate([("loss", "Cross-entropy loss"), ("acc", "Accuracy")]):
            ax = axes[r, c]
            ax.plot(h["epoch"], h[f"train_{metric}"], color=MINT, marker="o", ms=4, label="Train")
            ax.plot(h["epoch"], h[f"val_{metric}"], color=PINK, marker="s", ms=4, ls="--", label="Validation")
            ax.axvline(best, color=INK2, lw=0.8, ls=":")
            # direct labels at the line ends
            for col, name, colr in [(f"train_{metric}", "Train", MINT), (f"val_{metric}", "Val", PINK)]:
                ax.annotate(name, (h["epoch"].iloc[-1], h[col].iloc[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
            ax.set_xlabel("Epoch")
            if c == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(TITLES[m], loc="left")
                ax.text(best, ax.get_ylim()[1], f" selected (epoch {best})", fontsize=7, color=INK2, va="top")
            ax.set_xticks(h["epoch"])
            ax.set_xlim(0.5, h["epoch"].max() + 1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ["Train", "Validation"], loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "learning_curves.png", dpi=200)
    plt.close(fig)


def per_class_f1(out, models, names, fig_dir):
    metrics = {m: json.loads((out / m / "metrics.json").read_text()) for m in models}
    y = np.arange(len(names))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for k, (m, colr) in enumerate(zip(models, [MINT, PINK])):
        vals = [metrics[m]["per_class"][n]["f1"] for n in names]
        off = (k - (len(models) - 1) / 2) * h
        ax.barh(y + off, vals, height=h - 0.04, color=colr, label=TITLES[m])
        for yi, v in zip(y + off, vals):
            ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=7, color=INK)
    lo = min(metrics[m]["per_class"][n]["f1"] for m in models for n in names)
    ax.set_xlim(max(0.0, lo - 0.05), 1.03)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    split = metrics[models[0]].get("split", "test")
    ax.set_xlabel(f"{split.capitalize()} F1" + (" (axis does not start at 0)" if lo > 0.05 else ""))
    ax.set_title(f"Per-class {split} F1", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png", dpi=200)
    plt.close(fig)
    return metrics


def image_grid(rows, ncols, title, path):
    n = len(rows)
    if n == 0:
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.1 * ncols, 2.45 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, rows.iterrows()):
        ax.imshow(Image.open(PROJECT_ROOT / r["path"]).convert("RGB"))
        ok = r["true_class"] == r["pred_class"]
        ax.set_title(f"True: {r['true_class']}\nPred: {r['pred_class']} ({r['confidence']:.2f})",
                     fontsize=7, color=GOOD if ok else BAD)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def examples(out, model, fig_dir, seed, n_wrong=16):
    p = pd.read_csv(out / model / "predictions.csv")
    split = json.loads((out / model / "metrics.json").read_text()).get("split", "test")
    correct = (p[p.correct].sample(frac=1.0, random_state=seed)
               .groupby("true_label").head(1).sort_values("true_label"))
    image_grid(correct, 5, f"{TITLES[model]}: correct {split} predictions (one random example per class; "
               "label = predicted class and confidence)", fig_dir / f"examples_{model}_correct.png")
    wrong = p[~p.correct].sort_values("confidence", ascending=False).head(n_wrong)
    image_grid(wrong, 4, f"{TITLES[model]}: most confident {split} errors ({(~p.correct).sum()} errors in total)",
               fig_dir / f"examples_{model}_incorrect.png")
    pairs = (p[~p.correct].groupby(["true_class", "pred_class"]).size()
             .sort_values(ascending=False).rename("count").reset_index())
    return pairs


def summary_markdown(out, models, metrics, names, pairs):
    split = metrics[models[0]].get("split", "test")
    lines = [f"# Results summary on the {split} split (generated by `python -m src.figures`)", ""]
    lines += ["| Model | Params | Selected epoch | Val macro-F1 | Test accuracy | Test macro-F1 | Test errors | Train time (min) | Mean epoch (s) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        info = json.loads((out / m / "run_info.json").read_text())
        mt = metrics[m]
        lines.append(f"| {TITLES[m]} | {info['parameters']:,} | {mt['checkpoint_epoch']} | {mt['checkpoint_val_macro_f1']:.4f} | "
                     f"{mt['accuracy']:.4f} | {mt['macro_f1']:.4f} | {mt['n_errors']}/{mt['n_test']} | "
                     f"{info['total_train_seconds'] / 60:.1f} | {info['mean_epoch_seconds']:.0f} |")
    lines += ["", "## Per-class test precision / recall / F1", ""]
    header = "| Class | Support | " + " | ".join(f"{TITLES[m].split()[0]} P | R | F1" for m in models) + " |"
    lines += [header, "|---|---:|" + "---:|---:|---:|" * len(models)]
    for n in names:
        sup = metrics[models[0]]["per_class"][n]["support"]
        cells = " | ".join(f"{metrics[m]['per_class'][n]['precision']:.3f} | {metrics[m]['per_class'][n]['recall']:.3f} | "
                           f"{metrics[m]['per_class'][n]['f1']:.3f}" for m in models)
        lines.append(f"| {n} | {sup} | {cells} |")
    for m in models:
        lines += ["", f"## Most frequent confusions: {TITLES[m]}", "", "| True | Predicted | Count |", "|---|---|---:|"]
        for _, r in pairs[m].head(10).iterrows():
            lines.append(f"| {r['true_class']} | {r['pred_class']} | {r['count']} |")
    (out / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = project_path(args.out_dir or cfg["paths"]["outputs"])
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = [cfg["display_names"][c] for c in cfg["classes"]]
    apply_style()

    models = available_models(out)
    if not models:
        raise SystemExit("No trained models found. Run src.train first.")
    learning_curves(out, models, fig_dir)
    evaluated = [m for m in models if (out / m / "metrics.json").exists()]
    if evaluated:
        metrics = per_class_f1(out, evaluated, names, fig_dir)
        pairs = {m: examples(out, m, fig_dir, cfg["seed"]) for m in evaluated}
        summary_markdown(out, evaluated, metrics, names, pairs)
    print(f"Figures written to {fig_dir}" + (f"; summary to {out / 'results_summary.md'}" if evaluated else ""))


if __name__ == "__main__":
    main()
