"""Build the train/val/test manifest with duplicate-aware, class-stratified splitting.

Steps
1. Hash every image (SHA-256 + dHash); cached in data/image_index.csv.
2. Group images: exact duplicates (same SHA-256) and, if enabled, near duplicates
   (dHash Hamming distance <= threshold) are joined with union-find, so a whole
   group always lands in ONE split.
3. For each class, shuffle its groups with the fixed seed and fill test, then val,
   then train until each reaches its target share.
4. Write splits/manifest.csv and splits/dedup_report.json, print counts.

Usage
    python -m src.prepare_data --analyze   # hash + print distance statistics only
    python -m src.prepare_data             # full run, writes the manifest
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.hashing import describe_image, dhash_from_hex, near_pairs
from src.utils import PROJECT_ROOT, load_config, project_path, save_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_index(cfg):
    """Scan data/raw and hash every image (cached)."""
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    cache = raw_dir.parent / "image_index.csv"
    size = cfg["dedup"]["dhash_size"]

    files = []
    for label, cls in enumerate(cfg["classes"]):
        cls_dir = raw_dir / cls
        if not cls_dir.is_dir():
            raise SystemExit(f"Missing folder {cls_dir}. Run: python -m src.extract_data")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                files.append((p.relative_to(PROJECT_ROOT).as_posix(), cls, label))

    if cache.exists():
        df = pd.read_csv(cache, dtype={"dhash": str})
        if len(df) == len(files) and set(df["path"]) == {f[0] for f in files}:
            print(f"Using cached hashes: {cache}")
            return df

    print(f"Hashing {len(files)} images (one-time, cached afterwards)...")
    rows = []
    for i, (rel, cls, label) in enumerate(files):
        info = describe_image(PROJECT_ROOT / rel, size)
        rows.append({"path": rel, "class_name": cls, "label": label, **info})
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(files)}")
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def analyze(df, cfg):
    """Print image properties, exact duplicates and nearest-neighbour dHash distances."""
    print("\nImage sizes:", dict(Counter(zip(df.width, df.height)).most_common(5)))
    print("Image modes:", dict(Counter(df["mode"])))

    dup = df[df.duplicated("sha256", keep=False)]
    print(f"\nExact duplicates: {len(dup)} files in {dup.sha256.nunique()} groups")
    cross = dup.groupby("sha256")["class_name"].nunique()
    print(f"  groups spanning >1 class: {(cross > 1).sum()}")

    H = dhash_from_hex(df["dhash"].tolist())
    max_d = max(cfg["dedup"]["dhash_max_distance"] or 0, 24)
    pairs, nn = near_pairs(H, max_distance=max_d)
    bits = H.shape[1] * 64
    print(f"\nNearest-neighbour dHash distance ({bits}-bit hash), all images:")
    for t in [0, 10, 20, 30, 40, 50, 60, 70, 80]:
        print(f"  <= {t:2d}: {(nn <= t).sum():6d} images")
    print(f"  median: {int(np.median(nn))}")
    labels = df["label"].to_numpy()
    cross_pairs = [(a, b, d) for a, b, d in pairs if labels[a] != labels[b]]
    print(f"Pairs with distance <= {max_d}: {len(pairs)}  (cross-class: {len(cross_pairs)})")
    return pairs, nn


LEAF_TAG = re.compile(r"^(.*?\bLeaf\s+\d+)", re.IGNORECASE)


def leaf_key(path, class_name):
    """'<uuid>___GH_HL Leaf 422.2.JPG' -> 'Tomato___healthy|GH_HL Leaf 422' (None if no leaf tag).

    Only the healthy and late-blight sources use this naming; photos sharing a leaf
    number (e.g. Leaf 422, 422.1, 422.2 or Leaf 1 Day 1/6/12) were inspected and show
    the same physical leaf, so they are kept together.
    """
    stem = Path(path).stem
    tag = stem.split("___", 1)[1] if "___" in stem else stem
    m = LEAF_TAG.match(tag)
    return f"{class_name}|{m.group(1)}" if m else None


def make_groups(df, cfg, pairs):
    n = len(df)
    uf = UnionFind(n)
    first = {}
    for i, h in enumerate(df["sha256"]):
        if h in first:
            uf.union(first[h], i)
        else:
            first[h] = i
    leaf_merged = 0
    if cfg["dedup"].get("group_by_leaf_tag", False):
        first_leaf = {}
        for i, (p, c) in enumerate(zip(df["path"], df["class_name"])):
            k = leaf_key(p, c)
            if k is None:
                continue
            if k in first_leaf:
                uf.union(first_leaf[k], i)
                leaf_merged += 1
            else:
                first_leaf[k] = i
    print(f"Leaf-tag grouping: {leaf_merged} images joined to an earlier photo of the same tagged leaf")
    thr = cfg["dedup"]["dhash_max_distance"]
    near_used = 0
    if cfg["dedup"]["near_duplicate"]:
        if thr is None:
            raise SystemExit("Set dedup.dhash_max_distance in the config (see --analyze output).")
        labels = df["label"].to_numpy()
        # Only same-class pairs are merged: the inspected cross-class matches were
        # different leaves photographed on similar backgrounds.
        for a, b, d in pairs:
            if d <= thr and labels[a] == labels[b]:
                uf.union(a, b)
                near_used += 1
    print(f"Near-duplicate grouping: {near_used} same-class pairs with dHash distance <= {thr} merged")
    return np.array([uf.find(i) for i in range(n)]), near_used, leaf_merged


def stratified_group_split(df, cfg):
    """Assign whole groups to splits, class by class, using the fixed seed."""
    rng = np.random.default_rng(cfg["seed"])
    fr = cfg["split"]
    split = np.empty(len(df), dtype=object)
    # A group's class = most common label among its members.
    group_label = df.groupby("group_id")["label"].agg(lambda s: s.mode().iloc[0])
    members_of = df.groupby("group_id").indices          # group_id -> row positions
    sizes = df.groupby("group_id").size()
    for label in sorted(df["label"].unique()):
        gids = np.sort(group_label[group_label == label].index.to_numpy())
        gids = gids[rng.permutation(len(gids))]
        total = sizes[gids].sum()
        targets = {"test": fr["test"] * total, "val": fr["val"] * total}
        filled = {"test": 0, "val": 0}
        for g in gids:
            members = members_of[g]
            for s in ("test", "val"):
                if filled[s] + sizes[g] / 2 <= targets[s]:
                    filled[s] += sizes[g]
                    split[members] = s
                    break
            else:
                split[members] = "train"
    return split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--analyze", action="store_true", help="only print hash statistics")
    args = parser.parse_args()
    cfg = load_config(args.config)

    df = build_index(cfg)
    pairs, nn = analyze(df, cfg)
    if args.analyze:
        return

    df["group_id"], near_used, leaf_merged = make_groups(df, cfg, pairs)
    df["split"] = stratified_group_split(df, cfg)

    group_sizes = df.groupby("group_id").size()
    leaks = df.groupby("group_id")["split"].nunique().gt(1).sum()
    assert leaks == 0, "a group was split across partitions"

    manifest = df[["path", "class_name", "label", "split", "group_id", "sha256", "width", "height"]]
    out = project_path(cfg["paths"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)

    table = pd.crosstab(df["class_name"], df["split"]).reindex(cfg["classes"])[["train", "val", "test"]]
    table["total"] = table.sum(axis=1)
    table.loc["TOTAL"] = table.sum()
    print("\nImages per class and split:\n" + table.to_string())

    report = {
        "seed": cfg["seed"],
        "n_images": len(df),
        "exact_duplicate_files": int(df.duplicated("sha256", keep=False).sum()),
        "exact_duplicate_groups": int(df[df.duplicated("sha256", keep=False)].sha256.nunique()),
        "leaf_tag_images_merged": leaf_merged,
        "near_duplicate_threshold": cfg["dedup"]["dhash_max_distance"],
        "near_duplicate_pairs_merged": near_used,
        "n_groups": int(len(group_sizes)),
        "groups_with_more_than_one_image": int((group_sizes > 1).sum()),
        "largest_group": int(group_sizes.max()),
        "groups_crossing_splits": int(leaks),
        "counts": {k: {s: int(v) for s, v in row.items()} for k, row in table.iterrows()},
    }
    save_json(report, project_path(cfg["paths"]["dedup_report"]))
    print(f"\nWrote {out} and {cfg['paths']['dedup_report']}")


if __name__ == "__main__":
    main()
