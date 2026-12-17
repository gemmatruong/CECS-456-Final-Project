"""Extract only the approved tomato classes (color variant) from the Kaggle zip.

Usage:
    python -m src.extract_data --config configs/default.yaml

Result: data/raw/<class folder>/<image file>
"""
import argparse
import zipfile
from collections import Counter
from pathlib import Path

from src.utils import load_config, project_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    zip_path = project_path(cfg["paths"]["zip"])
    zip_root = cfg["paths"]["zip_root"].rstrip("/") + "/"
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    classes = set(cfg["classes"])
    image_exts = {".jpg", ".jpeg", ".png"}

    counts = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith(zip_root):
                continue
            rel = info.filename[len(zip_root):]          # "<class>/<file>"
            parts = rel.split("/")
            if len(parts) != 2 or parts[0] not in classes:
                continue
            if Path(parts[1]).suffix.lower() not in image_exts:
                continue
            target = raw_dir / parts[0] / parts[1]
            if not target.exists() or target.stat().st_size != info.file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            counts[parts[0]] += 1

    missing = classes - set(counts)
    if missing:
        raise SystemExit(f"Classes not found in zip: {sorted(missing)}")
    for c in cfg["classes"]:
        print(f"{counts[c]:6d}  {c}")
    print(f"{sum(counts.values()):6d}  TOTAL -> {raw_dir}")


if __name__ == "__main__":
    main()
