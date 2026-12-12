"""Prepare Places365 (val_256) heritage subset and deterministic 80/10/10 manifest.

Usage examples:
    # Download Places365 val_256 (if needed) and build heritage manifest
    python -m src.data.prepare_places365 --download

    # Or point to an already-extracted Places365 root directory
    python -m src.data.prepare_places365 --raw-dir data/raw/places365 --copy-subset
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.data.dataset import IMAGE_EXTENSIONS, _is_grayscale_near_neutral


def _normalize_class_key(raw_class: str) -> str:
    """Normalize Places365 class string like '/c/castle' or 'castle' -> 'castle'."""
    s = raw_class.strip().lstrip("/")
    if len(s) >= 2 and s[1] == "/":
        s = s[2:]
    return s


def load_heritage_classes(classes_file: Path) -> set[str]:
    """Read curated Places365 class strings from text file."""
    classes: set[str] = set()
    with classes_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            classes.add(_normalize_class_key(line))
    return classes


def _stratified_split(
    items_by_class: dict[str, list[Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    max_per_class: int | None = None,
) -> list[tuple[Path, str, str]]:
    rng = random.Random(seed)
    records: list[tuple[Path, str, str]] = []

    for cls_name in sorted(items_by_class.keys()):
        paths = list(items_by_class[cls_name])
        rng.shuffle(paths)
        if max_per_class is not None:
            paths = paths[:max_per_class]

        n = len(paths)
        if n == 0:
            continue
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1 if n >= 3 else 0, int(round(n * val_ratio)))
        if n_train + n_val >= n and n >= 3:
            n_val = max(1, n_val)
            n_train = n - n_val - 1

        for idx, path in enumerate(paths):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
            records.append((path, cls_name, split))

    return records


def build_places365_manifest(
    raw_dir: Path,
    classes_file: Path,
    output_manifest: Path,
    subset_dir: Path | None = None,
    download: bool = False,
    copy_subset: bool = True,
    filter_grayscale: bool = True,
    max_per_class: int | None = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> int:
    """Filter Places365 val_256 to heritage categories and write split manifest CSV."""
    from torchvision.datasets import Places365

    raw_dir.mkdir(parents=True, exist_ok=True)
    target_classes = load_heritage_classes(classes_file)
    print(f"Loaded {len(target_classes)} target heritage categories from {classes_file}")

    dataset = Places365(root=str(raw_dir), split="val", small=True, download=download)
    idx_to_class = {idx: _normalize_class_key(cls_name) for idx, cls_name in enumerate(dataset.classes)}

    matched_classes = set(idx_to_class.values()) & target_classes
    missing_classes = sorted(target_classes - set(idx_to_class.values()))
    if missing_classes:
        print(f"Warning: {len(missing_classes)} classes not found in Places365 metadata: {missing_classes[:5]}")
    print(f"Matched {len(matched_classes)} categories in Places365 val_256.")

    items_by_class: dict[str, list[Path]] = defaultdict(list)
    skipped_grayscale = 0

    for img_path_str, cls_idx in dataset.imgs:
        cls_name = idx_to_class[cls_idx]
        if cls_name not in matched_classes:
            continue
        img_path = Path(img_path_str)
        if not img_path.exists():
            continue
        if filter_grayscale:
            try:
                with Image.open(img_path) as im:
                    if _is_grayscale_near_neutral(im):
                        skipped_grayscale += 1
                        continue
            except OSError:
                continue
        items_by_class[cls_name].append(img_path)

    if filter_grayscale and skipped_grayscale > 0:
        print(f"Filtered out {skipped_grayscale} near-grayscale images from color training pool.")

    records = _stratified_split(
        items_by_class=items_by_class,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
        max_per_class=max_per_class,
    )

    if copy_subset and subset_dir is not None:
        subset_dir.mkdir(parents=True, exist_ok=True)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    split_counts = defaultdict(int)

    with output_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "class_name", "split"])
        writer.writeheader()
        for src_path, cls_name, split in records:
            final_path = src_path
            if copy_subset and subset_dir is not None:
                safe_cls = cls_name.strip("/").replace("/", "_")
                dest_dir = subset_dir / safe_cls
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / src_path.name
                if not dest_path.exists():
                    shutil.copy2(src_path, dest_path)
                final_path = dest_path

            try:
                rel_or_abs = final_path.relative_to(Path.cwd()).as_posix()
            except ValueError:
                rel_or_abs = str(final_path)

            writer.writerow(
                {
                    "image_path": rel_or_abs,
                    "class_name": cls_name,
                    "split": split,
                }
            )
            split_counts[split] += 1

    print(
        f"Manifest written to {output_manifest} | total={len(records)} "
        f"(train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']})"
    )
    return len(records)


def build_manifest_from_folder(
    image_dir: Path,
    output_manifest: Path,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> int:
    """Create a deterministic manifest CSV from any class-subfolder or flat image directory."""
    items_by_class: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel_parts = path.relative_to(image_dir).parts
            cls_name = rel_parts[0] if len(rel_parts) > 1 else "heritage"
            items_by_class[cls_name].append(path)

    records = _stratified_split(items_by_class, train_ratio, val_ratio, seed)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "class_name", "split"])
        writer.writeheader()
        for p, cls_name, split in records:
            try:
                rel = p.relative_to(Path.cwd()).as_posix()
            except ValueError:
                rel = str(p)
            writer.writerow({"image_path": rel, "class_name": cls_name, "split": split})
    return len(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Places365 heritage dataset manifest.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/places365"))
    parser.add_argument("--classes-file", type=Path, default=Path("configs/places365_heritage_classes.txt"))
    parser.add_argument("--output-manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--subset-dir", type=Path, default=Path("data/processed/images"))
    parser.add_argument("--download", action="store_true", help="Download Places365 val_256 via torchvision.")
    parser.add_argument("--no-copy", action="store_true", help="Reference raw images directly instead of copying.")
    parser.add_argument("--keep-grayscale", action="store_true", help="Do not filter out B&W images from Places365.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap per category.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_places365_manifest(
        raw_dir=args.raw_dir,
        classes_file=args.classes_file,
        output_manifest=args.output_manifest,
        subset_dir=args.subset_dir,
        download=args.download,
        copy_subset=not args.no_copy,
        filter_grayscale=not args.keep_grayscale,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )
