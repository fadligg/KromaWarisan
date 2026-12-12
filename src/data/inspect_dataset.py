"""Verify curated dataset integrity and save a visual sanity-check grid.

Run right after `prepare_places365` to ensure all paths are readable, splits
match expectations, and sample images look right before starting GPU training.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


def inspect_manifest(
    manifest_path: Path = Path("data/processed/manifest.csv"),
    output_preview: Path = Path("outputs/data_preview.png"),
    num_preview: int = 8,
    verify_all_images: bool = True,
) -> dict[str, int]:
    """Validate manifest entries and generate a preview grid of curated images."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    split_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    corrupted: list[str] = []
    preview_samples: list[tuple[Path, str]] = []

    root_dir = manifest_path.parent.parent.parent
    for row in rows:
        split = row["split"]
        cls_name = row["class_name"]
        raw_p = Path(row["image_path"])
        img_path = raw_p if raw_p.exists() else (root_dir / raw_p)
        split_counts[split] += 1
        class_counts[cls_name] += 1

        if verify_all_images or len(preview_samples) < num_preview:
            if not img_path.exists():
                corrupted.append(str(img_path))
                continue
            try:
                with Image.open(img_path) as im:
                    im.verify()
                if len(preview_samples) < num_preview and split == "train":
                    preview_samples.append((img_path, cls_name))
            except Exception:
                corrupted.append(str(img_path))

    print(f"Manifest: {manifest_path}")
    print(f"Total rows: {len(rows)} | Classes: {len(class_counts)}")
    print(f"Splits: train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}")
    print(f"Top 5 classes: {class_counts.most_common(5)}")
    if corrupted:
        print(f"WARNING: Found {len(corrupted)} missing/corrupted files (first 5): {corrupted[:5]}")
    else:
        print("Integrity check: 100% of checked images are readable.")

    if preview_samples:
        cols = min(4, len(preview_samples))
        rows_grid = (len(preview_samples) + cols - 1) // cols
        fig, axes = plt.subplots(rows_grid, cols, figsize=(3.2 * cols, 3.2 * rows_grid))
        axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]
        for ax in axes_list:
            ax.axis("off")
        for ax, (p, cls_name) in zip(axes_list, preview_samples):
            with Image.open(p) as im:
                ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
            ax.set_title(cls_name.strip("/"), fontsize=9)
        output_preview.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_preview, dpi=130)
        plt.close(fig)
        print(f"Saved dataset preview grid to {output_preview}")

    return {
        "total": len(rows),
        "classes": len(class_counts),
        "corrupted": len(corrupted),
        "train": split_counts["train"],
        "val": split_counts["val"],
        "test": split_counts["test"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect curated dataset manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--output-preview", type=Path, default=Path("outputs/data_preview.png"))
    parser.add_argument("--skip-full-verify", action="store_true")
    args = parser.parse_args()
    stats = inspect_manifest(
        manifest_path=args.manifest,
        output_preview=args.output_preview,
        verify_all_images=not args.skip_full_verify,
    )
    if stats["corrupted"] > 0:
        raise SystemExit(1)
