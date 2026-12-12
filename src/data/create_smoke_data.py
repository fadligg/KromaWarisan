"""Generate a lightweight synthetic architectural dataset for offline smoke tests.

Allows instant end-to-end verification of DataLoader, training, evaluation,
and Streamlit MVP without waiting to download Places365 (val_256).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.data.prepare_places365 import build_manifest_from_folder


def _draw_synthetic_heritage_scene(seed: int, size: int = 256) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)

    # Sky gradient (blue/warm dusk tones)
    sky_top = rng.integers(80, 180, size=3)
    sky_bot = rng.integers(150, 235, size=3)
    for y in range(size // 2 + 20):
        t = y / max(1, size // 2 + 20)
        color = tuple(int(sky_top[c] * (1 - t) + sky_bot[c] * t) for c in range(3))
        draw.line([(0, y), (size, y)], fill=color)

    # Ground / foliage
    ground_color = (int(rng.integers(55, 115)), int(rng.integers(90, 155)), int(rng.integers(45, 90)))
    draw.rectangle([0, size // 2 + 20, size, size], fill=ground_color)

    # Heritage facade / stone monument
    wall_color = (int(rng.integers(140, 215)), int(rng.integers(110, 175)), int(rng.integers(80, 140)))
    roof_color = (int(rng.integers(135, 195)), int(rng.integers(55, 95)), int(rng.integers(35, 65)))
    x0 = int(rng.integers(32, 64))
    x1 = size - x0
    y0 = int(rng.integers(64, 96))
    y1 = size - 28
    draw.rectangle([x0, y0, x1, y1], fill=wall_color, outline=(70, 55, 45), width=2)
    draw.polygon([(x0 - 12, y0), (size // 2, y0 - 44), (x1 + 12, y0)], fill=roof_color)

    # Arched windows / columns
    win_color = (int(rng.integers(40, 80)), int(rng.integers(50, 90)), int(rng.integers(60, 105)))
    for wx in range(x0 + 18, x1 - 24, 34):
        draw.rectangle([wx, y0 + 24, wx + 18, y0 + 62], fill=win_color)

    # Subtle texture noise
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.integers(-6, 7, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def create_smoke_dataset(
    output_dir: Path = Path("data/smoke"),
    num_images: int = 30,
    image_size: int = 256,
    seed: int = 42,
) -> Path:
    """Generate `num_images` synthetic colored images + manifest CSV + unpaired B&W samples."""
    img_dir = output_dir / "images"
    unpaired_dir = output_dir / "unpaired"
    img_dir.mkdir(parents=True, exist_ok=True)
    unpaired_dir.mkdir(parents=True, exist_ok=True)

    classes = ["castle", "temple", "palace"]
    for i in range(num_images):
        cls_name = classes[i % len(classes)]
        cls_dir = img_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        scene = _draw_synthetic_heritage_scene(seed + i, size=image_size)
        scene.save(cls_dir / f"smoke_{i:03d}.png")
        if i < 4:
            scene.convert("L").save(unpaired_dir / f"archive_bw_{i:03d}.png")

    manifest_path = output_dir / "manifest.csv"
    build_manifest_from_folder(img_dir, manifest_path, seed=seed)
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create synthetic smoke dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/smoke"))
    parser.add_argument("--num-images", type=int, default=30)
    args = parser.parse_args()
    manifest = create_smoke_dataset(output_dir=args.output_dir, num_images=args.num_images)
    print(f"Smoke dataset ready: {manifest}")
