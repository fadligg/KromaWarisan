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
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)

    scale = size / 256.0

    def scaled(px: float) -> int:
        return int(round(px * scale))

    def clamp_box(bx0: int, by0: int, bx1: int, by1: int) -> list[int]:
        cx0 = max(0, min(size, bx0))
        cx1 = max(0, min(size, bx1))
        cy0 = max(0, min(size, by0))
        cy1 = max(0, min(size, by1))
        if cx1 < cx0:
            cx0, cx1 = cx1, cx0
        if cy1 < cy0:
            cy0, cy1 = cy1, cy0
        return [cx0, cy0, cx1, cy1]

    # Sky gradient (blue/warm dusk tones)
    sky_top = rng.integers(80, 180, size=3)
    sky_bot = rng.integers(150, 235, size=3)
    horizon_y = max(1, min(size, size // 2 + scaled(20)))
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        color = tuple(int(sky_top[c] * (1 - t) + sky_bot[c] * t) for c in range(3))
        draw.line([(0, y), (size, y)], fill=color)

    # Ground / foliage
    ground_color = (int(rng.integers(55, 115)), int(rng.integers(90, 155)), int(rng.integers(45, 90)))
    draw.rectangle(clamp_box(0, horizon_y, size, size), fill=ground_color)

    # Heritage facade / stone monument
    wall_color = (int(rng.integers(140, 215)), int(rng.integers(110, 175)), int(rng.integers(80, 140)))
    roof_color = (int(rng.integers(135, 195)), int(rng.integers(55, 95)), int(rng.integers(35, 65)))
    x_min = min(size // 2, scaled(32))
    x_max = max(x_min + 1, min(size // 2 + 1, scaled(64)))
    x0 = min(size // 2, int(rng.integers(x_min, x_max)))
    x1 = max(x0, size - x0)

    y1 = max(0, min(size, size - scaled(28)))
    y_min = min(y1, scaled(64))
    y_max = max(y_min + 1, min(y1 + 1, scaled(96)))
    y0 = min(y1, int(rng.integers(y_min, y_max)))

    outline_width = max(1, scaled(2))
    draw.rectangle(
        clamp_box(x0, y0, x1, y1),
        fill=wall_color,
        outline=(70, 55, 45),
        width=outline_width,
    )

    roof_overhang = scaled(12)
    roof_height = max(1, scaled(44))
    roof_left_x = max(0, x0 - roof_overhang)
    roof_right_x = min(size, x1 + roof_overhang)
    roof_peak_y = max(0, y0 - roof_height)
    draw.polygon(
        [(roof_left_x, y0), (size // 2, roof_peak_y), (roof_right_x, y0)],
        fill=roof_color,
    )

    # Arched windows / columns
    win_color = (int(rng.integers(40, 80)), int(rng.integers(50, 90)), int(rng.integers(60, 105)))
    win_pad_left = scaled(18)
    win_pad_right = scaled(24)
    win_step = max(1, scaled(34))
    win_width = max(1, scaled(18))
    win_y0 = min(y1, y0 + scaled(24))
    win_y1 = min(y1, max(win_y0, y0 + scaled(62)))
    if win_y1 > win_y0:
        for wx in range(x0 + win_pad_left, x1 - win_pad_right, win_step):
            wx1 = min(x1, max(wx, wx + win_width))
            draw.rectangle(clamp_box(wx, win_y0, wx1, win_y1), fill=win_color)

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
