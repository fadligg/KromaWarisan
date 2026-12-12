"""PyTorch datasets for paired CIE Lab colorization and unpaired historical photos."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils.color import pil_to_lab_tensors

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _is_grayscale_near_neutral(img: Image.Image, threshold: float = 2.0) -> bool:
    """Return True if an RGB image has essentially zero chroma (already B&W)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    diff_rg = np.abs(arr[:, :, 0] - arr[:, :, 1]).mean()
    diff_rb = np.abs(arr[:, :, 0] - arr[:, :, 2]).mean()
    return float(max(diff_rg, diff_rb)) < threshold


class ColorizationDataset(Dataset):
    """Paired dataset returning normalized CIE Lab (L, ab) tensors from RGB images."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        image_size: int = 256,
        horizontal_flip: bool = True,
        random_crop: bool = True,
        crop_scale_min: float = 0.85,
        domain_gap_aug: bool = True,
        contrast_jitter: float = 0.15,
        grain_std: float = 0.03,
        root_dir: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        self.split = split
        self.image_size = image_size
        self.is_train = split == "train"
        self.domain_gap_aug = self.is_train and domain_gap_aug
        self.contrast_jitter = contrast_jitter
        self.grain_std = grain_std
        self.root_dir = Path(root_dir) if root_dir is not None else self.manifest_path.parent.parent.parent

        self.samples: list[dict[str, str]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("split") == split:
                    self.samples.append(row)

        if not self.samples:
            raise ValueError(f"No samples found for split='{split}' in {self.manifest_path}")

        if self.is_train:
            ops: list[Any] = []
            if random_crop:
                ops.append(
                    transforms.RandomResizedCrop(
                        image_size,
                        scale=(crop_scale_min, 1.0),
                        ratio=(0.9, 1.1),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                    )
                )
            else:
                ops.append(
                    transforms.Resize(
                        (image_size, image_size),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                    )
                )
            if horizontal_flip:
                ops.append(transforms.RandomHorizontalFlip(p=0.5))
            self.spatial_transform = transforms.Compose(ops)
        else:
            self.spatial_transform = transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        if p.exists():
            return p
        candidate = self.root_dir / p
        return candidate

    def _apply_domain_gap_aug(self, l_tensor: torch.Tensor) -> torch.Tensor:
        """Simulate aged archive contrast variations and film grain on input L only."""
        l_aug = l_tensor.clone()
        if self.contrast_jitter > 0 and random.random() < 0.7:
            alpha = random.uniform(1.0 - self.contrast_jitter, 1.0 + self.contrast_jitter)
            beta = random.uniform(-0.08, 0.08)
            l_aug = l_aug * alpha + beta
        if self.grain_std > 0 and random.random() < 0.5:
            std = random.uniform(0.0, self.grain_std)
            l_aug = l_aug + torch.randn_like(l_aug) * std
        return torch.clamp(l_aug, -1.0, 1.0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.samples[idx]
        img_path = self._resolve_path(row["image_path"])
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img = self.spatial_transform(img)

        l_clean, ab_tensor = pil_to_lab_tensors(img)
        l_input = self._apply_domain_gap_aug(l_clean) if self.domain_gap_aug else l_clean

        return {
            "L": l_input,
            "L_clean": l_clean,
            "ab": ab_tensor,
            "path": str(img_path),
            "class_name": row.get("class_name", "unknown"),
        }


class UnpairedGrayscaleDataset(Dataset):
    """Dataset for real-world historical grayscale photos (no color ground truth)."""

    def __init__(self, image_dir: str | Path, image_size: int = 256) -> None:
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.paths = sorted(
            p
            for p in self.image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.resize = transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path = self.paths[idx]
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img).convert("L").convert("RGB")
            img_resized = self.resize(img)
        l_tensor, _ = pil_to_lab_tensors(img_resized)
        return {
            "L": l_tensor,
            "path": str(img_path),
            "name": img_path.name,
        }
