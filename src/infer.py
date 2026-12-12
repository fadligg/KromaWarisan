"""Inference helpers shared between CLI batch inference and Streamlit web app."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image, ImageOps

from src.models import build_generator, load_generator_from_checkpoint
from src.utils.color import (
    lab_tensors_to_pil,
    merge_full_res_l_with_pred_ab,
    pil_to_lab_tensors,
)


def colorize_pil_image(
    model: nn.Module,
    image: Image.Image,
    device: torch.device | str = "cpu",
    image_size: int = 256,
    preserve_original_resolution: bool = True,
) -> tuple[Image.Image, float]:
    """Colorize a PIL image using a loaded generator model.

    Returns:
        (colorized_pil_image, inference_seconds)
    """
    dev = torch.device(device)
    model.eval()

    orig_oriented = ImageOps.exif_transpose(image)
    gray_rgb = orig_oriented.convert("L").convert("RGB")
    resized = gray_rgb.resize((image_size, image_size), Image.Resampling.BICUBIC)
    l_input, _ = pil_to_lab_tensors(resized)
    l_batch = l_input.unsqueeze(0).to(dev)

    t0 = time.perf_counter()
    with torch.no_grad():
        pred_ab = model(l_batch)
    elapsed = time.perf_counter() - t0

    if preserve_original_resolution:
        result = merge_full_res_l_with_pred_ab(gray_rgb, pred_ab.squeeze(0))
    else:
        result = lab_tensors_to_pil(l_input, pred_ab.squeeze(0).cpu())

    return result, elapsed


def build_demo_model(variant: str = "baseline_unet", base_channels: int = 32) -> nn.Module:
    """Create a lightweight untrained generator for UI/pipeline smoke preview."""
    cfg: dict[str, Any] = {
        "model": {
            "variant": variant,
            "base_channels": base_channels,
            "pretrained_encoder": False,
        }
    }
    model = build_generator(cfg)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colorize a grayscale image with KromaWarisan.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model_best.pth")
    parser.add_argument("--input", type=Path, required=True, help="Input image or folder")
    parser.add_argument("--output", type=Path, default=Path("outputs/inference"), help="Output file or folder")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--no-full-res", action="store_true", help="Output at 256x256 instead of original size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_generator_from_checkpoint(args.checkpoint, device=device)
    variant = payload.get("config", {}).get("model", {}).get("variant", "unknown")
    print(f"Loaded '{variant}' on {device} from {args.checkpoint}")

    if args.input.is_file():
        with Image.open(args.input) as im:
            out_img, dt = colorize_pil_image(
                model,
                im,
                device=device,
                image_size=args.image_size,
                preserve_original_resolution=not args.no_full_res,
            )
        out_path = args.output if args.output.suffix else args.output / f"{args.input.stem}_colorized.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_img.save(out_path)
        print(f"Saved {out_path} ({dt:.3f}s)")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for p in sorted(args.input.glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            with Image.open(p) as im:
                out_img, dt = colorize_pil_image(
                    model,
                    im,
                    device=device,
                    image_size=args.image_size,
                    preserve_original_resolution=not args.no_full_res,
                )
            out_path = args.output / f"{p.stem}_colorized.png"
            out_img.save(out_path)
            print(f"Saved {out_path} ({dt:.3f}s)")
