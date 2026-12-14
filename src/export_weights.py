"""Export lightweight inference-only `model_best.pth` weights for Streamlit deployment.

Strips optimizer states (`opt_g_state_dict`, `opt_d_state_dict`) and discriminator
weights, and optionally casts floating-point weights to float16 so each model fits
comfortably under GitHub's 100 MB limit and uses minimal RAM on Streamlit Cloud.

Usage:
    python -m src.export_weights
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

DEFAULT_EXPERIMENTS = [
    "exp1_baseline_l1",
    "exp1_baseline_l2",
    "exp2_resnet34_perceptual",
    "exp3_unet_cgan",
]


def export_inference_checkpoint(
    src_ckpt: Path,
    dst_ckpt: Path,
    fp16: bool = True,
) -> tuple[float, float]:
    """Strip training-only state from `src_ckpt` and save slim checkpoint to `dst_ckpt`."""
    if not src_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {src_ckpt}")

    raw_size_mb = src_ckpt.stat().st_size / (1024 * 1024)
    payload: dict[str, Any] = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    gen_sd = payload.get("generator_state_dict") or payload.get("model_state_dict") or payload

    slim_sd: dict[str, torch.Tensor] = {}
    for k, v in gen_sd.items():
        if isinstance(v, torch.Tensor):
            t = v.cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            slim_sd[k] = t
        else:
            slim_sd[k] = v

    slim_payload: dict[str, Any] = {
        "epoch": payload.get("epoch", "?"),
        "config": payload.get("config", {}),
        "generator_state_dict": slim_sd,
        "val_metrics": payload.get("val_metrics", {}),
        "fp16_exported": fp16,
    }

    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim_payload, dst_ckpt)
    slim_size_mb = dst_ckpt.stat().st_size / (1024 * 1024)
    return raw_size_mb, slim_size_mb


def export_all_best(
    checkpoints_dir: Path = Path("checkpoints"),
    output_dir: Path = Path("outputs/streamlit_bundle/checkpoints"),
    experiments: list[str] | None = None,
    fp16: bool = True,
) -> list[Path]:
    """Export all available `model_best.pth` checkpoints into `output_dir`."""
    exps = experiments or DEFAULT_EXPERIMENTS
    exported: list[Path] = []
    for exp in exps:
        src = checkpoints_dir / exp / "model_best.pth"
        if not src.exists():
            print(f"[SKIP] {src} belum ada")
            continue
        dst = output_dir / exp / "model_best.pth"
        raw_mb, slim_mb = export_inference_checkpoint(src, dst, fp16=fp16)
        print(f"[OK] {exp}: {raw_mb:.1f} MB -> {slim_mb:.1f} MB ({dst})")
        exported.append(dst)
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export lightweight inference checkpoints for Streamlit.")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/streamlit_bundle/checkpoints"))
    parser.add_argument("--no-fp16", action="store_true", help="Keep float32 instead of float16.")
    args = parser.parse_args()
    export_all_best(
        checkpoints_dir=args.checkpoints_dir,
        output_dir=args.output_dir,
        fp16=not args.no_fp16,
    )
