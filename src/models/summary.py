"""Model architecture inspection, parameter counting, and summary utilities.

Run as a standalone CLI to generate a clean comparison table for reports/PPT:
    python -m src.models.summary
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def model_size_mb(model: nn.Module) -> float:
    """Estimate memory footprint (MB) of parameters and buffers in current dtype."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024.0 * 1024.0)


def format_param_count(num_params: int) -> str:
    """Format raw parameter count into human-readable M / K notation."""
    if num_params >= 1_000_000:
        return f"{num_params / 1_000_000:.2f}M"
    if num_params >= 1_000:
        return f"{num_params / 1_000:.1f}K"
    return str(num_params)


def summarize_architecture(name: str, model: nn.Module) -> dict[str, Any]:
    """Build a structured specification dictionary for one model module."""
    counts = count_parameters(model)
    return {
        "name": name,
        "class_name": model.__class__.__name__,
        "total_params": counts["total"],
        "trainable_params": counts["trainable"],
        "frozen_params": counts["frozen"],
        "params_pretty": format_param_count(counts["total"]),
        "size_mb": round(model_size_mb(model), 2),
    }


def build_architecture_comparison_table(base_channels: int = 64) -> list[dict[str, Any]]:
    """Inspect all KromaWarisan generator and discriminator architectures offline."""
    from src.models.baseline_unet import BaselineUNet
    from src.models.patchgan import PatchGANDiscriminator
    from src.models.resnet34_unet import ResNet34UNet

    specs = [
        (
            "Model 1 — Baseline U-Net (L1 / L2)",
            BaselineUNet(in_channels=1, out_channels=2, base_channels=base_channels),
            "4-Stage Symmetric Encoder-Decoder + Skip Connections",
            "L1 / L2 Regression (CIE Lab ab)",
        ),
        (
            "Model 2 — ResNet34-UNet",
            ResNet34UNet(out_channels=2, pretrained_encoder=False),
            "Pretrained ResNet34 Encoder + Bilinear U-Net Decoder + Full-Res L Refine",
            "L1 + Multi-Scale VGG16 Perceptual Loss",
        ),
        (
            "Model 3 — PatchGAN Discriminator (70×70)",
            PatchGANDiscriminator(in_channels=3, base_channels=base_channels),
            "5-Layer Convolutional Patch Classifier on (L, ab)",
            "Conditional GAN (BCE / LSGAN) + λ·L1",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, module, arch_desc, loss_desc in specs:
        info = summarize_architecture(label, module)
        info["architecture"] = arch_desc
        info["objective"] = loss_desc
        rows.append(info)
    return rows


if __name__ == "__main__":
    rows = build_architecture_comparison_table(base_channels=64)
    print("=== KROMAWARISAN U-NET ARCHITECTURE SUMMARY ===")
    header = f"{'Model':42s} | {'Params':>9s} | {'Size (MB)':>9s} | Objective"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:42s} | {r['params_pretty']:>9s} | {r['size_mb']:>6.2f} MB | {r['objective']}"
        )
