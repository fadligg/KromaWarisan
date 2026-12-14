"""Unified model factory and checkpoint loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models.baseline_unet import BaselineUNet
from src.models.patchgan import PatchGANDiscriminator
from src.models.resnet34_unet import ResNet34UNet
from src.models.summary import (
    build_architecture_comparison_table,
    count_parameters,
    format_param_count,
    model_size_mb,
    summarize_architecture,
)

SUPPORTED_VARIANTS = ("baseline_unet", "resnet34_unet", "unet_cgan")

__all__ = [
    "BaselineUNet",
    "PatchGANDiscriminator",
    "ResNet34UNet",
    "SUPPORTED_VARIANTS",
    "build_architecture_comparison_table",
    "build_discriminator",
    "build_generator",
    "count_parameters",
    "format_param_count",
    "init_weights_normal",
    "load_generator_from_checkpoint",
    "model_size_mb",
    "summarize_architecture",
]


def init_weights_normal(module: nn.Module, std: float = 0.02) -> None:
    """Initialize Conv/BatchNorm weights with Pix2Pix-style normal distribution."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1 and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 0.0, std)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("BatchNorm") != -1 and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 1.0, std)
        nn.init.constant_(module.bias.data, 0.0)


def build_generator(cfg: dict[str, Any]) -> nn.Module:
    """Build colorization generator matching config['model']['variant']."""
    model_cfg = cfg.get("model", {})
    variant = model_cfg.get("variant", "baseline_unet")
    base_ch = int(model_cfg.get("base_channels", 64))
    pretrained = bool(model_cfg.get("pretrained_encoder", True))
    freeze_enc = bool(model_cfg.get("freeze_encoder", False))

    if variant == "baseline_unet":
        model = BaselineUNet(in_channels=1, out_channels=2, base_channels=base_ch)
        model.apply(init_weights_normal)
        return model

    if variant == "resnet34_unet":
        return ResNet34UNet(
            out_channels=2,
            pretrained_encoder=pretrained,
            freeze_encoder=freeze_enc,
        )

    if variant == "unet_cgan":
        backbone = model_cfg.get("generator_backbone", "baseline_unet")
        if backbone == "resnet34_unet":
            return ResNet34UNet(
                out_channels=2,
                pretrained_encoder=pretrained,
                freeze_encoder=freeze_enc,
            )
        model = BaselineUNet(in_channels=1, out_channels=2, base_channels=base_ch)
        model.apply(init_weights_normal)
        return model

    raise ValueError(f"Unknown model variant '{variant}'. Supported: {SUPPORTED_VARIANTS}")


def build_discriminator(cfg: dict[str, Any]) -> PatchGANDiscriminator:
    """Build 70x70 PatchGAN discriminator and initialize weights."""
    model_cfg = cfg.get("model", {})
    base_ch = int(model_cfg.get("base_channels", 64))
    disc = PatchGANDiscriminator(in_channels=3, base_channels=base_ch)
    disc.apply(init_weights_normal)
    return disc


def load_generator_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load trained generator weights and metadata from a `.pth` checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    # Never attempt to download ImageNet weights when loading trained weights for inference
    infer_cfg = {
        "model": {
            **cfg.get("model", {}),
            "pretrained_encoder": False,
        }
    }
    model = build_generator(infer_cfg)
    state_dict = payload.get("generator_state_dict") or payload.get("model_state_dict") or payload
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, payload
