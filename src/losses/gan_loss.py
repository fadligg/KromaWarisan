"""Adversarial loss helpers for U-Net cGAN / Pix2Pix."""

from __future__ import annotations

import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """Unified BCEWithLogits (vanilla cGAN) or MSE (LSGAN) adversarial criterion."""

    def __init__(self, gan_mode: str = "bce") -> None:
        super().__init__()
        if gan_mode == "bce":
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode == "lsgan":
            self.loss = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported gan_mode '{gan_mode}'. Choose 'bce' or 'lsgan'.")

    def forward(self, pred_logits: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target = torch.ones_like(pred_logits) if target_is_real else torch.zeros_like(pred_logits)
        return self.loss(pred_logits, target)
