"""Adversarial loss helpers for U-Net cGAN / Pix2Pix."""

from __future__ import annotations

import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """Unified BCEWithLogits (vanilla cGAN) or MSE (LSGAN) adversarial criterion.

    Supports optional one-sided label smoothing (e.g., real_label=0.9) to
    stabilize PatchGAN discriminator updates during cGAN training.
    """

    def __init__(
        self,
        gan_mode: str = "bce",
        real_label: float = 1.0,
        fake_label: float = 0.0,
    ) -> None:
        super().__init__()
        if gan_mode == "bce":
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode == "lsgan":
            self.loss = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported gan_mode '{gan_mode}'. Choose 'bce' or 'lsgan'.")
        self.gan_mode = gan_mode
        self.real_label = float(real_label)
        self.fake_label = float(fake_label)

    def forward(self, pred_logits: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        fill_val = self.real_label if target_is_real else self.fake_label
        target = torch.full_like(pred_logits, fill_val)
        return self.loss(pred_logits, target)
