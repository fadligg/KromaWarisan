"""Model 3 Discriminator: 70x70 PatchGAN Discriminator for Pix2Pix cGAN."""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """70x70 receptive-field PatchGAN discriminator over concatenated (L, ab).

    Architecture follows Isola et al. (Pix2Pix) with 3 strided downsampling
    blocks followed by two stride-1 conv blocks, producing spatial patch logits.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        ch_mults = [(1, 2, 2), (2, 4, 2), (4, 8, 1)]
        for in_m, out_m, stride in ch_mults:
            layers.extend(
                [
                    nn.Conv2d(
                        base_channels * in_m,
                        base_channels * out_m,
                        kernel_size=4,
                        stride=stride,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(base_channels * out_m),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )

        layers.append(nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=1))
        self.model = nn.Sequential(*layers)

    def forward(self, l_norm: torch.Tensor, ab_tensor: torch.Tensor) -> torch.Tensor:
        x = torch.cat([l_norm, ab_tensor], dim=1)
        return self.model(x)
