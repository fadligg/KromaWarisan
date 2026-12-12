"""Model 1: 4-Stage Symmetric Baseline U-Net for CIE Lab Colorization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BatchNorm2d -> Activation blocks."""

    def __init__(self, in_ch: int, out_ch: int, use_leaky: bool = False) -> None:
        super().__init__()
        act: nn.Module = nn.LeakyReLU(0.2, inplace=True) if use_leaky else nn.ReLU(inplace=True)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            act,
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True) if use_leaky else nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder downsampling stage: MaxPool2d -> DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_ch, out_ch, use_leaky=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class UpBlock(nn.Module):
    """Decoder upsampling stage with skip connection concatenation."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch, use_leaky=False)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        x = torch.cat([skip, x], dim=1)
        x = self.drop(x)
        return self.conv(x)


class BaselineUNet(nn.Module):
    """Symmetric 4-stage U-Net mapping normalized L (1 ch) -> ab (2 ch)."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2, base_channels: int = 64) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.inc = DoubleConv(in_channels, c1, use_leaky=True)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.down4 = DownBlock(c4, c5)

        self.up1 = UpBlock(c5, c4, c4, dropout=0.2)
        self.up2 = UpBlock(c4, c3, c3, dropout=0.1)
        self.up3 = UpBlock(c3, c2, c2)
        self.up4 = UpBlock(c2, c1, c1)

        self.head = nn.Sequential(
            nn.Conv2d(c1, out_channels, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        e1 = self.inc(l_norm)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        bottleneck = self.down4(e4)

        d4 = self.up1(bottleneck, e4)
        d3 = self.up2(d4, e3)
        d2 = self.up3(d3, e2)
        d1 = self.up4(d2, e1)
        return self.head(d1)
