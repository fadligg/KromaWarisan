"""Model 2: Pretrained ResNet34-UNet for semantic-aware historical colorization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from src.models.baseline_unet import DoubleConv, UpBlock


class ResNet34UNet(nn.Module):
    """U-Net using an ImageNet-pretrained ResNet34 encoder and skip connections.

    Accepts single-channel normalized luminance L in [-1, 1] and predicts
    normalized chroma channels ab in [-1, 1].
    """

    def __init__(
        self,
        out_channels: int = 2,
        pretrained_encoder: bool = True,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained_encoder else None
        backbone = resnet34(weights=weights)

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # H/2, 64
        self.pool = backbone.maxpool                                          # H/4
        self.enc1 = backbone.layer1                                           # H/4, 64
        self.enc2 = backbone.layer2                                           # H/8, 128
        self.enc3 = backbone.layer3                                           # H/16, 256
        self.enc4 = backbone.layer4                                           # H/32, 512

        self.up4 = UpBlock(512, 256, 256, dropout=0.1)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 48)

        # Final refinement block fuses decoded features with full-res L edges
        self.refine = nn.Sequential(
            DoubleConv(48 + 1, 32, use_leaky=False),
            nn.Conv2d(32, out_channels, kernel_size=1),
            nn.Tanh(),
        )

        if freeze_encoder:
            self.freeze_encoder()

    def _encoder_modules(self) -> tuple[nn.Module, ...]:
        return (self.enc0, self.enc1, self.enc2, self.enc3, self.enc4)

    def freeze_encoder(self) -> None:
        """Freeze pretrained ResNet34 encoder layers for warmup transfer learning."""
        for mod in self._encoder_modules():
            for param in mod.parameters():
                param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze all ResNet34 encoder layers for end-to-end fine-tuning."""
        for mod in self._encoder_modules():
            for param in mod.parameters():
                param.requires_grad = True

    def _prepare_encoder_input(self, l_norm: torch.Tensor) -> torch.Tensor:
        l_01 = (l_norm + 1.0) * 0.5
        l_rgb = l_01.repeat(1, 3, 1, 1)
        return (l_rgb - self.imagenet_mean) / self.imagenet_std

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        x_in = self._prepare_encoder_input(l_norm)

        e0 = self.enc0(x_in)           # 64, H/2
        e1 = self.enc1(self.pool(e0))  # 64, H/4
        e2 = self.enc2(e1)             # 128, H/8
        e3 = self.enc3(e2)             # 256, H/16
        e4 = self.enc4(e3)             # 512, H/32

        d4 = self.up4(e4, e3)          # 256, H/16
        d3 = self.up3(d4, e2)          # 128, H/8
        d2 = self.up2(d3, e1)          # 64, H/4
        d1 = self.up1(d2, e0)          # 48, H/2

        d0 = F.interpolate(d1, size=l_norm.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([d0, l_norm], dim=1)
        return self.refine(fused)
