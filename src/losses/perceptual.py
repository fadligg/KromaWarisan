"""VGG16 Perceptual Loss operating via differentiable Lab -> sRGB conversion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16

from src.utils.color import lab_tensors_to_rgb_torch


class VGG16PerceptualLoss(nn.Module):
    """Multi-scale VGG16 feature L1 loss over reconstructed sRGB images."""

    # Indices right after relu1_2, relu2_2, relu3_3, relu4_3 in torchvision vgg16.features
    LAYER_INDICES = (4, 9, 16, 23)

    def __init__(
        self,
        pretrained: bool = True,
        layer_weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        features = vgg16(weights=weights).features

        self.blocks = nn.ModuleList()
        prev = 0
        for end_idx in self.LAYER_INDICES:
            block = nn.Sequential(*list(features.children())[prev:end_idx])
            for param in block.parameters():
                param.requires_grad = False
            block.eval()
            self.blocks.append(block)
            prev = end_idx

        if layer_weights is None:
            self.layer_weights = tuple(1.0 / len(self.blocks) for _ in self.blocks)
        else:
            if len(layer_weights) != len(self.blocks):
                raise ValueError(
                    f"layer_weights must have length {len(self.blocks)}, got {len(layer_weights)}"
                )
            total_w = float(sum(layer_weights))
            if total_w <= 0:
                raise ValueError("layer_weights sum must be positive.")
            self.layer_weights = tuple(float(w) / total_w for w in layer_weights)

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def train(self, mode: bool = True) -> "VGG16PerceptualLoss":
        # Keep frozen VGG backbone permanently in eval mode (consistent behavior)
        super().train(False)
        return self

    def _extract_features(self, rgb_01: torch.Tensor) -> list[torch.Tensor]:
        x = (rgb_01 - self.mean) / self.std
        feats: list[torch.Tensor] = []
        for block in self.blocks:
            x = block(x)
            feats.append(x)
        return feats

    def forward(
        self,
        l_clean: torch.Tensor,
        ab_pred: torch.Tensor,
        ab_target: torch.Tensor,
    ) -> torch.Tensor:
        # Compute Lab -> sRGB and VGG features in FP32 to prevent AMP fp16 overflow/NaN
        with torch.amp.autocast(device_type=l_clean.device.type, enabled=False):
            l_f32 = l_clean.float()
            pred_rgb = lab_tensors_to_rgb_torch(l_f32, ab_pred.float())
            with torch.no_grad():
                target_rgb = lab_tensors_to_rgb_torch(l_f32, ab_target.float())
                target_feats = self._extract_features(target_rgb)

            pred_feats = self._extract_features(pred_rgb)
            loss = l_f32.new_tensor(0.0)
            for w, p_f, t_f in zip(self.layer_weights, pred_feats, target_feats):
                loss = loss + w * F.l1_loss(p_f, t_f)
            return loss
