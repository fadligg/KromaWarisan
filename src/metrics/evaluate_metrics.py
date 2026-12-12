"""Quantitative metrics: PSNR, SSIM, MAE(ab), Delta-E (76 & 2000), LPIPS, and FID."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from skimage import color as skcolor
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.utils.color import LAB_AB_SCALE, denormalize_lab, lab_tensors_to_rgb_np


class ColorizationMetrics:
    """Accumulates batch predictions and computes full test/validation metrics."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        compute_lpips: bool = True,
        compute_fid: bool = False,
        pretrained_backbone: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.compute_lpips = compute_lpips
        self.compute_fid = compute_fid
        self._lpips_fn: nn.Module | None = None
        self._inception: nn.Module | None = None

        if self.compute_lpips:
            try:
                import lpips

                self._lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
            except Exception as exc:
                warnings.warn(f"LPIPS disabled (unavailable: {exc})", stacklevel=2)
                self.compute_lpips = False

        if self.compute_fid:
            try:
                from torchvision.models import Inception_V3_Weights, inception_v3

                weights = Inception_V3_Weights.IMAGENET1K_V1 if pretrained_backbone else None
                inc = inception_v3(weights=weights, transform_input=False)
                inc.fc = nn.Identity()
                inc.aux_logits = False
                self._inception = inc.to(self.device).eval()
            except Exception as exc:
                warnings.warn(f"FID disabled (Inception unavailable: {exc})", stacklevel=2)
                self.compute_fid = False

        self.reset()

    def reset(self) -> None:
        self.psnr_scores: list[float] = []
        self.ssim_scores: list[float] = []
        self.mae_ab_scores: list[float] = []
        self.delta_e76_scores: list[float] = []
        self.delta_e2000_scores: list[float] = []
        self.lpips_scores: list[float] = []
        self._real_fid_feats: list[np.ndarray] = []
        self._fake_fid_feats: list[np.ndarray] = []

    @torch.no_grad()
    def update(
        self,
        l_clean: torch.Tensor,
        ab_pred: torch.Tensor,
        ab_target: torch.Tensor,
    ) -> None:
        """Update accumulated metrics for a batch of predictions."""
        l_cpu = l_clean.detach().cpu()
        pred_cpu = ab_pred.detach().cpu()
        targ_cpu = ab_target.detach().cpu()

        # Real-scale Lab channels for MAE and Delta-E
        l_real, ab_pred_real = denormalize_lab(l_cpu, pred_cpu)
        _, ab_targ_real = denormalize_lab(l_cpu, targ_cpu)

        ab_diff = ab_pred_real - ab_targ_real  # (B, 2, H, W)
        mae_batch = torch.abs(ab_diff).mean(dim=(1, 2, 3))
        de76_batch = torch.sqrt(torch.sum(ab_diff**2, dim=1) + 1e-8).mean(dim=(1, 2))
        self.mae_ab_scores.extend(mae_batch.tolist())
        self.delta_e76_scores.extend(de76_batch.tolist())

        # Reconstructed RGB in [0, 1] for PSNR, SSIM, CIEDE2000
        pred_rgb_np = lab_tensors_to_rgb_np(l_cpu, pred_cpu)
        targ_rgb_np = lab_tensors_to_rgb_np(l_cpu, targ_cpu)

        lab_pred_np = torch.cat([l_real, ab_pred_real], dim=1).permute(0, 2, 3, 1).numpy()
        lab_targ_np = torch.cat([l_real, ab_targ_real], dim=1).permute(0, 2, 3, 1).numpy()

        for i in range(pred_rgb_np.shape[0]):
            p_rgb = pred_rgb_np[i]
            t_rgb = targ_rgb_np[i]
            self.psnr_scores.append(float(peak_signal_noise_ratio(t_rgb, p_rgb, data_range=1.0)))
            self.ssim_scores.append(
                float(structural_similarity(t_rgb, p_rgb, channel_axis=-1, data_range=1.0))
            )
            de2000 = skcolor.deltaE_ciede2000(lab_targ_np[i], lab_pred_np[i]).mean()
            self.delta_e2000_scores.append(float(de2000))

        if self._lpips_fn is not None:
            pred_t = torch.from_numpy(pred_rgb_np).permute(0, 3, 1, 2).to(self.device) * 2.0 - 1.0
            targ_t = torch.from_numpy(targ_rgb_np).permute(0, 3, 1, 2).to(self.device) * 2.0 - 1.0
            lp_val = self._lpips_fn(pred_t, targ_t).view(-1).cpu().tolist()
            self.lpips_scores.extend(float(v) for v in lp_val)

        if self._inception is not None:
            pred_t = torch.from_numpy(pred_rgb_np).permute(0, 3, 1, 2).to(self.device)
            targ_t = torch.from_numpy(targ_rgb_np).permute(0, 3, 1, 2).to(self.device)
            self._fake_fid_feats.append(self._extract_inception_feats(pred_t))
            self._real_fid_feats.append(self._extract_inception_feats(targ_t))

    def _extract_inception_feats(self, rgb_01: torch.Tensor) -> np.ndarray:
        resized = F.interpolate(rgb_01, size=(299, 299), mode="bilinear", align_corners=False)
        mean = resized.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = resized.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        normed = (resized - mean) / std
        feats = self._inception(normed)
        return feats.detach().cpu().numpy()

    @staticmethod
    def _frechet_distance(real_feats: np.ndarray, fake_feats: np.ndarray) -> float:
        mu1 = np.mean(real_feats, axis=0)
        mu2 = np.mean(fake_feats, axis=0)
        sigma1 = np.cov(real_feats, rowvar=False)
        sigma2 = np.cov(fake_feats, rowvar=False)
        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
        if not np.isfinite(covmean).all():
            eps = 1e-6 * np.eye(sigma1.shape[0])
            covmean, _ = linalg.sqrtm((sigma1 + eps) @ (sigma2 + eps), disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        return float(max(0.0, fid))

    def compute(self) -> dict[str, Any]:
        """Return dictionary of averaged metrics across all updated batches."""
        if not self.psnr_scores:
            raise ValueError("No batches were evaluated before calling compute().")

        results: dict[str, Any] = {
            "num_images": len(self.psnr_scores),
            "psnr": float(np.mean(self.psnr_scores)),
            "ssim": float(np.mean(self.ssim_scores)),
            "mae_ab": float(np.mean(self.mae_ab_scores)),
            "mae_ab_norm": float(np.mean(self.mae_ab_scores) / LAB_AB_SCALE),
            "delta_e76": float(np.mean(self.delta_e76_scores)),
            "delta_e2000": float(np.mean(self.delta_e2000_scores)),
        }
        if self.lpips_scores:
            results["lpips"] = float(np.mean(self.lpips_scores))

        if self.compute_fid and self._real_fid_feats:
            real_all = np.concatenate(self._real_fid_feats, axis=0)
            fake_all = np.concatenate(self._fake_fid_feats, axis=0)
            if real_all.shape[0] >= 2:
                results["fid"] = self._frechet_distance(real_all, fake_all)
        return results
