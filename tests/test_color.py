"""Unit tests for CIE Lab color conversions and differentiable PyTorch Lab->sRGB."""

import numpy as np
import torch
from PIL import Image

from src.utils.color import (
    lab_tensors_to_rgb_np,
    lab_tensors_to_rgb_torch,
    merge_full_res_l_with_pred_ab,
    pil_to_lab_tensors,
    rgb_float_to_lab_tensors,
)


def test_rgb_lab_roundtrip_accuracy() -> None:
    rng = np.random.default_rng(123)
    rgb = rng.uniform(0.05, 0.95, size=(64, 64, 3)).astype(np.float32)

    l_t, ab_t = rgb_float_to_lab_tensors(rgb)
    assert l_t.shape == (1, 64, 64)
    assert ab_t.shape == (2, 64, 64)
    assert -1.0 <= l_t.min().item() <= l_t.max().item() <= 1.0
    assert -1.0 <= ab_t.min().item() <= ab_t.max().item() <= 1.0

    rgb_rec = lab_tensors_to_rgb_np(l_t, ab_t)
    assert rgb_rec.shape == (64, 64, 3)
    assert np.allclose(rgb, rgb_rec, atol=1e-3)


def test_differentiable_torch_lab_to_rgb_matches_skimage_and_backprops() -> None:
    rng = np.random.default_rng(7)
    rgb = rng.uniform(0.05, 0.95, size=(32, 32, 3)).astype(np.float32)
    l_t, ab_t = rgb_float_to_lab_tensors(rgb)

    l_batch = l_t.unsqueeze(0)
    ab_batch = ab_t.unsqueeze(0).clone().detach().requires_grad_(True)

    rgb_torch = lab_tensors_to_rgb_torch(l_batch, ab_batch)
    rgb_sk = lab_tensors_to_rgb_np(l_batch, ab_batch.detach())

    assert rgb_torch.shape == (1, 3, 32, 32)
    diff = np.abs(rgb_torch.detach().permute(0, 2, 3, 1).numpy() - rgb_sk).max()
    assert diff < 1e-4

    loss = rgb_torch.mean()
    loss.backward()
    assert ab_batch.grad is not None
    assert torch.isfinite(ab_batch.grad).all()


def test_full_res_merge_preserves_original_dimensions() -> None:
    pil_img = Image.new("RGB", (320, 200), color=(140, 120, 100))
    _, ab_low = pil_to_lab_tensors(pil_img.resize((64, 64)))
    merged = merge_full_res_l_with_pred_ab(pil_img, ab_low)
    assert merged.size == (320, 200)
