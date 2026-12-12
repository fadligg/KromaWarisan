"""Single source of truth for RGB <-> CIE Lab tensor conversions.

Normalization conventions used consistently across data loading, training,
perceptual losses, metric evaluation, and Streamlit deployment:
    - L  in [0, 100]    -> L_norm  = L / 50.0 - 1.0   in [-1.0, 1.0]
    - ab in [-128, 127] -> ab_norm = ab / 128.0       in [-1.0, 1.0]
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import color as skcolor

LAB_L_CENTER = 50.0
LAB_AB_SCALE = 128.0


def pil_to_rgb_float(img: Image.Image) -> np.ndarray:
    """Convert any PIL Image (L, LA, RGBA, RGB) into float32 RGB array in [0, 1]."""
    rgb = img.convert("RGB")
    return np.asarray(rgb, dtype=np.float32) / 255.0


def rgb_float_to_lab_tensors(rgb: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert float32 RGB array [H, W, 3] in [0, 1] to normalized (L, ab) tensors.

    Returns:
        l_tensor: shape (1, H, W) in [-1, 1]
        ab_tensor: shape (2, H, W) in [-1, 1]
    """
    lab = skcolor.rgb2lab(np.clip(rgb, 0.0, 1.0)).astype(np.float32)
    l_norm = np.clip(lab[:, :, 0] / LAB_L_CENTER - 1.0, -1.0, 1.0)
    ab_norm = np.clip(lab[:, :, 1:3] / LAB_AB_SCALE, -1.0, 1.0)

    l_tensor = torch.from_numpy(l_norm).unsqueeze(0).contiguous()
    ab_tensor = torch.from_numpy(ab_norm.transpose(2, 0, 1)).contiguous()
    return l_tensor, ab_tensor


def pil_to_lab_tensors(img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert PIL Image directly to normalized (L, ab) tensors."""
    return rgb_float_to_lab_tensors(pil_to_rgb_float(img))


def denormalize_lab(
    l_norm: torch.Tensor,
    ab_norm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denormalize L in [-1, 1] -> [0, 100] and ab in [-1, 1] -> [-128, 128]."""
    l_real = torch.clamp((l_norm + 1.0) * LAB_L_CENTER, 0.0, 100.0)
    ab_real = torch.clamp(ab_norm * LAB_AB_SCALE, -128.0, 127.0)
    return l_real, ab_real


def lab_tensors_to_rgb_torch(l_norm: torch.Tensor, ab_norm: torch.Tensor) -> torch.Tensor:
    """Differentiable CIE Lab -> sRGB conversion in pure PyTorch.

    Supports both single tensors (C, H, W) and batched tensors (B, C, H, W).
    Output is float tensor in [0, 1] with shape matching RGB (3 channels).
    """
    squeeze_batch = False
    if l_norm.ndim == 3:
        l_norm = l_norm.unsqueeze(0)
        ab_norm = ab_norm.unsqueeze(0)
        squeeze_batch = True

    l_real, ab_real = denormalize_lab(l_norm, ab_norm)
    l_ch = l_real[:, 0, :, :]
    a_ch = ab_real[:, 0, :, :]
    b_ch = ab_real[:, 1, :, :]

    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0

    delta = 6.0 / 29.0
    inv_slope = 3.0 * (delta**2)
    offset = 4.0 / 29.0

    fxyz = torch.stack([fx, fy, fz], dim=1)
    xyz_scaled = torch.where(
        fxyz > delta,
        fxyz**3,
        inv_slope * (fxyz - offset),
    )

    # D65 standard illuminant white point
    white_point = l_norm.new_tensor([0.95047, 1.00000, 1.08883]).view(1, 3, 1, 1)
    xyz = xyz_scaled * white_point

    # XYZ -> Linear sRGB (IEC 61966-2-1, D65)
    xyz_to_rgb_mat = l_norm.new_tensor(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ]
    )
    rgb_lin = torch.einsum("ij,bjhw->bihw", xyz_to_rgb_mat, xyz)

    # Guard against negative values and infinite derivative at 0 during backprop
    rgb_lin_pos = torch.clamp(rgb_lin, min=1e-7)
    rgb_srgb = torch.where(
        rgb_lin <= 0.0031308,
        12.92 * torch.clamp(rgb_lin, min=0.0),
        1.055 * (rgb_lin_pos ** (1.0 / 2.4)) - 0.055,
    )
    rgb_srgb = torch.clamp(rgb_srgb, 0.0, 1.0)

    if squeeze_batch:
        return rgb_srgb.squeeze(0)
    return rgb_srgb


def lab_tensors_to_rgb_np(l_norm: torch.Tensor, ab_norm: torch.Tensor) -> np.ndarray:
    """Convert normalized (L, ab) tensor(s) to float32 RGB NumPy array in [0, 1].

    Returns shape (H, W, 3) for 3D inputs or (B, H, W, 3) for 4D batched inputs.
    """
    is_batched = l_norm.ndim == 4
    if not is_batched:
        l_norm = l_norm.unsqueeze(0)
        ab_norm = ab_norm.unsqueeze(0)

    l_real, ab_real = denormalize_lab(l_norm.detach().cpu(), ab_norm.detach().cpu())
    lab_batch = torch.cat([l_real, ab_real], dim=1).permute(0, 2, 3, 1).numpy()

    rgb_list = [
        np.clip(skcolor.lab2rgb(lab_img.astype(np.float64)), 0.0, 1.0).astype(np.float32)
        for lab_img in lab_batch
    ]
    out = np.stack(rgb_list, axis=0)
    return out if is_batched else out[0]


def lab_tensors_to_pil(l_norm: torch.Tensor, ab_norm: torch.Tensor) -> Image.Image:
    """Convert a single (1, H, W) + (2, H, W) pair to a uint8 PIL RGB image."""
    rgb = lab_tensors_to_rgb_np(l_norm, ab_norm)
    rgb_uint8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb_uint8)


def merge_full_res_l_with_pred_ab(
    original_img: Image.Image,
    pred_ab_lowres: torch.Tensor,
) -> Image.Image:
    """Preserve original luminance L at native resolution and upsample predicted ab.

    Args:
        original_img: Original grayscale or RGB PIL image at arbitrary resolution.
        pred_ab_lowres: Predicted normalized ab tensor of shape (2, H_m, W_m) or (1, 2, H_m, W_m).
    """
    if pred_ab_lowres.ndim == 3:
        pred_ab_lowres = pred_ab_lowres.unsqueeze(0)

    orig_w, orig_h = original_img.size
    l_orig, _ = pil_to_lab_tensors(original_img)
    ab_upsampled = F.interpolate(
        pred_ab_lowres.detach().cpu(),
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    return lab_tensors_to_pil(l_orig, ab_upsampled)
