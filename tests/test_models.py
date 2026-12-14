"""Unit tests for all 3 U-Net architectures, PatchGAN discriminator, and losses."""

import torch

from src.export_weights import export_inference_checkpoint
from src.losses.gan_loss import GANLoss
from src.losses.perceptual import VGG16PerceptualLoss
from src.models import build_discriminator, build_generator, load_generator_from_checkpoint
from src.select_best import rank_model_metrics


def test_baseline_unet_forward_and_backward() -> None:
    cfg = {"model": {"variant": "baseline_unet", "base_channels": 16}}
    model = build_generator(cfg)
    x = torch.randn(2, 1, 256, 256)
    out = model(x)
    assert out.shape == (2, 2, 256, 256)
    assert out.min().item() >= -1.0 and out.max().item() <= 1.0
    out.mean().backward()


def test_resnet34_unet_forward_and_backward() -> None:
    cfg = {"model": {"variant": "resnet34_unet", "pretrained_encoder": False}}
    model = build_generator(cfg)
    x = torch.randn(2, 1, 256, 256)
    out = model(x)
    assert out.shape == (2, 2, 256, 256)
    assert out.min().item() >= -1.0 and out.max().item() <= 1.0
    out.mean().backward()


def test_patchgan_discriminator_and_gan_loss() -> None:
    cfg = {"model": {"variant": "unet_cgan", "base_channels": 16}}
    gen = build_generator(cfg)
    disc = build_discriminator(cfg)
    gan_loss = GANLoss("bce")

    l_in = torch.randn(2, 1, 256, 256)
    ab_gt = torch.randn(2, 2, 256, 256).tanh()
    ab_fake = gen(l_in)

    logits_real = disc(l_in, ab_gt)
    logits_fake = disc(l_in, ab_fake.detach())
    assert logits_real.ndim == 4 and logits_real.shape[1] == 1
    assert logits_real.shape == logits_fake.shape

    loss_d = 0.5 * (gan_loss(logits_real, True) + gan_loss(logits_fake, False))
    loss_d.backward()


def test_perceptual_loss_gradient_flow() -> None:
    loss_fn = VGG16PerceptualLoss(pretrained=False)
    l_clean = torch.zeros(2, 1, 64, 64)
    ab_pred = torch.zeros(2, 2, 64, 64, requires_grad=True)
    ab_gt = torch.full((2, 2, 64, 64), 0.25)

    loss = loss_fn(l_clean, ab_pred, ab_gt)
    assert torch.isfinite(loss)
    loss.backward()
    assert ab_pred.grad is not None
    assert torch.isfinite(ab_pred.grad).all()


def test_rank_model_metrics_prefers_strong_perceptual_and_fidelity() -> None:
    rows = [
        {"model": "Baseline_L2", "psnr": 23.0, "ssim": 0.85, "delta_e2000": 8.0, "lpips": 0.30, "fid": 95.0},
        {"model": "UNet_cGAN", "psnr": 22.8, "ssim": 0.86, "delta_e2000": 7.5, "lpips": 0.16, "fid": 45.0},
    ]
    ranked = rank_model_metrics(rows)
    assert ranked[0]["model"] == "UNet_cGAN"


def test_export_inference_checkpoint_fp16_loads_cleanly(tmp_path) -> None:
    cfg = {"model": {"variant": "baseline_unet", "base_channels": 8}}
    gen = build_generator(cfg)
    raw_ckpt = tmp_path / "raw.pth"
    slim_ckpt = tmp_path / "slim.pth"
    torch.save(
        {
            "epoch": 5,
            "config": cfg,
            "generator_state_dict": gen.state_dict(),
            "opt_g_state_dict": {"dummy": torch.zeros(1000)},
        },
        raw_ckpt,
    )
    raw_mb, slim_mb = export_inference_checkpoint(raw_ckpt, slim_ckpt, fp16=True)
    assert slim_mb <= raw_mb
    loaded, payload = load_generator_from_checkpoint(slim_ckpt, device="cpu")
    assert payload["epoch"] == 5
    out = loaded(torch.zeros(1, 1, 64, 64))
    assert out.shape == (1, 2, 64, 64)
