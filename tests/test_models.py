"""Unit tests for all 3 U-Net architectures, PatchGAN discriminator, and losses."""

import torch

from src.losses.gan_loss import GANLoss
from src.losses.perceptual import VGG16PerceptualLoss
from src.models import build_discriminator, build_generator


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
