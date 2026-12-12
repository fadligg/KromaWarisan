"""Unified training script for all 3 KromaWarisan U-Net architectures.

Supports:
    - Exp-1: Baseline U-Net with L1 or L2 regression loss
    - Exp-2: Pretrained ResNet34-UNet with L1 + VGG16 Perceptual loss
    - Exp-3: Conditional GAN (U-Net Generator + 70x70 PatchGAN Discriminator)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import ColorizationDataset
from src.losses.gan_loss import GANLoss
from src.losses.perceptual import VGG16PerceptualLoss
from src.metrics.evaluate_metrics import ColorizationMetrics
from src.models import build_discriminator, build_generator
from src.utils.color import lab_tensors_to_rgb_np
from src.utils.config import load_config
from src.utils.seed import set_seed


def _build_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    data_cfg = cfg["data"]
    aug_cfg = data_cfg.get("augment", {})
    train_cfg = cfg["training"]

    train_ds = ColorizationDataset(
        manifest_path=data_cfg["manifest_path"],
        split="train",
        image_size=int(data_cfg.get("image_size", 256)),
        horizontal_flip=bool(aug_cfg.get("horizontal_flip", True)),
        random_crop=bool(aug_cfg.get("random_crop", True)),
        crop_scale_min=float(aug_cfg.get("crop_scale_min", 0.85)),
        domain_gap_aug=bool(aug_cfg.get("domain_gap_aug", True)),
        contrast_jitter=float(aug_cfg.get("contrast_jitter", 0.15)),
        grain_std=float(aug_cfg.get("grain_std", 0.03)),
    )
    val_ds = ColorizationDataset(
        manifest_path=data_cfg["manifest_path"],
        split="val",
        image_size=int(data_cfg.get("image_size", 256)),
        domain_gap_aug=False,
    )

    use_pin = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()
    num_workers = int(data_cfg.get("num_workers", 2))
    batch_size = int(train_cfg.get("batch_size", 16))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        drop_last=len(train_ds) > batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    return train_loader, val_loader


def _save_visual_samples(
    generator: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    out_path: Path,
    max_samples: int = 6,
) -> None:
    generator.eval()
    batch = next(iter(val_loader))
    l_in = batch["L"][:max_samples].to(device)
    l_clean = batch["L_clean"][:max_samples]
    ab_gt = batch["ab"][:max_samples]

    with torch.no_grad():
        ab_pred = generator(l_in).cpu()

    zero_ab = torch.zeros_like(ab_gt)
    gray_rgb = lab_tensors_to_rgb_np(l_clean, zero_ab)
    pred_rgb = lab_tensors_to_rgb_np(l_clean, ab_pred)
    gt_rgb = lab_tensors_to_rgb_np(l_clean, ab_gt)

    n = len(l_clean)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Grayscale (L)", "Predicted RGB", "Ground Truth RGB"]
    for row in range(n):
        imgs = [gray_rgb[row], pred_rgb[row], gt_rgb[row]]
        for col in range(3):
            axes[row, col].imshow(imgs[col])
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=11)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def _validate_epoch(
    generator: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    loss_type: str,
    l1_fn: nn.Module,
    l2_fn: nn.Module,
    perceptual_fn: VGG16PerceptualLoss | None,
    lambda_l1: float,
    lambda_perceptual: float,
) -> dict[str, float]:
    generator.eval()
    metrics = ColorizationMetrics(device=device, compute_lpips=False, compute_fid=False)
    val_losses: list[float] = []

    for batch in val_loader:
        l_in = batch["L"].to(device)
        l_clean = batch["L_clean"].to(device)
        ab_gt = batch["ab"].to(device)
        ab_pred = generator(l_in)

        if loss_type == "l2":
            loss = l2_fn(ab_pred, ab_gt)
        elif loss_type == "l1_perceptual" and perceptual_fn is not None:
            loss = lambda_l1 * l1_fn(ab_pred, ab_gt) + lambda_perceptual * perceptual_fn(
                l_clean, ab_pred, ab_gt
            )
        else:
            loss = l1_fn(ab_pred, ab_gt)

        val_losses.append(float(loss.item()))
        metrics.update(l_clean, ab_pred, ab_gt)

    summary = metrics.compute()
    summary["val_loss"] = float(np.mean(val_losses))
    return summary


def train(cfg: dict[str, Any], resume_path: Path | None = None, no_pretrained_vgg: bool = False) -> Path:
    """Run full training loop and return path to best saved generator checkpoint."""
    seed = int(cfg.get("project", {}).get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_cfg = cfg["training"]
    loss_type = str(train_cfg.get("loss_type", "l1")).lower()
    variant = str(cfg["model"].get("variant", "baseline_unet")).lower()
    is_gan = variant == "unet_cgan" or loss_type == "cgan_l1"

    ckpt_dir = Path(train_cfg.get("checkpoint_dir", "checkpoints"))
    out_dir = Path(train_cfg.get("output_dir", "outputs"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = _build_dataloaders(cfg)
    generator = build_generator(cfg).to(device)
    discriminator = build_discriminator(cfg).to(device) if is_gan else None

    lr = float(train_cfg.get("lr", 2e-4))
    beta1 = float(train_cfg.get("beta1", 0.5))
    beta2 = float(train_cfg.get("beta2", 0.999))
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(beta1, beta2))
    opt_d = (
        torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(beta1, beta2))
        if discriminator is not None
        else None
    )

    l1_fn = nn.L1Loss()
    l2_fn = nn.MSELoss()
    lambda_l1 = float(train_cfg.get("lambda_l1", 100.0 if is_gan else 1.0))
    lambda_perceptual = float(train_cfg.get("lambda_perceptual", 0.1))

    use_perceptual = loss_type == "l1_perceptual" or (is_gan and lambda_perceptual > 0)
    perceptual_fn = (
        VGG16PerceptualLoss(pretrained=not no_pretrained_vgg).to(device)
        if use_perceptual
        else None
    )
    gan_fn = GANLoss(gan_mode=str(train_cfg.get("gan_mode", "bce"))).to(device) if is_gan else None

    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp) if is_gan else None
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    start_epoch = 1
    best_score = float("inf")  # Track lowest validation mae_ab (consistent across L1/L2/Perceptual/cGAN)
    history: list[dict[str, Any]] = []

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        generator.load_state_dict(ckpt["generator_state_dict"])
        opt_g.load_state_dict(ckpt["opt_g_state_dict"])
        if is_gan and discriminator is not None and "discriminator_state_dict" in ckpt:
            discriminator.load_state_dict(ckpt["discriminator_state_dict"])
            if opt_d is not None and "opt_d_state_dict" in ckpt:
                opt_d.load_state_dict(ckpt["opt_d_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", best_score))
        prev_hist = out_dir / "history.json"
        if prev_hist.exists():
            with prev_hist.open("r", encoding="utf-8") as f:
                history = [r for r in json.load(f) if int(r.get("epoch", 0)) < start_epoch]
        print(f"Resumed training from {resume_path} at epoch {start_epoch}")

    epochs = int(train_cfg.get("epochs", 40))
    save_every = int(train_cfg.get("save_every", 5))
    sample_every = int(train_cfg.get("sample_every", 1))
    num_vis = int(train_cfg.get("num_vis_samples", 6))
    best_ckpt_path = ckpt_dir / "model_best.pth"
    last_ckpt_path = ckpt_dir / "model_last.pth"

    print(
        f"Starting training | exp={cfg.get('experiment_name', variant)} | "
        f"variant={variant} | loss={loss_type} | device={device} | epochs={epochs}"
    )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        generator.train()
        if discriminator is not None:
            discriminator.train()

        g_losses: list[float] = []
        d_losses: list[float] = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            l_in = batch["L"].to(device, non_blocking=True)
            l_clean = batch["L_clean"].to(device, non_blocking=True)
            ab_gt = batch["ab"].to(device, non_blocking=True)

            if is_gan and discriminator is not None and opt_d is not None and gan_fn is not None and scaler_d is not None:
                # 1. Update Discriminator: maximize log(D(L, ab_gt)) + log(1 - D(L, ab_fake))
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    ab_fake = generator(l_in)
                    pred_real = discriminator(l_in, ab_gt)
                    pred_fake = discriminator(l_in, ab_fake.detach())
                    loss_d_real = gan_fn(pred_real, target_is_real=True)
                    loss_d_fake = gan_fn(pred_fake, target_is_real=False)
                    loss_d = 0.5 * (loss_d_real + loss_d_fake)

                scaler_d.scale(loss_d).backward()
                if grad_clip > 0:
                    scaler_d.unscale_(opt_d)
                    nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                scaler_d.step(opt_d)
                scaler_d.update()
                d_losses.append(float(loss_d.item()))

                # 2. Update Generator: cGAN + lambda_l1 * L1 (+ optional perceptual)
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    ab_fake = generator(l_in)
                    pred_fake_for_g = discriminator(l_in, ab_fake)
                    loss_g_adv = gan_fn(pred_fake_for_g, target_is_real=True)
                    loss_g_l1 = l1_fn(ab_fake, ab_gt) * lambda_l1
                    loss_g = loss_g_adv + loss_g_l1
                    if perceptual_fn is not None and lambda_perceptual > 0:
                        loss_g = loss_g + lambda_perceptual * perceptual_fn(l_clean, ab_fake, ab_gt)

                scaler_g.scale(loss_g).backward()
                if grad_clip > 0:
                    scaler_g.unscale_(opt_g)
                    nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                scaler_g.step(opt_g)
                scaler_g.update()
                g_losses.append(float(loss_g.item()))
                pbar.set_postfix(g=f"{loss_g.item():.3f}", d=f"{loss_d.item():.3f}")
            else:
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    ab_pred = generator(l_in)
                    if loss_type == "l2":
                        loss_g = l2_fn(ab_pred, ab_gt)
                    elif loss_type == "l1_perceptual" and perceptual_fn is not None:
                        loss_g = lambda_l1 * l1_fn(ab_pred, ab_gt) + lambda_perceptual * perceptual_fn(
                            l_clean, ab_pred, ab_gt
                        )
                    else:
                        loss_g = l1_fn(ab_pred, ab_gt)

                scaler_g.scale(loss_g).backward()
                if grad_clip > 0:
                    scaler_g.unscale_(opt_g)
                    nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                scaler_g.step(opt_g)
                scaler_g.update()
                g_losses.append(float(loss_g.item()))
                pbar.set_postfix(loss=f"{loss_g.item():.4f}")

        val_metrics = _validate_epoch(
            generator=generator,
            val_loader=val_loader,
            device=device,
            loss_type=loss_type,
            l1_fn=l1_fn,
            l2_fn=l2_fn,
            perceptual_fn=perceptual_fn,
            lambda_l1=lambda_l1,
            lambda_perceptual=lambda_perceptual,
        )

        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_g_loss": float(np.mean(g_losses)),
            "train_d_loss": float(np.mean(d_losses)) if d_losses else None,
            "val_loss": val_metrics["val_loss"],
            "val_psnr": val_metrics["psnr"],
            "val_ssim": val_metrics["ssim"],
            "val_mae_ab": val_metrics["mae_ab"],
            "val_delta_e76": val_metrics["delta_e76"],
            "epoch_sec": round(dt, 2),
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d}/{epochs} ({dt:.1f}s) | "
            f"train_G={row['train_g_loss']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | "
            f"PSNR={row['val_psnr']:.2f}dB | SSIM={row['val_ssim']:.4f} | "
            f"MAE_ab={row['val_mae_ab']:.2f}"
        )

        # Save checkpoints
        payload: dict[str, Any] = {
            "epoch": epoch,
            "config": cfg,
            "generator_state_dict": generator.state_dict(),
            "opt_g_state_dict": opt_g.state_dict(),
            "val_metrics": val_metrics,
            "best_score": best_score,
        }
        if discriminator is not None and opt_d is not None:
            payload["discriminator_state_dict"] = discriminator.state_dict()
            payload["opt_d_state_dict"] = opt_d.state_dict()

        torch.save(payload, last_ckpt_path)

        score = val_metrics["mae_ab"]
        if score < best_score:
            best_score = score
            payload["best_score"] = best_score
            torch.save(payload, best_ckpt_path)
            print(f"  -> New best checkpoint saved to {best_ckpt_path} (val_mae_ab={best_score:.3f})")

        if save_every > 0 and epoch % save_every == 0:
            torch.save(payload, ckpt_dir / f"epoch_{epoch:03d}.pth")

        if sample_every > 0 and (epoch % sample_every == 0 or epoch == epochs):
            _save_visual_samples(
                generator,
                val_loader,
                device,
                out_dir / "samples" / f"epoch_{epoch:03d}.png",
                max_samples=num_vis,
            )

    # Persist training history
    if history:
        hist_csv = out_dir / "history.csv"
        with hist_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
        with (out_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        _save_training_curves(history, out_dir / "training_curves.png")
    return best_ckpt_path


def _save_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    """Plot loss, PSNR, SSIM, and MAE_ab training curves for reports and PPT."""
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    axes[0, 0].plot(epochs, [row["train_g_loss"] for row in history], label="Train G Loss")
    axes[0, 0].plot(epochs, [row["val_loss"] for row in history], label="Val Loss")
    if history[0].get("train_d_loss") is not None:
        axes[0, 0].plot(epochs, [row["train_d_loss"] for row in history], label="Train D Loss", linestyle="--")
    axes[0, 0].set_title("Loss per Epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, [row["val_psnr"] for row in history], color="tab:green")
    axes[0, 1].set_title("Validation PSNR (dB, ↑)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs, [row["val_ssim"] for row in history], color="tab:purple")
    axes[1, 0].set_title("Validation SSIM (↑)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, [row["val_mae_ab"] for row in history], color="tab:orange")
    axes[1, 1].set_title("Validation MAE kanal ab (↓)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train KromaWarisan U-Net colorization model.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config path.")
    parser.add_argument("--default-config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume.")
    parser.add_argument("--no-pretrained-vgg", action="store_true", help="Skip downloading VGG16 weights (offline tests).")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Optional config overrides like training.epochs=5 data.manifest_path=data/smoke/manifest.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config, default_path=args.default_config, overrides=args.override)
    train(config, resume_path=args.resume, no_pretrained_vgg=args.no_pretrained_vgg)
