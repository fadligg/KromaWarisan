"""Evaluate trained KromaWarisan checkpoints on paired test split & unpaired archives."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ColorizationDataset, UnpairedGrayscaleDataset
from src.metrics.evaluate_metrics import ColorizationMetrics
from src.models import load_generator_from_checkpoint
from src.utils.color import lab_tensors_to_rgb_np


def _parse_checkpoint_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for item in specs:
        if "=" in item:
            label, path_str = item.split("=", 1)
            parsed.append((label.strip(), Path(path_str.strip())))
        else:
            p = Path(item.strip())
            parsed.append((p.parent.name or p.stem, p))
    return parsed


@torch.no_grad()
def evaluate_paired_checkpoints(
    ckpt_specs: list[tuple[str, Path]],
    manifest_path: Path,
    split: str = "test",
    image_size: int = 256,
    batch_size: int = 16,
    compute_lpips: bool = True,
    compute_fid: bool = True,
    output_dir: Path = Path("outputs/evaluation"),
    num_vis_samples: int = 6,
) -> list[dict[str, Any]]:
    """Run quantitative metrics and save multi-model side-by-side comparisons."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ColorizationDataset(
        manifest_path=manifest_path,
        split=split,
        image_size=image_size,
        domain_gap_aug=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    results: list[dict[str, Any]] = []
    vis_cache: dict[str, np.ndarray] = {}
    vis_l: torch.Tensor | None = None
    vis_ab_gt: torch.Tensor | None = None

    for label, ckpt_path in ckpt_specs:
        model, payload = load_generator_from_checkpoint(ckpt_path, device=device)
        metrics = ColorizationMetrics(
            device=device,
            compute_lpips=compute_lpips,
            compute_fid=compute_fid,
            pretrained_backbone=compute_fid,
        )

        for batch_idx, batch in enumerate(loader):
            l_in = batch["L"].to(device)
            l_clean = batch["L_clean"].to(device)
            ab_gt = batch["ab"].to(device)
            ab_pred = model(l_in)
            metrics.update(l_clean, ab_pred, ab_gt)

            if batch_idx == 0:
                if vis_l is None:
                    vis_l = batch["L_clean"][:num_vis_samples].cpu()
                    vis_ab_gt = batch["ab"][:num_vis_samples].cpu()
                vis_cache[label] = lab_tensors_to_rgb_np(
                    batch["L_clean"][:num_vis_samples].cpu(),
                    ab_pred[:num_vis_samples].cpu(),
                )

        row = {
            "model": label,
            "checkpoint": str(ckpt_path),
            "variant": payload.get("config", {}).get("model", {}).get("variant", "unknown"),
            **metrics.compute(),
        }
        results.append(row)
        print(
            f"[{label}] PSNR={row['psnr']:.2f} | SSIM={row['ssim']:.4f} | "
            f"MAE_ab={row['mae_ab']:.2f} | dE2000={row['delta_e2000']:.2f}"
            + (f" | LPIPS={row['lpips']:.4f}" if "lpips" in row else "")
            + (f" | FID={row['fid']:.2f}" if "fid" in row else "")
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if results:
        fieldnames = list(dict.fromkeys(k for r in results for k in r.keys()))
        with (output_dir / "comparison_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        with (output_dir / "comparison_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    if vis_l is not None and vis_ab_gt is not None and vis_cache:
        _save_multi_model_grid(
            vis_l=vis_l,
            vis_ab_gt=vis_ab_gt,
            model_preds=vis_cache,
            out_path=output_dir / f"paired_{split}_comparison.png",
        )

    return results


def _save_multi_model_grid(
    vis_l: torch.Tensor,
    vis_ab_gt: torch.Tensor | None,
    model_preds: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    gray_rgb = lab_tensors_to_rgb_np(vis_l, torch.zeros(vis_l.shape[0], 2, vis_l.shape[2], vis_l.shape[3]))
    columns: list[tuple[str, np.ndarray]] = [("Grayscale (L)", gray_rgb)]
    for label, rgb_arr in model_preds.items():
        columns.append((label, rgb_arr))
    if vis_ab_gt is not None:
        gt_rgb = lab_tensors_to_rgb_np(vis_l, vis_ab_gt)
        columns.append(("Ground Truth", gt_rgb))

    n_rows = vis_l.shape[0]
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r in range(n_rows):
        for c, (col_title, arr) in enumerate(columns):
            axes[r, c].imshow(arr[r])
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(col_title, fontsize=11)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


@torch.no_grad()
def evaluate_unpaired_heritage(
    ckpt_specs: list[tuple[str, Path]],
    unpaired_dir: Path,
    image_size: int = 256,
    output_dir: Path = Path("outputs/evaluation"),
    max_images: int = 8,
) -> Path | None:
    """Generate qualitative side-by-side comparison grid on real B&W heritage archives."""
    if not unpaired_dir.exists():
        print(f"Skipping unpaired evaluation: {unpaired_dir} does not exist.")
        return None
    ds = UnpairedGrayscaleDataset(unpaired_dir, image_size=image_size)
    if len(ds) == 0:
        print(f"Skipping unpaired evaluation: no images found in {unpaired_dir}.")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = min(max_images, len(ds))
    l_batch = torch.stack([ds[i]["L"] for i in range(n)], dim=0)

    model_preds: dict[str, np.ndarray] = {}
    for label, ckpt_path in ckpt_specs:
        model, _ = load_generator_from_checkpoint(ckpt_path, device=device)
        ab_pred = model(l_batch.to(device)).cpu()
        model_preds[label] = lab_tensors_to_rgb_np(l_batch, ab_pred)

    out_path = output_dir / "unpaired_heritage_comparison.png"
    _save_multi_model_grid(vis_l=l_batch, vis_ab_gt=None, model_preds=model_preds, out_path=out_path)
    print(f"Saved unpaired historical comparison grid to {out_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate KromaWarisan checkpoints.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="List of label=path/to/model_best.pth specs.",
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--unpaired-dir", type=Path, default=Path("data/unpaired_heritage"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--no-fid", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    specs = _parse_checkpoint_specs(args.checkpoints)
    evaluate_paired_checkpoints(
        ckpt_specs=specs,
        manifest_path=args.manifest,
        split=args.split,
        image_size=args.image_size,
        batch_size=args.batch_size,
        compute_lpips=not args.no_lpips,
        compute_fid=not args.no_fid,
        output_dir=args.output_dir,
    )
    evaluate_unpaired_heritage(
        ckpt_specs=specs,
        unpaired_dir=args.unpaired_dir,
        image_size=args.image_size,
        output_dir=args.output_dir,
    )
