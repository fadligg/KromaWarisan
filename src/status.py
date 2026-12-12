"""Project status & handover checker for sequential KromaWarisan execution.

Run anytime (locally or on Google Colab) with:
    python -m src.status
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

EXPERIMENTS = [
    ("exp1_baseline_l1", "Model 1: Baseline U-Net (L1)", "configs/exp1_baseline_l1.yaml"),
    ("exp1_baseline_l2", "Ablation: Baseline U-Net (L2)", "configs/exp1_baseline_l2.yaml"),
    ("exp2_resnet34_perceptual", "Model 2: ResNet34-UNet (+ Perceptual)", "configs/exp2_resnet34_perceptual.yaml"),
    ("exp3_unet_cgan", "Model 3: U-Net cGAN (PatchGAN 70x70)", "configs/exp3_unet_cgan.yaml"),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def inspect_project_status(root_dir: Path | None = None) -> dict[str, Any]:
    """Inspect dataset, experiments, evaluation artifacts, and recommend next step."""
    root = Path(root_dir) if root_dir is not None else Path.cwd()

    # 1. Dataset status
    manifest_path = root / "data" / "processed" / "manifest.csv"
    split_counts: dict[str, int] = {}
    num_classes = 0
    if manifest_path.exists():
        classes_seen: set[str] = set()
        counts: Counter[str] = Counter()
        with manifest_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                counts[row.get("split", "unknown")] += 1
                classes_seen.add(row.get("class_name", "unknown"))
        split_counts = dict(counts)
        num_classes = len(classes_seen)

    unpaired_dir = root / "data" / "unpaired_heritage"
    unpaired_count = (
        sum(1 for p in unpaired_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if unpaired_dir.exists()
        else 0
    )

    samples_dir = root / "assets" / "samples"
    samples_count = (
        sum(1 for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if samples_dir.exists()
        else 0
    )

    # 2. Experiments status
    exp_statuses: list[dict[str, Any]] = []
    for exp_id, title, cfg_rel in EXPERIMENTS:
        ckpt_dir = root / "checkpoints" / exp_id
        out_dir = root / "outputs" / exp_id
        best_pth = ckpt_dir / "model_best.pth"
        last_pth = ckpt_dir / "model_last.pth"
        hist_json = out_dir / "history.json"
        curves_png = out_dir / "training_curves.png"

        last_epoch = 0
        best_mae = None
        best_psnr = None
        best_ssim = None
        if hist_json.exists():
            try:
                hist = json.loads(hist_json.read_text(encoding="utf-8"))
                if hist:
                    last_epoch = int(hist[-1].get("epoch", 0))
                    best_row = min(hist, key=lambda r: float(r.get("val_mae_ab", 1e9)))
                    best_mae = best_row.get("val_mae_ab")
                    best_psnr = best_row.get("val_psnr")
                    best_ssim = best_row.get("val_ssim")
            except (json.JSONDecodeError, ValueError):
                pass

        exp_statuses.append(
            {
                "id": exp_id,
                "title": title,
                "config": cfg_rel,
                "has_best": best_pth.exists(),
                "has_last": last_pth.exists(),
                "has_curves": curves_png.exists(),
                "last_epoch": last_epoch,
                "best_mae_ab": best_mae,
                "best_psnr": best_psnr,
                "best_ssim": best_ssim,
            }
        )

    # 3. Evaluation status
    eval_dir = root / "outputs" / "evaluation"
    eval_csv = eval_dir / "comparison_metrics.csv"
    eval_paired = eval_dir / "paired_test_comparison.png"
    eval_unpaired = eval_dir / "unpaired_heritage_comparison.png"

    # 4. Determine sequential next step
    if not manifest_path.exists():
        next_step = "Tahap 1 — Kurasi dataset Places365: python -m src.data.prepare_places365 --download --raw-dir /content/places_raw"
    else:
        pending_exp = next((e for e in exp_statuses if not e["has_best"]), None)
        if pending_exp is not None:
            if pending_exp["has_last"]:
                next_step = (
                    f"Lanjutkan training {pending_exp['id']}: "
                    f"python -m src.train --config {pending_exp['config']} "
                    f"--resume checkpoints/{pending_exp['id']}/model_last.pth"
                )
            else:
                next_step = f"Jalankan training {pending_exp['id']}: python -m src.train --config {pending_exp['config']}"
        elif not eval_csv.exists():
            next_step = (
                "Tahap 4 — Evaluasi semua model: python -m src.evaluate --checkpoints "
                + " ".join(f"{e['id']}=checkpoints/{e['id']}/model_best.pth" for e in exp_statuses)
            )
        else:
            next_step = "Tahap 5 — Semua model & evaluasi siap! Jalankan/deploy demo Streamlit: streamlit run app.py"

    return {
        "dataset": {
            "manifest_exists": manifest_path.exists(),
            "split_counts": split_counts,
            "total_paired": sum(split_counts.values()),
            "num_classes": num_classes,
            "unpaired_heritage_count": unpaired_count,
            "app_samples_count": samples_count,
            "preview_exists": (root / "outputs" / "data_preview.png").exists(),
        },
        "experiments": exp_statuses,
        "evaluation": {
            "metrics_csv_exists": eval_csv.exists(),
            "paired_grid_exists": eval_paired.exists(),
            "unpaired_grid_exists": eval_unpaired.exists(),
        },
        "next_step": next_step,
    }


def format_status_report(status: dict[str, Any]) -> str:
    """Format status dict into a human-readable terminal report."""
    ds = status["dataset"]
    lines: list[str] = [
        "=== STATUS PROYEK KROMAWARISAN ===",
        "",
        "[1] Dataset & Arsip Uji",
        f"  - Manifest Places365 : {'ADA' if ds['manifest_exists'] else 'BELUM ADA'}"
        + (
            f" ({ds['total_paired']} gambar, {ds['num_classes']} kelas | "
            f"train={ds['split_counts'].get('train', 0)}, "
            f"val={ds['split_counts'].get('val', 0)}, "
            f"test={ds['split_counts'].get('test', 0)})"
            if ds["manifest_exists"]
            else ""
        ),
        f"  - Preview Dataset    : {'ADA (outputs/data_preview.png)' if ds['preview_exists'] else 'BELUM ADA'}",
        f"  - Foto Sejarah Asli  : {ds['unpaired_heritage_count']} file di data/unpaired_heritage/",
        f"  - Sample Demo App    : {ds['app_samples_count']} file di assets/samples/",
        "",
        "[2] Progress Training Sekuensial",
    ]

    for exp in status["experiments"]:
        if exp["has_best"]:
            badge = "[SELESAI]"
        elif exp["has_last"]:
            badge = "[PROSES/RESUME]"
        else:
            badge = "[BELUM]"

        metrics_txt = ""
        if exp["best_psnr"] is not None:
            metrics_txt = (
                f" | epoch={exp['last_epoch']} | "
                f"PSNR={exp['best_psnr']:.2f}dB, SSIM={exp['best_ssim']:.4f}, MAE_ab={exp['best_mae_ab']:.2f}"
            )
        lines.append(f"  - {badge:16s} {exp['title']} ({exp['id']}){metrics_txt}")

    ev = status["evaluation"]
    lines.extend(
        [
            "",
            "[3] Evaluasi Komparatif & Demo",
            f"  - Tabel Metrik (CSV) : {'ADA' if ev['metrics_csv_exists'] else 'BELUM ADA'}",
            f"  - Grid Paired Test   : {'ADA' if ev['paired_grid_exists'] else 'BELUM ADA'}",
            f"  - Grid Arsip Nyata   : {'ADA' if ev['unpaired_grid_exists'] else 'BELUM ADA'}",
            "",
            "[4] Rekomendasi Langkah Selanjutnya",
            f"  -> {status['next_step']}",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show current KromaWarisan pipeline status.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    report = inspect_project_status(args.root)
    print(format_status_report(report))
