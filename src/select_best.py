"""Compare all trained KromaWarisan models and rank candidates for best model selection.

Run on Google Colab (or locally with PyTorch):
    python -m src.select_best
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import torch

from src.evaluate import evaluate_paired_checkpoints, evaluate_unpaired_heritage
from src.models import load_generator_from_checkpoint

CANDIDATE_MODELS = [
    ("Baseline_L2", Path("checkpoints/exp1_baseline_l2/model_best.pth"), Path("outputs/exp1_baseline_l2/history.json")),
    ("Baseline_L1", Path("checkpoints/exp1_baseline_l1/model_best.pth"), Path("outputs/exp1_baseline_l1/history.json")),
    ("ResNet34_Perceptual", Path("checkpoints/exp2_resnet34_perceptual/model_best.pth"), Path("outputs/exp2_resnet34_perceptual/history.json")),
    ("UNet_cGAN", Path("checkpoints/exp3_unet_cgan/model_best.pth"), Path("outputs/exp3_unet_cgan/history.json")),
]


def _min_max_score(values: list[float], higher_is_better: bool) -> list[float]:
    if not values:
        return []
    vmin, vmax = min(values), max(values)
    if abs(vmax - vmin) < 1e-12:
        return [1.0 for _ in values]
    if higher_is_better:
        return [(v - vmin) / (vmax - vmin) for v in values]
    return [(vmax - v) / (vmax - vmin) for v in values]


def rank_model_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank evaluated model rows by Fidelity, Perceptual quality, and Composite score."""
    if not rows:
        return []

    scored = [dict(r) for r in rows]
    psnr_s = _min_max_score([float(r["psnr"]) for r in scored], higher_is_better=True)
    ssim_s = _min_max_score([float(r["ssim"]) for r in scored], higher_is_better=True)
    de_s = _min_max_score([float(r["delta_e2000"]) for r in scored], higher_is_better=False)

    has_lpips = all("lpips" in r and r["lpips"] is not None for r in scored)
    has_fid = all("fid" in r and r["fid"] is not None for r in scored)
    lpips_s = _min_max_score([float(r["lpips"]) for r in scored], higher_is_better=False) if has_lpips else [0.5] * len(scored)
    fid_s = _min_max_score([float(r["fid"]) for r in scored], higher_is_better=False) if has_fid else [0.5] * len(scored)

    for i, r in enumerate(scored):
        fidelity = (psnr_s[i] + ssim_s[i] + de_s[i]) / 3.0
        if has_lpips and has_fid:
            perceptual = (lpips_s[i] + fid_s[i]) / 2.0
            composite = 0.45 * fidelity + 0.55 * perceptual
        elif has_lpips:
            perceptual = lpips_s[i]
            composite = 0.50 * fidelity + 0.50 * perceptual
        else:
            perceptual = fidelity
            composite = fidelity

        r["fidelity_score"] = round(fidelity, 4)
        r["perceptual_score"] = round(perceptual, 4)
        r["composite_score"] = round(composite, 4)

    scored.sort(key=lambda r: float(r["composite_score"]), reverse=True)
    return scored


@torch.no_grad()
def _profile_checkpoint(ckpt_path: Path, device: torch.device, image_size: int = 256) -> dict[str, Any]:
    """Measure checkpoint file size, parameter count, inference latency, and chroma strength."""
    model, payload = load_generator_from_checkpoint(ckpt_path, device=device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    dummy_l = torch.zeros(1, 1, image_size, image_size, device=device)
    for _ in range(2):
        _ = model(dummy_l)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        _ = model(dummy_l)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    return {
        "epoch": payload.get("epoch", "?"),
        "ckpt_size_mb": round(size_mb, 2),
        "params_m": round(params_m, 2),
        "latency_ms": round(latency_ms, 2),
    }


def run_selection(
    manifest_path: Path = Path("data/processed/manifest.csv"),
    unpaired_dir: Path = Path("data/unpaired_heritage"),
    output_dir: Path = Path("outputs/evaluation"),
    recompute: bool = False,
    batch_size: int = 16,
    image_size: int = 256,
) -> list[dict[str, Any]]:
    """Evaluate available checkpoints, rank them, and print a copy-ready summary."""
    available = [(lbl, ckpt, hist) for lbl, ckpt, hist in CANDIDATE_MODELS if ckpt.exists()]
    if not available:
        raise FileNotFoundError(
            "Belum ada file model_best.pth ditemukan di checkpoints/*. Jalankan training terlebih dahulu."
        )

    csv_path = output_dir / "comparison_metrics.csv"
    ckpt_specs = [(lbl, ckpt) for lbl, ckpt, _ in available]

    if recompute or not csv_path.exists():
        rows = evaluate_paired_checkpoints(
            ckpt_specs=ckpt_specs,
            manifest_path=manifest_path,
            split="test",
            image_size=image_size,
            batch_size=batch_size,
            compute_lpips=True,
            compute_fid=True,
            output_dir=output_dir,
        )
        evaluate_unpaired_heritage(
            ckpt_specs=ckpt_specs,
            unpaired_dir=unpaired_dir,
            image_size=image_size,
            output_dir=output_dir,
        )
    else:
        with csv_path.open("r", encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))
        rows = []
        for r in raw_rows:
            parsed: dict[str, Any] = dict(r)
            for k in ("psnr", "ssim", "mae_ab", "mae_ab_norm", "delta_e76", "delta_e2000", "lpips", "fid"):
                if k in parsed and parsed[k] not in ("", None):
                    parsed[k] = float(parsed[k])
            if "num_images" in parsed and parsed["num_images"] not in ("", None):
                parsed["num_images"] = int(float(parsed["num_images"]))
            rows.append(parsed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile_map = {lbl: _profile_checkpoint(ckpt, device=device, image_size=image_size) for lbl, ckpt, _ in available}
    hist_map: dict[str, dict[str, Any]] = {}
    for lbl, _, hist_path in available:
        if hist_path.exists():
            try:
                hist = json.loads(hist_path.read_text(encoding="utf-8"))
                if hist:
                    best_val = min(hist, key=lambda h: float(h.get("val_mae_ab", 1e9)))
                    hist_map[lbl] = {
                        "trained_epochs": hist[-1].get("epoch"),
                        "best_val_epoch": best_val.get("epoch"),
                    }
            except (json.JSONDecodeError, ValueError):
                pass

    for r in rows:
        lbl = r["model"]
        r.update(profile_map.get(lbl, {}))
        r.update(hist_map.get(lbl, {}))

    ranked = rank_model_metrics(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "model_selection_summary.json"
    summary_json.write_text(json.dumps(ranked, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("RINGKASAN PERBANDINGAN MODEL KROMAWARISAN (COPY BLOK INI KE CHAT)")
    print("=" * 68)
    for idx, r in enumerate(ranked, start=1):
        lp_txt = f"{r['lpips']:.4f}" if isinstance(r.get("lpips"), float) else "N/A"
        fid_txt = f"{r['fid']:.2f}" if isinstance(r.get("fid"), float) else "N/A"
        print(
            f"#{idx} {r['model']} (epoch={r.get('epoch', '?')}, {r.get('ckpt_size_mb', '?')} MB, "
            f"{r.get('latency_ms', '?')} ms/img)\n"
            f"   Fidelity   : PSNR={r['psnr']:.2f} dB | SSIM={r['ssim']:.4f} | "
            f"MAE_ab={r['mae_ab']:.2f} | dE2000={r['delta_e2000']:.2f}\n"
            f"   Perceptual : LPIPS={lp_txt} | FID={fid_txt} | Score={r['composite_score']:.4f} "
            f"(fid={r['fidelity_score']:.3f}, perc={r['perceptual_score']:.3f})"
        )
    print("=" * 68)
    print(f"Rekomendasi sementara (Composite Score tertinggi): {ranked[0]['model']}")
    print("Catatan: Cek juga visual paired_test_comparison.png & unpaired_heritage_comparison.png untuk color bleeding.")
    return ranked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare trained KromaWarisan models and rank best candidate.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--unpaired-dir", type=Path, default=Path("data/unpaired_heritage"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--recompute", action="store_true", help="Force re-running test set evaluation.")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_selection(
        manifest_path=args.manifest,
        unpaired_dir=args.unpaired_dir,
        output_dir=args.output_dir,
        recompute=args.recompute,
        batch_size=args.batch_size,
    )
