"""End-to-end offline smoke test covering data -> train -> eval -> inference."""

from pathlib import Path

from PIL import Image

from src.data.create_smoke_data import create_smoke_dataset
from src.evaluate import evaluate_paired_checkpoints, evaluate_unpaired_heritage
from src.infer import colorize_pil_image
from src.models import load_generator_from_checkpoint
from src.train import train
from src.utils.config import load_config

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
    smoke_dir = tmp_path / "smoke_data"
    manifest = create_smoke_dataset(output_dir=smoke_dir, num_images=12, image_size=64)
    assert manifest.exists()

    # 1. Train Baseline U-Net (L1) for 1 epoch on tiny 64x64 synthetic images
    cfg = load_config(
        config_path=ROOT_DIR / "configs/exp1_baseline_l1.yaml",
        default_path=ROOT_DIR / "configs/default.yaml",
        overrides=[
            f"data.manifest_path={manifest.as_posix()}",
            "data.image_size=64",
            "data.num_workers=0",
            "model.base_channels=8",
            "training.epochs=1",
            "training.batch_size=4",
            "training.amp=false",
            f"training.checkpoint_dir={(tmp_path / 'ckpt_l1').as_posix()}",
            f"training.output_dir={(tmp_path / 'out_l1').as_posix()}",
        ],
    )
    best_ckpt = train(cfg, no_pretrained_vgg=True)
    assert best_ckpt.exists()

    # 2. Train ResNet34-UNet (L1 + Perceptual) for 1 epoch
    cfg_res = load_config(
        config_path=ROOT_DIR / "configs/exp2_resnet34_perceptual.yaml",
        default_path=ROOT_DIR / "configs/default.yaml",
        overrides=[
            f"data.manifest_path={manifest.as_posix()}",
            "data.image_size=64",
            "data.num_workers=0",
            "model.pretrained_encoder=false",
            "training.epochs=1",
            "training.batch_size=4",
            "training.amp=false",
            f"training.checkpoint_dir={(tmp_path / 'ckpt_res').as_posix()}",
            f"training.output_dir={(tmp_path / 'out_res').as_posix()}",
        ],
    )
    res_ckpt = train(cfg_res, no_pretrained_vgg=True)
    assert res_ckpt.exists()

    # 3. Train U-Net cGAN for 1 epoch
    cfg_gan = load_config(
        config_path=ROOT_DIR / "configs/exp3_unet_cgan.yaml",
        default_path=ROOT_DIR / "configs/default.yaml",
        overrides=[
            f"data.manifest_path={manifest.as_posix()}",
            "data.image_size=64",
            "data.num_workers=0",
            "model.base_channels=8",
            "model.pretrained_encoder=false",
            "training.epochs=1",
            "training.batch_size=4",
            "training.lambda_perceptual=0.0",
            "training.amp=false",
            f"training.checkpoint_dir={(tmp_path / 'ckpt_gan').as_posix()}",
            f"training.output_dir={(tmp_path / 'out_gan').as_posix()}",
        ],
    )
    gan_ckpt = train(cfg_gan, no_pretrained_vgg=True)
    assert gan_ckpt.exists()

    # 4. Paired + unpaired evaluation
    eval_dir = tmp_path / "eval"
    metrics = evaluate_paired_checkpoints(
        ckpt_specs=[("Baseline_L1", best_ckpt), ("ResNet34", res_ckpt), ("UNet_cGAN", gan_ckpt)],
        manifest_path=manifest,
        split="test",
        image_size=64,
        batch_size=4,
        compute_lpips=False,
        compute_fid=False,
        output_dir=eval_dir,
        num_vis_samples=2,
    )
    assert len(metrics) == 3
    assert (eval_dir / "comparison_metrics.csv").exists()
    assert (eval_dir / "paired_test_comparison.png").exists()

    unpaired_grid = evaluate_unpaired_heritage(
        ckpt_specs=[("Baseline_L1", best_ckpt), ("ResNet34", res_ckpt), ("UNet_cGAN", gan_ckpt)],
        unpaired_dir=smoke_dir / "unpaired",
        image_size=64,
        output_dir=eval_dir,
    )
    assert unpaired_grid is not None and unpaired_grid.exists()

    # 4. Inference helper
    model, _ = load_generator_from_checkpoint(best_ckpt, device="cpu")
    sample_img = Image.open(smoke_dir / "unpaired" / "archive_bw_000.png")
    out_pil, dt = colorize_pil_image(model, sample_img, image_size=64)
    assert out_pil.size == sample_img.size
    assert dt >= 0.0
