"""Lightweight unit tests for YAML config merging, CLI overrides, and notebook/manifest assets."""

import json
from pathlib import Path

from src.status import format_status_report, inspect_project_status
from src.utils.config import load_config

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_experiment_configs_merge_with_defaults() -> None:
    expected = {
        "exp1_baseline_l1.yaml": ("baseline_unet", "l1"),
        "exp1_baseline_l2.yaml": ("baseline_unet", "l2"),
        "exp2_resnet34_perceptual.yaml": ("resnet34_unet", "l1_perceptual"),
        "exp3_unet_cgan.yaml": ("unet_cgan", "cgan_l1"),
    }
    for filename, (variant, loss_type) in expected.items():
        cfg = load_config(
            config_path=ROOT_DIR / "configs" / filename,
            default_path=ROOT_DIR / "configs" / "default.yaml",
        )
        assert cfg["model"]["variant"] == variant
        assert cfg["training"]["loss_type"] == loss_type
        assert cfg["data"]["image_size"] == 256
        assert cfg["data"]["train_ratio"] == 0.80


def test_cli_overrides() -> None:
    cfg = load_config(
        config_path=ROOT_DIR / "configs" / "exp1_baseline_l1.yaml",
        default_path=ROOT_DIR / "configs" / "default.yaml",
        overrides=["training.epochs=3", "training.amp=false", "data.image_size=128"],
    )
    assert cfg["training"]["epochs"] == 3
    assert cfg["training"]["amp"] is False
    assert cfg["data"]["image_size"] == 128


def test_colab_notebook_is_valid_json() -> None:
    nb_path = ROOT_DIR / "notebooks" / "KromaWarisan_Colab_Pipeline.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 8


def test_heritage_classes_file_count() -> None:
    cls_file = ROOT_DIR / "configs" / "places365_heritage_classes.txt"
    classes = [
        line.strip()
        for line in cls_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert 30 <= len(classes) <= 50


def test_project_status_reports_next_step() -> None:
    status = inspect_project_status(ROOT_DIR)
    text = format_status_report(status)
    assert "STATUS PROYEK KROMAWARISAN" in text
    assert len(status["experiments"]) == 4
    assert status["next_step"]
