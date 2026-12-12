"""YAML configuration loader with deep-merge and CLI dot-override support."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _parse_scalar(raw: str) -> Any:
    """Parse CLI override values using YAML typing rules."""
    return yaml.safe_load(raw)


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply `key.subkey=value` overrides onto a config dictionary."""
    if not overrides:
        return cfg
    updated = deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format: key.subkey=value")
        path_str, raw_val = item.split("=", 1)
        keys = [part.strip() for part in path_str.split(".") if part.strip()]
        if not keys:
            raise ValueError(f"Empty key in override '{item}'")
        cursor = updated
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_scalar(raw_val)
    return updated


def load_config(
    config_path: str | Path | None = None,
    default_path: str | Path = "configs/default.yaml",
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Load default config, merge experiment config, and apply CLI overrides."""
    default_file = Path(default_path)
    base_cfg: dict[str, Any] = {}
    if default_file.exists():
        with default_file.open("r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}

    if config_path is not None:
        exp_file = Path(config_path)
        if not exp_file.exists():
            raise FileNotFoundError(f"Config file not found: {exp_file}")
        with exp_file.open("r", encoding="utf-8") as f:
            exp_cfg = yaml.safe_load(f) or {}
        merged = deep_merge(base_cfg, exp_cfg)
    else:
        merged = base_cfg

    return apply_overrides(merged, overrides)
