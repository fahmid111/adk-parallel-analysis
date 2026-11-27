"""Configuration loading and frame-selection helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


class ConfigurationError(ValueError):
    """Raised when a project configuration is internally inconsistent."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and resolve dataset paths from the project root."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ConfigurationError("The YAML document must contain a mapping.")

    required_sections = {"dataset", "selections", "analysis", "benchmark"}
    missing = sorted(required_sections.difference(config))
    if missing:
        raise ConfigurationError(f"Missing configuration sections: {missing}")

    project_root = config_path.parent.parent
    dataset = config["dataset"]
    for key in ("topology", "trajectory"):
        if key not in dataset:
            raise ConfigurationError(f"dataset.{key} is required")
        candidate = Path(dataset[key]).expanduser()
        if not candidate.is_absolute():
            candidate = project_root / candidate
        dataset[key] = str(candidate.resolve())

    frame_interval = float(dataset.get("frame_interval_ns", 0.0))
    if frame_interval <= 0:
        raise ConfigurationError("dataset.frame_interval_ns must be positive")

    analysis = config["analysis"]
    start = int(analysis.get("start", 0))
    stride = int(analysis.get("stride", 1))
    stop = analysis.get("stop")
    if start < 0 or stride <= 0:
        raise ConfigurationError("analysis.start must be >= 0 and stride must be > 0")
    if stop is not None and int(stop) <= start:
        raise ConfigurationError("analysis.stop must be greater than analysis.start")
    for name in ("protein", "alpha_carbon", "nmp", "lid", "core"):
        if not config["selections"].get(name):
            raise ConfigurationError(f"selections.{name} is required")

    config["_meta"] = {
        "config_path": str(config_path),
        "project_root": str(project_root),
    }
    return config


def selected_frame_indices(
    n_frames: int,
    analysis: dict[str, Any],
    max_frames: int | None = None,
) -> np.ndarray:
    """Return original trajectory frame indices after start/stop/stride filtering."""
    if n_frames < 0:
        raise ValueError("n_frames must be nonnegative")
    start = int(analysis.get("start", 0))
    configured_stop = analysis.get("stop")
    stop = n_frames if configured_stop is None else min(int(configured_stop), n_frames)
    stride = int(analysis.get("stride", 1))
    frames = np.arange(start, stop, stride, dtype=np.int64)
    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        frames = frames[:max_frames]
    if frames.size == 0:
        raise ValueError("The configured frame selection is empty")
    return frames
