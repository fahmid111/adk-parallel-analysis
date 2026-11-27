from pathlib import Path

import numpy as np
import pytest

from adk_analysis.config import load_config, selected_frame_indices


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_default_configuration_resolves_dataset_paths() -> None:
    config = load_config(PROJECT_ROOT / "config/default.yaml")
    assert Path(config["dataset"]["topology"]).is_absolute()
    assert Path(config["dataset"]["trajectory"]).is_absolute()
    assert config["dataset"]["frame_interval_ns"] == pytest.approx(0.240)


def test_selected_frame_indices_preserve_original_ids() -> None:
    analysis = {"start": 2, "stop": 12, "stride": 3}
    assert np.array_equal(selected_frame_indices(20, analysis), [2, 5, 8, 11])
    assert np.array_equal(selected_frame_indices(20, analysis, max_frames=2), [2, 5])


def test_empty_frame_selection_fails() -> None:
    with pytest.raises(ValueError, match="empty"):
        selected_frame_indices(5, {"start": 5, "stop": None, "stride": 1})
