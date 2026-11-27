from pathlib import Path

import pytest

from adk_analysis.config import load_config
from adk_analysis.dataset import inspect_universe, open_universe


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_real_dataset_metadata_and_selections() -> None:
    config = load_config(PROJECT_ROOT / "config/default.yaml")
    report = inspect_universe(open_universe(config), config)
    assert report["frames"] == 4187
    assert report["atoms"] == 3341
    assert report["residues"] == 214
    assert report["selection_sizes"] == {
        "protein": 3341,
        "alpha_carbon": 214,
        "nmp": 30,
        "lid": 38,
        "core": 146,
    }
    assert report["expected_values_match"] is True
