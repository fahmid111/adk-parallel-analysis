import numpy as np
import pandas as pd
import pytest

from adk_analysis.benchmarking import (
    calculate_repetition_efficiency,
    summarize_repetition_efficiency,
)


def test_per_repetition_efficiency_and_average() -> None:
    rows = []
    for repetition, baseline in ((1, 10.0), (2, 12.0)):
        for workers, analysis in ((1, baseline), (2, baseline / 2), (4, baseline / 4)):
            rows.append(
                {
                    "method": "mpi",
                    "workers": workers,
                    "repetition": repetition,
                    "frames": 4187,
                    "analysis_s": analysis,
                    "total_s": analysis + 1,
                    "external_wall_s": analysis + 2,
                }
            )
    runs = pd.DataFrame(rows)
    per_repetition = calculate_repetition_efficiency(runs)
    parallel = per_repetition.loc[per_repetition["workers"] > 1]
    assert np.allclose(parallel["efficiency"], 1.0)
    assert np.allclose(parallel["efficiency_percent"], 100.0)

    summary = summarize_repetition_efficiency(per_repetition)
    four_workers = summary.loc[summary["workers"] == 4].iloc[0]
    assert four_workers["repetitions"] == 2
    assert four_workers["frames"] == 4187
    assert four_workers["speedup_mean"] == pytest.approx(4.0)
    assert four_workers["efficiency_percent_mean"] == pytest.approx(100.0)


def test_per_repetition_efficiency_requires_matching_baseline() -> None:
    runs = pd.DataFrame(
        [
            {
                "method": "openmp",
                "workers": 2,
                "repetition": 1,
                "frames": 10,
                "analysis_s": 1.0,
                "total_s": 2.0,
                "external_wall_s": 3.0,
            }
        ]
    )
    with pytest.raises(ValueError, match="missing one-worker baselines"):
        calculate_repetition_efficiency(runs)
