import numpy as np
import pytest

from adk_analysis.metrics import (
    align_on_indices,
    fitted_group_rmsds,
    radius_of_gyration,
    rmsd,
    rmsf_from_squared_deviations,
)


def test_rmsd_known_translation() -> None:
    reference = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=float)
    mobile = reference + np.asarray([3, 4, 0])
    assert rmsd(mobile, reference) == pytest.approx(5.0)


def test_kabsch_alignment_removes_rigid_transform() -> None:
    reference = np.asarray(
        [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float
    )
    rotation = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    mobile = reference @ rotation.T + np.asarray([7, -4, 2])
    aligned = align_on_indices(mobile, reference, np.arange(4))
    assert np.allclose(aligned, reference, atol=1e-12)
    values = fitted_group_rmsds(
        mobile,
        reference,
        np.arange(4),
        {"all": np.arange(4), "first_three": np.arange(3)},
    )
    assert values["all"] == pytest.approx(0.0, abs=1e-12)
    assert values["first_three"] == pytest.approx(0.0, abs=1e-12)


def test_radius_of_gyration_known_two_atom_structure() -> None:
    coordinates = np.asarray([[-1, 0, 0], [1, 0, 0]], dtype=float)
    assert radius_of_gyration(coordinates, [1, 1]) == pytest.approx(1.0)


def test_two_pass_rmsf_reduction_formula() -> None:
    squared_deviation_sum = np.asarray([[2, 0, 0], [0, 8, 0]], dtype=float)
    observed = rmsf_from_squared_deviations(squared_deviation_sum, frame_count=2)
    assert np.allclose(observed, [1.0, 2.0])
