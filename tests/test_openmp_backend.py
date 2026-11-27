from pathlib import Path

import numpy as np
import pytest

from adk_analysis.metrics import radius_of_gyration, rmsd
from adk_analysis.openmp_backend import OpenMPBackend


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIBRARY = PROJECT_ROOT / "build/openmp/libadk_openmp.so"


@pytest.mark.integration
def test_compiled_openmp_kernels_match_numpy_reference() -> None:
    if not LIBRARY.is_file():
        pytest.skip("build the OpenMP library with scripts/build_openmp.py")
    backend = OpenMPBackend(LIBRARY, threads=2)
    reference = np.asarray(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    coordinates = np.stack([reference, reference + np.asarray([1.0, 0.0, 0.0])])
    masks = np.asarray([[1, 1, 1], [1, 0, 1]], dtype=np.uint8)
    observed_rmsd = backend.rmsd_batch(coordinates, reference, masks)
    expected_rmsd = np.asarray(
        [
            [rmsd(frame, reference), rmsd(frame[[0, 2]], reference[[0, 2]])]
            for frame in coordinates
        ]
    )
    assert np.allclose(observed_rmsd, expected_rmsd)

    masses = np.asarray([1.0, 2.0, 3.0])
    observed_rg = backend.radius_of_gyration_batch(coordinates, masses)
    expected_rg = np.asarray([radius_of_gyration(frame, masses) for frame in coordinates])
    assert np.allclose(observed_rg, expected_rg)

    mean = coordinates.mean(axis=0)
    expected_rmsf = np.sqrt(np.sum((coordinates - mean) ** 2, axis=(0, 2)) / 2)
    assert np.allclose(backend.rmsf_batch(coordinates), expected_rmsf)
    assert backend.effective_threads == 2
    assert backend.openmp_version > 0
