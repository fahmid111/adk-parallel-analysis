"""Numerical kernels shared by serial and MPI trajectory pipelines."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _coordinates(values: ArrayLike, name: str = "coordinates") -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n_atoms, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contain non-finite values")
    return array


def rmsd(mobile: ArrayLike, reference: ArrayLike) -> float:
    """Return unweighted coordinate RMSD in Angstrom."""
    mobile_array = _coordinates(mobile, "mobile coordinates")
    reference_array = _coordinates(reference, "reference coordinates")
    if mobile_array.shape != reference_array.shape or mobile_array.shape[0] == 0:
        raise ValueError("mobile and reference must have the same nonempty shape")
    squared_distance = np.sum((mobile_array - reference_array) ** 2, axis=1)
    return float(np.sqrt(np.mean(squared_distance)))


def align_on_indices(
    mobile: ArrayLike,
    reference: ArrayLike,
    fit_indices: ArrayLike,
) -> FloatArray:
    """Rigidly align all mobile coordinates using a Kabsch fit on selected atoms."""
    mobile_array = _coordinates(mobile, "mobile coordinates")
    reference_array = _coordinates(reference, "reference coordinates")
    if mobile_array.shape != reference_array.shape:
        raise ValueError("mobile and reference must have the same shape")

    indices = np.asarray(fit_indices)
    if indices.dtype == np.bool_:
        if indices.shape != (mobile_array.shape[0],):
            raise ValueError("boolean fit mask has the wrong length")
        indices = np.flatnonzero(indices)
    else:
        indices = indices.astype(np.int64, copy=False).reshape(-1)
    if indices.size < 3:
        raise ValueError("at least three fit atoms are required")

    mobile_fit = mobile_array[indices]
    reference_fit = reference_array[indices]
    mobile_center = mobile_fit.mean(axis=0)
    reference_center = reference_fit.mean(axis=0)
    centered_mobile = mobile_fit - mobile_center
    centered_reference = reference_fit - reference_center

    covariance = centered_mobile.T @ centered_reference
    left, _, right_transpose = np.linalg.svd(covariance)
    if np.linalg.det(left @ right_transpose) < 0:
        left[:, -1] *= -1
    rotation = left @ right_transpose
    return (mobile_array - mobile_center) @ rotation + reference_center


def fitted_group_rmsds(
    mobile: ArrayLike,
    reference: ArrayLike,
    fit_indices: ArrayLike,
    groups: Mapping[str, ArrayLike],
) -> dict[str, float]:
    """Fit once and return RMSD for each named atom-index group."""
    aligned = align_on_indices(mobile, reference, fit_indices)
    reference_array = _coordinates(reference, "reference coordinates")
    values: dict[str, float] = {}
    for name, group_indices in groups.items():
        indices = np.asarray(group_indices)
        if indices.dtype == np.bool_:
            indices = np.flatnonzero(indices)
        else:
            indices = indices.astype(np.int64, copy=False).reshape(-1)
        if indices.size == 0:
            raise ValueError(f"RMSD group {name!r} is empty")
        values[name] = rmsd(aligned[indices], reference_array[indices])
    return values


def radius_of_gyration(coordinates: ArrayLike, masses: ArrayLike) -> float:
    """Return mass-weighted radius of gyration in coordinate units."""
    coordinate_array = _coordinates(coordinates)
    mass_array = np.asarray(masses, dtype=np.float64).reshape(-1)
    if mass_array.shape[0] != coordinate_array.shape[0]:
        raise ValueError("masses must contain one value per atom")
    if not np.all(np.isfinite(mass_array)) or np.any(mass_array <= 0):
        raise ValueError("masses must be finite and positive")
    center = np.average(coordinate_array, axis=0, weights=mass_array)
    squared_distance = np.sum((coordinate_array - center) ** 2, axis=1)
    return float(np.sqrt(np.sum(mass_array * squared_distance) / mass_array.sum()))


def rmsf_from_squared_deviations(
    squared_deviation_sum: ArrayLike,
    frame_count: int,
) -> FloatArray:
    """Convert per-coordinate squared-deviation sums to per-atom RMSF."""
    deviations = _coordinates(squared_deviation_sum, "squared-deviation sums")
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if np.any(deviations < 0):
        raise ValueError("squared-deviation sums must be nonnegative")
    return np.sqrt(np.sum(deviations, axis=1) / frame_count)


def domain_for_residue(resid: int) -> str:
    """Return the configured adenylate-kinase domain for a residue number."""
    if 30 <= resid <= 59:
        return "NMP"
    if 122 <= resid <= 159:
        return "LID"
    if 1 <= resid <= 214:
        return "CORE"
    return "OTHER"
