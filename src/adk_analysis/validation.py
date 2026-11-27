"""Numerical and schema validation for serial versus MPI outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .outputs import RG_COLUMNS, RMSD_COLUMNS, RMSF_COLUMNS


class ValidationError(RuntimeError):
    """Raised after a validation report records one or more failures."""


def _error_statistics(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    if reference.shape != candidate.shape or reference.size == 0:
        return float("inf"), float("inf")
    absolute = np.abs(candidate.astype(float) - reference.astype(float))
    relative = absolute / np.maximum(np.abs(reference.astype(float)), np.finfo(float).tiny)
    return float(absolute.max(initial=0.0)), float(relative.max(initial=0.0))


def validate_outputs(
    serial_dir: str | Path,
    mpi_dir: str | Path,
    output_dir: str | Path,
    *,
    reference_label: str = "serial",
    candidate_label: str = "candidate",
    rtol: float = 1e-7,
    atol: float = 1e-8,
    reduction_rtol: float = 1e-6,
    reduction_atol: float = 1e-7,
) -> pd.DataFrame:
    """Compare common output files, write reports, and fail on any mismatch."""
    serial_path = Path(serial_dir)
    mpi_path = Path(mpi_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    def record(
        metric: str,
        passed: bool,
        comparison: str,
        max_abs_error: float = 0.0,
        max_rel_error: float = 0.0,
        used_rtol: float = 0.0,
        used_atol: float = 0.0,
        details: str = "",
    ) -> None:
        rows.append(
            {
                "metric": metric,
                "passed": bool(passed),
                "comparison": comparison,
                "max_abs_error": max_abs_error,
                "max_rel_error": max_rel_error,
                "rtol": used_rtol,
                "atol": used_atol,
                "details": details,
            }
        )

    serial_rmsd = pd.read_csv(serial_path / "rmsd.csv")
    mpi_rmsd = pd.read_csv(mpi_path / "rmsd.csv")
    record(
        "rmsd_schema",
        list(serial_rmsd.columns) == RMSD_COLUMNS
        and list(mpi_rmsd.columns) == RMSD_COLUMNS,
        "exact",
    )
    for column in ("frame", "time_ns"):
        passed = np.array_equal(serial_rmsd[column].to_numpy(), mpi_rmsd[column].to_numpy())
        record(f"rmsd_{column}", passed, "exact")
    for column in RMSD_COLUMNS[2:]:
        reference = serial_rmsd[column].to_numpy(dtype=float)
        candidate = mpi_rmsd[column].to_numpy(dtype=float)
        max_abs, max_rel = _error_statistics(reference, candidate)
        record(
            column,
            np.allclose(reference, candidate, rtol=rtol, atol=atol),
            "allclose",
            max_abs,
            max_rel,
            rtol,
            atol,
        )

    serial_rg = pd.read_csv(serial_path / "radius_of_gyration.csv")
    mpi_rg = pd.read_csv(mpi_path / "radius_of_gyration.csv")
    record(
        "radius_of_gyration_schema",
        list(serial_rg.columns) == RG_COLUMNS and list(mpi_rg.columns) == RG_COLUMNS,
        "exact",
    )
    record(
        "radius_of_gyration_frames",
        np.array_equal(serial_rg["frame"].to_numpy(), mpi_rg["frame"].to_numpy()),
        "exact",
    )
    reference_rg = serial_rg["radius_of_gyration_A"].to_numpy(dtype=float)
    candidate_rg = mpi_rg["radius_of_gyration_A"].to_numpy(dtype=float)
    max_abs, max_rel = _error_statistics(reference_rg, candidate_rg)
    record(
        "radius_of_gyration_A",
        np.allclose(reference_rg, candidate_rg, rtol=rtol, atol=atol),
        "allclose",
        max_abs,
        max_rel,
        rtol,
        atol,
    )

    serial_rmsf = pd.read_csv(serial_path / "rmsf.csv")
    mpi_rmsf = pd.read_csv(mpi_path / "rmsf.csv")
    record(
        "rmsf_schema",
        list(serial_rmsf.columns) == RMSF_COLUMNS
        and list(mpi_rmsf.columns) == RMSF_COLUMNS,
        "exact",
    )
    for column in ("resid", "resname", "domain"):
        record(
            f"rmsf_{column}",
            np.array_equal(serial_rmsf[column].to_numpy(), mpi_rmsf[column].to_numpy()),
            "exact",
        )
    reference_rmsf = serial_rmsf["rmsf_A"].to_numpy(dtype=float)
    candidate_rmsf = mpi_rmsf["rmsf_A"].to_numpy(dtype=float)
    max_abs, max_rel = _error_statistics(reference_rmsf, candidate_rmsf)
    record(
        "rmsf_A",
        np.allclose(
            reference_rmsf,
            candidate_rmsf,
            rtol=reduction_rtol,
            atol=reduction_atol,
        ),
        "allclose_reduction",
        max_abs,
        max_rel,
        reduction_rtol,
        reduction_atol,
    )

    finite_nonnegative = all(
        [
            np.all(np.isfinite(serial_rmsd[RMSD_COLUMNS[2:]].to_numpy())),
            np.all(serial_rmsd[RMSD_COLUMNS[2:]].to_numpy() >= 0),
            np.all(np.isfinite(reference_rg)),
            np.all(reference_rg > 0),
            np.all(np.isfinite(reference_rmsf)),
            np.all(reference_rmsf >= 0),
        ]
    )
    record("scientific_value_ranges", finite_nonnegative, "scientific_sanity")

    report = pd.DataFrame(rows)
    report.to_csv(destination / "validation_summary.csv", index=False)
    summary = {
        "passed": bool(report["passed"].all()),
        "checks": int(report.shape[0]),
        "checks_passed": int(report["passed"].sum()),
        "checks_failed": int((~report["passed"]).sum()),
        "serial_directory": str(serial_path.resolve()),
        "mpi_directory": str(mpi_path.resolve()),
        "reference_label": reference_label,
        "candidate_label": candidate_label,
        "reference_directory": str(serial_path.resolve()),
        "candidate_directory": str(mpi_path.resolve()),
        "failures": report.loc[~report["passed"], "metric"].tolist(),
    }
    with (destination / "validation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if not summary["passed"]:
        raise ValidationError(
            "Serial/MPI validation failed: " + ", ".join(summary["failures"])
        )
    return report
