"""Deterministic result schemas and output writers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import domain_for_residue


RMSD_COLUMNS = [
    "frame",
    "time_ns",
    "core_rmsd_A",
    "nmp_rmsd_A",
    "lid_rmsd_A",
    "protein_ca_rmsd_A",
]
RG_COLUMNS = ["frame", "time_ns", "radius_of_gyration_A"]
RMSF_COLUMNS = ["resid", "resname", "domain", "rmsf_A"]


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def validate_result_arrays(
    frames: np.ndarray,
    rmsd_values: dict[str, np.ndarray],
    radius_of_gyration_values: np.ndarray,
    rmsf_values: np.ndarray,
) -> None:
    """Perform scientific sanity checks before any result is written."""
    n_frames = frames.size
    if n_frames == 0 or np.any(np.diff(frames) <= 0):
        raise ValueError("frames must be nonempty and strictly increasing")
    for name, values in rmsd_values.items():
        if values.shape != (n_frames,) or not np.all(np.isfinite(values)):
            raise ValueError(f"invalid RMSD array for {name}")
        if np.any(values < 0):
            raise ValueError(f"negative RMSD values for {name}")
    if radius_of_gyration_values.shape != (n_frames,):
        raise ValueError("radius-of-gyration array has the wrong shape")
    if not np.all(np.isfinite(radius_of_gyration_values)) or np.any(
        radius_of_gyration_values <= 0
    ):
        raise ValueError("radius-of-gyration values must be finite and positive")
    if rmsf_values.ndim != 1 or not np.all(np.isfinite(rmsf_values)) or np.any(
        rmsf_values < 0
    ):
        raise ValueError("RMSF values must be a finite nonnegative vector")
def write_analysis_outputs(
    output_dir: str | Path,
    *,
    frames: np.ndarray,
    frame_interval_ns: float,
    rmsd_values: dict[str, np.ndarray],
    radius_of_gyration_values: np.ndarray,
    rmsf_values: np.ndarray,
    resids: np.ndarray,
    resnames: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, str]:
    """Validate and write the common serial/MPI result set."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    frames = np.asarray(frames, dtype=np.int64)
    times = frames.astype(np.float64) * float(frame_interval_ns)
    validate_result_arrays(
        frames,
        rmsd_values,
        radius_of_gyration_values,
        rmsf_values,
    )
    if resids.shape != rmsf_values.shape or resnames.shape != rmsf_values.shape:
        raise ValueError("residue metadata do not match RMSF length")

    rmsd_table = pd.DataFrame(
        {
            "frame": frames,
            "time_ns": times,
            "core_rmsd_A": rmsd_values["core"],
            "nmp_rmsd_A": rmsd_values["nmp"],
            "lid_rmsd_A": rmsd_values["lid"],
            "protein_ca_rmsd_A": rmsd_values["protein_ca"],
        },
        columns=RMSD_COLUMNS,
    )
    rg_table = pd.DataFrame(
        {
            "frame": frames,
            "time_ns": times,
            "radius_of_gyration_A": radius_of_gyration_values,
        },
        columns=RG_COLUMNS,
    )
    rmsf_table = pd.DataFrame(
        {
            "resid": resids.astype(np.int64),
            "resname": resnames.astype(str),
            "domain": [domain_for_residue(int(value)) for value in resids],
            "rmsf_A": rmsf_values,
        },
        columns=RMSF_COLUMNS,
    )
    paths = {
        "rmsd": str(destination / "rmsd.csv"),
        "radius_of_gyration": str(destination / "radius_of_gyration.csv"),
        "rmsf": str(destination / "rmsf.csv"),
        "metadata": str(destination / "metadata.json"),
    }
    rmsd_table.to_csv(paths["rmsd"], index=False)
    rg_table.to_csv(paths["radius_of_gyration"], index=False)
    rmsf_table.to_csv(paths["rmsf"], index=False)
    write_json(paths["metadata"], metadata)
    return paths
