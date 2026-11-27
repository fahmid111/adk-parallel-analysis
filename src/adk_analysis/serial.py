"""Pure-serial trajectory analysis used as the correctness reference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, selected_frame_indices
from .dataset import build_selections, open_universe
from .metrics import (
    align_on_indices,
    radius_of_gyration,
    rmsd,
    rmsf_from_squared_deviations,
)
from .outputs import write_analysis_outputs, write_json


def run_serial(
    config_path: str | Path,
    output_dir: str | Path,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run the complete trajectory analysis without MPI."""
    program_start = time.perf_counter()
    config = load_config(config_path)

    open_start = time.perf_counter()
    universe = open_universe(config)
    selections = build_selections(universe, config)
    frames = selected_frame_indices(len(universe.trajectory), config["analysis"], max_frames)
    universe.trajectory[0]
    reference_ca = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
    open_s = time.perf_counter() - open_start

    n_frames = frames.size
    n_ca = selections.alpha_carbon.n_atoms
    rmsd_values = {
        name: np.empty(n_frames, dtype=np.float64)
        for name in ("core", "nmp", "lid", "protein_ca")
    }
    rg_values = np.empty(n_frames, dtype=np.float64)
    coordinate_sum = np.zeros((n_ca, 3), dtype=np.float64)
    protein_masses = np.asarray(selections.protein.masses, dtype=np.float64)
    groups = {
        "core": selections.core_mask,
        "nmp": selections.nmp_mask,
        "lid": selections.lid_mask,
        "protein_ca": selections.protein_ca_mask,
    }
    analysis_start = time.perf_counter()
    read_s = 0.0
    compute_s = 0.0
    for row, frame in enumerate(frames):
        start = time.perf_counter()
        universe.trajectory[int(frame)]
        ca_coordinates = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
        protein_coordinates = np.asarray(
            selections.protein.positions, dtype=np.float64
        ).copy()
        read_s += time.perf_counter() - start

        start = time.perf_counter()
        aligned = align_on_indices(ca_coordinates, reference_ca, selections.core_mask)
        for name, mask in groups.items():
            rmsd_values[name][row] = rmsd(aligned[mask], reference_ca[mask])
        rg_values[row] = radius_of_gyration(protein_coordinates, protein_masses)
        coordinate_sum += aligned
        compute_s += time.perf_counter() - start

    mean_coordinates = coordinate_sum / n_frames
    squared_deviation_sum = np.zeros((n_ca, 3), dtype=np.float64)
    for frame in frames:
        start = time.perf_counter()
        universe.trajectory[int(frame)]
        ca_coordinates = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
        read_s += time.perf_counter() - start
        start = time.perf_counter()
        aligned = align_on_indices(ca_coordinates, reference_ca, selections.core_mask)
        squared_deviation_sum += (aligned - mean_coordinates) ** 2
        compute_s += time.perf_counter() - start
    rmsf_values = rmsf_from_squared_deviations(squared_deviation_sum, n_frames)

    metadata = {
        "implementation": "pure_serial",
        "processes": 1,
        "frames_analyzed": int(n_frames),
        "frame_start": int(frames[0]),
        "frame_stop_inclusive": int(frames[-1]),
        "reference_frame": 0,
        "frame_interval_ns": float(config["dataset"]["frame_interval_ns"]),
        "alignment": "Kabsch fit to frame 0 using CORE C-alpha atoms",
        "rmsf_coordinates": "CORE-aligned C-alpha coordinates",
        "config": config["_meta"]["config_path"],
    }
    write_start = time.perf_counter()
    paths = write_analysis_outputs(
        output_dir,
        frames=frames,
        frame_interval_ns=float(config["dataset"]["frame_interval_ns"]),
        rmsd_values=rmsd_values,
        radius_of_gyration_values=rg_values,
        rmsf_values=rmsf_values,
        resids=np.asarray(selections.alpha_carbon.resids, dtype=np.int64),
        resnames=np.asarray(selections.alpha_carbon.resnames, dtype=str),
        metadata=metadata,
    )
    write_s = time.perf_counter() - write_start
    analysis_s = time.perf_counter() - analysis_start
    timing = {
        "implementation": "pure_serial",
        "processes": 1,
        "frames": int(n_frames),
        "mpi_initialization_s": 0.0,
        "open_s": open_s,
        "read_s": read_s,
        "compute_s": compute_s,
        "communication_s": 0.0,
        "write_s": write_s,
        "analysis_s": analysis_s,
        "total_s": time.perf_counter() - program_start,
    }
    timing_path = Path(output_dir) / "timing.json"
    write_json(timing_path, timing)
    paths["timing"] = str(timing_path)
    return {"paths": paths, "timing": timing, "metadata": metadata}
