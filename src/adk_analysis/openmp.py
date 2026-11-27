"""Shared-memory trajectory analysis backed by compiled OpenMP kernels."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, selected_frame_indices
from .dataset import build_selections, open_universe
from .metrics import align_on_indices
from .openmp_backend import OpenMPBackend
from .outputs import write_analysis_outputs, write_json


def run_openmp(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    library_path: str | Path,
    threads: int,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run the complete analysis with one process and OpenMP worker threads."""
    program_start = time.perf_counter()
    initialization_start = time.perf_counter()
    backend = OpenMPBackend(library_path, threads)
    openmp_initialization_s = time.perf_counter() - initialization_start
    config = load_config(config_path)

    open_start = time.perf_counter()
    universe = open_universe(config)
    selections = build_selections(universe, config)
    frames = selected_frame_indices(len(universe.trajectory), config["analysis"], max_frames)
    universe.trajectory[0]
    reference_ca = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
    open_s = time.perf_counter() - open_start

    frame_count = int(frames.size)
    ca_count = int(selections.alpha_carbon.n_atoms)
    protein_count = int(selections.protein.n_atoms)
    ca_coordinates = np.empty((frame_count, ca_count, 3), dtype=np.float64)
    protein_coordinates = np.empty((frame_count, protein_count, 3), dtype=np.float64)
    aligned_coordinates = np.empty_like(ca_coordinates)
    protein_masses = np.ascontiguousarray(selections.protein.masses, dtype=np.float64)
    group_order = ("core", "nmp", "lid", "protein_ca")
    group_masks = np.ascontiguousarray(
        np.stack(
            [
                selections.core_mask,
                selections.nmp_mask,
                selections.lid_mask,
                selections.protein_ca_mask,
            ]
        ),
        dtype=np.uint8,
    )
    analysis_start = time.perf_counter()
    read_start = time.perf_counter()
    for row, frame in enumerate(frames):
        universe.trajectory[int(frame)]
        ca_coordinates[row] = selections.alpha_carbon.positions
        protein_coordinates[row] = selections.protein.positions
    read_s = time.perf_counter() - read_start

    alignment_start = time.perf_counter()
    for row in range(frame_count):
        aligned_coordinates[row] = align_on_indices(
            ca_coordinates[row], reference_ca, selections.core_mask
        )
    alignment_s = time.perf_counter() - alignment_start

    kernel_start = time.perf_counter()
    rmsd_matrix = backend.rmsd_batch(
        aligned_coordinates,
        reference_ca,
        group_masks,
    )
    radius_of_gyration_values = backend.radius_of_gyration_batch(
        protein_coordinates,
        protein_masses,
    )
    rmsf_values = backend.rmsf_batch(aligned_coordinates)
    openmp_kernel_s = time.perf_counter() - kernel_start
    compute_s = alignment_s + openmp_kernel_s

    rmsd_values = {
        name: rmsd_matrix[:, index] for index, name in enumerate(group_order)
    }
    metadata = {
        "implementation": "openmp",
        "threads": backend.effective_threads,
        "frames_analyzed": frame_count,
        "frame_start": int(frames[0]),
        "frame_stop_inclusive": int(frames[-1]),
        "reference_frame": 0,
        "frame_interval_ns": float(config["dataset"]["frame_interval_ns"]),
        "alignment": "Kabsch fit to frame 0 using CORE C-alpha atoms",
        "rmsf_coordinates": "CORE-aligned C-alpha coordinates",
        "config": config["_meta"]["config_path"],
        "openmp_library": str(backend.path),
        "openmp_version_macro": backend.openmp_version,
        "trajectory_reading": "single-threaded preload; numerical kernels use OpenMP",
    }
    write_start = time.perf_counter()
    paths = write_analysis_outputs(
        output_dir,
        frames=frames,
        frame_interval_ns=float(config["dataset"]["frame_interval_ns"]),
        rmsd_values=rmsd_values,
        radius_of_gyration_values=radius_of_gyration_values,
        rmsf_values=rmsf_values,
        resids=np.asarray(selections.alpha_carbon.resids, dtype=np.int64),
        resnames=np.asarray(selections.alpha_carbon.resnames, dtype=str),
        metadata=metadata,
    )
    write_s = time.perf_counter() - write_start
    analysis_s = time.perf_counter() - analysis_start
    timing = {
        "implementation": "openmp",
        "threads": backend.effective_threads,
        "frames": frame_count,
        "openmp_initialization_s": openmp_initialization_s,
        "open_s": open_s,
        "read_s": read_s,
        "alignment_s": alignment_s,
        "openmp_kernel_s": openmp_kernel_s,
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
