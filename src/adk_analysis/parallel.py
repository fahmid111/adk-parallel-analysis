"""MPI frame-decomposed trajectory analysis."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, selected_frame_indices
from .dataset import build_selections, open_universe
from .decomposition import decompose_frames
from .metrics import (
    align_on_indices,
    radius_of_gyration,
    rmsd,
    rmsf_from_squared_deviations,
)
from .outputs import write_analysis_outputs, write_json


def run_parallel(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    comm: Any,
    mpi: Any,
    max_frames: int | None = None,
    mpi_initialization_s: float = 0.0,
    program_start: float | None = None,
) -> dict[str, Any] | None:
    """Run the trajectory analysis with MPI and return results on rank zero."""
    if program_start is None:
        program_start = time.perf_counter()
    rank = comm.Get_rank()
    size = comm.Get_size()
    clock = mpi.Wtime
    config = load_config(config_path)

    open_start = clock()
    universe = open_universe(config)
    selections = build_selections(universe, config)
    frames = selected_frame_indices(len(universe.trajectory), config["analysis"], max_frames)
    block = decompose_frames(frames.size, size, rank)
    local_frames = frames[block.start : block.stop]
    universe.trajectory[0]
    reference_ca = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
    open_s = clock() - open_start

    n_ca = selections.alpha_carbon.n_atoms
    local_count = local_frames.size
    local_rmsd = np.empty((local_count, 4), dtype=np.float64)
    local_rg = np.empty(local_count, dtype=np.float64)
    local_coordinate_sum = np.zeros((n_ca, 3), dtype=np.float64)
    protein_masses = np.asarray(selections.protein.masses, dtype=np.float64)
    group_order = ("core", "nmp", "lid", "protein_ca")
    groups = {
        "core": selections.core_mask,
        "nmp": selections.nmp_mask,
        "lid": selections.lid_mask,
        "protein_ca": selections.protein_ca_mask,
    }
    read_s = 0.0
    compute_s = 0.0
    communication_s = 0.0
    comm.Barrier()
    analysis_start = clock()

    for row, frame in enumerate(local_frames):
        start = clock()
        universe.trajectory[int(frame)]
        ca_coordinates = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
        protein_coordinates = np.asarray(
            selections.protein.positions, dtype=np.float64
        ).copy()
        read_s += clock() - start

        start = clock()
        aligned = align_on_indices(ca_coordinates, reference_ca, selections.core_mask)
        local_rmsd[row] = [
            rmsd(aligned[groups[name]], reference_ca[groups[name]])
            for name in group_order
        ]
        local_rg[row] = radius_of_gyration(protein_coordinates, protein_masses)
        local_coordinate_sum += aligned
        compute_s += clock() - start

    global_coordinate_sum = np.empty_like(local_coordinate_sum) if rank == 0 else None
    global_count_array = np.empty(1, dtype=np.int64) if rank == 0 else None
    local_count_array = np.asarray([local_count], dtype=np.int64)
    start = clock()
    comm.Reduce(local_coordinate_sum, global_coordinate_sum, op=mpi.SUM, root=0)
    comm.Reduce(local_count_array, global_count_array, op=mpi.SUM, root=0)
    if rank == 0:
        assert global_coordinate_sum is not None and global_count_array is not None
        if int(global_count_array[0]) != frames.size:
            raise RuntimeError("MPI frame-count reduction did not recover all frames")
        global_mean = global_coordinate_sum / int(global_count_array[0])
    else:
        global_mean = np.empty((n_ca, 3), dtype=np.float64)
    comm.Bcast(global_mean, root=0)
    communication_s += clock() - start

    local_squared_deviation_sum = np.zeros((n_ca, 3), dtype=np.float64)
    for frame in local_frames:
        start = clock()
        universe.trajectory[int(frame)]
        ca_coordinates = np.asarray(selections.alpha_carbon.positions, dtype=np.float64).copy()
        read_s += clock() - start
        start = clock()
        aligned = align_on_indices(ca_coordinates, reference_ca, selections.core_mask)
        local_squared_deviation_sum += (aligned - global_mean) ** 2
        compute_s += clock() - start

    global_squared_deviation_sum = (
        np.empty_like(local_squared_deviation_sum) if rank == 0 else None
    )
    payload = {
        "frames": local_frames,
        "rmsd": local_rmsd,
        "radius_of_gyration": local_rg,
    }
    start = clock()
    comm.Reduce(
        local_squared_deviation_sum,
        global_squared_deviation_sum,
        op=mpi.SUM,
        root=0,
    )
    gathered = comm.gather(payload, root=0)
    communication_s += clock() - start

    write_s = 0.0
    paths: dict[str, str] | None = None
    metadata: dict[str, Any] | None = None
    if rank == 0:
        gathered_frames = np.concatenate([item["frames"] for item in gathered])
        gathered_rmsd = np.concatenate([item["rmsd"] for item in gathered], axis=0)
        gathered_rg = np.concatenate(
            [item["radius_of_gyration"] for item in gathered], axis=0
        )
        order = np.argsort(gathered_frames, kind="stable")
        gathered_frames = gathered_frames[order]
        gathered_rmsd = gathered_rmsd[order]
        gathered_rg = gathered_rg[order]
        if not np.array_equal(gathered_frames, frames):
            raise RuntimeError("Gathered frame IDs do not exactly match selected frames")
        assert global_squared_deviation_sum is not None
        rmsf_values = rmsf_from_squared_deviations(
            global_squared_deviation_sum, frames.size
        )
        rmsd_values = {
            name: gathered_rmsd[:, index] for index, name in enumerate(group_order)
        }
        metadata = {
            "implementation": "mpi",
            "processes": int(size),
            "frames_analyzed": int(frames.size),
            "frame_start": int(frames[0]),
            "frame_stop_inclusive": int(frames[-1]),
            "reference_frame": 0,
            "frame_interval_ns": float(config["dataset"]["frame_interval_ns"]),
            "alignment": "Kabsch fit to frame 0 using CORE C-alpha atoms",
            "rmsf_coordinates": "CORE-aligned C-alpha coordinates",
            "config": config["_meta"]["config_path"],
            "frame_blocks": [
                {
                    "rank": process_rank,
                    "position_start": decompose_frames(frames.size, size, process_rank).start,
                    "position_stop": decompose_frames(frames.size, size, process_rank).stop,
                    "count": decompose_frames(frames.size, size, process_rank).count,
                }
                for process_rank in range(size)
            ],
        }
        write_start = clock()
        paths = write_analysis_outputs(
            output_dir,
            frames=gathered_frames,
            frame_interval_ns=float(config["dataset"]["frame_interval_ns"]),
            rmsd_values=rmsd_values,
            radius_of_gyration_values=gathered_rg,
            rmsf_values=rmsf_values,
            resids=np.asarray(selections.alpha_carbon.resids, dtype=np.int64),
            resnames=np.asarray(selections.alpha_carbon.resnames, dtype=str),
            metadata=metadata,
        )
        write_s = clock() - write_start

    comm.Barrier()
    local_total_s = time.perf_counter() - program_start
    local_analysis_s = clock() - analysis_start
    local_timings = np.asarray(
        [
            mpi_initialization_s,
            open_s,
            read_s,
            compute_s,
            communication_s,
            write_s,
            local_analysis_s,
            local_total_s,
        ],
        dtype=np.float64,
    )
    maximum_timings = np.empty_like(local_timings) if rank == 0 else None
    comm.Reduce(local_timings, maximum_timings, op=mpi.MAX, root=0)

    if rank != 0:
        return None
    assert maximum_timings is not None and paths is not None and metadata is not None
    timing = {
        "implementation": "mpi",
        "processes": int(size),
        "frames": int(frames.size),
        "timing_reduction": "maximum rank time",
        "mpi_initialization_s": float(maximum_timings[0]),
        "open_s": float(maximum_timings[1]),
        "read_s": float(maximum_timings[2]),
        "compute_s": float(maximum_timings[3]),
        "communication_s": float(maximum_timings[4]),
        "write_s": float(maximum_timings[5]),
        "analysis_s": float(maximum_timings[6]),
        "total_s": float(maximum_timings[7]),
    }
    timing_path = Path(output_dir) / "timing.json"
    write_json(timing_path, timing)
    paths["timing"] = str(timing_path)
    return {"paths": paths, "timing": timing, "metadata": metadata}
