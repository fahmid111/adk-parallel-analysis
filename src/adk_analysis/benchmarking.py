"""Repeated subprocess benchmarks for serial, OpenMP, and MPI methods."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


TIMING_FIELDS = [
    "open_s",
    "read_s",
    "compute_s",
    "communication_s",
    "write_s",
    "analysis_s",
    "total_s",
]


def calculate_repetition_efficiency(runs: pd.DataFrame) -> pd.DataFrame:
    """Calculate speedup and efficiency for every retained repetition.

    A worker-count result is paired with the one-worker result having the same
    method and repetition number. This keeps OpenMP and MPI scaling relative to
    their own implementations and exposes run-to-run variability instead of
    deriving every value from one aggregate timing.
    """
    required = {
        "method",
        "workers",
        "repetition",
        "frames",
        "analysis_s",
        "total_s",
        "external_wall_s",
    }
    missing = sorted(required.difference(runs.columns))
    if missing:
        raise ValueError(f"benchmark runs are missing columns: {missing}")
    if runs.empty:
        raise ValueError("benchmark runs are empty")
    if (runs["workers"] <= 0).any() or (runs["analysis_s"] <= 0).any():
        raise ValueError("workers and analysis_s must be positive")
    duplicate = runs.duplicated(["method", "workers", "repetition"], keep=False)
    if duplicate.any():
        rows = runs.loc[duplicate, ["method", "workers", "repetition"]]
        raise ValueError(f"duplicate benchmark configurations:\n{rows.to_string(index=False)}")

    baselines = runs.loc[
        runs["workers"] == 1, ["method", "repetition", "analysis_s"]
    ].rename(columns={"analysis_s": "baseline_analysis_s"})
    baseline_duplicate = baselines.duplicated(["method", "repetition"], keep=False)
    if baseline_duplicate.any():
        raise ValueError("each method and repetition must have one one-worker baseline")

    scaled = runs.merge(
        baselines,
        on=["method", "repetition"],
        how="left",
        validate="many_to_one",
    )
    if scaled["baseline_analysis_s"].isna().any():
        missing_baselines = sorted(
            scaled.loc[scaled["baseline_analysis_s"].isna(), "method"].unique()
        )
        raise ValueError(f"missing one-worker baselines for methods: {missing_baselines}")
    scaled["speedup"] = scaled["baseline_analysis_s"] / scaled["analysis_s"]
    scaled["efficiency"] = scaled["speedup"] / scaled["workers"]
    scaled["efficiency_percent"] = 100.0 * scaled["efficiency"]
    columns = [
        "method",
        "workers",
        "repetition",
        "frames",
        "analysis_s",
        "total_s",
        "external_wall_s",
        "baseline_analysis_s",
        "speedup",
        "efficiency",
        "efficiency_percent",
    ]
    return scaled.loc[:, columns].sort_values(
        ["method", "workers", "repetition"], ignore_index=True
    )


def summarize_repetition_efficiency(per_repetition: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-repetition timings, speedups, and efficiencies by mean."""
    required = {
        "method",
        "workers",
        "repetition",
        "frames",
        "analysis_s",
        "speedup",
        "efficiency",
        "efficiency_percent",
    }
    missing = sorted(required.difference(per_repetition.columns))
    if missing:
        raise ValueError(f"per-repetition table is missing columns: {missing}")
    frame_counts = per_repetition.groupby(["method", "workers"])["frames"].nunique()
    if (frame_counts != 1).any():
        raise ValueError("frame count changed between repetitions")

    summary = (
        per_repetition.groupby(["method", "workers"], as_index=False)
        .agg(
            repetitions=("repetition", "nunique"),
            frames=("frames", "first"),
            analysis_s_mean=("analysis_s", "mean"),
            analysis_s_std=("analysis_s", "std"),
            analysis_s_min=("analysis_s", "min"),
            analysis_s_max=("analysis_s", "max"),
            speedup_mean=("speedup", "mean"),
            speedup_std=("speedup", "std"),
            efficiency_mean=("efficiency", "mean"),
            efficiency_std=("efficiency", "std"),
            efficiency_percent_mean=("efficiency_percent", "mean"),
            efficiency_percent_std=("efficiency_percent", "std"),
            efficiency_percent_min=("efficiency_percent", "min"),
            efficiency_percent_max=("efficiency_percent", "max"),
        )
        .sort_values(["method", "workers"], ignore_index=True)
    )
    return summary


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run_benchmarks(
    *,
    project_root: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    library_path: str | Path,
    methods: list[str],
    workers: list[int],
    repetitions: int,
    mpiexec: str,
    max_frames: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute and summarize full external-process benchmark runs."""
    root = Path(project_root).resolve()
    config = Path(config_path).resolve()
    destination = Path(output_dir).resolve()
    library = Path(library_path).resolve()
    raw = destination / "raw"
    logs = destination / "logs"
    for path in (raw, logs):
        path.mkdir(parents=True, exist_ok=True)
    if repetitions <= 0 or not workers or any(value <= 0 for value in workers):
        raise ValueError("benchmark workers and repetitions must be positive")
    unknown = sorted(set(methods).difference({"serial", "openmp", "mpi"}))
    if unknown:
        raise ValueError(f"unknown benchmark methods: {unknown}")

    rows: list[dict[str, Any]] = []
    for method in methods:
        method_workers = [1] if method == "serial" else sorted(set(workers))
        for worker_count in method_workers:
            for repetition in range(1, repetitions + 1):
                run_name = f"{method}_w{worker_count}_r{repetition}"
                run_output = raw / run_name
                common = ["--config", str(config), "--output", str(run_output)]
                if max_frames is not None:
                    common += ["--max-frames", str(max_frames)]
                if method == "serial":
                    command = [sys.executable, str(root / "scripts/run_serial.py"), *common]
                elif method == "openmp":
                    command = [
                        sys.executable,
                        str(root / "scripts/run_openmp.py"),
                        *common,
                        "--threads",
                        str(worker_count),
                        "--library",
                        str(library),
                    ]
                else:
                    command = [
                        mpiexec,
                        "-n",
                        str(worker_count),
                        sys.executable,
                        str(root / "scripts/run_parallel.py"),
                        *common,
                    ]

                environment = os.environ.copy()
                environment.update(
                    {
                        "PYTHONNOUSERSITE": "1",
                        "OMP_NUM_THREADS": str(worker_count if method == "openmp" else 1),
                        "OMP_PROC_BIND": "close",
                        "OMP_PLACES": "cores",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                        "NUMEXPR_NUM_THREADS": "1",
                    }
                )
                stdout_path = logs / f"{run_name}.out"
                stderr_path = logs / f"{run_name}.err"
                start = time.perf_counter()
                with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
                    "w", encoding="utf-8"
                ) as stderr_handle:
                    completed = subprocess.run(
                        command,
                        cwd=root,
                        env=environment,
                        stdout=stdout_handle,
                        stderr=stderr_handle,
                        check=False,
                    )
                external_wall_s = time.perf_counter() - start
                if completed.returncode != 0:
                    raise RuntimeError(
                        f"benchmark {run_name} failed with exit code {completed.returncode}; "
                        f"see {stderr_path}"
                    )
                timing = _load_json(run_output / "timing.json")
                row: dict[str, Any] = {
                    "method": method,
                    "workers": worker_count,
                    "repetition": repetition,
                    "frames": int(timing["frames"]),
                    "cache_state": "uncontrolled",
                    "external_wall_s": external_wall_s,
                    "command": shlex.join(command),
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                    "output_directory": str(run_output),
                }
                for field in TIMING_FIELDS:
                    row[field] = float(timing.get(field, 0.0))
                rows.append(row)

    runs = pd.DataFrame(rows)
    runs_path = destination / "benchmark_runs.csv"
    runs.to_csv(runs_path, index=False)
    per_repetition = calculate_repetition_efficiency(runs)
    per_repetition.to_csv(destination / "efficiency_by_repetition.csv", index=False)
    average_efficiency = summarize_repetition_efficiency(per_repetition)
    average_efficiency.to_csv(destination / "efficiency_summary.csv", index=False)
    aggregate_fields = [*TIMING_FIELDS, "external_wall_s"]
    summary = (
        runs.groupby(["method", "workers"], as_index=False)[aggregate_fields]
        .agg(["median", "min", "max", "std"])
    )
    summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    summary = summary.reset_index(drop=True)
    summary["speedup"] = 1.0
    summary["efficiency"] = 1.0
    for method in summary["method"].unique():
        method_rows = summary["method"] == method
        baseline_rows = summary.loc[method_rows & (summary["workers"] == 1)]
        if baseline_rows.empty:
            raise RuntimeError(f"benchmark method {method} has no one-worker baseline")
        baseline = float(baseline_rows.iloc[0]["analysis_s_median"])
        summary.loc[method_rows, "speedup"] = baseline / summary.loc[
            method_rows, "analysis_s_median"
        ]
        summary.loc[method_rows, "efficiency"] = summary.loc[
            method_rows, "speedup"
        ] / summary.loc[method_rows, "workers"]
    summary_path = destination / "benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)
    return runs, summary
