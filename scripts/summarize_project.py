#!/usr/bin/env python3
"""Write the final completion record only after all required artifacts pass."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from adk_analysis.outputs import write_json


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", type=Path, required=True)
    parser.add_argument("--openmp", type=Path, required=True)
    parser.add_argument("--mpi", type=Path, required=True)
    parser.add_argument("--openmp-validation", type=Path, required=True)
    parser.add_argument("--mpi-validation", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    openmp_validation = load_json(args.openmp_validation / "validation_summary.json")
    mpi_validation = load_json(args.mpi_validation / "validation_summary.json")
    if not openmp_validation.get("passed") or not mpi_validation.get("passed"):
        raise RuntimeError("refusing completion: serial/OpenMP or serial/MPI validation failed")
    benchmark_runs = pd.read_csv(args.benchmarks / "benchmark_runs.csv")
    benchmark_summary = pd.read_csv(args.benchmarks / "benchmark_summary.csv")
    required_methods = {"serial", "openmp", "mpi"}
    if set(benchmark_runs["method"]) != required_methods:
        raise RuntimeError("refusing completion: benchmark methods are incomplete")
    for method in ("openmp", "mpi"):
        counts = set(benchmark_runs.loc[benchmark_runs["method"] == method, "workers"])
        if not {1, 2, 4}.issubset(counts):
            raise RuntimeError(f"refusing completion: {method} lacks 1/2/4-worker runs")
    figure_files = sorted(
        str(path.resolve())
        for path in args.figures.iterdir()
        if path.suffix.lower() in {".png", ".pdf"}
    )
    if len(figure_files) < 14:
        raise RuntimeError("refusing completion: not all 7 PNG/PDF figure pairs exist")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    summary = {
        "status": "complete",
        "milestone": "serial-openmp-mpi-full-project",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "full_timings": {
            "serial": load_json(args.serial / "timing.json"),
            "openmp": load_json(args.openmp / "timing.json"),
            "mpi": load_json(args.mpi / "timing.json"),
        },
        "validation": {
            "serial_vs_openmp": openmp_validation,
            "serial_vs_mpi": mpi_validation,
        },
        "benchmark_runs": int(benchmark_runs.shape[0]),
        "benchmark_configurations": int(benchmark_summary.shape[0]),
        "figures": figure_files,
    }
    write_json(args.output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
