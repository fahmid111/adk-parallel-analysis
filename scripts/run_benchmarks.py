#!/usr/bin/env python3
"""Run repeated serial, OpenMP, and MPI full-workload benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

from adk_analysis.benchmarking import run_benchmarks


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("serial", "openmp", "mpi"),
        default=["serial", "openmp", "mpi"],
    )
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--max-frames", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs, summary = run_benchmarks(
        project_root=PROJECT_ROOT,
        config_path=args.config,
        output_dir=args.output,
        library_path=args.library,
        methods=args.methods,
        workers=args.workers,
        repetitions=args.repetitions,
        mpiexec=args.mpiexec,
        max_frames=args.max_frames,
    )
    print(f"Completed {runs.shape[0]} benchmark runs")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
