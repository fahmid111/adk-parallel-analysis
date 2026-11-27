#!/usr/bin/env python3
"""Run the MPI frame-decomposed adenylate-kinase trajectory analysis."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    program_start = time.perf_counter()

    import mpi4py

    mpi4py.rc.initialize = False
    mpi4py.rc.finalize = False
    from mpi4py import MPI

    initialization_start = time.perf_counter()
    if not MPI.Is_initialized():
        MPI.Init()
    initialization_s = time.perf_counter() - initialization_start
    comm = MPI.COMM_WORLD

    try:
        from adk_analysis.parallel import run_parallel

        result = run_parallel(
            args.config,
            args.output,
            comm=comm,
            mpi=MPI,
            max_frames=args.max_frames,
            mpi_initialization_s=initialization_s,
            program_start=program_start,
        )
        if comm.Get_rank() == 0 and result is not None:
            print(json.dumps(result["timing"], indent=2, sort_keys=True))
            print(f"MPI outputs: {args.output.resolve()}")
    except BaseException:
        traceback.print_exc()
        comm.Abort(1)
        return 1
    finally:
        if MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.Finalize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
