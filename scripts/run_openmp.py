#!/usr/bin/env python3
"""Run the shared-memory OpenMP adenylate-kinase analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adk_analysis.openmp import run_openmp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("build/openmp/libadk_openmp.so"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_openmp(
        args.config,
        args.output,
        library_path=args.library,
        threads=args.threads,
        max_frames=args.max_frames,
    )
    print(json.dumps(result["timing"], indent=2, sort_keys=True))
    print(f"OpenMP outputs: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
