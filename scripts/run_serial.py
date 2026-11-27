#!/usr/bin/env python3
"""Run the pure-serial adenylate-kinase trajectory analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adk_analysis.serial import run_serial


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_serial(args.config, args.output, args.max_frames)
    print(json.dumps(result["timing"], indent=2, sort_keys=True))
    print(f"Serial outputs: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
