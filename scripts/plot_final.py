#!/usr/bin/env python3
"""Generate final scientific and performance figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from adk_analysis.final_plotting import generate_final_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = generate_final_figures(args.results, args.benchmarks, args.output)
    print("Generated figures:")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
