#!/usr/bin/env python3
"""Inspect and validate trajectory metadata and configured atom selections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adk_analysis.config import load_config
from adk_analysis.dataset import inspect_universe, open_universe
from adk_analysis.outputs import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/dataset_inspection.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = inspect_universe(open_universe(config), config)
    write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote dataset inspection: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
