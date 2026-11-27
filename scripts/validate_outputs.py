#!/usr/bin/env python3
"""Validate one analysis implementation against a reference output."""

from __future__ import annotations

import argparse
from pathlib import Path

from adk_analysis.validation import validate_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-label", default="serial")
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_outputs(
        args.reference,
        args.candidate,
        args.output,
        reference_label=args.reference_label,
        candidate_label=args.candidate_label,
    )
    print(report.to_string(index=False))
    print(
        f"All {report.shape[0]} {args.reference_label}/{args.candidate_label} "
        "validation checks passed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
