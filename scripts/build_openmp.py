#!/usr/bin/env python3
"""Compile the project's C/OpenMP kernels into a shared library."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "src/adk_analysis/openmp_kernels.c",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "build/openmp/libadk_openmp.so",
    )
    parser.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    compiler = shutil.which(args.cc)
    if compiler is None:
        raise RuntimeError(f"C compiler not found: {args.cc}")
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"OpenMP source not found: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    command = [
        compiler,
        "-O3",
        "-std=c11",
        "-fPIC",
        "-fopenmp",
        "-Wall",
        "-Wextra",
        "-shared",
        str(source),
        "-o",
        str(temporary),
        "-lm",
    ]
    subprocess.run(command, check=True)
    os.replace(temporary, output)

    library = ctypes.CDLL(str(output))
    library.adk_openmp_version.restype = ctypes.c_int
    version = int(library.adk_openmp_version())
    if version <= 0:
        raise RuntimeError("Compiled library did not report OpenMP support")
    report = {
        "compiler": compiler,
        "openmp_macro": version,
        "output": str(output),
        "source": str(source),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
