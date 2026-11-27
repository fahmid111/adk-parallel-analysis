#!/usr/bin/env python3
"""Summarize and plot a repeated full-trajectory scaling benchmark."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"openmp": "#009E73", "mpi": "#0072B2"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--expected-repetitions", type=int, default=10)
    parser.add_argument("--expected-frames", type=int, default=4187)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    return parser.parse_args()


def save_figure(figure: plt.Figure, base: Path) -> list[str]:
    paths: list[str] = []
    for extension in ("png", "pdf"):
        path = base.with_suffix(f".{extension}")
        figure.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(str(path))
    plt.close(figure)
    return paths


def validate_coverage(
    runs: pd.DataFrame,
    per_repetition: pd.DataFrame,
    expected_repetitions: int,
    expected_frames: int,
    workers: list[int],
) -> None:
    expected_workers = {
        "serial": {1},
        "openmp": set(workers),
        "mpi": set(workers),
    }
    if set(runs["method"]) != set(expected_workers):
        raise RuntimeError("benchmark methods are incomplete")
    expected_repetition_set = set(range(1, expected_repetitions + 1))
    for method, method_workers in expected_workers.items():
        observed_workers = set(runs.loc[runs["method"] == method, "workers"])
        if observed_workers != method_workers:
            raise RuntimeError(
                f"{method} workers are incomplete: expected {sorted(method_workers)}, "
                f"observed {sorted(observed_workers)}"
            )
        for worker in method_workers:
            selected = runs.loc[
                (runs["method"] == method) & (runs["workers"] == worker)
            ]
            observed_repetitions = set(selected["repetition"])
            if observed_repetitions != expected_repetition_set:
                raise RuntimeError(
                    f"{method}-{worker} repetitions are incomplete: "
                    f"{sorted(observed_repetitions)}"
                )
            if not (selected["frames"] == expected_frames).all():
                raise RuntimeError(f"{method}-{worker} did not analyze all frames")
            for output in selected["output_directory"]:
                timing = Path(output) / "timing.json"
                metadata = Path(output) / "metadata.json"
                if not timing.is_file() or not metadata.is_file():
                    raise RuntimeError(f"missing retained output metadata in {output}")
                with timing.open(encoding="utf-8") as handle:
                    if int(json.load(handle)["frames"]) != expected_frames:
                        raise RuntimeError(f"incorrect timing frame count in {timing}")
                with metadata.open(encoding="utf-8") as handle:
                    if int(json.load(handle)["frames_analyzed"]) != expected_frames:
                        raise RuntimeError(f"incorrect metadata frame count in {metadata}")

    if per_repetition.shape[0] != runs.shape[0]:
        raise RuntimeError("per-repetition efficiency table does not cover every run")
    numeric = per_repetition[["speedup", "efficiency", "efficiency_percent"]]
    if not np.isfinite(numeric.to_numpy()).all():
        raise RuntimeError("non-finite speedup or efficiency was reported")


def generate_figures(
    per_repetition: pd.DataFrame, summary: pd.DataFrame, destination: Path
) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    serial = summary.loc[summary["method"] == "serial"]
    if not serial.empty:
        axis.errorbar(
            serial["workers"],
            serial["analysis_s_mean"],
            yerr=serial["analysis_s_std"].fillna(0),
            marker="D",
            linestyle="none",
            capsize=4,
            color="#4D4D4D",
            label="Serial reference",
        )
    for method in ("openmp", "mpi"):
        selected = summary.loc[summary["method"] == method].sort_values("workers")
        axis.errorbar(
            selected["workers"],
            selected["analysis_s_mean"],
            yerr=selected["analysis_s_std"].fillna(0),
            marker="o",
            capsize=4,
            color=COLORS[method],
            label=method.upper(),
        )
    axis.set(
        xlabel="Threads or MPI ranks",
        ylabel="Mean analysis time (s)",
        title="Fixed-size strong scaling: runtime (error bars: SD)",
        xticks=sorted(summary["workers"].unique()),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    generated += save_figure(figure, destination / "00_average_runtime")

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axis, method in zip(axes, ("openmp", "mpi"), strict=True):
        subset = per_repetition.loc[per_repetition["method"] == method]
        for worker in sorted(subset["workers"].unique()):
            if int(worker) == 1:
                continue
            selected = subset.loc[subset["workers"] == worker].sort_values("repetition")
            axis.plot(
                selected["repetition"],
                selected["efficiency_percent"],
                marker="o",
                linewidth=1.3,
                label=f"{int(worker)} workers",
            )
        axis.axhline(100, linestyle="--", color="#777777", linewidth=1)
        axis.set(
            xlabel="Repetition",
            title=method.upper(),
            xticks=sorted(subset["repetition"].unique()),
        )
        axis.grid(alpha=0.2)
        if method == "openmp":
            axis.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.98, 0.94))
        else:
            axis.legend(frameon=False)
    axes[0].set_ylabel("Parallel efficiency (%)")
    figure.suptitle("Full-trajectory efficiency for every repetition")
    generated += save_figure(figure, destination / "01_efficiency_by_repetition")

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for method in ("openmp", "mpi"):
        selected = summary.loc[summary["method"] == method].sort_values("workers")
        axis.errorbar(
            selected["workers"],
            selected["efficiency_percent_mean"],
            yerr=selected["efficiency_percent_std"].fillna(0),
            marker="o",
            capsize=4,
            color=COLORS[method],
            label=method.upper(),
        )
    axis.axhline(100, linestyle="--", color="#777777", linewidth=1, label="Ideal")
    axis.set(
        xlabel="Workers",
        ylabel="Mean parallel efficiency (%)",
        title="Mean efficiency across retained repetitions (error bars: SD)",
        xticks=sorted(summary["workers"].unique()),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    generated += save_figure(figure, destination / "02_average_efficiency")

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    maximum_workers = int(summary["workers"].max())
    ideal = np.arange(1, maximum_workers + 1)
    axis.plot(ideal, ideal, "--", color="#777777", label="Ideal")
    for method in ("openmp", "mpi"):
        selected = summary.loc[summary["method"] == method].sort_values("workers")
        axis.errorbar(
            selected["workers"],
            selected["speedup_mean"],
            yerr=selected["speedup_std"].fillna(0),
            marker="o",
            capsize=4,
            color=COLORS[method],
            label=method.upper(),
        )
    axis.set(
        xlabel="Workers",
        ylabel="Mean speedup relative to one worker",
        title="Mean speedup across retained repetitions (error bars: SD)",
        xticks=sorted(summary["workers"].unique()),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    generated += save_figure(figure, destination / "03_average_speedup")
    return generated


def main() -> int:
    args = parse_args()
    destination = args.benchmarks.resolve()
    runs = pd.read_csv(destination / "benchmark_runs.csv")
    per_repetition = pd.read_csv(destination / "efficiency_by_repetition.csv")
    summary = pd.read_csv(destination / "efficiency_summary.csv")
    validate_coverage(
        runs,
        per_repetition,
        args.expected_repetitions,
        args.expected_frames,
        args.workers,
    )
    figures = generate_figures(per_repetition, summary, destination / "figures")
    completion = {
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "frames_per_run": args.expected_frames,
        "repetitions_per_configuration": args.expected_repetitions,
        "benchmark_runs": int(runs.shape[0]),
        "methods": sorted(runs["method"].unique()),
        "workers": {
            method: sorted(
                int(value) for value in runs.loc[runs["method"] == method, "workers"].unique()
            )
            for method in sorted(runs["method"].unique())
        },
        "figures": figures,
    }
    with (destination / "benchmark_complete.json").open("w", encoding="utf-8") as handle:
        json.dump(completion, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Validated {runs.shape[0]} full-trajectory benchmark runs")
    print(f"Completion record: {destination / 'benchmark_complete.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
