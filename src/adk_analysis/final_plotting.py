"""Publication-oriented scientific and three-method performance figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"serial": "#4D4D4D", "openmp": "#009E73", "mpi": "#0072B2"}


def _save(figure: plt.Figure, output_base: Path) -> list[str]:
    paths: list[str] = []
    for extension in ("png", "pdf"):
        path = output_base.with_suffix(f".{extension}")
        figure.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(str(path))
    plt.close(figure)
    return paths


def generate_final_figures(
    results_dir: str | Path,
    benchmark_dir: str | Path | None,
    output_dir: str | Path,
) -> list[str]:
    """Generate scientific figures and optional performance figures."""
    results = Path(results_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    rmsd = pd.read_csv(results / "rmsd.csv")
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    for column, label, color in (
        ("core_rmsd_A", "CORE", "#4D4D4D"),
        ("nmp_rmsd_A", "NMP", "#E69F00"),
        ("lid_rmsd_A", "LID", "#D55E00"),
        ("protein_ca_rmsd_A", "Protein Cα", "#0072B2"),
    ):
        axis.plot(rmsd["time_ns"], rmsd[column], label=label, color=color, linewidth=1)
    axis.set(xlabel="Simulation time (ns)", ylabel="RMSD (Å)", title="Adenylate kinase RMSD")
    axis.legend(frameon=False, ncol=2)
    axis.grid(alpha=0.2)
    generated += _save(figure, destination / "01_rmsd")

    rg = pd.read_csv(results / "radius_of_gyration.csv")
    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    axis.plot(rg["time_ns"], rg["radius_of_gyration_A"], color="#009E73", linewidth=1)
    axis.set(
        xlabel="Simulation time (ns)",
        ylabel="Radius of gyration (Å)",
        title="Protein compactness",
    )
    axis.grid(alpha=0.2)
    generated += _save(figure, destination / "02_radius_of_gyration")

    rmsf = pd.read_csv(results / "rmsf.csv")
    figure, axis = plt.subplots(figsize=(9, 4.8))
    axis.plot(rmsf["resid"], rmsf["rmsf_A"], color="#333333", linewidth=1)
    axis.axvspan(30, 59, color="#E69F00", alpha=0.22, label="NMP")
    axis.axvspan(122, 159, color="#D55E00", alpha=0.20, label="LID")
    axis.set(xlabel="Residue number", ylabel="Cα RMSF (Å)", title="Per-residue flexibility")
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    generated += _save(figure, destination / "03_rmsf_domains")

    if benchmark_dir is None:
        return generated
    benchmarks = Path(benchmark_dir)

    summary = pd.read_csv(benchmarks / "benchmark_summary.csv")
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for method in ("serial", "openmp", "mpi"):
        subset = summary.loc[summary["method"] == method].sort_values("workers")
        if subset.empty:
            continue
        axis.plot(
            subset["workers"],
            subset["analysis_s_median"],
            marker="o",
            color=COLORS[method],
            label=method.upper(),
        )
    axis.set(xlabel="Workers", ylabel="Median analysis time (s)", title="Runtime scaling")
    axis.set_xticks(sorted(summary["workers"].unique()))
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    generated += _save(figure, destination / "04_runtime")

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    maximum_workers = int(summary["workers"].max())
    ideal = np.arange(1, maximum_workers + 1)
    axis.plot(ideal, ideal, "--", color="#777777", label="Ideal")
    for method in ("openmp", "mpi"):
        subset = summary.loc[summary["method"] == method].sort_values("workers")
        if subset.empty:
            continue
        axis.plot(
            subset["workers"],
            subset["speedup"],
            marker="o",
            color=COLORS[method],
            label=method.upper(),
        )
    axis.set(xlabel="Workers", ylabel="Speedup relative to one worker", title="Parallel speedup")
    axis.set_xticks(sorted(summary["workers"].unique()))
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    generated += _save(figure, destination / "05_speedup")

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for method in ("openmp", "mpi"):
        subset = summary.loc[summary["method"] == method].sort_values("workers")
        if subset.empty:
            continue
        axis.plot(
            subset["workers"],
            subset["efficiency"],
            marker="o",
            color=COLORS[method],
            label=method.upper(),
        )
    axis.axhline(1.0, linestyle="--", color="#777777", linewidth=1)
    axis.set(
        xlabel="Workers",
        ylabel="Parallel efficiency",
        title="Parallel efficiency",
        ylim=(0, max(1.05, float(summary["efficiency"].max()) * 1.05)),
    )
    axis.set_xticks(sorted(summary["workers"].unique()))
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    generated += _save(figure, destination / "06_efficiency")

    runs = pd.read_csv(benchmarks / "benchmark_runs.csv")
    selected_rows: list[pd.DataFrame] = []
    for method in ("serial", "openmp", "mpi"):
        subset = runs.loc[runs["method"] == method]
        if subset.empty:
            continue
        worker_count = int(subset["workers"].max())
        medians = (
            subset.loc[subset["workers"] == worker_count]
            .groupby(["method", "workers"], as_index=False)[
                ["open_s", "read_s", "compute_s", "communication_s", "write_s"]
            ]
            .median()
        )
        selected_rows.append(medians)
    breakdown = pd.concat(selected_rows, ignore_index=True)
    labels = [f"{row.method.upper()}-{int(row.workers)}" for row in breakdown.itertuples()]
    components = ["open_s", "read_s", "compute_s", "communication_s", "write_s"]
    component_labels = ["Open", "Read", "Compute", "Communicate", "Write"]
    x = np.arange(len(breakdown))
    width = 0.15
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    for index, (component, label) in enumerate(zip(components, component_labels, strict=True)):
        axis.bar(x + (index - 2) * width, breakdown[component], width, label=label)
    axis.set(
        xlabel="Method and workers",
        ylabel="Median reported phase time (s)",
        title="Timing phases (independent timers; not additive)",
    )
    axis.set_xticks(x, labels)
    axis.legend(frameon=False, ncol=3)
    axis.grid(axis="y", alpha=0.2)
    generated += _save(figure, destination / "07_timing_breakdown")
    return generated
