"""Dataset opening, atom selections, and metadata inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SelectionBundle:
    """MDAnalysis atom groups and C-alpha masks used by all pipelines."""

    protein: Any
    alpha_carbon: Any
    nmp: Any
    lid: Any
    core: Any
    nmp_mask: np.ndarray
    lid_mask: np.ndarray
    core_mask: np.ndarray
    protein_ca_mask: np.ndarray


def open_universe(config: dict[str, Any]) -> Any:
    """Open the configured topology and trajectory with MDAnalysis."""
    try:
        import MDAnalysis as mda
    except ImportError as error:
        raise RuntimeError(
            "MDAnalysis is required. Create/activate the environment from environment.yml."
        ) from error

    topology = Path(config["dataset"]["topology"])
    trajectory = Path(config["dataset"]["trajectory"])
    for path in (topology, trajectory):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required nonempty dataset file not found: {path}")
    return mda.Universe(str(topology), str(trajectory))


def build_selections(universe: Any, config: dict[str, Any]) -> SelectionBundle:
    """Build configured selections and map domains into C-alpha array positions."""
    definitions = config["selections"]
    groups = {name: universe.select_atoms(expression) for name, expression in definitions.items()}
    for name, group in groups.items():
        if group.n_atoms == 0:
            raise ValueError(f"Configured selection {name!r} is empty: {definitions[name]}")

    ca = groups["alpha_carbon"]
    ca_indices = np.asarray(ca.indices, dtype=np.int64)

    def mask_for(group: Any) -> np.ndarray:
        return np.isin(ca_indices, np.asarray(group.indices, dtype=np.int64))

    bundle = SelectionBundle(
        protein=groups["protein"],
        alpha_carbon=ca,
        nmp=groups["nmp"],
        lid=groups["lid"],
        core=groups["core"],
        nmp_mask=mask_for(groups["nmp"]),
        lid_mask=mask_for(groups["lid"]),
        core_mask=mask_for(groups["core"]),
        protein_ca_mask=np.ones(ca.n_atoms, dtype=bool),
    )
    covered = bundle.nmp_mask.astype(int) + bundle.lid_mask + bundle.core_mask
    if not np.all(covered == 1):
        raise ValueError("CORE, NMP, and LID selections must partition the C-alpha atoms")
    return bundle


def inspect_universe(universe: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Return and validate reproducibility metadata for the configured dataset."""
    selections = build_selections(universe, config)
    resids = np.asarray(universe.residues.resids, dtype=np.int64)
    frame_interval_ns = float(config["dataset"]["frame_interval_ns"])
    selection_sizes = {
        "protein": int(selections.protein.n_atoms),
        "alpha_carbon": int(selections.alpha_carbon.n_atoms),
        "nmp": int(selections.nmp.n_atoms),
        "lid": int(selections.lid.n_atoms),
        "core": int(selections.core.n_atoms),
    }
    report: dict[str, Any] = {
        "topology": config["dataset"]["topology"],
        "trajectory": config["dataset"]["trajectory"],
        "frames": int(len(universe.trajectory)),
        "atoms": int(universe.atoms.n_atoms),
        "residues": int(universe.residues.n_residues),
        "segments": int(universe.segments.n_segments),
        "alpha_carbons": int(selections.alpha_carbon.n_atoms),
        "frame_interval_ns": frame_interval_ns,
        "total_recorded_span_ns": (len(universe.trajectory) - 1) * frame_interval_ns,
        "residue_id_min": int(resids.min()),
        "residue_id_max": int(resids.max()),
        "residue_ids": resids.tolist(),
        "selection_expressions": dict(config["selections"]),
        "selection_sizes": selection_sizes,
    }

    expected = config.get("expected", {})
    comparisons = {
        "frames": report["frames"],
        "atoms": report["atoms"],
        "residues": report["residues"],
        "alpha_carbons": report["alpha_carbons"],
    }
    mismatches: list[str] = []
    for key, observed in comparisons.items():
        if key in expected and int(expected[key]) != observed:
            mismatches.append(f"{key}: expected {expected[key]}, observed {observed}")
    for key, observed in selection_sizes.items():
        expected_size = expected.get("selection_sizes", {}).get(key)
        if expected_size is not None and int(expected_size) != observed:
            mismatches.append(
                f"selection {key}: expected {expected_size}, observed {observed}"
            )
    report["expected_values_match"] = not mismatches
    report["mismatches"] = mismatches
    if mismatches:
        raise ValueError("Dataset inspection failed: " + "; ".join(mismatches))
    return report
