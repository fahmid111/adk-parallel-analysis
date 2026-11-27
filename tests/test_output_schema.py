from pathlib import Path

import numpy as np
import pandas as pd

from adk_analysis.outputs import (
    RG_COLUMNS,
    RMSD_COLUMNS,
    RMSF_COLUMNS,
    write_analysis_outputs,
)


def write_example_output(path: Path) -> None:
    frames = np.asarray([0, 1], dtype=np.int64)
    rmsd_values = {
        "core": np.asarray([0.0, 0.1]),
        "nmp": np.asarray([0.0, 0.2]),
        "lid": np.asarray([0.0, 0.3]),
        "protein_ca": np.asarray([0.0, 0.15]),
    }
    write_analysis_outputs(
        path,
        frames=frames,
        frame_interval_ns=0.240,
        rmsd_values=rmsd_values,
        radius_of_gyration_values=np.asarray([10.0, 10.1]),
        rmsf_values=np.asarray([0.1, 0.2, 0.3]),
        resids=np.asarray([1, 30, 122]),
        resnames=np.asarray(["MET", "VAL", "ALA"]),
        metadata={"test": True},
    )


def test_required_output_schemas_and_files(tmp_path: Path) -> None:
    write_example_output(tmp_path)
    assert list(pd.read_csv(tmp_path / "rmsd.csv").columns) == RMSD_COLUMNS
    assert list(pd.read_csv(tmp_path / "radius_of_gyration.csv").columns) == RG_COLUMNS
    assert list(pd.read_csv(tmp_path / "rmsf.csv").columns) == RMSF_COLUMNS
    assert (tmp_path / "metadata.json").is_file()
