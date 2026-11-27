from pathlib import Path

from adk_analysis.validation import validate_outputs
from test_output_schema import write_example_output


def test_identical_serial_and_mpi_outputs_pass(tmp_path: Path) -> None:
    serial = tmp_path / "serial"
    mpi = tmp_path / "mpi"
    report_dir = tmp_path / "validation"
    write_example_output(serial)
    write_example_output(mpi)
    report = validate_outputs(serial, mpi, report_dir)
    assert report["passed"].all()
    assert (report_dir / "validation_summary.csv").is_file()
    assert (report_dir / "validation_summary.json").is_file()
