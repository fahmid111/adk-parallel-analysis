import pytest

from adk_analysis.decomposition import decompose_frames


@pytest.mark.mpi
def test_two_rank_world_and_decomposition() -> None:
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("launch with mpiexec -n 2 pytest -q -m mpi")
    block = decompose_frames(50, comm.Get_size(), comm.Get_rank())
    blocks = comm.gather((block.start, block.stop), root=0)
    if comm.Get_rank() == 0:
        covered = [position for start, stop in blocks for position in range(start, stop)]
        assert covered == list(range(50))
