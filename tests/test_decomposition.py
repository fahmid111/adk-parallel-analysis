import pytest

from adk_analysis.decomposition import all_blocks, decompose_frames


@pytest.mark.parametrize("n_frames,n_processes", [(50, 2), (53, 4), (3, 8), (0, 4)])
def test_exact_coverage_without_overlap(n_frames: int, n_processes: int) -> None:
    blocks = all_blocks(n_frames, n_processes)
    covered = [position for block in blocks for position in range(block.start, block.stop)]
    assert covered == list(range(n_frames))
    counts = [block.count for block in blocks]
    assert max(counts, default=0) - min(counts, default=0) <= 1


def test_remainder_goes_to_low_ranks() -> None:
    assert [block.count for block in all_blocks(10, 3)] == [4, 3, 3]
    assert decompose_frames(10, 3, 1).start == 4


@pytest.mark.parametrize(
    "arguments",
    [(-1, 2, 0), (3, 0, 0), (3, 2, -1), (3, 2, 2)],
)
def test_invalid_decomposition_inputs(arguments: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        decompose_frames(*arguments)
