"""Balanced contiguous frame decomposition for MPI ranks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameBlock:
    """Half-open range of positions in a selected-frame array."""

    start: int
    stop: int

    @property
    def count(self) -> int:
        return self.stop - self.start


def decompose_frames(n_frames: int, n_processes: int, rank: int) -> FrameBlock:
    """Return a balanced contiguous block using quotient/remainder decomposition."""
    if n_frames < 0:
        raise ValueError("n_frames must be nonnegative")
    if n_processes <= 0:
        raise ValueError("n_processes must be positive")
    if not 0 <= rank < n_processes:
        raise ValueError("rank must satisfy 0 <= rank < n_processes")

    base = n_frames // n_processes
    remainder = n_frames % n_processes
    local_count = base + (1 if rank < remainder else 0)
    local_start = rank * base + min(rank, remainder)
    return FrameBlock(local_start, local_start + local_count)


def all_blocks(n_frames: int, n_processes: int) -> list[FrameBlock]:
    """Return blocks for every rank."""
    return [decompose_frames(n_frames, n_processes, rank) for rank in range(n_processes)]
