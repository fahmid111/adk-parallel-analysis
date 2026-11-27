"""Typed ctypes wrapper around the project's compiled OpenMP kernels."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


class OpenMPBackend:
    """Load and call the C/OpenMP numerical backend."""

    def __init__(self, library_path: str | Path, threads: int) -> None:
        path = Path(library_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"OpenMP library not found: {path}. Run scripts/build_openmp.py first."
            )
        if threads <= 0:
            raise ValueError("OpenMP thread count must be positive")
        self.path = path
        self._library = ctypes.CDLL(str(path))
        self._configure_signatures()
        self._library.adk_openmp_set_threads(int(threads))
        self.requested_threads = int(threads)
        self.effective_threads = int(self._library.adk_openmp_effective_threads())
        self.openmp_version = int(self._library.adk_openmp_version())
        if self.effective_threads != self.requested_threads:
            raise RuntimeError(
                "OpenMP runtime did not honor the requested thread count: "
                f"requested {self.requested_threads}, got {self.effective_threads}"
            )

    def _configure_signatures(self) -> None:
        double_pointer = ctypes.POINTER(ctypes.c_double)
        byte_pointer = ctypes.POINTER(ctypes.c_uint8)
        integer = ctypes.c_int64

        self._library.adk_openmp_version.argtypes = []
        self._library.adk_openmp_version.restype = ctypes.c_int
        self._library.adk_openmp_set_threads.argtypes = [ctypes.c_int]
        self._library.adk_openmp_set_threads.restype = None
        self._library.adk_openmp_effective_threads.argtypes = []
        self._library.adk_openmp_effective_threads.restype = ctypes.c_int
        self._library.adk_rmsd_batch.argtypes = [
            double_pointer,
            double_pointer,
            byte_pointer,
            integer,
            integer,
            integer,
            double_pointer,
        ]
        self._library.adk_rmsd_batch.restype = None
        self._library.adk_radius_of_gyration_batch.argtypes = [
            double_pointer,
            double_pointer,
            integer,
            integer,
            double_pointer,
        ]
        self._library.adk_radius_of_gyration_batch.restype = None
        self._library.adk_rmsf_batch.argtypes = [
            double_pointer,
            integer,
            integer,
            double_pointer,
        ]
        self._library.adk_rmsf_batch.restype = None

    @staticmethod
    def _double(values: ArrayLike, ndim: int, name: str) -> FloatArray:
        array = np.ascontiguousarray(values, dtype=np.float64)
        if array.ndim != ndim or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
        return array

    @staticmethod
    def _double_pointer(array: FloatArray) -> ctypes.POINTER(ctypes.c_double):
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def rmsd_batch(
        self,
        aligned_coordinates: ArrayLike,
        reference_coordinates: ArrayLike,
        group_masks: ArrayLike,
    ) -> FloatArray:
        aligned = self._double(aligned_coordinates, 3, "aligned coordinates")
        reference = self._double(reference_coordinates, 2, "reference coordinates")
        masks = np.ascontiguousarray(group_masks, dtype=np.uint8)
        if aligned.shape[1:] != reference.shape or reference.shape[1] != 3:
            raise ValueError("RMSD coordinate shapes are inconsistent")
        if masks.ndim != 2 or masks.shape[1] != reference.shape[0]:
            raise ValueError("group masks must have shape (groups, atoms)")
        if np.any(masks.sum(axis=1) == 0):
            raise ValueError("every RMSD group must contain at least one atom")
        output = np.empty((aligned.shape[0], masks.shape[0]), dtype=np.float64)
        self._library.adk_rmsd_batch(
            self._double_pointer(aligned),
            self._double_pointer(reference),
            masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            aligned.shape[0],
            aligned.shape[1],
            masks.shape[0],
            self._double_pointer(output),
        )
        return output

    def radius_of_gyration_batch(
        self,
        coordinates: ArrayLike,
        masses: ArrayLike,
    ) -> FloatArray:
        coordinate_array = self._double(coordinates, 3, "protein coordinates")
        mass_array = self._double(masses, 1, "masses")
        if coordinate_array.shape[2] != 3 or mass_array.shape != (coordinate_array.shape[1],):
            raise ValueError("radius-of-gyration coordinate and mass shapes are inconsistent")
        if np.any(mass_array <= 0):
            raise ValueError("masses must be positive")
        output = np.empty(coordinate_array.shape[0], dtype=np.float64)
        self._library.adk_radius_of_gyration_batch(
            self._double_pointer(coordinate_array),
            self._double_pointer(mass_array),
            coordinate_array.shape[0],
            coordinate_array.shape[1],
            self._double_pointer(output),
        )
        return output

    def rmsf_batch(self, coordinates: ArrayLike) -> FloatArray:
        coordinate_array = self._double(coordinates, 3, "C-alpha coordinates")
        if coordinate_array.shape[2] != 3:
            raise ValueError("C-alpha coordinates must have shape (frames, atoms, 3)")
        output = np.empty(coordinate_array.shape[1], dtype=np.float64)
        self._library.adk_rmsf_batch(
            self._double_pointer(coordinate_array),
            coordinate_array.shape[0],
            coordinate_array.shape[1],
            self._double_pointer(output),
        )
        return output
