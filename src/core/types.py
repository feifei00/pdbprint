"""Core host-agnostic data structures for PDBPrint."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PartMesh:
    """Printable triangle mesh part in millimeters (or unit specified by pipeline stage)."""

    name: str
    vertices: np.ndarray  # float64/float32 (N, 3)
    triangles: np.ndarray  # int32 (M, 3)
    tri_rgb: np.ndarray  # uint8 (M, 3)
