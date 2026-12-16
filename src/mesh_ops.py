"""Compatibility re-export shim for `.core.mesh_ops`."""

from .core.mesh_ops import (
    PRINTER_BEDS,
    analyze_printability,
    clean_mesh,
    estimate_max_flat_mm,
    process_parts,
    remove_interior_cavities,
    scale_parts_to_mm,
    subdivide_for_smoothness,
)

__all__ = [
    "PRINTER_BEDS",
    "analyze_printability",
    "clean_mesh",
    "estimate_max_flat_mm",
    "process_parts",
    "remove_interior_cavities",
    "scale_parts_to_mm",
    "subdivide_for_smoothness",
]
