"""Compatibility re-export shim for `.core.geom_primitives` + `.cx_surface`."""

from .core.geom_primitives import (
    _compute_normals_numpy,
    _orthonormal_basis,
    hex_to_rgba,
    make_cylinder,
    make_ring,
    make_sphere,
    make_torus_with_spokes,
)
from .cx_surface import attach_colored_surface

__all__ = [
    "_compute_normals_numpy",
    "_orthonormal_basis",
    "attach_colored_surface",
    "hex_to_rgba",
    "make_cylinder",
    "make_ring",
    "make_sphere",
    "make_torus_with_spokes",
]
