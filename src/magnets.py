"""Compatibility re-export shim for `.core.magnets` + ChimeraX preview helpers."""

from .core.magnets import (
    MagnetSite,
    MagnetSpec,
    apply_magnet_holes,
    find_interface_magnet_sites,
    has_manifold3d,
    make_chamfered_hole_mesh,
    split_parts_with_plane,
)
from .cx_surface import clear_magnet_preview, preview_magnet_sites_in_chimerax

__all__ = [
    "MagnetSite",
    "MagnetSpec",
    "apply_magnet_holes",
    "clear_magnet_preview",
    "find_interface_magnet_sites",
    "has_manifold3d",
    "make_chamfered_hole_mesh",
    "preview_magnet_sites_in_chimerax",
    "split_parts_with_plane",
]
