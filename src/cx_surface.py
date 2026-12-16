"""ChimeraX-only Surface creation and magnet preview helpers."""

import numpy as np

from .core.geom_primitives import _compute_normals_numpy, hex_to_rgba, make_cylinder


def attach_colored_surface(session, name, colored_chunks, parent_model=None):
    """
    Merge [(verts, tris, rgba_u8), ...] into a single ChimeraX Surface model.
    Sets geometry first, then vertex_colors (since set_geometry clears vertex_colors).
    """
    if not colored_chunks:
        return None

    from chimerax.core.models import Surface

    vs, ts, vcs = [], [], []
    v_off = 0
    for v, t, rgba in colored_chunks:
        if v is None or t is None or len(v) == 0 or len(t) == 0:
            continue
        vs.append(np.asarray(v, dtype=np.float32))
        ts.append(np.asarray(t, dtype=np.int32) + v_off)
        vc = np.empty((len(v), 4), dtype=np.uint8)
        vc[:] = np.asarray(rgba, dtype=np.uint8)
        vcs.append(vc)
        v_off += len(v)

    if not vs:
        return None

    all_v = np.vstack(vs)
    all_t = np.vstack(ts)
    all_vc = np.vstack(vcs)

    try:
        from chimerax.surface import calculate_vertex_normals
        norms = calculate_vertex_normals(all_v, all_t)
    except Exception:
        norms = _compute_normals_numpy(all_v, all_t)

    surf = Surface(name, session)
    surf.set_geometry(all_v, norms, all_t)
    surf.vertex_colors = all_vc
    if parent_model is not None:
        session.models.add([surf], parent=parent_model)
    else:
        session.models.add([surf])
    return surf


def clear_magnet_preview(session):
    """Close temporary Print_MagnetPreview models in ChimeraX."""
    to_close = [m for m in session.models.list() if (getattr(m, "name", "") or "") == "Print_MagnetPreview"]
    if to_close:
        session.models.close(to_close)


def preview_magnet_sites_in_chimerax(session, sites, spec, transform_info, parent_model=None):
    """Render magenta preview cylinders spanning both halves at each MagnetSite in ChimeraX."""
    clear_magnet_preview(session)
    if not sites or not transform_info:
        return None

    scale = float(transform_info["scale"])
    xy_center = np.asarray(transform_info["xy_center"], dtype=np.float64)
    z_min = float(transform_info["z_min"])

    def _mm_to_angstrom(pt_mm):
        return np.array([
            pt_mm[0] / scale + xy_center[0],
            pt_mm[1] / scale + xy_center[1],
            pt_mm[2] / scale + z_min,
        ], dtype=np.float64)

    r_a = (0.5 * float(spec.diam_mm) + float(spec.radial_tol_mm)) / scale
    half_len_mm = float(spec.depth_mm) + float(spec.depth_tol_mm)
    rgba = hex_to_rgba("#EC4899")
    chunks = []
    for s in sites:
        p1 = _mm_to_angstrom(s.center_mm - s.normal_a_to_b * half_len_mm)
        p2 = _mm_to_angstrom(s.center_mm + s.normal_a_to_b * half_len_mm)
        cyl = make_cylinder(p1, p2, radius=r_a, segments=18)
        if cyl is not None:
            chunks.append((*cyl, rgba))

    if not chunks:
        return None
    return attach_colored_surface(session, "Print_MagnetPreview", chunks, parent_model=parent_model)
