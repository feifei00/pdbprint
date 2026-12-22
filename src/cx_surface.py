"""ChimeraX-only Surface creation and magnet preview helpers."""

import math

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


def compute_ses_surface_staged(
    xyz,
    radii,
    probe_radius=1.4,
    grid_spacing=0.5,
    max_voxels=120_000_000,
    progress_cb=None,
    cancel_event=None,
):
    """
    Compute a solvent-excluded molecular surface (SES) using ChimeraX's C++ grid/contour
    routines across cancellable, progress-reporting stages off the Qt GUI thread.
    Returns `(verts_f32, normals_f32, tris_i32, used_grid_spacing)`.
    """
    coords = np.asarray(xyz, dtype=np.float32)
    rad = np.asarray(radii, dtype=np.float32)
    if len(coords) == 0:
        raise ValueError("No valid atoms provided for surface generation.")

    xyz_min = coords.min(axis=0)
    xyz_max = coords.max(axis=0)
    probe = max(0.0, float(probe_radius))
    s = max(0.15, float(grid_spacing))
    r_max = float(rad.max())
    pad = 2.0 * probe + r_max + s

    shape = [int(math.ceil((xyz_max[a] - xyz_min[a] + 2.0 * pad) / s)) for a in (2, 1, 0)]
    total_voxels = int(shape[0]) * int(shape[1]) * int(shape[2])
    if total_voxels > int(max_voxels):
        s = float(s * ((float(total_voxels) / float(max_voxels)) ** (1.0 / 3.0)))
        pad = 2.0 * probe + r_max + s
        shape = [int(math.ceil((xyz_max[a] - xyz_min[a] + 2.0 * pad) / s)) for a in (2, 1, 0)]

    def _chk():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Operation cancelled")

    def _prog(pct, key):
        if progress_cb is not None:
            progress_cb(pct, key)

    _chk()
    try:
        from chimerax.geometry import Place, find_closest_points
        from chimerax.map import contour_surface, sphere_surface_distance
        from chimerax.surface._surface import connected_pieces
        from chimerax.surface.split import reduce_geometry
    except ImportError:
        _prog(15, "stage_fuse_sas")
        from chimerax.surface.gridsurf import ses_surface_geometry
        va, na, ta = ses_surface_geometry(coords, rad, probe, s)
        _chk()
        return va, na, ta, s

    origin = [float(x) - pad for x in xyz_min]
    max_index_range = 2

    _prog(10, "stage_fuse_sas")
    matrix = np.empty(shape, np.float32)
    matrix[:, :, :] = max_index_range
    xyz_to_ijk_tf = Place((
        (1.0 / s, 0.0, 0.0, -origin[0] / s),
        (0.0, 1.0 / s, 0.0, -origin[1] / s),
        (0.0, 0.0, 1.0 / s, -origin[2] / s),
    ))
    ijk = coords.copy()
    xyz_to_ijk_tf.transform_points(ijk, in_place=True)
    ri = (rad + np.float32(probe)) / np.float32(s)
    sphere_surface_distance(ijk, ri, max_index_range, matrix)
    _chk()

    _prog(32, "stage_fuse_contour")
    sas_va, sas_ta, sas_na = contour_surface(matrix, 0, cap_faces=False, calculate_normals=True)
    _chk()
    if probe <= 0.0:
        xyz_to_ijk_tf.inverse().transform_points(sas_va, in_place=True)
        return sas_va, sas_na, sas_ta, s

    _prog(52, "stage_fuse_ses")
    matrix[:, :, :] = max_index_range
    rp = np.full((len(sas_va),), np.float32(probe / s), dtype=np.float32)
    sphere_surface_distance(sas_va, rp, max_index_range, matrix)
    ses_va, ses_ta, ses_na = contour_surface(matrix, 0, cap_faces=False, calculate_normals=True)
    xyz_to_ijk_tf.inverse().transform_points(ses_va, in_place=True)
    _chk()

    _prog(76, "stage_fuse_prune")
    vtilist = connected_pieces(ses_ta)
    if vtilist:
        vc0 = np.array([ses_va[vi[0], :] for vi, _ in vtilist], dtype=np.float32)
        i1, _i2, n1 = find_closest_points(vc0, coords, 1.5 * probe + r_max)
        if len(i1) > 0:
            dxyz = coords[n1] - vc0[i1]
            adist = np.sqrt((dxyz * dxyz).sum(axis=1)) - rad[n1]
            ikeep = i1[adist < 1.5 * probe]
            if len(ikeep) > 0:
                keepv = np.concatenate([vtilist[i][0] for i in ikeep])
                keept = np.concatenate([vtilist[i][1] for i in ikeep])
                va, na, ta = reduce_geometry(ses_va, ses_na, ses_ta, keepv, keept)
                _chk()
                return va, na, ta, s

    _chk()
    return ses_va, ses_na, ses_ta, s


def compute_auto_grid_spacing(
    xyz,
    target_longest_mm=120.0,
    scale_mm_per_angstrom=None,
    engine="gaussian",
    resolution=3.0,
):
    """Compute a 0.4 mm nozzle-matched grid spacing (in Å) from structure extent and target print scale."""
    coords = np.asarray(xyz, dtype=np.float32)
    if len(coords) == 0:
        return 0.65 if engine == "gaussian" else 0.50
    extent_a = max(1.0, float(np.max(coords.max(axis=0) - coords.min(axis=0))))
    if scale_mm_per_angstrom is not None and float(scale_mm_per_angstrom) > 0.0:
        scale = float(scale_mm_per_angstrom)
    else:
        scale = float(target_longest_mm or 120.0) / extent_a
    nozzle_grid_a = 0.35 / max(scale, 1e-4)
    if engine == "gaussian":
        g = min(nozzle_grid_a, max(0.35, float(resolution) / 3.2))
        g = max(0.35, min(1.50, g))
    else:
        g = max(0.35, min(1.20, nozzle_grid_a))
    return round(float(g), 2)


def compute_gaussian_surface_staged(
    xyz,
    resolution=3.0,
    grid_spacing=0.8,
    max_voxels=120_000_000,
    progress_cb=None,
    cancel_event=None,
):
    """
    Compute a smooth, 1-pass Gaussian molecular print surface using ChimeraX's C++ molmap
    routines off the Qt GUI thread. Returns `(verts_f32, normals_f32, tris_i32, used_grid_spacing)`.
    """
    coords = np.asarray(xyz, dtype=np.float32)
    if len(coords) == 0:
        raise ValueError("No valid atoms provided for surface generation.")

    res = max(1.5, float(resolution))
    s = max(0.20, float(grid_spacing))
    pad = 3.0 * res
    xyz_min = coords.min(axis=0)
    xyz_max = coords.max(axis=0)
    shape = [int(math.ceil((xyz_max[a] - xyz_min[a] + 2.0 * pad) / s)) for a in (2, 1, 0)]
    total_voxels = int(shape[0]) * int(shape[1]) * int(shape[2])
    if total_voxels > int(max_voxels):
        s = float(s * ((float(total_voxels) / float(max_voxels)) ** (1.0 / 3.0)))

    def _chk():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Operation cancelled")

    def _prog(pct, key):
        if progress_cb is not None:
            progress_cb(pct, key)

    _chk()
    try:
        from chimerax.geometry import vector
        from chimerax.map import contour_surface
        from chimerax.map.molmap import add_gaussians, bounding_grid
        from chimerax.map_data import interpolate_volume_data
    except ImportError:
        _prog(20, "stage_fuse_gauss")
        from chimerax.surface.gaussian import gaussian_surface
        weights = np.ones(len(coords), dtype=np.float32)
        va, na, ta, _ = gaussian_surface(coords, weights, res, grid_spacing=s)
        _chk()
        return va, na, ta, s

    _prog(15, "stage_fuse_gauss")
    sdev = res / (math.pi * math.sqrt(2.0))
    grid = bounding_grid(coords, s, pad)
    weights = np.ones(len(coords), dtype=np.float32)
    add_gaussians(grid, coords, weights, sdev, 5)
    _chk()

    _prog(50, "stage_fuse_contour")
    m = grid.full_matrix()
    mxyz, _ = interpolate_volume_data(coords, grid.xyz_to_ijk_transform, m)
    # 0.28 * min(mxyz) slightly inflates the Gaussian isosurface to fill sponge-like micro-holes at 3 Å without blurring.
    level = 0.28 * float(np.min(mxyz)) if len(mxyz) > 0 else 0.0
    if not math.isfinite(level) or level <= 0.0:
        level = max(0.5 * float(np.max(m)), 1e-4)
    va, ta, na = contour_surface(m, level, cap_faces=True, calculate_normals=True)

    tf = grid.ijk_to_xyz_transform
    tf.transform_points(va, in_place=True)
    tf.transform_normals(na, in_place=True)
    vector.normalize_vectors(na)
    _chk()
    return va, na, ta, s


def project_atom_colors_to_vertices(
    verts,
    atom_xyz,
    atom_rgba,
    zone_dist=6.0,
    far_rgba=(200, 200, 200, 255),
):
    """Project nearest atom RGBA colors onto surface vertices using multi-threaded cKDTree."""
    v_arr = np.asarray(verts, dtype=np.float32)
    a_xyz = np.asarray(atom_xyz, dtype=np.float32)
    a_col = np.asarray(atom_rgba, dtype=np.uint8)
    vc = np.empty((len(v_arr), 4), dtype=np.uint8)
    vc[:] = far_rgba
    if len(v_arr) == 0 or len(a_xyz) == 0:
        return vc

    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(a_xyz)
        try:
            dists, nn = tree.query(v_arr, k=1, workers=-1)
        except TypeError:
            dists, nn = tree.query(v_arr, k=1)
        if float(zone_dist) > 0.0:
            mask = dists <= float(zone_dist)
            vc[mask] = a_col[nn[mask]]
        else:
            vc[:] = a_col[nn]
    except Exception:
        from chimerax.geometry import find_closest_points
        i1, _i2, n1 = find_closest_points(v_arr, a_xyz, float(zone_dist) if float(zone_dist) > 0.0 else 1e6)
        if len(i1) > 0:
            vc[i1] = a_col[n1]
    return vc
