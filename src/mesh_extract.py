"""Clean-room mesh extraction from ChimeraX session drawings."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class PartMesh:
    name: str
    vertices: np.ndarray  # float64 (N, 3) in mm
    triangles: np.ndarray  # int32 (M, 3)
    tri_rgb: np.ndarray  # uint8 (M, 3)


def _triangle_rgb_from_drawing(drawing, tris, instance_rgba):
    """Derive sharp per-triangle uint8 RGB colors from vertex_colors or instance color."""
    vc = drawing.vertex_colors
    if vc is None or len(vc) == 0:
        rgb = np.empty((len(tris), 3), dtype=np.uint8)
        rgb[:] = instance_rgba[:3]
        return rgb

    c0 = vc[tris[:, 0], :3]
    c1 = vc[tris[:, 1], :3]
    c2 = vc[tris[:, 2], :3]

    # Prefer majority vertex color to preserve sharp `color zone` boundaries
    tri_rgb = np.rint(
        (c0.astype(np.float32) + c1.astype(np.float32) + c2.astype(np.float32)) / 3.0
    ).astype(np.uint8)
    m01 = np.all(c0 == c1, axis=1)
    m02 = np.all(c0 == c2, axis=1)
    m12 = np.all(c1 == c2, axis=1)
    tri_rgb[m12] = c1[m12]
    tri_rgb[m02] = c0[m02]
    tri_rgb[m01] = c0[m01]
    return tri_rgb


def _extract_drawing_geometry(drawing):
    """Extract world-space (Angstrom) vertices, triangles, and per-triangle RGB for one Drawing."""
    verts = drawing.vertices
    tris = drawing.masked_triangles
    if verts is None or tris is None or len(verts) == 0 or len(tris) == 0:
        return None

    solid_style = getattr(drawing, "Solid", "solid")
    if getattr(drawing, "display_style", solid_style) != solid_style:
        return None

    scene_places = drawing.get_scene_positions(displayed_only=True)
    if scene_places is None or len(scene_places) == 0:
        return None

    inst_colors = drawing.get_colors(displayed_only=True)
    has_vc = drawing.vertex_colors is not None and len(drawing.vertex_colors) == len(verts)

    n_inst = len(scene_places)
    nv = len(verts)
    nt = len(tris)

    all_v = []
    all_t = []
    all_c = []

    base_tri_rgb = _triangle_rgb_from_drawing(drawing, tris, inst_colors[0]) if has_vc else None

    for idx in range(n_inst):
        place = scene_places[idx]
        tv = place.transform_points(verts).astype(np.float64, copy=False)
        t_idx = tris.astype(np.int32, copy=True)
        # Flip winding if determinant of 3x3 linear part is negative
        try:
            mat3 = place.matrix[:, :3]
            if np.linalg.det(mat3) < 0:
                t_idx = t_idx[:, [0, 2, 1]]
        except Exception:
            pass
        offset = idx * nv
        if offset:
            t_idx += offset

        if has_vc:
            trgb = base_tri_rgb
        else:
            rgba = inst_colors[idx] if idx < len(inst_colors) else drawing.color
            trgb = np.empty((nt, 3), dtype=np.uint8)
            trgb[:] = rgba[:3]

        all_v.append(tv)
        all_t.append(t_idx)
        all_c.append(trgb)

    return np.vstack(all_v), np.vstack(all_t), np.vstack(all_c)


def _walk_model_drawings(model, top_model, buckets, key_fn):
    """Collect visible geometry recursively from a ChimeraX Model tree."""
    if not getattr(model, "display", True):
        return

    # Only collect drawing's own geometry if displayed; recurse via child_drawings & child_models
    def _walk_drawing_node(d, owner_model):
        if not getattr(d, "display", True):
            return
        if getattr(d, "name", "") == "Print_MagnetPreview":
            return
        geom = _extract_drawing_geometry(d)
        if geom is not None:
            k = key_fn(owner_model, top_model, d)
            buckets[k].append(geom)
        for cd in d.child_drawings():
            # Skip child_models here because child_models are walked separately if Model
            if hasattr(cd, "id_string"):
                continue
            _walk_drawing_node(cd, owner_model)

    _walk_drawing_node(model, model)
    for cm in model.child_models():
        _walk_model_drawings(cm, top_model, buckets, key_fn)


def _split_fused_surface_by_chains(verts, tris, tri_rgb, structures):
    """Assign each triangle of a fused mesh to its nearest displayed polymer chain."""
    from scipy.spatial import cKDTree

    pts = []
    pt_chains = []
    for st in structures:
        for ch in st.chains:
            poly = [r for r in ch.residues if r is not None and r.polymer_type > 0]
            if not poly:
                continue
            c_pts = [a.coord for r in poly for a in r.atoms if a.element.name != "H"]
            if not c_pts:
                continue
            pts.append(np.asarray(c_pts, dtype=np.float64))
            pt_chains.extend([f"{st.name or 'model'}_chain_{ch.chain_id}"] * len(c_pts))

    if not pts:
        return [("protein", verts, tris, tri_rgb)]

    all_pts = np.vstack(pts)
    tree = cKDTree(all_pts)
    centroids = verts[tris].mean(axis=1)
    _, nn = tree.query(centroids)

    buckets = defaultdict(list)
    pt_chains_arr = np.asarray(pt_chains, dtype=object)
    tri_labels = pt_chains_arr[nn]

    parts = []
    for label in dict.fromkeys(tri_labels.tolist()):
        mask = tri_labels == label
        sub_t = tris[mask]
        used_v, inv = np.unique(sub_t.ravel(), return_inverse=True)
        sub_v = verts[used_v]
        remapped_t = inv.reshape(-1, 3).astype(np.int32)
        parts.append((str(label), sub_v, remapped_t, tri_rgb[mask]))
    return parts


def _merge_geom_chunks(chunks):
    vs, ts, cs = [], [], []
    v_off = 0
    for v, t, c in chunks:
        vs.append(v)
        ts.append(t + v_off)
        cs.append(c)
        v_off += len(v)
    return np.vstack(vs), np.vstack(ts), np.vstack(cs)


def extract_scene_parts(
    session,
    parts_mode="single",
    longest_edge_mm=120.0,
    scale_mm_per_angstrom=None,
    carry_colors=True,
    return_transform=False,
):
    """
    Extract visible meshes from ChimeraX session into scaled PartMesh objects (in mm).

    - parts_mode: 'single' | 'per_model' | 'per_chain'
    - Centers global XY at (0, 0) and shifts Z so z_min == 0.0 mm.
    """
    from chimerax.atomic import all_atomic_structures

    all_models = session.models.list()
    for m in all_models:
        upd = getattr(m, "update_graphics_if_needed", None)
        if callable(upd):
            try:
                upd()
            except Exception:
                pass
    model_set = set(all_models)
    top_models = [
        m for m in all_models
        if getattr(m, "parent", None) not in model_set
        and getattr(m, "display", True)
        and getattr(m, "name", "") != "Print_MagnetPreview"
    ]
    if not top_models:
        return ([], None) if return_transform else []

    buckets = defaultdict(list)

    if parts_mode == "per_model":
        key_fn = lambda owner, top, d: f"{top.name or 'model'}_{top.id_string}"
        for tm in top_models:
            _walk_model_drawings(tm, tm, buckets, key_fn)
    elif parts_mode == "per_chain":
        def _chain_key(owner, top, d):
            dname = (getattr(d, "name", "") or "").strip()
            if "surface" in dname.lower() or "ribbon" in dname.lower():
                return f"__fused__{top.id_string}"
            return f"{top.name or 'model'}_{top.id_string}"

        for tm in top_models:
            _walk_model_drawings(tm, tm, buckets, _chain_key)
    else:
        key_fn = lambda owner, top, d: "protein"
        for tm in top_models:
            _walk_model_drawings(tm, tm, buckets, key_fn)

    if not buckets:
        return ([], None) if return_transform else []

    raw_parts = []
    if parts_mode == "per_chain":
        structs = [s for s in all_atomic_structures(session) if getattr(s, "display", True)]
        v_all, t_all, c_all = _merge_geom_chunks(
            [chunk for chunks in buckets.values() for chunk in chunks]
        )
        raw_parts = _split_fused_surface_by_chains(v_all, t_all, c_all, structs)
    else:
        for pname, chunks in buckets.items():
            v, t, c = _merge_geom_chunks(chunks)
            raw_parts.append((pname, v, t, c))

    if not raw_parts:
        return ([], None) if return_transform else []

    # Global bounding box in Angstroms for uniform scaling + bed centering
    g_min = np.min([v.min(axis=0) for _, v, _, _ in raw_parts], axis=0)
    g_max = np.max([v.max(axis=0) for _, v, _, _ in raw_parts], axis=0)
    extent = np.maximum(g_max - g_min, 1e-6)

    if scale_mm_per_angstrom is not None and scale_mm_per_angstrom > 0:
        scale = float(scale_mm_per_angstrom)
    else:
        target = float(longest_edge_mm or 120.0)
        scale = target / float(np.max(extent))

    xy_center = 0.5 * (g_min[:2] + g_max[:2])
    z_min = g_min[2]

    default_rgb = np.array([220, 220, 220], dtype=np.uint8)
    parts = []
    for pname, v, t, c in raw_parts:
        scaled_v = np.empty_like(v, dtype=np.float64)
        scaled_v[:, 0] = (v[:, 0] - xy_center[0]) * scale
        scaled_v[:, 1] = (v[:, 1] - xy_center[1]) * scale
        scaled_v[:, 2] = (v[:, 2] - z_min) * scale
        if not carry_colors:
            rgb = np.empty_like(c)
            rgb[:] = default_rgb
        else:
            rgb = c
        parts.append(PartMesh(name=pname, vertices=scaled_v, triangles=t, tri_rgb=rgb))

    transform_info = {
        "scale": float(scale),
        "xy_center": xy_center.copy(),
        "z_min": float(z_min),
    }
    if return_transform:
        return parts, transform_info
    return parts
