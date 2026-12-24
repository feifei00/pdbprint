"""Clean-room 3MF 1.2.3 archive writer supporting Bambu Studio, OrcaSlicer, PrusaSlicer, and Standard 3MF."""

import json
import os
import zipfile
from xml.sax.saxutils import escape

import numpy as np

from .color_quant import apply_color_quantization, rgb_to_hex

_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/contenttypes">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
  <Default Extension="config" ContentType="text/plain"/>
</Types>
"""

_RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def extruder_paint_code(slot_idx):
    """Return Bambu/Orca/Prusa nibble-encoded paint_color string for 0-based extruder index."""
    idx = int(slot_idx)
    if idx <= 0:
        return "4"
    if idx == 1:
        return "8"
    if idx <= 14:
        return f"{idx - 2:X}C"
    return "4"


def _mesh_xml_block(
    obj_id,
    obj_name,
    vertices,
    triangles,
    tri_color_indices,
    pid=1,
    paint_attr_name=None,
    progress_cb=None,
    cancel_event=None,
):
    """Build one <object type='model'> block in chunks with optional progress & cancellation."""
    chunk_sz = 50000
    n_verts = len(vertices)
    n_tris = len(triangles)
    total = max(1, n_verts + n_tris)

    v_lines = []
    for start in range(0, n_verts, chunk_sz):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Export cancelled")
        end = min(n_verts, start + chunk_sz)
        v_lines.extend(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in vertices[start:end])
        if progress_cb is not None:
            progress_cb(end / total)

    t_lines = []
    tri_list = triangles.tolist()
    if tri_color_indices is not None and paint_attr_name:
        lut = [extruder_paint_code(i) for i in range(15)]
        ci_list = tri_color_indices.tolist()
        for start in range(0, n_tris, chunk_sz):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Export cancelled")
            end = min(n_tris, start + chunk_sz)
            t_lines.extend(
                f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="{pid}" p1="{ci}" {paint_attr_name}="{lut[ci] if ci < 15 else "4"}"/>'
                for (a, b, c), ci in zip(tri_list[start:end], ci_list[start:end])
            )
            if progress_cb is not None:
                progress_cb((n_verts + end) / total)
    elif tri_color_indices is not None:
        ci_list = tri_color_indices.tolist()
        for start in range(0, n_tris, chunk_sz):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Export cancelled")
            end = min(n_tris, start + chunk_sz)
            t_lines.extend(
                f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="{pid}" p1="{ci}"/>'
                for (a, b, c), ci in zip(tri_list[start:end], ci_list[start:end])
            )
            if progress_cb is not None:
                progress_cb((n_verts + end) / total)
    else:
        for start in range(0, n_tris, chunk_sz):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Export cancelled")
            end = min(n_tris, start + chunk_sz)
            t_lines.extend(
                f'<triangle v1="{a}" v2="{b}" v3="{c}"/>'
                for a, b, c in tri_list[start:end]
            )
            if progress_cb is not None:
                progress_cb((n_verts + end) / total)

    safe_name = escape(obj_name)
    return (
        f'    <object id="{obj_id}" name="{safe_name}" type="model">\n'
        f'      <mesh>\n'
        f'        <vertices>\n          ' + "\n          ".join(v_lines) + "\n        </vertices>\n"
        f'        <triangles>\n          ' + "\n          ".join(t_lines) + "\n        </triangles>\n"
        f'      </mesh>\n'
        f'    </object>\n'
    )


def _compact_submesh(vertices, triangles):
    used_v, inv = np.unique(triangles.ravel(), return_inverse=True)
    return vertices[used_v], inv.reshape(-1, 3).astype(np.int32)


def _flood_fill_exterior_mask(surf_mask):
    """Return boolean mask of voxels connected to the padded grid boundary without crossing `surf_mask`."""
    try:
        from scipy.ndimage import binary_fill_holes
        return ~binary_fill_holes(surf_mask)
    except Exception:
        pass
    # Pure-NumPy fallback: iterative 6-connected exterior flood fill from boundary
    blocked = surf_mask
    ext = np.zeros_like(blocked, dtype=bool)
    ext[0, :, :] = ~blocked[0, :, :]
    ext[-1, :, :] = ~blocked[-1, :, :]
    ext[:, 0, :] = ~blocked[:, 0, :]
    ext[:, -1, :] = ~blocked[:, -1, :]
    ext[:, :, 0] = ~blocked[:, :, 0]
    ext[:, :, -1] = ~blocked[:, :, -1]
    while True:
        grown = ext.copy()
        grown[1:, :, :] |= ext[:-1, :, :]
        grown[:-1, :, :] |= ext[1:, :, :]
        grown[:, 1:, :] |= ext[:, :-1, :]
        grown[:, :-1, :] |= ext[:, 1:, :]
        grown[:, :, 1:] |= ext[:, :, :-1]
        grown[:, :, :-1] |= ext[:, :, 1:]
        grown &= ~blocked
        if not np.any(grown & ~ext):
            break
        ext = grown
    return ext


def _assign_solid_labels(solid_mask, surf_ijk, surf_colors, grid_origin, pitch):
    """Assign every solid voxel to its nearest colored surface voxel (3D Voronoi partition)."""
    nx, ny, nz = solid_mask.shape
    labels = np.full((nx, ny, nz), -1, dtype=np.int16)
    s_idx = np.argwhere(solid_mask)
    if len(s_idx) == 0 or len(surf_ijk) == 0:
        return labels
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(surf_ijk.astype(np.float32))
        _, nn = tree.query(s_idx.astype(np.float32), workers=-1)
        labels[s_idx[:, 0], s_idx[:, 1], s_idx[:, 2]] = surf_colors[nn].astype(np.int16)
        return labels
    except Exception:
        pass
    # Pure-NumPy multi-source 6-connected BFS fallback
    labels[surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2]] = surf_colors.astype(np.int16)
    unassigned = solid_mask & (labels < 0)
    while np.any(unassigned):
        prev = labels.copy()
        for sl_dst, sl_src in (
            ((slice(1, None), slice(None), slice(None)), (slice(None, -1), slice(None), slice(None))),
            ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
            ((slice(None), slice(1, None), slice(None)), (slice(None), slice(None, -1), slice(None))),
            ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
            ((slice(None), slice(None), slice(1, None)), (slice(None), slice(None), slice(None, -1))),
            ((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
        ):
            fill = (labels[sl_dst] < 0) & solid_mask[sl_dst] & (prev[sl_src] >= 0)
            if np.any(fill):
                dst_view = labels[sl_dst]
                dst_view[fill] = prev[sl_src][fill]
        new_unassigned = solid_mask & (labels < 0)
        if not np.any(new_unassigned ^ unassigned):
            break
        unassigned = new_unassigned
    return labels


def _taubin_smooth_shared_grid(coords_all, all_edges, n_iters=6, lam=0.45, mu=-0.46):
    """Smooth shared boundary vertices simultaneously so adjacent sub-parts stay 0.0 mm gap-free."""
    if len(all_edges) == 0 or len(coords_all) == 0:
        return coords_all
    u = all_edges[:, 0]
    v = all_edges[:, 1]
    deg = np.zeros(len(coords_all), dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    active = deg > 0
    inv_deg = np.zeros_like(deg)
    inv_deg[active] = 1.0 / deg[active]
    pos = coords_all.astype(np.float64, copy=True)

    for _ in range(n_iters):
        for w in (lam, mu):
            acc = np.zeros_like(pos)
            np.add.at(acc, u, pos[v])
            np.add.at(acc, v, pos[u])
            lap = acc * inv_deg[:, None] - pos
            pos[active] += w * lap[active]
    return pos.astype(np.float32)


def _voxelize_mesh_surface(verts, tris, cidx, target_res=240):
    """Rasterize triangle mesh into a padded 3D binary shell mask + per-voxel color array."""
    vmin = verts.min(axis=0).astype(np.float64)
    vmax = verts.max(axis=0).astype(np.float64)
    span = np.maximum(vmax - vmin, 1e-3)
    max_span = float(span.max())
    pitch = max(max_span / float(target_res), 0.15)
    # Keep total voxels comfortably under ~20M so target_res=300 works without silent downsampling
    est_dims = np.ceil(span / pitch).astype(np.int64) + 5
    while int(est_dims[0] * est_dims[1] * est_dims[2]) > 20_000_000:
        pitch *= 1.08
        est_dims = np.ceil(span / pitch).astype(np.int64) + 5

    origin = vmin - 2.0 * pitch
    nx, ny, nz = int(est_dims[0]), int(est_dims[1]), int(est_dims[2])
    surf = np.zeros((nx, ny, nz), dtype=bool)
    surf_c = np.full((nx, ny, nz), -1, dtype=np.int16)

    # Sample triangle vertices, centroids, and edge midpoints so thin triangles cannot leak flood-fill
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    samples = [
        v0, v1, v2,
        (v0 + v1 + v2) * (1.0 / 3.0),
        (v0 + v1) * 0.5,
        (v1 + v2) * 0.5,
        (v2 + v0) * 0.5,
    ]
    # Subdivide large triangles whose max edge exceeds 0.8 * pitch
    e_max = np.maximum(
        np.maximum(np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1)),
        np.linalg.norm(v0 - v2, axis=1),
    )
    big_mask = e_max > (0.8 * pitch)
    if np.any(big_mask):
        bv0, bv1, bv2 = v0[big_mask], v1[big_mask], v2[big_mask]
        bc = cidx[big_mask]
        # Ensure dense coverage so even large flat faces are watertight against flood-fill
        max_div = int(min(80, np.ceil(float(e_max[big_mask].max()) / (0.65 * pitch))))
        for a in range(1, max_div):
            fa = a / float(max_div)
            for b in range(0, max_div - a + 1):
                fb = b / float(max_div)
                fc = 1.0 - fa - fb
                if fc < -1e-6:
                    continue
                pts = (bv0 * fa + bv1 * fb + bv2 * max(0.0, fc)).astype(np.float32)
                idx = np.floor((pts - origin) / pitch).astype(np.int32)
                ix = np.clip(idx[:, 0], 1, nx - 2)
                iy = np.clip(idx[:, 1], 1, ny - 2)
                iz = np.clip(idx[:, 2], 1, nz - 2)
                surf[ix, iy, iz] = True
                surf_c[ix, iy, iz] = bc.astype(np.int16)

    for pts in samples:
        idx = np.floor((pts - origin) / pitch).astype(np.int32)
        ix = np.clip(idx[:, 0], 1, nx - 2)
        iy = np.clip(idx[:, 1], 1, ny - 2)
        iz = np.clip(idx[:, 2], 1, nz - 2)
        surf[ix, iy, iz] = True
        surf_c[ix, iy, iz] = cidx.astype(np.int16)

    return surf, surf_c, origin.astype(np.float32), float(pitch)


def _split_subparts_manifold_csg(verts, tris, cidx, uniq_colors, palette_hex, base_name, cutter_res=72):
    """
    Exact CSG Boolean partitioning via `manifold3d`:
    Build a full-box 3D Voronoi partition of space from colored surface samples,
    extract each color's smooth solid cutter region `V_k`, and compute exact intersection
    `M_ses ^ V_k`. Preserves 100% of the original crisp SES exterior triangles, produces
    true solid interior volumes with 0.0000 mm seams, 0 non-manifold edges, and 0 reversed faces.
    Returns list of `(sub_name, sub_verts_f32, sub_tris_i32, slot_1_based)` or None on fallback.
    """
    try:
        import manifold3d as m3d
        from scipy.spatial import cKDTree
    except Exception:
        return None

    try:
        m_mesh = m3d.Mesh(
            vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
            tri_verts=np.ascontiguousarray(tris, dtype=np.uint32),
        )
        m_mesh.merge()
        m_ses = m3d.Manifold(m_mesh)
        if m_ses.is_empty() or str(m_ses.status()) != "No error":
            return None
    except Exception:
        return None

    vmin = verts.min(axis=0).astype(np.float64)
    vmax = verts.max(axis=0).astype(np.float64)
    span = np.maximum(vmax - vmin, 1e-3)
    max_span = float(span.max())
    pitch = max(max_span / float(cutter_res), 0.5)
    pad = 2.0 * pitch
    origin = vmin - pad
    dims = np.ceil((span + 2.0 * pad) / pitch).astype(np.int32)
    # Keep cutter grid light (< 400k voxels -> < 0.1s)
    while int(dims[0] * dims[1] * dims[2]) > 400_000:
        pitch *= 1.12
        pad = 2.0 * pitch
        origin = vmin - pad
        dims = np.ceil((span + 2.0 * pad) / pitch).astype(np.int32)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    # Sample triangle centroids + colors as Voronoi seeds across the entire padded box
    centroids = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) * (1.0 / 3.0)
    if len(centroids) > 60_000:
        step = max(1, int(np.ceil(len(centroids) / 60_000.0)))
        centroids = centroids[::step]
        seed_c = cidx[::step]
    else:
        seed_c = cidx

    gx = origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * pitch
    gy = origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * pitch
    gz = origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * pitch
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])

    tree = cKDTree(centroids.astype(np.float32))
    _, nn = tree.query(grid_pts, workers=-1)
    # Pad outer border with -1 so every cutter box is strictly closed
    labels = np.full((nx + 2, ny + 2, nz + 2), -1, dtype=np.int16)
    labels[1:-1, 1:-1, 1:-1] = seed_c[nn].reshape(nx, ny, nz).astype(np.int16)

    lx, ly, lz = labels.shape
    stride_x = (ly + 1) * (lz + 1)
    stride_y = lz + 1

    def _vid(ix, iy, iz):
        return (ix.astype(np.int64) * stride_x + iy.astype(np.int64) * stride_y + iz.astype(np.int64))

    face_specs = (
        (1, 0, 0, ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        (-1, 0, 0, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        (0, 1, 0, ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        (0, -1, 0, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        (0, 0, 1, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
        (0, 0, -1, ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    )

    per_color_tris = {}
    used_g_list = []
    for c in uniq_colors:
        c_int = int(c)
        t_parts = []
        for dx, dy, dz, corners in face_specs:
            sx_s, sy_s, sz_s = slice(1, lx - 1), slice(1, ly - 1), slice(1, lz - 1)
            sx_n, sy_n, sz_n = slice(1 + dx, lx - 1 + dx), slice(1 + dy, ly - 1 + dy), slice(1 + dz, lz - 1 + dz)
            hit = (labels[sx_s, sy_s, sz_s] == c_int) & (labels[sx_n, sy_n, sz_n] != c_int)
            if not np.any(hit):
                continue
            ijk = np.argwhere(hit) + 1
            ix, iy, iz = ijk[:, 0], ijk[:, 1], ijk[:, 2]
            c0 = _vid(ix + corners[0][0], iy + corners[0][1], iz + corners[0][2])
            c1 = _vid(ix + corners[1][0], iy + corners[1][1], iz + corners[1][2])
            c2 = _vid(ix + corners[2][0], iy + corners[2][1], iz + corners[2][2])
            c3 = _vid(ix + corners[3][0], iy + corners[3][1], iz + corners[3][2])
            t_parts.append(np.column_stack([c0, c1, c2]))
            t_parts.append(np.column_stack([c0, c2, c3]))
        if t_parts:
            tc = np.vstack(t_parts)
            per_color_tris[c_int] = tc
            used_g_list.append(np.unique(tc))

    if not per_color_tris:
        return None

    all_used_g = np.unique(np.concatenate(used_g_list))
    g_ix = (all_used_g // stride_x).astype(np.float32) - 1.0
    rem = all_used_g % stride_x
    g_iy = (rem // stride_y).astype(np.float32) - 1.0
    g_iz = (rem % stride_y).astype(np.float32) - 1.0
    g_coords = np.column_stack([
        origin[0] + g_ix * pitch,
        origin[1] + g_iy * pitch,
        origin[2] + g_iz * pitch,
    ]).astype(np.float32)

    edge_chunks = []
    mapped_tris = {}
    for c_int, tc in per_color_tris.items():
        loc = np.searchsorted(all_used_g, tc).astype(np.int32)
        mapped_tris[c_int] = loc
        edge_chunks.extend([
            np.sort(loc[:, [0, 1]], axis=1),
            np.sort(loc[:, [1, 2]], axis=1),
            np.sort(loc[:, [2, 0]], axis=1),
        ])
    all_e = np.vstack(edge_chunks).astype(np.int64)
    u_ek = np.unique((all_e[:, 0] << 32) | all_e[:, 1])
    u_edges = np.column_stack([(u_ek >> 32).astype(np.int32), (u_ek & 0xFFFFFFFF).astype(np.int32)])
    # Smooth cutter interfaces smoothly while sharing exact coordinates between neighboring cutters
    smooth_g = _taubin_smooth_shared_grid(g_coords, u_edges, n_iters=6, lam=0.45, mu=-0.46)

    subparts = []
    try:
        for c_int in sorted(mapped_tris.keys()):
            tc_loc = mapped_tris[c_int]
            used_l, inv = np.unique(tc_loc, return_inverse=True)
            cv = np.ascontiguousarray(smooth_g[used_l], dtype=np.float32)
            ct = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)
            cm = m3d.Mesh(vert_properties=cv, tri_verts=ct)
            cm.merge()
            cutter = m3d.Manifold(cm)
            if cutter.is_empty() or str(cutter.status()) != "No error":
                return None
            inter = m_ses ^ cutter
            if inter.is_empty():
                continue
            om = inter.to_mesh()
            sub_v = np.ascontiguousarray(om.vert_properties[:, :3], dtype=np.float32)
            sub_t = np.ascontiguousarray(om.tri_verts, dtype=np.int32)
            if len(sub_t) == 0:
                continue
            hx = palette_hex[c_int].lstrip("#") if c_int < len(palette_hex) else f"{c_int + 1}"
            subparts.append((f"{base_name}_C{c_int + 1}_{hx}", sub_v, sub_t, c_int + 1))
    except Exception:
        return None

    return subparts if subparts else None


def split_closed_mesh_into_subparts(vertices, triangles, color_indices, palette_hex, base_name="part", target_res=240):
    """
    Partition a closed multi-color surface mesh into true SOLID, watertight, zero-gap sub-parts.
    Uses exact `manifold3d` CSG Boolean intersection when installed (preserving 100% of the
    original crisp SES exterior triangles with 0 non-manifold edges and 0 reversed faces),
    falling back to pure-NumPy 3D voxel Voronoi partitioning otherwise.
    Returns list of `(sub_name, sub_verts_f32, sub_tris_i32, slot_1_based)`.
    """
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(triangles, dtype=np.int32)
    cidx = np.asarray(color_indices, dtype=np.int32)
    uniq_colors = np.unique(cidx)
    if len(uniq_colors) <= 1 or len(tris) == 0:
        slot = int(uniq_colors[0]) + 1 if len(uniq_colors) == 1 else 1
        return [(base_name, verts, tris, slot)]

    csg_res = _split_subparts_manifold_csg(verts, tris, cidx, uniq_colors, palette_hex, base_name)
    if csg_res:
        return csg_res

    surf, surf_c, origin, pitch = _voxelize_mesh_surface(verts, tris, cidx, target_res=target_res)
    exterior = _flood_fill_exterior_mask(surf)
    solid = ~exterior
    surf_ijk = np.argwhere(surf)
    surf_colors = surf_c[surf_ijk[:, 0], surf_ijk[:, 1], surf_ijk[:, 2]]
    labels = _assign_solid_labels(solid, surf_ijk, surf_colors, origin, pitch)

    nx, ny, nz = labels.shape
    stride_x = (ny + 1) * (nz + 1)
    stride_y = nz + 1

    def _vid(ix, iy, iz):
        return (ix.astype(np.int64) * stride_x + iy.astype(np.int64) * stride_y + iz.astype(np.int64))

    # 6 outward-facing voxel cube faces: (axis_dir, corner_offsets_CCW_looking_from_outside)
    face_specs = (
        (1, 0, 0, ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),   # +X
        (-1, 0, 0, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),  # -X
        (0, 1, 0, ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),   # +Y
        (0, -1, 0, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),  # -Y
        (0, 0, 1, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),   # +Z
        (0, 0, -1, ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),  # -Z
    )

    per_color_tris_global = {}
    used_g_list = []
    for c in uniq_colors:
        c_int = int(c)
        t_parts = []
        for dx, dy, dz, corners in face_specs:
            # Slice pairs inside [1..n-2] where label == c and neighbor != c
            sx_s = slice(1, nx - 1)
            sy_s = slice(1, ny - 1)
            sz_s = slice(1, nz - 1)
            sx_n = slice(1 + dx, nx - 1 + dx)
            sy_n = slice(1 + dy, ny - 1 + dy)
            sz_n = slice(1 + dz, nz - 1 + dz)
            hit = (labels[sx_s, sy_s, sz_s] == c_int) & (labels[sx_n, sy_n, sz_n] != c_int)
            if not np.any(hit):
                continue
            ijk = np.argwhere(hit) + 1
            ix, iy, iz = ijk[:, 0], ijk[:, 1], ijk[:, 2]
            c0 = _vid(ix + corners[0][0], iy + corners[0][1], iz + corners[0][2])
            c1 = _vid(ix + corners[1][0], iy + corners[1][1], iz + corners[1][2])
            c2 = _vid(ix + corners[2][0], iy + corners[2][1], iz + corners[2][2])
            c3 = _vid(ix + corners[3][0], iy + corners[3][1], iz + corners[3][2])
            t_parts.append(np.column_stack([c0, c1, c2]))
            t_parts.append(np.column_stack([c0, c2, c3]))
        if t_parts:
            tc = np.vstack(t_parts)
            per_color_tris_global[c_int] = tc
            used_g_list.append(np.unique(tc))

    if not per_color_tris_global:
        return [(base_name, verts, tris, 1)]

    # Build a single global shared vertex table so smoothing moves BOTH sides of every seam identically
    all_used_g = np.unique(np.concatenate(used_g_list))
    g_ix = (all_used_g // stride_x).astype(np.float32)
    rem = all_used_g % stride_x
    g_iy = (rem // stride_y).astype(np.float32)
    g_iz = (rem % stride_y).astype(np.float32)
    g_coords = np.column_stack([
        origin[0] + g_ix * pitch,
        origin[1] + g_iy * pitch,
        origin[2] + g_iz * pitch,
    ]).astype(np.float32)

    edge_chunks = []
    mapped_tris = {}
    for c_int, tc in per_color_tris_global.items():
        loc = np.searchsorted(all_used_g, tc).astype(np.int32)
        mapped_tris[c_int] = loc
        e0 = np.sort(loc[:, [0, 1]], axis=1)
        e1 = np.sort(loc[:, [1, 2]], axis=1)
        e2 = np.sort(loc[:, [2, 0]], axis=1)
        edge_chunks.extend([e0, e1, e2])
    all_edges_raw = np.vstack(edge_chunks).astype(np.int64)
    ekey = (all_edges_raw[:, 0] << 32) | all_edges_raw[:, 1]
    u_ekey = np.unique(ekey)
    u_edges = np.column_stack([(u_ekey >> 32).astype(np.int32), (u_ekey & 0xFFFFFFFF).astype(np.int32)])

    smooth_g_coords = _taubin_smooth_shared_grid(g_coords, u_edges, n_iters=16, lam=0.45, mu=-0.46)

    # Snap exterior-boundary vertices slightly toward the original crisp SES surface (if scipy is available)
    # so the solid sub-parts inherit Step 3's smooth organic surface detail with 0.0 mm seams.
    try:
        from scipy.spatial import cKDTree
        ext_edges_mask = np.zeros(len(all_used_g), dtype=bool)
        for dx, dy, dz, corners in face_specs:
            sx_s, sy_s, sz_s = slice(1, nx - 1), slice(1, ny - 1), slice(1, nz - 1)
            sx_n, sy_n, sz_n = slice(1 + dx, nx - 1 + dx), slice(1 + dy, ny - 1 + dy), slice(1 + dz, nz - 1 + dz)
            ext_hit = (labels[sx_s, sy_s, sz_s] >= 0) & (labels[sx_n, sy_n, sz_n] < 0)
            if not np.any(ext_hit):
                continue
            ijk = np.argwhere(ext_hit) + 1
            ix, iy, iz = ijk[:, 0], ijk[:, 1], ijk[:, 2]
            for ox, oy, oz in corners:
                gids = _vid(ix + ox, iy + oy, iz + oz)
                locs = np.searchsorted(all_used_g, gids)
                valid_l = (locs < len(all_used_g)) & (all_used_g[np.minimum(locs, len(all_used_g) - 1)] == gids)
                ext_edges_mask[locs[valid_l]] = True
        if np.any(ext_edges_mask):
            tree = cKDTree(verts)
            _, nn = tree.query(smooth_g_coords[ext_edges_mask], workers=-1)
            # Blend 75% toward exact original SES vertex positions while keeping shared seam topology
            smooth_g_coords[ext_edges_mask] = (
                0.25 * smooth_g_coords[ext_edges_mask] + 0.75 * verts[nn]
            ).astype(np.float32)
    except Exception:
        pass

    subparts = []
    for c_int in sorted(mapped_tris.keys()):
        tc_loc = mapped_tris[c_int]
        used_l, inv = np.unique(tc_loc, return_inverse=True)
        sub_v = smooth_g_coords[used_l].astype(np.float32, copy=False)
        sub_t = inv.reshape(-1, 3).astype(np.int32, copy=False)
        hx = palette_hex[c_int].lstrip("#") if c_int < len(palette_hex) else f"{c_int + 1}"
        sub_name = f"{base_name}_C{c_int + 1}_{hx}"
        subparts.append((sub_name, sub_v, sub_t, c_int + 1))

    return subparts


def export_parts_to_3mf(
    parts,
    output_path,
    slicer="bambu",
    carry_colors=True,
    negative_parts_map=None,
    progress_cb=None,
    cancel_event=None,
    app_name="ChimeraX-PDBPrint",
    subpart_res=240,
):
    """
    Write PartMesh list to a valid 3MF 1.2.3 archive.

    slicer:
      - 'bambu': writes a SINGLE closed mesh per part with `paint_color` per triangle
                 (no per-color mesh splitting), emitting Metadata/model_settings.config
                 and Metadata/project_settings.config (filament_colour hex array).
                 Uses an assembly only when `negative_parts_map` provides magnet cavities.
      - 'prusa': writes a single closed mesh per part with `slic3rpe:mmu_segmentation`
                 + 3MF Materials colors + Slic3r_PE_model.config.
      - 'standard': pure Core + Materials 3MF 1.2.3.
    """
    if not parts:
        raise ValueError("No parts to export")
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Export cancelled")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if progress_cb is not None:
        progress_cb(0.02)

    if carry_colors and slicer in ("bambu", "bambu_subparts", "prusa"):
        raw_rgb = np.vstack([p.tri_rgb for p in parts])
        raw_packed = (
            (raw_rgb[:, 0].astype(np.uint32) << 16)
            | (raw_rgb[:, 1].astype(np.uint32) << 8)
            | raw_rgb[:, 2].astype(np.uint32)
        )
        if len(np.unique(raw_packed)) > 15:
            parts, _ = apply_color_quantization(parts, max_colors=15)

    all_rgb = np.vstack([p.tri_rgb for p in parts])
    packed = (
        (all_rgb[:, 0].astype(np.uint32) << 16)
        | (all_rgb[:, 1].astype(np.uint32) << 8)
        | all_rgb[:, 2].astype(np.uint32)
    )
    uniq_packed, first_idx, _ = np.unique(packed, return_index=True, return_inverse=True)
    palette_hex = [rgb_to_hex(all_rgb[i]) for i in first_idx]

    slicer_ns = (
        '\n       xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06"'
        if slicer == "prusa" else ""
    )
    model_chunks = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<model unit="millimeter" xml:lang="en-US"\n',
        '       xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"\n',
        f'       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"{slicer_ns}>\n',
        f'  <metadata name="Application">{escape(str(app_name or "PDBPrint"))}</metadata>\n',
        '  <resources>\n',
    ]

    if carry_colors and palette_hex:
        model_chunks.append('    <m:colorgroup id="1">\n')
        for hx in palette_hex:
            model_chunks.append(f'      <m:color color="{hx}FF"/>\n')
        model_chunks.append('    </m:colorgroup>\n')

    build_items = []
    bambu_obj_blocks = []
    prusa_obj_blocks = []
    next_id = 2

    neg_map = negative_parts_map or {}
    total_work = max(1, sum(len(p.vertices) + len(p.triangles) for p in parts))
    done_work = 0
    for part_idx, part in enumerate(parts):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Export cancelled")
        part_work = len(part.vertices) + len(part.triangles)
        part_cb = (
            (lambda frac, dw=done_work, pw=part_work: progress_cb(0.04 + 0.84 * (dw + pw * frac) / total_work))
            if progress_cb is not None else None
        )
        p_packed = (
            (part.tri_rgb[:, 0].astype(np.uint32) << 16)
            | (part.tri_rgb[:, 1].astype(np.uint32) << 8)
            | part.tri_rgb[:, 2].astype(np.uint32)
        )
        p_color_idx = np.searchsorted(uniq_packed, p_packed).astype(np.int32)
        cavs = neg_map.get(part_idx, [])
        c_idx = p_color_idx if (carry_colors and len(palette_hex) >= 1) else None

        if slicer == "bambu_subparts" and c_idx is not None:
            subparts = split_closed_mesh_into_subparts(
                part.vertices, part.triangles, c_idx, palette_hex, base_name=part.name,
                target_res=int(subpart_res),
            )
            sub_ids = []
            bambu_parts_xml = []
            for sub_name, sub_v, sub_t, slot_1 in subparts:
                sub_id = next_id
                next_id += 1
                model_chunks.append(
                    _mesh_xml_block(
                        sub_id, sub_name, sub_v, sub_t, None,
                        pid=1, paint_attr_name=None, progress_cb=None, cancel_event=cancel_event,
                    )
                )
                sub_ids.append(sub_id)
                bambu_parts_xml.append(
                    f'    <part id="{sub_id}" subtype="normal_part">\n'
                    f'      <metadata key="name" value="{escape(sub_name)}"/>\n'
                    f'      <metadata key="extruder" value="{int(slot_1)}"/>\n'
                    f'    </part>\n'
                )
            for cav in cavs:
                cav_id = next_id
                next_id += 1
                model_chunks.append(_mesh_xml_block(cav_id, cav.name, cav.vertices, cav.triangles, None, pid=1))
                sub_ids.append(cav_id)
                bambu_parts_xml.append(
                    f'    <part id="{cav_id}" subtype="negative_part">\n'
                    f'      <metadata key="name" value="{escape(cav.name)}"/>\n'
                    f'    </part>\n'
                )
            asm_id = next_id
            next_id += 1
            comp_xml = "".join(f'        <component objectid="{sid}"/>\n' for sid in sub_ids)
            model_chunks.append(
                f'    <object id="{asm_id}" name="{escape(part.name)}" type="model">\n'
                f'      <components>\n{comp_xml}      </components>\n'
                f'    </object>\n'
            )
            build_items.append(asm_id)
            bambu_obj_blocks.append(
                f'  <object id="{asm_id}">\n'
                f'    <metadata key="name" value="{escape(part.name)}"/>\n'
                f'    <metadata key="extruder" value="1"/>\n'
                + "".join(bambu_parts_xml)
                + '  </object>\n'
            )
        elif slicer in ("bambu", "bambu_subparts"):
            main_id = next_id
            next_id += 1
            paint_attr = "paint_color" if c_idx is not None else None
            model_chunks.append(
                _mesh_xml_block(
                    main_id, part.name, part.vertices, part.triangles, c_idx,
                    pid=1, paint_attr_name=paint_attr, progress_cb=part_cb, cancel_event=cancel_event,
                )
            )
            bambu_parts_xml = [
                f'    <part id="{main_id}" subtype="normal_part">\n'
                f'      <metadata key="name" value="{escape(part.name)}"/>\n'
                f'      <metadata key="extruder" value="1"/>\n'
                f'    </part>\n'
            ]

            if not cavs:
                build_items.append(main_id)
                bambu_obj_blocks.append(
                    f'  <object id="{main_id}">\n'
                    f'    <metadata key="name" value="{escape(part.name)}"/>\n'
                    f'    <metadata key="extruder" value="1"/>\n'
                    + "".join(bambu_parts_xml)
                    + '  </object>\n'
                )
            else:
                sub_ids = [main_id]
                for cav in cavs:
                    cav_id = next_id
                    next_id += 1
                    model_chunks.append(_mesh_xml_block(cav_id, cav.name, cav.vertices, cav.triangles, None, pid=1))
                    sub_ids.append(cav_id)
                    bambu_parts_xml.append(
                        f'    <part id="{cav_id}" subtype="negative_part">\n'
                        f'      <metadata key="name" value="{escape(cav.name)}"/>\n'
                        f'    </part>\n'
                    )
                asm_id = next_id
                next_id += 1
                comp_xml = "".join(f'        <component objectid="{sid}"/>\n' for sid in sub_ids)
                model_chunks.append(
                    f'    <object id="{asm_id}" name="{escape(part.name)}" type="model">\n'
                    f'      <components>\n{comp_xml}      </components>\n'
                    f'    </object>\n'
                )
                build_items.append(asm_id)
                bambu_obj_blocks.append(
                    f'  <object id="{asm_id}">\n'
                    f'    <metadata key="name" value="{escape(part.name)}"/>\n'
                    f'    <metadata key="extruder" value="1"/>\n'
                    + "".join(bambu_parts_xml)
                    + '  </object>\n'
                )
        else:
            oid = next_id
            next_id += 1
            paint_attr = "slic3rpe:mmu_segmentation" if (slicer == "prusa" and c_idx is not None) else None
            model_chunks.append(
                _mesh_xml_block(
                    oid, part.name, part.vertices, part.triangles, c_idx,
                    pid=1, paint_attr_name=paint_attr, progress_cb=part_cb, cancel_event=cancel_event,
                )
            )
            build_items.append(oid)
            if slicer == "prusa":
                prusa_obj_blocks.append(
                    f'  <object id="{oid}" instances_count="1">\n'
                    f'    <metadata type="object" key="name" value="{escape(part.name)}"/>\n'
                    f'  </object>\n'
                )
        done_work += part_work

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Export cancelled")

    model_chunks.append('  </resources>\n  <build>\n')
    for bid in build_items:
        model_chunks.append(f'    <item objectid="{bid}"/>\n')
    model_chunks.append('  </build>\n</model>\n')

    if progress_cb is not None:
        progress_cb(0.90)

    try:
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
            zf.writestr("_rels/.rels", _RELS_XML)
            zf.writestr("3D/3dmodel.model", "".join(model_chunks))
            if progress_cb is not None:
                progress_cb(0.98)

            if slicer in ("bambu", "bambu_subparts"):
                model_cfg = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                    + "".join(bambu_obj_blocks)
                    + "</config>\n"
                )
                zf.writestr("Metadata/model_settings.config", model_cfg)
                if carry_colors and palette_hex:
                    proj_cfg = {"filament_colour": palette_hex}
                    zf.writestr(
                        "Metadata/project_settings.config",
                        json.dumps(proj_cfg, ensure_ascii=False, indent=2),
                    )
            elif slicer == "prusa" and prusa_obj_blocks:
                prusa_cfg = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                    + "".join(prusa_obj_blocks)
                    + "</config>\n"
                )
                zf.writestr("Metadata/Slic3r_PE_model.config", prusa_cfg)
    except InterruptedError:
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        raise

    if progress_cb is not None:
        progress_cb(1.0)

    return {
        "output_path": output_path,
        "n_parts": len(parts),
        "n_tris": sum(len(p.triangles) for p in parts),
        "n_colors": len(palette_hex) if carry_colors else 1,
        "palette_hex": palette_hex,
    }
