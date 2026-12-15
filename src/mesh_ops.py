"""Clean-room NumPy/SciPy mesh welding, smoothness subdivision, and printability checks."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh_extract import PartMesh

PRINTER_BEDS = {
    "H3C": (330.0, 320.0, 325.0),
    "P3C": (256.0, 256.0, 260.0),
}


def clean_mesh(vertices, triangles, tri_rgb, weld_tol=1e-5):
    """Weld duplicate vertices within weld_tol (mm), drop degenerate & unused elements."""
    if len(vertices) == 0 or len(triangles) == 0:
        return vertices, triangles, tri_rgb

    q = np.rint(vertices / weld_tol).astype(np.int64)
    # Lexicographic row deduplication via void view
    q_view = np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    _, unique_idx, inverse = np.unique(q_view, return_index=True, return_inverse=True)

    welded_v = vertices[unique_idx]
    remapped_t = inverse[triangles].astype(np.int32)

    # Remove degenerate index triangles and near-zero-area slivers
    distinct = (
        (remapped_t[:, 0] != remapped_t[:, 1])
        & (remapped_t[:, 1] != remapped_t[:, 2])
        & (remapped_t[:, 0] != remapped_t[:, 2])
    )
    remapped_t = remapped_t[distinct]
    kept_rgb = tri_rgb[distinct]

    v0 = welded_v[remapped_t[:, 0]]
    v1 = welded_v[remapped_t[:, 1]]
    v2 = welded_v[remapped_t[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cross, axis=1)
    valid_area = area2 > 1e-10
    remapped_t = remapped_t[valid_area]
    kept_rgb = kept_rgb[valid_area]

    # Compact unreferenced vertices
    used_v, final_inv = np.unique(remapped_t.ravel(), return_inverse=True)
    final_v = welded_v[used_v]
    final_t = final_inv.reshape(-1, 3).astype(np.int32)
    return final_v, final_t, kept_rgb


def estimate_max_flat_mm(vertices, triangles):
    """Estimate maximum facet chord sagitta (mm) across adjacent triangles."""
    if len(triangles) == 0:
        return 0.0

    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(norms, 1e-12)

    e01 = triangles[:, [0, 1]]
    e12 = triangles[:, [1, 2]]
    e20 = triangles[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    edges_sorted = np.sort(edges, axis=1)
    face_ids = np.tile(np.arange(len(triangles), dtype=np.int32), 3)

    order = np.lexsort((edges_sorted[:, 1], edges_sorted[:, 0]))
    es = edges_sorted[order]
    fs = face_ids[order]

    same = np.all(es[:-1] == es[1:], axis=1)
    if not np.any(same):
        return 0.0

    f_a = fs[:-1][same]
    f_b = fs[1:][same]
    e_pts = es[:-1][same]
    edge_len = np.linalg.norm(vertices[e_pts[:, 0]] - vertices[e_pts[:, 1]], axis=1)
    cos_theta = np.clip(np.sum(fn[f_a] * fn[f_b], axis=1), -1.0, 1.0)
    half_angle = 0.5 * np.arccos(cos_theta)
    # Approximate local chord deviation h = (L / 4) * tan(theta / 4)
    sag = 0.25 * edge_len * np.sin(0.5 * half_angle)
    return float(np.percentile(sag, 99.5)) if len(sag) else 0.0


def _taubin_smooth(vertices, triangles, iters=2, lam=0.35, mu=-0.36):
    """Light volume-preserving Taubin smoothing on vertex positions."""
    nv = len(vertices)
    rows = np.concatenate([
        triangles[:, 0], triangles[:, 1], triangles[:, 1], triangles[:, 2],
        triangles[:, 2], triangles[:, 0],
    ])
    cols = np.concatenate([
        triangles[:, 1], triangles[:, 0], triangles[:, 2], triangles[:, 1],
        triangles[:, 0], triangles[:, 2],
    ])
    data = np.ones(len(rows), dtype=np.float64)
    adj = coo_matrix((data, (rows, cols)), shape=(nv, nv)).tocsr()
    # Convert multi-edges to unweighted adjacency
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)

    v = vertices.copy()
    for _ in range(iters):
        for factor in (lam, mu):
            avg = (adj @ v) * inv_deg[:, None]
            v = v + factor * (avg - v)
    return v


def subdivide_for_smoothness(vertices, triangles, tri_rgb, max_flat_mm=0.05, max_iters=2, tri_budget=600000):
    """Subdivide 1-to-4 + Taubin smooth if flat facet sagitta exceeds max_flat_mm."""
    v, t, c = vertices, triangles, tri_rgb
    if max_flat_mm is None or max_flat_mm <= 0 or len(t) == 0:
        return v, t, c

    for _ in range(max_iters):
        if len(t) * 4 > tri_budget:
            break
        cur_flat = estimate_max_flat_mm(v, t)
        if cur_flat <= max_flat_mm:
            break

        # Build unique midpoints per undirected edge
        e01 = np.sort(t[:, [0, 1]], axis=1)
        e12 = np.sort(t[:, [1, 2]], axis=1)
        e20 = np.sort(t[:, [2, 0]], axis=1)
        all_e = np.vstack([e01, e12, e20])
        e_view = np.ascontiguousarray(all_e).view(np.dtype((np.void, all_e.dtype.itemsize * 2))).ravel()
        _, uniq_idx, inv = np.unique(e_view, return_index=True, return_inverse=True)

        uniq_e = all_e[uniq_idx]
        mids = 0.5 * (v[uniq_e[:, 0]] + v[uniq_e[:, 1]])
        nv = len(v)
        m01 = inv[:len(t)] + nv
        m12 = inv[len(t):2 * len(t)] + nv
        m20 = inv[2 * len(t):] + nv

        v = np.vstack([v, mids])
        i0, i1, i2 = t[:, 0], t[:, 1], t[:, 2]
        t_new = np.vstack([
            np.column_stack([i0, m01, m20]),
            np.column_stack([i1, m12, m01]),
            np.column_stack([i2, m20, m12]),
            np.column_stack([m01, m12, m20]),
        ]).astype(np.int32)
        c = np.vstack([c, c, c, c])
        v = _taubin_smooth(v, t_new, iters=1)
        t = t_new

    return v, t, c


def process_parts(parts, smooth=True, max_flat_mm=0.05):
    """Weld and optionally smooth all PartMesh instances."""
    out = []
    for p in parts:
        v, t, c = clean_mesh(p.vertices, p.triangles, p.tri_rgb)
        if smooth and max_flat_mm > 0:
            v, t, c = subdivide_for_smoothness(v, t, c, max_flat_mm=max_flat_mm)
        out.append(PartMesh(name=p.name, vertices=v, triangles=t, tri_rgb=c))
    return out


def analyze_printability(parts, lang="zh"):
    """Compute mesh manifoldness, connected shells, volume/mass, and H3C/P3C bed fit."""
    if not parts:
        return {"ok": False, "html": ""}

    total_verts = 0
    total_tris = 0
    total_area_mm2 = 0.0
    total_vol_mm3 = 0.0
    boundary_edges = 0
    nonmanifold_edges = 0
    total_shells = 0

    g_min = np.min([p.vertices.min(axis=0) for p in parts], axis=0)
    g_max = np.max([p.vertices.max(axis=0) for p in parts], axis=0)
    dims = g_max - g_min

    for p in parts:
        v, t = p.vertices, p.triangles
        if len(t) == 0:
            continue
        total_verts += len(v)
        total_tris += len(t)

        v0, v1, v2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        total_area_mm2 += float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))
        total_vol_mm3 += float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

        edges = np.sort(
            np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1
        )
        e_view = np.ascontiguousarray(edges).view(np.dtype((np.void, edges.dtype.itemsize * 2))).ravel()
        _, counts = np.unique(e_view, return_counts=True)
        boundary_edges += int(np.sum(counts == 1))
        nonmanifold_edges += int(np.sum(counts > 2))

        rows = np.concatenate([t[:, 0], t[:, 1], t[:, 1], t[:, 2], t[:, 2], t[:, 0]])
        cols = np.concatenate([t[:, 1], t[:, 0], t[:, 2], t[:, 1], t[:, 0], t[:, 2]])
        adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(v), len(v)))
        n_comp, _ = connected_components(adj, directed=False)
        total_shells += int(n_comp)

    vol_cm3 = abs(total_vol_mm3) / 1000.0
    area_cm2 = total_area_mm2 / 100.0
    pla_g = vol_cm3 * 1.24

    fits_h3c = bool(np.all(dims <= np.array(PRINTER_BEDS["H3C"])))
    fits_p3c = bool(np.all(dims <= np.array(PRINTER_BEDS["P3C"])))
    watertight = boundary_edges == 0 and nonmanifold_edges == 0

    all_rgb = np.vstack([p.tri_rgb for p in parts])
    packed_c = (
        (all_rgb[:, 0].astype(np.uint32) << 16)
        | (all_rgb[:, 1].astype(np.uint32) << 8)
        | all_rgb[:, 2].astype(np.uint32)
    )
    n_colors = int(len(np.unique(packed_c)))

    summary = {
        "ok": True,
        "parts": len(parts),
        "vertices": total_verts,
        "triangles": total_tris,
        "dims_mm": tuple(round(float(x), 2) for x in dims),
        "area_cm2": round(area_cm2, 2),
        "volume_cm3": round(vol_cm3, 2),
        "pla_weight_g": round(pla_g, 1),
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "shells": total_shells,
        "n_colors": n_colors,
        "watertight": watertight,
        "fits_h3c": fits_h3c,
        "fits_p3c": fits_p3c,
    }

    if lang == "zh":
        dfm_bed = "🟢 P3C/H3C 均适配" if fits_p3c else ("🟡 需路由至 H3C 大床" if fits_h3c else "🔴 超出 H3C 最大尺寸")
        dfm_shell = "🟢 单一连通体" if total_shells == 1 else f"🟡 {total_shells} 个壳体（请确认已加支撑桥或按零件拆分）"
        dfm_wt = "🟢 水密流形通过" if watertight else f"🟡 开放边 {boundary_edges} / 非流形 {nonmanifold_edges}"
        dfm_col = (
            f"🟢 {n_colors} 色 (P3C 6+1 完美适配)" if n_colors <= 6
            else (f"🟢 {n_colors} 色 (H3C 8+1 完美适配)" if n_colors <= 8 else f"🔴 {n_colors} 色超出 H3C 8色上限，建议合并颜色")
        )
        html = (
            f"<b>[原生 3MF DFM-01~06 体检报告]</b><br>"
            f"• <b>DFM 尺寸匹配</b>: {dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm — {dfm_bed}<br>"
            f"• <b>DFM 连通孤岛</b>: {len(parts)} 零件 · {total_verts:,} 顶点 · {total_tris:,} 面 — {dfm_shell}<br>"
            f"• <b>DFM 色槽通道</b>: {dfm_col}<br>"
            f"• <b>DFM 水密门禁</b>: {dfm_wt} · 表面积 {area_cm2:.1f} cm² · 体积 {vol_cm3:.1f} cm³ (~{pla_g:.1f} g PLA)"
        )
    else:
        dfm_bed = "GREEN (Fits P3C & H3C)" if fits_p3c else ("YELLOW (Route to H3C)" if fits_h3c else "RED (Exceeds H3C)")
        dfm_shell = "GREEN (Single connected mesh)" if total_shells == 1 else f"YELLOW ({total_shells} shells - verify struts/parts)"
        dfm_wt = "GREEN (Watertight manifold)" if watertight else f"YELLOW (open edges: {boundary_edges}, non-manifold: {nonmanifold_edges})"
        dfm_col = (
            f"GREEN ({n_colors} colors, fits P3C 6+1)" if n_colors <= 6
            else (f"GREEN ({n_colors} colors, fits H3C 8+1)" if n_colors <= 8 else f"RED ({n_colors} colors exceeds H3C 8-color limit)")
        )
        html = (
            f"<b>[Native 3MF DFM-01..06 Printability Report]</b><br>"
            f"• <b>DFM Bed Fit</b>: {dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm — {dfm_bed}<br>"
            f"• <b>DFM Shells</b>: {len(parts)} part(s) · {total_verts:,} verts · {total_tris:,} tris — {dfm_shell}<br>"
            f"• <b>DFM Color Pool</b>: {dfm_col}<br>"
            f"• <b>DFM Manifold Gate</b>: {dfm_wt} · Area {area_cm2:.1f} cm² · Vol {vol_cm3:.1f} cm³ (~{pla_g:.1f} g PLA)"
        )

    summary["html"] = html
    return summary
