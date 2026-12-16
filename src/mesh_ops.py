"""Clean-room NumPy/SciPy mesh welding, smoothness subdivision, and printability checks."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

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


def _shell_components_stats(vertices, triangles):
    """Split vertices/triangles into vertex-connected shells with signed volume and bbox."""
    if len(vertices) == 0 or len(triangles) == 0:
        return [], np.zeros(0, dtype=np.int32)
    rows = np.concatenate([
        triangles[:, 0], triangles[:, 1], triangles[:, 1],
        triangles[:, 2], triangles[:, 2], triangles[:, 0],
    ])
    cols = np.concatenate([
        triangles[:, 1], triangles[:, 0], triangles[:, 2],
        triangles[:, 1], triangles[:, 0], triangles[:, 2],
    ])
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(vertices), len(vertices)))
    n_comp, comp_labels = connected_components(adj, directed=False)
    tri_comp = comp_labels[triangles[:, 0]]

    shells = []
    for cid in range(n_comp):
        mask = tri_comp == cid
        if not np.any(mask):
            continue
        sub_t = triangles[mask]
        v0 = vertices[sub_t[:, 0]]
        v1 = vertices[sub_t[:, 1]]
        v2 = vertices[sub_t[:, 2]]
        vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        used_v = np.unique(sub_t.ravel())
        pts = vertices[used_v]
        shells.append({
            "cid": cid,
            "mask": mask,
            "vol": vol,
            "min": pts.min(axis=0),
            "max": pts.max(axis=0),
            "sub_t": sub_t,
            "pts": pts,
        })
    return shells, tri_comp


def _cavity_shell_cids(shells):
    """Identify closed negative-volume shells enclosed inside any positive-volume shell."""
    pos_boxes = [(s["min"], s["max"]) for s in shells if s["vol"] > 1e-6]
    if not pos_boxes:
        return set()
    cav_cids = set()
    for s in shells:
        if s["vol"] >= -1e-6:
            continue
        cmin, cmax = s["min"], s["max"]
        for pmin, pmax in pos_boxes:
            if np.all(cmin >= pmin - 1e-4) and np.all(cmax <= pmax + 1e-4):
                cav_cids.add(s["cid"])
                break
    return cav_cids


def remove_interior_cavities(vertices, triangles, tri_rgb):
    """Remove trapped interior negative-volume voids enclosed inside positive outer shells."""
    shells, tri_comp = _shell_components_stats(vertices, triangles)
    if len(shells) <= 1:
        return vertices, triangles, tri_rgb, 0

    cav_cids = _cavity_shell_cids(shells)
    if not cav_cids:
        return vertices, triangles, tri_rgb, 0

    keep_mask = ~np.isin(tri_comp, list(cav_cids))
    kept_t = triangles[keep_mask]
    kept_rgb = tri_rgb[keep_mask]
    if len(kept_t) == 0:
        return vertices, triangles, tri_rgb, 0

    used_v, final_inv = np.unique(kept_t.ravel(), return_inverse=True)
    return vertices[used_v], final_inv.reshape(-1, 3).astype(np.int32), kept_rgb, len(cav_cids)


def _sample_shell_surface_pts(vertices, sub_t, step_mm=0.40, max_pts=20000):
    """Sample shell vertices + dense points along long edges/centroids for proximity check."""
    used_v = np.unique(sub_t.ravel())
    pts = [vertices[used_v]]
    if len(sub_t) <= 8000:
        v0 = vertices[sub_t[:, 0]]
        v1 = vertices[sub_t[:, 1]]
        v2 = vertices[sub_t[:, 2]]
        pts.append((v0 + v1 + v2) / 3.0)
        # Sample along edges longer than step_mm so intersecting bond cylinders meet atom walls
        edges = np.unique(np.sort(np.vstack([sub_t[:, [0, 1]], sub_t[:, [1, 2]], sub_t[:, [2, 0]]]), axis=1), axis=0)
        p_a = vertices[edges[:, 0]]
        p_b = vertices[edges[:, 1]]
        lens = np.linalg.norm(p_b - p_a, axis=1)
        long_mask = lens > step_mm
        if np.any(long_mask):
            max_seg = int(min(24, np.ceil(lens[long_mask].max() / step_mm)))
            if max_seg >= 2:
                ts = np.linspace(0.0, 1.0, max_seg + 1, dtype=np.float32)[1:-1]
                extra = p_a[long_mask][:, None, :] + ts[None, :, None] * (p_b[long_mask] - p_a[long_mask])[:, None, :]
                pts.append(extra.reshape(-1, 3))
    out = np.vstack(pts)
    if len(out) > max_pts:
        step = max(1, len(out) // max_pts)
        out = out[::step]
    return out


def _count_printed_bodies(solid_shells, proximity_mm=0.45):
    """Group solid shells whose surfaces come within `proximity_mm` via union-find."""
    n = len(solid_shells)
    if n <= 1:
        return n
    parent = list(range(n))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    trees = {}
    for i in range(n):
        si = solid_shells[i]
        for j in range(i + 1, n):
            if _find(i) == _find(j):
                continue
            sj = solid_shells[j]
            if not (np.all(si["max"] + proximity_mm >= sj["min"]) and np.all(sj["max"] + proximity_mm >= si["min"])):
                continue
            if i not in trees:
                trees[i] = cKDTree(si["sample_pts"])
            dists, _ = trees[i].query(sj["sample_pts"], distance_upper_bound=proximity_mm)
            if np.any(dists <= proximity_mm):
                _union(i, j)

    return len({_find(i) for i in range(n)})


def process_parts(parts, smooth=True, max_flat_mm=0.05, remove_cavities=True):
    """Weld, optionally remove interior negative-volume cavities, and smooth all PartMesh instances."""
    out = []
    for p in parts:
        v, t, c = clean_mesh(p.vertices, p.triangles, p.tri_rgb)
        if remove_cavities:
            v, t, c, _ = remove_interior_cavities(v, t, c)
        if smooth and max_flat_mm > 0:
            v, t, c = subdivide_for_smoothness(v, t, c, max_flat_mm=max_flat_mm)
        out.append(PartMesh(name=p.name, vertices=v, triangles=t, tri_rgb=c))
    return out


def analyze_printability(parts, lang="zh", proximity_mm=0.45):
    """Compute mesh manifoldness, 0.45mm proximity printed bodies, interior cavities, and H3C/P3C bed fit."""
    if not parts:
        return {"ok": False, "html": ""}

    total_verts = 0
    total_tris = 0
    total_area_mm2 = 0.0
    total_vol_mm3 = 0.0
    boundary_edges = 0
    nonmanifold_edges = 0
    total_shells = 0
    interior_cavities = 0
    solid_shells = []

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

        shells, _ = _shell_components_stats(v, t)
        total_shells += len(shells)
        cav_cids = _cavity_shell_cids(shells)
        interior_cavities += len(cav_cids)
        for s in shells:
            if s["cid"] in cav_cids:
                continue
            solid_shells.append({
                "min": s["min"],
                "max": s["max"],
                "sample_pts": _sample_shell_surface_pts(v, s["sub_t"], step_mm=min(0.40, proximity_mm)),
            })

    printed_bodies = _count_printed_bodies(solid_shells, proximity_mm=proximity_mm)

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
        "printed_bodies": printed_bodies,
        "interior_cavities": interior_cavities,
        "n_colors": n_colors,
        "watertight": watertight,
        "fits_h3c": fits_h3c,
        "fits_p3c": fits_p3c,
    }

    if lang == "zh":
        dfm_bed = "🟢 P3C/H3C 均适配" if fits_p3c else ("🟡 需路由至 H3C 大床" if fits_h3c else "🔴 超出 H3C 最大尺寸")
        dfm_shell = (
            f"🟢 单一打印体 (融合 {total_shells} 个壳体)"
            if printed_bodies == 1
            else f"🟡 {printed_bodies} 个独立打印体 ({total_shells} 壳体，请确认已加支撑桥或按零件拆分)"
        )
        cav_note = f" · 内部空腔 {interior_cavities} 处" if interior_cavities else ""
        dfm_wt = "🟢 水密流形通过" if watertight else f"🟡 开放边 {boundary_edges} / 非流形 {nonmanifold_edges}"
        dfm_col = (
            f"🟢 {n_colors} 色 (P3C 6+1 完美适配)" if n_colors <= 6
            else (f"🟢 {n_colors} 色 (H3C 8+1 完美适配)" if n_colors <= 8 else f"🔴 {n_colors} 色超出 H3C 8色上限，建议合并颜色")
        )
        html = (
            f"<b>[PDBPrint 3MF DFM-01~06 体检报告]</b><br>"
            f"• <b>DFM 尺寸匹配</b>: {dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm — {dfm_bed}<br>"
            f"• <b>DFM 打印体检测 (0.45mm邻接)</b>: {len(parts)} 零件 · {total_verts:,} 顶点 · {total_tris:,} 面 — {dfm_shell}{cav_note}<br>"
            f"• <b>DFM 色槽通道</b>: {dfm_col}<br>"
            f"• <b>DFM 水密门禁</b>: {dfm_wt} · 表面积 {area_cm2:.1f} cm² · 体积 {vol_cm3:.1f} cm³ (~{pla_g:.1f} g PLA)"
        )
    else:
        dfm_bed = "GREEN (Fits P3C & H3C)" if fits_p3c else ("YELLOW (Route to H3C)" if fits_h3c else "RED (Exceeds H3C)")
        dfm_shell = (
            f"GREEN (1 printed body across {total_shells} shell(s))"
            if printed_bodies == 1
            else f"YELLOW ({printed_bodies} separate bodies / {total_shells} shells - verify struts/parts)"
        )
        cav_note = f" · {interior_cavities} interior cavity(s)" if interior_cavities else ""
        dfm_wt = "GREEN (Watertight manifold)" if watertight else f"YELLOW (open edges: {boundary_edges}, non-manifold: {nonmanifold_edges})"
        dfm_col = (
            f"GREEN ({n_colors} colors, fits P3C 6+1)" if n_colors <= 6
            else (f"GREEN ({n_colors} colors, fits H3C 8+1)" if n_colors <= 8 else f"RED ({n_colors} colors exceeds H3C 8-color limit)")
        )
        html = (
            f"<b>[PDBPrint 3MF DFM-01..06 Printability Report]</b><br>"
            f"• <b>DFM Bed Fit</b>: {dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm — {dfm_bed}<br>"
            f"• <b>DFM Bodies (0.45mm proximity)</b>: {len(parts)} part(s) · {total_verts:,} verts · {total_tris:,} tris — {dfm_shell}{cav_note}<br>"
            f"• <b>DFM Color Pool</b>: {dfm_col}<br>"
            f"• <b>DFM Manifold Gate</b>: {dfm_wt} · Area {area_cm2:.1f} cm² · Vol {vol_cm3:.1f} cm³ (~{pla_g:.1f} g PLA)"
        )

    summary["html"] = html
    return summary
