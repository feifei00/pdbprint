"""Subunit interface magnet holes & half-split pocket clipping (manifold3d + Bambu negative_part)."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geom_primitives import attach_colored_surface, hex_to_rgba, make_cylinder
from .mesh_extract import PartMesh
from .mesh_ops import clean_mesh


@dataclass
class MagnetSpec:
    diam_mm: float = 4.0
    depth_mm: float = 2.0
    radial_tol_mm: float = 0.20
    depth_tol_mm: float = 0.20
    chamfer_mm: float = 0.40
    min_spacing_mm: float = 12.0
    max_per_pair: int = 2


@dataclass
class MagnetSite:
    part_a_idx: int
    part_b_idx: int
    center_mm: np.ndarray
    normal_a_to_b: np.ndarray


def has_manifold3d():
    try:
        import manifold3d  # noqa: F401
        return True
    except Exception:
        return False


def _orthonormal_basis(axis):
    w = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(w)
    if n < 1e-12:
        w = np.array([0.0, 0.0, 1.0])
    else:
        w = w / n
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(w, ref)
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(w, u)
    return u, v, w


def make_chamfered_hole_mesh(center_mm, normal_into_part, spec: MagnetSpec, segments=28):
    """
    Build a watertight chamfered blind-hole cylinder solid (in mm).
    Extends 0.5 mm outward past `center_mm` to prevent coplanar z-fighting during Boolean subtraction.
    """
    u, v, w = _orthonormal_basis(normal_into_part)
    center = np.asarray(center_mm, dtype=np.float64)

    r_hole = 0.5 * float(spec.diam_mm) + float(spec.radial_tol_mm)
    r_chamfer = r_hole + float(spec.chamfer_mm)
    depth = float(spec.depth_mm) + float(spec.depth_tol_mm)
    ch_h = min(float(spec.chamfer_mm), 0.45 * depth)
    out_ext = 0.50

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    unit_circle = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v

    # Profile axial stations from outside (-out_ext) -> entry (0) -> chamfer end (+ch_h) -> bottom (+depth)
    ring_out = (center - w * out_ext) + r_chamfer * unit_circle
    ring_ent = center + r_chamfer * unit_circle
    ring_ch = (center + w * ch_h) + r_hole * unit_circle
    ring_bot = (center + w * depth) + r_hole * unit_circle

    c_top = center - w * out_ext
    c_bot = center + w * depth

    verts = np.vstack([ring_out, ring_ent, ring_ch, ring_bot, c_top[None, :], c_bot[None, :]]).astype(np.float64)
    idx_top = 4 * segments
    idx_bot = 4 * segments + 1

    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        # Top cap (-w normal)
        tris.append((idx_top, j, i))
        # Outer extension wall
        tris.append((i, j, segments + j))
        tris.append((i, segments + j, segments + i))
        # Chamfer frustum wall
        tris.append((segments + i, segments + j, 2 * segments + j))
        tris.append((segments + i, 2 * segments + j, 2 * segments + i))
        # Inner bore wall
        tris.append((2 * segments + i, 2 * segments + j, 3 * segments + j))
        tris.append((2 * segments + i, 3 * segments + j, 3 * segments + i))
        # Bottom cap (+w normal)
        tris.append((idx_bot, 3 * segments + i, 3 * segments + j))

    return verts, np.asarray(tris, dtype=np.int32)


def _select_spaced_sites(pts, max_sites, min_spacing_mm):
    """Pick up to max_sites points well separated and near the interior centroid."""
    if len(pts) == 0:
        return []
    centroid = pts.mean(axis=0)
    # Start from point closest to centroid (deepest inside contact patch)
    d_cent = np.linalg.norm(pts - centroid, axis=1)
    chosen = [pts[int(np.argmin(d_cent))]]
    if max_sites <= 1:
        return chosen

    for _ in range(1, max_sites):
        d_min = np.min([np.linalg.norm(pts - c, axis=1) for c in chosen], axis=0)
        best_i = int(np.argmax(d_min))
        if float(d_min[best_i]) < float(min_spacing_mm):
            break
        chosen.append(pts[best_i])
    return chosen


def find_interface_magnet_sites(parts, spec: MagnetSpec, contact_band_mm=3.5):
    """Detect contacting pairs across PartMesh objects and return MagnetSite placements."""
    if len(parts) < 2:
        return []

    trees = [cKDTree(p.vertices) for p in parts]
    centroids = [p.vertices.mean(axis=0) for p in parts]
    sites = []

    for i in range(len(parts)):
        vi = parts[i].vertices
        for j in range(i + 1, len(parts)):
            vj = parts[j].vertices
            dists, idxs = trees[j].query(vi, distance_upper_bound=contact_band_mm)
            mask = np.isfinite(dists) & (dists <= contact_band_mm)
            if int(np.sum(mask)) < 8:
                continue

            pts_a = vi[mask]
            pts_b = vj[idxs[mask]]
            mids = 0.5 * (pts_a + pts_b)

            centered = mids - mids.mean(axis=0)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal = vh[2]
            if float(np.dot(normal, centroids[j] - centroids[i])) < 0:
                normal = -normal
            normal = normal / max(float(np.linalg.norm(normal)), 1e-12)

            picked = _select_spaced_sites(mids, spec.max_per_pair, spec.min_spacing_mm)
            for p_c in picked:
                sites.append(
                    MagnetSite(
                        part_a_idx=i,
                        part_b_idx=j,
                        center_mm=p_c.astype(np.float64),
                        normal_a_to_b=normal.astype(np.float64),
                    )
                )
    return sites


def _to_manifold(vertices, triangles):
    try:
        import manifold3d as m3

        v, t, _ = clean_mesh(
            vertices,
            triangles,
            np.zeros((len(triangles), 3), dtype=np.uint8),
        )
        if len(v) == 0 or len(t) == 0:
            return None
        mesh = m3.Mesh(
            vert_properties=np.asarray(v, dtype=np.float32),
            tri_verts=np.asarray(t, dtype=np.uint32),
        )
        mesh.merge()
        mf = m3.Manifold(mesh)
        if mf.status() != m3.Error.NoError or mf.is_empty():
            return None
        return mf
    except Exception:
        return None


def _from_manifold_with_colors(mf, orig_centroids, orig_rgb):
    mesh = mf.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    tris = np.asarray(mesh.tri_verts, dtype=np.int32)
    if len(tris) == 0:
        return None

    new_centroids = verts[tris].mean(axis=1)
    tree = cKDTree(orig_centroids)
    _, nn = tree.query(new_centroids)
    tri_rgb = orig_rgb[nn]
    return verts, tris, tri_rgb


def _clip_parts_by_plane_fallback(parts, n, d, orig_centroids, orig_rgb):
    """
    Exact triangle-mesh half-space clipper + Delaunay/even-odd planar capper.
    Handles meshes with minor non-manifold pinch edges cleanly without manifold3d.
    """
    from scipy.spatial import Delaunay

    u, v_ax, _ = _orthonormal_basis(n)
    pos_verts, pos_tris, pos_rgbs = [], [], []
    neg_verts, neg_tris, neg_rgbs = [], [], []
    pos_v_off = 0
    neg_v_off = 0
    seg_2d_p1 = []
    seg_2d_p2 = []

    def _to_2d(pts3):
        return np.column_stack([pts3 @ u, pts3 @ v_ax])

    for part in parts:
        verts = part.vertices
        tris = part.triangles
        rgbs = part.tri_rgb
        if len(tris) == 0:
            continue

        s = (verts @ n) - d
        s = np.where(np.abs(s) < 1e-6, 1e-6, s)

        p_v_list = [verts]
        p_t_list = []
        p_c_list = []
        n_v_list = [verts]
        n_t_list = []
        n_c_list = []
        pv_off = len(verts)
        nv_off = len(verts)

        tri_s = s[tris]
        above = tri_s > 0
        count_above = np.sum(above, axis=1)

        all_pos = count_above == 3
        all_neg = count_above == 0
        if np.any(all_pos):
            p_t_list.append(tris[all_pos])
            p_c_list.append(rgbs[all_pos])
        if np.any(all_neg):
            n_t_list.append(tris[all_neg])
            n_c_list.append(rgbs[all_neg])

        cross_idx = np.where((count_above == 1) | (count_above == 2))[0]
        new_p_pts = []
        new_n_pts = []
        new_p_tris = []
        new_p_rgbs = []
        new_n_tris = []
        new_n_rgbs = []

        for ti in cross_idx.tolist():
            i0, i1, i2 = tris[ti]
            s0, s1, s2 = float(s[i0]), float(s[i1]), float(s[i2])
            rgb = rgbs[ti]
            abv0, abv1, abv2 = s0 > 0, s1 > 0, s2 > 0

            # Rotate cyclic order so `a` is the isolated vertex
            if abv0 != abv1 and abv0 != abv2:
                ia, ib, ic = i0, i1, i2
                sa, sb, sc = s0, s1, s2
            elif abv1 != abv0 and abv1 != abv2:
                ia, ib, ic = i1, i2, i0
                sa, sb, sc = s1, s2, s0
            else:
                ia, ib, ic = i2, i0, i1
                sa, sb, sc = s2, s0, s1

            va, vb, vc = verts[ia], verts[ib], verts[ic]
            p_ab = va + (sa / (sa - sb)) * (vb - va)
            p_ac = va + (sa / (sa - sc)) * (vc - va)

            seg_2d_p1.append((float(p_ab @ u), float(p_ab @ v_ax)))
            seg_2d_p2.append((float(p_ac @ u), float(p_ac @ v_ax)))

            pi_ab = pv_off + len(new_p_pts)
            pi_ac = pi_ab + 1
            new_p_pts.extend([p_ab, p_ac])

            ni_ab = nv_off + len(new_n_pts)
            ni_ac = ni_ab + 1
            new_n_pts.extend([p_ab, p_ac])

            if sa > 0:
                new_p_tris.append((ia, pi_ab, pi_ac))
                new_p_rgbs.append(rgb)
                new_n_tris.extend([(ib, ic, ni_ac), (ib, ni_ac, ni_ab)])
                new_n_rgbs.extend([rgb, rgb])
            else:
                new_n_tris.append((ia, ni_ab, ni_ac))
                new_n_rgbs.append(rgb)
                new_p_tris.extend([(ib, ic, pi_ac), (ib, pi_ac, pi_ab)])
                new_p_rgbs.extend([rgb, rgb])

        if new_p_pts:
            p_v_list.append(np.asarray(new_p_pts, dtype=np.float64))
        if new_p_tris:
            p_t_list.append(np.asarray(new_p_tris, dtype=np.int32))
            p_c_list.append(np.asarray(new_p_rgbs, dtype=np.uint8))

        if new_n_pts:
            n_v_list.append(np.asarray(new_n_pts, dtype=np.float64))
        if new_n_tris:
            n_t_list.append(np.asarray(new_n_tris, dtype=np.int32))
            n_c_list.append(np.asarray(new_n_rgbs, dtype=np.uint8))

        if p_t_list:
            pv = np.vstack(p_v_list)
            pt = np.vstack(p_t_list) + pos_v_off
            pos_verts.append(pv)
            pos_tris.append(pt)
            pos_rgbs.append(np.vstack(p_c_list))
            pos_v_off += len(pv)
        if n_t_list:
            nv = np.vstack(n_v_list)
            nt = np.vstack(n_t_list) + neg_v_off
            neg_verts.append(nv)
            neg_tris.append(nt)
            neg_rgbs.append(np.vstack(n_c_list))
            neg_v_off += len(nv)

    if not pos_tris or not neg_tris:
        raise RuntimeError("Split plane did not divide the mesh into two parts.")

    v_pos = np.vstack(pos_verts)
    t_pos = np.vstack(pos_tris)
    c_pos = np.vstack(pos_rgbs)
    v_neg = np.vstack(neg_verts)
    t_neg = np.vstack(neg_tris)
    c_neg = np.vstack(neg_rgbs)

    cap_centroids_3d = np.empty((0, 3), dtype=np.float64)
    if len(seg_2d_p1) >= 3:
        sp1 = np.asarray(seg_2d_p1, dtype=np.float64)
        sp2 = np.asarray(seg_2d_p2, dtype=np.float64)
        all_2d = np.vstack([sp1, sp2])
        q2 = np.rint(all_2d / 1e-4).astype(np.int64)
        q2_view = np.ascontiguousarray(q2).view(np.dtype((np.void, q2.dtype.itemsize * 2))).ravel()
        _, uniq_i = np.unique(q2_view, return_index=True)
        pts_2d = all_2d[uniq_i]

        if len(pts_2d) >= 3:
            tri2d = Delaunay(pts_2d)
            simplices = tri2d.simplices
            centroids_2d = pts_2d[simplices].mean(axis=1)
            cx = centroids_2d[:, 0:1]
            cy = centroids_2d[:, 1:2]

            y1 = sp1[:, 1][None, :]
            y2 = sp2[:, 1][None, :]
            x1 = sp1[:, 0][None, :]
            x2 = sp2[:, 0][None, :]
            cond_y = (y1 > cy) != (y2 > cy)
            denom = np.where(np.abs(y2 - y1) > 1e-12, y2 - y1, 1e-12)
            x_int = x1 + (cy - y1) * (x2 - x1) / denom
            crossings = np.sum(cond_y & (cx < x_int), axis=1)
            inside = (crossings % 2) == 1

            cap_simplices = simplices[inside]
            if len(cap_simplices) > 0:
                cap_v3 = d * n[None, :] + pts_2d[:, 0:1] * u[None, :] + pts_2d[:, 1:2] * v_ax[None, :]
                # Ensure consistent winding: pos cap normal == -n, neg cap normal == +n
                p0 = cap_v3[cap_simplices[:, 0]]
                p1 = cap_v3[cap_simplices[:, 1]]
                p2 = cap_v3[cap_simplices[:, 2]]
                cap_norms = np.cross(p1 - p0, p2 - p0)
                dot_n = cap_norms @ n

                cap_pos_t = cap_simplices.copy()
                flip_pos = dot_n > 0
                cap_pos_t[flip_pos] = cap_pos_t[flip_pos][:, [0, 2, 1]]

                cap_neg_t = cap_simplices.copy()
                flip_neg = dot_n < 0
                cap_neg_t[flip_neg] = cap_neg_t[flip_neg][:, [0, 2, 1]]

                cap_centroids_3d = cap_v3[cap_simplices].mean(axis=1)
                c_tree = cKDTree(orig_centroids)
                _, cap_nn = c_tree.query(cap_centroids_3d)
                cap_rgb = orig_rgb[cap_nn]

                t_pos = np.vstack([t_pos, cap_pos_t + len(v_pos)])
                v_pos = np.vstack([v_pos, cap_v3])
                c_pos = np.vstack([c_pos, cap_rgb])

                t_neg = np.vstack([t_neg, cap_neg_t + len(v_neg)])
                v_neg = np.vstack([v_neg, cap_v3])
                c_neg = np.vstack([c_neg, cap_rgb])

    v_pos, t_pos, c_pos = clean_mesh(v_pos, t_pos, c_pos)
    v_neg, t_neg, c_neg = clean_mesh(v_neg, t_neg, c_neg)
    return (v_pos, t_pos, c_pos), (v_neg, t_neg, c_neg), cap_centroids_3d


def split_parts_with_plane(parts, axis="x", offset_mm=0.0, spec: MagnetSpec = None):
    """
    Slice mesh(es) into two halves along an X/Y/Z plane (via manifold3d when closed/manifold,
    or exact triangle clipping + planar Delaunay capper fallback) and place symmetric magnets.
    """
    if not parts:
        return [], []

    if spec is None:
        spec = MagnetSpec()

    axis_map = {
        "x": np.array([1.0, 0.0, 0.0]),
        "y": np.array([0.0, 1.0, 0.0]),
        "z": np.array([0.0, 0.0, 1.0]),
    }
    n = axis_map.get((axis or "x").lower(), axis_map["x"])

    all_v = np.vstack([p.vertices for p in parts])
    g_center = 0.5 * (all_v.min(axis=0) + all_v.max(axis=0))
    d = float(np.dot(g_center, n) + float(offset_mm))

    orig_centroids = np.vstack([p.vertices[p.triangles].mean(axis=1) for p in parts])
    orig_rgb = np.vstack([p.tri_rgb for p in parts])

    res_pos = None
    res_neg = None
    interior_cut_pts = None

    if has_manifold3d():
        mfs = [_to_manifold(p.vertices, p.triangles) for p in parts]
        if all(mf is not None for mf in mfs):
            import manifold3d as m3

            pos_halves, neg_halves = [], []
            for mf in mfs:
                ha, hb = mf.split_by_plane(n.tolist(), d)
                if not ha.is_empty():
                    pos_halves.append(ha)
                if not hb.is_empty():
                    neg_halves.append(hb)
            if pos_halves and neg_halves:
                mf_pos = (
                    m3.Manifold.batch_boolean(pos_halves, m3.OpType.Add)
                    if len(pos_halves) > 1
                    else pos_halves[0]
                )
                mf_neg = (
                    m3.Manifold.batch_boolean(neg_halves, m3.OpType.Add)
                    if len(neg_halves) > 1
                    else neg_halves[0]
                )
                res_pos = _from_manifold_with_colors(mf_pos, orig_centroids, orig_rgb)
                res_neg = _from_manifold_with_colors(mf_neg, orig_centroids, orig_rgb)

    if res_pos is None or res_neg is None:
        res_pos, res_neg, cap_cents = _clip_parts_by_plane_fallback(parts, n, d, orig_centroids, orig_rgb)
        if len(cap_cents) >= 3:
            interior_cut_pts = cap_cents

    v_pos, t_pos, c_pos = res_pos
    v_neg, t_neg, c_neg = res_neg
    normal_pos_to_neg = -n if float(np.mean(v_pos @ n)) >= float(np.mean(v_neg @ n)) else n

    part_a = PartMesh(name="protein_half_A", vertices=v_pos, triangles=t_pos, tri_rgb=c_pos)
    part_b = PartMesh(name="protein_half_B", vertices=v_neg, triangles=t_neg, tri_rgb=c_neg)

    if interior_cut_pts is not None and len(interior_cut_pts) >= 3:
        cut_cent = interior_cut_pts.mean(axis=0)
        inset_pts = cut_cent + 0.72 * (interior_cut_pts - cut_cent)
        inset_pts = inset_pts - ((inset_pts @ n - d)[:, None]) * n
        picked = _select_spaced_sites(inset_pts, min(max(1, spec.max_per_pair), 3), spec.min_spacing_mm)
    else:
        cut_mask = np.abs(v_pos @ n - d) < 0.08
        cut_pts = v_pos[cut_mask]
        if len(cut_pts) >= 3:
            cut_cent = cut_pts.mean(axis=0)
            inset_pts = cut_cent + 0.68 * (cut_pts - cut_cent)
            inset_pts = inset_pts - ((inset_pts @ n - d)[:, None]) * n
            picked = _select_spaced_sites(inset_pts, min(max(1, spec.max_per_pair), 3), spec.min_spacing_mm)
        else:
            picked = []

    sites = [
        MagnetSite(
            part_a_idx=0,
            part_b_idx=1,
            center_mm=p_c.astype(np.float64),
            normal_a_to_b=normal_pos_to_neg.astype(np.float64),
        )
        for p_c in picked
    ]
    return [part_a, part_b], sites


def apply_magnet_holes(parts, sites, spec: MagnetSpec, engine="auto"):
    """
    Carve chamfered magnet blind holes on paired parts.
    Tries true manifold3d Boolean per part when engine=='auto', automatically falling back
    to Bambu negative_part cavities if manifold3d is missing or a mesh is non-manifold.
    """
    if not parts or not sites:
        return parts, {}, {"n_sites": 0, "n_holes_manifold": 0, "n_holes_negpart": 0, "engine_used": "none"}

    use_m3 = (engine == "auto") and has_manifold3d()
    per_part_holes = {i: [] for i in range(len(parts))}
    for s in sites:
        if 0 <= s.part_a_idx < len(parts):
            # Hole into part A goes opposite to A->B normal
            per_part_holes[s.part_a_idx].append(make_chamfered_hole_mesh(s.center_mm, -s.normal_a_to_b, spec))
        if 0 <= s.part_b_idx < len(parts):
            # Hole into part B goes along A->B normal
            per_part_holes[s.part_b_idx].append(make_chamfered_hole_mesh(s.center_mm, s.normal_a_to_b, spec))

    updated_parts = []
    negative_parts_map = {}
    n_manifold = 0
    n_negpart = 0

    for idx, p in enumerate(parts):
        holes = per_part_holes.get(idx, [])
        if not holes:
            updated_parts.append(p)
            continue

        carved_ok = False
        if use_m3:
            try:
                import manifold3d as m3

                part_mf = _to_manifold(p.vertices, p.triangles)
                if part_mf is not None:
                    hole_mfs = []
                    for hv, ht in holes:
                        hm = _to_manifold(hv, ht)
                        if hm is not None:
                            hole_mfs.append(hm)
                    if hole_mfs:
                        orig_cent = p.vertices[p.triangles].mean(axis=1)
                        holes_union = (
                            m3.Manifold.batch_boolean(hole_mfs, m3.OpType.Add)
                            if len(hole_mfs) > 1
                            else hole_mfs[0]
                        )
                        diff_mf = part_mf - holes_union
                        res = _from_manifold_with_colors(diff_mf, orig_cent, p.tri_rgb)
                        if res is not None:
                            nv, nt, nc = res
                            updated_parts.append(PartMesh(name=p.name, vertices=nv, triangles=nt, tri_rgb=nc))
                            n_manifold += len(hole_mfs)
                            carved_ok = True
            except Exception:
                carved_ok = False

        if not carved_ok:
            updated_parts.append(p)
            cavs = []
            for h_i, (hv, ht) in enumerate(holes):
                cavs.append(
                    PartMesh(
                        name=f"{p.name}_magnet_hole_{h_i + 1}",
                        vertices=hv,
                        triangles=ht,
                        tri_rgb=np.tile(np.array([[236, 72, 153]], dtype=np.uint8), (len(ht), 1)),
                    )
                )
            negative_parts_map[idx] = cavs
            n_negpart += len(cavs)

    if n_manifold > 0 and n_negpart > 0:
        used_lbl = "hybrid (manifold3d + negative_part)"
    elif n_manifold > 0:
        used_lbl = "manifold3d"
    else:
        used_lbl = "negative_part"

    return updated_parts, negative_parts_map, {
        "n_sites": len(sites),
        "n_holes_manifold": n_manifold,
        "n_holes_negpart": n_negpart,
        "engine_used": used_lbl,
    }


def clear_magnet_preview(session):
    to_close = [m for m in session.models.list() if (getattr(m, "name", "") or "") == "Print_MagnetPreview"]
    if to_close:
        session.models.close(to_close)


def preview_magnet_sites_in_chimerax(session, sites, spec: MagnetSpec, transform_info, parent_model=None):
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
