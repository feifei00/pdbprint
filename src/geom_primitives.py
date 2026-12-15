"""Clean-room watertight primitive mesh builders (Angstroms) for ChimeraX Surface models."""

import numpy as np


def hex_to_rgba(hex_c, alpha=255):
    h = hex_c.lstrip("#")
    return np.array(
        [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(alpha)],
        dtype=np.uint8,
    )


def _orthonormal_basis(axis):
    """Return right-handed (u, v, w) where w == unit(axis)."""
    w = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(w)
    if n < 1e-12:
        return None
    w = w / n
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(w, ref)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    return u, v, w


def make_cylinder(p1, p2, radius, segments=12, extend=0.0):
    """Build a watertight capped cylinder between p1 and p2 (extend > 0 embeds ends solidly)."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    delta = p2 - p1
    length = float(np.linalg.norm(delta))
    if length < 1e-6 or radius <= 0:
        return None

    basis = _orthonormal_basis(delta)
    if basis is None:
        return None
    u, v, w = basis

    if extend > 0:
        p1 = p1 - w * extend
        p2 = p2 + w * extend

    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    circle = radius * (cos_a * u + sin_a * v)

    ring1 = p1 + circle  # 0 .. segments-1
    ring2 = p2 + circle  # segments .. 2*segments-1
    verts = np.vstack([ring1, ring2, p1[None, :], p2[None, :]]).astype(np.float32)

    c1 = 2 * segments
    c2 = 2 * segments + 1
    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        # Side quad (2 tris, outward normal)
        tris.append((i, j, segments + j))
        tris.append((i, segments + j, segments + i))
        # Bottom cap (-w normal)
        tris.append((c1, j, i))
        # Top cap (+w normal)
        tris.append((c2, segments + i, segments + j))

    return verts, np.asarray(tris, dtype=np.int32)


def make_sphere(center, radius, lat_seg=10, lon_seg=16):
    """Build a watertight UV sphere centered at `center`."""
    center = np.asarray(center, dtype=np.float64)
    if radius <= 0:
        return None

    verts = [center + np.array([0.0, 0.0, radius])]
    for i in range(1, lat_seg):
        theta = np.pi * i / lat_seg
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(lon_seg):
            phi = 2.0 * np.pi * j / lon_seg
            verts.append(
                center + radius * np.array([st * np.cos(phi), st * np.sin(phi), ct])
            )
    verts.append(center + np.array([0.0, 0.0, -radius]))
    verts = np.asarray(verts, dtype=np.float32)

    tris = []
    # Top cap (pole = 0)
    for j in range(lon_seg):
        jn = (j + 1) % lon_seg
        tris.append((0, 1 + j, 1 + jn))

    # Middle bands
    for i in range(lat_seg - 2):
        r0 = 1 + i * lon_seg
        r1 = 1 + (i + 1) * lon_seg
        for j in range(lon_seg):
            jn = (j + 1) % lon_seg
            tris.append((r0 + j, r1 + j, r1 + jn))
            tris.append((r0 + j, r1 + jn, r0 + jn))

    # Bottom cap
    bot = len(verts) - 1
    rb = 1 + (lat_seg - 2) * lon_seg
    for j in range(lon_seg):
        jn = (j + 1) % lon_seg
        tris.append((bot, rb + jn, rb + j))

    return verts, np.asarray(tris, dtype=np.int32)


def make_torus_with_spokes(ring_pts, ring_radius, tube_radius, spoke_indices=(0, 2, 4), n_major=24, n_minor=10):
    """Build a watertight aromatic pi-ring torus + radial spoke cylinders welded to ring atoms."""
    pts = np.asarray(ring_pts, dtype=np.float64)
    center = pts.mean(axis=0)
    centered = pts - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[2]
    basis = _orthonormal_basis(normal)
    if basis is None:
        return []
    u, v, w = basis

    # Build torus vertices
    thetas = np.linspace(0.0, 2.0 * np.pi, n_major, endpoint=False)
    phis = np.linspace(0.0, 2.0 * np.pi, n_minor, endpoint=False)
    t_verts = []
    for th in thetas:
        radial = np.cos(th) * u + np.sin(th) * v
        rc = center + ring_radius * radial
        for ph in phis:
            offset = tube_radius * (np.cos(ph) * radial + np.sin(ph) * w)
            t_verts.append(rc + offset)
    t_verts = np.asarray(t_verts, dtype=np.float32)

    t_tris = []
    for i in range(n_major):
        inext = (i + 1) % n_major
        for j in range(n_minor):
            jnext = (j + 1) % n_minor
            a = i * n_minor + j
            b = inext * n_minor + j
            c = inext * n_minor + jnext
            d = i * n_minor + jnext
            t_tris.append((a, b, c))
            t_tris.append((a, c, d))

    meshes = [(t_verts, np.asarray(t_tris, dtype=np.int32))]

    for idx in spoke_indices:
        if 0 <= idx < len(pts):
            atom_pt = pts[idx]
            dvec = atom_pt - center
            dnorm = np.linalg.norm(dvec)
            if dnorm > 1e-4:
                # Start slightly inside the torus center-line and end inside the atom
                start_pt = center + (ring_radius * 0.85) * (dvec / dnorm)
                cyl = make_cylinder(start_pt, atom_pt, radius=tube_radius * 0.92, segments=10, extend=0.05)
                if cyl is not None:
                    meshes.append(cyl)
    return meshes


def _compute_normals_numpy(verts, tris):
    normals = np.zeros_like(verts, dtype=np.float64)
    v0 = verts[tris[:, 0]].astype(np.float64)
    v1 = verts[tris[:, 1]].astype(np.float64)
    v2 = verts[tris[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(norms, 1e-12)).astype(np.float32)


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
