"""Pure-NumPy vectorized Surface Nets fused multi-color watertight molecular surface builder."""

import math

import numpy as np

from .types import PartMesh


def _edt_26_chamfer_inward(d_init, spacing, max_dist):
    """Propagate distance inward from exterior (`d_init < 1e5`) using 26-neighbor chamfer steps."""
    d = d_init.copy()
    n_steps = max(1, int(math.ceil(max_dist / max(spacing, 1e-6))) + 1)
    h = np.float32(spacing)
    h2 = np.float32(spacing * math.sqrt(2.0))
    h3 = np.float32(spacing * math.sqrt(3.0))

    # Separate 6-face, 12-edge, 8-corner offsets once
    offsets = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                k = abs(dx) + abs(dy) + abs(dz)
                w = h if k == 1 else (h2 if k == 2 else h3)
                offsets.append((dx, dy, dz, w))

    for _ in range(n_steps):
        prev = d.copy()
        for dx, dy, dz, w in offsets:
            sx0 = 1 if dx == 1 else 0
            sx1 = -1 if dx == -1 else None
            tx0 = 1 if dx == -1 else 0
            tx1 = -1 if dx == 1 else None

            sy0 = 1 if dy == 1 else 0
            sy1 = -1 if dy == -1 else None
            ty0 = 1 if dy == -1 else 0
            ty1 = -1 if dy == 1 else None

            sz0 = 1 if dz == 1 else 0
            sz1 = -1 if dz == -1 else None
            tz0 = 1 if dz == -1 else 0
            tz1 = -1 if dz == 1 else None

            src = d[sx0:sx1, sy0:sy1, sz0:sz1] + w
            dst = d[tx0:tx1, ty0:ty1, tz0:tz1]
            np.minimum(dst, src, out=dst)
        if np.allclose(d, prev, atol=1e-4):
            break
    return d


def _separable_blur_3d(field):
    """Lightweight [0.25, 0.5, 0.25] separable 3D blur preserving interior boundary shell."""
    tmp = field.copy()
    tmp[1:-1, :, :] = 0.25 * field[:-2, :, :] + 0.5 * field[1:-1, :, :] + 0.25 * field[2:, :, :]
    out = tmp.copy()
    out[:, 1:-1, :] = 0.25 * tmp[:, :-2, :] + 0.5 * tmp[:, 1:-1, :] + 0.25 * tmp[:, 2:, :]
    res = out.copy()
    res[:, :, 1:-1] = 0.25 * out[:, :, :-2] + 0.5 * out[:, :, 1:-1] + 0.25 * out[:, :, 2:]
    return res


def _taubin_smooth_mesh(verts, tris, iters=3, lam=0.5, mu=-0.53):
    """Volume-preserving Taubin smoothing on a triangle mesh using pure NumPy."""
    if iters <= 0 or len(verts) == 0 or len(tris) == 0:
        return verts
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    edges_s = np.sort(edges, axis=1)
    e_view = np.ascontiguousarray(edges_s).view(np.dtype((np.void, edges_s.dtype.itemsize * 2))).ravel()
    _, idx = np.unique(e_view, return_index=True)
    ue = edges_s[idx]
    e0, e1 = ue[:, 0], ue[:, 1]
    nv = len(verts)
    deg = np.bincount(e0, minlength=nv) + np.bincount(e1, minlength=nv)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)[:, None]

    v = np.asarray(verts, dtype=np.float64).copy()
    for _ in range(iters):
        for factor in (lam, mu):
            nb_sum = np.zeros_like(v)
            np.add.at(nb_sum, e0, v[e1])
            np.add.at(nb_sum, e1, v[e0])
            v = v + factor * (nb_sum * inv_deg - v)
    return v


def _surface_nets(phi, origin, spacing):
    """
    Extract a watertight, consistently outward-oriented manifold triangle mesh from `phi <= 0`.
    Assumes the outer 1-voxel shell of `phi` is strictly > 0.
    """
    nx, ny, nz = phi.shape
    in_mask = phi <= 0.0

    # 8 corners per cell (nx-1, ny-1, nz-1)
    c000 = in_mask[:-1, :-1, :-1]
    c100 = in_mask[1:, :-1, :-1]
    c010 = in_mask[:-1, 1:, :-1]
    c110 = in_mask[1:, 1:, :-1]
    c001 = in_mask[:-1, :-1, 1:]
    c101 = in_mask[1:, :-1, 1:]
    c011 = in_mask[:-1, 1:, 1:]
    c111 = in_mask[1:, 1:, 1:]

    corner_sum = (
        c000.astype(np.uint8) + c100.astype(np.uint8)
        + c010.astype(np.uint8) + c110.astype(np.uint8)
        + c001.astype(np.uint8) + c101.astype(np.uint8)
        + c011.astype(np.uint8) + c111.astype(np.uint8)
    )
    active = (corner_sum > 0) & (corner_sum < 8)
    act_i, act_j, act_k = np.nonzero(active)
    n_verts = len(act_i)
    if n_verts == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    cell_vid = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_vid[act_i, act_j, act_k] = np.arange(n_verts, dtype=np.int32)

    # Compute zero-crossing average inside each active cell (local [0..1]^3 coords)
    local_acc = np.zeros((n_verts, 3), dtype=np.float64)
    local_cnt = np.zeros(n_verts, dtype=np.float64)

    # Corner offsets (dx, dy, dz) and 12 cube edges (cA, cB)
    corners = (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    )
    cube_edges = (
        (0, 1), (2, 3), (4, 5), (6, 7),  # X edges
        (0, 2), (1, 3), (4, 6), (5, 7),  # Y edges
        (0, 4), (1, 5), (2, 6), (3, 7),  # Z edges
    )
    p_corners = [phi[act_i + dx, act_j + dy, act_k + dz].astype(np.float64) for dx, dy, dz in corners]
    b_corners = [pc <= 0.0 for pc in p_corners]

    for ea, eb in cube_edges:
        cross = b_corners[ea] != b_corners[eb]
        if not np.any(cross):
            continue
        pa = p_corners[ea][cross]
        pb = p_corners[eb][cross]
        denom = pa - pb
        t = np.where(np.abs(denom) > 1e-12, pa / denom, 0.5)
        t = np.clip(t, 0.05, 0.95)

        ca = np.array(corners[ea], dtype=np.float64)
        cb = np.array(corners[eb], dtype=np.float64)
        pos = ca[None, :] + t[:, None] * (cb - ca)[None, :]
        local_acc[cross] += pos
        local_cnt[cross] += 1.0

    local_pos = local_acc / np.maximum(local_cnt[:, None], 1.0)
    cell_ijk = np.column_stack([act_i, act_j, act_k]).astype(np.float64)
    verts = origin[None, :] + (cell_ijk + local_pos) * float(spacing)

    # Emit quads for every sign-changing interior grid edge, splitting along shorter diagonal
    tri_batches = []

    def _emit_quads(v0, v1, v2, v3, flip_mask):
        # Unflipped quad (v0, v1, v2, v3) has right-hand normal matching axis+
        # Pick shorter diagonal to improve aspect ratio and avoid folded quads
        d02 = np.sum((verts[v0] - verts[v2]) ** 2, axis=1)
        d13 = np.sum((verts[v1] - verts[v3]) ** 2, axis=1)
        use_02 = d02 <= d13

        t1 = np.empty((len(v0), 3), dtype=np.int32)
        t2 = np.empty((len(v0), 3), dtype=np.int32)

        t1[use_02] = np.column_stack([v0[use_02], v1[use_02], v2[use_02]])
        t2[use_02] = np.column_stack([v0[use_02], v2[use_02], v3[use_02]])

        u13 = ~use_02
        t1[u13] = np.column_stack([v0[u13], v1[u13], v3[u13]])
        t2[u13] = np.column_stack([v1[u13], v2[u13], v3[u13]])

        if np.any(flip_mask):
            t1[flip_mask] = t1[flip_mask][:, [0, 2, 1]]
            t2[flip_mask] = t2[flip_mask][:, [0, 2, 1]]

        tri_batches.append(t1)
        tri_batches.append(t2)

    # 1. X edges: (i, j, k) -> (i+1, j, k), 1 <= j <= ny-2, 1 <= k <= nz-2
    ax = in_mask[:-1, 1:-1, 1:-1]
    bx = in_mask[1:, 1:-1, 1:-1]
    ex_i, ex_j, ex_k = np.nonzero(ax != bx)
    if len(ex_i) > 0:
        j_g = ex_j + 1
        k_g = ex_k + 1
        _emit_quads(
            cell_vid[ex_i, j_g - 1, k_g - 1],
            cell_vid[ex_i, j_g, k_g - 1],
            cell_vid[ex_i, j_g, k_g],
            cell_vid[ex_i, j_g - 1, k_g],
            ~ax[ex_i, ex_j, ex_k],
        )

    # 2. Y edges: (i, j, k) -> (i, j+1, k), 1 <= i <= nx-2, 1 <= k <= nz-2
    ay = in_mask[1:-1, :-1, 1:-1]
    by = in_mask[1:-1, 1:, 1:-1]
    ey_i, ey_j, ey_k = np.nonzero(ay != by)
    if len(ey_i) > 0:
        i_g = ey_i + 1
        k_g = ey_k + 1
        _emit_quads(
            cell_vid[i_g - 1, ey_j, k_g - 1],
            cell_vid[i_g - 1, ey_j, k_g],
            cell_vid[i_g, ey_j, k_g],
            cell_vid[i_g, ey_j, k_g - 1],
            ~ay[ey_i, ey_j, ey_k],
        )

    # 3. Z edges: (i, j, k) -> (i, j, k+1), 1 <= i <= nx-2, 1 <= j <= ny-2
    az = in_mask[1:-1, 1:-1, :-1]
    bz = in_mask[1:-1, 1:-1, 1:]
    ez_i, ez_j, ez_k = np.nonzero(az != bz)
    if len(ez_i) > 0:
        i_g = ez_i + 1
        j_g = ez_j + 1
        _emit_quads(
            cell_vid[i_g - 1, j_g - 1, ez_k],
            cell_vid[i_g, j_g - 1, ez_k],
            cell_vid[i_g, j_g, ez_k],
            cell_vid[i_g - 1, j_g, ez_k],
            ~az[ez_i, ez_j, ez_k],
        )

    tris = np.vstack(tri_batches).astype(np.int32) if tri_batches else np.zeros((0, 3), dtype=np.int32)
    return verts, tris


def build_fused_surface(
    atom_coords,
    atom_radii,
    atom_rgb,
    grid_spacing=0.65,
    probe_radius=1.4,
    smooth_iters=3,
    name="fused_surface",
    progress_cb=None,
    cancel_event=None,
):
    """
    Build a fused watertight multi-color Solvent-Excluded-like molecular surface
    from atom coordinates (Angstroms), VdW radii, and per-atom uint8 RGB colors.
    Pure NumPy (zero SciPy / host dependency). Returns a PartMesh in Angstroms.
    """
    coords = np.asarray(atom_coords, dtype=np.float64)
    radii = np.asarray(atom_radii, dtype=np.float32)
    rgbs = np.asarray(atom_rgb, dtype=np.uint8)
    n_atoms = len(coords)
    if n_atoms == 0:
        raise ValueError("No atoms provided for fused surface generation.")

    probe = max(0.0, float(probe_radius))
    max_r = float(np.max(radii)) + probe
    h = max(0.25, float(grid_spacing))
    pad = max_r + 3.0 * h

    b_min = coords.min(axis=0) - pad
    b_max = coords.max(axis=0) + pad
    span = np.maximum(b_max - b_min, 1.0)

    # Guard total voxel budget (~12M voxels max so large cryo-EM/capsids stay well inside RAM)
    max_voxels = 12_000_000.0
    dims = np.ceil(span / h).astype(np.int64) + 1
    total_vox = float(dims[0]) * float(dims[1]) * float(dims[2])
    if total_vox > max_voxels:
        scale_up = (total_vox / max_voxels) ** (1.0 / 3.0)
        h = float(h * scale_up)
        pad = max_r + 3.0 * h
        b_min = coords.min(axis=0) - pad
        b_max = coords.max(axis=0) + pad
        span = np.maximum(b_max - b_min, 1.0)
        dims = np.ceil(span / h).astype(np.int64) + 1

    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    origin = b_min.astype(np.float64)

    phi = np.full((nx, ny, nz), np.float32(1e4), dtype=np.float32)
    color_grid = np.zeros((nx, ny, nz, 3), dtype=np.uint8)

    xs = origin[0] + np.arange(nx, dtype=np.float32) * np.float32(h)
    ys = origin[1] + np.arange(ny, dtype=np.float32) * np.float32(h)
    zs = origin[2] + np.arange(nz, dtype=np.float32) * np.float32(h)

    r_eff_arr = radii + np.float32(probe)
    reach_arr = r_eff_arr + np.float32(2.0 * h)

    for idx in range(n_atoms):
        if cancel_event is not None and (idx & 127) == 0 and cancel_event.is_set():
            raise InterruptedError("Surface generation cancelled")
        if progress_cb is not None and (idx & 255) == 0:
            progress_cb(0.02 + 0.43 * idx / n_atoms)

        cx, cy, cz = coords[idx]
        reach = float(reach_arr[idx])
        r_eff = np.float32(r_eff_arr[idx])

        ix0 = max(1, int(math.floor((cx - reach - origin[0]) / h)))
        ix1 = min(nx - 1, int(math.ceil((cx + reach - origin[0]) / h)) + 1)
        iy0 = max(1, int(math.floor((cy - reach - origin[1]) / h)))
        iy1 = min(ny - 1, int(math.ceil((cy + reach - origin[1]) / h)) + 1)
        iz0 = max(1, int(math.floor((cz - reach - origin[2]) / h)))
        iz1 = min(nz - 1, int(math.ceil((cz + reach - origin[2]) / h)) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue

        dx2 = (xs[ix0:ix1] - np.float32(cx)) ** 2
        dy2 = (ys[iy0:iy1] - np.float32(cy)) ** 2
        dz2 = (zs[iz0:iz1] - np.float32(cz)) ** 2
        dist = np.sqrt(dx2[:, None, None] + dy2[None, :, None] + dz2[None, None, :])
        sd = dist - r_eff

        sub_phi = phi[ix0:ix1, iy0:iy1, iz0:iz1]
        upd = sd < sub_phi
        if np.any(upd):
            sub_phi[upd] = sd[upd]
            color_grid[ix0:ix1, iy0:iy1, iz0:iz1][upd] = rgbs[idx]

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Surface generation cancelled")
    if progress_cb is not None:
        progress_cb(0.48)

    # Erode SAS inward by `probe_radius` so outer radii match VdW while narrow gaps/cavities stay fused!
    if probe > 0.05:
        d_init = np.where(phi > 0.0, np.maximum(phi, np.float32(0.0)), np.float32(1e4))
        d_edt = _edt_26_chamfer_inward(d_init, h, probe + 2.0 * h)
        phi = np.where(phi > 0.0, phi + np.float32(probe), np.float32(probe) - d_edt)

    if progress_cb is not None:
        progress_cb(0.60)

    # Soft separable blur eliminates chamfer stair-steps without erasing pocket fusion
    phi = _separable_blur_3d(phi)

    # Enforce closed outer shell so zero surface triangles touch grid borders
    shell_pos = np.float32(max(1.0, h * 2.0))
    phi[0, :, :] = shell_pos
    phi[-1, :, :] = shell_pos
    phi[:, 0, :] = shell_pos
    phi[:, -1, :] = shell_pos
    phi[:, :, 0] = shell_pos
    phi[:, :, -1] = shell_pos

    # Monotonically resolve any 2x2 face checkerboard saddles (pinch non-manifold edges)
    eps_out = np.float32(1e-4)
    for _ in range(16):
        changed = False
        for axis in range(3):
            if axis == 0:
                p00 = phi[:, :-1, :-1]
                p10 = phi[:, 1:, :-1]
                p11 = phi[:, 1:, 1:]
                p01 = phi[:, :-1, 1:]
            elif axis == 1:
                p00 = phi[:-1, :, :-1]
                p10 = phi[1:, :, :-1]
                p11 = phi[1:, :, 1:]
                p01 = phi[:-1, :, 1:]
            else:
                p00 = phi[:-1, :-1, :]
                p10 = phi[1:, :-1, :]
                p11 = phi[1:, 1:, :]
                p01 = phi[:-1, 1:, :]

            b00 = p00 <= 0.0
            b10 = p10 <= 0.0
            b11 = p11 <= 0.0
            b01 = p01 <= 0.0
            saddle = (b00 == b11) & (b10 == b01) & (b00 != b10)
            if not np.any(saddle):
                continue
            changed = True
            # Flip one of the two negative corners (least negative) to +eps_out monotonically
            m_a = saddle & b00
            if np.any(m_a):
                use_00 = p00[m_a] >= p11[m_a]
                v00 = p00[m_a]
                v11 = p11[m_a]
                v00[use_00] = eps_out
                v11[~use_00] = eps_out
                p00[m_a] = v00
                p11[m_a] = v11

            m_b = saddle & b10
            if np.any(m_b):
                use_10 = p10[m_b] >= p01[m_b]
                v10 = p10[m_b]
                v01 = p01[m_b]
                v10[use_10] = eps_out
                v01[~use_10] = eps_out
                p10[m_b] = v10
                p01[m_b] = v01
        if not changed:
            break

    verts, tris = _surface_nets(phi, origin, h)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Surface generation cancelled")
    if progress_cb is not None:
        progress_cb(0.78)

    if int(smooth_iters) > 0 and len(tris) > 0:
        verts = _taubin_smooth_mesh(verts, tris, iters=int(smooth_iters))

    if progress_cb is not None:
        progress_cb(0.88)

    # Project crisp per-triangle RGB colors
    if len(tris) == 0:
        tri_rgb = np.zeros((0, 3), dtype=np.uint8)
    else:
        centroids = verts[tris].mean(axis=1)
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(coords)
            _, nn = tree.query(centroids)
            tri_rgb = rgbs[nn]
        except Exception:
            ci = np.clip(np.rint((centroids[:, 0] - origin[0]) / h).astype(np.int32), 0, nx - 1)
            cj = np.clip(np.rint((centroids[:, 1] - origin[1]) / h).astype(np.int32), 0, ny - 1)
            ck = np.clip(np.rint((centroids[:, 2] - origin[2]) / h).astype(np.int32), 0, nz - 1)
            tri_rgb = color_grid[ci, cj, ck]

    if progress_cb is not None:
        progress_cb(1.0)

    return PartMesh(
        name=name,
        vertices=np.asarray(verts, dtype=np.float64),
        triangles=np.asarray(tris, dtype=np.int32),
        tri_rgb=np.asarray(tri_rgb, dtype=np.uint8),
    )
