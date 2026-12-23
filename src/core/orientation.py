"""Automatic print orientation optimization (min toolchanges / min support)."""

import math

import numpy as np

from .types import PartMesh


def _candidate_up_vectors(n_samples=162):
    """Return unit vectors combining the 6 cardinal axes and a Fibonacci sphere."""
    dirs = []
    # 6 cardinal axes
    for ax in (
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    ):
        dirs.append(np.array(ax, dtype=np.float64))
    # Uniform Fibonacci sphere covering tilted orientations (~14 deg spacing)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_samples):
        y = 1.0 - (2.0 * (i + 0.5) / float(n_samples))
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * i
        v = np.array([math.cos(theta) * r, y, math.sin(theta) * r], dtype=np.float64)
        dirs.append(v / np.linalg.norm(v))
    return dirs


def _rotation_to_z(up_vec):
    """Build 3x3 orthogonal rotation matrix mapping `up_vec` to +Z (0, 0, 1)."""
    u = np.asarray(up_vec, dtype=np.float64)
    u = u / np.linalg.norm(u)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.dot(u, z_axis))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    v = np.cross(u, z_axis)
    s = float(np.linalg.norm(v))
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def _sample_geometry(parts, max_tris=40000):
    """Subsample triangle centroids, normals, areas, and RGB colors for fast evaluation."""
    if not parts:
        return None
    all_v0 = []
    all_v1 = []
    all_v2 = []
    all_rgb = []
    for p in parts:
        tris = p.triangles
        verts = p.vertices
        if len(tris) == 0 or len(verts) == 0:
            continue
        all_v0.append(verts[tris[:, 0]])
        all_v1.append(verts[tris[:, 1]])
        all_v2.append(verts[tris[:, 2]])
        all_rgb.append(p.tri_rgb)
    if not all_v0:
        return None

    v0 = np.vstack(all_v0).astype(np.float64)
    v1 = np.vstack(all_v1).astype(np.float64)
    v2 = np.vstack(all_v2).astype(np.float64)
    rgb = np.vstack(all_rgb).astype(np.uint8)

    n_total = len(v0)
    if n_total > max_tris:
        step = max(1, int(math.ceil(n_total / float(max_tris))))
        v0 = v0[::step]
        v1 = v1[::step]
        v2 = v2[::step]
        rgb = rgb[::step]

    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    valid = area2 > 1e-10
    if not np.any(valid):
        return None

    cross = cross[valid]
    area2 = area2[valid]
    normals = cross / area2[:, None]
    areas = 0.5 * area2
    centroids = (v0[valid] + v1[valid] + v2[valid]) / 3.0
    rgb = rgb[valid]

    _, color_ids = np.unique(rgb, axis=0, return_inverse=True)
    return {
        "v0": v0[valid],
        "v1": v1[valid],
        "v2": v2[valid],
        "centroids": centroids,
        "normals": normals,
        "areas": areas,
        "color_ids": color_ids,
        "num_colors": int(color_ids.max()) + 1 if len(color_ids) else 1,
    }


def _score_direction(sample, R, mode, layer_height_mm, sin_overhang):
    """Score a rotation matrix R applied as `points @ R.T` (Z axis is row `R[2, :]`)."""
    z_dir = R[2, :]
    z0 = sample["v0"] @ z_dir
    z1 = sample["v1"] @ z_dir
    z2 = sample["v2"] @ z_dir
    tri_zmin = np.minimum(np.minimum(z0, z1), z2)
    tri_zmax = np.maximum(np.maximum(z0, z1), z2)
    z_base = float(tri_zmin.min())
    z_top = float(tri_zmax.max())
    height = max(layer_height_mm, z_top - z_base)

    nz = sample["normals"] @ z_dir
    zc = (z0 + z1 + z2) / 3.0
    overhang_mask = (nz < -sin_overhang) & ((tri_zmin - z_base) > 0.4)
    ov_areas = sample["areas"][overhang_mask]
    support_area = float(ov_areas.sum())
    # True support filament volume scales with overhang area * distance to build plate.
    support_vol = float((ov_areas * np.maximum(0.0, zc[overhang_mask] - z_base)).sum())

    if mode == "min_support":
        return (support_vol, support_area, height)

    n_colors = sample["num_colors"]
    if n_colors <= 1:
        return (support_vol, height, support_area)

    eff_lh = max(float(layer_height_mm), height / 1200.0)
    n_layers = int(math.ceil(height / eff_lh)) + 1
    l_min = np.clip(np.floor((tri_zmin - z_base) / eff_lh).astype(np.int32), 0, n_layers - 1)
    l_max = np.clip(np.floor((tri_zmax - z_base) / eff_lh).astype(np.int32), 0, n_layers - 1)

    color_ids = sample["color_ids"]
    diff = np.zeros((n_colors, n_layers + 1), dtype=np.int32)
    np.add.at(diff, (color_ids, l_min), 1)
    np.add.at(diff, (color_ids, l_max + 1), -1)
    active = np.cumsum(diff[:, :n_layers], axis=1) > 0
    colors_per_layer = active.sum(axis=0)
    tool_changes = int(np.maximum(0, colors_per_layer - 1).sum())
    # Weighted print-time proxy (seconds): ~60s per AMS toolchange (purge+swap+tower)
    # + support volume penalty (~0.06s per mm³ of dense/sparse column proxy) + height travel.
    est_time_s = float(tool_changes) * 60.0 + support_vol * 0.06 + height * 12.0
    return (est_time_s, float(tool_changes), support_vol)


def optimize_parts_orientation(parts, mode="min_toolchanges", layer_height_mm=0.20, overhang_deg=45.0):
    """Rotate `parts` to optimal print orientation (`min_toolchanges` or `min_support`)."""
    if not parts or mode in (None, "off", "none"):
        return parts, np.eye(3, dtype=np.float64), {"mode": "off"}

    sample = _sample_geometry(parts, max_tris=40000)
    if sample is None:
        return parts, np.eye(3, dtype=np.float64), {"mode": mode, "skipped": True}

    sin_ov = math.sin(math.radians(float(overhang_deg)))
    best_score = None
    best_R = np.eye(3, dtype=np.float64)
    orig_score = _score_direction(sample, best_R, mode, layer_height_mm, sin_ov)

    for up_vec in _candidate_up_vectors():
        R = _rotation_to_z(up_vec)
        sc = _score_direction(sample, R, mode, layer_height_mm, sin_ov)
        if best_score is None or sc < best_score:
            best_score = sc
            best_R = R

    mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    rot_verts_list = []
    for p in parts:
        rv = p.vertices.astype(np.float64) @ best_R.T
        rot_verts_list.append(rv)
        if len(rv):
            mins = np.minimum(mins, rv.min(axis=0))
            maxs = np.maximum(maxs, rv.max(axis=0))

    if np.all(np.isfinite(mins)):
        cx = 0.5 * (mins[0] + maxs[0])
        cy = 0.5 * (mins[1] + maxs[1])
        z0 = mins[2]
        shift = np.array([cx, cy, z0], dtype=np.float64)
    else:
        shift = np.zeros(3, dtype=np.float64)

    rotated_parts = []
    for p, rv in zip(parts, rot_verts_list):
        nv = (rv - shift).astype(np.float32) if len(rv) else p.vertices.copy()
        rotated_parts.append(PartMesh(
            name=p.name,
            vertices=nv,
            triangles=p.triangles.copy(),
            tri_rgb=p.tri_rgb.copy(),
        ))

    stats = {
        "mode": mode,
        "orig_score": orig_score,
        "best_score": best_score,
        "shift": shift,
        "z_height_mm": float(maxs[2] - mins[2]) if np.all(np.isfinite(mins)) else 0.0,
    }
    return rotated_parts, best_R, stats
