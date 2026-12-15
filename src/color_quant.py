"""Clean-room CIELAB color quantization, palette snapping, and 3D print cost report."""

import numpy as np

from .mesh_extract import PartMesh


def hex_to_rgb(hex_c):
    h = hex_c.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.uint8)


def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def srgb_to_lab(rgb_u8):
    """Vectorized sRGB (0..255 uint8, shape (N, 3)) -> CIELAB (D65)."""
    rgb = np.asarray(rgb_u8, dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # sRGB -> XYZ (D65)
    m = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ m.T
    xyz_ref = np.array([0.95047, 1.00000, 1.08883])
    t = xyz / xyz_ref
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)
    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.column_stack([L, a, b])


def _tri_areas(vertices, triangles):
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def _unique_rgb_keys(rgb_arr):
    packed = (
        (rgb_arr[:, 0].astype(np.uint32) << 16)
        | (rgb_arr[:, 1].astype(np.uint32) << 8)
        | rgb_arr[:, 2].astype(np.uint32)
    )
    uniq_p, first_idx, inv = np.unique(packed, return_index=True, return_inverse=True)
    return rgb_arr[first_idx], inv, uniq_p


def quantize_tri_colors(tri_rgb, areas, max_colors=None, target_palette_hex=None):
    """
    Reduce or snap triangle RGB colors in CIELAB space.
    Returns (new_tri_rgb, unique_hex_list, mean_delta_e).
    """
    if len(tri_rgb) == 0:
        return tri_rgb, [], 0.0

    uniq_rgb, inv, _ = _unique_rgb_keys(tri_rgb)
    uniq_areas = np.bincount(inv, weights=areas, minlength=len(uniq_rgb)).astype(np.float64)
    uniq_lab = srgb_to_lab(uniq_rgb)

    if target_palette_hex:
        pal_rgb = np.array([hex_to_rgb(h) for h in target_palette_hex], dtype=np.uint8)
        pal_lab = srgb_to_lab(pal_rgb)
        dists = np.linalg.norm(uniq_lab[:, None, :] - pal_lab[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        min_de = dists[np.arange(len(uniq_lab)), nearest]
        mean_de = float(np.sum(min_de * uniq_areas) / max(np.sum(uniq_areas), 1e-12))
        mapped_rgb = pal_rgb[nearest]
        new_rgb = mapped_rgb[inv]
        final_u, _, _ = _unique_rgb_keys(new_rgb)
        return new_rgb, [rgb_to_hex(c) for c in final_u], mean_de

    if max_colors is None or len(uniq_rgb) <= max_colors:
        return tri_rgb.copy(), [rgb_to_hex(c) for c in uniq_rgb], 0.0

    k = max(1, int(max_colors))
    # Greedy farthest-point initialization weighted by color area (pick largest color first)
    seed_indices = [int(np.argmax(uniq_areas))]
    min_d = np.linalg.norm(uniq_lab - uniq_lab[seed_indices[0]], axis=1)
    for _ in range(1, k):
        # Balance perceptual distance with visual area importance
        score = min_d * np.sqrt(np.maximum(uniq_areas, 1e-6))
        nxt = int(np.argmax(score))
        seed_indices.append(nxt)
        d_new = np.linalg.norm(uniq_lab - uniq_lab[nxt], axis=1)
        min_d = np.minimum(min_d, d_new)

    centers_lab = uniq_lab[seed_indices].copy()
    labels = np.zeros(len(uniq_lab), dtype=np.int32)
    for _ in range(12):
        dists = np.linalg.norm(uniq_lab[:, None, :] - centers_lab[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                w = uniq_areas[mask]
                w_sum = np.sum(w)
                if w_sum > 0:
                    centers_lab[ci] = np.sum(uniq_lab[mask] * w[:, None], axis=0) / w_sum

    # Representative RGB for each cluster = highest-area original color in that cluster
    rep_rgb = np.empty((k, 3), dtype=np.uint8)
    for ci in range(k):
        mask = np.where(labels == ci)[0]
        if len(mask) > 0:
            best = mask[int(np.argmax(uniq_areas[mask]))]
            rep_rgb[ci] = uniq_rgb[best]
        else:
            rep_rgb[ci] = uniq_rgb[0]

    final_de = np.linalg.norm(uniq_lab - srgb_to_lab(rep_rgb)[labels], axis=1)
    mean_de = float(np.sum(final_de * uniq_areas) / max(np.sum(uniq_areas), 1e-12))
    new_rgb = rep_rgb[labels[inv]]
    final_u, _, _ = _unique_rgb_keys(new_rgb)
    return new_rgb, [rgb_to_hex(c) for c in final_u], mean_de


def apply_color_quantization(parts, max_colors=None, target_palette_hex=None):
    """Apply quantization/snapping consistently across all parts."""
    if not parts or (max_colors is None and not target_palette_hex):
        return parts, 0.0

    all_rgb = np.vstack([p.tri_rgb for p in parts])
    all_areas = np.concatenate([_tri_areas(p.vertices, p.triangles) for p in parts])
    new_all_rgb, _, mean_de = quantize_tri_colors(
        all_rgb, all_areas, max_colors=max_colors, target_palette_hex=target_palette_hex
    )

    out = []
    offset = 0
    for p in parts:
        nt = len(p.triangles)
        out.append(PartMesh(
            name=p.name,
            vertices=p.vertices,
            triangles=p.triangles,
            tri_rgb=new_all_rgb[offset:offset + nt],
        ))
        offset += nt
    return out, mean_de


def analyze_color_cost(parts, layer_height_mm=0.20, lang="zh"):
    """Analyze per-color surface share, print layers touched, tool-change waste, and merge preview."""
    if not parts:
        return {"n_colors": 0, "html": ""}

    all_rgb = np.vstack([p.tri_rgb for p in parts])
    all_areas = np.concatenate([_tri_areas(p.vertices, p.triangles) for p in parts])
    all_zmin = np.concatenate([np.min(p.vertices[p.triangles][:, :, 2], axis=1) for p in parts])
    all_zmax = np.concatenate([np.max(p.vertices[p.triangles][:, :, 2], axis=1) for p in parts])

    lmin = np.floor(all_zmin / layer_height_mm).astype(np.int32)
    lmax = np.floor(all_zmax / layer_height_mm).astype(np.int32)

    uniq_rgb, inv, _ = _unique_rgb_keys(all_rgb)
    n_colors = len(uniq_rgb)
    total_area = max(float(np.sum(all_areas)), 1e-12)

    rows = []
    total_color_layers = 0
    for ci in range(n_colors):
        mask = inv == ci
        c_area = float(np.sum(all_areas[mask]))
        c_tris = int(np.sum(mask))
        # Unique Z layers touched by triangles of this color
        starts = lmin[mask]
        ends = lmax[mask]
        touched_set = set()
        for s, e in zip(starts.tolist(), ends.tolist()):
            if e - s <= 4:
                touched_set.update(range(s, e + 1))
            else:
                touched_set.update(range(s, e + 1))
        n_layers = len(touched_set)
        total_color_layers += n_layers
        rows.append({
            "hex": rgb_to_hex(uniq_rgb[ci]),
            "tris": c_tris,
            "area_mm2": c_area,
            "area_pct": 100.0 * c_area / total_area,
            "layers": n_layers,
        })

    rows.sort(key=lambda r: r["area_pct"], reverse=True)
    for r in rows:
        r["tc_pct"] = 100.0 * r["layers"] / max(total_color_layers, 1)
        r["tiny_costly"] = r["area_pct"] < 2.0 and r["tc_pct"] >= 5.0

    # Merge preview for candidate counts
    merge_rows = []
    for k in (2, 3, 4, 5, 6, 8):
        if k < n_colors:
            _, _, mean_de = quantize_tri_colors(all_rgb, all_areas, max_colors=k)
            merge_rows.append((k, mean_de))

    if lang == "zh":
        lines = [
            f"<b>[原生 3MF 打印用色成本分析]</b>（共 <b>{n_colors}</b> 种颜色，总三角面 {len(all_rgb):,}，层高 {layer_height_mm:.2f} mm）",
            "<table border='1' cellspacing='0' cellpadding='3' style='border-collapse:collapse; margin-top:4px;'>",
            "<tr><th>颜色</th><th>面数</th><th>表面积占比</th><th>跨打印层</th><th>预估换头权重</th><th>状态</th></tr>",
        ]
        for r in rows:
            warn = "<b style='color:#DC2626'>⚠ 极小杂色斑(拖累换头)</b>" if r["tiny_costly"] else "正常"
            lines.append(
                f"<tr><td><span style='background:{r['hex']};color:#111;padding:1px 6px;'>{r['hex']}</span></td>"
                f"<td>{r['tris']:,}</td><td>{r['area_pct']:.1f}%</td>"
                f"<td>{r['layers']} 层</td><td>{r['tc_pct']:.1f}%</td><td>{warn}</td></tr>"
            )
        lines.append("</table>")
        if merge_rows:
            m_str = " | ".join(f"{k}色: ΔE≈{de:.1f}" for k, de in merge_rows)
            lines.append(f"<br><b>合并精简预演 (CIELAB 平均色差 ΔE)</b>：{m_str}")
    else:
        lines = [
            f"<b>[Native 3MF Color & Print Cost Analysis]</b> (<b>{n_colors}</b> unique color(s), {len(all_rgb):,} tris, layer {layer_height_mm:.2f} mm)",
            "<table border='1' cellspacing='0' cellpadding='3' style='border-collapse:collapse; margin-top:4px;'>",
            "<tr><th>Color</th><th>Triangles</th><th>Area %</th><th>Layers</th><th>Tool-Change %</th><th>Note</th></tr>",
        ]
        for r in rows:
            warn = "<b style='color:#DC2626'>⚠ Tiny costly speckle</b>" if r["tiny_costly"] else "OK"
            lines.append(
                f"<tr><td><span style='background:{r['hex']};color:#111;padding:1px 6px;'>{r['hex']}</span></td>"
                f"<td>{r['tris']:,}</td><td>{r['area_pct']:.1f}%</td>"
                f"<td>{r['layers']}</td><td>{r['tc_pct']:.1f}%</td><td>{warn}</td></tr>"
            )
        lines.append("</table>")
        if merge_rows:
            m_str = " | ".join(f"{k} colors: ΔE≈{de:.1f}" for k, de in merge_rows)
            lines.append(f"<br><b>Color Merge Preview (mean CIELAB ΔE)</b>: {m_str}")

    return {"n_colors": n_colors, "rows": rows, "merge_preview": merge_rows, "html": "\n".join(lines)}
