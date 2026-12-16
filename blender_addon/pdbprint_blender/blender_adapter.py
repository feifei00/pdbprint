"""Blender Depsgraph & MolecularNodes Geometry Nodes mesh/color extractor."""

from collections import defaultdict

import numpy as np

from .core.color_quant import rgb_to_hex
from .core.types import PartMesh


def _linear_to_srgb_u8(linear_rgb):
    """Convert linear-light RGB float array `(..., 3)` in [0..1] to IEC sRGB `uint8`."""
    c = np.clip(np.asarray(linear_rgb, dtype=np.float64), 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _extract_material_rgb_u8(mat):
    """Extract representative sRGB uint8 color from Principled BSDF, Emission, or diffuse_color."""
    if mat is None:
        return np.array([210, 210, 210], dtype=np.uint8)

    if getattr(mat, "use_nodes", False) and getattr(mat, "node_tree", None) is not None:
        nodes = mat.node_tree.nodes
        for n in nodes:
            if n.type == "BSDF_PRINCIPLED":
                inp = n.inputs.get("Base Color")
                if inp is not None and hasattr(inp, "default_value"):
                    val = list(inp.default_value)[:3]
                    return _linear_to_srgb_u8(val)
        for n in nodes:
            if n.type in ("EMISSION", "BSDF_DIFFUSE"):
                inp = n.inputs.get("Color")
                if inp is not None and hasattr(inp, "default_value"):
                    val = list(inp.default_value)[:3]
                    return _linear_to_srgb_u8(val)

    diff = getattr(mat, "diffuse_color", None)
    if diff is not None and len(diff) >= 3:
        return _linear_to_srgb_u8(list(diff)[:3])
    return np.array([210, 210, 210], dtype=np.uint8)


def _pick_color_attribute(mesh):
    """Select best Color Attribute on evaluated mesh (active -> 'Color' -> first)."""
    attrs = getattr(mesh, "color_attributes", None)
    if not attrs or len(attrs) == 0:
        return None
    active = getattr(attrs, "active_color", None)
    if active is not None and active.domain in ("POINT", "CORNER"):
        return active
    if "Color" in attrs and attrs["Color"].domain in ("POINT", "CORNER"):
        return attrs["Color"]
    for a in attrs:
        if getattr(a, "domain", None) in ("POINT", "CORNER"):
            return a
    return None


def _majority_tri_rgb(c0, c1, c2):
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


def _extract_mesh_chunk(eval_obj, depsgraph, matrix_world, carry_colors=True, is_instance=False):
    """Convert evaluated Blender object or Geometry Nodes instance to `(verts, tris, tri_rgb)`."""
    if eval_obj is None or eval_obj.type not in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
        return None

    mesh = None
    try:
        if is_instance:
            mesh = eval_obj.to_mesh()
        else:
            try:
                mesh = eval_obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            except TypeError:
                mesh = eval_obj.to_mesh()

        if mesh is None or len(mesh.vertices) == 0:
            return None

        mesh.calc_loop_triangles()
        n_verts = len(mesh.vertices)
        n_tris = len(mesh.loop_triangles)
        if n_tris == 0:
            return None

        co_flat = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co_flat)
        verts_local = co_flat.reshape(n_verts, 3).astype(np.float64)

        mat4 = np.asarray(matrix_world, dtype=np.float64)
        rot3 = mat4[:3, :3]
        trans3 = mat4[:3, 3]
        verts_world = verts_local @ rot3.T + trans3

        t_flat = np.empty(n_tris * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", t_flat)
        tris = t_flat.reshape(n_tris, 3)

        if np.linalg.det(rot3) < 0.0:
            tris = tris[:, [0, 2, 1]].copy()

        default_rgb = np.array([210, 210, 210], dtype=np.uint8)
        if not carry_colors:
            tri_rgb = np.tile(default_rgb, (n_tris, 1))
            return verts_world, tris, tri_rgb

        tri_rgb = None
        col_attr = _pick_color_attribute(mesh)
        if col_attr is not None:
            domain = col_attr.domain
            n_items = len(mesh.vertices) if domain == "POINT" else len(mesh.loops)
            raw_c = np.empty(n_items * 4, dtype=np.float32)
            try:
                col_attr.data.foreach_get("color", raw_c)
            except Exception:
                raw_c = np.array([c.color[:] for c in col_attr.data], dtype=np.float32).ravel()
            rgba = raw_c.reshape(n_items, 4)

            if getattr(col_attr, "data_type", "FLOAT_COLOR") == "BYTE_COLOR":
                srgb_all = np.clip(np.rint(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)
            else:
                srgb_all = _linear_to_srgb_u8(rgba[:, :3])

            if domain == "POINT":
                c0 = srgb_all[tris[:, 0]]
                c1 = srgb_all[tris[:, 1]]
                c2 = srgb_all[tris[:, 2]]
                tri_rgb = _majority_tri_rgb(c0, c1, c2)
            else:
                l_flat = np.empty(n_tris * 3, dtype=np.int32)
                mesh.loop_triangles.foreach_get("loops", l_flat)
                tri_loops = l_flat.reshape(n_tris, 3)
                tri_rgb = _majority_tri_rgb(
                    srgb_all[tri_loops[:, 0]],
                    srgb_all[tri_loops[:, 1]],
                    srgb_all[tri_loops[:, 2]],
                )

        if tri_rgb is None:
            mats = list(mesh.materials) if len(mesh.materials) > 0 else [
                s.material for s in getattr(eval_obj, "material_slots", ())
            ]
            if mats and len(mesh.polygons) > 0:
                mat_lut = np.array([_extract_material_rgb_u8(m) for m in mats], dtype=np.uint8)
                poly_mat = np.empty(len(mesh.polygons), dtype=np.int32)
                mesh.polygons.foreach_get("material_index", poly_mat)
                lt_poly = np.empty(n_tris, dtype=np.int32)
                mesh.loop_triangles.foreach_get("polygon_index", lt_poly)
                mat_ids = np.clip(poly_mat[lt_poly], 0, len(mat_lut) - 1)
                tri_rgb = mat_lut[mat_ids]

        if tri_rgb is None:
            obj_col = getattr(eval_obj, "color", None)
            if obj_col is not None and len(obj_col) >= 3:
                base_u8 = _linear_to_srgb_u8(list(obj_col)[:3])
            else:
                base_u8 = default_rgb
            tri_rgb = np.tile(base_u8, (n_tris, 1))

        return verts_world, tris, tri_rgb
    finally:
        if mesh is not None:
            try:
                eval_obj.to_mesh_clear()
            except Exception:
                pass


def extract_blender_parts(context, scope="selected", parts_mode="single", carry_colors=True):
    """
    Extract evaluated meshes and Geometry Nodes instances (e.g. MolecularNodes) into PartMesh list.
    Units stay in Blender scene units (converted to target mm later via `scale_parts_to_mm`).
    """
    depsgraph = context.evaluated_depsgraph_get()

    if scope == "selected" and context.selected_objects:
        target_objs = list(context.selected_objects)
    else:
        target_objs = list(context.visible_objects)

    target_orig_ptrs = {o.original.as_pointer() for o in target_objs}
    buckets = defaultdict(list)

    for inst in depsgraph.object_instances:
        ev_obj = inst.object
        if ev_obj is None:
            continue

        if inst.is_instance:
            parent = inst.parent
            if parent is None or parent.original.as_pointer() not in target_orig_ptrs:
                continue
            owner_name = parent.original.name
        else:
            if ev_obj.original.as_pointer() not in target_orig_ptrs:
                continue
            owner_name = ev_obj.original.name

        chunk = _extract_mesh_chunk(
            ev_obj, depsgraph, inst.matrix_world, carry_colors=carry_colors, is_instance=bool(inst.is_instance)
        )
        if chunk is None:
            continue

        bucket_name = owner_name if parts_mode == "per_object" else "PDBPrint_Model"
        buckets[bucket_name].append(chunk)

    parts = []
    for pname, chunks in buckets.items():
        vs, ts, cs = [], [], []
        v_off = 0
        for v, t, c in chunks:
            vs.append(v)
            ts.append(t + v_off)
            cs.append(c)
            v_off += len(v)
        if vs:
            parts.append(
                PartMesh(
                    name=pname,
                    vertices=np.vstack(vs).astype(np.float64),
                    triangles=np.vstack(ts).astype(np.int32),
                    tri_rgb=np.vstack(cs).astype(np.uint8),
                )
            )
    return parts
