"""Pure-Python VRML 2.0 (.wrl) parser for capturing PyMOL cartoon/sticks/spheres/surface scenes."""

import math
import re

import numpy as np

from .geom_primitives import make_cylinder, make_sphere
from .types import PartMesh

_TOKEN_RE = re.compile(
    r'#[^\r\n]*|"(?:\\.|[^"\\])*"|[\{\}\[\]]|[^\s,\{\}\[\]#"]+'
)


def _tokenize_vrml(text):
    tokens = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok.startswith("#"):
            continue
        tokens.append(tok)
    return tokens


def _rot_axis_angle_4x4(ax, ay, az, angle):
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(4, dtype=np.float64)
    x, y, z = ax / n, ay / n, az / n
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = t * x * x + c
    m[0, 1] = t * x * y - s * z
    m[0, 2] = t * x * z + s * y
    m[1, 0] = t * x * y + s * z
    m[1, 1] = t * y * y + c
    m[1, 2] = t * y * z - s * x
    m[2, 0] = t * x * z - s * y
    m[2, 1] = t * y * z + s * x
    m[2, 2] = t * z * z + c
    return m


def _build_transform_4x4(translation=None, rotation=None, scale=None):
    mat = np.eye(4, dtype=np.float64)
    if scale is not None:
        s_mat = np.diag([scale[0], scale[1], scale[2], 1.0]).astype(np.float64)
        mat = s_mat @ mat
    if rotation is not None:
        r_mat = _rot_axis_angle_4x4(*rotation)
        mat = r_mat @ mat
    if translation is not None:
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, 3] = translation
        mat = t_mat @ mat
    return mat


def _apply_4x4(mat, pts):
    if len(pts) == 0:
        return pts
    return pts.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]


def _float_to_u8(rgb_float):
    return np.clip(np.rint(np.asarray(rgb_float, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


def _majority_tri_rgb(v_rgb, tris):
    c0 = v_rgb[tris[:, 0]]
    c1 = v_rgb[tris[:, 1]]
    c2 = v_rgb[tris[:, 2]]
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


class _VrmlReader:
    """Iterative / recursive-descent parser for PyMOL VRML 2.0 subsets."""

    def __init__(self, tokens, cancel_event=None):
        self.tokens = tokens
        self.n = len(tokens)
        self.pos = 0
        self.defs = {}
        self.cancel_event = cancel_event
        self.v_chunks = []
        self.t_chunks = []
        self.c_chunks = []
        self.v_offset = 0

    def _peek(self):
        return self.tokens[self.pos] if self.pos < self.n else None

    def _next(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _read_floats(self, k):
        vals = []
        for _ in range(k):
            vals.append(float(self._next()))
        return vals

    def _read_list(self, as_int=False):
        tok = self._peek()
        if tok == "[":
            self._next()
            out = []
            while self.pos < self.n and self._peek() != "]":
                out.append(int(self._next()) if as_int else float(self._next()))
            if self._peek() == "]":
                self._next()
            return out
        return [int(self._next()) if as_int else float(self._next())]

    def _skip_value(self):
        tok = self._peek()
        if tok is None:
            return
        if tok in ("{", "["):
            open_ch = tok
            close_ch = "}" if tok == "{" else "]"
            depth = 0
            while self.pos < self.n:
                cur = self._next()
                if cur == open_ch:
                    depth += 1
                elif cur == close_ch:
                    depth -= 1
                    if depth <= 0:
                        break
        else:
            self._next()

    def _emit_chunk(self, verts, tris, tri_rgb, xform):
        if len(verts) == 0 or len(tris) == 0:
            return
        wv = _apply_4x4(xform, verts)
        self.v_chunks.append(wv)
        self.t_chunks.append(tris.astype(np.int32) + self.v_offset)
        self.c_chunks.append(tri_rgb.astype(np.uint8))
        self.v_offset += len(wv)

    def _parse_node(self, xform, default_rgb=None):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("WRL parse cancelled")
        if self.pos >= self.n:
            return None

        tok = self._peek()
        if tok == "DEF":
            self._next()
            def_name = self._next()
            node = self._parse_node(xform, default_rgb=default_rgb)
            self.defs[def_name] = node
            return node
        if tok == "USE":
            self._next()
            def_name = self._next()
            return self.defs.get(def_name)

        node_type = self._next()
        if self._peek() != "{":
            return {"type": node_type}
        self._next()  # consume '{'

        if node_type in ("Transform", "Group", "Switch", "Anchor", "Billboard"):
            translation = [0.0, 0.0, 0.0]
            rotation = None
            scale = [1.0, 1.0, 1.0]
            children_start = None
            # For Transform, fields may precede `children [...]`; compute local xform on demand
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "translation":
                    translation = self._read_floats(3)
                elif field == "rotation":
                    rotation = self._read_floats(4)
                elif field == "scale":
                    scale = self._read_floats(3)
                elif field == "children":
                    local_m = _build_transform_4x4(translation, rotation, scale)
                    child_m = xform @ local_m
                    if self._peek() == "[":
                        self._next()
                        while self.pos < self.n and self._peek() != "}":
                            if self._peek() == "]":
                                self._next()
                                break
                            self._parse_node(child_m, default_rgb=default_rgb)
                    else:
                        self._parse_node(child_m, default_rgb=default_rgb)
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": node_type}

        if node_type == "Shape":
            mat_rgb = np.array([210, 210, 210], dtype=np.uint8) if default_rgb is None else default_rgb
            geom_node = None
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "appearance":
                    app = self._parse_node(xform, default_rgb=mat_rgb)
                    if isinstance(app, dict) and app.get("rgb") is not None:
                        mat_rgb = app["rgb"]
                elif field == "geometry":
                    geom_node = self._parse_node(xform, default_rgb=mat_rgb)
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            if isinstance(geom_node, dict):
                self._finalize_geom(geom_node, mat_rgb, xform)
            return {"type": "Shape"}

        if node_type == "Appearance":
            rgb = default_rgb
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "material":
                    mat = self._parse_node(xform, default_rgb=default_rgb)
                    if isinstance(mat, dict) and mat.get("rgb") is not None:
                        rgb = mat["rgb"]
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": "Appearance", "rgb": rgb}

        if node_type == "Material":
            rgb = None
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "diffuseColor":
                    rgb = _float_to_u8(self._read_floats(3))
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": "Material", "rgb": rgb}

        if node_type == "IndexedFaceSet":
            coords = []
            coord_index = []
            colors = []
            color_index = []
            color_per_vertex = True
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "coord":
                    cnode = self._parse_node(xform)
                    if isinstance(cnode, dict):
                        coords = cnode.get("points", [])
                elif field == "coordIndex":
                    coord_index = self._read_list(as_int=True)
                elif field == "color":
                    cnode = self._parse_node(xform)
                    if isinstance(cnode, dict):
                        colors = cnode.get("colors", [])
                elif field == "colorIndex":
                    color_index = self._read_list(as_int=True)
                elif field == "colorPerVertex":
                    val = self._next().upper()
                    color_per_vertex = val == "TRUE"
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {
                "type": "IndexedFaceSet",
                "coords": coords,
                "coord_index": coord_index,
                "colors": colors,
                "color_index": color_index,
                "color_per_vertex": color_per_vertex,
            }

        if node_type == "Coordinate":
            pts = []
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "point":
                    pts = self._read_list(as_int=False)
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": "Coordinate", "points": pts}

        if node_type == "Color":
            cols = []
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "color":
                    cols = self._read_list(as_int=False)
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": "Color", "colors": cols}

        if node_type == "Sphere":
            radius = 1.0
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "radius":
                    radius = float(self._next())
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": "Sphere", "radius": radius}

        if node_type == "Cylinder":
            radius = 1.0
            height = 2.0
            while self.pos < self.n and self._peek() != "}":
                field = self._next()
                if field == "radius":
                    radius = float(self._next())
                elif field == "height":
                    height = float(self._next())
                else:
                    self._skip_value()
            if self._peek() == "}":
                self._next()
            return {"type": "Cylinder", "radius": radius, "height": height}

        # Unknown node: consume balanced braces cleanly
        while self.pos < self.n and self._peek() != "}":
            tok_inner = self._peek()
            if tok_inner == "{":
                self._skip_value()
            else:
                self._next()
        if self._peek() == "}":
            self._next()
        return {"type": node_type}

    def _finalize_geom(self, geom, mat_rgb, xform):
        gtype = geom.get("type")
        if gtype == "Sphere":
            res = make_sphere([0.0, 0.0, 0.0], float(geom["radius"]), lat_seg=10, lon_seg=16)
            if res is None:
                return
            v, t = res
            tri_rgb = np.tile(mat_rgb[None, :], (len(t), 1))
            self._emit_chunk(v, t, tri_rgb, xform)
            return

        if gtype == "Cylinder":
            h = 0.5 * float(geom["height"])
            # VRML Cylinder axis is along +Y
            res = make_cylinder([0.0, -h, 0.0], [0.0, h, 0.0], float(geom["radius"]), segments=14)
            if res is None:
                return
            v, t = res
            tri_rgb = np.tile(mat_rgb[None, :], (len(t), 1))
            self._emit_chunk(v, t, tri_rgb, xform)
            return

        if gtype != "IndexedFaceSet":
            return

        raw_pts = geom.get("coords") or []
        coord_idx = geom.get("coord_index") or []
        if len(raw_pts) < 9 or not coord_idx:
            return

        verts = np.asarray(raw_pts, dtype=np.float64).reshape(-1, 3)
        raw_cols = geom.get("colors") or []
        col_arr = _float_to_u8(np.asarray(raw_cols, dtype=np.float64).reshape(-1, 3)) if len(raw_cols) >= 3 else None
        col_idx = geom.get("color_index") or []
        cpv = bool(geom.get("color_per_vertex", True))

        # Split polygons by -1 and fan-triangulate
        tris = []
        tri_cols = []
        cur_poly = []
        cur_cpoly = []
        face_i = 0

        for pos_i, ci in enumerate(coord_idx):
            if ci == -1:
                if len(cur_poly) >= 3:
                    a0 = cur_poly[0]
                    for k in range(1, len(cur_poly) - 1):
                        tris.append((a0, cur_poly[k], cur_poly[k + 1]))
                        if col_arr is not None:
                            if cpv:
                                c_id0 = cur_cpoly[0] if cur_cpoly else a0
                                c_id1 = cur_cpoly[k] if cur_cpoly else cur_poly[k]
                                c_id2 = cur_cpoly[k + 1] if cur_cpoly else cur_poly[k + 1]
                                c0 = col_arr[c_id0]
                                c1 = col_arr[c_id1]
                                c2 = col_arr[c_id2]
                                if np.array_equal(c0, c1) or np.array_equal(c0, c2):
                                    tri_cols.append(c0)
                                elif np.array_equal(c1, c2):
                                    tri_cols.append(c1)
                                else:
                                    tri_cols.append(((c0.astype(np.int32) + c1 + c2) // 3).astype(np.uint8))
                            else:
                                c_id = col_idx[face_i] if face_i < len(col_idx) else face_i
                                tri_cols.append(col_arr[c_id] if c_id < len(col_arr) else mat_rgb)
                cur_poly.clear()
                cur_cpoly.clear()
                face_i += 1
            else:
                cur_poly.append(ci)
                if cpv and col_idx and pos_i < len(col_idx):
                    cur_cpoly.append(col_idx[pos_i])

        # Trailing polygon without final -1
        if len(cur_poly) >= 3:
            a0 = cur_poly[0]
            for k in range(1, len(cur_poly) - 1):
                tris.append((a0, cur_poly[k], cur_poly[k + 1]))
                if col_arr is not None:
                    tri_cols.append(col_arr[a0] if (cpv and a0 < len(col_arr)) else mat_rgb)

        if not tris:
            return
        tris_np = np.asarray(tris, dtype=np.int32)
        if col_arr is not None and len(tri_cols) == len(tris_np):
            tri_rgb = np.asarray(tri_cols, dtype=np.uint8)
        else:
            tri_rgb = np.tile(mat_rgb[None, :], (len(tris_np), 1))

        self._emit_chunk(verts, tris_np, tri_rgb, xform)

    def parse(self):
        ident = np.eye(4, dtype=np.float64)
        while self.pos < self.n:
            self._parse_node(ident)


def parse_wrl_text_to_parts(wrl_text, name="pymol_scene", cancel_event=None):
    """Parse VRML 2.0 text into a list of raw PartMesh objects (in scene coordinates)."""
    tokens = _tokenize_vrml(wrl_text)
    reader = _VrmlReader(tokens, cancel_event=cancel_event)
    reader.parse()
    if not reader.v_chunks:
        return []
    verts = np.vstack(reader.v_chunks).astype(np.float64)
    tris = np.vstack(reader.t_chunks).astype(np.int32)
    tri_rgb = np.vstack(reader.c_chunks).astype(np.uint8)
    return [PartMesh(name=name, vertices=verts, triangles=tris, tri_rgb=tri_rgb)]


def parse_wrl_to_parts(wrl_path, name="pymol_scene", cancel_event=None):
    """Read a VRML 2.0 (.wrl) file exported by PyMOL into PartMesh objects."""
    with open(wrl_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return parse_wrl_text_to_parts(text, name=name, cancel_event=cancel_event)
