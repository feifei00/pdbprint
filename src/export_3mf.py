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


def export_parts_to_3mf(
    parts,
    output_path,
    slicer="bambu",
    carry_colors=True,
    negative_parts_map=None,
    progress_cb=None,
    cancel_event=None,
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

    # Bambu/Orca/Prusa MMU paint encoding supports up to 15 filament slots cleanly
    if carry_colors and slicer in ("bambu", "prusa"):
        raw_rgb = np.vstack([p.tri_rgb for p in parts])
        raw_packed = (
            (raw_rgb[:, 0].astype(np.uint32) << 16)
            | (raw_rgb[:, 1].astype(np.uint32) << 8)
            | raw_rgb[:, 2].astype(np.uint32)
        )
        if len(np.unique(raw_packed)) > 15:
            parts, _ = apply_color_quantization(parts, max_colors=15)

    # Build global unique color table (0..C-1)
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
        '  <metadata name="Application">ChimeraX-PDBPrint</metadata>\n',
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

        if slicer == "bambu":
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

            if slicer == "bambu":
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
