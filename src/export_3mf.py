"""Clean-room 3MF 1.2.3 archive writer supporting Bambu Studio, OrcaSlicer, PrusaSlicer, and Standard 3MF."""

import json
import os
import zipfile
from xml.sax.saxutils import escape

import numpy as np

from .color_quant import rgb_to_hex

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


def _mesh_xml_block(obj_id, obj_name, vertices, triangles, tri_color_indices, pid=1):
    """Build one <object type='model'> block fast via string joins."""
    v_lines = [f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in vertices]
    if tri_color_indices is not None:
        t_lines = [
            f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="{pid}" p1="{ci}"/>'
            for (a, b, c), ci in zip(triangles.tolist(), tri_color_indices.tolist())
        ]
    else:
        t_lines = [
            f'<triangle v1="{a}" v2="{b}" v3="{c}"/>'
            for a, b, c in triangles.tolist()
        ]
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


def export_parts_to_3mf(parts, output_path, slicer="bambu", carry_colors=True, negative_parts_map=None):
    """
    Write PartMesh list to a valid 3MF 1.2.3 archive.

    slicer:
      - 'bambu': splits multi-color parts into per-color sub-objects inside an assembly,
                 emitting Metadata/model_settings.config (1-based extruder assignment) and
                 Metadata/project_settings.config (filament_colour hex table).
      - 'prusa': writes single mesh per part with 3MF Materials colors + Slic3r_PE_model.config.
      - 'standard': pure Core + Materials 3MF 1.2.3.
    """
    if not parts:
        raise ValueError("No parts to export")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Build global unique color table (0..C-1)
    all_rgb = np.vstack([p.tri_rgb for p in parts])
    packed = (
        (all_rgb[:, 0].astype(np.uint32) << 16)
        | (all_rgb[:, 1].astype(np.uint32) << 8)
        | all_rgb[:, 2].astype(np.uint32)
    )
    uniq_packed, first_idx, _ = np.unique(packed, return_index=True, return_inverse=True)
    palette_hex = [rgb_to_hex(all_rgb[i]) for i in first_idx]
    packed_to_slot = {int(pk): idx for idx, pk in enumerate(uniq_packed.tolist())}

    model_chunks = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<model unit="millimeter" xml:lang="en-US"\n',
        '       xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"\n',
        '       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n',
        '  <metadata name="Application">ChimeraX-Protein3MF</metadata>\n',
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
    for part_idx, part in enumerate(parts):
        p_packed = (
            (part.tri_rgb[:, 0].astype(np.uint32) << 16)
            | (part.tri_rgb[:, 1].astype(np.uint32) << 8)
            | part.tri_rgb[:, 2].astype(np.uint32)
        )
        p_color_idx = np.searchsorted(uniq_packed, p_packed).astype(np.int32)
        cavs = neg_map.get(part_idx, [])

        if slicer == "bambu" and ((carry_colors and len(palette_hex) >= 1) or cavs):
            sub_ids = []
            bambu_parts_xml = []
            if carry_colors and len(palette_hex) >= 1:
                present_slots = np.unique(p_color_idx).tolist()
                for slot_idx in present_slots:
                    mask = p_color_idx == slot_idx
                    sv, st = _compact_submesh(part.vertices, part.triangles[mask])
                    sub_id = next_id
                    next_id += 1
                    sub_name = f"{part.name}_slot{slot_idx + 1}_{palette_hex[slot_idx]}"
                    c_arr = np.full(len(st), slot_idx, dtype=np.int32)
                    model_chunks.append(_mesh_xml_block(sub_id, sub_name, sv, st, c_arr, pid=1))
                    sub_ids.append(sub_id)
                    bambu_parts_xml.append(
                        f'    <part id="{sub_id}" subtype="normal_part">\n'
                        f'      <metadata key="name" value="{escape(sub_name)}"/>\n'
                        f'      <metadata key="extruder" value="{slot_idx + 1}"/>\n'
                        f'    </part>\n'
                    )
            else:
                present_slots = [0]
                sub_id = next_id
                next_id += 1
                model_chunks.append(_mesh_xml_block(sub_id, part.name, part.vertices, part.triangles, None, pid=1))
                sub_ids.append(sub_id)
                bambu_parts_xml.append(
                    f'    <part id="{sub_id}" subtype="normal_part">\n'
                    f'      <metadata key="name" value="{escape(part.name)}"/>\n'
                    f'      <metadata key="extruder" value="1"/>\n'
                    f'    </part>\n'
                )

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

            if len(sub_ids) == 1:
                build_items.append(sub_ids[0])
                bambu_obj_blocks.append(
                    f'  <object id="{sub_ids[0]}">\n'
                    f'    <metadata key="name" value="{escape(part.name)}"/>\n'
                    f'    <metadata key="extruder" value="{present_slots[0] + 1}"/>\n'
                    + "".join(bambu_parts_xml)
                    + '  </object>\n'
                )
            else:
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
            c_idx = p_color_idx if carry_colors and palette_hex else None
            model_chunks.append(_mesh_xml_block(oid, part.name, part.vertices, part.triangles, c_idx, pid=1))
            build_items.append(oid)
            if slicer == "prusa":
                prusa_obj_blocks.append(
                    f'  <object id="{oid}" instances_count="1">\n'
                    f'    <metadata type="object" key="name" value="{escape(part.name)}"/>\n'
                    f'  </object>\n'
                )

    model_chunks.append('  </resources>\n  <build>\n')
    for bid in build_items:
        model_chunks.append(f'    <item objectid="{bid}"/>\n')
    model_chunks.append('  </build>\n</model>\n')

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _RELS_XML)
        zf.writestr("3D/3dmodel.model", "".join(model_chunks))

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

    return {
        "output_path": output_path,
        "n_parts": len(parts),
        "n_tris": sum(len(p.triangles) for p in parts),
        "n_colors": len(palette_hex) if carry_colors else 1,
        "palette_hex": palette_hex,
    }
