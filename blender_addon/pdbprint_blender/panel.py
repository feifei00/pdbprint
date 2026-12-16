"""View3D Sidebar (N-Panel) UI for Blender-PDBPrint Studio."""

import bpy

from .operators import RUNTIME_STATE


class PDBPRINT_PT_studio(bpy.types.Panel):
    bl_label = "PDBPrint 3MF Studio"
    bl_idname = "PDBPRINT_PT_studio"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PDBPrint"

    def draw(self, context):
        layout = self.layout
        props = context.scene.pdbprint
        zh = props.lang == "zh"

        row = layout.row(align=True)
        row.prop(props, "lang", text="")
        row.prop(props, "scope", text="")

        box1 = layout.box()
        box1.label(text="几何与尺寸 (Geometry)" if zh else "Geometry & Scale", icon="MESH_ICOSPHERE")
        box1.prop(props, "parts_mode", text="零件" if zh else "Parts")
        box1.prop(props, "scale_mode", text="尺寸" if zh else "Sizing")
        if props.scale_mode == "longest_edge":
            box1.prop(props, "size_mm", text="最长边 (mm)" if zh else "Longest Edge (mm)")
        else:
            box1.prop(props, "scale_factor", text="倍率 (mm/unit)" if zh else "Scale (mm/unit)")
        box1.prop(props, "smooth", text="打印平滑细分" if zh else "Smooth for Printing")
        if props.smooth:
            box1.prop(props, "smooth_mm", text="折面弦高 (mm)" if zh else "Max Sagitta (mm)")
        box1.prop(props, "remove_cavities", text="移除内部封闭空腔" if zh else "Remove Interior Cavities")

        box2 = layout.box()
        box2.label(text="多色 & 切片设置 (Color & Slicer)" if zh else "Colors & Slicer", icon="COLOR")
        box2.prop(props, "carry_colors", text="写入多色到 3MF" if zh else "Carry Colors into 3MF")
        if props.carry_colors:
            row_m = box2.row(align=True)
            row_m.prop(props, "merge_colors", text="限制色数" if zh else "Cap Colors")
            if props.merge_colors:
                row_m.prop(props, "merge_count", text="")
            box2.prop(props, "snap_palette", text="吸附耗材色卡" if zh else "Snap to Palette")
            if props.snap_palette:
                box2.prop(props, "palette_name", text="")
        box2.prop(props, "slicer", text="切片器" if zh else "Slicer")
        box2.prop(props, "auto_orient", text="自动朝向" if zh else "Auto-Orient")

        box3 = layout.box()
        box3.label(text="剖切与磁铁孔 (Split & Magnets)" if zh else "Split & Magnets", icon="MOD_BOOLEAN")
        row_sp = box3.row(align=True)
        row_sp.prop(props, "split_enable", text="对半剖切" if zh else "Half Split")
        if props.split_enable:
            row_sp.prop(props, "split_axis", text="")
        row_mg = box3.row(align=True)
        row_mg.prop(props, "magnet_enable", text="磁铁盲孔" if zh else "Magnet Holes")
        if props.magnet_enable or props.split_enable:
            row_mg.prop(props, "magnet_diam_mm", text="Ømm")

        layout.prop(props, "print_check", text="DFM 可打印性体检" if zh else "DFM Printability Check")
        layout.prop(props, "output_dir", text="导出目录" if zh else "Output")

        col = layout.column(align=True)
        col.enabled = not RUNTIME_STATE["running"]
        col.operator("pdbprint.inspect_mesh", text="网格与用色体检" if zh else "Inspect Mesh & Color Cost", icon="VIEWZOOM")
        col.scale_y = 1.35
        col.operator("pdbprint.export_3mf", text="导出原生多色 .3mf" if zh else "Export Native Multi-Color .3mf", icon="EXPORT")

        layout.operator("pdbprint.open_cloud", text="☁ 前往 pdbprint.com 云端报价" if zh else "☁ Upload & Quote at pdbprint.com", icon="URL")

        if RUNTIME_STATE["running"]:
            prog_box = layout.box()
            prog_box.label(
                text=f"{RUNTIME_STATE['stage']} ({RUNTIME_STATE['progress']}% · {RUNTIME_STATE['elapsed']:.1f}s)"
            )
            prog_box.operator("pdbprint.cancel", text="取消导出" if zh else "Cancel", icon="CANCEL")
        elif RUNTIME_STATE["status"]:
            st_box = layout.box()
            st_box.label(text=RUNTIME_STATE["status"], icon="INFO")

        if RUNTIME_STATE["last_report"] and RUNTIME_STATE["last_report"] != RUNTIME_STATE["status"]:
            rep_box = layout.box()
            rep_box.label(text=RUNTIME_STATE["last_report"], icon="CHECKMARK")


CLASSES = (PDBPRINT_PT_studio,)
